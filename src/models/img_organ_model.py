"""`img_organ` 流水线的模型：用**预测的软 mask** 做器官 masked pooling。

职责：
    给 `img_organ` 流水线提供网络。训练期把器官分割 mask 当**监督信号**（辅助分割头），
    推理期只用图像：模型自己预测 5 类分割图（背景 + 4 个器官），再用 softmax 概率当软 mask
    对多尺度融合特征图做加权池化，得到 4 个器官各自的特征描述。

    数据流::

        [B, T, 3, H, W]（或训练期的 [B, T, 7, H, W]，只取前 3 通道）
         → forward_multiscale            → 各层特征图
         → MultiScaleFusion.fuse_map     → F: [N, 256, h, w]
         → OrganHead.seg_head            → seg_logits: [N, 5, h, w]（背景 + 4 器官）
         → softmax → p[:, 1:]            → 软 mask → f_k = Σ(p_k·F)/(Σp_k + eps)
         → concat[GAP(F), f_1..f_4]      → Linear(5·D → encoder_dim)，零初始化
         → 与「主干池化特征 + 多尺度特征」残差相加 → norm → temporal → classifier

关键设计（改之前先读）：
    - **训练和推理都用预测的软 mask 做 pooling**，真值 mask 只用来算分割损失。若训练时用
      真值 pooling、推理时用预测值，pooling 输入的分布会在训练与测试之间不一致（exposure
      bias），单帧分割噪声会被直接喂给分类头。
    - **零初始化的残差投影**：刚建好时本模型与「多尺度模型」（进而与 baseline）逐元素等价，
      等价于以 baseline 权重热启动；分割损失从第 0 步就给分割头与融合模块梯度，所以分割图先
      学出来，再被分类用上。
    - **只在融合特征图上做池化**，分辨率由多尺度层决定（ResNet 层 [2, 4] + 128 输入时为
      16×16，每格 8×8 像素）。因此 ``multi_scale.enabled`` 必须为真，否则没有特征图可用，
      构造期直接报错而不是静默退化。

非职责：
    - 不读 mask 文件、不做图像/mask 预处理与仿射（在 ``data/USCAnnot16Loader.py``）；
    - 不算分割损失 / Dice（在 ``train_img_organ.py``：那里才知道目标分辨率与权重）；
    - 不 import ``img_mask_model``（oracle 流水线），本文件是独立流水线。

层次：模型层，只依赖 ``src/models/`` 内的编码器、多尺度融合、时序模块与分类头。
线程/生命周期：纯 ``nn.Module``，无可变全局状态。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.classifier import ClassificationHead
from src.models.img_encoder import build_image_encoder
from src.models.img_only_model import ImageTemporalEncoder
from src.models.multiscale import MultiScaleFusion, resolve_ms_layers

#: 器官数，必须等于 ``data.mask_values`` 的长度（4 个器官 one-hot）
NUM_ORGANS = 4
#: 分割类别数：0 = 背景，1..4 = 器官（顺序同 ``data.mask_values``，默认灰度 1..4 =
#: tongue / velum / upper_lips / lower_lips，见 :data:`DEFAULT_ORGAN_NAMES`）
SEG_CLASSES = NUM_ORGANS + 1
#: masked pooling 分母的稳定项：某器官在窗口内完全缺失（Σp_k≈0）时把 f_k 压向 0 而非 NaN
DEFAULT_ORGAN_EPS = 1e-3
#: 器官默认名字，与 ``data.mask_values`` 的**顺序**一一对应（灰度 1→tongue、2→velum、
#: 3→upper_lips、4→lower_lips）。名字只影响日志与图例，不参与参数形状。
DEFAULT_ORGAN_NAMES = ("tongue", "velum", "upper_lips", "lower_lips")


def _group_count(dim: int) -> int:
    """为 GroupNorm 选一个能整除 ``dim`` 的分组数（优先 32，逐级退化）。

    Args:
        dim: 归一化的通道数，必须 > 0。

    Returns:
        ``32 / 16 / 8 / 4 / 2 / 1`` 中第一个能整除 ``dim`` 的数。

    Note:
        与 ``src/models/multiscale.py::_pick_groups`` 同规则但单独实现：那个是私有辅助，
        跨模块 import 私有名会让「改一边」悄悄影响另一条结构。``fusion_dim`` 可配，写死
        32 会在除不尽时被 ``nn.GroupNorm`` 在构造期抛错。
    """
    for groups in (32, 16, 8, 4, 2):
        if dim % groups == 0:
            return groups
    return 1


class OrganHead(nn.Module):
    """辅助分割头 + 器官 masked pooling + 零初始化的残差投影。

    三件事按顺序发生：

    1. :meth:`segment`：融合特征图 → 5 类分割 logits（背景 + 4 器官）；
    2. :meth:`pool_organs`：softmax 概率当软 mask，对同一张特征图做加权平均，得到每个器官
       一个 ``fusion_dim`` 维特征；
    3. 把 ``[GAP(F), f_1, ..., f_4]`` 拼起来过一层**零初始化**线性，得到可直接与主干池化
       特征残差相加的 ``out_dim`` 维向量。

    Args:
        fusion_dim: 融合特征图通道数 ``D``（``model.image_encoder.multi_scale.fusion_dim``）。
        out_dim: 残差投影的输出维度，必须等于编码器的 ``output_dim``（ResNet50 为 2048、
            ResNet18 为 512），否则与主干特征相加时形状不匹配。
        organ_pooling: 是否让器官特征参与分类路径（E2 对照把它置 ``False``：只训分割头）。
        detach_maps: 为真时 pooling 使用的概率图 ``detach``，分类梯度不回传到分割头。
        eps: masked pooling 分母的稳定项，见 :data:`DEFAULT_ORGAN_EPS`。
        num_organs: 器官数，默认 :data:`NUM_ORGANS`（=4）；分割头输出维度随之变化。

    Note:
        子模块刻意命名为 ``seg_norm`` / ``norm`` 这类含 ``norm.`` 的名字，让训练脚本的
        ``_is_no_decay_param`` 把归一化权重排除出 weight decay；``proj`` 的权重与偏置都
        零初始化。
    """

    def __init__(
        self,
        fusion_dim: int,
        out_dim: int,
        organ_pooling: bool = True,
        detach_maps: bool = False,
        eps: float = DEFAULT_ORGAN_EPS,
        num_organs: int = NUM_ORGANS,
    ):
        """构建分割头、pooling 配置与零初始化残差投影；参数含义见类 docstring。"""
        super().__init__()
        self.fusion_dim = int(fusion_dim)
        self.out_dim = int(out_dim)
        self.num_organs = int(num_organs)
        self.organ_pooling = bool(organ_pooling)
        self.detach_maps = bool(detach_maps)
        self.eps = float(eps)

        # 分割头：3×3 细化（看相邻位置）+ GN + GELU，再 1×1 出 5 类。bias 由 GN / 1×1 承担，
        # 3×3 卷积不带 bias 少一组冗余参数
        self.seg_conv = nn.Conv2d(
            self.fusion_dim, self.fusion_dim, kernel_size=3, padding=1, bias=False
        )
        self.seg_norm = nn.GroupNorm(_group_count(self.fusion_dim), self.fusion_dim)
        self.seg_act = nn.GELU()
        self.seg_out = nn.Conv2d(self.fusion_dim, self.num_organs + 1, kernel_size=1)

        # 残差投影：输入是 GAP(F) 加 num_organs 个器官特征，零初始化 → 起点等于多尺度模型
        self.proj = nn.Linear(self.fusion_dim * (1 + self.num_organs), self.out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def segment(self, feat_map):
        """融合特征图 → 5 类分割 logits（未归一化，分辨率与输入特征图相同）。

        Args:
            feat_map: ``[N, fusion_dim, h, w]``，来自 :meth:`MultiScaleFusion.fuse_map`。

        Returns:
            ``[N, num_organs + 1, h, w]`` 的 logits；通道 0 是背景，1..num_organs 依次对应
            ``data.mask_values`` 里的器官顺序。

        Note:
            不做上采样：抬到输入分辨率的事交给算分割损失的一侧（那里才知道 GT 目标尺寸），
            模型结构因此与 ``img_size`` 解耦。
        """
        return self.seg_out(self.seg_act(self.seg_norm(self.seg_conv(feat_map))))

    def pool_organs(self, feat_map, seg_logits):
        """用软 mask 对特征图做逐器官加权平均。

        Args:
            feat_map: ``[N, fusion_dim, h, w]``。
            seg_logits: :meth:`segment` 的输出，``[N, num_organs + 1, h, w]``。

        Returns:
            ``(global_feat, organ_feats)``：前者 ``[N, fusion_dim]``（GAP），后者
            ``[N, num_organs, fusion_dim]``，第 k 项为第 k 个器官的加权均值。

        Note:
            权重取 ``softmax(seg_logits)[:, 1:]``（丢掉背景类），所以同一像素对 4 个器官的权重
            之和 ≤ 1，器官在窗口内完全缺失时 ``Σp_k ≈ 0``、靠 ``eps`` 稳定成接近 0 的向量。
            ``detach_maps=True`` 时概率图被摘掉梯度：分类损失不再塑造分割头，只有分割损失
            训练它（E3 的 ``detach`` 消融）。
            用 einsum 而不是先广播成 ``[N, K, D, h, w]``：后者在 B=352、D=256、16×16 时要
            占几百 MB 显存。
        """
        probs = F.softmax(seg_logits, dim=1)[:, 1:, :, :]  # [N, K, h, w]，丢掉背景通道
        if self.detach_maps:
            probs = probs.detach()

        numer = torch.einsum("nkij,ncij->nkc", probs, feat_map)  # [N, K, D]
        denom = probs.sum(dim=(2, 3))                            # [N, K]
        organ_feats = numer / (denom.unsqueeze(-1) + self.eps)   # [N, K, D]

        global_feat = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)  # [N, D]
        return global_feat, organ_feats

    def forward(self, feat_map):
        """分割 + 器官池化 + 零初始化残差投影。

        Args:
            feat_map: ``[N, fusion_dim, h, w]`` 融合特征图。

        Returns:
            字典：

            - ``seg_logits``：``[N, num_organs + 1, h, w]``，训练时算辅助分割损失；
            - ``global_feat``：``[N, fusion_dim]``，融合图的全局池化特征；
            - ``organ_feats``：``[N, num_organs, fusion_dim]``，``organ_pooling=False`` 时为
              ``None``（不参与分类路径，但仍可用来做诊断）；
            - ``residual``：``[N, out_dim]``，与主干特征相加的残差；``organ_pooling=False``
              时恒为全 0（等价于关掉这条路径）。

        Note:
            即使 ``organ_pooling=False`` 也会算 ``seg_logits``：那是分割损失的唯一来源，
            E2 对照要的正是「只训分割头、不用器官特征」。
        """
        seg_logits = self.segment(feat_map)
        global_feat, organ_feats = self.pool_organs(feat_map, seg_logits)

        if not self.organ_pooling:
            # 不参与分类路径时不跑投影，残差恒为 0（起点就等价于多尺度模型）
            return {
                "seg_logits": seg_logits,
                "global_feat": global_feat,
                "organ_feats": None,
                "residual": feat_map.new_zeros((feat_map.shape[0], self.out_dim)),
            }

        # 拼接顺序固定为 [GAP(F), f_1..f_k]：与 proj 的输入维度布局严格一致
        concat = torch.cat([global_feat, organ_feats.flatten(1)], dim=1)  # [N, (1+K)·D]
        return {
            "seg_logits": seg_logits,
            "global_feat": global_feat,
            "organ_feats": organ_feats,
            "residual": self.proj(concat),
        }


class ImageOrganMultiheadClassifier(nn.Module):
    """图像 + 预测软 mask 的 gated 4 头分类器（`img_organ` 流水线）。

    Args:
        num_classes: 分类头输出维度；多任务模式传 18（各头维度由
            :class:`ClassificationHead` 决定）。
        img_size: 输入边长；ResNet 系列直接吃该分辨率。
        patch_size: ``vit``（MONAI）的 patch 边长，仅 ``model_name="vit"`` 时生效。
        hidden_size: ``vit`` 的隐层宽度。
        mlp_dim: ``vit`` 的 FFN 宽度。
        clf_hidden_dim: 分类头隐层宽度。
        num_layers: ``vit`` 的 block 数。
        num_heads: ``vit`` 的注意力头数。
        dropout: 编码器 dropout 与分类头 dropout 共用该取值。
        classification_task: ``""`` 为四头多任务，否则为单任务名。
        model_name: ``ResNet50`` / ``ResNet18`` / ``vit`` / ``ViT-Base``；本流水线要求
            ``multi_scale=True``，而多尺度只支持 ResNet 系列（见 :class:`MultiScaleFusion`）。
        pretrained: 是否加载 ImageNet 预训练权重。
        freeze_layers: 冻结前 n 个 stage（stem 算第 1 个）；``-1`` 整体冻结。
        temporal_type: ``none``（中心帧读出）或 ``conformer``。
        conformer_layers: Conformer 层数。
        conformer_heads: Conformer 注意力头数。
        conv_kernel_size: Conformer 卷积核边长。
        multi_scale: **必须为真**：器官 pooling 的输入就是多尺度融合图。
        ms_layers: 要融合的层号（从 1 开始）；``None`` 表示该编码器系列的默认层。
        ms_fusion_dim: 融合图通道宽度，默认 256。
        organ_pooling: 器官特征是否进分类路径（E2 对照置 ``False``）。
        detach_maps: pooling 用的概率图是否 detach（分类梯度是否回传分割头）。
        organ_eps: masked pooling 分母的稳定项。
        num_organs: 器官数，默认 4，必须等于 ``data.mask_values`` 的长度。
        organ_names: 器官名字（仅日志/图注）；``None`` 用 :data:`DEFAULT_ORGAN_NAMES`。

    Raises:
        ValueError: ``multi_scale=False``（没有融合图可用）、``num_organs`` 非法、
            或 ``organ_names`` 长度与 ``num_organs`` 不一致时抛出。
        NotImplementedError: ``multi_scale=True`` 但编码器不是 ResNet 系列（ViT 的多尺度
            尚未实现，见 :func:`src.models.multiscale.resolve_ms_layers`）。

    Note:
        模型只取输入的**前 3 通道**，因此训练期带 mask 的 ``[B,T,7,H,W]`` 与推理期纯图像的
        ``[B,T,3,H,W]`` 走同一条前向路径，输出逐元素相同（第 6 节测试项 2）。
    """

    def __init__(
        self,
        num_classes,
        img_size: int = 128,
        patch_size: int = 16,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        clf_hidden_dim: int = 256,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
        classification_task: str = "",
        model_name: str = "ResNet50",
        pretrained: bool = True,
        freeze_layers: int = 0,
        temporal_type: str = "none",
        conformer_layers: int = 2,
        conformer_heads: int = 8,
        conv_kernel_size: int = 5,
        multi_scale: bool = True,
        ms_layers=None,
        ms_fusion_dim: int = 256,
        organ_pooling: bool = True,
        detach_maps: bool = False,
        organ_eps: float = DEFAULT_ORGAN_EPS,
        num_organs: int = NUM_ORGANS,
        organ_names=None,
    ):
        """构建编码器、多尺度融合、器官头、时序模块与分类头；参数含义见类 docstring。"""
        super().__init__()
        if not multi_scale:
            raise ValueError(
                "img_organ 需要多尺度融合图作为器官 pooling 的输入，"
                "请把 model.image_encoder.multi_scale.enabled 设为 true"
            )
        if int(num_organs) != NUM_ORGANS:
            raise ValueError(
                f"num_organs 必须是 {NUM_ORGANS}（与 data.mask_values 的长度一致），"
                f"实际得到: {num_organs!r}"
            )

        self.classification_task = classification_task or ""
        self.num_organs = int(num_organs)
        self.organ_names = tuple(organ_names or DEFAULT_ORGAN_NAMES)
        if len(self.organ_names) != self.num_organs:
            raise ValueError(
                f"organ.names 必须给出 {self.num_organs} 个名字，"
                f"实际得到 {len(self.organ_names)} 个: {self.organ_names}"
            )

        self.image_encoder = build_image_encoder(
            model_name=model_name,
            pretrained=pretrained,
            freeze_layers=freeze_layers,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout_rate=dropout,
        )
        encoder_dim = self.image_encoder.output_dim

        self.ms_layers = resolve_ms_layers(model_name, ms_layers)
        stage_channels = self.image_encoder.ms_stage_channels
        self.multiscale = MultiScaleFusion(
            in_channels=[stage_channels[layer] for layer in self.ms_layers],
            out_dim=encoder_dim,
            fusion_dim=ms_fusion_dim,
        )
        self.organ = OrganHead(
            fusion_dim=ms_fusion_dim,
            out_dim=encoder_dim,
            organ_pooling=organ_pooling,
            detach_maps=detach_maps,
            eps=organ_eps,
            num_organs=self.num_organs,
        )

        self.norm = nn.LayerNorm(encoder_dim)
        self.temporal = ImageTemporalEncoder(
            d_model=encoder_dim,
            temporal_type=temporal_type,
            conformer_layers=conformer_layers,
            conformer_heads=conformer_heads,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
        )
        self.classifier = ClassificationHead(
            input_type="pooled",
            input_dim=encoder_dim,
            hidden_dim=clf_hidden_dim,
            dropout=dropout,
            classification_task=classification_task,
            num_classes=num_classes,
            gated=True,
        )

    def forward(self, image, classification_task=None):
        """逐帧编码 + 器官 pooling → 时序聚合 → 四头（或单头）分类。

        Args:
            image: ``[B, C, H, W]``（单帧）或 ``[B, T, C, H, W]``（多帧窗口）。``C`` 至少为
                3：训练期数据层给出 ``3 + 4``（后 4 通道是器官 one-hot），推理期只有 3 通道，
                本方法只取前 3 通道，两种情况输出相同。
            classification_task: 覆盖构造时的 ``classification_task``；``None`` 用实例默认值。

        Returns:
            字典：

            - ``logits``：多任务下是 dict（四个头 + ``all_logits`` / ``classification_task``），
              单任务下是 ``[B, num_classes]``；
            - ``pooled_embedding``：``[B, D]``，时序聚合后的特征（蒸馏/对比损失可复用）；
            - ``seg_logits``：``[B, T, 5, h, w]``，辅助分割头的原始输出（未上采样）；训练脚本
              把它插值到 GT 尺寸再算 CE + Dice，评估脚本忽略该键。
        """
        # 兼容单帧 [B, C, H, W] 与多帧 [B, T, C, H, W]
        if image.dim() == 4:
            image = image.unsqueeze(1)
        B, T, C, H, W = image.shape

        # 只取灰度：训练期的 mask 通道不进模型，分割监督完全由辅助头自己预测
        gray = image[:, :, :3]
        flat = gray.reshape(B * T, 3, H, W)

        # 融合图只算一次：多尺度残差与器官头共用同一张图，重复调用 fuse_map 等于白跑两遍
        pooled, ms_feats = self.image_encoder.forward_multiscale(flat, self.ms_layers)
        fused = self.multiscale.fuse_map(ms_feats)
        ms_residual = self.multiscale.proj(
            F.adaptive_avg_pool2d(fused, 1).flatten(1)
        )
        organ_out = self.organ(fused)

        feats = pooled + ms_residual + organ_out["residual"]  # [B*T, D]
        feats = self.norm(feats).reshape(B, T, -1)            # [B, T, D]
        pooled_seq = self.temporal(feats)                     # [B, D]（中心帧读出）
        active_task = (
            self.classification_task
            if classification_task is None
            else classification_task
        )
        logits = self.classifier(pooled_seq, classification_task=active_task)

        seg_logits = organ_out["seg_logits"]
        seg_logits = seg_logits.reshape(
            B, T, seg_logits.shape[1], seg_logits.shape[2], seg_logits.shape[3]
        )
        return {
            "logits": logits,
            "pooled_embedding": pooled_seq,
            "seg_logits": seg_logits,
        }
