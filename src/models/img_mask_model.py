"""把器官分割 mask 作为额外输入通道的 oracle 上界模型（以 ResNet50 为主）。

职责：
    给 `img_mask_oracle` 这条**不可部署**的诊断流水线提供网络：输入是
    `[B, T, 3+4, H, W]`（前 3 通道灰度图、后 4 通道器官 one-hot），可选再加一路
    `[B, T, 48]` 的逐帧几何量（`model.geometry.mode == "fuse"`，即 E2），输出与
    `ImageMultiheadClassifier` 完全一致的 `{"logits", "pooled_embedding"}`。

    mask 特征通过一路**零初始化的并行卷积**加到 `conv1` 输出上，而不是把 `conv1` 改成 7 通道：
    卷积对输入通道是线性的，两者数学等价，但并行卷积避开了两个坑——
    1. `freeze_layers >= 1` 会冻结整个 stem，零初始化的 mask 权重若长在 `conv1` 里就永远停在 0；
    2. `mask_conv` 独立成参数后，训练脚本才能给它单独的学习率（`train.lr_image_mask`）。

非职责：
    - 不做 mask 的读取/预处理/仿射（在 `data/USCAnnot16Loader.py` 里，图像与 mask 共用同一组
      仿射参数）；
    - 不做分割预测：本文件只消费**真值** mask，是上界对照，不能用于推理期没有 mask 的场景；
    - 不改 `ImageMultiheadClassifier` / `train_img_baseline.py` 的任何行为（`AGENTS.md` 允许复用
      img baseline 的组件）。

    **只用几何量的模型不在本文件**：`GeometryOnlyClassifier`（`mode: "only"`）在
    `src/models/img_geo_model.py`。本文件的 E2（`mode: "fuse"`）借用那里的 `GeometryEncoder`
    与 `apply_geo_mode` —— 几何编码器只允许定义一次，否则 only / fuse 两条实验的编码器
    会因构造处不同而不可比。

    多尺度旁路（`model.image_encoder.multi_scale`）与 img baseline 同构：`multiscale.*` 与
    `norm` 同级、在 `norm` 之前把融合特征残差加到池化特征上。但 mask 编码器的多尺度前向
    必须走 `ResNet50MaskEncoder.forward_multiscale`（本文件自带的展开），否则会经
    `_resnet_forward_multiscale` 绕过 `mask_conv`、把 mask 悄悄丢掉。

层次：模型层，只依赖 `src/models/` 内的编码器、时序模块与分类头。
线程/生命周期：纯 `nn.Module`，无可变全局状态；`mask_mode` 只是评估期的诊断开关。
"""

import torch
import torch.nn as nn

from src.models.classifier import ClassificationHead
from src.models.img_encoder import ResNet50Encoder
from src.models.img_geo_model import (
    apply_geo_mode,
    build_geometry_encoder,
    resolve_geometry_config,
)
from src.models.img_only_model import ImageTemporalEncoder
from src.models.multiscale import MultiScaleFusion, resolve_ms_layers


class ResNet50MaskEncoder(ResNet50Encoder):
    """ResNet50 主干 + 一路零初始化的 mask 并行卷积（输出加到 `conv1` 的结果上）。

    继承 `ResNet50Encoder` 因此 `pretrained` / `freeze_layers` 的语义完全一致，且
    `freeze_layers` 的冻结 stage 列表共用同一批子模块；`mask_conv` 在 `super().__init__()`
    之后创建，天然不在任何冻结 stage 里，所以 `freeze_layers >= 1` 时它仍可训练。

    Args:
        pretrained: 是否加载 torchvision 的 ImageNet 权重（移植 baseline 时用同一取值）。
        freeze_layers: 与 `ResNet50Encoder` 同义：`0` 全可训、`n` 冻结前 n 个 stage、
            `-1` 整体冻结。`-1` 被拒——整体冻结会让新加的 `mask_conv` 成为唯一可训参数却
            又冻结了它的上游，等于用随机初始化的 mask 权重打满训练。
        mask_channels: mask 输入通道数：`len(data.mask_values)`（add_mask 开启）或 `0`。`0` 表示
            本 run 不把 mask 当像素输入（mask 只用于算几何量，即 ``data.add_mask: false``）：
            此时**不创建** ``mask_conv``，结构与普通图像编码器完全相同，
            ``forward`` 的 ``mask`` 形参被忽略。

    Raises:
        ValueError: `freeze_layers == -1`（且 mask_channels > 0）时抛出。

    Note:
        `mask_conv` 的 kernel/stride/padding 从 `conv1` 复制，输出通道数才与 `conv1` 相同、
        可以直接相加；`bias=False` 与 `conv1` 一致，偏置由紧随其后的 `bn1` 承担。
        `mask_channels == 0` 时不建 `mask_conv`，所以参数名与 img baseline 的编码器逐字相同
        （可以直接载 baseline 权重、``strict=True``）。
    """

    def __init__(self, pretrained=True, freeze_layers=0, mask_channels=4, **_):
        if int(freeze_layers) == -1 and int(mask_channels) > 0:
            raise ValueError(
                "mask 输入与 freeze_layers=-1（整体冻结）冲突："
                "整体冻结时 mask_conv 会成为唯一可训参数，训练失去意义"
            )
        super().__init__(pretrained=pretrained, freeze_layers=freeze_layers)
        self.mask_channels = int(mask_channels)

        if self.mask_channels <= 0:
            self.mask_conv = None
            return

        conv1 = self.resnet.conv1
        self.mask_conv = nn.Conv2d(
            mask_channels,
            conv1.out_channels,
            conv1.kernel_size,
            conv1.stride,
            conv1.padding,
            bias=False,
        )
        # 零初始化：训练起点与 baseline 逐元素相同（mask 一路贡献恒为 0），
        # 之后由梯度把 mask 信息逐步注入，等价于「以 baseline 权重热启动」
        nn.init.zeros_(self.mask_conv.weight)

    def forward(self, gray, mask=None, return_hidden_states=False):
        """逐帧编码灰度图（+ 可选 mask）。

        Args:
            gray: `[N, 3, H, W]` 灰度图（ViT 风格复制 3 通道，与 baseline 一致）。
            mask: `[N, mask_channels, H, W]` 器官 one-hot（float32）；`mask_channels == 0`
                时忽略（可为 None）。
            return_hidden_states: 与 `ResNet50Encoder` 保持同一接口；本编码器没有 transformer
                层，恒返回 `[]`。

        Returns:
            `[N, 2048]` 池化特征（或 `(特征, [])`）。

        Note:
            这里手工展开 `resnet.forward`（`fc` 已被换成 `Identity`），因为 mask 一路必须插在
            `conv1` 与 `bn1` 之间；其余运算与 `ResNet50Encoder.forward` 完全相同。
            `mask_channels == 0` 时 `mask_conv` 为 None，`conv1` 的输出直接进 `bn1`，
            与 img baseline 逐元素一致。
        """
        resnet = self.resnet
        x = resnet.conv1(gray)
        if self.mask_conv is not None:
            x = x + self.mask_conv(mask)
        x = resnet.bn1(x)
        x = resnet.maxpool(resnet.relu(x))
        x = resnet.layer4(resnet.layer3(resnet.layer2(resnet.layer1(x))))
        pooled = torch.flatten(resnet.avgpool(x), 1)
        return (pooled, []) if return_hidden_states else pooled

    def forward_multiscale(self, gray, mask, layers):
        """逐帧编码灰度图（+ 可选 mask），并额外收集中间层特征图（多尺度旁路用）。

        覆盖 `ResNet50Encoder.forward_multiscale`：继承下来的版本走
        `_resnet_forward_multiscale`，只吃灰度图、**不经过 `mask_conv`**，会静默丢掉 mask。

        Args:
            gray: `[N, 3, H, W]` 灰度图（3 通道复制，与 baseline 一致）。
            mask: `[N, mask_channels, H, W]` 器官 one-hot（float32）；`mask_channels == 0`
                时必须显式传 `None`（故意不给默认值：基类签名里第二个位置是 `layers`，
                留默认值会让“按基类习惯传两层参”的调用把层号错当成 mask）。
            layers: 要收集的层号序列，元素在 `1..4` 内（`layer1..layer4`），可乱序、可重复。
                **必填**：写错时宁可抛 `TypeError`，不要默默回退到“没有层”。

        Returns:
            `(pooled, feats)`：`pooled` 为 `[N, 2048]`，与 `forward(gray, mask)` 逐元素相同；
            `feats` 为按层号升序排列的特征图列表，每项 `[N, C, H, W]`。

        Raises:
            ValueError: `layers` 为空、含非 `int`（含 `bool`）、或层号越界时抛出。

        Note:
            校验与 `img_encoder._resnet_forward_multiscale` / `resolve_ms_layers` 同口径，
            但这里不依赖调用方先校验——本方法也可能是别人直接调的入口。
            计算顺序与 `forward` 完全一致（同一批子模块、同样的“conv1 输出 + mask 一路插在
            bn1 之前”），差别只是把 `layer1..layer4` 拆开以便收集中间输出。
        """
        resnet = self.resnet
        stages = (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4)

        # 先物化：layers 可能是生成器，后面拼错误信息时不能再被迭代
        requested = list(layers)
        for layer in requested:
            # bool 是 int 的子类，必须显式排掉；float / str 一律拒绝，不做 int() 静默截断
            if isinstance(layer, bool) or not isinstance(layer, int):
                raise ValueError(f"多尺度层号必须是整数，实际得到: {layer!r}")
        wanted = sorted(set(requested))
        if not wanted or wanted[0] < 1 or wanted[-1] > len(stages):
            raise ValueError(
                f"多尺度层号必须在 [1, {len(stages)}] 内且非空，实际得到: {requested!r}"
            )

        # 与 forward 完全相同的 stem：mask_channels > 0 时 mask 一路插在 conv1 与 bn1 之间
        x = resnet.conv1(gray)
        if self.mask_conv is not None:
            x = x + self.mask_conv(mask)
        x = resnet.bn1(x)
        x = resnet.maxpool(resnet.relu(x))

        collected = {}
        for layer_idx, stage in enumerate(stages, start=1):
            x = stage(x)
            # 只留被选中的层，其余层的特征图不驻留内存（128 输入的 layer3 已是 8×8×1024）
            if layer_idx in wanted:
                collected[layer_idx] = x

        pooled = torch.flatten(resnet.avgpool(x), 1)

        # 按层号升序返回：融合时靠这个顺序对齐各层的通道数
        return pooled, [collected[layer_idx] for layer_idx in wanted]


class ImageMaskMultiheadClassifier(nn.Module):
    """图像 + mask（可选）+ 几何量（可选）的 gated 4 头分类器。

    `mask_channels > 0` 时除 `image_encoder.mask_conv.weight` 外所有参数名与
    `ImageMultiheadClassifier` 相同，因此 baseline 的 checkpoint 可以用 `strict=False`
    载入（只缺 `mask_conv`），用于「mask 通道置零后应等价于 baseline」的等价性测试；
    `mask_channels == 0`（``data.add_mask: false``，mask 只用于算几何量）时没有
    `mask_conv`，参数名与 baseline 逐字相同，可以 `strict=True` 载入 baseline 权重。
    开启多尺度时多出的 `multiscale.*` 与 baseline 同名（`norm` 之前、与 `norm` 同级），
    所以 `multi_scale.layers` 与 `fusion_dim` 都相同时，baseline 的多尺度 checkpoint 也能
    `strict=False` 载入（只缺 `mask_conv`）；层数或融合宽度不同则会因 `lateral` 条数 /
    张量形状不匹配而加载失败，不属于“只缺 mask_conv”的情形。

    Args:
        num_classes: 与 `ImageMultiheadClassifier` 同义；多任务模式用 18。
        mask_channels: mask 输入通道数：`len(data.mask_values)`（``data.add_mask: true``）
            或 `0`。由 ``data/splits.resolve_mask_model_channels`` 从 ``data.add_mask`` 派生，
            **不要**从 config 里直接拿。`0` 表示 mask 不作为像素输入，此时模型只吃
            3 通道图像（+ 几何支线，若 `mode == "fuse"`）。第一步按 `C - mask_channels`
            切分通道，所以必须与数据层实际给的通道数一致。
        mask_mode: 评估期诊断开关，`"gt"` 用真值 mask、`"zero"` 把 mask 置零、`"shuffle"`
            按样本整体打乱窗口内的 mask（保留窗口内部时间一致性）。只影响 forward，
            不参与选模。
        geometry: `model.geometry` 配置块。`mode == "fuse"` 时多建一路几何编码器 + 一个
            **零初始化**的线性投影 `geo_fusion`，把几何向量残差加到池化特征上；`"none"` /
            未给时不建任何几何参数（参数名与旧 checkpoint 完全一致）；`"only"` 被拒
            （那个场景应该用 `src.models.img_geo_model.GeometryOnlyClassifier`）。
        multi_scale: 是否启用多尺度旁路（`model.image_encoder.multi_scale.enabled`）。
            默认关闭；关闭时不创建任何新参数，参数键名 / 随机初始化顺序 / 旧 checkpoint
            加载都与改动前一致。
        ms_layers: 要融合的层号（层号从 1 开始，对应 ResNet 的 `layer1..layer4`）；
            `None` 表示用该编码器系列的默认值（ResNet50 为 `[2, 4]`）。
            仅 `multi_scale=True` 时解析与校验。
        ms_fusion_dim: 融合图的通道宽度，默认 256。
        **_: 吸收 baseline 的 ViT 专用键（`patch_size` / `hidden_size` / `mlp_dim` /
            `num_layers` / `num_heads` / `img_size`）；本模型只支持 ResNet50，这些键不会被使用，
            之所以保留是为了让训练脚本的 `resolve_model_params` 产物能直接展开成实参。

    Raises:
        ValueError: `geometry` 的 `mode` 为 `"only"` 时构造期就报错；`mask_channels` 与
            输入张量通道数不一致时由 forward 抛出。
        NotImplementedError: `multi_scale=True` 但编码器不是 ResNet 系列（由
            `resolve_ms_layers` 抛出；本模型限定 ResNet50，正常路径到不了）。
    """

    #: 支持的编码器；首版只做 ResNet50（ViT 需要另写同构的并行 patch 卷积）
    SUPPORTED_MODEL_NAME = "ResNet50"

    def __init__(
        self,
        num_classes,
        mask_channels=4,
        clf_hidden_dim=256,
        dropout=0.1,
        classification_task="",
        model_name="ResNet50",
        pretrained=True,
        freeze_layers=0,
        temporal_type="none",
        conformer_layers=2,
        conformer_heads=8,
        conv_kernel_size=5,
        mask_mode="gt",
        geometry=None,
        multi_scale=False,
        ms_layers=None,
        ms_fusion_dim=256,
        **_,
    ):
        super().__init__()
        if model_name != self.SUPPORTED_MODEL_NAME:
            raise ValueError(
                f"ImageMaskMultiheadClassifier 目前只支持 {self.SUPPORTED_MODEL_NAME}，"
                f"实际得到 model_name={model_name!r}"
            )
        self.classification_task = classification_task or ""
        self.mask_channels = int(mask_channels)
        self.mask_mode = mask_mode

        self.image_encoder = ResNet50MaskEncoder(
            pretrained=pretrained,
            freeze_layers=freeze_layers,
            mask_channels=self.mask_channels,
        )
        encoder_dim = self.image_encoder.output_dim

        # 多尺度旁路：位置与 img baseline 一致（在 norm 之前）。关闭时不建任何参数，
        # 因此参数键名与旧 checkpoint 完全一致
        self.multi_scale = bool(multi_scale)
        self.ms_layers = None
        self.multiscale = None
        if self.multi_scale:
            self.ms_layers = resolve_ms_layers(model_name, ms_layers)
            stage_channels = self.image_encoder.ms_stage_channels
            self.multiscale = MultiScaleFusion(
                in_channels=[stage_channels[layer] for layer in self.ms_layers],
                out_dim=encoder_dim,
                fusion_dim=ms_fusion_dim,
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

        # ---- 几何支线（E2，mode == "fuse"）----
        # 放在 classifier 之后创建：mode != "fuse" 时一行都不多，旧 checkpoint 的键集合
        # 与随机初始化顺序都不受影响（E1 与改动前逐字节一致）
        self.geo_cfg = resolve_geometry_config(geometry)
        self.geometry = None
        self.geo_fusion = None
        if self.geo_cfg["mode"] == "fuse":
            self.geometry = build_geometry_encoder(self.geo_cfg)
            # 零初始化：第 0 步的输出去与 E1（无几何支线）逐元素相同，等价于以 E1 权重热启动
            self.geo_fusion = nn.Linear(self.geometry.out_dim, encoder_dim)
            nn.init.zeros_(self.geo_fusion.weight)
            nn.init.zeros_(self.geo_fusion.bias)
            #: 几何量的评估期诊断开关（取值见 ``img_geo_model.GEO_MODES``）；训练时恒为 ``"gt"``。
            #: 只在真有几何支线时才定义——E1 的 ckpt 里不应该出现这个概念
            self.geo_mode = "gt"
        elif self.geo_cfg["mode"] == "only":
            raise ValueError(
                "ImageMaskMultiheadClassifier 不支持 model.geometry.mode == \"only\"："
                "只用几何量请用 src.models.img_geo_model.GeometryOnlyClassifier"
            )

    def forward(self, image, classification_task=None, geometry=None):
        """前向：切分通道 → 逐帧编码 → 时序聚合 → 门控 4 头分类。

        Args:
            image: `[B, T, 3+mask_channels, H, W]` 或单帧 `[B, 3+mask_channels, H, W]`；
                前 3 通道是灰度图（与 baseline 逐元素相同），后 `mask_channels` 通道是
                `data/USCAnnot16Loader.py` 拼好的器官 one-hot。
            classification_task: 覆盖构造时的任务（"" = 四头多任务），与 baseline 同义。
            geometry: `[B, T, 48]`（或 `[B, 48]`）的逐帧几何量，由数据层在
                `model.geometry.mode != "none"` 时提供。`mode == "fuse"` 时必填；
                `mode == "none"` 时即使传了也不会被使用。

        Returns:
            `{"logits": dict|Tensor, "pooled_embedding": [B, D]}`，与
            `ImageMultiheadClassifier.forward` 完全同构，因此训练/评估循环可直接复用。

        Raises:
            ValueError: 张量通道数不等于 `3 + mask_channels` 时抛出；静默截断会悄悄丢掉
                mask 或把 mask 当成灰度图。`mode == "fuse"` 而 `geometry is None` 时也抛出
                ——那意味着 config 与数据层不一致，继续跑下去会得到一个「几何支线恒为 0」
                的模型，指标看着正常却没有融合。

        Note:
            `mask_mode` / `geo_mode` 只在这里生效：`"zero"` / `"shuffle"` 是评估期的诊断手段，
            用来量化模型对该模态的依赖程度，训练时恒为 `"gt"`。
        """
        if image.dim() == 4:
            image = image.unsqueeze(1)   # [B, C, H, W] -> [B, 1, C, H, W]
        batch, frames, channels, height, width = image.shape
        expected = 3 + self.mask_channels
        if channels != expected:
            raise ValueError(
                f"输入通道数 {channels} 与 3+mask_channels={expected} 不一致；"
                "请检查 data.modalities（train/val/eval 是否含 mask）与 data.add_mask"
                "（是否把 mask 拼成通道，通道数取 len(data.mask_values)）"
            )

        # 按通道切成灰度图与 mask：前面的 3 通道恒为图像，与 baseline 的输入逐元素相同
        gray = image[:, :, :3]
        mask = image[:, :, 3:]      # mask_channels == 0 时是空张量，后面也不会被用

        # 评估期诊断：置零 / 按样本整体打乱 mask（打乱保留窗口内的时间一致性）。
        # mask_channels == 0 时这两个开关是空操作（空张量怎么变都还是空）
        if self.mask_channels > 0:
            if self.mask_mode == "zero":
                mask = torch.zeros_like(mask)
            elif self.mask_mode == "shuffle":
                mask = mask[torch.randperm(batch, device=mask.device)]

        # 逐帧编码：关闭多尺度时只取池化特征（与改动前逐元素相同）；开启时额外走编码器的
        # forward_multiscale 收集中间层，融合后残差相加（proj 零初始化，第 0 步不改输出）
        gray_flat = gray.reshape(batch * frames, 3, height, width)
        mask_flat = (
            mask.reshape(batch * frames, self.mask_channels, height, width)
            if self.mask_channels > 0
            else None
        )
        if self.multiscale is None:
            feats = self.image_encoder(gray_flat, mask_flat)
        else:
            pooled_feats, ms_feats = self.image_encoder.forward_multiscale(
                gray_flat, mask_flat, self.ms_layers
            )
            feats = pooled_feats + self.multiscale(ms_feats)
        feats = self.norm(feats).reshape(batch, frames, -1)
        pooled = self.temporal(feats)   # 时序聚合（中心帧读出）

        # 几何支线（E2）：几何向量过零初始化投影后**残差相加**，形状与 pooled 一致。
        # 第 0 步 geo_fusion 权重全 0，所以输出与 E1 逐元素相同（等价于以 E1 权重热启动）
        if self.geometry is not None:
            if geometry is None:
                raise ValueError(
                    "model.geometry.mode == \"fuse\" 需要 batch['geometry']；"
                    "请检查 model.geometry.mode 与 data.modalities 是否一致（三阶段都要含 mask）"
                )
            geo_vec = self.geometry(apply_geo_mode(geometry, self.geo_mode))
            pooled = pooled + self.geo_fusion(geo_vec)

        active_task = (
            self.classification_task
            if classification_task is None
            else classification_task
        )
        logits = self.classifier(pooled, classification_task=active_task)
        return {"logits": logits, "pooled_embedding": pooled}


__all__ = ["ResNet50MaskEncoder", "ImageMaskMultiheadClassifier"]
