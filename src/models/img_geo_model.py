"""纯几何量流水线的模型：``[B, T, 48]`` 的器官边界几何量 → gated 4 头分类。

职责：
    给 ``img_geo``（G0）这条**不可部署**的诊断流水线提供网络。输入**不是图像**，而是
    ``data/mask_geometry.py`` 从真值器官 mask 上算出的逐帧几何量：质心相对位置（12）+
    面积（4）+ 器官间距（6）+ 速度（22）+ 存在标志（4）。输出与其它图像流水线同构的
    ``{"logits", "pooled_embedding"}``，因此训练/评估循环、损失工厂、F1 选模全部可复用。

    回答的问题：「器官边界的几何量本身含多少发音信息」——它是 E1（mask 通道拼接）与
    E2（几何支线融合）的对照，几何量由 mask 推出，推理期没有 mask 就不存在这个输入。

非职责：
    - 不读 mask 文件、不算几何量（分别在 ``data/USCAnnot16Loader.py`` /
      ``data/mask_geometry.py``）；
    - 不做时序窗口切分（同上，数据层负责）；
    - 不改任何其它流水线的模型或训练脚本。

层次：模型层，只依赖 ``src/models/`` 内的 Conformer 与分类头，以及 ``data/mask_geometry.py``
的维数/依赖表常量（纯 numpy，无 torch 依赖）。
线程/生命周期：纯 ``nn.Module``，无可变全局状态；``geo_mode`` 只是评估期的诊断开关。
"""

import torch
import torch.nn as nn

from data.mask_geometry import (
    STATIC_DIM,
    VALID_DIM,
    feature_organs,
    geometry_feature_dim,
    resolve_feature_cfg,
    resolve_geometry_enabled,
)
from src.models.classifier import ClassificationHead
from src.models.conformer_encoder import ConformerEncoder

#: 几何支线在评估期的诊断开关：``gt`` 用真值几何量（与训练一致）、``zero`` 置零、
#: ``shuffle`` 按样本整体打乱（保留窗口内的时间结构）。只改 forward，不参与选模。
GEO_MODES = ("gt", "zero", "shuffle")

#: 几何编码器的默认宽度（`model.geometry.hidden_dim`）；64 维与 48 维输入同量级，
#: 小到可以在本机 CPU 上秒级跑完一个 batch
DEFAULT_GEO_HIDDEN_DIM = 64


def resolve_geometry_config(cfg) -> dict:
    """解析 ``model.geometry`` 块，训练与推理共用同一入口。

    Args:
        cfg: ``model.geometry`` 配置块；``None``（或空字典）表示未启用几何流水线。

    Returns:
        字典，包含三组键：

        * 特征计算（数据侧，同名键）：``dist_topk`` / ``smooth_kernel`` / ``velocity`` /
          ``feature_dim``（由 ``velocity`` 派生：48 或 26）；
        * 开关：``enabled``（布尔，见 :func:`data.mask_geometry.resolve_geometry_enabled`）；
        * 网络结构：``hidden_dim`` / ``conv_layers`` / ``conv_kernel_size`` /
          ``conformer_layers`` / ``conformer_heads`` / ``conformer_kernel_size`` /
          ``dropout``。

    Raises:
        ValueError: ``enabled`` 不是布尔值；或结构参数越界（``conv_layers < 1``、卷积核不是
            正奇数、``hidden_dim`` 不能被 ``conformer_heads`` 整除、``dropout`` 不在
            ``[0, 1)``）。

    Note:
        训练脚本、``src/eval/inference.py`` 与数据 loader 都从这里取配置，避免两边算出不同
        输入通道数（``velocity`` 改变维数时最容易出问题）而在 ``load_state_dict`` 才报错。
        ``hidden_dim`` 必须能被 ``conformer_heads`` 整除是 ``ConformerEncoder`` 的硬约束，
        这里提前报错，否则会在构造注意力时以 ``assert`` 形式晦涩地失败。
    """
    cfg = cfg or {}
    feature = resolve_feature_cfg(cfg)
    hidden_dim = int(cfg.get("hidden_dim", DEFAULT_GEO_HIDDEN_DIM))
    conv_layers = int(cfg.get("conv_layers", 2))
    conv_kernel = int(cfg.get("conv_kernel_size", 3))
    conformer_layers = int(cfg.get("conformer_layers", 1))
    conformer_heads = int(cfg.get("conformer_heads", 4))
    conformer_kernel = int(cfg.get("conformer_kernel_size", 5))
    dropout = float(cfg.get("dropout", 0.1))

    if conv_layers < 1:
        raise ValueError(f"model.geometry.conv_layers 必须 >= 1，实际 {conv_layers}")
    for name, kernel in (("conv_kernel_size", conv_kernel),
                         ("conformer_kernel_size", conformer_kernel)):
        # 卷积模块用左右对称 padding 保持帧数不变，偶数核会让输出错位半帧
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"model.geometry.{name} 必须是正奇数，实际 {kernel}")
    if hidden_dim < 1 or hidden_dim % conformer_heads != 0:
        raise ValueError(
            f"model.geometry.hidden_dim={hidden_dim} 必须能被 conformer_heads={conformer_heads} "
            "整除（ConformerEncoder 的 d_model % num_heads == 0 约束）"
        )
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"model.geometry.dropout 应在 [0, 1) 内，实际 {dropout}")

    return {
        "enabled": resolve_geometry_enabled(cfg),
        "dist_topk": feature["dist_topk"],
        "smooth_kernel": feature["smooth_kernel"],
        "velocity": feature["velocity"],
        "feature_dim": feature["feature_dim"],
        "hidden_dim": hidden_dim,
        "conv_layers": conv_layers,
        "conv_kernel_size": conv_kernel,
        "conformer_layers": conformer_layers,
        "conformer_heads": conformer_heads,
        "conformer_kernel_size": conformer_kernel,
        "dropout": dropout,
    }


def resolve_geo_model_params(config: dict, classification_task: str, num_classes: int) -> dict:
    """汇总 :class:`GeometryOnlyClassifier` 实际接收的构造实参。

    Args:
        config: 完整训练配置；读 ``model.geometry`` 与 ``model.classifier.clf_hidden_dim``。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        num_classes: 分类头占位维数（多任务写 18）；由调用方传，避免本模块重复维护
            ``NUM_CLASSES`` 映射表。

    Returns:
        可直接展开成 ``GeometryOnlyClassifier(**params)`` 的字典；日志与构造共用同一份，
        保证「日志里记的 == 模型真正收到的」。

    Raises:
        ValueError: ``model.geometry.enabled`` 不为真时抛出——几何流水线没有图像输入，
            关掉几何量就成了「空输入」，必须早失败。

    Note:
        ``dropout`` 只取 ``model.classifier.dropout``（缺省 0.1），几何编码器自己的 dropout
        在 ``model.geometry.dropout`` 里，两者分开：前者与其它流水线的分类头口径一致。
    """
    geometry_cfg = resolve_geometry_config((config.get("model") or {}).get("geometry"))
    if not geometry_cfg["enabled"]:
        raise ValueError(
            "img_geo 流水线需要 model.geometry.enabled: true——本流水线唯一的输入就是几何量，"
            "关掉之后模型没有任何输入"
        )
    clf_cfg = (config.get("model") or {}).get("classifier") or {}
    return {
        "num_classes": num_classes,
        "clf_hidden_dim": int(clf_cfg.get("clf_hidden_dim", 256)),
        "dropout": float(clf_cfg.get("dropout", 0.1)),
        "classification_task": classification_task,
        "geometry": geometry_cfg,
    }


def apply_geo_mode(geometry: torch.Tensor, mode: str) -> torch.Tensor:
    """按诊断开关扰动几何特征，仅供评估期使用。

    Args:
        geometry: ``[B, T, 48]``（或 ``[B, 48]``）的逐帧几何量。
        mode: ``"gt"`` 原样返回、``"zero"`` 全部置零、``"shuffle"`` 按样本整体打乱。

    Returns:
        同形状张量；``"gt"`` 时返回原对象（零拷贝）。

    Raises:
        ValueError: ``mode`` 不在 :data:`GEO_MODES` 内时抛出——拼错的诊断开关不能静默退化成
            ``"gt"``，否则会把「无扰动」的结果当成消融结果。

    Note:
        打乱只在 batch 维上置换：窗口内 T 帧的时间结构保持不变，因此打乱后仍然是一个物理上
        可能的样本序列，只是与标签对不上。这与 ``img_mask`` 的 ``mask_mode="shuffle"`` 同口径。
    """
    if mode == "gt":
        return geometry
    if mode == "zero":
        return torch.zeros_like(geometry)
    if mode == "shuffle":
        return geometry[torch.randperm(geometry.size(0), device=geometry.device)]
    raise ValueError(f"geo_mode 只能是 {list(GEO_MODES)}，实际得到: {mode!r}")


class _GeometryConvBlock(nn.Module):
    """几何序列的一层时间卷积：``Conv1d → LayerNorm → SiLU → Dropout``（帧数不变）。

    Args:
        in_dim: 输入通道数。
        out_dim: 输出通道数。
        kernel_size: 卷积核长度，必须为正奇数（对称 padding 才能保持帧数与帧对齐）。
        dropout: 块末的 dropout 概率。

    Note:
        子模块刻意命名为 ``norm``（LayerNorm），训练脚本的 ``_is_no_decay_param`` 才能把它
        的权重排除出 weight decay；否则小模型上 weight decay 会压住归一化的仿射项。
    """

    def __init__(self, in_dim: int, out_dim: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        # padding = kernel//2：核长为奇数时左右对称，输出帧数 == 输入帧数
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """单层前向：``[B, T, C_in] → [B, T, C_out]``。"""
        x = self.conv(x.transpose(1, 2))            # [B, C_out, T]
        x = self.norm(x.transpose(1, 2))            # LayerNorm 在通道维上做
        return self.dropout(self.act(x))


class GeometryEncoder(nn.Module):
    """把一窗口的逐帧几何量编码成中心帧的 ``hidden_dim`` 维向量。

    数据流::

        [B, T, 48]
         ├─ 前 44 维 → BatchNorm1d(44, affine=False) → 按存在标志置零 ┐
         └─ 后 4 维存在标志原样保留                     ┘ → concat [B, T, 48]
         → conv_layers × (Conv1d k=3 → LayerNorm → SiLU → Dropout) 48 → 64 → …
         → ConformerEncoder(d=64, layers=1, heads=4, kernel=5)
         → 中心帧读出 → [B, 64]

    Args:
        feature_dim: 输入维数，``48``（含速度）或 ``26``（不含）；默认 48。可以传别的值，
            但必须是 ``22·k + 4``（``k ∈ {1, 2}``）。
        hidden_dim: 卷积与 Conformer 的宽度，必须能被 ``conformer_heads`` 整除。
        conv_layers: 时间卷积层数（>=1）。
        conv_kernel_size: 时间卷积核长，正奇数。
        conformer_layers: Conformer 层数；``0`` 表示跳过（只留卷积）。
        conformer_heads: Conformer 注意力头数。
        conformer_kernel_size: Conformer 卷积模块的核长（奇数）。
        dropout: 卷积块与 Conformer 共用的 dropout。

    Raises:
        ValueError: ``feature_dim`` 不是 ``22·k + 4``、或 ``hidden_dim % conformer_heads != 0``
            时抛出。

    Note:
        标准化用**BatchNorm**而不是跨特征维的 LayerNorm：训练折的均值/方差作为 running stats
        存进 checkpoint，评估与跨域推理直接复用，不需要重建数据集另算统计量。
        存在标志不进 BatchNorm：它几乎恒为 1，方差接近 0，偶发缺失会被放大成极端值。

        置零放在归一化**之后**：缺失帧的静态值是 0（或待填补的占位值），先在训练统计量下
        归一化再乘 0，不会把「0 归一化后等于负均值」这种偏移喂给卷积。

        单帧窗口（``T=1``）在训练模式下需要 ``B·T > 1``，否则 BatchNorm 无法计算批次统计量；
        训练脚本的 batch_size 远大于 1，正常路径不会触发这个限制。
    """

    def __init__(
        self,
        feature_dim: int = None,
        hidden_dim: int = DEFAULT_GEO_HIDDEN_DIM,
        conv_layers: int = 2,
        conv_kernel_size: int = 3,
        conformer_layers: int = 1,
        conformer_heads: int = 4,
        conformer_kernel_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        feature_dim = int(
            geometry_feature_dim(True) if feature_dim is None else feature_dim
        )

        # 拆成「数值列」与「末尾 4 个存在标志」，数值列 = 22·k（k=1 无速度、k=2 有速度）
        value_dim = feature_dim - VALID_DIM
        if value_dim <= 0 or value_dim % STATIC_DIM or value_dim // STATIC_DIM not in (1, 2):
            raise ValueError(
                f"feature_dim={feature_dim} 不合法：应为 {STATIC_DIM}+{VALID_DIM} 或 "
                f"{2 * STATIC_DIM}+{VALID_DIM}（见 data.mask_geometry.geometry_feature_dim）"
            )
        self.feature_dim = feature_dim
        self.value_dim = value_dim
        self.velocity_repeat = value_dim // STATIC_DIM  # 1 或 2：置零掩码要覆盖的份数

        # affine=False：标准化只做减均值/除方差，不引入可学仿射参数（小模型省参数）
        self.bn = nn.BatchNorm1d(value_dim, affine=False)
        # 器官依赖表 [22, 4]（只读）：决定哪些帧的哪些特征算「有效」；persistent=False 让它
        # 不进 state_dict（可由 feature_organs() 完整重建，存进去只会让 ckpt 多一个死键）
        self.register_buffer(
            "organ_need", torch.from_numpy(feature_organs() > 0), persistent=False
        )

        # 逐层卷积：48 → hidden_dim → … → hidden_dim（每层保持帧数）
        blocks, in_dim = [], feature_dim
        for _ in range(max(int(conv_layers), 1)):
            blocks.append(
                _GeometryConvBlock(in_dim, hidden_dim, conv_kernel_size, dropout)
            )
            in_dim = hidden_dim
        self.conv = nn.Sequential(*blocks)

        # 时序建模：窗口 11 帧，一层 Conformer 就足够跨帧混合；0 层时退化为纯卷积
        self.temporal = None
        if int(conformer_layers) > 0:
            self.temporal = ConformerEncoder(
                d_model=hidden_dim,
                num_layers=int(conformer_layers),
                num_heads=int(conformer_heads),
                conv_kernel_size=conformer_kernel_size,
                dropout=dropout,
            )
        #: 输出维数（= hidden_dim），供 ``ClassificationHead`` 对齐
        self.out_dim = hidden_dim

    def _feature_valid(self, flags: torch.Tensor) -> torch.Tensor:
        """由存在标志算每个数值特征的可用掩码。

        Args:
            flags: ``[B, T, 4]`` 存在标志（1 = 该器官在该帧存在）。

        Returns:
            ``[B, T, value_dim]`` 的 0/1 张量：某特征依赖的所有器官都存在时为 1。
            后 22 列（速度）复制前 22 列的判定：速度由静态量差分而来，器官不在时同样无效。

        Note:
            依赖表来自 ``data.mask_geometry.feature_organs()``，与数据侧的 ``fill_missing``
            共用，特征顺序只在一处定义。
        """
        present = flags > 0                                        # [B, T, 4]
        # (present | ~need).all(-1)：该特征所需的每个器官都已存在
        ok = (present.unsqueeze(-2) | ~self.organ_need).all(dim=-1)  # [B, T, 22]
        return ok.to(flags.dtype).repeat(1, 1, self.velocity_repeat)

    def forward(self, geometry: torch.Tensor) -> torch.Tensor:
        """编码一个窗口的几何量。

        Args:
            geometry: ``[B, T, feature_dim]``，或 ``[B, feature_dim]``（T=1，会自动补一维）。

        Returns:
            ``[B, hidden_dim]``：中心帧的几何表示。

        Raises:
            ValueError: 最后一维不是 ``feature_dim`` 时抛出（比在 BatchNorm 里报形状错更直白）。

        Note:
            模块本身无随机性（dropout 只在 ``train()`` 下生效），因此 ``eval()`` 后同一输入
            两次前向结果逐元素相同。
        """
        if geometry.dim() == 2:
            geometry = geometry.unsqueeze(1)     # [B, D] -> [B, 1, D]
        if geometry.size(-1) != self.feature_dim:
            raise ValueError(
                f"geometry 最后一维应为 {self.feature_dim}，实际 {geometry.size(-1)}；"
                "请检查 model.geometry.velocity 与 data/mask_geometry.py 的维数定义"
            )

        values = geometry[..., : self.value_dim]
        flags = geometry[..., self.value_dim:]

        # 先按训练折统计量归一化（标志列不参与），再把「该器官不在」的特征整体置零
        values = self.bn(values.transpose(1, 2)).transpose(1, 2)
        values = values * self._feature_valid(flags)
        x = torch.cat([values, flags], dim=-1)   # [B, T, feature_dim]

        x = self.conv(x)                          # [B, T, hidden_dim]
        if self.temporal is not None:
            x = self.temporal(x)                  # Conformer 输出仍为 [B, T, hidden_dim]
        # 中心帧读出：与 ImageTemporalEncoder 同口径（T//2），几何量与图像窗口对齐
        return x[:, x.size(1) // 2]


class GeometryOnlyClassifier(nn.Module):
    """``img_geo``（G0）的模型：只用几何量的 gated 4 头分类器。

    回答的问题是「边界几何量本身含多少发音信息」，也可作特征消融的载体（``velocity``
    ``true/false``、``dist_topk`` ``1/5``）。与图像流水线模型的差别见模块说明：
    没有 ``image_encoder``、没有 ``mask_conv``、没有 ``freeze_layers``，输入是
    ``[B, T, 48]`` 而不是 ``[B, T, C, H, W]``。

    Args:
        num_classes: 与其它流水线同义；多任务模式用 18（只做占位，各头维数由
            ``ClassificationHead`` 决定）。
        clf_hidden_dim: 分类头隐层宽度。
        dropout: 分类头 dropout（几何编码器自己的 dropout 取自 ``geometry`` 块）。
        classification_task: ``""`` 为四头多任务，否则为单任务名。
        geometry: ``model.geometry`` 配置块；必须给出且 ``enabled: true``。
        **_: 吸收配置里可能残留的其它键（``img_size`` / ``mask_channels`` 等），它们对本模型
            无效；这样调用方不必额外清洗参数字典。

    Raises:
        ValueError: ``geometry`` 缺失或 ``enabled`` 不为真时抛出——本模型没有任何图像输入，
            关掉几何量等于空输入。

    Note:
        ``forward`` 保留 ``image`` 形参但完全不用它：训练/评估循环与其它流水线共用同一套调用
        形状，不必为几何流水线另写「只传几何量」的循环。``geo_mode`` 是评估期诊断开关
        （``gt`` / ``zero`` / ``shuffle``），训练时恒为 ``"gt"``。
    """

    def __init__(
        self,
        num_classes,
        clf_hidden_dim: int = 256,
        dropout: float = 0.1,
        classification_task: str = "",
        geometry=None,
        **__,
    ):
        super().__init__()
        geo_cfg = resolve_geometry_config(geometry)
        if not geo_cfg["enabled"]:
            raise ValueError(
                "GeometryOnlyClassifier 需要 model.geometry.enabled: true；"
                "几何量是本流水线唯一的输入"
            )
        self.classification_task = classification_task or ""
        self.geo_cfg = geo_cfg
        self.geometry = GeometryEncoder(
            feature_dim=geo_cfg["feature_dim"],
            hidden_dim=geo_cfg["hidden_dim"],
            conv_layers=geo_cfg["conv_layers"],
            conv_kernel_size=geo_cfg["conv_kernel_size"],
            conformer_layers=geo_cfg["conformer_layers"],
            conformer_heads=geo_cfg["conformer_heads"],
            conformer_kernel_size=geo_cfg["conformer_kernel_size"],
            dropout=geo_cfg["dropout"],
        )
        # 分类头的 dropout 与几何编码器分开取：前者属 model.classifier 的配置口径
        self.classifier = ClassificationHead(
            input_type="pooled",
            input_dim=self.geometry.out_dim,
            hidden_dim=clf_hidden_dim,
            dropout=dropout,
            classification_task=classification_task,
            num_classes=num_classes,
            gated=True,
        )
        #: 评估期诊断开关，见 :func:`apply_geo_mode`；训练时恒为 ``"gt"``
        self.geo_mode = "gt"

    def forward(self, image=None, classification_task=None, geometry=None):
        """几何量 → 中心帧编码 → 门控 4 头分类。

        Args:
            image: 保持与其它图像流水线一致的调用形状，**不被使用**（可为 ``None``）。
            classification_task: 覆盖构造时的任务（``""`` = 四头多任务）。
            geometry: ``[B, T, 48]`` 或 ``[B, 48]`` 的逐帧几何量，由数据层提供。

        Returns:
            ``{"logits": dict|Tensor, "pooled_embedding": [B, hidden_dim]}``，与
            ``ImageMultiheadClassifier.forward`` 同构，训练/评估循环可直接复用。

        Raises:
            ValueError: ``geometry`` 为 ``None`` 时抛出。数据层只在
                ``model.geometry.enabled: true`` 时才产出这个键，缺键说明配置与模型不一致——
                静默跑下去会得到「没有输入」的模型。
        """
        if geometry is None:
            raise ValueError(
                "GeometryOnlyClassifier 需要 batch['geometry']；请检查 "
                "model.geometry.enabled 与 data.train_mask / data.eval_mask 是否一致"
            )
        geometry = apply_geo_mode(geometry, self.geo_mode)

        pooled = self.geometry(geometry)
        active_task = (
            self.classification_task
            if classification_task is None
            else classification_task
        )
        logits = self.classifier(pooled, classification_task=active_task)
        return {"logits": logits, "pooled_embedding": pooled}


__all__ = [
    "GEO_MODES",
    "GeometryEncoder",
    "GeometryOnlyClassifier",
    "apply_geo_mode",
    "resolve_geo_model_params",
    "resolve_geometry_config",
]
