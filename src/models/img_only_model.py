import torch.nn as nn

from src.models.img_encoder import build_image_encoder
from src.models.classifier import ClassificationHead
from src.models.conformer_encoder import ConformerEncoder
from src.models.multiscale import MultiScaleFusion, resolve_ms_layers


class ImageTemporalEncoder(nn.Module):
    """Temporal module between the shared spatial encoder and the classifier.

    Input: [B, T, D] -> Output: [B, D] (center-frame readout).
    - temporal_type="conformer": ConformerEncoder over the T frames.
    - temporal_type="none": identity (center readout only), == single-frame baseline.
    """

    def __init__(
        self,
        d_model: int,
        temporal_type: str = "none",
        conformer_layers: int = 2,
        conformer_heads: int = 8,
        conv_kernel_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.temporal_type = temporal_type
        self.encoder = None
        if temporal_type == "conformer":
            self.encoder = ConformerEncoder(
                d_model=d_model,
                num_layers=conformer_layers,
                num_heads=conformer_heads,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
            )
        elif temporal_type != "none":
            raise ValueError(
                f"Unsupported temporal_type={temporal_type!r}. "
                "Expected 'none' or 'conformer'."
            )

    def forward(self, x):
        # 输入: [B, T, D]（T = 帧数，D = 图像特征维度）
        if self.encoder is not None:
            x = self.encoder(x)  # conformer 输出仍为 [B, T, D]
        # 中心帧读出：取时序维度中间帧 -> [B, D]
        return x[:, x.size(1) // 2]


class ImageMultiheadClassifier(nn.Module):
    """图像编码器 + （可选）多尺度旁路 → 时序模块 → 池化后的 gated 四头分类器。

    数据流::

        [B, T, 3, H, W] → 逐帧编码 → [B*T, D] → (恢复 [B, T, D]) → temporal → classifier

    ``multi_scale=True`` 时，逐帧编码额外走编码器的 ``forward_multiscale``，把若干中间层
    融合成一路特征**残差相加**到池化特征上（见 :class:`src.models.multiscale.MultiScaleFusion`）。
    融合分支的最后一层线性是零初始化的，所以刚开启时模型输出与关闭时逐元素相同，等价于
    「以 baseline 权重热启动」；输出维度也不变，时序模块与分类头不受影响。

    Args:
        num_classes: 分类头输出维度；多任务模式传 18（只用其占位，各头维度由
            :class:`ClassificationHead` 自己决定）。
        img_size: 输入边长；ResNet 系列直接吃该分辨率，ViT-Base 内部会插值到 224。
        patch_size: ``vit``（MONAI）的 patch 边长，仅 ``model_name="vit"`` 时生效。
        hidden_size: ``vit`` 的隐层宽度，即其 ``output_dim``。
        mlp_dim: ``vit`` 的 FFN 宽度。
        clf_hidden_dim: 分类头隐层宽度。
        num_layers: ``vit`` 的 block 数。
        num_heads: ``vit`` 的注意力头数。
        dropout: 编码器 dropout 与分类头 dropout 共用该取值。
        classification_task: "" 为四头多任务，否则为单任务名。
        model_name: ``vit`` / ``ViT-Base`` / ``ResNet50`` / ``ResNet18``。
        pretrained: 是否加载 ImageNet / torchvision 预训练权重。
        freeze_layers: 冻结前 n 个 stage（把 stem 算作第 1 个）；``-1`` 整体冻结。
        temporal_type: ``none``（单帧基线，中心帧读出）或 ``conformer``。
        conformer_layers: Conformer 层数，``temporal_type="conformer"`` 时生效。
        conformer_heads: Conformer 注意力头数。
        conv_kernel_size: Conformer 卷积模块的 kernel 边长。
        multi_scale: 是否启用多尺度旁路。默认关闭，关闭时不创建任何新参数，旧 checkpoint
            的键集合与加载行为保持原样。
        ms_layers: 要融合的层号（层号从 1 开始）；``None`` 表示用该编码器系列的默认值
            （ResNet 为 ``[2, 4]``）。仅 ``multi_scale=True`` 时解析与校验。
        ms_fusion_dim: 融合图的通道宽度，默认 256。

    Raises:
        NotImplementedError: ``multi_scale=True`` 但 ``model_name`` 不是 ResNet 系列
            （ViT 的多尺度尚未实现）。
        ValueError: ``ms_layers`` 为空 / 越界 / 重复时由 :func:`resolve_ms_layers` 抛出。

    Note:
        ``multi_scale=True`` 且编码器被完全冻结（``freeze_layers=-1``）时，层特征不带梯度，
        多尺度旁路就退化成「冻结特征上的可训练卷积 + 线性头」：``proj`` 仍有梯度并会被更新，
        侧向层与融合层在第一步时梯度恰为 0（因为 ``proj`` 是零初始化），之后随 ``proj`` 变为
        非零而开始收到梯度。该组合不报错，但不能当作「多尺度无效」的对照。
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
        model_name: str = "vit",
        pretrained: bool = True,
        freeze_layers: int = 0,
        temporal_type: str = "none",
        conformer_layers: int = 2,
        conformer_heads: int = 8,
        conv_kernel_size: int = 5,
        multi_scale: bool = False,
        ms_layers=None,
        ms_fusion_dim: int = 256,
    ):
        """构建编码器、（可选）多尺度旁路、时序模块与分类头；参数含义见类 docstring。"""
        super().__init__()
        self.classification_task = classification_task or ""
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

        # 多尺度旁路：关闭时 multiscale 为 None，模型结构 / 参数键名与改动前完全一致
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

    def forward(self, image, classification_task=None):
        """逐帧编码 → 时序聚合 → 四头（或单头）分类。

        Args:
            image: ``[B, C, H, W]``（单帧）或 ``[B, T, C, H, W]``（多帧窗口）。
            classification_task: 覆盖构造时的 ``classification_task``；``None`` 表示用
                ``self.classification_task``。

        Returns:
            ``{"logits": 分类头输出, "pooled_embedding": [B, D]}``；``logits`` 在多任务
            下是 dict（含四个头 + ``all_logits`` / ``classification_task``），单任务下是
            ``[B, num_classes]`` 的 Tensor。
        """
        # 兼容单帧 [B, C, H, W] 与多帧 [B, T, C, H, W] 输入
        if image.dim() == 4:
            image = image.unsqueeze(1)  # [B, C, H, W] -> [B, 1, C, H, W]
        B, T, C, H, W = image.shape
        flat = image.reshape(B * T, C, H, W)  # 展平帧维度

        if self.multiscale is None:
            # 原路径：只取编码器的池化特征
            feats = self.image_encoder(flat)  # [B*T, D]
        else:
            # 多尺度路径：主干池化特征 + 若干中间层融合出的特征（残差相加，零初始化）
            pooled, ms_feats = self.image_encoder.forward_multiscale(flat, self.ms_layers)
            feats = pooled + self.multiscale(ms_feats)

        feats = self.norm(feats).reshape(B, T, -1)  # 恢复时序维度 -> [B, T, D]
        pooled = self.temporal(feats)  # 时序聚合(中心帧读出) -> [B, D]
        active_task = (
            self.classification_task
            if classification_task is None
            else classification_task
        )
        logits = self.classifier(pooled, classification_task=active_task)  # 多任务: dict[头名, [B, C_i]]；单任务: [B, C]
        return {"logits": logits, "pooled_embedding": pooled}
