"""img baseline 的多尺度特征融合：取编码器多个中间层一起送进分类头。

「多尺度」在本项目里的含义是**多个中间层**（不同感受野 / 不同分辨率），不是把图像缩放成
多个分辨率重复前向。融合结构::

    每个选中层 → 1×1 conv 到 D → GroupNorm
              → 上采样到最大分辨率 → 逐元素相加
              → 3×3 depthwise conv + 1×1 conv + GroupNorm + GELU   ← fuse_map 的输出
              → 全局平均池化 → Linear(D → encoder_dim)，零初始化

融合结果与原 baseline 的池化特征**残差相加**，所以主干特征的语义不变，输出维度也不变，
下游的 Conformer / 分类头 / 蒸馏学生维度都不用改。

职责：
    - 上层：解析配置里的层号（:func:`resolve_ms_layers`、:data:`DEFAULT_MS_LAYERS`）；
    - 下层：融合模块本体（:class:`MultiScaleFusion`），并额外暴露 ``fuse_map``，
      供以融合特征图为输入的后续结构（如器官 masked pooling）复用。

非职责：
    - 不提取层特征：那是各编码器的 ``forward_multiscale``（见 ``src/models/img_encoder.py``）；
    - 不做时序聚合与分类（见 ``src/models/img_only_model.py``）；
    - 不做多分辨率输入。

支持范围：只支持 ResNet 系列（ResNet50 / ResNet18）。ViT 系列还要处理 patch token 还原与
CLS 剔除，暂未实现——传进来会抛 ``NotImplementedError`` 而不是静默降级成 baseline。

层次：模型层，只依赖 torch 与 ``img_encoder`` 的层号→通道数表。线程/生命周期：纯
``nn.Module``，无可变全局状态。
"""

import torch.nn as nn
import torch.nn.functional as F

from src.models.img_encoder import MS_STAGE_CHANNELS

#: 各编码器系列的默认选中层，层号从 1 开始。
#: ResNet 的 1..4 对应 ``layer1..layer4``（stem 之后每段一个），128 输入下分别是
#: 32×32 / 16×16 / 8×8 / 4×4；默认 [2, 4] 即 16×16 与 4×4，融合图 16×16，
#: 每格对应 8×8 像素。细结构（软腭、舌尖）不够用时改用 [1, 2, 4]（融合图 32×32）。
DEFAULT_MS_LAYERS = {
    "ResNet50": (2, 4),
    "ResNet18": (2, 4),
}


def resolve_ms_layers(model_name: str, layers=None) -> tuple:
    """把配置里的层号解析成合法、去重、升序的实际层号。

    Args:
        model_name: 编码器名，取值见 ``build_image_encoder``（``ResNet50`` / ``ResNet18`` /
            ``vit`` / ``ViT-Base``）。
        layers: ``None`` 表示取该系列的默认层号（:data:`DEFAULT_MS_LAYERS`）；否则为层号
            序列（list 或 tuple），元素必须是 ``int``，层号从 1 开始。空列表不是合法配置，
            会报错——避免「写了 layers: [] 却悄悄回退到默认值」这种静默行为。

    Returns:
        升序 tuple，元素在当前编码器的合法层号范围内，可直接按顺序取特征图。

    Raises:
        NotImplementedError: ``model_name`` 不在支持范围内（当前只支持 ResNet 系列）。
        ValueError: ``layers`` 不是 list/tuple、元素不是 int、为空、有重复、或层号越界。

    Note:
        层号与 ``freeze_layers`` 的计数**不同**：后者把 stem 算作第 1 个 stage，所以
        ``freeze_layers=2`` 冻结的是 stem + ``layer1``；本函数的 2 指的是 ``layer2``。
    """
    stage_channels = MS_STAGE_CHANNELS.get(model_name)
    if stage_channels is None:
        raise NotImplementedError(
            f"多尺度特征目前只支持 {sorted(MS_STAGE_CHANNELS)}（ResNet 系列），"
            f"实际 model_name={model_name!r}。ViT 系列需要另外处理 patch token 还原，未实现。"
        )

    # 未指定层号：用该系列的默认取值（ResNet 一律 [2, 4]）
    if layers is None:
        return tuple(DEFAULT_MS_LAYERS[model_name])

    # 标量（含 numpy 整数）或其它类型都不接受：层号必须是显式列表，便于日志逐项可读
    if not isinstance(layers, (list, tuple)):
        raise ValueError(
            f"multi_scale.layers 必须是层号列表或 null，实际得到: {layers!r}"
        )

    max_layer = max(stage_channels)
    resolved = []
    for item in layers:
        # bool 是 int 的子类，必须显式排除，否则 True 会被当成层号 1
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"multi_scale.layers 的元素必须是整数层号，实际得到: {item!r}")
        if item < 1 or item > max_layer:
            raise ValueError(
                f"multi_scale.layers 的层号必须在 [1, {max_layer}] 内，实际得到: {item}"
            )
        if item in resolved:
            raise ValueError(f"multi_scale.layers 存在重复层号: {item}")
        resolved.append(item)

    if not resolved:
        raise ValueError("multi_scale.layers 不能是空列表；不想要多尺度请把 enabled 设为 false")

    # 统一升序：forward_multiscale 按该顺序返回特征图，融合时靠它对齐通道数
    return tuple(sorted(resolved))


def resolve_ms_config(ms_cfg, model_name: str) -> dict:
    """把 ``model.image_encoder.multi_scale`` 整节解析成模型的多尺度实参。

    训练脚本（``train_img_baseline.resolve_model_params``）与推理脚本
    （``src.eval.inference._image_model_kwargs``）共用本函数：两边都从 ckpt 里的同一份
    config 重建模型，只要走同一个解析入口，就不可能一边开、一边关（那种偏差会让严格加载
    报缺 ``multiscale.*``，且只在评估阶段才暴露）。

    Args:
        ms_cfg: ``multi_scale`` 节的字典；整节缺失时传 ``None`` 或 ``{}``。
        model_name: 编码器名，用于在开启时校验层号（只支持 ResNet 系列）。

    Returns:
        与 :class:`ImageMultiheadClassifier` 形参同名的三个键：
        ``{"multi_scale": bool, "ms_layers": tuple | None, "ms_fusion_dim": int}``。
        关闭时 ``ms_layers`` 为 ``None``，模型就不会创建任何新参数。

    Raises:
        NotImplementedError: ``enabled`` 为真但 ``model_name`` 不是 ResNet 系列。
        ValueError: ``layers`` 非法（空 / 越界 / 重复 / 非 int）。

    Note:
        只在开启时才解析层号：关闭时即使留着历史遗留的 ``layers`` 也不会报错，否则旧配置
        里残留一个越界层号会把整条 baseline 卡死。
    """
    cfg = ms_cfg or {}
    enabled = bool(cfg.get("enabled", False))
    return {
        "multi_scale": enabled,
        "ms_layers": resolve_ms_layers(model_name, cfg.get("layers")) if enabled else None,
        "ms_fusion_dim": int(cfg.get("fusion_dim", 256)),
    }


def _pick_groups(dim: int) -> int:
    """为 GroupNorm 选一个能整除 ``dim`` 的分组数（优先 32，逐级退化到 1）。

    Args:
        dim: 归一化的通道数，必须 > 0。

    Returns:
        32 / 16 / 8 / 4 / 2 / 1 中第一个能整除 ``dim`` 的数。

    Note:
        默认 ``fusion_dim=256`` 命中 32（每组 8 通道）。之所以不硬编码 32，是因为
        ``fusion_dim`` 是可配的，除不尽会被 ``nn.GroupNorm`` 在构造期直接抛错。
    """
    for groups in (32, 16, 8, 4, 2):
        if dim % groups == 0:
            return groups
    return 1


class _LateralBlock(nn.Module):
    """单层的侧向投影：1×1 conv 把该层通道数压到 ``fusion_dim``，再 GroupNorm。

    1×1 卷积只改通道数、不改分辨率，所以后面可以放心用双线性上采样对齐到融合分辨率。

    Note:
        子模块刻意命名为 ``conv`` / ``norm``：``train_img_baseline._is_no_decay_param``
        按参数名里的 ``norm.weight`` 判定不做权重衰减，这个名字让权重自动落进 no_decay 组。
    """

    def __init__(self, in_channels: int, out_dim: int):
        """构建侧向投影。

        Args:
            in_channels: 该层特征图的通道数（ResNet50 的 layer2 为 512、layer4 为 2048）。
            out_dim: 统一投影后的通道宽度，即融合图的通道数 ``D``。

        Note:
            conv 不带 bias：紧随其后的 GroupNorm 有可学习的 shift，偏置是冗余参数。
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_dim, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(_pick_groups(out_dim), out_dim)

    def forward(self, x):
        """``[N, in_channels, H, W]`` → ``[N, out_dim, H, W]``（分辨率不变）。"""
        return self.norm(self.conv(x))


class _FuseBlock(nn.Module):
    """融合图的细化：3×3 深度可分离卷积 → 1×1 卷积 → GroupNorm → GELU。

    如果只做「1×1 conv → 相加 → GAP」，空间融合几乎不起作用，等价于各层分别池化后相加；
    加一层 3×3 才能让相邻位置的证据互相调制（软腭、舌尖这类细结构就靠这一步）。
    深度可分离是省参数的选择：D=256 时 3×3 常规卷积要 590K 参数，可分离只要 2.3K + 65K。
    """

    def __init__(self, out_dim: int):
        """构建细化卷积。

        Args:
            out_dim: 融合图通道数 ``D``；深度卷积按通道独立，所以 ``groups=out_dim``。

        Note:
            ``norm`` 命名与 :class:`_LateralBlock` 一致，蹭 ``_is_no_decay_param`` 的
            ``norm.weight`` 规则，不进 weight decay。
        """
        super().__init__()
        self.dw = nn.Conv2d(
            out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False
        )
        self.pw = nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(_pick_groups(out_dim), out_dim)
        self.act = nn.GELU()

    def forward(self, x):
        """``[N, out_dim, H, W]`` → 同形状的细化特征图。"""
        return self.act(self.norm(self.pw(self.dw(x))))


class MultiScaleFusion(nn.Module):
    """多层特征图融合为一路池化特征（与原池化特征残差相加使用）。

    前向分两步，对外分别暴露：

    - :meth:`fuse_map`：多层特征图 → ``[N, fusion_dim, H_max, W_max]`` 融合图；
    - :meth:`forward`：``fuse_map`` + 全局平均池化 + 线性投影 → ``[N, out_dim]``。

    需要融合图本身的下游结构（例如器官 masked pooling）直接用 ``fuse_map``，不必重算。

    Attributes:
        out_dim: 输出特征维度，必须等于编码器的 ``output_dim``（ResNet50 为 2048、
            ResNet18 为 512），否则残差相加时形状不匹配。
        fusion_dim: 融合图的通道宽度 ``D``。
        lateral: 每层一个 :class:`_LateralBlock`，顺序与构造时的 ``in_channels`` 一致。
        fuse: 融合后的细化卷积，见 :class:`_FuseBlock`。
        proj: GAP 之后的线性投影，**权重与偏置都零初始化**：模块刚建好时它对残差和贡献恒
            为 0，模型逐元素等价于 baseline（与 oracle 流水线的 ``mask_conv`` 同一思路）。
    """

    def __init__(self, in_channels, out_dim: int, fusion_dim: int = 256):
        """构建融合模块。

        Args:
            in_channels: 各选中层的通道数列表，顺序必须与调用 ``forward`` /
                ``fuse_map`` 时传入的特征图顺序一致（层号升序）。
            out_dim: 输出特征维度，取编码器的 ``output_dim``。
            fusion_dim: 融合图的通道宽度 ``D``，默认 256。ResNet50 + 层 [2, 4] 时整个
                模块约 1.25M 参数（侧向 0.66M + 细化 0.07M + 投影 0.52M）。

        Raises:
            ValueError: ``in_channels`` 为空时（没有任何层可融合，属于配置错误）。
        """
        super().__init__()
        channels = [int(c) for c in in_channels]
        if not channels:
            raise ValueError("MultiScaleFusion 需要至少一层输入特征")

        self.out_dim = int(out_dim)
        self.fusion_dim = int(fusion_dim)
        self.lateral = nn.ModuleList(
            [_LateralBlock(c, self.fusion_dim) for c in channels]
        )
        self.fuse = _FuseBlock(self.fusion_dim)

        # 零初始化：训练起点与 baseline 逐元素相同，之后再由梯度决定要不要用多尺度特征
        self.proj = nn.Linear(self.fusion_dim, self.out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def fuse_map(self, feats):
        """把多层特征图融成一张特征图（全局池化之前）。

        Args:
            feats: 特征图列表 ``[[N, C_i, H_i, W_i], ...]``，顺序与构造时的
                ``in_channels`` 一致；``C_i`` 必须对得上，否则 1×1 卷积会报形状错。

        Returns:
            ``[N, fusion_dim, H_max, W_max]``，其中 ``H_max/W_max`` 取输入里的最大空间
            尺寸（层号越小分辨率越高，所以通常是第一层）。

        Raises:
            ValueError: 特征图个数与构造时的层数不一致时抛出。

        Note:
            上采样用双线性 + ``align_corners=False``（与评测 / 推理里其它插值保持同一约定）。
        """
        if len(feats) != len(self.lateral):
            raise ValueError(
                f"MultiScaleFusion 需要 {len(self.lateral)} 层特征图，实际传入 {len(feats)} 层"
            )

        # 目标分辨率取输入里的最大空间尺寸：浅层（层号小）分辨率最高，融合图以它为准
        size = (
            max(int(f.shape[-2]) for f in feats),
            max(int(f.shape[-1]) for f in feats),
        )

        fused = None
        for lateral, feat in zip(self.lateral, feats):
            proj = lateral(feat)
            # 只有和融合分辨率不同的层才需要插值，省掉最大那层的无谓拷贝
            if proj.shape[-2:] != size:
                proj = F.interpolate(
                    proj, size=size, mode="bilinear", align_corners=False
                )
            fused = proj if fused is None else fused + proj

        return self.fuse(fused)

    def forward(self, feats):
        """多层特征图 → ``[N, out_dim]`` 池化特征（零初始化起点）。

        Args:
            feats: 同 :meth:`fuse_map`。

        Returns:
            ``[N, out_dim]``；模块刚建好（未训练）时恒为全 0 向量，因此残差相加不改变原
            baseline 的输出。
        """
        fused = self.fuse_map(feats)
        pooled = F.adaptive_avg_pool2d(fused, 1).flatten(1)  # [N, fusion_dim]
        return self.proj(pooled)
