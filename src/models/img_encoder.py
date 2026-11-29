import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import ViT
from torchvision.models import ViT_B_16_Weights, vit_b_16
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.models import ResNet18_Weights, resnet18

#: ResNet 系列「层号 → 输出通道数」，层号从 1 开始（``1..4`` = ``layer1..layer4``）。
#: 层号与 ``freeze_layers`` 的计数不同：后者把 stem 算作第 1 个 stage。
#: 这张表同时被 ``src/models/multiscale.py`` 当「哪些编码器支持多尺度」的白名单用。
MS_STAGE_CHANNELS = {
    "ResNet50": {1: 256, 2: 512, 3: 1024, 4: 2048},
    "ResNet18": {1: 64, 2: 128, 3: 256, 4: 512},
}


def _freeze(module):
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


class FrozenStageMixin:
    def _init_freezing(self):
        self._frozen_stages = []
        self._fully_frozen = False

    def _freeze_stage(self, module):
        _freeze(module)
        self._frozen_stages.append(module)

    def train(self, mode=True):
        super().train(False if self._fully_frozen else mode)
        for stage in self._frozen_stages:
            stage.eval()
        return self


def _resnet_forward_multiscale(resnet, image, layers):
    """按层号手工展开 ResNet 前向，额外收集中间层特征图。

    Args:
        resnet: torchvision 的 ResNet 主干（``fc`` 已被调用方换成 ``Identity``）。
        image: ``[N, 3, H, W]`` 输入。
        layers: 要收集的层号序列，元素必须是 ``int`` 且在 ``1..4`` 内；可乱序、可迭代对象。

    Returns:
        ``(pooled, feats)``：``pooled`` 为 ``[N, 2048]`` / ``[N, 512]`` 的池化特征，与
        ``resnet(image)`` 逐元素相同；``feats`` 为按层号升序排列的特征图列表，
        每项 ``[N, C, H, W]``。

    Raises:
        ValueError: ``layers`` 为空、含非 ``int``（含 ``bool``）、或层号越界时抛出。

    Note:
        手工展开是为了在 ``layer1..4`` 之间取特征图。取值顺序与
        ``torchvision.models.resnet.ResNet.forward`` 完全一致（conv1 → bn1 → relu →
        maxpool → layer1..4 → avgpool → fc），因此主路输出不会因为这次展开而漂移。
        校验与 ``resolve_ms_layers`` 同口径，但这里不依赖调用方先校验（它会自己被
        ``img_organ`` 直接调用）。
    """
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

    x = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(image))))

    collected = {}
    for layer_idx, stage in enumerate(stages, start=1):
        x = stage(x)
        # 只留被选中的层，其余层的特征图不驻留内存（128 输入的 layer3 已是 8×8×1024）
        if layer_idx in wanted:
            collected[layer_idx] = x

    pooled = torch.flatten(resnet.avgpool(x), 1)

    # 按层号升序返回：融合时靠这个顺序对齐各层的通道数
    return pooled, [collected[layer_idx] for layer_idx in wanted]


def _raise_multiscale_unsupported(model_name):
    """ViT 系列请求多尺度时的统一报错（未实现，不静默降级）。

    Args:
        model_name: 编码器名，用于拼错误信息。

    Raises:
        NotImplementedError: 恒抛出。

    Note:
        ViT 版本还要处理 patch token 还原成 H×W 与剔除 CLS token，并决定中间层是否过
        ``ln``；这些语义没定下来之前不给半成品实现。
    """
    raise NotImplementedError(
        f"多尺度特征目前只支持 {sorted(MS_STAGE_CHANNELS)}（ResNet 系列），"
        f"实际 model_name={model_name!r}。ViT 系列需要另外处理 patch token 还原，未实现。"
    )


class MRIViTEncoder(FrozenStageMixin, nn.Module):
    def __init__(self, img_size=128, patch_size=16, hidden_size=768,
                 mlp_dim=3072, num_layers=12, num_heads=12,
                 dropout_rate=0.1, use_cls_pos_embed=False,
                 freeze_layers=0, **_):
        super().__init__()
        self._init_freezing()
        self.output_dim = hidden_size
        self.vit = ViT(
            in_channels=3, img_size=(img_size, img_size),
            patch_size=(patch_size, patch_size), hidden_size=hidden_size,
            mlp_dim=mlp_dim, num_layers=num_layers, num_heads=num_heads,
            proj_type="conv", classification=False,
            dropout_rate=dropout_rate, spatial_dims=2,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.use_cls_pos_embed = use_cls_pos_embed
        if use_cls_pos_embed:
            self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_size))
            nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)
        self._apply_freezing(int(freeze_layers))

    def _apply_freezing(self, n):
        blocks = list(self.vit.blocks)
        if n < -1 or n > len(blocks):
            raise ValueError(f"vit freeze_layers must be -1 or 0..{len(blocks)}")
        if n == -1:
            self._fully_frozen = True
            _freeze(self)
        elif n > 0:
            self._freeze_stage(self.vit.patch_embedding)
            self.cls_token.requires_grad = False
            if self.use_cls_pos_embed:
                self.cls_pos_embed.requires_grad = False
            for block in blocks[:n]:
                self._freeze_stage(block)

    def forward(self, image, return_hidden_states=False):
        x = self.vit.patch_embedding(image)
        cls = self.cls_token
        if self.use_cls_pos_embed:
            cls = cls + self.cls_pos_embed
        x = torch.cat((cls.expand(x.size(0), -1, -1), x), dim=1)
        hidden = []
        for block in self.vit.blocks:
            x = block(x)
            hidden.append(x)
        pooled = self.vit.norm(x)[:, 0, :]
        return (pooled, hidden) if return_hidden_states else pooled

    def forward_multiscale(self, image, layers):
        """多尺度前向；本编码器不支持，恒抛 ``NotImplementedError``。"""
        _raise_multiscale_unsupported("vit")


class ViTBaseEncoder(FrozenStageMixin, nn.Module):
    output_dim = 768

    def __init__(self, pretrained=True, freeze_layers=0, **_):
        super().__init__()
        self._init_freezing()        
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        self.vit = vit_b_16(weights=weights)
        self._apply_freezing(int(freeze_layers))

    def _apply_freezing(self, n):
        blocks = list(self.vit.encoder.layers.children())
        if n < -1 or n > len(blocks):
            raise ValueError(f"ViT-Base freeze_layers must be -1 or 0..{len(blocks)}")
        if n == -1:
            self._fully_frozen = True
            _freeze(self)
        elif n > 0:
            self._freeze_stage(self.vit.conv_proj)
            self.vit.class_token.requires_grad = False
            self.vit.encoder.pos_embedding.requires_grad = False
            for block in blocks[:n]:
                self._freeze_stage(block)

    def forward(self, image, return_hidden_states=False):
        if image.shape[-2:] != (224, 224):
            image = F.interpolate(image, (224, 224), mode="bilinear", align_corners=False)
        x = self.vit._process_input(image)
        x = torch.cat((self.vit.class_token.expand(x.size(0), -1, -1), x), dim=1)
        pooled = self.vit.encoder(x)[:, 0, :]
        return (pooled, []) if return_hidden_states else pooled

    def forward_multiscale(self, image, layers):
        """多尺度前向；本编码器不支持，恒抛 ``NotImplementedError``。"""
        _raise_multiscale_unsupported("ViT-Base")


class ResNet50Encoder(FrozenStageMixin, nn.Module):
    output_dim = 2048
    #: 多尺度层号 → 该层输出通道数（见 :data:`MS_STAGE_CHANNELS`）
    ms_stage_channels = MS_STAGE_CHANNELS["ResNet50"]

    def __init__(self, pretrained=True, freeze_layers=0, **_):
        super().__init__()
        self._init_freezing()        
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.resnet = resnet50(weights=weights)
        self.resnet.fc = nn.Identity()
        self._apply_freezing(int(freeze_layers))

    def _apply_freezing(self, n):
        stem = nn.Sequential(self.resnet.conv1, self.resnet.bn1,
                             self.resnet.relu, self.resnet.maxpool)
        stages = [stem, self.resnet.layer1, self.resnet.layer2,
                  self.resnet.layer3, self.resnet.layer4]
        if n < -1 or n > len(stages):
            raise ValueError(f"ResNet50 freeze_layers must be -1 or 0..{len(stages)}")
        if n == -1:
            self._fully_frozen = True
            _freeze(self)
        else:
            for stage in stages[:n]:
                self._freeze_stage(stage)

    def forward(self, image, return_hidden_states=False):
        pooled = self.resnet(image)
        return (pooled, []) if return_hidden_states else pooled

    def forward_multiscale(self, image, layers):
        """逐帧编码并返回池化特征 + 指定中间层的特征图。

        Args:
            image: ``[N, 3, H, W]`` 灰度图（复制成 3 通道，与 baseline 一致）。
            layers: 层号序列，元素在 ``1..4`` 内，通常来自 ``resolve_ms_layers``；
                顺序无所谓，返回值恒按层号升序。

        Returns:
            ``(pooled, feats)``：``pooled`` 为 ``[N, 2048]``，与 ``forward(image)`` 逐元素
            相同；``feats`` 为 ``[N, C, H, W]`` 列表，128 输入下 ``layer2`` 是
            ``[N, 512, 16, 16]``、``layer4`` 是 ``[N, 2048, 4, 4]``。

        Note:
            主干各 stage 的冻结状态与 ``forward`` 完全一致（同一批子模块），所以
            ``freeze_layers`` 的语义不变；若整个编码器都被冻结，特征图不带梯度，
            融合模块也就拿不到梯度，属于该配置下的预期行为。
        """
        return _resnet_forward_multiscale(self.resnet, image, layers)


class ResNet18Encoder(FrozenStageMixin, nn.Module):
    output_dim = 512
    #: 多尺度层号 → 该层输出通道数（见 :data:`MS_STAGE_CHANNELS`）
    ms_stage_channels = MS_STAGE_CHANNELS["ResNet18"]

    def __init__(self, pretrained=True, freeze_layers=0, **_):
        super().__init__()
        self._init_freezing()        
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = resnet18(weights=weights)
        self.resnet.fc = nn.Identity()
        self._apply_freezing(int(freeze_layers))

    def _apply_freezing(self, n):
        stem = nn.Sequential(self.resnet.conv1, self.resnet.bn1,
                             self.resnet.relu, self.resnet.maxpool)
        stages = [stem, self.resnet.layer1, self.resnet.layer2,
                  self.resnet.layer3, self.resnet.layer4]
        if n < -1 or n > len(stages):
            raise ValueError(f"ResNet18 freeze_layers must be -1 or 0..{len(stages)}")
        if n == -1:
            self._fully_frozen = True
            _freeze(self)
        else:
            for stage in stages[:n]:
                self._freeze_stage(stage)

    def forward(self, image, return_hidden_states=False):
        pooled = self.resnet(image)
        return (pooled, []) if return_hidden_states else pooled

    def forward_multiscale(self, image, layers):
        """逐帧编码并返回池化特征 + 指定中间层的特征图。

        Args:
            image: ``[N, 3, H, W]`` 灰度图（复制成 3 通道，与 baseline 一致）。
            layers: 层号序列，元素在 ``1..4`` 内，通常来自 ``resolve_ms_layers``；
                顺序无所谓，返回值恒按层号升序。

        Returns:
            ``(pooled, feats)``：``pooled`` 为 ``[N, 512]``，与 ``forward(image)`` 逐元素
            相同；``feats`` 为 ``[N, C, H, W]`` 列表，128 输入下 ``layer2`` 是
            ``[N, 128, 16, 16]``、``layer4`` 是 ``[N, 512, 4, 4]``。

        Note:
            冻结语义与 :meth:`ResNet50Encoder.forward_multiscale` 相同。
        """
        return _resnet_forward_multiscale(self.resnet, image, layers)


def build_image_encoder(model_name="vit", **kwargs):
    encoders = {"vit": MRIViTEncoder, "ViT-Base": ViTBaseEncoder,
                "ResNet50": ResNet50Encoder, "ResNet18": ResNet18Encoder}
    if model_name not in encoders:
        raise ValueError(f"Unknown model_name {model_name!r}; choose from {list(encoders)}")
    return encoders[model_name](**kwargs)
