"""多尺度旁路接入 img_mask / fusion / contrast 的本地验证：CPU、假数据、秒级。

被验证的三条流水线在原实现里都不读 `model.image_encoder.multi_scale`：img_mask 用 `**_`
把这三个键吞掉（日志仍显示「开启」），fusion / contrast 的图像分支干脆不解析该节。本脚本
逐项确认改造后「关闭时与改动前逐字节一致、开启时第 0 步输出不变、mask 不被丢掉、优化器
分组正确」。

测试项（与 ``docs/plans/ms_all_image_encoder_plan.md`` 第 5 节对应）：

- T1 img_mask 关闭多尺度时无 ``multiscale.*``，旧权重可严格加载；
- T2 ``ResNet50MaskEncoder.forward_multiscale`` 的 ``pooled`` 等于 ``forward``（mask 非零）；
- T3 img_mask 开启后载入关闭态权重只缺 ``multiscale.*``，eval 输出逐元素相等；
- T4 mask 真的进入多尺度路径（置零前后中间层特征图/输出不同）；
- T5 ``forward_multiscale`` 的层号校验（空 / 越界 / 重复 / 非整数）；
- T6 baseline 的多尺度 checkpoint 可 ``strict=False`` 载入 img_mask（只缺 ``mask_conv``）；
  ``mask_channels == 0``（``data.add_mask: false``）时与 baseline 逐字相同、可 ``strict=True``；
- T7 三条流水线的优化器分组：``multiscale`` 参数都落在 ``image_multiscale`` 组；
- T8 fusion / contrast 关闭时键集合无 ``image_branch.multiscale.*``，开启时第 0 步等价；
- T9 contrast ``enabled: false`` 的退化路径能严格载入 baseline 的多尺度模型；
- T10 fusion 的 OGM-GE lr 调制覆盖 ``image_multiscale`` 组；
- T11 多尺度 fusion 教师能被 ``MultiDistillTeacher`` 严格加载；
- T12 非法配置：ViT / ``GeometryOnlyClassifier`` / 非法层号都明确报错；
- T13 用 ckpt 内嵌 config 重建 img_mask / fusion / contrast 并严格加载；
- T14 一步真实反传后 ``multiscale.proj`` 拿到非零梯度、loss 有限。

用法::

    conda activate rtmri
    python _tmp_verify/test_ms_pipelines.py
"""

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _tmp_verify._helpers import (  # noqa: E402
    TINY_DIM,
    build_tiny_teacher_model,
    make_image_audio,
    make_teacher_cfg,
    stub_audio_ssl_encoder,
)
from src.eval.inference import (  # noqa: E402
    _build_image_mask_model,
    _image_model_kwargs,
)
from src.models.contrastive_model import (  # noqa: E402
    AudioVisionContrastiveModel,
    ContrastImageBackbone,
    resolve_contrast_model_cfg,
)
from src.models.img_geo_model import GeometryOnlyClassifier  # noqa: E402
from src.models.img_mask_model import (  # noqa: E402
    ImageMaskMultiheadClassifier,
    ResNet50MaskEncoder,
)
from src.models.img_only_model import ImageMultiheadClassifier  # noqa: E402
from src.models.multi_distill_teacher import MultiDistillTeacher  # noqa: E402
from src.models.multimodal_fusion import (  # noqa: E402
    AudioVisionFusionModel,
    ImageBranch,
)
from src.models.multiscale import DEFAULT_MS_LAYERS, resolve_ms_layers  # noqa: E402
from train_contrast import build_optimizer as build_contrast_optimizer  # noqa: E402
from train_img_mask import (  # noqa: E402
    build_optimizer as build_mask_optimizer,
    resolve_mask_model_params,
)
from train_multimodal_fusion import (  # noqa: E402
    build_optimizer as build_fusion_optimizer,
    scaled_param_group_lr,
)

torch.manual_seed(0)
FAILS = []

#: 小图像边长：ResNet50 在 CPU 上也能秒级跑完；层 [2,4] 在 32 输入下是 4×4 与 1×1
FAKE_IMG_SIZE = 32
#: mask 通道数（= len(data.mask_values)），与真实配置一致
MASK_CHANNELS = 4
#: 多任务模式的 num_classes 占位值（与 train_img_*.NUM_CLASSES[""] 一致）
NUM_CLASSES_MULTI = 18
#: 融合/对比模型的音频窗长（与 _helpers.AUDIO_SAMPLES=640 的桩件下采样对齐）
WINDOW_FRAMES = 3


def check(name, cond, detail=""):
    """打印并记录一条断言结果。"""
    if cond:
        print(f"  [ok]   {name}")
    else:
        print(f"  [FAIL] {name} {detail}")
        FAILS.append(name)


# ---------------------------------------------------------------------------
# 构造助手
# ---------------------------------------------------------------------------

def _mask_model(multi_scale=False, **overrides) -> ImageMaskMultiheadClassifier:
    """构造不带预训练权重的 img_mask 模型（ResNet50 + 4 通道 mask）。"""
    params = dict(
        num_classes=NUM_CLASSES_MULTI,
        mask_channels=MASK_CHANNELS,
        clf_hidden_dim=16,
        dropout=0.0,
        classification_task="",
        model_name="ResNet50",
        pretrained=False,
        freeze_layers=0,
        temporal_type="none",
        multi_scale=multi_scale,
    )
    params.update(overrides)
    return ImageMaskMultiheadClassifier(**params)


def _mask_inputs(batch=2, frames=1):
    """构造 img_mask 的输入：前 3 通道灰度图 + 后 4 通道 one-hot mask。"""
    image = torch.randn(batch, frames, 3 + MASK_CHANNELS, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
    return image


def _fusion_cfg(multi_scale=None, img_size=FAKE_IMG_SIZE, model_name="ResNet50") -> dict:
    """构造极小规模 fusion/contrast 的 model 节（图像支路用 ResNet50）。"""
    img_cfg = {
        "model_name": model_name,
        "pretrained": False,
        "img_size": img_size,
        "patch_size": 16,
        "hidden_size": TINY_DIM,
        "mlp_dim": TINY_DIM * 2,
        "num_layers": 1,
        "num_heads": 4,
        "dropout": 0.0,
        "freeze_layers": 0,
    }
    if multi_scale is not None:
        img_cfg["multi_scale"] = multi_scale
    return img_cfg


def _fusion_model(multi_scale=None, image_cfg=None):
    """在音频桩件上下文内构建极小融合模型（图像支路 ResNet50）。"""
    cfg = make_teacher_cfg(fusion_type="concat", window_frames=WINDOW_FRAMES)
    cfg["model"]["image_encoder"] = image_cfg or _fusion_cfg(multi_scale)
    cfg["model"]["classifier"] = {"clf_hidden_dim": 16, "dropout": 0.0}
    return cfg, build_tiny_teacher_model(cfg)


def _head_logits(model_out) -> dict:
    """取出四头张量，便于逐元素比较（跳过 all_logits 等非张量键）。"""
    return {
        key: value
        for key, value in model_out["logits"].items()
        if torch.is_tensor(value)
    }


# ---------------------------------------------------------------------------
# T1 img_mask 关闭：键集合与改动前一致
# ---------------------------------------------------------------------------

print("T1 img_mask 关闭多尺度：无 multiscale.* 键，参数键名与改动前一致")
model_off = _mask_model(multi_scale=False)
keys_off = set(model_off.state_dict())
extra = {k for k in keys_off if k.startswith("multiscale.")}
check("关闭时没有 multiscale.* 参数", not extra, f"多出 {sorted(extra)}")
check("关闭时 multiscale 子模块为 None", model_off.multiscale is None)
check("关闭时 ms_layers 为 None", model_off.ms_layers is None)
check(
    "关闭时 mask 相关键与改动前一致",
    "image_encoder.mask_conv.weight" in keys_off,
)
# 默认值必须与显式 False 等价：旧调用方不传这三个键时不能悄悄开启
implicit_off = ImageMaskMultiheadClassifier(
    num_classes=NUM_CLASSES_MULTI,
    mask_channels=MASK_CHANNELS,
    clf_hidden_dim=16,
    dropout=0.0,
    classification_task="",
    model_name="ResNet50",
    pretrained=False,
    temporal_type="none",
)
check(
    "不传多尺度三键时默认关闭，键集合与显式 False 完全相同",
    set(implicit_off.state_dict()) == keys_off,
)


# ---------------------------------------------------------------------------
# T2 mask 编码器的 forward_multiscale 主路等于 forward
# ---------------------------------------------------------------------------

print("T2 ResNet50MaskEncoder.forward_multiscale：pooled 与 forward 逐元素相同（mask 非零）")
encoder = ResNet50MaskEncoder(pretrained=False, freeze_layers=0, mask_channels=MASK_CHANNELS)
# mask_conv 默认零初始化，这里故意给非零权重：只有 mask 真正走过卷积，两者才可能不一致
nn.init.normal_(encoder.mask_conv.weight, std=0.02)
encoder.eval()
gray = torch.randn(3, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
mask = torch.rand(3, MASK_CHANNELS, FAKE_IMG_SIZE, FAKE_IMG_SIZE).round()
with torch.no_grad():
    plain = encoder(gray, mask)
    pooled, feats = encoder.forward_multiscale(gray, mask, [2, 4])
check("pooled 形状正确", plain.shape == (3, 2048), f"{plain.shape}")
check("pooled 与 forward 逐元素相同", torch.equal(plain, pooled))
check(
    "特征图通道数与层号表对齐",
    [int(f.shape[1]) for f in feats] == [encoder.ms_stage_channels[2], encoder.ms_stage_channels[4]],
    f"{[int(f.shape[1]) for f in feats]}",
)
_, unordered = encoder.forward_multiscale(gray, mask, [4, 2])
check(
    "特征图顺序与传入顺序无关（恒按层号升序）",
    [tuple(f.shape) for f in feats] == [tuple(f.shape) for f in unordered],
)


# ---------------------------------------------------------------------------
# T3 img_mask 开启后载入关闭态权重，第 0 步输出逐元素相同
# ---------------------------------------------------------------------------

print("T3 img_mask 开启多尺度：只缺 multiscale.*，eval 输出与关闭态逐元素相等")
model_off = _mask_model(multi_scale=False).eval()
model_on = _mask_model(multi_scale=True).eval()
missing, unexpected = model_on.load_state_dict(model_off.state_dict(), strict=False)
check("没有意外键", unexpected == [], f"{sorted(unexpected)}")
check(
    "只缺 multiscale.*",
    bool(missing) and all(k.startswith("multiscale.") for k in missing),
    f"{sorted(missing)}",
)
check("默认层号解析为 ResNet50 默认值", model_on.ms_layers == DEFAULT_MS_LAYERS["ResNet50"])
image = _mask_inputs(batch=2, frames=2)
with torch.no_grad():
    out_off = model_off(image=image)
    out_on = model_on(image=image)
check(
    "pooled_embedding 逐元素相同（零初始化）",
    torch.equal(out_off["pooled_embedding"], out_on["pooled_embedding"]),
)
check(
    "四头 logits 逐元素相同（零初始化）",
    all(torch.equal(out_off["logits"][t], out_on["logits"][t]) for t in
        ("manner", "place", "voicing", "vowel_backness")),
)


# ---------------------------------------------------------------------------
# T4 mask 是否真的进入多尺度路径
# ---------------------------------------------------------------------------

print("T4 mask 进入多尺度路径（不会被 inherited forward_multiscale 悄悄丢掉）")
encoder = model_on.image_encoder
nn.init.normal_(encoder.mask_conv.weight, std=0.02)
gray = torch.randn(2, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
mask_a = torch.rand(2, MASK_CHANNELS, FAKE_IMG_SIZE, FAKE_IMG_SIZE).round()
mask_b = torch.zeros_like(mask_a)
with torch.no_grad():
    _, feats_a = encoder.forward_multiscale(gray, mask_a, model_on.ms_layers)
    _, feats_b = encoder.forward_multiscale(gray, mask_b, model_on.ms_layers)
    pooled_a, _ = encoder.forward_multiscale(gray, mask_a, model_on.ms_layers)
    pooled_b, _ = encoder.forward_multiscale(gray, mask_b, model_on.ms_layers)
check(
    "mask 置零前后 layer2 特征图不同",
    not torch.equal(feats_a[0], feats_b[0]),
)
check(
    "mask 置零前后 layer4 特征图不同",
    not torch.equal(feats_a[-1], feats_b[-1]),
)
check("mask 置零前后 pooled 不同", not torch.equal(pooled_a, pooled_b))

# 投影层也置为非零后，整体输出才可能随 mask 变化（否则残差恒为 0）
nn.init.normal_(model_on.multiscale.proj.weight, std=0.02)
model_on.eval()
image_a = torch.cat([gray.unsqueeze(1), mask_a.unsqueeze(1)], dim=2)  # [B,1,7,H,W]
image_b = torch.cat([gray.unsqueeze(1), mask_b.unsqueeze(1)], dim=2)
with torch.no_grad():
    emb_a = model_on(image=image_a)["pooled_embedding"]
    emb_b = model_on(image=image_b)["pooled_embedding"]
check("整体输出随 mask 变化", not torch.equal(emb_a, emb_b))


# ---------------------------------------------------------------------------
# T5 层号校验
# ---------------------------------------------------------------------------

print("T5 forward_multiscale 的层号校验（直接调用也要报错，不能静默截断）")
for bad in ([], [0], [5], [2.9], [True]):
    try:
        encoder.forward_multiscale(gray, mask_a, bad)
    except ValueError:
        check(f"非法层号 {bad!r} 抛 ValueError", True)
    else:
        check(f"非法层号 {bad!r} 抛 ValueError", False, "没有报错")
# mask 形参必填（故意不给默认值）：按基类习惯传两层参必须报 TypeError，
# 而不是把层号当成 mask 送进 mask_conv
try:
    encoder.forward_multiscale(gray, [2, 4])
except TypeError:
    check("按基类习惯传两层参抛 TypeError（层号不会被当成 mask）", True)
except Exception as exc:  # noqa: BLE001
    check("按基类习惯传两层参抛 TypeError（层号不会被当成 mask）", False,
          f"{type(exc).__name__}: {exc}")
else:
    check("按基类习惯传两层参抛 TypeError（层号不会被当成 mask）", False, "没有报错")
for bad in ([], [0], [5], [2, 2], ["2"], True):
    try:
        resolve_ms_layers("ResNet50", bad)
    except ValueError:
        check(f"resolve_ms_layers({bad!r}) 抛 ValueError", True)
    else:
        check(f"resolve_ms_layers({bad!r}) 抛 ValueError", False, "没有报错")


# ---------------------------------------------------------------------------
# T6 baseline 的多尺度 checkpoint 可用于 img_mask（strict=False，只缺 mask_conv）
# ---------------------------------------------------------------------------

print("T6 baseline 多尺度 ckpt → img_mask（strict=False，只缺 mask_conv）")
baseline_ms = ImageMultiheadClassifier(
    num_classes=NUM_CLASSES_MULTI,
    img_size=FAKE_IMG_SIZE,
    clf_hidden_dim=16,
    dropout=0.0,
    classification_task="",
    model_name="ResNet50",
    pretrained=False,
    freeze_layers=0,
    temporal_type="none",
    multi_scale=True,
)
missing, unexpected = model_on.load_state_dict(baseline_ms.state_dict(), strict=False)
check("没有意外键", unexpected == [], f"{sorted(unexpected)[:5]}")
check(
    "唯一缺失的是 mask_conv",
    set(missing) == {"image_encoder.mask_conv.weight"},
    f"缺 {sorted(missing)}",
)

# mask_channels == 0（data.add_mask: false）+ 多尺度：参数与 baseline 逐字相同，输出也应一致
print("T6b mask_channels == 0 + 多尺度：与 baseline 多尺度模型严格互通、输出一致")
mask_zero = ImageMaskMultiheadClassifier(
    num_classes=NUM_CLASSES_MULTI,
    mask_channels=0,
    clf_hidden_dim=16,
    dropout=0.0,
    classification_task="",
    model_name="ResNet50",
    pretrained=False,
    freeze_layers=0,
    temporal_type="none",
    multi_scale=True,
).eval()
missing, unexpected = mask_zero.load_state_dict(baseline_ms.state_dict(), strict=True)
check(
    "严格加载 baseline 多尺度权重通过（无 mask_conv、无缺键）",
    list(missing) == [] and list(unexpected) == [],
    f"missing={list(missing)[:3]} unexpected={list(unexpected)[:3]}",
)
gray_only = torch.randn(2, 2, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
baseline_ms.eval()
with torch.no_grad():
    out_baseline = baseline_ms(image=gray_only)
    out_mask_zero = mask_zero(image=gray_only)
check(
    "mask_channels == 0 时输出与 baseline 逐元素相同",
    torch.equal(out_baseline["pooled_embedding"], out_mask_zero["pooled_embedding"]),
)
check(
    "forward_multiscale 在 mask_conv 为 None 时也不报错",
    mask_zero.image_encoder.mask_conv is None
    and mask_zero(image=gray_only)["pooled_embedding"].shape == (2, 2048),
)


# ---------------------------------------------------------------------------
# T7 优化器分组
# ---------------------------------------------------------------------------

print("T7 优化器分组：multiscale 参数落在 image_multiscale 组，学习率取自 lr_image_multiscale")
MASK_CFG = {
    "model": {},
    "train": {
        "lr_image_encoder": 1e-4,
        "lr_classifier": 5e-4,
        "lr_image_multiscale": 7e-4,
        "weight_decay": 0.01,
    },
}
opt = build_mask_optimizer(model_on, MASK_CFG)
ms_groups = {g["name"]: g for g in opt.param_groups if g["name"].startswith("image_multiscale")}
ms_param_ids = {
    id(p)
    for name, p in model_on.named_parameters()
    if name.startswith("multiscale.")
}
check("存在 image_multiscale 组", bool(ms_groups), f"{sorted(g['name'] for g in opt.param_groups)}")
check(
    "所有 multiscale 参数都在 image_multiscale 组",
    ms_param_ids
    == {id(p) for g in ms_groups.values() for p in g["params"]},
)
check(
    "image_multiscale 学习率为 lr_image_multiscale",
    all(abs(g["lr"] - 7e-4) < 1e-12 for g in ms_groups.values()),
    f"{[g['lr'] for g in ms_groups.values()]}",
)

with stub_audio_ssl_encoder():
    fusion_cfg, fusion_on = _fusion_model(multi_scale={"enabled": True, "layers": [2, 4]})
    _, fusion_off = _fusion_model(multi_scale=None)
    TR_CFG = {
        "model": {},
        "train": {
            "lr_image_encoder": 1e-5,
            "lr_image_temporal": 1e-4,
            "lr_classifier": 5e-4,
            "lr_image_multiscale": 7e-4,
            "weight_decay": 0.01,
        },
    }
    opt = build_fusion_optimizer(fusion_on, TR_CFG)
    groups = {g["name"]: g for g in opt.param_groups}
    ms_ids = {
        id(p)
        for name, p in fusion_on.named_parameters()
        if name.startswith("image_branch.multiscale.")
    }
    check(
        "fusion：multiscale 参数都在 image_multiscale 组",
        bool(ms_ids)
        and ms_ids
        == {
            id(p)
            for name in ("image_multiscale_decay", "image_multiscale_no_decay")
            for p in groups.get(name, {"params": []})["params"]
        },
        f"{sorted(groups)}",
    )
    # OGM-GE 的 lr 调制必须覆盖这一组，否则图像侧的 k 只作用到编码器/时序
    with scaled_param_group_lr(opt, {"image": 0.5, "audio": 1.0}):
        scaled = {g["name"]: g["lr"] for g in opt.param_groups}
    check(
        "scaled_param_group_lr 对 image_multiscale 施加图像侧 k",
        all(abs(lr - 3.5e-4) < 1e-12 for name, lr in scaled.items()
            if name.startswith("image_multiscale")),
        f"{ {k: v for k, v in scaled.items() if k.startswith('image_multiscale')} }",
    )

    # T8 fusion 关闭时无 image_branch.multiscale.*，开启后第 0 步等价
    print("T8 fusion 关闭/开启的键集合与第 0 步等价性")
    off_keys = set(fusion_off.state_dict())
    check(
        "关闭时没有 image_branch.multiscale.* 键",
        not {k for k in off_keys if k.startswith("image_branch.multiscale.")},
    )
    check("关闭时 ImageBranch.multiscale 为 None", fusion_off.image_branch.multiscale is None)
    on_keys = set(fusion_on.state_dict())
    check(
        "开启时多出的是 image_branch.multiscale.*",
        {k for k in on_keys - off_keys}
        == {k for k in on_keys if k.startswith("image_branch.multiscale.")}
        and bool(on_keys - off_keys),
    )
    missing, unexpected = fusion_on.load_state_dict(fusion_off.state_dict(), strict=False)
    check(
        "开启后载入关闭态权重只缺 image_branch.multiscale.*",
        unexpected == [] and all(k.startswith("image_branch.multiscale.") for k in missing),
        f"unexpected={sorted(unexpected)[:3]} missing={sorted(missing)[:3]}",
    )
    fusion_off.eval()
    fusion_on.eval()
    image, audio = make_image_audio(
        batch_size=2, window_frames=WINDOW_FRAMES, img_size=FAKE_IMG_SIZE
    )
    with torch.no_grad():
        out_off = fusion_off(image=image, audio=audio)
        out_on = fusion_on(image=image, audio=audio)
    check(
        "fusion：第 0 步四头 logits 逐元素相同",
        all(
            torch.equal(out_off["logits"][t], out_on["logits"][t])
            for t in ("manner", "place", "voicing", "vowel_backness")
        ),
    )
    check(
        "fusion：fused_embedding 逐元素相同",
        torch.equal(out_off["fused_embedding"], out_on["fused_embedding"]),
    )

    # T11 多尺度 fusion 教师 → MultiDistillTeacher 严格加载
    print("T11 多尺度 fusion 教师可被 MultiDistillTeacher 严格加载")
    teacher_dir = Path(tempfile.mkdtemp())
    teacher_cfg, teacher_model = _fusion_model(
        multi_scale={"enabled": True, "layers": [2, 4], "fusion_dim": 64}
    )
    torch.save(
        {
            "fold": 1,
            "epoch": 1,
            "model_state_dict": teacher_model.state_dict(),
            "best_val_loss": 0.5,
            "config": teacher_cfg,
        },
        teacher_dir / "best_model_fold_1.pt",
    )
    teacher = MultiDistillTeacher(teacher_dir, fold_id=1)
    check("教师 meta 记录 image_multi_scale=True", teacher.meta["image_multi_scale"] is True)
    check(
        "教师图像分支带多尺度模块",
        teacher.model.image_branch.multiscale is not None
        and teacher.model.image_branch.ms_layers == (2, 4),
    )
    teacher_out = teacher(image=image, audio=audio)
    check(
        "教师前向形状正确",
        tuple(teacher_out["feature"].shape) == (2, teacher.feature_dim),
        f"{tuple(teacher_out['feature'].shape)}",
    )


# ---------------------------------------------------------------------------
# T9 / T8' contrast
# ---------------------------------------------------------------------------

print("T9 contrast：关闭时无 image_branch.multiscale.*；enabled:false 可严格载入 baseline 多尺度模型")
base_backbone = ContrastImageBackbone(_fusion_cfg(None), {"temporal_type": "none", "dropout": 0.0})
check("contrast 关闭时 multiscale 为 None", base_backbone.multiscale is None)
check(
    "contrast 关闭时 key 集合里没有任何 multiscale 参数（去 image_branch. 前缀后也没有）",
    not {k for k in base_backbone.state_dict() if "multiscale" in k},
)

# 默认配置表补齐后也必须默认关闭
resolved = resolve_contrast_model_cfg({"image_encoder": {"model_name": "ResNet50"}})
check(
    "contrast 默认配置里 multi_scale.enabled 为 False",
    resolved["image_encoder"]["multi_scale"]["enabled"] is False,
    f"{resolved['image_encoder']['multi_scale']}",
)

ms_cfg = _fusion_cfg({"enabled": True, "layers": [2, 4], "fusion_dim": 64})
ms_cfg["pretrained"] = False
contrast_backbone = ContrastImageBackbone(ms_cfg, {"temporal_type": "none", "dropout": 0.0})
check("contrast 开启后 ms_layers 解析正确", contrast_backbone.ms_layers == (2, 4))

# enabled: false 的退化路径：image_branch.* 去前缀后应严格载入 baseline 的多尺度模型。
# 去前缀之后键名就是 baseline 的键名，所以这里直接比 backbone 自己的 state_dict
baseline_ms2 = ImageMultiheadClassifier(
    num_classes=NUM_CLASSES_MULTI,
    img_size=FAKE_IMG_SIZE,
    clf_hidden_dim=16,
    dropout=0.0,
    classification_task="",
    model_name="ResNet50",
    pretrained=False,
    freeze_layers=0,
    temporal_type="none",
    multi_scale=True,
    ms_fusion_dim=64,
)
backbone_sd = contrast_backbone.state_dict()
baseline_keys = set(baseline_ms2.state_dict())
check(
    "contrast 的 image_branch 去前缀后键集合与 baseline 多尺度模型逐字相同（含 multiscale.*）",
    set(backbone_sd) == {k for k in baseline_keys if not k.startswith("classifier.")},
    f"多出 {sorted(set(backbone_sd) - baseline_keys)[:3]} "
    f"缺 {sorted({k for k in baseline_keys if not k.startswith('classifier.')} - set(backbone_sd))[:3]}",
)
# backbone 没有分类头，因此 strict=False 时唯一允许缺失的就是 classifier.*
missing, unexpected = baseline_ms2.load_state_dict(backbone_sd, strict=False)
check(
    "└ 唯一缺失的是 classifier.*",
    unexpected == [] and all(k.startswith("classifier.") for k in missing),
    f"unexpected={sorted(unexpected)[:3]} missing={sorted(missing)[:3]}",
)

# contrast 优化器分组（enabled:false 的折：没有音频教师）
print("T7' contrast 优化器分组")
contrast_cfg = make_teacher_cfg(fusion_type="concat", window_frames=WINDOW_FRAMES)
contrast_cfg["model"]["image_encoder"] = ms_cfg
contrast_cfg["model"]["classifier"] = {"clf_hidden_dim": 16, "dropout": 0.0}
contrast_cfg["model"]["contrast"] = {
    "enabled": False,
    "position": "post_temporal",
    "proj_dim": 16,
    "proj_hidden": 16,
    "dropout": 0.0,
}

contrast_model = AudioVisionContrastiveModel(
    num_classes=NUM_CLASSES_MULTI,
    model_cfg=contrast_cfg["model"],
    classification_task="",
)
copt = build_contrast_optimizer(
    contrast_model,
    {
        "model": {},
        "train": {
            "lr_image_encoder": 1e-5,
            "lr_image_temporal": 1e-4,
            "lr_classifier": 5e-4,
            "lr_image_multiscale": 8e-4,
            "weight_decay": 0.01,
        },
    },
)
cgroups = {g["name"]: g for g in copt.param_groups}
cms_ids = {
    id(p) for name, p in contrast_model.named_parameters() if name.startswith("image_branch.multiscale.")
}
check(
    "contrast：multiscale 参数都在 image_multiscale 组",
    bool(cms_ids)
    and cms_ids
    == {
        id(p)
        for name in ("image_multiscale_decay", "image_multiscale_no_decay")
        for p in cgroups.get(name, {"params": []})["params"]
    },
    f"{sorted(cgroups)}",
)
check(
    "contrast：image_multiscale 学习率为 lr_image_multiscale",
    all(abs(g["lr"] - 8e-4) < 1e-12 for n, g in cgroups.items() if n.startswith("image_multiscale")),
)

# contrast 开启多尺度后，第 0 步与关闭态等价（只比 pooled 图像表征，避免依赖音频教师）
print("T8' contrast 开启多尺度后第 0 步图像表征不变")
contrast_backbone_ms = ContrastImageBackbone(ms_cfg, {"temporal_type": "none", "dropout": 0.0})
contrast_backbone_off = ContrastImageBackbone(
    _fusion_cfg(None), {"temporal_type": "none", "dropout": 0.0}
)
missing, unexpected = contrast_backbone_ms.load_state_dict(
    contrast_backbone_off.state_dict(), strict=False
)
contrast_backbone_ms.eval()
contrast_backbone_off.eval()
with torch.no_grad():
    seq_on = contrast_backbone_ms.encode_sequence(image)
    seq_off = contrast_backbone_off.encode_sequence(image)
check(
    "contrast：开启后只缺 multiscale.*",
    unexpected == [] and all(k.startswith("multiscale.") for k in missing),
    f"{sorted(missing)[:3]}",
)
check("contrast：第 0 步 encode_sequence 逐元素相同", torch.equal(seq_on, seq_off))


# ---------------------------------------------------------------------------
# T12 非法配置
# ---------------------------------------------------------------------------

print("T12 非法配置明确报错")
for label, builder in (
    ("fusion ImageBranch（ViT）",
     lambda: ImageBranch(_fusion_cfg({"enabled": True}, model_name="vit"), {"temporal_type": "none"})),
    ("contrast ContrastImageBackbone（ViT）",
     lambda: ContrastImageBackbone(_fusion_cfg({"enabled": True}, model_name="vit"),
                                   {"temporal_type": "none"})),
):
    try:
        builder()
    except NotImplementedError:
        check(f"{label} 开启多尺度抛 NotImplementedError", True)
    except Exception as exc:  # noqa: BLE001
        check(f"{label} 开启多尺度抛 NotImplementedError", False, f"{type(exc).__name__}: {exc}")
    else:
        check(f"{label} 开启多尺度抛 NotImplementedError", False, "没有报错")


def _geo_only_multi_scale():
    """构造 G0 模型并尝试开启多尺度（G0 没有图像编码器，必须报错）。"""
    return GeometryOnlyClassifier(
        num_classes=NUM_CLASSES_MULTI,
        clf_hidden_dim=16,
        dropout=0.0,
        classification_task="",
        geometry={"mode": "only"},
        multi_scale=True,
    )


try:
    _geo_only_multi_scale()
except ValueError:
    check("GeometryOnlyClassifier 开启多尺度抛 ValueError", True)
except Exception as exc:  # noqa: BLE001
    check("GeometryOnlyClassifier 开启多尺度抛 ValueError", False, f"{type(exc).__name__}: {exc}")
else:
    check("GeometryOnlyClassifier 开启多尺度抛 ValueError", False, "没有报错")


# ---------------------------------------------------------------------------
# T13 用 ckpt 内嵌 config 重建并严格加载
# ---------------------------------------------------------------------------

print("T13 用 ckpt 内嵌 config 重建三类模型并严格加载")

# img_mask：训练侧 resolve_mask_model_params 与推理侧 _build_image_mask_model 必须同构
mask_config = {
    "model": {
        "image_encoder": {
            "model_name": "ResNet50",
            "pretrained": False,
            "img_size": FAKE_IMG_SIZE,
            "multi_scale": {"enabled": True, "layers": [2, 4], "fusion_dim": 64},
        },
        "classifier": {"clf_hidden_dim": 16},
        "image_temporal": {"temporal_type": "none"},
        "geometry": {"mode": "none"},
    },
    "data": {"classification_task": "", "mask_values": [1, 2, 3, 4], "add_mask": True},
    "train": {},
}
train_params = resolve_mask_model_params(mask_config, "")
trained = ImageMaskMultiheadClassifier(**train_params)
rebuilt = _build_image_mask_model(mask_config, "", torch.device("cpu"))
check(
    "推理侧重建设出同构模型（严格加载通过）",
    rebuilt.load_state_dict(trained.state_dict(), strict=True) is not None,
)
check(
    "推理侧 ms_layers 与训练侧一致",
    rebuilt.ms_layers == trained.ms_layers == (2, 4),
    f"{rebuilt.ms_layers} vs {trained.ms_layers}",
)
check(
    "推理侧 _image_model_kwargs 也解析出多尺度三键",
    _image_model_kwargs(mask_config, "")["ms_layers"] == (2, 4),
)

# fusion / contrast：ckpt 里存的 model 配置直接交给构造函数
with stub_audio_ssl_encoder():
    fusion_saved_cfg = make_teacher_cfg(fusion_type="concat", window_frames=WINDOW_FRAMES)
    fusion_saved_cfg["model"]["image_encoder"] = _fusion_cfg(
        {"enabled": True, "layers": [1, 2, 4], "fusion_dim": 64}
    )
    fusion_saved_cfg["model"]["classifier"] = {"clf_hidden_dim": 16, "dropout": 0.0}
    built = build_tiny_teacher_model(fusion_saved_cfg)
    rebuilt = AudioVisionFusionModel(
        num_classes=NUM_CLASSES_MULTI,
        model_cfg=fusion_saved_cfg["model"],
        classification_task="",
    )
    check(
        "fusion：ckpt config 重建后严格加载通过",
        rebuilt.load_state_dict(built.state_dict(), strict=True) is not None,
    )
    check("fusion：层号一致", rebuilt.image_branch.ms_layers == (1, 2, 4))

with stub_audio_ssl_encoder():
    rebuilt_contrast = AudioVisionContrastiveModel(
        num_classes=NUM_CLASSES_MULTI,
        model_cfg=contrast_cfg["model"],
        classification_task="",
    )
check(
    "contrast：ckpt config 重建后严格加载通过",
    rebuilt_contrast.load_state_dict(contrast_model.state_dict(), strict=True) is not None,
)
check("contrast：层号一致", rebuilt_contrast.image_branch.ms_layers == (2, 4))


# ---------------------------------------------------------------------------
# T14 多尺度参数真的收到梯度（真实一步优化）
# ---------------------------------------------------------------------------

print("T14 一步优化后多尺度参数有非零梯度、loss 有限")


def _one_step_grads(model, loss_inputs) -> tuple[float, dict]:
    """跑一步前向 + 反传，返回 (loss 标量, {参数名: |grad| 之和)。"""
    model.zero_grad(set_to_none=True)
    out = model(**loss_inputs)
    loss = out["logits"]["manner"].sum() + out["logits"]["place"].sum()
    loss = loss + out["logits"]["voicing"].sum() + out["logits"]["vowel_backness"].sum()
    loss.backward()
    grads = {
        name: float(param.grad.abs().sum())
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return float(loss), grads


mask_ms = _mask_model(multi_scale=True)
mask_ms.train()
mask_loss, mask_grads = _one_step_grads(mask_ms, {"image": _mask_inputs(batch=2, frames=1)})
check("img_mask：loss 有限", mask_loss == mask_loss and abs(mask_loss) != float("inf"))
check(
    "img_mask：multiscale.proj 拿到非零梯度",
    mask_grads.get("multiscale.proj.weight", 0.0) > 0,
    f"{mask_grads.get('multiscale.proj.weight')}",
)

with stub_audio_ssl_encoder():
    _, fusion_ms = _fusion_model(multi_scale={"enabled": True, "layers": [2, 4]})
    fusion_ms.train()
    image, audio = make_image_audio(
        batch_size=2, window_frames=WINDOW_FRAMES, img_size=FAKE_IMG_SIZE
    )
    fusion_loss, fusion_grads = _one_step_grads(
        fusion_ms, {"image": image, "audio": audio}
    )
check("fusion：loss 有限", fusion_loss == fusion_loss and abs(fusion_loss) != float("inf"))
check(
    "fusion：image_branch.multiscale.proj 拿到非零梯度",
    fusion_grads.get("image_branch.multiscale.proj.weight", 0.0) > 0,
    f"{fusion_grads.get('image_branch.multiscale.proj.weight')}",
)


print()
if FAILS:
    print(f"失败 {len(FAILS)} 项：{FAILS}")
    sys.exit(1)
print("全部通过")
