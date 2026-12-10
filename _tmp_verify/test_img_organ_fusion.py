"""`img_organ` 三模态改造（音频 + 几何量支线）的本地冒烟：假数据、CPU、秒级。

覆盖 `docs/plans/img_organ_audio_geo_plan.md` 第 6 节的模型/训练层测试项：

- T1 向后兼容：两条支线关闭时参数键与改造前一致，旧 state_dict 严格加载，返回新增键齐全；
- T2 通道无关：7 通道与 3 通道输入输出逐元素相同（支线全开也一样）；
- T3 零初始化残差：`geo_fusion` 全零时输出等于无几何支线的同权模型，非零后必须变化；
- T4 融合形状：concat → 2·fusion_dim、gated → fusion_dim，与 `fused_dim` 一致；
- T5 缺输入/非法诊断开关必须响亮失败；
- T6 梯度：音频支线第 0 步就有梯度；几何编码器在 `geo_fusion` 全零时梯度为 0；
- T7 单模态诊断：置空某一路后 logits 必须变化，无该支线时报错；
- T8 优化器分组：新参数落在预期组，未知前缀报错；
- T9 ckpt 往返 + 评估端接入：`image_organ` 族识别、动态必需模态、严格加载；
- T10 验证循环口径：`evaluate_organ` 在纯图像模型上与 baseline `evaluate` 数值一致，
  带音频的模型也能跑通（不静默退化成图像指标）。

用法::

    conda activate rtmri
    python _tmp_verify/test_img_organ_fusion.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.inference import (  # noqa: E402
    _load_state,
    _build_image_organ_model,
    _required_eval_modalities,
    _resolve_model_family,
)
from src.models.img_organ_model import (  # noqa: E402
    ImageOrganMultiheadClassifier,
    resolve_organ_fusion_cfg,
)
from train_img_baseline import evaluate as baseline_evaluate  # noqa: E402
from train_img_baseline import build_loss_from_config  # noqa: E402
from train_img_organ import (  # noqa: E402
    _extra_modalities_on_device,
    build_optimizer_organ,
    evaluate_organ,
    evaluate_segmentation,
    geo_fusion_norm,
    resolve_organ_model_params,
    resolve_organ_required_modalities,
)
from _tmp_verify._helpers import AUDIO_SAMPLES, TINY_DIM, stub_audio_ssl_encoder  # noqa: E402

#: 假数据边长；32 在 CPU 上跑 ResNet50 秒级
TINY_IMG = 32
#: 几何量维数（data/mask_geometry.py 的 22 静态 + 22 速度 + 4 存在标志）
GEO_DIM = 48
#: 图像窗口帧数（几何编码器的时序建模至少需要 2 帧才有意义）
TINY_FRAMES = 3

_TASKS = ("manner", "place", "voicing", "vowel_backness")


# ---------------------------------------------------------------------------
# 构造助手
# ---------------------------------------------------------------------------

def _audio_cfg() -> dict:
    """极小音频支线配置：注意力池化 + 桩件骨干（不联网、不读 HF 权重）。"""
    return {
        "backbone": {
            "model_name": "facebook/wav2vec2-base",
            "freeze_feature_extractor": True,
            "freeze_transformer_layers": 0,
            "attn_dim": 16,
            "dropout": 0.0,
        },
        "encoder": {"encoder_type": "attention"},
    }


def _geo_cfg(mode: str = "fuse") -> dict:
    """几何支线配置；`hidden_dim` 必须能被 `conformer_heads` 整除。"""
    return {
        "mode": mode,
        "dist_topk": 5,
        "smooth_kernel": [0.25, 0.5, 0.25],
        "velocity": True,
        "hidden_dim": TINY_DIM,
        "conv_layers": 1,
        "conv_kernel_size": 3,
        "conformer_layers": 1,
        "conformer_heads": 4,
        "conformer_kernel_size": 5,
        "dropout": 0.0,
    }


def _organ_kwargs(audio: bool = False, geometry: bool = False, **overrides) -> dict:
    """`ImageOrganMultiheadClassifier` 的最小实参（CPU、无预训练、32×32）。"""
    kwargs = {
        "num_classes": 18,
        "img_size": TINY_IMG,
        "model_name": "ResNet50",
        "pretrained": False,
        "freeze_layers": 0,
        "temporal_type": "none",
        "clf_hidden_dim": 16,
        "dropout": 0.0,
        "classification_task": "",
        "multi_scale": True,
        "ms_layers": [2, 4],
        "ms_fusion_dim": TINY_DIM,
        "organ_pooling": True,
        "detach_maps": False,
        "organ_fusion": {"enabled": audio, "fusion_type": "concat",
                         "fusion_dim": TINY_DIM, "dropout": 0.0},
        "audio": _audio_cfg() if audio else None,
        "geometry": _geo_cfg("fuse" if geometry else "none"),
    }
    kwargs.update(overrides)
    return kwargs


def _image(frames: int = TINY_FRAMES, channels: int = 7, batch: int = 2) -> torch.Tensor:
    """随机图像窗口 `[B,T,C,H,W]`；后 4 通道是随机器官 one-hot 的量级即可。"""
    return torch.randn(batch, frames, channels, TINY_IMG, TINY_IMG)


def _audio(batch: int = 2) -> torch.Tensor:
    """随机波形 `[B,L]`，长度让桩件骨干切出 2 帧。"""
    return torch.randn(batch, AUDIO_SAMPLES)


def _geometry(batch: int = 2, frames: int = TINY_FRAMES) -> torch.Tensor:
    """随机几何量 `[B,T,48]`；取值只需有限、无 NaN。"""
    return torch.randn(batch, frames, GEO_DIM)


def _tiny_config(geometry_mode: str = "fuse", audio: bool = True) -> dict:
    """可被 `_build_image_organ_model` / `resolve_organ_required_modalities` 消费的配置。"""
    fusion_cfg = {"enabled": audio, "fusion_type": "concat",
                  "fusion_dim": TINY_DIM, "dropout": 0.0}
    return {
        "experiment_name": "img_organ_audio_geo",
        "data": {
            "dataset": "USC-annot-16",
            "root": "data/USC-annot-16",
            "phonemic_table": "data/Phonemic_Table.xlsx",
            "classification_task": None,
            "window_frames": TINY_FRAMES,
            "fps": 15,
            "audio_sample_rate": 16000,
            "n_splits": 5,
            "unseen_speakers": ["sub023", "sub028", "sub043", "sub061"],
            "unseen_task_types": ["topic"],
            "add_mask": True,
            "mask_values": [1, 2, 3, 4],
            "modalities": {
                "train": ["image", "mask"] + (["audio"] if audio else []),
                "val": ["image", "mask"] + (["audio"] if audio else []),
                "eval": ["image"]
                + (["audio"] if audio else [])
                + (["mask"] if geometry_mode != "none" else []),
            },
        },
        "model": {
            "image_encoder": {
                "model_name": "ResNet50",
                "pretrained": False,
                "img_size": TINY_IMG,
                "freeze_layers": 0,
                "patch_size": 16,
                "hidden_size": 768,
                "mlp_dim": 3072,
                "num_layers": 12,
                "num_heads": 12,
                "dropout": 0.0,
                "multi_scale": {"enabled": True, "layers": [2, 4], "fusion_dim": TINY_DIM},
            },
            "image_temporal": {"temporal_type": "none", "dropout": 0.0},
            "classifier": {"clf_hidden_dim": 16, "dropout": 0.0},
            "organ": {"organ_pooling": True, "detach_maps": False, "eps": 1.0e-3,
                      "names": ["tongue", "velum", "upper_lips", "lower_lips"]},
            "organ_fusion": fusion_cfg,
            "audio_backbone": _audio_cfg()["backbone"],
            "audio_encoder": _audio_cfg()["encoder"],
            "geometry": _geo_cfg(geometry_mode),
        },
        "train": {"epochs": 1, "batch_size": 2, "num_workers": 0,
                  "lr_classifier": 1e-3, "lr_image_encoder": 1e-3,
                  "lr_image_multiscale": 1e-3, "lr_organ": 1e-3,
                  "lr_image_temporal": 1e-3, "lr_geometry": 1e-3,
                  "lr_audio_backbone": 1e-4, "lr_audio_encoder": 1e-3, "lr_fusion": 1e-3,
                  "weight_decay": 0.0, "grad_clip": 0.5},
        "loss": {"lambda_contrast": 0.0, "contrast_loss_name": None,
                 "use_class_weights": False, "bce_pos_weight": False,
                 "lambda_manner": 1.0, "lambda_place": 1.0, "lambda_voicing": 1.0,
                 "lambda_vowel_backness": 1.0, "lambda_seg": 0.5, "seg_dice_weight": 1.0},
        "paths": {"checkpoint_dir": "./checkpoints", "log_dir": "./logs"},
    }


# ---------------------------------------------------------------------------
# T1：向后兼容
# ---------------------------------------------------------------------------

def test_backward_compatibility() -> None:
    """两条支线全关时，参数键与改造前一致，返回字典新增键齐全。"""
    torch.manual_seed(0)
    model = ImageOrganMultiheadClassifier(**_organ_kwargs()).eval()

    keys = list(model.state_dict())
    for prefix in ("audio_branch.", "fusion.", "geometry.", "geo_fusion."):
        assert not any(k.startswith(prefix) for k in keys), f"关闭时不应建 {prefix}* 参数"
    assert model.fused_dim == model.image_encoder.output_dim
    assert model.audio_branch is None and model.fusion is None and model.geometry is None
    assert not hasattr(model, "geo_mode"), "无几何支线时不应定义 geo_mode（评估端用 hasattr 判断）"

    x = _image(channels=7)
    with torch.no_grad():
        out = model(x)
    assert out["pooled_audio"] is None
    assert torch.equal(out["pooled_embedding"], out["fused_embedding"])
    assert torch.equal(out["pooled_embedding"], out["pooled_img"]), "无音频时融合特征就是图像特征"
    print("[PASS] T1 关闭支线时参数键与行为均与改造前一致")


# ---------------------------------------------------------------------------
# T2：3 通道 vs 7 通道
# ---------------------------------------------------------------------------

def test_channel_agnostic() -> None:
    """7 通道（训练期）与 3 通道（推理期）输入必须给出逐元素相同的输出。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(1)
        model = ImageOrganMultiheadClassifier(
            **_organ_kwargs(audio=True, geometry=True)
        ).eval()
        seven = _image(channels=7)
        three = seven[:, :, :3].clone()
        audio, geo = _audio(), _geometry()
        with torch.no_grad():
            out7 = model(seven, audio=audio, geometry=geo)
            out3 = model(three, audio=audio, geometry=geo)
    for task in _TASKS:
        assert torch.allclose(out7["logits"][task], out3["logits"][task], atol=1e-6), task
    print("[PASS] T2 7 通道与 3 通道输入输出一致（支线全开）")


# ---------------------------------------------------------------------------
# T3：几何零初始化残差
# ---------------------------------------------------------------------------

def test_zero_init_geo_residual() -> None:
    """`geo_fusion` 全零时输出等于无几何支线的同权模型；权重非零后必须变化。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(2)
        with_geo = ImageOrganMultiheadClassifier(
            **_organ_kwargs(audio=True, geometry=True)
        ).eval()
        no_geo = ImageOrganMultiheadClassifier(
            **_organ_kwargs(audio=True, geometry=False)
        ).eval()
        # 除几何支线外的所有参数都应被完整覆盖（strict=False 只允许缺几何那一路）
        geo_keys = ("geometry.", "geo_fusion.")
        shared_state = {
            k: v for k, v in with_geo.state_dict().items() if not k.startswith(geo_keys)
        }
        missing, unexpected = no_geo.load_state_dict(shared_state, strict=False)
        assert not unexpected, f"多出未预期键：{unexpected[:5]}"
        assert not missing, f"除几何支线外不应缺参数：{missing[:5]}"

        image, audio, geo = _image(), _audio(), _geometry()
        with torch.no_grad():
            ref = no_geo(image, audio=audio)["logits"]["manner"]
            got = with_geo(image, audio=audio, geometry=geo)["logits"]["manner"]
            assert torch.allclose(ref, got, atol=1e-6), "零初始化下几何支线不应改变输出"

            # 人为让支线非零：输出必须变化，否则说明接上了却没被用
            with torch.no_grad():
                with_geo.geo_fusion.weight.normal_(std=0.1)
            shifted = with_geo(image, audio=audio, geometry=geo)["logits"]["manner"]
    assert not torch.allclose(ref, shifted, atol=1e-6), "非零几何残差必须改变输出"
    print("[PASS] T3 几何残差零初始化等价 / 非零后生效")


# ---------------------------------------------------------------------------
# T4：融合形状
# ---------------------------------------------------------------------------

def test_fusion_shapes() -> None:
    """concat → 2·fusion_dim，gated → fusion_dim，且与 `fused_dim` 一致。"""
    with stub_audio_ssl_encoder():
        for fusion_type, factor in (("concat", 2), ("gated", 1)):
            torch.manual_seed(3)
            model = ImageOrganMultiheadClassifier(
                **_organ_kwargs(
                    audio=True,
                    organ_fusion={"enabled": True, "fusion_type": fusion_type,
                                  "fusion_dim": TINY_DIM, "dropout": 0.0},
                )
            ).eval()
            assert model.fusion.output_dim == TINY_DIM * factor, fusion_type
            assert model.fused_dim == TINY_DIM * factor, fusion_type
            with torch.no_grad():
                out = model(_image(), audio=_audio())
            assert out["pooled_embedding"].shape == (2, TINY_DIM * factor), fusion_type
    print("[PASS] T4 concat/gated 的输出维度与 fused_dim 一致")


# ---------------------------------------------------------------------------
# T5：缺输入与非法开关
# ---------------------------------------------------------------------------

def _expect_value_error(fn, needle: str) -> None:
    """断言 `fn()` 抛 ValueError 且信息含 `needle`。"""
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), f"报错信息应提到 {needle!r}，实际：{exc}"
        return
    raise AssertionError(f"应当抛出含 {needle!r} 的 ValueError")


def test_missing_inputs_fail_loudly() -> None:
    """缺音频/几何量、或诊断开关对该模型无意义时，必须报错而不是静默退化。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(4)
        full = ImageOrganMultiheadClassifier(**_organ_kwargs(audio=True, geometry=True)).eval()
        _expect_value_error(lambda: full(_image()), "batch['audio']")
        _expect_value_error(lambda: full(_image(), audio=_audio()), "batch['geometry']")
        _expect_value_error(
            lambda: full(_image(), audio=_audio(), geometry=_geometry(),
                         force_drop_modality="mask"),
            "force_drop_modality",
        )

    torch.manual_seed(5)
    plain = ImageOrganMultiheadClassifier(**_organ_kwargs()).eval()
    _expect_value_error(lambda: plain(_image(), force_drop_modality="audio"), "没有音频分支")
    _expect_value_error(lambda: plain(_image(), force_drop_modality="geometry"), "没有几何支线")
    print("[PASS] T5 缺输入与非法诊断开关都会响亮失败")


# ---------------------------------------------------------------------------
# T6：梯度
# ---------------------------------------------------------------------------

def test_step0_gradients() -> None:
    """第 0 步：音频支线有梯度；`geo_fusion` 有梯度，几何编码器梯度和为 0。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(6)
        model = ImageOrganMultiheadClassifier(**_organ_kwargs(audio=True, geometry=True))
        model.train()
        out = model(_image(), audio=_audio(), geometry=_geometry())
        loss = sum(out["logits"][task].sum() for task in _TASKS)
        loss.backward()

    geo_weight = model.geometry.conv[0].conv.weight.grad
    assert geo_weight is not None, "几何编码器应拿到梯度张量"
    assert geo_weight.abs().max().item() == 0.0, "零初始化残差下几何编码器梯度应为 0"
    assert model.geo_fusion.weight.grad.abs().max().item() > 0.0, "geo_fusion 必须有梯度"
    assert model.audio_branch.backbone.proj.weight.grad is not None, "音频支线必须有梯度"
    assert model.fusion.img_proj[1].weight.grad is not None, "融合模块必须有梯度"
    print("[PASS] T6 第 0 步梯度分配符合零初始化残差的预期")


# ---------------------------------------------------------------------------
# T7：单模态诊断
# ---------------------------------------------------------------------------

def test_force_drop_modality() -> None:
    """置空任一路后 logits 必须变化；三路都能独立置空。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(7)
        model = ImageOrganMultiheadClassifier(**_organ_kwargs(audio=True, geometry=True)).eval()
        image, audio, geo = _image(), _audio(), _geometry()
        with torch.no_grad():
            base = model(image, audio=audio, geometry=geo)["logits"]["manner"]
            with torch.no_grad():
                model.geo_fusion.weight.normal_(std=0.1)  # 让几何支线有非零贡献
            base = model(image, audio=audio, geometry=geo)["logits"]["manner"]
            dropped = {
                name: model(
                    image, audio=audio, geometry=geo, force_drop_modality=name
                )["logits"]["manner"]
                for name in ("image", "audio", "geometry")
            }
    for name, logits in dropped.items():
        assert not torch.allclose(base, logits, atol=1e-6), f"置空 {name} 后结果必须变化"
    print("[PASS] T7 三路单模态诊断都能改变预测")


# ---------------------------------------------------------------------------
# T8：优化器分组
# ---------------------------------------------------------------------------

def test_optimizer_groups() -> None:
    """新参数落在预期组；未知前缀直接报错（不默默归入编码器组）。"""
    with stub_audio_ssl_encoder():
        torch.manual_seed(8)
        model = ImageOrganMultiheadClassifier(**_organ_kwargs(audio=True, geometry=True))
        optimizer = build_optimizer_organ(model, _tiny_config())

    owner = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            owner[id(param)] = group["name"]

    expected = {
        "audio_branch.backbone.proj.weight": "audio_backbone_decay",
        "fusion.img_proj.1.weight": "fusion_decay",
        "geo_fusion.weight": "geometry_decay",
        "geometry.conv.0.conv.weight": "geometry_decay",
        "organ.proj.weight": "organ_decay",
        "multiscale.proj.weight": "image_multiscale_decay",
    }
    for name, param in model.named_parameters():
        if name in expected:
            assert owner[id(param)] == expected[name], (
                f"{name} 应在 {expected[name]} 组，实际 {owner[id(param)]}"
            )
    # 音频/融合/几何参数绝不能出现在编码器组里
    encoder_group = next(g for g in optimizer.param_groups if g["name"] == "image_encoder_decay")
    encoder_params = {id(p) for p in encoder_group["params"]}
    for name, param in model.named_parameters():
        if name.startswith(("audio_branch.", "fusion.", "geometry.", "geo_fusion.")):
            assert id(param) not in encoder_params, f"{name} 被错误归入编码器组"

    # 未知前缀：塞一个假子模块进去必须炸（参数名不能带点，只能挂在子模块上）
    mystery = torch.nn.Module()
    mystery.weight = torch.nn.Parameter(torch.zeros(1))
    model.add_module("mystery", mystery)
    _expect_value_error(lambda: build_optimizer_organ(model, _tiny_config()), "没有对应的优化器组")
    print("[PASS] T8 优化器分组覆盖新参数，且未知前缀会报错")


# ---------------------------------------------------------------------------
# T9：ckpt 往返 + 评估端接入
# ---------------------------------------------------------------------------

def test_ckpt_and_inference() -> None:
    """ckpt 重建后严格加载；族识别、动态必需模态与训练侧自检口径一致。"""
    cfg = _tiny_config(geometry_mode="fuse", audio=True)
    with stub_audio_ssl_encoder():
        model = _build_image_organ_model(cfg, "", torch.device("cpu"))
        state = model.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_model_fold_1.pt"
            torch.save({"fold": 1, "epoch": 1, "model_state_dict": state, "config": cfg}, ckpt)
            reloaded = _build_image_organ_model(cfg, "", torch.device("cpu"))
            _load_state(reloaded, torch.load(ckpt, weights_only=False)["model_state_dict"],
                        "image_organ")

    family = _resolve_model_family(cfg, Path("checkpoints/img_organ_audio_geo/best_model.pt"))
    assert family == "image_organ", f"应判成 image_organ，实际 {family}"
    assert _required_eval_modalities(cfg, "image_organ") == {"image", "audio", "mask"}
    assert _required_eval_modalities(_tiny_config("none", audio=True), "image_organ") == {
        "image", "audio"
    }
    assert _required_eval_modalities(_tiny_config("fuse", audio=False), "image_organ") == {
        "image", "mask"
    }
    assert _required_eval_modalities(_tiny_config("none", audio=False), "image_organ") == {"image"}

    # 训练脚本的模态自检必须与评估端同口径
    required = resolve_organ_required_modalities(_tiny_config("fuse", audio=True))
    assert required["train"] == {"image", "mask", "audio"}
    assert required["eval"] == {"image", "mask", "audio"}
    assert resolve_organ_required_modalities(_tiny_config("none", audio=True))["eval"] == {
        "image", "audio"
    }
    # 模型参数解析：关闭音频时 audio 为 None，几何配置逐项透传
    params = resolve_organ_model_params(_tiny_config("fuse", audio=False), "")
    assert params["audio"] is None and params["organ_fusion"]["enabled"] is False
    assert params["geometry"]["mode"] == "fuse"
    print("[PASS] T9 ckpt 往返 / 族识别 / 动态必需模态均符合约定")


# ---------------------------------------------------------------------------
# T10：验证循环口径
# ---------------------------------------------------------------------------

def _fake_loader(batches: int, audio: bool, geometry: bool):
    """造 `batches` 个假 batch 的 loader；键按开关给，模拟数据层产物。"""
    data = []
    for _ in range(batches):
        labels = {
            "manner": torch.randint(0, 6, (2,)),
            "place": torch.randint(0, 7, (2,)),
            "voicing": torch.randint(0, 2, (2,)),
            "vowel_backness": torch.randint(0, 2, (2, 3)).float(),
        }
        batch = {"image": _image(channels=7), "labels": labels}
        if audio:
            batch["audio"] = _audio()
        if geometry:
            batch["geometry"] = _geometry()
        data.append(batch)
    return data


def test_evaluate_organ() -> None:
    """纯图像模型上 `evaluate_organ` 与 baseline `evaluate` 数值一致；带音频也跑得通。"""
    cfg = _tiny_config("none", audio=False)
    criterion = build_loss_from_config(cfg, torch.device("cpu"))

    torch.manual_seed(9)
    plain = ImageOrganMultiheadClassifier(**_organ_kwargs()).eval()
    loader = _fake_loader(2, audio=False, geometry=False)
    ref = baseline_evaluate(plain, loader, criterion, torch.device("cpu"), name="val")
    got = evaluate_organ(plain, loader, criterion, torch.device("cpu"), name="val")
    assert abs(ref["loss"] - got["loss"]) < 1e-6, (ref["loss"], got["loss"])
    assert abs(ref["f1"]["mean"] - got["f1"]["mean"]) < 1e-9, (ref["f1"], got["f1"])

    with stub_audio_ssl_encoder():
        torch.manual_seed(10)
        full = ImageOrganMultiheadClassifier(
            **_organ_kwargs(audio=True, geometry=True)
        ).eval()
        full_loader = _fake_loader(2, audio=True, geometry=True)
        full_log = evaluate_organ(full, full_loader, criterion, torch.device("cpu"), name="val")
        seg_log = evaluate_segmentation(
            full, full_loader, torch.device("cpu"), max_batches=1
        )
    assert set(full_log["f1"]) >= {"mean", "manner", "place", "voicing", "vowel_backness"}
    assert "seg_dice_hard" in seg_log, "带音频的模型也必须能算验证硬 Dice"
    assert torch.isnan(torch.tensor(geo_fusion_norm(plain))), "无几何支线的 geo_fusion_norm 应为 NaN"
    assert not torch.isnan(torch.tensor(geo_fusion_norm(full))), "有几何支线时应给出有限值"
    print("[PASS] T10 evaluate_organ 与 baseline 对齐，带音频/几何的验证也能跑通")


def main() -> int:
    """跑全部断言，任一失败即返回非零退出码。"""
    test_backward_compatibility()
    test_channel_agnostic()
    test_zero_init_geo_residual()
    test_fusion_shapes()
    test_missing_inputs_fail_loudly()
    test_step0_gradients()
    test_force_drop_modality()
    test_optimizer_groups()
    test_ckpt_and_inference()
    test_evaluate_organ()
    print("\n[test_img_organ_fusion] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
