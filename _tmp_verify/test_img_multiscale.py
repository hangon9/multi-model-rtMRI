"""img baseline 多尺度特征（阶段 0）的本地验证：CPU、假数据、秒级。

只覆盖 ResNet 系列——ViT 的多尺度按设计未实现，这里断言它会明确报错而不是静默降级。
测试项与 ``docs/plans/img_organ_plan.md`` 第 1.5 节逐条对应：

- T1 关闭多尺度时参数键名与改动前一致（旧权重可严格加载）；
- T2 每个 ResNet 编码器的 ``forward_multiscale`` 主路输出等于 ``forward``；
- T3 开启后可载入 baseline 权重（只缺 ``multiscale.*``），且 ``eval`` 下输出逐元素一致；
- T4 单帧 / 5 帧形状正确；默认层、自定义层、非法层的解析语义；
- T5 零初始化：第 0 步只有 ``multiscale.proj`` 有梯度，更新一步后侧向层才有梯度；
- T6 用 ckpt 里的 config 重建模型并严格加载（推理侧与训练侧参数一致）；
- T7 ``fuse_map`` 输出形状（ResNet50、128 输入、层 [2,4]）；
- T8 优化器分组：多尺度参数单独成组、学习率取自 ``train.lr_image_multiscale``；
- T9 ViT 系列请求多尺度时抛 ``NotImplementedError``。

用法::

    conda activate rtmri
    python _tmp_verify/test_img_multiscale.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.inference import _image_model_kwargs  # noqa: E402
from src.models.img_only_model import ImageMultiheadClassifier  # noqa: E402
from src.models.multiscale import DEFAULT_MS_LAYERS, resolve_ms_layers  # noqa: E402
from train_img_baseline import build_optimizer, resolve_model_params  # noqa: E402

#: 小图像边长：ResNet50 在 CPU 上也能秒级跑完；层 [2,4] 在 32 输入下是 4×4 与 1×1
FAKE_IMG_SIZE = 32
#: T7 需要真实分辨率才能断言 16×16，ResNet50 + 128 输入在 CPU 上仍是秒级
REAL_IMG_SIZE = 128
#: 多任务模式的 num_classes 占位值（与 train_img_baseline.NUM_CLASSES[""] 一致）
NUM_CLASSES_MULTI = 18


def _model(**overrides) -> ImageMultiheadClassifier:
    """构造一个不含预训练权重的 ResNet50 baseline 模型，可被 ``overrides`` 覆盖。"""
    params = dict(
        num_classes=NUM_CLASSES_MULTI,
        img_size=FAKE_IMG_SIZE,
        clf_hidden_dim=16,
        dropout=0.0,
        classification_task="",
        model_name="ResNet50",
        pretrained=False,
        freeze_layers=0,
        temporal_type="none",
    )
    params.update(overrides)
    return ImageMultiheadClassifier(**params)


def _make_config(multi_scale: dict | None = None, **train_keys) -> dict:
    """构造一份最小配置：只含 resolve_model_params / build_optimizer 会读的节。

    Args:
        multi_scale: 写进 ``model.image_encoder.multi_scale`` 的字典；``None`` 表示整节缺失
            （模拟旧配置，此时多尺度必须保持关闭）。
        **train_keys: 追加到 ``train`` 节的学习率等键。

    Returns:
        可直接交给 :func:`resolve_model_params` / :func:`build_optimizer` 的配置字典。
    """
    img_cfg = {
        "model_name": "ResNet50",
        "img_size": FAKE_IMG_SIZE,
        "pretrained": False,
        "freeze_layers": 0,
    }
    if multi_scale is not None:
        img_cfg["multi_scale"] = multi_scale
    return {
        "model": {
            "image_encoder": img_cfg,
            "classifier": {"clf_hidden_dim": 16},
            "image_temporal": {"temporal_type": "none"},
        },
        "data": {"classification_task": ""},
        "train": {"lr_image_encoder": 1e-4, "lr_classifier": 1e-3, **train_keys},
    }


# ---------------------------------------------------------------------------
# T1 关闭多尺度：参数键名与改动前一致
# ---------------------------------------------------------------------------

def test_disabled_keeps_state_dict_compatible() -> None:
    """关闭多尺度时不应出现 ``multiscale.*`` 键，且旧权重可严格加载。"""
    config = _make_config(multi_scale=None)
    params = resolve_model_params(config, "")
    assert params["multi_scale"] is False, "配置缺 multi_scale 节时必须默认关闭"
    assert params["ms_layers"] is None, "关闭时层号应留 None，模型不创建多尺度参数"

    model = ImageMultiheadClassifier(**params)
    keys = set(model.state_dict())
    extra = {k for k in keys if k.startswith("multiscale.")}
    assert not extra, f"关闭多尺度后不应有 multiscale.* 参数，实际多出 {sorted(extra)}"
    assert model.multiscale is None, "关闭时不应创建 MultiScaleFusion 子模块"

    # 旧 checkpoint（只有 baseline 参数）必须能严格加载进新代码构建的模型
    legacy = _model()
    model.load_state_dict(legacy.state_dict())
    print("[PASS] T1 关闭多尺度：键名与改动前一致，旧权重严格加载通过")


# ---------------------------------------------------------------------------
# T2 forward_multiscale 的主路输出等于 forward
# ---------------------------------------------------------------------------

def test_forward_multiscale_matches_forward() -> None:
    """手工展开的 ResNet 前向与 ``forward`` 的池化特征必须逐元素相等。"""
    torch.manual_seed(0)
    for model_name, out_dim in (("ResNet50", 2048), ("ResNet18", 512)):
        model = _model(model_name=model_name, multi_scale=True).eval()
        encoder = model.image_encoder
        image = torch.randn(3, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)

        with torch.no_grad():
            plain = encoder(image)
            pooled, feats = encoder.forward_multiscale(image, [2, 4])

        assert plain.shape == (3, out_dim), f"{model_name} 池化特征形状异常：{plain.shape}"
        assert torch.equal(plain, pooled), (
            f"{model_name} 手工展开的主路输出与 forward 不一致（展开顺序错了吗？）"
        )
        # 层号乱序传入也必须按升序返回，且通道数与 MS_STAGE_CHANNELS 对得上
        _, unordered = encoder.forward_multiscale(image, [4, 2])
        assert [tuple(f.shape[1:]) for f in feats] == [
            tuple(f.shape[1:]) for f in unordered
        ], f"{model_name} 特征图顺序不受传入顺序影响这一点被破坏了"
        assert [int(f.shape[1]) for f in feats] == [
            encoder.ms_stage_channels[layer] for layer in (2, 4)
        ], f"{model_name} 特征图通道数与层号表不符：{[int(f.shape[1]) for f in feats]}"
    print("[PASS] T2 forward_multiscale 主路输出等于 forward（ResNet50 / ResNet18）")


# ---------------------------------------------------------------------------
# T3 开启后可从 baseline 权重热启动，输出等价
# ---------------------------------------------------------------------------

def test_zero_init_equivalence() -> None:
    """载入 baseline 权重后，只缺 multiscale.*，且 eval 输出与 baseline 逐元素相等。"""
    baseline = _model().eval()
    ms_model = _model(multi_scale=True).eval()

    missing, unexpected = ms_model.load_state_dict(baseline.state_dict(), strict=False)
    assert unexpected == [], f"baseline 权重里出现了多尺度模型没有的键：{sorted(unexpected)}"
    assert missing and all(k.startswith("multiscale.") for k in missing), (
        f"唯一允许缺失的是 multiscale.*，实际缺 {sorted(missing)}"
    )

    torch.manual_seed(1)
    image = torch.randn(2, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
    with torch.no_grad():
        base_out = baseline(image=image)
        ms_out = ms_model(image=image)

    # logits 字典里除四个头外还有 all_logits / classification_task 两个非张量键
    for task in ("manner", "place", "voicing", "vowel_backness"):
        assert torch.equal(base_out["logits"][task], ms_out["logits"][task]), (
            f"{task} 头的 logits 与 baseline 不相等：多尺度投影的零初始化被破坏了"
        )
    assert torch.equal(base_out["pooled_embedding"], ms_out["pooled_embedding"]), (
        "pooled_embedding 与 baseline 不相等"
    )
    print("[PASS] T3 开启多尺度后载入 baseline 权重：只缺 multiscale.*，eval 输出逐元素相等")


# ---------------------------------------------------------------------------
# T4 形状与层号解析语义
# ---------------------------------------------------------------------------

def test_shapes_and_layer_resolution() -> None:
    """单帧 / 5 帧前向形状正确；默认层、自定义层、非法层的语义符合预期。"""
    model = _model(multi_scale=True).eval()
    assert model.ms_layers == DEFAULT_MS_LAYERS["ResNet50"], (
        f"layers=None 应回退到默认层 {DEFAULT_MS_LAYERS['ResNet50']}，实际 {model.ms_layers}"
    )

    with torch.no_grad():
        single = model(image=torch.randn(2, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE))
        window = model(image=torch.randn(2, 5, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE))
    assert single["pooled_embedding"].shape == (2, 2048), (
        f"单帧 pooled_embedding 形状异常：{single['pooled_embedding'].shape}"
    )
    assert window["pooled_embedding"].shape == (2, 2048), (
        f"5 帧 pooled_embedding 形状异常：{window['pooled_embedding'].shape}"
    )
    for task, num_out in (
        ("manner", 6), ("place", 7), ("voicing", 2), ("vowel_backness", 3),
    ):
        assert window["logits"][task].shape == (2, num_out), (
            f"{task} 头形状异常：{window['logits'][task].shape}"
        )

    # 自定义层：解析结果升序、去重，且模型按层号取到的通道数正确
    custom = _model(multi_scale=True, ms_layers=[3, 1])
    assert custom.ms_layers == (1, 3), f"自定义层未按升序解析：{custom.ms_layers}"
    assert [block.conv.in_channels for block in custom.multiscale.lateral] == [256, 1024], (
        "侧向投影的输入通道数与层 [1, 3] 的通道数不符"
    )

    # 非法层号：空 / 越界 / 重复 / 非整数 一律报错
    for bad in ([], [0], [5], [2, 2], ["2"], True):
        try:
            resolve_ms_layers("ResNet50", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法层号 {bad!r} 必须抛 ValueError")

    # 编码器的 forward_multiscale 不依赖调用方先校验：浮点层号直接调用也要报错，不能截断成 2
    encoder = model.image_encoder
    for bad in ([2.9], [True], []):
        try:
            encoder.forward_multiscale(torch.randn(1, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE), bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"forward_multiscale 接受非法层号 {bad!r}，应报 ValueError")

    # 生成器入参：先物化再校验，错误信息里也要能看到原值
    def _gen():
        """模拟调用方传生成器（避免一次性列表），验证内部会先物化。"""
        yield 2
        yield 4

    with torch.no_grad():
        _, gen_feats = encoder.forward_multiscale(
            torch.randn(1, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE), _gen()
        )
    assert len(gen_feats) == 2, f"生成器入参应该被收集两层，实际 {len(gen_feats)} 层"
    print("[PASS] T4 单帧/5 帧形状正确；默认层、自定义层、非法层语义符合预期")


# ---------------------------------------------------------------------------
# T5 零初始化下的梯度流向
# ---------------------------------------------------------------------------

def test_gradient_flow() -> None:
    """第 0 步只有 ``multiscale.proj`` 有梯度；更新一步后侧向层也能拿到梯度。"""
    torch.manual_seed(0)
    model = _model(multi_scale=True)
    model.train()
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )

    image = torch.rand(2, 1, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE)
    manner = torch.tensor([1, 2])
    lateral_grad = model.multiscale.lateral[0].conv.weight

    def _one_step() -> None:
        """跑一次前向 + 反传 + 更新，并把梯度留在参数上供断言。"""
        optimizer.zero_grad(set_to_none=True)
        logits = model(image=image)["logits"]
        torch.nn.functional.cross_entropy(logits["manner"], manner).backward()

    _one_step()
    proj_grad = model.multiscale.proj.weight.grad
    assert proj_grad is not None and float(proj_grad.abs().sum()) > 0, (
        "多尺度投影在第 0 步没有梯度"
    )
    assert lateral_grad.grad is not None and float(lateral_grad.grad.abs().sum()) == 0, (
        "投影零初始化时侧向层不应有非零梯度（否则零初始化起点被破坏）"
    )

    optimizer.step()
    _one_step()
    assert float(lateral_grad.grad.abs().sum()) > 0, (
        "更新一步后侧向层仍无梯度，说明多尺度分支没接进计算图"
    )
    print("[PASS] T5 零初始化：第 0 步只有 proj 有梯度，更新一步后侧向层有梯度")


# ---------------------------------------------------------------------------
# T6 用 ckpt 里的 config 重建并严格加载
# ---------------------------------------------------------------------------

def test_rebuild_from_config() -> None:
    """训练侧与推理侧解析出的实参必须一致，重建后的模型可严格加载训练权重。"""
    config = _make_config(multi_scale={"enabled": True, "layers": [2, 4], "fusion_dim": 128})
    train_params = resolve_model_params(config, "")
    eval_params = _image_model_kwargs(config, "")
    assert train_params == eval_params, (
        "训练侧与推理侧的模型实参不一致："
        f"{ {k: (train_params.get(k), eval_params.get(k)) for k in set(train_params) | set(eval_params) if train_params.get(k) != eval_params.get(k)} }"
    )
    assert train_params["ms_layers"] == (2, 4), f"层号未解析成 tuple：{train_params['ms_layers']}"
    assert train_params["ms_fusion_dim"] == 128, "fusion_dim 未透传"

    trained = ImageMultiheadClassifier(**train_params)
    rebuilt = ImageMultiheadClassifier(**eval_params)
    assert set(trained.state_dict()) == set(rebuilt.state_dict()), "两边的参数键集合不同"
    rebuilt.load_state_dict(trained.state_dict())
    print("[PASS] T6 ckpt config 重建：训练/推理实参一致，严格加载通过")


# ---------------------------------------------------------------------------
# T7 fuse_map 形状
# ---------------------------------------------------------------------------

def test_fuse_map_shape() -> None:
    """ResNet50 + 128 输入 + 层 [2,4] 时，融合图必须是 [N, 256, 16, 16]。"""
    torch.manual_seed(0)
    model = _model(multi_scale=True, img_size=REAL_IMG_SIZE).eval()
    encoder = model.image_encoder
    with torch.no_grad():
        _, feats = encoder.forward_multiscale(
            torch.randn(2, 3, REAL_IMG_SIZE, REAL_IMG_SIZE), [2, 4]
        )
        fused = model.multiscale.fuse_map(feats)
    assert [tuple(f.shape[1:]) for f in feats] == [(512, 16, 16), (2048, 4, 4)], (
        f"层特征图形状异常：{[tuple(f.shape[1:]) for f in feats]}"
    )
    assert tuple(fused.shape) == (2, 256, 16, 16), f"融合图形状异常：{tuple(fused.shape)}"
    print("[PASS] T7 fuse_map 输出 [2, 256, 16, 16]（ResNet50、128 输入、层 [2,4]）")


# ---------------------------------------------------------------------------
# T8 优化器分组
# ---------------------------------------------------------------------------

def test_optimizer_group() -> None:
    """多尺度参数必须单独成组，学习率取自 ``train.lr_image_multiscale``。"""
    config = _make_config(
        multi_scale={"enabled": True, "layers": [2, 4], "fusion_dim": 256},
        lr_image_multiscale=5e-4,
    )
    model = ImageMultiheadClassifier(**resolve_model_params(config, ""))
    optimizer = build_optimizer(model, config)
    groups = {group["name"]: group for group in optimizer.param_groups}

    assert "image_multiscale_decay" in groups, f"缺少 image_multiscale 组：{sorted(groups)}"
    assert groups["image_multiscale_decay"]["lr"] == 5e-4, (
        f"多尺度组学习率应取 train.lr_image_multiscale，实际 {groups['image_multiscale_decay']['lr']}"
    )

    # 分组的完备性：decay + no_decay 两组拼起来必须正好覆盖整个 multiscale 子模块
    grouped = {
        id(p)
        for name in ("image_multiscale_decay", "image_multiscale_no_decay")
        if name in groups
        for p in groups[name]["params"]
    }
    expected = {id(p) for p in model.multiscale.parameters() if p.requires_grad}
    assert grouped == expected, "多尺度参数没有全部落进 image_multiscale 组"

    # 缺省学习率：没写 lr_image_multiscale 时应等于 lr_classifier
    config_default = _make_config(multi_scale={"enabled": True, "layers": [2, 4]})
    model_default = ImageMultiheadClassifier(**resolve_model_params(config_default, ""))
    default_groups = {g["name"]: g for g in build_optimizer(model_default, config_default).param_groups}
    assert default_groups["image_multiscale_decay"]["lr"] == 1e-3, (
        "未配置 lr_image_multiscale 时应回退到 lr_classifier（本例 1e-3）"
    )
    print("[PASS] T8 优化器分组：多尺度参数单独成组，学习率与缺省回退正确")


# ---------------------------------------------------------------------------
# T9 ViT 不静默降级
# ---------------------------------------------------------------------------

def test_vit_rejected() -> None:
    """ViT 系列请求多尺度必须明确报错（阶段 0 只做 ResNet）。"""
    for model_name in ("vit", "ViT-Base"):
        try:
            resolve_ms_layers(model_name, None)
        except NotImplementedError:
            pass
        else:
            raise AssertionError(f"{model_name} 请求多尺度必须抛 NotImplementedError")

    # 模型构造期就该失败，而不是等到前向才炸
    config = _make_config(multi_scale={"enabled": True, "layers": None})
    config["model"]["image_encoder"]["model_name"] = "vit"
    try:
        resolve_model_params(config, "")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("配置里给 ViT 开多尺度时，参数解析阶段必须报错")
    print("[PASS] T9 ViT 请求多尺度：解析期即抛 NotImplementedError")


def main() -> int:
    """依次跑完所有检查；任一断言失败即抛出，退出码由 Python 默认处理。"""
    test_disabled_keeps_state_dict_compatible()
    test_forward_multiscale_matches_forward()
    test_zero_init_equivalence()
    test_shapes_and_layer_resolution()
    test_gradient_flow()
    test_rebuild_from_config()
    test_fuse_map_shape()
    test_optimizer_group()
    test_vit_rejected()
    print("\n[test_img_multiscale] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
