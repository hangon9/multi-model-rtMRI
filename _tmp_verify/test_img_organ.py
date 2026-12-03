"""`img_organ` 流水线（预测软 mask + 器官 masked pooling）的本地验证（假数据、CPU、秒级）。

覆盖 `docs/plans/img_organ_plan.md` 第 6 节的测试项：

- T1 零初始化等价性：``eval`` 模式下与「多尺度 baseline」逐元素一致（``organ_pooling`` 开/关都测）；
- T2 输入 3 通道与 7 通道输出逐元素相同（模型只取前 3 通道）；
- T3 masked pooling 数值：one-hot 软 mask 下 ``f_k`` 等于该器官区域内特征的手算均值；
- T4 器官缺失（概率全接近 0）时没有 NaN / Inf；
- T5 第 0 步梯度：分类损失只喂 ``organ.proj``，分割损失同时喂分割头与融合模块；更新一步后
  分类梯度才到得了前面的模块；
- T6 小批量过拟合：几十步内逐器官 Dice 能上 0.8；
- T7 类别图还原：``[B,T,3+4,H,W]`` 的 one-hot 还原成 0..4 的类别图，3 通道输入响亮失败；
- T8 配置/推理接入：ckpt config 能重建同构模型并严格加载，``img_organ_ResNet50`` 判成
  ``image_organ``，评估口径的 dataloader 不带 mask（``eval_mask: false``）；
- T9 训练步集成：``train_one_epoch_organ`` 的日志键齐全，``seg_target_shuffle`` 可跑通。

用法::

    conda activate rtmri
    python _tmp_verify/test_img_organ.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.splits import create_dataloader  # noqa: E402
from src.eval.inference import (  # noqa: E402
    MODEL_FAMILY_ALIASES,
    _require_eval_modalities,
    _resolve_model_family,
    run_inference,
)
from src.models.img_only_model import ImageMultiheadClassifier  # noqa: E402
from src.models.img_organ_model import (  # noqa: E402
    DEFAULT_ORGAN_NAMES,
    NUM_ORGANS,
    SEG_CLASSES,
    ImageOrganMultiheadClassifier,
    OrganHead,
)
from train_img_baseline import build_loss_from_config  # noqa: E402
from train_img_organ import (  # noqa: E402
    build_optimizer_organ,
    evaluate_segmentation,
    organ_dice_from_ids,
    resolve_organ_model_params,
    segmentation_loss,
    segmentation_targets,
    train_one_epoch_organ,
)

# 假数据构造直接复用 img_mask 测试：那份 fixture 已经写了图像 / mask / 静音 wav 与 CSV，
# 只是配置与模型换成 organ 这一套
from _tmp_verify.test_img_mask import (  # noqa: E402
    FAKE_IMG_SIZE,
    _build_fake_annot16,
)

#: 假数据里用于等价性/梯度测试的小图像边长；ResNet50 在 32 上 CPU 秒级
TINY_IMG = 32
#: 训练步集成测试用的 batch 大小（多帧窗口 T=1，够覆盖 mask 通道拼接）
TINY_BATCH = 2


# ---------------------------------------------------------------------------
# 构造助手
# ---------------------------------------------------------------------------

def _organ_kwargs(**overrides) -> dict:
    """``ImageOrganMultiheadClassifier`` 的最小实参（CPU、无预训练、32×32）。

    Args:
        **overrides: 覆盖任意构造形参（例如 ``freeze_layers=-1`` 冻结主干）。

    Returns:
        可直接展开的实参字典；``ms_fusion_dim`` 取 32 让 CPU 上的矩阵乘足够小。
    """
    kwargs = {
        "num_classes": 18,
        "img_size": TINY_IMG,
        "model_name": "ResNet50",
        "pretrained": False,
        "freeze_layers": 0,
        "temporal_type": "none",
        "clf_hidden_dim": 16,
        "dropout": 0.1,
        "classification_task": "",
        "multi_scale": True,
        "ms_layers": [2, 4],
        "ms_fusion_dim": 32,
        "organ_pooling": True,
        "detach_maps": False,
    }
    kwargs.update(overrides)
    return kwargs


def _ms_kwargs_from(organ_kwargs: dict) -> dict:
    """从 organ 实参里剔除器官专属键，得到多尺度 baseline 的实参。

    Args:
        organ_kwargs: :func:`_organ_kwargs` 的产物。

    Returns:
        ``ImageMultiheadClassifier`` 能接受的子集；两边因此共享同一套
        num_classes / img_size / multi_scale / temporal 等取值。
    """
    organ_only = {"organ_pooling", "detach_maps", "organ_eps", "num_organs", "organ_names"}
    return {k: v for k, v in organ_kwargs.items() if k not in organ_only}


def _fake_organ_batch(batch: int = TINY_BATCH, frames: int = 1):
    """造一个「四象限各一个器官」的假 batch（图像 + one-hot mask + 类别图）。

    Args:
        batch: batch 大小。
        frames: 时间窗长度（本测试用 1，只关心单帧路径）。

    Returns:
        ``(image, target_ids, onehot)``：``image`` 为 ``[B,T,7,H,W]``（前 3 通道随机灰度），
        ``target_ids`` 为 ``[B,T,H,W]`` 的类别图（左上=1、右上=2、左下=3、右下=4），
        ``onehot`` 为 ``[B,T,4,H,W]``。

    Note:
        象限边界落在 16 像素（32 输入的一半），而融合图是 4×4（每格 8 像素），所以分割头
        可以用 4×4 的 logits 精确表达这个目标——过拟合测试才有意义。
    """
    gray = torch.randn(batch, frames, 3, TINY_IMG, TINY_IMG)
    target_ids = torch.zeros(batch, frames, TINY_IMG, TINY_IMG, dtype=torch.long)
    half = TINY_IMG // 2
    target_ids[..., :half, :half] = 1
    target_ids[..., :half, half:] = 2
    target_ids[..., half:, :half] = 3
    target_ids[..., half:, half:] = 4

    onehot = F.one_hot(target_ids, NUM_ORGANS + 1)          # [B,T,H,W,5]
    onehot = onehot.permute(0, 1, 4, 2, 3).float()          # [B,T,5,H,W]
    onehot = onehot[:, :, 1:]                               # 丢掉背景通道 -> [B,T,4,H,W]
    image = torch.cat([gray, onehot], dim=2)                # [B,T,3+4,H,W]
    return image, target_ids, onehot


# ---------------------------------------------------------------------------
# T1：零初始化 ⇒ 与多尺度 baseline 逐元素等价
# ---------------------------------------------------------------------------

def test_zero_init_equivalence() -> None:
    """器官头零初始化时，``eval`` 输出必须与多尺度 baseline 逐元素相同。"""
    torch.manual_seed(0)
    organ_kwargs = _organ_kwargs()
    ms_model = ImageMultiheadClassifier(**_ms_kwargs_from(organ_kwargs)).eval()
    organ_model = ImageOrganMultiheadClassifier(**organ_kwargs).eval()

    # baseline 权重应完整覆盖除器官头以外的所有参数（strict=False 只允许缺 organ.*）
    missing, unexpected = organ_model.load_state_dict(ms_model.state_dict(), strict=False)
    assert not unexpected, f"多出未预期的键：{unexpected[:5]}"
    assert all(key.startswith("organ.") for key in missing), (
        f"缺失的键应只来自器官头，实际：{[k for k in missing if not k.startswith('organ.')][:5]}"
    )
    assert any(key.endswith("proj.weight") for key in missing), "残差投影应属于新增参数"

    x = torch.randn(2, 1, 3, TINY_IMG, TINY_IMG)
    with torch.no_grad():
        organ_out = organ_model(x)
        ms_out = ms_model(x)
    for task in ("manner", "place", "voicing", "vowel_backness"):
        assert torch.allclose(organ_out["logits"][task], ms_out["logits"][task], atol=1e-6), (
            f"{task} 头在零初始化下应与多尺度 baseline 相同"
        )
    assert torch.allclose(
        organ_out["pooled_embedding"], ms_out["pooled_embedding"], atol=1e-6
    ), "池化特征在零初始化下应与多尺度 baseline 相同"
    print("[PASS] T1 零初始化等价：organ 与多尺度 baseline 逐元素一致")

    # organ_pooling=False（E2 对照）：器官特征不进分类路径，同样应与 baseline 等价
    e2 = ImageOrganMultiheadClassifier(**_organ_kwargs(organ_pooling=False)).eval()
    e2.load_state_dict(ms_model.state_dict(), strict=False)
    with torch.no_grad():
        e2_out = e2(x)
    assert torch.allclose(
        e2_out["pooled_embedding"], ms_out["pooled_embedding"], atol=1e-6
    ), "organ_pooling=False 时池化特征应与 baseline 相同（残差恒为 0）"
    print("[PASS] T1b organ_pooling=False 也同样等价于 baseline")


# ---------------------------------------------------------------------------
# T2：3 通道 vs 7 通道
# ---------------------------------------------------------------------------

def test_channel_agnostic() -> None:
    """训练期 7 通道输入与推理期 3 通道输入必须给出逐元素相同的输出。"""
    torch.manual_seed(0)
    model = ImageOrganMultiheadClassifier(**_organ_kwargs()).eval()
    x3 = torch.randn(2, 1, 3, TINY_IMG, TINY_IMG)
    image7, _, onehot = _fake_organ_batch(batch=2)
    # 保证前 3 通道与 x3 一致，mask 通道随机：模型只应看前 3 通道
    image7 = torch.cat([x3, onehot], dim=2)

    with torch.no_grad():
        out3 = model(x3)
        out7 = model(image7)

    assert torch.allclose(
        out3["pooled_embedding"], out7["pooled_embedding"], atol=1e-6
    ), "3 通道与 7 通道输入的池化特征必须相同（模型只取前 3 通道）"
    assert torch.allclose(out3["seg_logits"], out7["seg_logits"], atol=1e-6), (
        "分割头输出也不应依赖 mask 通道（真值 mask 只做监督）"
    )
    print("[PASS] T2 3 通道与 7 通道输入输出逐元素相同")


# ---------------------------------------------------------------------------
# T3 / T4：masked pooling 数值与器官缺失
# ---------------------------------------------------------------------------

def test_masked_pooling_numerics() -> None:
    """one-hot 软 mask 下，器官特征必须等于该器官区域内特征的手算均值。"""
    torch.manual_seed(0)
    fusion_dim = 4
    # 这里把 eps 调到极小，好让「等于区域均值」可以按严格容差断言；默认 eps 带来的相对偏差
    # 在后面单独验（分母稳定项不是 0，会把均值整体拉低约 eps/Σp）
    head = OrganHead(fusion_dim=fusion_dim, out_dim=8, eps=1e-6).eval()

    feat_map = torch.arange(2 * 2 * fusion_dim, dtype=torch.float32).reshape(
        1, fusion_dim, 2, 2
    )
    # 构造逐像素 one-hot 分割：像素 (0,0) → 器官 1、(0,1) → 器官 2、其余 → 器官 3
    seg_logits = torch.full((1, SEG_CLASSES, 2, 2), -30.0)
    seg_logits[0, 1, 0, 0] = 30.0
    seg_logits[0, 2, 0, 1] = 30.0
    seg_logits[0, 3, 1, 0] = 30.0
    seg_logits[0, 3, 1, 1] = 30.0

    with torch.no_grad():
        global_feat, organ_feats = head.pool_organs(feat_map, seg_logits)

    # 手算：器官 k 的权重图在它占据的像素上≈1，其余≈0，所以 f_k ≈ 区域内特征的均值
    expected_f1 = feat_map[0, :, 0, 0]
    expected_f2 = feat_map[0, :, 0, 1]
    expected_f3 = (feat_map[0, :, 1, 0] + feat_map[0, :, 1, 1]) / 2
    expected_global = feat_map.mean(dim=(2, 3))[0]

    assert torch.allclose(organ_feats[0, 0], expected_f1, atol=1e-4), (
        f"器官 1 特征应等于该像素特征，实际 {organ_feats[0, 0]} vs {expected_f1}"
    )
    assert torch.allclose(organ_feats[0, 1], expected_f2, atol=1e-4), "器官 2 特征不对"
    assert torch.allclose(organ_feats[0, 2], expected_f3, atol=1e-4), "器官 3 特征不对"
    assert torch.allclose(global_feat[0], expected_global, atol=1e-6), "GAP 特征不对"
    # 器官 4 从未出现：softmax 概率≈0，f_4 应≈0 而不是 NaN
    assert torch.isfinite(organ_feats).all(), "器官缺失时特征出现了 NaN / Inf"
    assert organ_feats[0, 3].abs().max() < 1e-3, (
        f"未出现的器官特征应接近 0，实际 {organ_feats[0, 3].abs().max()}"
    )
    print("[PASS] T3 masked pooling 数值 == 区域内特征手算均值")

    # 默认 eps 下只要求相对偏差在 1% 以内（eps/Σp 量级）
    default_head = OrganHead(fusion_dim=fusion_dim, out_dim=8).eval()
    with torch.no_grad():
        _, default_feats = default_head.pool_organs(feat_map, seg_logits)
    rel_err = (default_feats[0, 0] - expected_f1).abs().max() / expected_f1.abs().max()
    assert float(rel_err) < 1e-2, f"默认 eps 下的相对偏差应 < 1%，实际 {float(rel_err):.4f}"
    print(f"[PASS] T3b 默认 eps 下与手算均值的相对偏差 = {float(rel_err):.2e}")

    # 极值情形：所有像素都判给背景 ⇒ 4 个器官都缺失
    background_only = torch.full((1, SEG_CLASSES, 2, 2), -30.0)
    background_only[0, 0] = 30.0
    with torch.no_grad():
        _, missing_feats = default_head.pool_organs(feat_map, background_only)
    assert torch.isfinite(missing_feats).all(), "全背景时器官特征出现 NaN / Inf"
    assert missing_feats.abs().max() < 1e-3, "全背景时器官特征应接近 0"
    print("[PASS] T4 器官完全缺失时无 NaN/Inf 且特征≈0")


# ---------------------------------------------------------------------------
# T5：第 0 步梯度（分类损失只喂 proj，分割损失喂分割头与融合模块）
# ---------------------------------------------------------------------------

def _grad_norm(model: torch.nn.Module, prefix: str) -> float:
    """累加某个参数前缀下所有梯度的 L2 范数（无梯度记为 0）。

    Args:
        model: 已 backward 过的模型。
        prefix: 参数名前缀，例如 ``organ.proj`` / ``multiscale.lateral``。

    Returns:
        总范数；该前缀下所有参数都没有梯度时返回 0.0。
    """
    total = 0.0
    for name, param in model.named_parameters():
        if not name.startswith(prefix) or param.grad is None:
            continue
        total += float(param.grad.norm().item() ** 2)
    return total ** 0.5


def test_step0_gradients() -> None:
    """第 0 步：分类损失只给 ``organ.proj`` 梯度，分割损失给分割头 + 融合模块梯度。"""
    torch.manual_seed(0)
    # 冻结主干：否则分类梯度本来就会沿「主干池化特征」流回去，看不到零初始化的门槛效应
    model = ImageOrganMultiheadClassifier(**_organ_kwargs(freeze_layers=-1))
    image, target_ids, _ = _fake_organ_batch(batch=2)

    # ---- 分类损失单独回传 ----
    model.zero_grad(set_to_none=True)
    out = model(image)
    cls_loss = F.cross_entropy(
        out["logits"]["manner"], torch.zeros(2, dtype=torch.long)
    )
    cls_loss.backward()
    assert _grad_norm(model, "organ.proj") > 0, "第 0 步分类损失应给残差投影非零梯度"
    # 多尺度投影也是零初始化：它的**权重**有梯度（d/dW = d ⊗ pooled），但它的输入（融合图）
    # 拿到的是 W^T·d = 0，所以侧向层与细化层在第一步不动
    assert _grad_norm(model, "multiscale.proj") > 0, "多尺度投影权重应有梯度"
    assert _grad_norm(model, "organ.seg") == 0, (
        "第 0 步分类损失不应流进分割头（proj 零初始化把梯度挡住了）"
    )
    assert _grad_norm(model, "multiscale.lateral") == 0, (
        "第 0 步分类损失不应流进融合侧向层"
    )
    assert _grad_norm(model, "multiscale.fuse") == 0, (
        "第 0 步分类损失不应流进融合细化层"
    )
    print("[PASS] T5a 第 0 步分类损失只喂两个零初始化投影")

    # ---- 走一步更新后，分类梯度才开始到达前面的模块 ----
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    optimizer.step()
    model.zero_grad(set_to_none=True)
    out = model(image)
    F.cross_entropy(out["logits"]["manner"], torch.zeros(2, dtype=torch.long)).backward()
    assert _grad_norm(model, "multiscale.lateral") > 0, (
        "更新一步后分类梯度应到达融合侧向层（proj 不再为零）"
    )
    print("[PASS] T5b 更新一步后分类梯度到达融合模块")

    # ---- 分割损失单独回传 ----
    model.zero_grad(set_to_none=True)
    out = model(image)
    seg_total, _, _, _ = segmentation_loss(out["seg_logits"], target_ids, dice_weight=1.0)
    seg_total.backward()
    assert _grad_norm(model, "organ.seg") > 0, "分割损失应给分割头非零梯度"
    assert _grad_norm(model, "multiscale.lateral") > 0, "分割损失应给融合侧向层非零梯度"
    print("[PASS] T5c 分割损失喂分割头与融合模块")

    # ---- detach_maps=True：分类梯度不塑造分割头 ----
    detached = ImageOrganMultiheadClassifier(
        **_organ_kwargs(freeze_layers=-1, detach_maps=True)
    )
    detached.zero_grad(set_to_none=True)
    out = detached(image)
    F.cross_entropy(out["logits"]["manner"], torch.zeros(2, dtype=torch.long)).backward()
    assert _grad_norm(detached, "organ.seg") == 0, (
        "detach_maps=True 时分类损失不应经过软 mask 回传到分割头"
    )
    print("[PASS] T5d detach_maps=True 切断分类→分割头的梯度")


# ---------------------------------------------------------------------------
# T6：小批量过拟合（分割 Dice 能上去）
# ---------------------------------------------------------------------------

def test_seg_loss_direction() -> None:
    """分割损失必须是「越准越小」：更准的 logits 的总损失严格低于更差的。

    Note:
        这条专门钉住 Dice 项的符号：若把 ``1 - Dice`` 写成 ``+Dice``，总损失会随分割变好而
        变大，下面的断言立刻失败（只靠「Dice 会上升」是测不出来的，CE 单独就能把 Dice 推上去）。
    """
    _, target_ids, onehot = _fake_organ_batch(batch=1)
    # 好预测：把真值 one-hot 降采样到 4×4 当 logits（与融合图同分辨率），背景通道取 0
    flat_onehot = onehot.reshape(-1, NUM_ORGANS, TINY_IMG, TINY_IMG)
    good = F.interpolate(
        flat_onehot, size=(4, 4), mode="bilinear", align_corners=False
    ) * 20.0
    good = torch.cat([torch.zeros_like(good[:, :1]), good], dim=1)  # [N, 5, 4, 4]
    good = good.reshape(-1, 1, SEG_CLASSES, 4, 4)
    # 差预测：全给背景
    bad = torch.zeros(1, 1, SEG_CLASSES, 4, 4)
    bad[:, :, 0] = 20.0

    good_total, good_ce, good_dice, _ = segmentation_loss(good, target_ids, dice_weight=1.0)
    bad_total, bad_ce, bad_dice, _ = segmentation_loss(bad, target_ids, dice_weight=1.0)

    assert float(good_dice) > float(bad_dice), (
        f"更准的预测应有更高 Dice：good={float(good_dice):.3f} bad={float(bad_dice):.3f}"
    )
    assert good_total < bad_total, (
        "分割损失必须随分割变好而变小（Dice 项应为 1-Dice 而非 +Dice）："
        f"good={float(good_total):.3f} bad={float(bad_total):.3f}"
    )
    # 分解口径：total == ce + w·(1-dice)
    expected = float(good_ce) + 1.0 * (1.0 - float(good_dice))
    assert abs(float(good_total) - expected) < 1e-5, (
        f"total 应等于 ce + w·(1-dice)，实际 {float(good_total):.5f} vs {expected:.5f}"
    )
    print(
        "[PASS] T6a 分割损失方向正确（good<bad），且 total=ce+(1-dice) 口径一致"
    )


def test_overfit_segmentation() -> None:
    """几十步内分割头应把四象限目标学到 Dice > 0.8（证明分割损失确实在起作用）。"""
    torch.manual_seed(0)
    model = ImageOrganMultiheadClassifier(
        **_organ_kwargs(freeze_layers=-1, dropout=0.0, ms_fusion_dim=32)
    )
    image, target_ids, _ = _fake_organ_batch(batch=2)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=5e-3)

    final_dice = 0.0
    for _ in range(30):
        model.train()
        out = model(image)
        seg_total, _, seg_dice, _ = segmentation_loss(
            out["seg_logits"], target_ids, dice_weight=1.0
        )
        optimizer.zero_grad(set_to_none=True)
        seg_total.backward()
        optimizer.step()
        final_dice = float(seg_dice)

    assert final_dice > 0.8, f"30 步后分割 Dice 应 > 0.8，实际 {final_dice:.3f}"
    # 硬 Dice 与软 Dice 应一致（同一份预测，阈值口径不同）
    model.eval()
    with torch.no_grad():
        out = model(image)
        logits = out["seg_logits"].reshape(-1, SEG_CLASSES, *out["seg_logits"].shape[-2:])
        logits = F.interpolate(
            logits, size=target_ids.shape[-2:], mode="bilinear", align_corners=False
        )
        hard = organ_dice_from_ids(logits.argmax(dim=1), target_ids.reshape(-1, *target_ids.shape[-2:]))
    assert len(hard) == NUM_ORGANS, f"四个器官都应出现在硬 Dice 里，实际 {sorted(hard)}"
    assert min(hard.values()) > 0.7, f"逐器官硬 Dice 应都 > 0.7，实际 {hard}"
    print(f"[PASS] T6b 过拟合分割：软 Dice={final_dice:.3f}，硬 Dice={ {k: round(v, 3) for k, v in hard.items()} }")


# ---------------------------------------------------------------------------
# T7：类别图还原
# ---------------------------------------------------------------------------

def test_segmentation_targets() -> None:
    """one-hot 通道必须精确还原成 0..4 的类别图，缺通道时响亮失败。"""
    image, target_ids, _ = _fake_organ_batch(batch=1)
    recovered = segmentation_targets(image)
    assert torch.equal(recovered, target_ids), "one-hot → 类别图与原始目标不一致"
    assert recovered.min().item() == 1 and recovered.max().item() == NUM_ORGANS, (
        f"本 fixture 没有背景像素，取值应为 1..{NUM_ORGANS}"
    )

    # 全 0 行是背景（0），不能被 argmax 变成「某个器官」
    zero_mask = torch.zeros(1, 1, 3 + NUM_ORGANS, 4, 4)
    background = segmentation_targets(zero_mask)
    assert background.abs().max().item() == 0, "全 0 one-hot 必须还原成背景 0"

    try:
        segmentation_targets(torch.zeros(1, 1, 3, 4, 4))
    except ValueError as exc:
        assert "modalities" in str(exc), f"错误信息应提示 modalities：{exc}"
    else:
        raise AssertionError("没有 mask 通道时必须抛 ValueError")
    print("[PASS] T7 类别图还原（含背景）且缺 mask 通道时报错")


# ---------------------------------------------------------------------------
# T8：配置 / 推理接入
# ---------------------------------------------------------------------------

def _make_config(root: Path) -> dict:
    """构造最小的 img_organ 配置（CPU、无预训练、32×32、window_frames=1）。

    Args:
        root: 假数据集根目录（含 ``DataFrame-annot-16.csv``）。

    Returns:
        可直接交给 ``create_dataloader`` / ``run_inference`` 的配置字典；
        ``train_mask: true`` + ``eval_mask: false`` 是本流水线的标准组合。
    """
    return {
        "experiment_name": "img_organ_ResNet50",
        "data": {
            "dataset": "USC-annot-16",
            "root": str(root),
            "classification_task": "",
            "unseen_speakers": ["sub002"],
            "unseen_task_types": ["topic"],
            "n_splits": 2,
            "train_fold": [],
            "fps": 15,
            "audio_sample_rate": 16000,
            "window_frames": 1,
            "seed": 42,
            "train_mask": True,
            "eval_mask": False,
            "mask_values": [1, 2, 3, 4],
        },
        "model": {
            "image_encoder": {
                "model_name": "ResNet50",
                "pretrained": False,
                "img_size": FAKE_IMG_SIZE,
                "freeze_layers": 0,
                "multi_scale": {"enabled": True, "layers": [2, 4], "fusion_dim": 32},
            },
            "organ": {
                "organ_pooling": True,
                "detach_maps": False,
                "eps": 1.0e-3,
                # 真实标注：灰度 1..4 依次对应 tongue / velum / upper_lips / lower_lips
                "names": list(DEFAULT_ORGAN_NAMES),
            },
            "classifier": {"clf_hidden_dim": 16},
            "image_temporal": {"temporal_type": "none"},
        },
        "train": {
            "batch_size": 2,
            "num_workers": 0,
            "lr_image_encoder": 1e-4,
            "lr_image_multiscale": 1e-3,
            "lr_organ": 1e-3,
            "lr_image_temporal": 1e-4,
            "lr_classifier": 1e-4,
            "weight_decay": 0.001,
            "data_augment": False,
            "seg_eval_batches": 2,
        },
        "loss": {
            "use_class_weights": False,
            "bce_pos_weight": False,
            "lambda_seg": 0.5,
            "seg_dice_weight": 1.0,
        },
        "paths": {"checkpoint_dir": str(root / "ckpt"), "log_dir": str(root / "logs")},
    }


def test_config_and_inference(root: Path) -> None:
    """ckpt 重建 + 模型族判定 + 推理 dataloader 的 mask 口径。"""
    config = _make_config(root)
    params = resolve_organ_model_params(config, "")

    # 参数解析：baseline 的键 + 器官键，且多尺度必须开启
    for key in ("multi_scale", "ms_layers", "organ_pooling", "detach_maps", "num_organs"):
        assert key in params, f"resolve_organ_model_params 缺少键 {key}"
    assert params["multi_scale"] is True and params["num_organs"] == NUM_ORGANS
    assert params["organ_names"] == list(DEFAULT_ORGAN_NAMES), (
        f"器官名应来自配置/默认值，实际 {params['organ_names']}"
    )
    # 默认名的语义顺序：灰度 1..4 → tongue / velum / upper_lips / lower_lips
    assert list(DEFAULT_ORGAN_NAMES) == ["tongue", "velum", "upper_lips", "lower_lips"]

    broken = _make_config(root)
    broken["model"]["image_encoder"]["multi_scale"]["enabled"] = False
    try:
        resolve_organ_model_params(broken, "")
    except ValueError as exc:
        assert "multi_scale" in str(exc), f"错误信息应指出 multi_scale：{exc}"
    else:
        raise AssertionError("multi_scale 关闭时必须抛 ValueError")

    # 模型族判定：显式表 + 软匹配两条路都要判成 image_organ
    ckpt_path = Path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    assert MODEL_FAMILY_ALIASES["image_organ"] == "image_organ"
    assert _resolve_model_family(config, ckpt_path) == "image_organ"
    soft = _resolve_model_family({"experiment_name": "img_organ_scratch"}, ckpt_path)
    assert soft == "image_organ", f"软匹配应判成 image_organ，实际 {soft}"
    # 名字里同时出现 organ 与 mask：organ 更具体，应优先（否则会被建成 oracle 模型）
    both = _resolve_model_family({"experiment_name": "img_organ_maskpool"}, ckpt_path)
    assert both == "image_organ", f"同时含 organ/mask 时应判成 image_organ，实际 {both}"
    oracle = _resolve_model_family({"experiment_name": "img_mask_oracle_ResNet50"}, ckpt_path)
    assert oracle == "image_mask", f"oracle 名字仍应判成 image_mask，实际 {oracle}"

    # image_organ 评估只需 image（推理只给 3 通道），这条校验不能拦它
    _require_eval_modalities(config, "image_organ", ckpt_path)

    # 训练 / 评估的模态声明不同：训练读 mask（分割监督 + Dice），推理只用图像
    df = pd.read_csv(root / "DataFrame-annot-16.csv")
    eval_loader = create_dataloader(df, config, train=False, phase="eval")
    assert eval_loader.dataset.use_mask is False, "评估 loader 不应读 mask"
    train_loader = create_dataloader(df, config, train=True, phase="train")
    assert train_loader.dataset.use_mask is True, "训练 loader 应读 mask"
    val_loader = create_dataloader(df, config, train=False, phase="val")
    assert val_loader.dataset.use_mask is True, "验证 loader 按 train 口径读 mask"

    # 端到端：存一个真 ckpt 再走 run_inference（严格加载 + 3 通道推理）
    torch.manual_seed(0)
    model = ImageOrganMultiheadClassifier(**params)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "fold": 1,
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "best_val_loss": 1.0,
            "select_metric": "f1_mean",
            "best_select_value": 0.0,
            "config": config,
        },
        ckpt_path,
    )

    n_expected = len(df.query("subject == 'sub002' and task == 'bvt'"))
    results, meta = run_inference(ckpt_path, device="cpu", mode="unseen_speaker")
    assert meta["model_family"] == "image_organ", f"meta 模型族不对：{meta['model_family']}"
    assert meta["config"]["data"]["eval_mask"] is False
    assert results["manner"]["preds"].shape == (n_expected,), (
        f"unseen_speaker 的 manner 预测数应为 {n_expected}，"
        f"实际 {results['manner']['preds'].shape}"
    )
    print("[PASS] T8 ckpt 重建/严格加载 + 判成 image_organ + 评估不读 mask")


# ---------------------------------------------------------------------------
# T9：训练步集成（优化器分组 / 训练循环日志键 / 验证 Dice / 目标打乱）
# ---------------------------------------------------------------------------

def test_train_step_integration(root: Path) -> None:
    """一个 epoch 的训练循环与验证 Dice 能跑通，日志键与优化器分组符合约定。"""
    config = _make_config(root)
    torch.manual_seed(0)
    model = ImageOrganMultiheadClassifier(**resolve_organ_model_params(config, ""))

    optimizer = build_optimizer_organ(model, config)
    group_names = {group["name"] for group in optimizer.param_groups}
    assert "organ_decay" in group_names, f"缺少 organ 参数组：{sorted(group_names)}"
    assert "image_multiscale_decay" in group_names, "多尺度应有独立参数组"
    organ_group = next(g for g in optimizer.param_groups if g["name"] == "organ_decay")
    assert abs(organ_group["lr"] - 1e-3) < 1e-12, f"organ 组学习率应取 lr_organ，实际 {organ_group['lr']}"

    df = pd.read_csv(root / "DataFrame-annot-16.csv")
    loader = create_dataloader(
        df.head(4).reset_index(drop=True), config, train=True, phase="train",
        modalities={"image", "mask"},
    )
    criterion = build_loss_from_config(config, torch.device("cpu"))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in optimizer.param_groups],
        epochs=1, steps_per_epoch=len(loader),
    )

    log = train_one_epoch_organ(
        model, loader, criterion, optimizer, scheduler, torch.device("cpu"),
        classification_task="", grad_clip=0.5, lambda_seg=0.5,
        seg_dice_weight=1.0, seg_target_shuffle=True,
    )
    for key in ("loss", "cls_loss", "acc", "seg_loss", "seg_ce", "seg_dice"):
        assert key in log, f"训练日志缺少 {key}"
    for organ in range(1, NUM_ORGANS + 1):
        key = f"seg_dice_o{organ}"
        assert key in log, f"训练日志缺少 {key}"
        # 逐器官 Dice 必须与 seg_dice 同口径（按样本数加权），不能乘上 batch_size
        if not np.isnan(log[key]):
            assert 0.0 <= log[key] <= 1.0, f"{key} 应在 [0,1] 内，实际 {log[key]}"
    assert 0.0 <= log["seg_dice"] <= 1.0, f"seg_dice 应在 [0,1] 内，实际 {log['seg_dice']}"
    assert log["loss"] >= log["cls_loss"], "总损失应不小于分类损失"
    # 分解：loss ≈ cls_loss + lambda_seg · seg_loss（seg_loss = CE + w·(1-Dice)）
    expected_loss = log["cls_loss"] + 0.5 * log["seg_loss"]
    assert abs(log["loss"] - expected_loss) < 1e-4, (
        f"loss 分解对不上：{log['loss']:.5f} vs {expected_loss:.5f}"
    )

    # 验证 Dice：同一份 loader 当验证集用，抽样 batch 数受 seg_eval_batches 限制
    seg_log = evaluate_segmentation(
        model, loader, torch.device("cpu"), classification_task="", max_batches=1
    )
    assert seg_log["seg_batches"] == 1, f"应只跑 1 个 batch，实际 {seg_log['seg_batches']}"
    for organ in range(1, NUM_ORGANS + 1):
        assert f"seg_dice_o{organ}" in seg_log
    assert "seg_dice_hard" in seg_log, "验证侧硬 Dice 均值键应为 seg_dice_hard"
    print("[PASS] T9 训练步/验证 Dice/优化器分组均符合约定")


def main() -> int:
    """跑全部断言，任一失败即返回非零退出码。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "USC-annot-16"
        _build_fake_annot16(root)

        test_zero_init_equivalence()
        test_channel_agnostic()
        test_masked_pooling_numerics()
        test_step0_gradients()
        test_seg_loss_direction()
        test_overfit_segmentation()
        test_segmentation_targets()
        test_config_and_inference(root)
        test_train_step_integration(root)

    print("\n[test_img_organ] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
