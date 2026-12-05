"""模态按需加载（``data.modalities``）的本地验证（假数据、CPU、秒级）。

覆盖：

- T1 ``resolve_modalities`` 的新配置块：三阶段 / 缺省继承 / 各类写错响亮失败；
- T2 旧键兼容：``train_mask`` / ``eval_mask`` / ``use_mask`` 的历史语义与 ``FutureWarning``；
- T3 帧集合稳定：同一 df 下 ``image`` / ``audio`` / ``image+mask`` 的样本数完全相等；
- T4 随机流稳定：audio 开关不改变 ``_sample_shift`` 的采样序列（图像平移不受影响）；
- T5 按需加载：只请求 image 时 0 次波形解码，只请求 audio 时 0 次 PNG 读取，batch 键随之收窄；
- T6 评估端模态表：``_require_eval_modalities`` 缺必需模态报错、多余模态只告警；
- T7 TIMIT：eval 不含 audio 时图像族评估完全不解码波形；
- T8 ``check_pipeline_modalities`` 的启动期自检。

用法::

    conda activate rtmri
    python _tmp_verify/test_modalities.py
"""

from __future__ import annotations

import random
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data.USCAnnot16Loader as loader_mod  # noqa: E402
from data import splits  # noqa: E402
from data.splits import (  # noqa: E402
    MODALITIES_KEY,
    check_pipeline_modalities,
    create_dataloader,
    create_timit_dataloader,
    resolve_modalities,
)
from data.timit_prepare import build_timit_dataframe  # noqa: E402
from src.eval.inference import (  # noqa: E402
    _FAMILY_REQUIRED_MODALITIES,
    _require_eval_modalities,
)

# 假数据构造直接复用 img_mask 测试：那份 fixture 会写图像 / mask / 静音 wav 与 CSV
from _tmp_verify.test_img_mask import (  # noqa: E402
    FAKE_FRAMES,
    FAKE_IMG_SIZE,
    SUBJECTS,
    TASKS,
    _build_fake_annot16,
    _write_timit_sentence,
)

#: 累积失败项；全部跑完再统一报告，避免第一处断言就中断
FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    """记录一条断言结果并打印。

    Args:
        label: 断言的可读描述，失败时直接进报告。
        condition: 断言是否成立。
        detail: 失败时的实际值 / 上下文。

    Returns:
        None。副作用：打印一行；失败时把 ``label`` 追加到 ``FAILURES``。
    """
    if condition:
        print(f"[PASS] {label}" + (f" — {detail}" if detail else ""))
    else:
        print(f"[FAIL] {label}" + (f" — {detail}" if detail else ""))
        FAILURES.append(label)


def expect_value_error(label: str, fn, *args, **kwargs) -> None:
    """断言 ``fn`` 抛 ``ValueError``（用来钉死“写错就响亮失败”的约定）。"""
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        check(label, True, str(exc)[:80])
    else:
        check(label, False, "没有抛错")


# ---------------------------------------------------------------------------
# 配置与数据助手
# ---------------------------------------------------------------------------

def _annot16_config(root: Path, modalities: dict, window_frames: int = 1) -> dict:
    """构造一份能跑 ``create_dataloader`` 的最小 config。

    Args:
        root: 假数据集根目录。
        modalities: 要写进 ``data.modalities`` 的原文（可以故意写错）。
        window_frames: 图像 / 音频窗口长度。

    Returns:
        完整配置字典。
    """
    return {
        "data": {
            "dataset": "USC-annot-16",
            "root": str(root),
            "fps": 15,
            "audio_sample_rate": 16000,
            "window_frames": window_frames,
            "mask_values": [1, 2, 3, 4],
            MODALITIES_KEY: modalities,
        },
        "model": {"image_encoder": {"img_size": FAKE_IMG_SIZE}},
        "train": {
            "batch_size": 2,
            "num_workers": 0,
            # 时间平移用于 T4：它会消费 random.randint，且与模态无关
            "data_augment": {"Random_Affine": False, "random_time_shift": 2},
        },
    }


def _load_df(root: Path) -> pd.DataFrame:
    """读假数据集目录下由 ``_build_fake_annot16`` 生成的帧级 CSV。"""
    return pd.read_csv(root / "DataFrame-annot-16.csv")


# ---------------------------------------------------------------------------
# T1：新配置块的解析与校验
# ---------------------------------------------------------------------------

def test_resolve_modalities_new() -> None:
    """``resolve_modalities`` 的正常取值与全部失败路径。"""
    full = {MODALITIES_KEY: {"train": ["image", "audio"], "val": ["image"], "eval": ["image"]}}
    check(
        "三阶段各取自己的一块",
        resolve_modalities(full, "train") == {"image", "audio"}
        and resolve_modalities(full, "val") == {"image"}
        and resolve_modalities(full, "eval") == {"image"},
    )

    # 缺省规则：val / eval 未写时继承 train
    only_train = {MODALITIES_KEY: {"train": ["image", "mask"]}, "mask_values": [1, 2, 3, 4]}
    check("val 缺省继承 train", resolve_modalities(only_train, "val") == {"image", "mask"})
    check("eval 缺省继承 train", resolve_modalities(only_train, "eval") == {"image", "mask"})

    expect_value_error(
        "缺 train 阶段抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"val": ["image"]}},
        "train",
    )
    expect_value_error("非法 phase 抛 ValueError", resolve_modalities, {MODALITIES_KEY: {"train": ["image"]}}, "validation")
    expect_value_error(
        "未知阶段键抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": ["image"], "traing": ["image"]}},
        "train",
    )
    expect_value_error(
        "未知模态名抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": ["image", "video"]}},
        "train",
    )
    expect_value_error(
        "空列表抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": []}},
        "train",
    )
    expect_value_error(
        "值写成字符串抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": "image"}},
        "train",
    )
    expect_value_error(
        "modalities 不是映射抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: ["image"]},
        "train",
    )
    expect_value_error(
        "mask 缺 image 抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": ["mask"]}, "mask_values": [1, 2, 3, 4]},
        "train",
    )
    expect_value_error(
        "mask 缺 mask_values 抛 ValueError",
        resolve_modalities,
        {MODALITIES_KEY: {"train": ["image", "mask"]}},
        "train",
    )

    # 几何支线要求三阶段都读 mask（校验在 resolve_geometry_cfg 里，需要完整 config）
    geo_cfg = {
        "data": {MODALITIES_KEY: {"train": ["image", "mask"], "val": ["image", "mask"], "eval": ["image"]},
                 "mask_values": [1, 2, 3, 4]},
        "model": {"geometry": {"mode": "fuse"}},
    }
    expect_value_error("geometry 与 eval 缺 mask 冲突时抛 ValueError", splits.resolve_geometry_cfg, geo_cfg)
    geo_ok = {
        "data": {MODALITIES_KEY: {"train": ["image", "mask"]}, "mask_values": [1, 2, 3, 4]},
        "model": {"geometry": {"mode": "fuse"}},
    }
    check("geometry 三阶段都含 mask 时放行", splits.resolve_geometry_cfg(geo_ok) == {"mode": "fuse"})


# ---------------------------------------------------------------------------
# T2：旧键兼容
# ---------------------------------------------------------------------------

def test_resolve_modalities_legacy() -> None:
    """旧键按历史语义还原，并给出 ``FutureWarning``。"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plain = {phase: resolve_modalities({}, phase) for phase in ("train", "val", "eval")}
    check(
        "什么都没写时三阶段都是 image+audio",
        all(value == {"image", "audio"} for value in plain.values()),
        f"{plain}",
    )
    check("旧键缺失时不告警", len(caught) == 0, f"warnings={len(caught)}")

    legacy_cfg = {"train_mask": True, "eval_mask": False, "mask_values": [1, 2, 3, 4]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train_mods = resolve_modalities(legacy_cfg, "train")
        val_mods = resolve_modalities(legacy_cfg, "val")
        eval_mods = resolve_modalities(legacy_cfg, "eval")
    check("train_mask=true 时 train 含 mask", train_mods == {"image", "audio", "mask"}, f"{train_mods}")
    check("旧配置的 val 按 train_mask 还原", val_mods == {"image", "audio", "mask"}, f"{val_mods}")
    check("eval_mask=false 时 eval 不含 mask", eval_mods == {"image", "audio"}, f"{eval_mods}")
    check(
        "旧键触发 FutureWarning",
        any(issubclass(w.category, FutureWarning) for w in caught),
        f"categories={[w.category.__name__ for w in caught]}",
    )
    # 历史配置读 mask 却没写 mask_values：与旧数据集一致，照样响亮失败
    expect_value_error(
        "旧键缺 mask_values 时抛 ValueError",
        resolve_modalities,
        {"train_mask": True},
        "train",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        use_mask_mods = resolve_modalities({"use_mask": True, "mask_values": [1, 2, 3, 4]}, "eval")
    check("旧 use_mask=true 兼容成三阶段都读 mask", use_mask_mods == {"image", "audio", "mask"})
    check(
        "use_mask 触发 FutureWarning",
        any(issubclass(w.category, FutureWarning) for w in caught),
    )


# ---------------------------------------------------------------------------
# T3：帧集合与模态无关
# ---------------------------------------------------------------------------

def test_frame_set_stable(root: Path) -> None:
    """同一 df、同一 window_frames 下，三种模态组合的样本数必须完全相等。"""
    df = _load_df(root)
    window_frames = 5
    half = (window_frames - 1) // 2
    # 每句丢首尾 half 帧：这是唯一允许裁剪样本的地方（图像窗口凑不齐 T 帧）
    expected = len(SUBJECTS) * len(TASKS) * (FAKE_FRAMES - 2 * half)

    sizes = {}
    for name, modality_list in (
        ("image", ["image"]),
        ("audio", ["audio"]),
        ("image+mask", ["image", "mask"]),
    ):
        cfg = _annot16_config(root, {"train": modality_list}, window_frames=window_frames)
        sizes[name] = len(create_dataloader(df, cfg, train=False, phase="eval").dataset)

    check("三种模态的样本数完全相同", len(set(sizes.values())) == 1, f"{sizes}")
    check("样本数等于仅按 window_frames 裁剪的结果", sizes["image"] == expected, f"{sizes['image']} / 期望 {expected}")


# ---------------------------------------------------------------------------
# T5：按需加载（同时用于确认 batch 键集合）
# ---------------------------------------------------------------------------

def test_on_demand_io(root: Path) -> None:
    """只请求某个模态时，另一路的读取函数一次都不该被调用。"""
    df = _load_df(root)
    real_open = loader_mod.Image.open
    real_load = loader_mod.torchaudio.load
    counts = {"image_open": 0, "audio_load": 0}

    def fake_open(*args, **kwargs):
        counts["image_open"] += 1
        return real_open(*args, **kwargs)

    def fake_load(*args, **kwargs):
        counts["audio_load"] += 1
        return real_load(*args, **kwargs)

    loader_mod.Image.open = fake_open
    loader_mod.torchaudio.load = fake_load
    try:
        img_cfg = _annot16_config(root, {"train": ["image"], "val": ["image"], "eval": ["image"]})
        img_ds = create_dataloader(df, img_cfg, train=False, phase="eval").dataset
        sample = img_ds[0]
        check("只请求 image 时 0 次波形解码", counts["audio_load"] == 0, f"{counts}")
        check("image 样本不含 audio 键", "audio" not in sample, f"keys={sorted(sample)}")
        check("image 样本形状为 3 通道", tuple(sample["image"].shape) == (3, FAKE_IMG_SIZE, FAKE_IMG_SIZE))

        counts.update(image_open=0, audio_load=0)
        audio_cfg = _annot16_config(root, {"train": ["audio"], "val": ["audio"], "eval": ["audio"]})
        audio_ds = create_dataloader(df, audio_cfg, train=False, phase="eval").dataset
        sample = audio_ds[0]
        check("只请求 audio 时 0 次 PNG 读取", counts["image_open"] == 0, f"{counts}")
        check("audio 样本不含 image 键", "image" not in sample, f"keys={sorted(sample)}")
        check("audio 样本带波形", tuple(sample["audio"].shape) == (round(16000 / 15),), f"{tuple(sample['audio'].shape)}")

        counts.update(image_open=0, audio_load=0)
        mask_cfg = _annot16_config(
            root, {"train": ["image", "mask"], "val": ["image", "mask"], "eval": ["image", "mask"]}
        )
        mask_ds = create_dataloader(df, mask_cfg, train=True, phase="train").dataset
        sample = mask_ds[0]
        check("image+mask 样本为 7 通道", tuple(sample["image"].shape) == (3 + 4, FAKE_IMG_SIZE, FAKE_IMG_SIZE))
        check("image+mask 不解码波形", counts["audio_load"] == 0, f"{counts}")
    finally:
        loader_mod.Image.open = real_open
        loader_mod.torchaudio.load = real_load


# ---------------------------------------------------------------------------
# T4：随机平移的采样序列与 audio 开关无关
# ---------------------------------------------------------------------------

def test_shift_rng_independent_of_audio(root: Path) -> None:
    """同一 seed 下，音频开关不改变 ``_sample_shift`` 产出的 ``center_idx`` 序列。"""
    df = _load_df(root)
    both_cfg = _annot16_config(root, {"train": ["image", "audio"]})
    img_cfg = _annot16_config(root, {"train": ["image"]})

    def sequence(cfg) -> list[tuple[int, int]]:
        dataset = create_dataloader(df, cfg, train=True, phase="train").dataset
        random.seed(0)
        return [dataset._sample_shift(dataset.df.iloc[i]) for i in range(8)]

    both = sequence(both_cfg)
    image_only = sequence(img_cfg)
    check("平移序列与 audio 开关无关", both == image_only, f"both={both[:3]} image={image_only[:3]}")
    check("平移确实生效（存在非零位移）", any(shift != 0 for _, shift in both), f"{both}")


# ---------------------------------------------------------------------------
# T6：评估端模态表
# ---------------------------------------------------------------------------

def test_require_eval_modalities() -> None:
    """每族缺必需模态时报错，多余模态只告警（不抛）。"""
    ckpt = "checkpoints/x/best_model.pt"
    check("表里覆盖了 6 个模型族", len(_FAMILY_REQUIRED_MODALITIES) == 6, f"{sorted(_FAMILY_REQUIRED_MODALITIES)}")

    expect_value_error(
        "image_mask 族 add_mask=true 时缺 mask 抛 ValueError",
        _require_eval_modalities,
        {"data": {MODALITIES_KEY: {"train": ["image"]}, "add_mask": True}},
        "image_mask",
        ckpt,
    )
    expect_value_error(
        "image_mask 族 geometry 开启时缺 mask 抛 ValueError",
        _require_eval_modalities,
        {
            "data": {MODALITIES_KEY: {"train": ["image"]}},
            "model": {"geometry": {"mode": "fuse"}},
        },
        "image_mask",
        ckpt,
    )
    # add_mask=false 且 geometry=none ⇒ 退化为 img baseline，mask 不再是必需模态
    _require_eval_modalities(
        {"data": {MODALITIES_KEY: {"train": ["image"]}}}, "image_mask", ckpt
    )
    check("image_mask 族 add_mask=false 且无几何量时不再要求 mask", True)
    expect_value_error(
        "audio 族缺 audio 抛 ValueError",
        _require_eval_modalities,
        {"data": {MODALITIES_KEY: {"train": ["image"]}}},
        "audio",
        ckpt,
    )
    expect_value_error(
        "fusion 族缺 audio 抛 ValueError",
        _require_eval_modalities,
        {"data": {MODALITIES_KEY: {"train": ["image"]}}},
        "multimodal_fusion",
        ckpt,
    )

    for family, eval_mods in (
        ("image", ["image"]),
        ("image_organ", ["image"]),
        ("contrastive", ["image"]),
        ("audio", ["audio"]),
        ("image_mask", ["image", "mask"]),
        ("multimodal_fusion", ["image", "audio"]),
    ):
        _require_eval_modalities(
            {"data": {MODALITIES_KEY: {"train": eval_mods}, "mask_values": [1, 2, 3, 4]}},
            family,
            ckpt,
        )
    check("必需模态齐备的各族全部放行", True)

    # 历史 ckpt：只有 use_mask，image_mask 族仍应放行
    _require_eval_modalities(
        {"data": {"use_mask": True, "mask_values": [1, 2, 3, 4]}}, "image_mask", ckpt
    )
    check("历史 use_mask ckpt 的 image_mask 族放行", True)

    # 多余模态只告警：不抛即可
    _require_eval_modalities(
        {"data": {MODALITIES_KEY: {"train": ["image", "audio"]}}}, "image", ckpt
    )
    check("评估端多余模态只告警不抛错", True)


# ---------------------------------------------------------------------------
# T7：TIMIT 图像族评估不解码波形
# ---------------------------------------------------------------------------

def test_timit_no_audio_decode(root: Path) -> None:
    """``create_timit_dataloader`` 在 eval 不含 audio 时完全不碰波形。"""
    timit_root = root / "USC-TIMIT"
    _write_timit_sentence(timit_root, "f1", "usctimit_mri_f1_001_005", 6, with_mask=False)
    df = build_timit_dataframe(timit_root, verbose=False)

    cfg = {
        "data": {
            "fps": 15,
            "audio_sample_rate": 16000,
            "window_frames": 1,
            "timit_audio_cache_size": 2,
            MODALITIES_KEY: {"train": ["image"], "val": ["image"], "eval": ["image"]},
        },
        "model": {"image_encoder": {"img_size": FAKE_IMG_SIZE}},
        "train": {"batch_size": 2, "num_workers": 0},
    }

    real_load = loader_mod.torchaudio.load
    count = {"n": 0}

    def fake_load(*args, **kwargs):
        count["n"] += 1
        return real_load(*args, **kwargs)

    loader_mod.torchaudio.load = fake_load
    try:
        dataset = create_timit_dataloader(df, cfg).dataset
        sample = dataset[0]
    finally:
        loader_mod.torchaudio.load = real_load

    check("TIMIT 图像族评估 0 次波形解码", count["n"] == 0, f"{count}")
    check("TIMIT 图像族样本不含 audio", "audio" not in sample, f"keys={sorted(sample)}")


# ---------------------------------------------------------------------------
# T8：启动期自检
# ---------------------------------------------------------------------------

def test_check_pipeline_modalities() -> None:
    """缺模态时报错并给出可复制的修法；配置齐备时静默通过。"""
    cfg = {"data": {MODALITIES_KEY: {"train": ["image"], "val": ["image"], "eval": ["image"]}}}
    expect_value_error(
        "缺 audio 时报错",
        check_pipeline_modalities,
        cfg,
        {"train": {"image", "audio"}},
        "train_x.py",
    )
    expect_value_error(
        "eval 缺 mask 时报错",
        check_pipeline_modalities,
        cfg,
        {"eval": {"image", "mask"}},
        "train_x.py",
    )
    check_pipeline_modalities(cfg, {"train": {"image"}, "eval": {"image"}}, "train_x.py")
    check("声明齐备时静默通过", True)

    try:
        check_pipeline_modalities(cfg, {"train": {"image", "audio"}}, "train_x.py")
    except ValueError as exc:
        check("报错信息给出修法", "audio" in str(exc) and "train:" in str(exc), str(exc))
    else:
        check("报错信息给出修法", False, "没有抛错")


def main() -> None:
    """依次跑完各组断言，最后汇总失败项并以退出码反映结果。"""
    with tempfile.TemporaryDirectory(prefix="modalities_") as tmp:
        root = Path(tmp)
        _build_fake_annot16(root)

        test_resolve_modalities_new()
        test_resolve_modalities_legacy()
        test_frame_set_stable(root)
        test_on_demand_io(root)
        test_shift_rng_independent_of_audio(root)
        test_require_eval_modalities()
        test_timit_no_audio_decode(root)
        test_check_pipeline_modalities()

    if FAILURES:
        raise SystemExit(f"\n{len(FAILURES)} 项失败：" + "；".join(FAILURES))
    print("\n全部通过")


if __name__ == "__main__":
    main()
