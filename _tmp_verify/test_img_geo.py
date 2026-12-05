"""几何量（G0 / E2）的本地验证（假数据、CPU、分钟级）。

覆盖 `docs/plans/img_mask_geometry_plan.md` 第 7 节的测试 1–4（几何量本身），以及三个
``model.geometry.mode`` 取值能跑起来所必需的最小守门测试：

- T1 合成 mask 上的质心 / 面积 / 接触时 gap（``dist_topk=1`` 时为 0），并核对
  ``feature_organs()`` 的列顺序与 ``frame_geometry`` 的拼接顺序一致；
- T2 二次序列的差分：内部中心差分、两端单侧差分、平滑核不改变线性段的斜率；
- T3 缺器官 / 整窗缺失：无 NaN、不造出假速度，速度在缺失帧上仍是真实斜率；
- T4 ``window_frames=11`` 时几何量确实来自 11 个不同帧，且与图像窗口帧号一一对应；
- T5 配置解析的失败语义（``mode: off`` 被 YAML 解析成布尔、``velocity`` 改维数、
  ``hidden_dim`` 不能被头数整除）；
- T6 G0（``mode: "only"``）：结构 / 梯度 / 优化器分组 / ``geo_mode`` 诊断开关 /
  小批量过拟合 + checkpoint 存取 + ``run_inference`` 冒烟（模型族 ``image_mask``）；
- T7 几何版训练循环与 baseline 循环在「几何量被忽略」的假模型上给出相同的 loss 与指标
  （两份循环是手工同步的，这是唯一的守门测试）；
- T8 E2（``mode: "fuse"``）：第 0 步与 E1 逐元素等价、梯度链路、缺几何量报错、
  误用模型类报错，以及端到端 ``run_inference``（族 ``image_mask``）。

用法::

    conda activate rtmri
    python _tmp_verify/test_img_geo.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.mask_geometry import (  # noqa: E402
    ORGAN_PAIRS,
    STATIC_DIM,
    VALID_DIM,
    feature_organs,
    frame_geometry,
    geometry_feature_dim,
    resolve_feature_cfg,
    resolve_geometry_mode,
    window_geometry,
)
from data.USCAnnot16Loader import USCAnnot16Dataset  # noqa: E402
from src.eval.inference import run_inference  # noqa: E402
from src.models.classifier import ClassificationHead  # noqa: E402
from src.models.img_geo_model import (  # noqa: E402
    GeometryEncoder,
    GeometryOnlyClassifier,
    resolve_geometry_config,
)
from src.models.img_mask_model import ImageMaskMultiheadClassifier  # noqa: E402
from train_img_baseline import NUM_CLASSES, evaluate, train_one_epoch  # noqa: E402
from train_img_mask import (  # noqa: E402
    build_optimizer,
    evaluate_geo,
    resolve_mask_model_params,
    train_one_epoch_geo,
)

#: 假数据边长：与真实 mask 一致（84×84），几何量的归一化分母也就与真实 run 相同
FAKE_IMG_SIZE = 84
#: 假数据帧数（每句）；15 帧足够让 window_frames=11 的窗口有内部帧（首尾各丢 5 帧）
FAKE_FRAMES = 15
#: 假数据的两名被试与两个任务，用于构造出非空的 unseen_* 三个测试集
SUBJECTS = ("sub001", "sub002")
TASKS = ("bvt", "topic1")
#: 18 个标签列的顺序（与 data/annot_16_prepare.py 的 META_COLUMNS 之后保持一致）
LABEL_COLUMNS = [
    "Silence", "Stop", "Nasal", "Fricative", "Approximant", "Vowel",
    "Labial", "Dental", "Alveolar", "Postalveolar", "Palatal", "Velar",
    "Glottal", "Front", "Central", "Back", "Voiced", "Voiceless",
]


# ---------------------------------------------------------------------------
# T1：合成 mask 上的静态几何量
# ---------------------------------------------------------------------------

def _two_blocks(gap_cols: int = 6) -> np.ndarray:
    """两个 10×10 器官方块，中间留 ``gap_cols`` 个背景列（器官 1 在左、2 在右）。

    Args:
        gap_cols: 两个方块之间**空列**的个数；0 表示左右相邻（接触）。

    Returns:
        ``uint8 [84, 84]`` 的 id 图，取值 {0, 1, 2}。
    """
    ids = np.zeros((FAKE_IMG_SIZE, FAKE_IMG_SIZE), dtype=np.uint8)
    ids[20:30, 10:20] = 1                       # 方块的列范围 [10, 20)
    right = 20 + gap_cols                       # 方块 2 的起始列；gap_cols=0 时紧邻 20
    ids[20:30, right:right + 10] = 2
    return ids


def test_static_geometry() -> None:
    """质心 / 面积 / 间距的数值与归一化都必须对得上手算结果。"""
    ids = _two_blocks(gap_cols=6)
    static, valid = frame_geometry(ids, topk=1)

    # 存在标志：只有器官 1、2 存在
    assert valid.tolist() == [1.0, 1.0, 0.0, 0.0], f"valid 不对：{valid.tolist()}"

    # 质心相对位置：dx = (30.5-14.5)/84、dy = 0；方块中心由列 10..19 / 26..35 决定
    assert abs(static[0] - (30.5 - 14.5) / FAKE_IMG_SIZE) < 1e-6, f"dx 不对：{static[0]}"
    assert abs(static[1]) < 1e-6, f"dy 应为 0，实际 {static[1]}"

    # 面积：sqrt(100)/84（10×10 方块，开方后相当于边长，再按图边长归一）
    assert abs(static[12] - 10.0 / FAKE_IMG_SIZE) < 1e-6, f"器官 1 面积不对：{static[12]}"
    assert abs(static[13] - 10.0 / FAKE_IMG_SIZE) < 1e-6, f"器官 2 面积不对：{static[13]}"
    # 缺失器官的面积恒为 0（只能靠 valid 区分「真的是 0」与「这一帧没有」）
    assert static[14] == 0.0 and static[15] == 0.0, "缺失器官的面积应为 0"

    # 间距：最近的边界像素相差 7 px（列 19 与列 26），减 1 后记为 6 px 的 gap
    gap_px = static[16] * FAKE_IMG_SIZE
    assert abs(gap_px - 6.0) < 1e-5, f"gap 应为 6 px（7 px 距离 -1），实际 {gap_px} px"
    # 器官 3/4 缺失 → 与之相关的间距恒为 0
    assert np.allclose(static[17:], 0.0), f"缺失器官的间距应为 0，实际 {static[16:]}"

    # 接触（相邻列）在 topk=1 下 gap 严格为 0
    touching, _ = frame_geometry(_two_blocks(gap_cols=0), topk=1)
    assert touching[16] == 0.0, f"接触时 gap 应为 0，实际 {touching[16] * FAKE_IMG_SIZE} px"

    # 特征顺序核对：前 12 维是 6 个器官对的 (dx, dy)，面积 4 维，间距 6 维
    need = feature_organs()
    assert need.shape == (STATIC_DIM, VALID_DIM), f"feature_organs 形状不对：{need.shape}"
    assert np.allclose(need[0], [1, 1, 0, 0]), "第 0 维（对 (1,2) 的 dx）应依赖器官 1、2"
    assert np.allclose(need[12], [1, 0, 0, 0]), "第 12 维（器官 1 面积）应只依赖器官 1"
    assert np.allclose(need[16], [1, 1, 0, 0]), "第 16 维（对 (1,2) 的间距）应依赖器官 1、2"
    assert ORGAN_PAIRS[0] == (1, 2) and len(ORGAN_PAIRS) == 6, "器官对顺序被改动了"
    print("[PASS] T1 静态几何量：质心 / 面积 / 间距（含接触归零）与特征顺序")


# ---------------------------------------------------------------------------
# T2：差分与平滑
# ---------------------------------------------------------------------------

def _ramp_static(T: int, column: int, values) -> np.ndarray:
    """构造 ``[T, 22]`` 的静态量，只填某一列，其余为 0。"""
    static = np.zeros((T, STATIC_DIM), dtype=np.float32)
    static[:, column] = values
    return static


def test_differencing() -> None:
    """内部中心差分、两端单侧差分；平滑核不改变线性段（含首尾复制边界）。"""
    T = 11
    t = np.arange(T, dtype=np.float32)

    # ---- 二次序列：内部中心差分恰为 2t，说明用的是 (x[t+1]-x[t-1])/2 ----
    quad = window_geometry(_ramp_static(T, 0, t ** 2), np.ones((T, 4), np.float32))
    velocity = quad[:, STATIC_DIM:2 * STATIC_DIM]   # 紧跟静态 22 维之后是速度 22 维
    assert velocity.shape == (T, STATIC_DIM), f"速度形状不对：{velocity.shape}"
    center = T // 2
    assert abs(velocity[center, 0] - 2.0 * center) < 1e-4, (
        f"中心帧应为中心差分 2t={2 * center}，实际 {velocity[center, 0]}"
    )

    # ---- 线性序列：平滑后斜率不变（权重和为 1 的对称核），但首尾各有 2 帧受边缘复制影响 ----
    linear = window_geometry(_ramp_static(T, 0, 3.0 * t), np.ones((T, 4), np.float32))
    assert np.allclose(linear[2:T - 2, STATIC_DIM], 3.0, atol=1e-5), (
        f"内部帧的斜率应恒为 3，实际 {linear[:, STATIC_DIM]}"
    )
    # 边缘复制把首尾平滑值往邻帧拉（上升段的斜率因此变小），首尾都偏小：
    # 这是已知且有意的边界行为——只有中心帧保证不受边界处理影响，所以窗口取奇数帧、
    # 模型也只读中心帧
    assert linear[0, STATIC_DIM] < 3.0 and linear[T - 1, STATIC_DIM] < 3.0, (
        f"首尾应受边缘复制影响（斜率变小），实际 {linear[[0, T - 1], STATIC_DIM]}"
    )

    # ---- 二次序列的首尾：用平滑后的单侧差分，不能等于内部公式 ----
    assert abs(velocity[0, 0] - 1.25) < 1e-4, (
        f"第 0 帧应为单侧差分 1.25（边缘复制平滑 x[t]=t² 后的结果），实际 {velocity[0, 0]}"
    )

    # ---- velocity=False 时列数降到 26，且不含速度块 ----
    no_vel = window_geometry(
        _ramp_static(T, 0, t), np.ones((T, 4), np.float32), velocity=False
    )
    assert no_vel.shape == (T, geometry_feature_dim(False)), (
        f"velocity=False 的形状应为 [(T), 26]，实际 {no_vel.shape}"
    )
    assert np.allclose(no_vel[:, STATIC_DIM:], 1.0), "末尾应是 4 维存在标志（1 = 器官存在）"
    print("[PASS] T2 差分：内部中心 / 两端单侧、平滑保持线性斜率、velocity 开关")


# ---------------------------------------------------------------------------
# T3：缺器官与整窗缺失
# ---------------------------------------------------------------------------

def test_missing_organs() -> None:
    """缺失帧不产生 NaN，也不产生假速度；整窗缺失时相关列恒为 0。"""
    T = 11
    t = np.arange(T, dtype=np.float32)

    # ---- 阶跃场景：真实值恒为 10，只在第 5 帧缺器官 ----
    # 不填补的话，第 5 帧的 0 会在差分里造出 ±5 的假速度；填补后速度应恒为 0
    valid = np.ones((T, 4), dtype=np.float32)
    valid[5] = 0.0                      # 第 5 帧所有器官都缺失（最坏情况）
    flat = window_geometry(_ramp_static(T, 0, np.full(T, 10.0, np.float32)), valid)
    assert np.isfinite(flat).all(), "缺失帧让输出出现了 NaN/Inf"
    assert abs(flat[5, 0] - 10.0) < 1e-6, (
        f"第 5 帧应填补为最近有效帧的值 10，实际 {flat[5, 0]}"
    )
    assert np.abs(flat[:, STATIC_DIM:2 * STATIC_DIM]).max() < 1e-5, (
        "常值序列上不应出现速度；出现非零说明填补没生效（0 参与了差分）"
    )
    assert flat[5, -VALID_DIM:].tolist() == [0.0, 0.0, 0.0, 0.0], "存在标志必须原样保留"

    # ---- 线性场景：远离缺失帧的内部帧斜率仍恰为 1；附近帧被平滑核洗到但无尖峰 ----
    ramp = window_geometry(_ramp_static(T, 0, t), valid)
    assert np.allclose(ramp[[2, 8], STATIC_DIM], 1.0, atol=1e-5), (
        f"距缺失帧 >=3 帧的内部斜率应仍为 1，实际 {ramp[[2, 8], STATIC_DIM]}"
    )
    # 缺失帧前后各 2 帧会被平滑核洗到（填补值进入邻帧的平滑），但偏差有界；
    # 若不填补，这里会出现 ±5 量级的尖峰
    assert np.abs(ramp[1:T - 1, STATIC_DIM] - 1.0).max() < 0.3, (
        f"缺失帧附近的速度应仍接近真实斜率 1，实际 {ramp[:, STATIC_DIM]}"
    )

    # ---- 整窗缺失：相关特征与速度都保持 0（没有观测就没有速度） ----
    valid_none = np.ones((T, 4), dtype=np.float32)
    valid_none[:, 1] = 0.0             # 器官 2 整窗缺失
    static_none = _ramp_static(T, 0, t)
    static_none[:, 0] = 0.0            # 真实数据里器官缺失时 frame_geometry 给的就是 0
    out_none = window_geometry(static_none, valid_none)
    assert np.allclose(out_none[:, 0], 0.0), "器官 2 整窗缺失时 dx 应保持 0"
    assert np.allclose(out_none[:, STATIC_DIM:2 * STATIC_DIM], 0.0), "整窗缺失时不应有速度"
    assert np.isfinite(out_none).all(), "整窗缺失让输出出现了 NaN/Inf"

    # ---- 单帧窗口：速度恒为 0，形状仍是 [1, 48] ----
    single = window_geometry(_ramp_static(1, 0, [0.5]), np.ones((1, 4), np.float32))
    assert single.shape == (1, geometry_feature_dim(True)), f"单帧形状不对：{single.shape}"
    assert np.allclose(single[0, STATIC_DIM:2 * STATIC_DIM], 0.0), (
        "单帧窗口没有差分，速度必须为 0"
    )
    print("[PASS] T3 缺器官：无 NaN、无假速度、整窗缺失归零、单帧速度为 0")


# ---------------------------------------------------------------------------
# T4：loader 的 11 帧窗口（几何量 vs 图像窗口）
# ---------------------------------------------------------------------------

def _write_moving_mask(path: Path, frame: int) -> None:
    """写一张「器官 1 随帧号下移 2 px」的 mask，使几何量能反推出读了哪几帧。

    Args:
        path: 目标路径（父目录需已存在）。
        frame: 帧号；器官 1 的行范围是 ``[10+2f, 20+2f)``，器官 2 固定在 ``[10,20) x [60,70)``，
            器官 3/4 该帧不存在（用来同时校验存在标志）。
    """
    ids = np.zeros((FAKE_IMG_SIZE, FAKE_IMG_SIZE), dtype=np.uint8)
    ids[10 + 2 * frame:20 + 2 * frame, 5:15] = 1
    ids[10:20, 60:70] = 2
    from PIL import Image

    Image.fromarray(ids).save(path)


def _write_image(path: Path, frame: int) -> None:
    """写一张整幅灰度恒为 ``frame+1`` 的假图像（灰度值编码帧号）。"""
    from PIL import Image

    Image.fromarray(
        np.full((FAKE_IMG_SIZE, FAKE_IMG_SIZE), frame + 1, dtype=np.uint8)
    ).save(path)


def _write_silent_wav(path: Path, n_frames: int) -> None:
    """写一段覆盖全部帧的 16 kHz 单声道静音 wav（mask 模式也会解码音频）。"""
    n_samples = int(round(n_frames * 16000 / 15))   # 16 kHz / 15 fps，与 data.fps 一致
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * n_samples)


def _build_fake_annot16(root: Path) -> Path:
    """按 annot-16 的目录形状生成假数据 + DataFrame CSV。

    Args:
        root: 假数据集根目录（会被创建）。

    Returns:
        生成的 CSV 路径。
    """
    rows = []
    for subject in SUBJECTS:
        for task in TASKS:
            image_dir = root / subject / "images" / task
            mask_dir = root / subject / "masks" / task
            audio_dir = root / subject / "audios"
            for path in (image_dir, mask_dir, audio_dir):
                path.mkdir(parents=True, exist_ok=True)
            for frame in range(FAKE_FRAMES):
                stem = f"{subject}_{task}_{frame:04d}"
                _write_image(image_dir / f"{stem}_image.png", frame)
                _write_moving_mask(mask_dir / f"{stem}_mask.png", frame)
                row = {
                    "subject": subject,
                    "task": task,
                    "frame_idx": frame,
                    "image_path": str(image_dir / f"{stem}_image.png"),
                    "audio_path": str(audio_dir / f"{subject}_{task}.wav"),
                }
                row.update({col: 0 for col in LABEL_COLUMNS})
                row["Silence"] = 1
                rows.append(row)
            _write_silent_wav(audio_dir / f"{subject}_{task}.wav", FAKE_FRAMES)

    csv_path = root / "DataFrame-annot-16.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _make_config(root: Path, window_frames: int = 11, geometry: dict | None = None) -> dict:
    """构造最小的 img_mask 配置（默认 ``mode: only``；CPU、无预训练权重、84×84 输入）。"""
    config = {
        "experiment_name": "img_geo_only",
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
            "window_frames": window_frames,
            "seed": 42,
            "train_mask": True,
            "eval_mask": True,
            "mask_values": [1, 2, 3, 4],
        },
        "model": {
            "geometry": geometry if geometry is not None else {
                "mode": "only",
                "dist_topk": 5,
                "velocity": True,
                "hidden_dim": 16,          # 小模型：CPU 上秒级
                "conformer_heads": 4,
                "dropout": 0.0,
            },
            "image_encoder": {
                "model_name": "ResNet50",
                "pretrained": False,
                "img_size": FAKE_IMG_SIZE,
                "freeze_layers": 0,
                "mask_channels": 4,
            },
            "classifier": {"clf_hidden_dim": 8},
            "image_temporal": {"temporal_type": "none"},
        },
        "train": {
            "batch_size": 4,
            "num_workers": 0,
            "lr_image_encoder": 1e-4,
            "lr_image_temporal": 1e-4,
            "lr_classifier": 1e-3,
            "lr_geometry": 1e-3,
            "weight_decay": 0.001,
            "data_augment": False,
        },
        "loss": {"use_class_weights": False, "bce_pos_weight": False},
        "paths": {"checkpoint_dir": str(root / "ckpt"), "log_dir": str(root / "logs")},
    }
    return config


def test_window_alignment(csv_path: Path, root: Path) -> None:
    """11 帧窗口：几何量与图像读到同一批帧，几何量确实来自 11 个不同帧。"""
    import pandas as pd

    config = _make_config(root)
    dataset = USCAnnot16Dataset(
        pd.read_csv(csv_path),
        image_size=FAKE_IMG_SIZE,
        target_sample_rate=16000,
        fps=15,
        window_frames=11,
        train=False,
        data_augment=False,
        use_mask=True,
        mask_values=[1, 2, 3, 4],
        geometry_cfg=config["model"]["geometry"],
    )
    sample = dataset[0]
    assert sample["image"].shape == (11, 3 + 4, FAKE_IMG_SIZE, FAKE_IMG_SIZE), (
        f"图像窗口形状不对：{tuple(sample['image'].shape)}"
    )
    assert sample["geometry"].shape == (11, geometry_feature_dim(True)), (
        f"几何窗口形状不对：{tuple(sample['geometry'].shape)}"
    )

    # 从图像通道 0 的均值反推窗口帧号（灰度值 = frame+1，ToTensor 除以 255）
    # 数据集已丢掉窗口越界的首尾帧，所以第 0 个样本的中心帧是 5，窗口覆盖 0..10
    frames = [
        int(round(float(sample["image"][i, 0].mean()) * 255)) - 1 for i in range(11)
    ]
    assert frames == list(range(0, 11)), f"窗口帧号应为 0..10，实际 {frames}"

    # 器官 1 每帧下移 2 px ⇒ dy（第 1 维）= -(2f)/84；几何量的 11 行应逐帧对上
    expected_dy = -2.0 * np.asarray(frames, dtype=np.float32) / FAKE_IMG_SIZE
    assert np.allclose(sample["geometry"][:, 1], expected_dy, atol=1e-6), (
        f"几何量的 dy 与图像窗口帧号对不上：\n实际 {sample['geometry'][:, 1]}\n应为 {expected_dy}"
    )
    # 11 行互不相同 ⇒ 确实读了 11 张不同的 mask，而不是重复中心帧
    assert len({round(float(v), 6) for v in sample["geometry"][:, 1]}) == 11, (
        "几何量的 11 帧出现重复值，疑似窗口退化"
    )
    # 器官 3/4 整窗缺失：存在标志恒为 0
    assert np.allclose(sample["geometry"][:, -2:], 0.0), "器官 3/4 的存在标志应为 0"

    # 配置冲突必须早失败：没有 mask 就没有几何量
    try:
        USCAnnot16Dataset(
            pd.read_csv(csv_path),
            image_size=FAKE_IMG_SIZE,
            window_frames=1,
            use_mask=False,
            geometry_cfg=config["model"]["geometry"],
        )
    except ValueError as exc:
        assert "modalities" in str(exc), f"错误信息应提示 modalities：{exc}"
    else:
        raise AssertionError("geometry_cfg 配 use_mask=False 时必须抛 ValueError")
    print("[PASS] T4 窗口对齐：几何量与图像同为 0..10 帧，11 帧互不相同")


# ---------------------------------------------------------------------------
# T5：配置解析的失败语义
# ---------------------------------------------------------------------------

def test_config_guards() -> None:
    """非法 mode / 维数 / 头数必须响亮失败，而不是静默退化。"""
    # YAML 的 off/on 会解析成布尔值：必须报错，不能当成 "none"
    for bad in (False, True):
        try:
            resolve_geometry_mode({"mode": bad})
        except ValueError as exc:
            assert "布尔" in str(exc), f"错误信息应提示布尔值：{exc}"
        else:
            raise AssertionError(f"mode={bad!r} 必须抛 ValueError")

    assert resolve_geometry_mode(None) == "none", "缺省应为 none"
    assert resolve_geometry_mode({"mode": " ONLY "}) == "only", "应容忍大小写与空白"
    assert resolve_geometry_mode({"mode": "fuse"}) == "fuse"
    try:
        resolve_geometry_mode({"mode": "fuse_later"})
    except ValueError:
        pass
    else:
        raise AssertionError("未知 mode 必须报错")

    # velocity 改维数：48 ↔ 26
    assert geometry_feature_dim(True) == 48 and geometry_feature_dim(False) == 26
    assert resolve_feature_cfg({"velocity": False})["feature_dim"] == 26

    # 平滑核必须是奇数次且权重和为 1（否则速度的「每帧」单位会漂移）
    for bad_cfg in ({"smooth_kernel": [0.5, 0.5]}, {"smooth_kernel": [0.5, 0.2, 0.2]}):
        try:
            resolve_feature_cfg(bad_cfg)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad_cfg} 必须抛 ValueError")

    # hidden_dim 不能被 conformer_heads 整除时 ConformerEncoder 会 assert，这里要提前报错
    try:
        resolve_geometry_config({"mode": "only", "hidden_dim": 30, "conformer_heads": 4})
    except ValueError as exc:
        assert "整除" in str(exc), f"错误信息应提示整除：{exc}"
    else:
        raise AssertionError("hidden_dim 不能整除头数时必须抛 ValueError")

    # 只支持 22·k+4 的维数
    try:
        GeometryEncoder(feature_dim=40)
    except ValueError:
        pass
    else:
        raise AssertionError("feature_dim=40 必须抛 ValueError")
    print("[PASS] T5 配置护栏：布尔 mode / 未知 mode / 平滑核 / 整除 / 维数")


# ---------------------------------------------------------------------------
# T6：img_geo 模型
# ---------------------------------------------------------------------------

def _g0_config(root: Path) -> dict:
    """G0（mode: only）的小配置：16 维隐藏层、4 头、无 dropout（CPU 秒级、可复现）。"""
    return _make_config(root)


def test_g0_model_structure(csv_path: Path, root: Path) -> None:
    """G0：参数量级、梯度、优化器分组、dropout/BN 语义与 ``geo_mode`` 开关。"""
    config = _g0_config(root)
    params = resolve_mask_model_params(config, "")
    assert params["geometry"]["mode"] == "only", "geometry 配置没有透传进模型实参"
    model = GeometryOnlyClassifier(**params)

    # 小模型的参数量级（hidden_dim=16 时约 1 万）：异常变大说明误建了 ResNet
    n_params = sum(p.numel() for p in model.parameters())
    assert 5_000 < n_params < 200_000, f"img_geo 参数量异常：{n_params}"
    assert not hasattr(model, "image_encoder"), "img_geo 不应构建图像编码器"

    # 结构：2 层卷积 + 1 层 Conformer + 分类头
    assert len(model.geometry.conv) == 2, "conv_layers 应为 2"
    assert len(model.geometry.temporal.layers) == 1, "conformer_layers 应为 1"

    # ---- 梯度：几何编码器第一层与分类头都要有梯度，且能把输入推到更新 ----
    model.train()
    geometry = torch.randn(4, 11, 48)
    labels = {"manner": torch.tensor([1, 2, 3, 4])}
    logits = model(image=None, geometry=geometry)["logits"]
    torch.nn.functional.cross_entropy(logits["manner"], labels["manner"]).backward()
    first_conv = model.geometry.conv[0].conv.weight
    assert first_conv.grad is not None and float(first_conv.grad.abs().sum()) > 0, (
        "几何卷积没有梯度（输入路径断了）"
    )

    # ---- 优化器分组：geometry.* 独立成组，学习率取 lr_geometry ----
    optimizer = build_optimizer(model, config)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert "geometry_decay" in groups, f"缺少 geometry 组：{sorted(groups)}"
    geo_ids = {id(p) for p in model.geometry.parameters()}
    grouped_ids = set()
    for name, group in groups.items():
        if name.startswith("geometry_"):
            grouped_ids |= {id(p) for p in group["params"]}
    assert geo_ids == grouped_ids, "几何参数没有全部落进 geometry 组"
    assert groups["geometry_decay"]["lr"] == 1e-3, (
        f"geometry 组学习率应取 train.lr_geometry，实际 {groups['geometry_decay']['lr']}"
    )
    # 归一化权重必须进 no_decay 组（否则小模型会被 weight decay 压住）。
    # 只断言几何编码器一侧：分类头的 LayerNorm 在 nn.Sequential 里，参数名是 net.0.weight，
    # 不匹配 _is_no_decay_param 的关键字——这是所有流水线共有的旧行为，本测试不管它
    no_decay_names = {
        id(p)
        for group in groups.values() if group["name"].endswith("no_decay")
        for p in group["params"]
    }
    assert id(model.geometry.conv[0].norm.weight) in no_decay_names, (
        "ConvBlock 的 LayerNorm 权重应进 no_decay 组"
    )
    assert id(model.geometry.temporal.layers[0].final_layer_norm.weight) in no_decay_names, (
        "Conformer 的 final_layer_norm 权重应进 no_decay 组"
    )

    # ---- eval 模式下确定性 + geo_mode 生效 ----
    model.eval()
    with torch.no_grad():
        base = model(geometry=geometry)["pooled_embedding"]
        again = model(geometry=geometry)["pooled_embedding"]
        assert torch.equal(base, again), "eval 模式下同一输入两次前向结果不同"

        model.geo_mode = "zero"
        zeroed = model(geometry=geometry)["pooled_embedding"]
        assert not torch.allclose(base, zeroed), "geo_mode=zero 没有改变输出"
        model.geo_mode = "shuffle"
        shuffled = model(geometry=geometry)["pooled_embedding"]
        assert shuffled.shape == base.shape, "geo_mode=shuffle 改变了形状"
        model.geo_mode = "bogus"
        try:
            model(geometry=geometry)
        except ValueError:
            pass
        else:
            raise AssertionError("非法 geo_mode 必须抛 ValueError")
        model.geo_mode = "gt"

        # 没有几何量时必须报错（配置错位要早失败，不能当成「无输入」跑下去）
        try:
            model(image=torch.zeros(4, 1, 7, 4, 4))
        except ValueError:
            pass
        else:
            raise AssertionError("geometry=None 时必须抛 ValueError")

    # ---- 单帧输入 [B, D] 也要能走（window_frames=1 的路径） ----
    with torch.no_grad():
        single = model(geometry=geometry[:, 5])["pooled_embedding"]
    assert single.shape == (4, model.geometry.out_dim), f"单帧输出形状不对：{single.shape}"
    print("[PASS] T6a G0 结构 / 梯度 / 优化器分组 / geo_mode / 单帧输入")


def test_g0_overfit_and_ckpt(root: Path) -> None:
    """G0 小批量过拟合 + checkpoint 存取：loss 真在降，权重能原样加载。"""
    torch.manual_seed(0)
    config = _g0_config(root)
    params = resolve_mask_model_params(config, "")
    model = GeometryOnlyClassifier(**params)

    # 固定一批随机几何量 + 固定标签：目标是让它背下来（过拟合是「能学」的最小证据）
    geometry = torch.randn(8, 11, 48)
    labels = {
        "manner": torch.tensor([0, 1, 2, 3, 4, 1, 2, 0]),
        "place": torch.tensor([0, 1, 2, 3, 4, 5, 6, 0]),
        "voicing": torch.tensor([0, 1, 0, 1, 0, 1, 0, 0]),
        "vowel_backness": torch.zeros(8, 3),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()
    losses = []
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        logits = model(geometry=geometry)["logits"]
        loss = torch.nn.functional.cross_entropy(logits["manner"], labels["manner"])
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.5, (
        f"40 步后 loss 没有明显下降：{losses[0]:.4f} → {losses[-1]:.4f}"
    )

    # checkpoint 往返：state_dict 存/取后输出逐元素相同
    model.eval()
    with torch.no_grad():
        before = model(geometry=geometry)["pooled_embedding"]
    ckpt_path = root / "g0_ckpt.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    reloaded = GeometryOnlyClassifier(**params)
    reloaded.load_state_dict(torch.load(ckpt_path)["model_state_dict"])
    reloaded.eval()
    with torch.no_grad():
        after = reloaded(geometry=geometry)["pooled_embedding"]
    assert torch.allclose(before, after, atol=1e-6), "checkpoint 存取后输出不一致"
    print(f"[PASS] T6b G0 过拟合：loss {losses[0]:.3f} → {losses[-1]:.3f}，ckpt 往返一致")


def test_g0_run_inference(csv_path: Path, root: Path) -> None:
    """G0 走完整 run_inference：模型族归为 image_mask、geo_mode 写进 meta。"""
    import pandas as pd

    config = _g0_config(root)
    params = resolve_mask_model_params(config, "")
    model = GeometryOnlyClassifier(**params)
    ckpt_path = root / "best_model.pt"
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

    n_expected = len(
        pd.read_csv(csv_path).query("subject == 'sub002' and task == 'bvt'")
    )
    # window_frames=11 会丢首尾各 5 帧
    n_expected -= 10
    results, meta = run_inference(ckpt_path, device="cpu", mode="unseen_speaker")
    assert meta["model_family"] == "image_mask", (
        f"G0 归 image_mask 族，实际 {meta['model_family']}"
    )
    assert meta["geo_mode"] == "gt", f"默认 geo_mode 应为 gt，实际 {meta['geo_mode']}"
    assert results["manner"]["preds"].shape == (n_expected,), (
        f"unseen_speaker 的 manner 预测数应为 {n_expected}，"
        f"实际 {results['manner']['preds'].shape}"
    )

    # 诊断路径：几何量置零也要能跑通（同一份 ckpt）
    zero_results, zero_meta = run_inference(
        ckpt_path, device="cpu", mode="unseen_speaker", geo_mode="zero"
    )
    assert zero_meta["geo_mode"] == "zero", f"geo_mode 未生效：{zero_meta['geo_mode']}"
    assert zero_results["manner"]["preds"].shape == (n_expected,), "置零后形状不一致"

    # 非法取值必须报错，而不是静默按 gt 处理
    try:
        run_inference(ckpt_path, device="cpu", mode="unseen_speaker", geo_mode="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("非法 geo_mode 必须抛 ValueError")
    print("[PASS] T6c G0 端到端 run_inference：gt / zero 两条路径 + 非法取值报错")


# ---------------------------------------------------------------------------
# T7：几何版循环 vs baseline 循环
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# T8：E2（mode: "fuse"）的语义
# ---------------------------------------------------------------------------

def _fuse_geometry_cfg() -> dict:
    """E2 的小几何配置：16 维编码器、零 dropout、默认 top-k / 速度。"""
    return {"mode": "fuse", "hidden_dim": 16, "conformer_heads": 4, "dropout": 0.0}


def test_fuse_semantics() -> None:
    """E2：零初始化支线使第 0 步等于 E1；梯度能流到几何模块；mode=none 不建几何参数。"""
    base = dict(
        num_classes=18, mask_channels=4, clf_hidden_dim=8, dropout=0.0,
        classification_task="", model_name="ResNet50", pretrained=False,
        freeze_layers=0, temporal_type="none",
    )
    e1 = ImageMaskMultiheadClassifier(**base)
    e2 = ImageMaskMultiheadClassifier(geometry=_fuse_geometry_cfg(), **base)

    # E1（mode 缺省为 none）不得出现任何几何参数：旧 checkpoint 的键集合必须完全不变
    assert not any(
        k.startswith(("geometry.", "geo_fusion.")) for k in e1.state_dict()
    ), "mode=none 时不应出现几何参数"
    assert not hasattr(e1, "geo_mode"), "mode=none 不应有 geo_mode 诊断属性"
    # E2 相对 E1 只多出「几何编码器 + 零初始化投影」两类参数
    missing, unexpected = e2.load_state_dict(e1.state_dict(), strict=False)
    assert {k.split(".")[0] for k in missing} == {"geometry", "geo_fusion"}, (
        f"E2 只该缺几何参数，实际缺 {sorted(missing)[:5]}"
    )
    assert not unexpected, f"E1 权重里出现了 E2 没有的键：{unexpected}"

    # 第 0 步等价：geo_fusion 全零 ⇒ 输出与 E1 逐元素相同（等价于以 E1 权重热启动）
    torch.manual_seed(0)
    image = torch.rand(2, 1, 3 + 4, 32, 32)
    geometry = torch.randn(2, 1, 48)
    e1.eval()
    e2.eval()
    with torch.no_grad():
        out_e1 = e1(image=image)
        out_e2 = e2(image=image, geometry=geometry)
    for task in ("manner", "place", "voicing", "vowel_backness"):
        assert torch.equal(out_e1["logits"][task], out_e2["logits"][task]), (
            f"E2 第 0 步的 {task} 头与 E1 不一致：零初始化残差投影被破坏了"
        )
    assert torch.equal(out_e1["pooled_embedding"], out_e2["pooled_embedding"]), (
        "E2 第 0 步的池化特征与 E1 不一致"
    )

    # 梯度：第 0 步只有 geo_fusion 有梯度（几何编码器梯度严格为 0），走一步后两者都有
    e2.train()
    optimizer = torch.optim.SGD(e2.parameters(), lr=0.1)
    logits = e2(image=image, geometry=geometry)["logits"]
    (logits["manner"].sum() + logits["vowel_backness"].sum()).backward()
    fusion_grad = float(e2.geo_fusion.weight.grad.abs().sum())
    encoder_grad = float(e2.geometry.conv[0].conv.weight.grad.abs().sum())
    assert fusion_grad > 0, "geo_fusion 没有梯度，残差投影学不到东西"
    assert encoder_grad == 0, (
        "第 0 步几何编码器的梯度应严格为 0（geo_fusion 权重全零堵住了反向路径），"
        f"实际 {encoder_grad}"
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    logits = e2(image=image, geometry=geometry)["logits"]
    (logits["manner"].sum() + logits["vowel_backness"].sum()).backward()
    assert float(e2.geometry.conv[0].conv.weight.grad.abs().sum()) > 0, (
        "走一步之后几何编码器仍无梯度，支线永远不会学"
    )

    # fuse 时缺 geometry 必须报错（配置 / 数据层错位不能静默跑）
    e2.eval()
    try:
        e2(image=image)
    except ValueError:
        pass
    else:
        raise AssertionError("mode=fuse 且 geometry=None 时必须抛 ValueError")

    # only 用错模型类必须报错
    try:
        ImageMaskMultiheadClassifier(geometry={"mode": "only"}, **base)
    except ValueError:
        pass
    else:
        raise AssertionError("ImageMaskMultiheadClassifier 收到 mode='only' 时必须抛 ValueError")
    print("[PASS] T8a E2：零初始化等价 E1 / 梯度链路 / 缺几何量报错 / 误用类报错")


def test_fuse_run_inference(csv_path: Path, root: Path) -> None:
    """E2 的 ckpt 能走完整 run_inference（family=image_mask，geo_mode 写进 meta）。"""
    import pandas as pd

    config = _make_config(root, window_frames=5, geometry=_fuse_geometry_cfg())
    # E2 的实验名（与 configs/img_mask_geo_fuse_ResNet50.yaml 一致）：含 mask → image_mask 族
    config["experiment_name"] = "img_mask_geo_fuse"
    params = resolve_mask_model_params(config, "")
    assert params["geometry"]["mode"] == "fuse"
    model = ImageMaskMultiheadClassifier(**params)
    ckpt_path = root / "best_model_fuse.pt"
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

    n_expected = len(
        pd.read_csv(csv_path).query("subject == 'sub002' and task == 'bvt'")
    ) - 4      # window_frames=5 会丢首尾各 2 帧
    results, meta = run_inference(ckpt_path, device="cpu", mode="unseen_speaker")
    assert meta["model_family"] == "image_mask", f"E2 模型族应为 image_mask，实际 {meta['model_family']}"
    assert meta["geo_mode"] == "gt", f"E2 默认 geo_mode 应为 gt，实际 {meta['geo_mode']}"
    assert results["manner"]["preds"].shape == (n_expected,), (
        f"预测数应为 {n_expected}，实际 {results['manner']['preds'].shape}"
    )

    # 诊断路径：几何量置零也要能跑通（同一份 ckpt）
    _, zero_meta = run_inference(
        ckpt_path, device="cpu", mode="unseen_speaker", geo_mode="zero"
    )
    assert zero_meta["geo_mode"] == "zero", f"geo_mode 未生效：{zero_meta['geo_mode']}"
    print("[PASS] T8b E2 端到端 run_inference：gt / zero 两条路径")


# ---------------------------------------------------------------------------
# T9：data.add_mask: false（图像 + 几何量，mask 不进网络）
# ---------------------------------------------------------------------------

def test_add_mask_off(csv_path: Path, root: Path) -> None:
    """``add_mask: false``：图像只 3 通道 + 几何量；模型不建 mask_conv；多余模态只告警。"""
    import warnings

    import pandas as pd

    from data.splits import (
        check_pipeline_modalities,
        resolve_add_mask,
        resolve_mask_model_channels,
    )

    config = _make_config(root, window_frames=5, geometry=_fuse_geometry_cfg())
    config["data"]["add_mask"] = False

    # ---- 派生：add_mask=false ⇒ 0 个 mask 通道（与模态无关） ----
    assert resolve_add_mask(config) is False
    assert resolve_mask_model_channels(config) == 0

    # ---- 数据集：3 通道图像 + 几何量（mask 仍被读，用来算几何量） ----
    dataset = USCAnnot16Dataset(
        pd.read_csv(csv_path),
        image_size=FAKE_IMG_SIZE,
        window_frames=5,
        train=False,
        modalities={"image", "mask"},
        mask_values=[1, 2, 3, 4],
        add_mask=False,
        geometry_cfg=config["model"]["geometry"],
    )
    sample = dataset[0]
    assert sample["image"].shape == (5, 3, FAKE_IMG_SIZE, FAKE_IMG_SIZE), (
        f"add_mask=false 时图像应为 3 通道，实际 {tuple(sample['image'].shape)}"
    )
    assert sample["geometry"].shape == (5, 48), "几何量必须仍然提供"

    # ---- 模型：没有 mask_conv，参数名与 img baseline 逐字相同 ----
    params = resolve_mask_model_params(config, "")
    assert params["mask_channels"] == 0
    model = ImageMaskMultiheadClassifier(**params)
    assert model.image_encoder.mask_conv is None, "add_mask=false 时不应建 mask_conv"
    assert not any(
        k.startswith("image_encoder.mask_conv") for k in model.state_dict()
    ), "state_dict 里不应出现 mask_conv"
    from src.models.img_only_model import ImageMultiheadClassifier

    baseline_keys = set(ImageMultiheadClassifier(
        num_classes=18, img_size=FAKE_IMG_SIZE, clf_hidden_dim=8, dropout=0.0,
        model_name="ResNet50", pretrained=False, temporal_type="none",
    ).state_dict()) & set(model.state_dict())
    # 除几何支线外，其余键与 baseline 完全一致
    extra = {
        k for k in model.state_dict()
        if not k.startswith(("geometry.", "geo_fusion."))
    } - baseline_keys
    assert not extra, f"add_mask=false 时不应有 baseline 以外的参数：{sorted(extra)[:5]}"

    # ---- forward：3 通道 + 几何量 ----
    model.eval()
    with torch.no_grad():
        out = model(
            image=torch.rand(2, 1, 3, 32, 32),
            geometry=torch.randn(2, 1, 48),
        )
    assert out["pooled_embedding"].shape == (2, model.image_encoder.output_dim)

    # ---- 语义：add_mask=false + mode=none ⇒ 退化为 img baseline，只告警不报错 ----
    degenerate = _make_config(root, window_frames=5, geometry={"mode": "none"})
    degenerate["data"]["add_mask"] = False
    assert resolve_mask_model_channels(degenerate) == 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_pipeline_modalities(
            degenerate,
            {p: {"image"} for p in ("train", "val", "eval")},
            "test_img_geo.py",
        )
    assert any("用不到的模态" in str(w.message) for w in caught), (
        "多余模态（mask）应该只告警不报错"
    )
    # 评估端同理：image_mask 族在这个配置下不再要求 eval 读 mask
    from src.eval.inference import _require_eval_modalities

    degenerate["data"]["modalities"] = {p: ["image"] for p in ("train", "val", "eval")}
    _require_eval_modalities(degenerate, "image_mask", "(fake ckpt)")   # 不应抛异常

    # ---- 缺必需模态仍然报错 ----
    missing = _make_config(root, window_frames=5, geometry=_fuse_geometry_cfg())
    missing["data"]["modalities"] = {p: ["image"] for p in ("train", "val", "eval")}
    try:
        check_pipeline_modalities(
            missing,
            {p: {"image", "mask"} for p in ("train", "val", "eval")},
            "test_img_geo.py",
        )
    except ValueError as exc:
        assert "需要模态" in str(exc), f"错误信息应指出缺模态：{exc}"
    else:
        raise AssertionError("缺必需模态必须抛 ValueError")
    print("[PASS] T9 add_mask=false：3 通道图像 + 几何量、无 mask_conv、多余模态只告警")


def test_add_mask_off_run_inference(csv_path: Path, root: Path) -> None:
    """图像+几何量的 ckpt 走完整 run_inference（族 image_mask，只用 3 通道）。"""
    import pandas as pd

    config = _make_config(root, window_frames=5, geometry=_fuse_geometry_cfg())
    config["experiment_name"] = "img_geo_fuse_image"
    config["data"]["add_mask"] = False

    model = ImageMaskMultiheadClassifier(**resolve_mask_model_params(config, ""))
    ckpt_path = root / "best_model_no_mask.pt"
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

    n_expected = len(
        pd.read_csv(csv_path).query("subject == 'sub002' and task == 'bvt'")
    ) - 4
    results, meta = run_inference(ckpt_path, device="cpu", mode="unseen_speaker")
    assert meta["model_family"] == "image_mask", f"模型族不对：{meta['model_family']}"
    assert meta["geo_mode"] == "gt"
    assert results["manner"]["preds"].shape == (n_expected,), (
        f"预测数应为 {n_expected}，实际 {results['manner']['preds'].shape}"
    )
    print("[PASS] T9b 图像+几何量 ckpt 的 run_inference（3 通道输入）")


class _ImageOnlyStub(torch.nn.Module):
    """假模型：只用图像的全局均值接分类头，``geometry`` 形参被接受但忽略。

    用途是给「baseline 训练循环」与「几何版训练循环」喂同一个模型与同一批数据：两份循环
    是手工同步的副本，只有当几何量确实不参与计算时，两者的 loss / acc 才必须逐元素相等。

    Args:
        num_classes: 分类头占位维数（多任务模式传 18，与其它流水线一致）。
        clf_hidden_dim: 分类头隐层宽度。
        classification_task: ``""`` 为四头多任务。
    """

    def __init__(self, num_classes=18, clf_hidden_dim=8, classification_task=""):
        super().__init__()
        self.classification_task = classification_task or ""
        # 4 维手工特征：均值、均值²、sin(均值)、常数偏置列
        self.classifier = ClassificationHead(
            input_type="pooled",
            input_dim=4,
            hidden_dim=clf_hidden_dim,
            dropout=0.0,
            classification_task=classification_task,
            num_classes=num_classes,
            gated=True,
        )

    def forward(self, image=None, classification_task=None, geometry=None):
        """``[B,T,C,H,W]`` 图像 → 4 维手工特征 → 分类头；``geometry`` 不参与计算。"""
        pooled = image.mean(dim=(1, 2, 3, 4))
        feats = torch.stack(
            [pooled, pooled ** 2, torch.sin(pooled), torch.ones_like(pooled)], dim=-1
        )
        active = self.classification_task if classification_task is None else classification_task
        return {"logits": self.classifier(feats, classification_task=active),
                "pooled_embedding": feats}


def test_loop_equivalence(root: Path) -> None:
    """几何版循环与 baseline 循环在「忽略几何量」的假模型上给出相同的 loss 与指标。"""
    torch.manual_seed(0)
    config = _g0_config(root)
    batch = {
        "image": torch.rand(6, 3, 7, 8, 8),
        "geometry": torch.randn(6, 3, 48),
        "labels": {
            "manner": torch.tensor([0, 1, 2, 3, 4, 1]),
            "place": torch.tensor([0, 1, 2, 3, 4, 5]),
            "voicing": torch.tensor([0, 1, 0, 1, 0, 1]),
            # multi-hot 多标签：每帧 3 个标签位置，全 0 的行会被 BCE 忽略
            "vowel_backness": torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                 [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
            ),
        },
    }
    loader = [batch] * 2      # 循环只要求可迭代，两份循环拿同一份引用即可
    criterion = _build_criterion(config)

    baseline_model = _ImageOnlyStub()
    geo_model = _ImageOnlyStub()
    geo_model.load_state_dict(baseline_model.state_dict())

    # lr=0：两边都不更新参数，loss 逐元素可比（否则会因更新顺序掩盖差异）
    opt_a = torch.optim.SGD(baseline_model.parameters(), lr=0.0)
    opt_b = torch.optim.SGD(geo_model.parameters(), lr=0.0)

    train_a = train_one_epoch(
        baseline_model, loader, criterion, opt_a, None, torch.device("cpu"),
        classification_task="", grad_clip=None,
    )
    train_b = train_one_epoch_geo(
        geo_model, loader, criterion, opt_b, None, torch.device("cpu"),
        classification_task="", grad_clip=None,
    )
    for key in ("loss", "cls_loss", "loss_manner", "loss_place"):
        assert abs(train_a[key] - train_b[key]) < 1e-6, (
            f"训练循环的 {key} 不一致：baseline={train_a[key]}、geo={train_b[key]}"
        )
    assert train_a["acc"] == train_b["acc"], f"acc 不一致：{train_a['acc']} vs {train_b['acc']}"

    val_a = evaluate(
        baseline_model, loader, criterion, torch.device("cpu"),
        classification_task="", name="val",
    )
    val_b = evaluate_geo(
        geo_model, loader, criterion, torch.device("cpu"),
        classification_task="", name="val",
    )
    assert abs(val_a["loss"] - val_b["loss"]) < 1e-6, "验证 loss 不一致"
    assert val_a["f1"] == val_b["f1"], f"验证 F1 不一致：{val_a['f1']} vs {val_b['f1']}"
    print("[PASS] T7 两份循环：同一模型上 loss / acc / macro-F1 完全一致")


def _build_criterion(config: dict):
    """按 img_geo 配置建 ``BuildLoss``（无类别权重，损失口径与真实 run 相同）。"""
    from train_img_baseline import build_loss_from_config

    return build_loss_from_config(config, torch.device("cpu"))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """跑全部断言，任一失败即返回非零退出码。"""
    test_static_geometry()
    test_differencing()
    test_missing_organs()
    test_config_guards()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "USC-annot-16"
        csv_path = _build_fake_annot16(root)
        test_window_alignment(csv_path, root)
        test_g0_model_structure(csv_path, root)
        test_g0_overfit_and_ckpt(root)
        test_g0_run_inference(csv_path, root)
        test_fuse_semantics()
        test_fuse_run_inference(csv_path, root)
        test_add_mask_off(csv_path, root)
        test_add_mask_off_run_inference(csv_path, root)
        test_loop_equivalence(root)

    print("\n[test_img_geo] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
