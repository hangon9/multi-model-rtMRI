"""B 阶段（整句帧缓存）验证：B-T1 ~ B-T9。

用合成数据（annot16 与 USC-TIMIT 两套文件名规则），不读真实语料、不联网、不跑真实训练。

运行：``python _tmp_verify/test_frame_cache.py``
"""

import hashlib
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.build_frame_cache import build_frame_cache  # noqa: E402
from data.frame_cache import (  # noqa: E402
    AUDIO_FILE,
    IMAGE_FILE,
    IMAGE_PRESENT_FILE,
    MASK_FILE,
    MASK_PRESENT_FILE,
    FrameCache,
)
from data.splits import create_dataloader  # noqa: E402
from data.USCAnnot16Loader import USCAnnot16Dataset  # noqa: E402
from data.USCTIMITLoader import USCTIMITDataset  # noqa: E402
from src.losses.loss_factory import BuildLoss  # noqa: E402
from src.models.img_only_model import ImageMultiheadClassifier  # noqa: E402

#: 18 个标签列，顺序与数据集默认值一致
LABEL_COLUMNS = [
    "Silence", "Stop", "Nasal", "Fricative", "Approximant", "Vowel",
    "Labial", "Dental", "Alveolar", "Postalveolar", "Palatal", "Velar", "Glottal",
    "Front", "Central", "Back", "Voiced", "Voiceless",
]
#: 4 个器官灰度值（顺序即 one-hot 通道顺序）
MASK_VALUES = [50, 100, 150, 200]
#: 合成图的源分辨率；与缓存里的 S 不同，顺便覆盖 Resize 路径
SOURCE_SIZE = (256, 256)
#: 缓存里的图像边长
CACHE_SIZE = 128


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------
def _label_row(frame: int) -> dict:
    """造一行 18 列标签：帧号三选一，覆盖 silence / vowel / 辅音三种门控分支。"""
    row = {name: 0.0 for name in LABEL_COLUMNS}
    if frame % 3 == 0:
        row["Silence"] = 1.0
    elif frame % 3 == 1:
        row["Vowel"] = 1.0
        row["Back"] = 1.0
    else:
        row["Stop"] = 1.0
        row["Labial"] = 1.0
        row["Voiced"] = 1.0
    return row


def _write_image(path: Path, size, seed: int) -> None:
    """写一张随机灰度 PNG（内容不重要，逐位一致性才是被测目标）。"""
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1], size[0])) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _write_mask(path: Path, size) -> None:
    """写一张四象限 mask，四个象限分别是 4 个器官灰度值。"""
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    h, w = size[1] // 2, size[0] // 2
    arr[:h, :w] = MASK_VALUES[0]
    arr[:h, w:] = MASK_VALUES[1]
    arr[h:, :w] = MASK_VALUES[2]
    arr[h:, w:] = MASK_VALUES[3]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _write_wav(path: Path, sample_rate: int, seconds: float = 3.0) -> None:
    """写一段正弦 wav（单声道）。"""
    import torchaudio

    n = int(round(sample_rate * seconds))
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    waveform = torch.sin(2 * torch.pi * 220.0 * t).unsqueeze(0) * 0.3
    path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(path), waveform, sample_rate)


def make_annot16(root: Path, n_sent: int = 3, n_frames: int = 20, sr: int = 16000):
    """造一份 USC-annot-16 形状的数据集，返回 ``(dataframe, dataset_root)``。"""
    records = []
    for sidx in range(n_sent):
        subject = f"sub{sidx // 2 + 1:03d}"
        task = f"task{sidx % 2 + 1}"
        stem = f"{subject}_{task}"
        _write_wav(root / subject / "audios" / task / f"{stem}_audio.wav", sr)
        for frame in range(n_frames):
            image = root / subject / "images" / task / f"{stem}_{frame:04d}_image.png"
            mask = root / subject / "masks" / task / f"{stem}_{frame:04d}_mask.png"
            _write_image(image, SOURCE_SIZE, seed=sidx * 1000 + frame)
            _write_mask(mask, SOURCE_SIZE)
            records.append(
                {
                    "subject": subject,
                    "task": task,
                    "frame_idx": frame,
                    "image_path": str(image),
                    "audio_path": str(root / subject / "audios" / task / f"{stem}_audio.wav"),
                    **_label_row(frame),
                }
            )
    return pd.DataFrame.from_records(records), root


def make_timit(root: Path, n_frames: int = 20, sr: int = 20000, skip_frames=(9, 10)):
    """造一份 USC-TIMIT 形状的数据集（帧号不补零），可故意漏掉几行模拟 drop_unlabeled。"""
    records = []
    for sidx, (subject, stem) in enumerate(
        [("f1", "usctimit_mri_f1_001_005"), ("f2", "usctimit_mri_f2_006_010")]
    ):
        audio = root / "audios" / subject / f"{stem}.wav"
        _write_wav(audio, sr)
        for frame in range(n_frames):
            image = root / "images" / subject / stem / f"{stem}_{frame}.png"
            mask = root / "masks" / subject / stem / f"{stem}_{frame}_mask.png"
            _write_image(image, SOURCE_SIZE, seed=sidx * 500 + frame)
            _write_mask(mask, SOURCE_SIZE)
            if subject == "f1" and frame in skip_frames:
                continue  # 模拟被 drop_unlabeled / 无图行丢掉的帧
            records.append(
                {
                    "subject": subject,
                    "task": stem,
                    "frame_idx": frame,
                    "image_path": str(image),
                    "audio_path": str(audio),
                    **_label_row(frame),
                }
            )
    return pd.DataFrame.from_records(records), root


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------
def _dataset(
    df, *, cache=None, modalities=("image", "audio"), window_frames=1,
    train=False, aug=None, sr=16000, size=CACHE_SIZE, mask_values=None,
    dataset_cls=USCAnnot16Dataset,
):
    """按测试需要构造一个数据集实例（cache=None 即走 PNG 路径）。"""
    kwargs = dict(
        image_size=size,
        target_sample_rate=sr,
        fps=15,
        window_frames=window_frames,
        train=train,
        data_augment=aug if aug is not None else False,
        modalities=set(modalities),
        mask_values=mask_values,
        frame_cache=cache,
    )
    if dataset_cls is USCTIMITDataset:
        kwargs.pop("train")
        kwargs.pop("data_augment")
        return dataset_cls(df, **kwargs)
    return dataset_cls(df, **kwargs)


def _build(df, out, *, size=CACHE_SIZE, sr=16000, modalities=("image", "mask", "audio"),
           dataset_cls=USCAnnot16Dataset, workers=1, **kwargs):
    """把缓存构建到 out 目录。"""
    return build_frame_cache(
        df, out,
        dataset_cls=dataset_cls,
        image_size=size,
        target_sample_rate=sr,
        modalities=modalities,
        workers=workers,
        verify=kwargs.pop("verify", 0),
        dataset_name=kwargs.pop("dataset_name", "synthetic"),
        **kwargs,
    )


def _seed_all(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sample_tensors(ds, indices):
    """按给定下标顺序取样，返回 {key: 拼接后的张量}，便于逐样本逐位比较。"""
    out = {"labels": [], "image": [], "audio": []}
    for idx in indices:
        sample = ds[idx]
        for key in out:
            if key in sample:
                out[key].append(sample[key])
        out.setdefault("meta", []).append((sample["subject"], sample["task"], sample["frame_idx"]))
    return out


def _assert_same(a, b, where: str):
    """逐字段逐位比较两个取样结果。"""
    for key in ("image", "audio"):
        if (key in a) != (key in b):
            raise AssertionError(f"{where}: 一侧缺少 {key}")
        if key in a:
            if len(a[key]) != len(b[key]):
                raise AssertionError(f"{where}: {key} 样本数不一致")
            for i, (ta, tb) in enumerate(zip(a[key], b[key])):
                if not torch.equal(ta, tb):
                    raise AssertionError(f"{where}: {key}[{i}] 不一致")
    for i, (la, lb) in enumerate(zip(a["labels"], b["labels"])):
        for head in la:
            if not torch.equal(la[head], lb[head]):
                raise AssertionError(f"{where}: labels[{i}][{head}] 不一致")
    if a["meta"] != b["meta"]:
        raise AssertionError(f"{where}: 样本元信息不一致")


# ---------------------------------------------------------------------------
# B-T1 / B-T2：逐位一致
# ---------------------------------------------------------------------------
def test_bt1_eval_bitwise_equal(tmp: Path):
    """eval 态：窗长 1/5/11、有/无 mask，缓存与 PNG 输出逐位相同。"""
    df, root = make_annot16(tmp / "data")
    for modalities in (("image", "audio"), ("image", "audio", "mask")):
        cache_name = "fc_" + "".join(sorted(modalities))
        build_modalities = ("image", "mask", "audio") if "mask" in modalities else ("image", "audio")
        _build(df, tmp / cache_name, modalities=build_modalities, verify=40)
        for window in (1, 5, 11):
            png_ds = _dataset(df, window_frames=window, modalities=modalities,
                              mask_values=MASK_VALUES)
            cache_ds = _dataset(df, cache=str(tmp / cache_name), window_frames=window,
                                modalities=modalities, mask_values=MASK_VALUES)
            if len(png_ds) != len(cache_ds):
                raise AssertionError(f"B-T1 窗口 {window}: 样本数不一致")
            idx = list(range(len(png_ds)))
            _assert_same(
                _sample_tensors(png_ds, idx), _sample_tensors(cache_ds, idx),
                f"B-T1 窗口={window} 模态={sorted(modalities)}",
            )
    print("[B-T1] eval 态逐位一致 ✓")


def test_bt2_train_bitwise_equal(tmp: Path):
    """train 态：图像增强全量逐位相同，音频增强（VTLP / pitch）抽 6 个样本。

    VTLP / pitch_shift 内部的 torchaudio Resample 在 16000 → int(16000*alpha) 这种近似
    不可约的采样率上非常慢（实测 ~3.5 s/样本），所以只抽几个样本验证 RNG 消费位置一致。
    """
    df, _ = make_annot16(tmp / "data")
    _build(df, tmp / "fc", modalities=("image", "mask", "audio"))
    aug_geom = {"Random_Affine": True, "random_time_shift": 2,
                "VTLP": False, "pitch_shift": False}
    aug_audio = dict(aug_geom, VTLP=True, pitch_shift=True)

    # 1) 图像仿射 + 时间平移：窗长 1/5/11 × 有/无 mask，全量比较
    for window in (1, 5, 11):
        for modalities in (("image", "audio"), ("image", "audio", "mask")):
            outs = []
            for cache in (None, str(tmp / "fc")):
                _seed_all(7)
                ds = _dataset(df, cache=cache, window_frames=window, modalities=modalities,
                              train=True, aug=aug_geom, mask_values=MASK_VALUES)
                outs.append(_sample_tensors(ds, list(range(len(ds)))))
            _assert_same(outs[0], outs[1], f"B-T2 图像增强 窗长={window} 模态={sorted(modalities)}")

    # 2) 音频增强：只比前 6 个样本（覆盖 VTLP / pitch 的随机分支即可）
    outs = []
    for cache in (None, str(tmp / "fc")):
        _seed_all(7)
        ds = _dataset(df, cache=cache, window_frames=5,
                      modalities=("image", "audio", "mask"), train=True,
                      aug=aug_audio, mask_values=MASK_VALUES)
        outs.append(_sample_tensors(ds, list(range(min(6, len(ds))))))
    _assert_same(outs[0], outs[1], "B-T2 音频增强")
    print("[B-T2] train 态逐位一致 ✓")


# ---------------------------------------------------------------------------
# B-T3 / B-T4：错误信息
# ---------------------------------------------------------------------------
def test_bt3_missing_errors(tmp: Path):
    """缺帧 / 句子不在索引 / 缺 mask：报错信息含 key 与帧号。"""
    df, root = make_annot16(tmp / "data")

    # 1) 缺帧：删掉一句的中间帧，缓存里 present=0，读到该中心帧时响亮失败
    victim = df[(df.subject == "sub001") & (df.task == "task1")]
    missing_frame = 7
    missing_path = Path(victim.iloc[missing_frame]["image_path"])
    missing_path.unlink()
    _build(df, tmp / "fc", verify=0)
    ds = _dataset(df, cache=str(tmp / "fc"), window_frames=1)
    row = ds.df[(ds.df.frame_idx == missing_frame) & (ds.df.subject == "sub001")
                & (ds.df.task == "task1")].index[0]
    try:
        ds[row]
    except ValueError as exc:
        message = str(exc)
        assert "sub001/task1" in message and str(missing_frame) in message, message
    else:
        raise AssertionError("B-T3: 缺图像帧没有报错")

    # 2) 句子不在索引：给 df 加一句缓存里没有的句子
    extra = victim.iloc[[0]].copy()
    extra["task"] = "task9"
    extra_df = pd.concat([df, extra], ignore_index=True)
    cache = FrameCache.open(tmp / "fc")
    max_frames = extra_df.groupby(["subject", "task"])["frame_idx"].max().to_dict()
    from data.frame_cache import frame_key

    key_max = {frame_key(s, t): int(m) for (s, t), m in max_frames.items()}
    try:
        cache.check_compat(CACHE_SIZE, 16000, {"image"}, key_max)
    except ValueError as exc:
        assert "sub001/task9" in str(exc), str(exc)
    else:
        raise AssertionError("B-T3: 句子不在索引时没有报错")

    # 3) 缺 mask：删掉一张 mask，请求 mask 时按被试汇总报错
    df2, root2 = make_annot16(tmp / "data2")
    mask_victim = df2[(df2.subject == "sub001") & (df2.task == "task1")]
    Path(mask_victim.iloc[5]["image_path"]).parent.parent.parent.joinpath(
        "masks", "task1", f"sub001_task1_{5:04d}_mask.png"
    ).unlink()
    _build(df2, tmp / "fc2", modalities=("image", "mask", "audio"))
    try:
        _dataset(df2, cache=str(tmp / "fc2"), modalities=("image", "mask"),
                 mask_values=MASK_VALUES)
    except ValueError as exc:
        assert "mask 覆盖不全" in str(exc) and "sub001" in str(exc), str(exc)
    else:
        raise AssertionError("B-T3: 缺 mask 没有报错")
    print("[B-T3] 缺帧 / 缺句子 / 缺 mask 报错信息正常 ✓")


def test_bt4_meta_mismatch(tmp: Path):
    """image_size / target_sample_rate 与缓存不一致时报错并提示重建。"""
    df, _ = make_annot16(tmp / "data")
    _build(df, tmp / "fc")
    for kwargs, expect in (
        ({"size": 64}, "image_size"),
        ({"sr": 22050}, "target_sample_rate"),
    ):
        try:
            _dataset(df, cache=str(tmp / "fc"), **kwargs)
        except ValueError as exc:
            assert expect in str(exc), str(exc)
        else:
            raise AssertionError(f"B-T4: {kwargs} 没有报错")
    print("[B-T4] 元数据不一致时报错 ✓")


# ---------------------------------------------------------------------------
# B-T5：spawn 多 worker
# ---------------------------------------------------------------------------
def test_bt5_spawn_workers(tmp: Path):
    """DataLoader(num_workers=2, spawn) 能迭代，且与 num_workers=0 输出一致。"""
    df, _ = make_annot16(tmp / "data")
    _build(df, tmp / "fc")
    ds = _dataset(df, cache=str(tmp / "fc"), window_frames=5, modalities=("image", "mask", "audio"),
                  mask_values=MASK_VALUES)
    single = list(DataLoader(ds, batch_size=3, num_workers=0))
    spawned = list(
        DataLoader(
            ds, batch_size=3, num_workers=2, multiprocessing_context="spawn"
        )
    )
    assert len(single) == len(spawned), "B-T5: batch 数不一致"
    for one, two in zip(single, spawned):
        assert torch.equal(one["image"], two["image"]), "B-T5: 图像批不一致"
        assert torch.equal(one["audio"], two["audio"]), "B-T5: 音频批不一致"
    print("[B-T5] spawn 多 worker 输出与单进程一致 ✓")


# ---------------------------------------------------------------------------
# B-T6：USC-TIMIT 命名
# ---------------------------------------------------------------------------
def test_bt6_timit(tmp: Path):
    """TIMIT 帧号不补零；被 df 丢掉的帧仍能作为邻帧被窗口读到。"""
    df, _ = make_timit(tmp / "data")
    _build(df, tmp / "fc", sr=16000, dataset_cls=USCTIMITDataset)
    ds = _dataset(df, cache=str(tmp / "fc"), window_frames=5, modalities=("image", "mask", "audio"),
                  sr=16000, mask_values=MASK_VALUES, dataset_cls=USCTIMITDataset)
    # 中心帧 8 的窗口是 6..10，其中 9、10 不在 DataFrame 里
    target = ds.df[(ds.df.subject == "f1") & (ds.df.frame_idx == 8)]
    assert len(target) == 1, "B-T6: 合成数据里找不到中心帧 8"
    sample = ds[target.index[0]]
    assert sample["image"].shape == (5, 7, CACHE_SIZE, CACHE_SIZE), sample["image"].shape
    # 与 PNG 路径对照，确认 9/10 两帧是真实邻帧而不是中心帧复制
    png_ds = _dataset(df, cache=None, window_frames=5, modalities=("image", "mask", "audio"),
                      sr=16000, mask_values=MASK_VALUES, dataset_cls=USCTIMITDataset)
    assert torch.equal(sample["image"], png_ds[target.index[0]]["image"]), "B-T6: 与 PNG 路径不一致"
    print("[B-T6] TIMIT 命名与被丢帧的邻帧读取正常 ✓")


# ---------------------------------------------------------------------------
# B-T7：构建确定性 / 原子性 / dry-run
# ---------------------------------------------------------------------------
_HASH_FILES = (IMAGE_FILE, IMAGE_PRESENT_FILE, MASK_FILE, MASK_PRESENT_FILE, AUDIO_FILE)


def _hashes(root: Path) -> dict:
    """对缓存的数据文件（不含 meta.json / index.json）算 MD5。"""
    return {
        name: hashlib.md5((root / name).read_bytes()).hexdigest()
        for name in _HASH_FILES
        if (root / name).is_file()
    }


def test_bt7_build(tmp: Path):
    """两次构建字节相同；中断不留 meta.json；dry-run 估算与实测一致。"""
    df, _ = make_annot16(tmp / "data")
    estimate = _build(df, tmp / "dry", dry_run=True)
    _build(df, tmp / "fc1")
    _build(df, tmp / "fc2")
    assert _hashes(tmp / "fc1") == _hashes(tmp / "fc2"), "B-T7: 两次构建的文件哈希不同"

    # dry-run 的帧级部分是精确值
    frame_bytes = sum(
        (tmp / "fc1" / name).stat().st_size
        for name in (IMAGE_FILE, IMAGE_PRESENT_FILE, MASK_FILE, MASK_PRESENT_FILE)
    )
    assert estimate["帧级模态字节"] == frame_bytes, (
        f"B-T7: dry-run 帧级估算 {estimate['帧级模态字节']} != 实际 {frame_bytes}"
    )
    audio_bytes = (tmp / "fc1" / AUDIO_FILE).stat().st_size
    diff = abs(estimate["音频字节(估)"] - audio_bytes)
    assert diff <= max(4 * 64, audio_bytes // 100), (
        f"B-T7: dry-run 音频估算 {estimate['音频字节(估)']} 与实际 {audio_bytes} 偏差过大"
    )

    # 中断：worker 抛异常时不发布目录、不留 meta.json
    import data.build_frame_cache as builder

    original = builder._fill_sentence
    calls = {"n": 0}

    def _boom(job):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("模拟中断")
        return original(job)

    builder._fill_sentence = _boom
    try:
        try:
            _build(df, tmp / "fc3")
        except RuntimeError:
            pass
        else:
            raise AssertionError("B-T7: 模拟中断没有向外抛错")
    finally:
        builder._fill_sentence = original
        # 中断发生在填充阶段，本进程仍持有 memmap 句柄；先释放，否则 Windows 删不掉目录
        builder._release_maps(tmp / "fc3.building")

    assert not (tmp / "fc3").exists(), "B-T7: 中断后发布了不完整目录"
    assert not (tmp / "fc3.building" / "meta.json").exists(), "B-T7: 中断后写了 meta.json"
    print(
        f"[B-T7] 构建确定性 / 中断原子性 / dry-run 估算正常 ✓ "
        f"(帧级 {frame_bytes / 2**20:.1f} MiB，音频≈{audio_bytes / 2**20:.2f} MiB)"
    )


# ---------------------------------------------------------------------------
# B-T8：未配置缓存时行为不变
# ---------------------------------------------------------------------------
def test_bt8_backward_compatible(tmp: Path):
    """frame_cache 未配置时走 PNG 路径，dataset 不持有缓存对象。"""
    df, root = make_annot16(tmp / "data")
    config = _make_config(root, cache=None, window_frames=5)
    loader = create_dataloader(df, config, train=False, phase="eval")
    assert loader.dataset._frame_cache is None, "B-T8: 未配置缓存却启用了"
    batch = next(iter(loader))
    assert "image" in batch and "audio" in batch, "B-T8: batch 缺键"

    # 配置了但目录不存在 → ValueError，不静默回退
    bad = _make_config(root, cache=str(tmp / "not_built"), window_frames=5)
    try:
        create_dataloader(df, bad, train=False, phase="eval")
    except ValueError as exc:
        assert "帧缓存不可用" in str(exc), str(exc)
    else:
        raise AssertionError("B-T8: 缓存目录不存在时没有报错")
    print("[B-T8] 未配置缓存行为不变；配置了但缺失则报错 ✓")


# ---------------------------------------------------------------------------
# B-T9：端到端冒烟 + 速度对比
# ---------------------------------------------------------------------------
def _make_config(root: Path, *, cache, window_frames: int) -> dict:
    """create_dataloader 需要的最小 config。"""
    return {
        "data": {
            "dataset": "USC-annot-16",
            "root": str(root),
            "fps": 15,
            "audio_sample_rate": 16000,
            "window_frames": window_frames,
            "modalities": {
                "train": ["image", "audio"],
                "val": ["image", "audio"],
                "eval": ["image", "audio"],
            },
            "frame_cache": cache,
        },
        "model": {"image_encoder": {"img_size": CACHE_SIZE}},
        "train": {
            "batch_size": 8,
            "num_workers": 0,
            "data_augment": {"Random_Affine": True, "random_time_shift": 1},
            "drop_last": False,
        },
    }


def _run_epoch(config: dict, df) -> tuple[list, float, int]:
    """跑 1 个 epoch 的最小训练循环，返回 (loss 序列, 耗时秒, 样本数)。"""
    loader = create_dataloader(df, config, train=True, phase="train")
    model = ImageMultiheadClassifier(
        num_classes=18,
        img_size=CACHE_SIZE,
        patch_size=32,
        hidden_size=32,
        mlp_dim=64,
        clf_hidden_dim=16,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        classification_task="",
        model_name="vit",
        pretrained=False,
        freeze_layers=0,
        temporal_type="none",
    )
    loss_fn = BuildLoss(classification_task="")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    losses = []
    started = time.perf_counter()
    for batch in loader:
        optimizer.zero_grad()
        output = model(batch["image"])
        loss = loss_fn(output["logits"], batch["labels"], None, None)["loss"]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    return losses, elapsed, len(loader.dataset)


def test_bt9_smoke_and_speed(tmp: Path):
    """1 个 epoch、固定种子、num_workers=0：缓存开/关的 loss 序列完全相同，并比较耗时。"""
    df, root = make_annot16(tmp / "data", n_sent=3, n_frames=40)
    _build(df, tmp / "fc", modalities=("image", "audio"))

    runs = {}
    for label, cache in (("png", None), ("cache", str(tmp / "fc"))):
        _seed_all(11)
        config = _make_config(root, cache=cache, window_frames=5)
        runs[label] = _run_epoch(config, df)

    (png_losses, png_time, n) = runs["png"]
    (cache_losses, cache_time, _) = runs["cache"]
    assert len(png_losses) == len(cache_losses), "B-T9: batch 数不一致"
    for step, (a, b) in enumerate(zip(png_losses, cache_losses)):
        assert a == b, f"B-T9: 第 {step} 步 loss 不同（{a} vs {b}）"

    # 输出张量逐位相同，但 CPU 上仍可能因算子分派有极小差异；用 0 容差已在上面的断言里保证
    print(f"[B-T9] 1 epoch loss 序列逐位相同（{len(png_losses)} 步，{n} 样本）✓")
    print(
        f"[B-T9] 速度（num_workers=0，冷启动后，{n} 样本 / {len(png_losses)} batch）: "
        f"PNG {png_time:.2f}s ({n / png_time:.1f} samples/s) → "
        f"缓存 {cache_time:.2f}s ({n / cache_time:.1f} samples/s)，"
        f"加速 {png_time / cache_time:.2f}x"
    )


def _dataset_with_geometry(df, *, cache, window, mask_values, geo_cfg):
    """构造带几何支线的数据集（B-T10 用）。"""
    return USCAnnot16Dataset(
        df,
        image_size=CACHE_SIZE,
        target_sample_rate=16000,
        fps=15,
        window_frames=window,
        train=False,
        data_augment=False,
        modalities={"image", "mask", "audio"},
        mask_values=mask_values,
        geometry_cfg=geo_cfg,
        frame_cache=cache,
    )


def test_bt10_geometry(tmp: Path):
    """几何缓存：缓存 vs PNG 逐位相同；mask_values / dist_topk 不一致时报错。"""
    from data.mask_geometry import STATIC_DIM, VALID_DIM

    df, _ = make_annot16(tmp / "data")
    out = tmp / "fc"
    _build(
        df, out,
        modalities=("image", "mask", "audio"),
        geometry=True, geometry_topk=5, mask_values=MASK_VALUES, verify=30,
    )
    geo_cfg = {"dist_topk": 5, "smooth_kernel": (0.25, 0.5, 0.25), "velocity": True}
    expect_dim = STATIC_DIM + VALID_DIM + STATIC_DIM  # 静态 + 速度 + 存在标志

    for window in (1, 5, 11):
        outs = []
        for cache in (None, str(out)):
            ds = _dataset_with_geometry(
                df, cache=cache, window=window, mask_values=MASK_VALUES, geo_cfg=geo_cfg
            )
            outs.append([ds[i]["geometry"] for i in range(len(ds))])
        for i, (a, b) in enumerate(zip(outs[0], outs[1])):
            assert a.shape == (window, expect_dim), a.shape
            if not torch.equal(a, b):
                raise AssertionError(f"B-T10 窗口={window} 样本 {i}: 几何量逐位不一致")

    # 参数不一致：dist_topk / mask_values 都必须报错
    for kwargs, expect in (
        ({"geo_cfg": dict(geo_cfg, dist_topk=3)}, "geometry_topk"),
        ({"mask_values": [1, 2, 3, 4]}, "geometry_mask_values"),
    ):
        try:
            _dataset_with_geometry(
                df, cache=str(out), window=5,
                mask_values=kwargs.get("mask_values", MASK_VALUES),
                geo_cfg=kwargs.get("geo_cfg", geo_cfg),
            )
        except ValueError as exc:
            assert expect in str(exc), str(exc)
        else:
            raise AssertionError(f"B-T10: {kwargs} 没有报错")

    # 缓存没建几何量：启用支线时必须报错（不静默回退到读 PNG）
    _build(df, tmp / "fc_nogeo", modalities=("image", "mask", "audio"))
    try:
        _dataset_with_geometry(
            df, cache=str(tmp / "fc_nogeo"), window=5,
            mask_values=MASK_VALUES, geo_cfg=geo_cfg,
        )
    except ValueError as exc:
        assert "未建几何量" in str(exc), str(exc)
    else:
        raise AssertionError("B-T10: 缓存未建几何量时没有报错")
    print("[B-T10] 几何缓存逐位一致 + 参数校验 ✓")


# ---------------------------------------------------------------------------
def main() -> int:
    """依次运行全部用例（每个用例独立临时目录）。"""
    cases = (
        test_bt1_eval_bitwise_equal,
        test_bt2_train_bitwise_equal,
        test_bt3_missing_errors,
        test_bt4_meta_mismatch,
        test_bt5_spawn_workers,
        test_bt6_timit,
        test_bt7_build,
        test_bt8_backward_compatible,
        test_bt9_smoke_and_speed,
        test_bt10_geometry,
    )
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            case(Path(tmp))
    print("\n[B] 全部 10 项通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
