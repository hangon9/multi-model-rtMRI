"""回归测：``random_time_shift`` 开启时，音频窗口必须跟图像窗口朝同一方向移动。

做法：假数据里每帧图像灰度 = 帧号 + 1，波形幅值 = 该采样点最近帧号 + 1；把
``random.randint`` 固定成 ``delta`` 后取一个中间样本，分别反读出「图像窗口中心帧」与
「音频窗口中心帧」（外加“以新中心重新切窗”的对照值）：

- ``window_frames > 1``：两个中心帧都应等于 ``frame_idx + delta``（方向靠 roll 取相反数）；
- ``window_frames == 1``：**已知限制**——单帧窗口长度恰等于一帧位移，roll 退化成整窗循环，
  音频实际不平移。这里把现状钉死（音频中心 == 原帧），以后改动会立刻暴露。

用法::

    conda activate rtmri
    python _tmp_verify/test_shift_alignment.py
"""

import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data.USCAnnot16Loader as lm  # noqa: E402
from data.USCAnnot16Loader import USCAnnot16Dataset  # noqa: E402

SR, FPS, N_FRAMES, IMG = 16000, 15, 20, 8
LABELS = [
    "Silence", "Stop", "Nasal", "Fricative", "Approximant", "Vowel", "Labial", "Dental",
    "Alveolar", "Postalveolar", "Palatal", "Velar", "Glottal", "Front", "Central", "Back",
    "Voiced", "Voiceless",
]


def build_fake(root: Path) -> pd.DataFrame:
    """写一句假数据（图像灰度 / 波形幅值都编码帧号），返回帧级 DataFrame。"""
    img_dir = root / "sub001" / "images" / "bvt"
    au_dir = root / "sub001" / "audios"
    img_dir.mkdir(parents=True)
    au_dir.mkdir(parents=True)

    rows = []
    for frame in range(N_FRAMES):
        path = img_dir / f"sub001_bvt_{frame:04d}_image.png"
        Image.fromarray(np.full((IMG, IMG), frame + 1, dtype=np.uint8)).save(path)
        rows.append({
            "subject": "sub001",
            "task": "bvt",
            "frame_idx": frame,
            "image_path": str(path),
            "audio_path": str(au_dir / "sub001_bvt.wav"),
            **{col: (1 if col == "Silence" else 0) for col in LABELS},
        })

    n_samples = int(round(N_FRAMES * SR / FPS))
    values = [int(round(n * FPS / SR)) + 1 for n in range(n_samples)]
    with wave.open(str(au_dir / "sub001_bvt.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(np.array(values, dtype=np.int16).tobytes())
    return pd.DataFrame(rows)


def probe(df: pd.DataFrame, window_frames: int, delta: int) -> tuple[int, int, int, int]:
    """取一个中间样本，返回 (图像窗口中心帧, roll 后音频中心帧, 标签帧, 重新切窗对照帧)。"""
    dataset = USCAnnot16Dataset(
        df,
        image_size=IMG,
        target_sample_rate=SR,
        fps=FPS,
        window_frames=window_frames,
        train=True,
        data_augment={"Random_Affine": False, "random_time_shift": 2},
    )
    # 取保留区间的中部：window_frames=11 会丢首尾 5 帧，下标必须落在剩余行上
    idx = len(dataset.df) // 2
    row = dataset.df.iloc[idx]
    base_frame = int(row["frame_idx"])
    real_randint = lm.random.randint
    lm.random.randint = lambda a, b: delta
    try:
        sample = dataset[idx]
    finally:
        lm.random.randint = real_randint

    image = sample["image"]
    gray = image[image.shape[0] // 2, 0, 0, 0].item() if image.dim() == 4 else image[0, 0, 0].item()
    segment = sample["audio"]

    def _center_frame(seg) -> int:
        """从窗口中心采样点反读它覆盖的帧号（幅值 = 帧号 + 1）。"""
        return int(round(seg[seg.numel() // 2].item() * 32768)) - 1

    # 对照方案：不 roll，直接以平移后的中心重新切窗（波形已缓存，代价≈0）
    recentered = _center_frame(
        dataset._load_audio_segment(row["audio_path"], base_frame + delta)
    )
    return round(gray * 255) - 1, _center_frame(segment), base_frame, recentered


def main() -> int:
    """逐组比对窗口中心帧，返回失败组数（供 run_all.py 汇总）。"""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        df = build_fake(Path(tmp))
        for window_frames in (1, 5, 11):
            for delta in (2, -2):
                img_frame, audio_frame, label_frame, recentered = probe(df, window_frames, delta)
                expected = label_frame + delta
                if window_frames > 1:
                    ok = img_frame == audio_frame == expected
                    detail = (
                        f"图像={img_frame} 音频={audio_frame} 期望={expected}"
                        f"（重新切窗对照={recentered}）"
                    )
                else:
                    # 已知限制：单帧窗口下 roll 恒等，音频停在原帧；图像仍照常平移
                    ok = img_frame == expected and audio_frame == label_frame
                    detail = f"图像={img_frame}（期望 {expected}） 音频={audio_frame}（已知限制：不平移）"
                failures += 0 if ok else 1
                print(
                    f"[{'PASS' if ok else 'FAIL'}] window_frames={window_frames} delta={delta:+d}"
                    f" — {detail}"
                )
    if failures:
        print(f"\n{failures} 组失败：音频窗口与图像窗口的方向 / 位移不一致")
    else:
        print("\n全部通过")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
