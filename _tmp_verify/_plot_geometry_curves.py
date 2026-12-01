"""临时脚本（不入库、不进 run_all）：把一句话的 22 维几何量画成曲线，肉眼看抖动与器官编号。

用途对应 `docs/plans/img_mask_geometry_plan.md` 第 8 节第一步的第 2 小步：在真实 mask 上
确认几何量的抖动程度、器官编号（灰度 1..4 = tongue / velum / upper_lips / lower_lips）
对应关系，以及「已接触的器官对 gap 是否贴着 0」。

不依赖 torch：只读 mask 文件 + `data/mask_geometry.py`，因此本机（无 GPU）秒级可跑。

用法::

    conda activate rtmri
    python _tmp_verify/_plot_geometry_curves.py                       # 默认 sub009 / bvt
    python _tmp_verify/_plot_geometry_curves.py --subject sub013 --task topic2
    python _tmp_verify/_plot_geometry_curves.py --topk 1              # 对比单一最小距离

输出：默认写到 `geometry_curves_<subject>_<task>.png`（当前目录），并打印器官覆盖率、
每对器官的 gap 统计（px）与质心均值——最后一项用来核对器官编号是否与预期一致。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.mask_geometry import (  # noqa: E402
    ORGAN_PAIRS,
    STATIC_DIM,
    frame_geometry,
    window_geometry,
)

#: 器官名字，按 ``data.mask_values`` 的顺序（灰度 1..4）对应
ORGAN_NAMES = ("tongue", "velum", "upper_lips", "lower_lips")
#: 默认数据集根目录（相对仓库根）
DEFAULT_ROOT = "data/USC-annot-16"
#: mask 基线里固定写死的 4 个器官灰度值，顺序即 one-hot 通道顺序
DEFAULT_MASK_VALUES = (1, 2, 3, 4)
#: 文件名里的帧号：``<subj>_<task>_<4 位帧号>_mask.png``
_FRAME_RE = re.compile(r"_(\d{4})_mask\.png$")


def _list_masks(root: Path, subject: str, task: str) -> tuple[list[Path], list[int]]:
    """列出某句的全部 mask 文件，并按帧号排序。

    Args:
        root: 数据集根目录（``data/USC-annot-16``）。
        subject: 被试目录名，如 ``sub009``。
        task: 任务目录名，如 ``bvt``。

    Returns:
        ``(paths, frames)``：路径与对应的帧号，均按帧号升序。

    Raises:
        FileNotFoundError: mask 目录不存在或里面没有匹配的文件时抛出。
    """
    mask_dir = root / subject / "masks" / task
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"mask 目录不存在：{mask_dir}")

    pairs = []
    for path in mask_dir.glob("*_mask.png"):
        match = _FRAME_RE.search(path.name)
        if match:
            pairs.append((int(match.group(1)), path))
    if not pairs:
        raise FileNotFoundError(f"{mask_dir} 下没有 *_<帧号>_mask.png")
    pairs.sort()
    frames = [frame for frame, _ in pairs]
    return [path for _, path in pairs], frames


def _load_static_sequence(
    paths: list[Path], topk: int, mask_values=DEFAULT_MASK_VALUES
) -> tuple[np.ndarray, np.ndarray]:
    """逐帧算静态几何量。

    Args:
        paths: 按帧号排序的 mask 路径列表。
        topk: 距离平均用的边界点数（1 = 单一最小距离）。
        mask_values: 4 个器官灰度值，顺序决定器官编号。

    Returns:
        ``(static, valid)``：``float32 [T, 22]`` 与 ``float32 [T, 4]``。

    Note:
        灰度→id 的查表与 loader 完全一致（未列入 ``mask_values`` 的灰度值算背景）；
        刻意不缩放：几何量在原始分辨率（真实数据为 84×84）上计算。
    """
    from PIL import Image

    lut = np.zeros(256, dtype=np.uint8)
    for index, value in enumerate(mask_values):
        lut[int(value)] = index + 1

    statics, valids = [], []
    for path in paths:
        ids = lut[np.array(Image.open(path))]     # [H, W]，0=背景、1..4=器官
        static, valid = frame_geometry(ids, topk=topk)
        statics.append(static)
        valids.append(valid)
    return np.stack(statics), np.stack(valids)


def _plot(
    frames: list[int],
    static: np.ndarray,
    windowed: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """把静态量与速度画成 4 个子图（标签用英文，避免本机缺中文字体时出现方块）。

    Args:
        frames: 每行的帧号，用作 x 轴。
        static: ``[T, 22]`` 逐帧静态几何量。
        windowed: ``[T, 48]`` 整句几何量（含速度与存在标志）。
        title: 图标题。
        out_path: 输出 PNG 路径。

    Note:
        整句当作一个窗口喂给 ``window_geometry`` 只是为了让「速度」的算法与训练时完全一致；
        训练时速度只在 11 帧窗口内算，因此首尾几帧的取值会略有差异。
    """
    import matplotlib

    matplotlib.use("Agg")                       # 无显示环境（HPC / 纯终端）也要能出图
    import matplotlib.pyplot as plt

    rel, area, gap = static[:, :12], static[:, 12:16], static[:, 16:22]
    velocity = windowed[:, STATIC_DIM:2 * STATIC_DIM]

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)

    # 1) 质心相对位置：每对器官两条线（dx 实线、dy 虚线）
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        axes[0].plot(frames, rel[:, 2 * n], lw=1.0, label=f"({i},{j}) dx")
        axes[0].plot(frames, rel[:, 2 * n + 1], lw=1.0, ls="--", label=f"({i},{j}) dy")
    axes[0].set_ylabel("relative centroid (/side)")
    axes[0].set_title(f"{title} — pair (i,j) = {ORGAN_PAIRS} order, organs {ORGAN_NAMES}")
    axes[0].legend(fontsize=6, ncol=4)

    # 2) 面积：sqrt(pixels)/side，等价于等效边长
    for k, name in enumerate(ORGAN_NAMES):
        axes[1].plot(frames, area[:, k], lw=1.0, label=name)
    axes[1].set_ylabel("sqrt(area) (/side)")
    axes[1].legend(fontsize=7, ncol=4)

    # 3) 器官间距：已接触的一对应贴着 0（top-k 下不会严格为 0）
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        axes[2].plot(frames, gap[:, n], lw=1.0, label=f"({i},{j})")
    axes[2].set_ylabel("gap (/side)")
    axes[2].legend(fontsize=7, ncol=3)

    # 4) 速度：只画间距那 6 维，它们最容易出现单帧抖动
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        axes[3].plot(frames, velocity[:, 16 + n], lw=1.0, label=f"gap({i},{j}) d/dt")
    axes[3].set_ylabel("velocity (per frame)")
    axes[3].set_xlabel("frame index")
    axes[3].legend(fontsize=7, ncol=3)

    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> int:
    """解析参数、算一句话的几何量、打印统计并出图。"""
    parser = argparse.ArgumentParser(description="画一句话的 22 维几何量曲线（临时诊断脚本）")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="数据集根目录")
    parser.add_argument("--subject", default="sub009", help="被试目录名")
    parser.add_argument("--task", default="bvt", help="任务目录名")
    parser.add_argument("--topk", type=int, default=5, help="距离平均的边界点数（1 = 单一最小值）")
    parser.add_argument("--out", default=None, help="输出 PNG（默认当前目录）")
    args = parser.parse_args()

    root = Path(args.root)
    paths, frames = _list_masks(root, args.subject, args.task)
    static, valid = _load_static_sequence(paths, args.topk)
    windowed = window_geometry(static, valid, velocity=True)

    # 覆盖率：缺失器官的帧会让相关特征被模型置零，占比高说明几何量不可用
    coverage = valid.mean(axis=0)
    print(f"[{args.subject}/{args.task}] {len(frames)} 帧，topk={args.topk}")
    for name, rate in zip(ORGAN_NAMES, coverage):
        print(f"  器官 {name:<11} 覆盖 {rate * 100:5.1f}% 帧")
    # 质心均值：用来核对器官编号（灰度顺序）是否与预期一致
    side = 84.0                                 # 真实 mask 为 84×84；只用于把归一化量换回像素
    rel_mean = static[:, :12].mean(axis=0).reshape(len(ORGAN_PAIRS), 2)
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        print(
            f"  对 ({i},{j}) 平均相对位置 "
            f"dx={rel_mean[n, 0] * side:+6.2f}px dy={rel_mean[n, 1] * side:+6.2f}px"
        )
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        gap_px = static[:, 16 + n] * side
        print(
            f"  对 ({i},{j}) gap 均值 {gap_px.mean():5.2f}px "
            f"中位 {np.median(gap_px):5.2f}px 接触帧占比 {(gap_px < 1e-6).mean() * 100:5.1f}%"
        )

    out_path = Path(args.out or f"geometry_curves_{args.subject}_{args.task}.png")
    _plot(frames, static, windowed, f"{args.subject}/{args.task}", out_path)
    print(f"[out] {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
