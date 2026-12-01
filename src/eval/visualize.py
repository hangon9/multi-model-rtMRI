"""
src/eval/visualize.py

Generate evaluation/training visualizations and save them as PNG files without GUI popups.

Expected inputs (flexible):
  --history_dir: directory containing per-fold history files, e.g. fold1_history.json/csv,
                 history_fold1.json/csv, fold1_metrics.json, etc.
  --checkpoint_dir: directory containing checkpoints, e.g. fold1_best.pt, best_model.pt.
  --report_dir: directory containing per-task classification reports/confusion inputs.
  --output_dir: directory to save generated PNGs.

Supported history formats:
  JSON: list[dict] or dict containing one of: history, epochs, records, metrics.
  CSV: columns such as epoch, train_loss, val_loss, train_cls_loss, val_cls_loss,
       train_contrast_loss, val_contrast_loss.

Supported task report formats:
  1) sklearn classification_report output JSON: {label: {precision, recall, f1-score, support}, ...,
     "macro avg": {...}}
  2) compact JSON: {"per_class": {label: {"precision": ..., "recall": ..., "f1": ...}},
                    "confusion_matrix": [[...]], "class_names": [...]}

The script intentionally avoids project-specific imports except an optional CLASS_NAMES import.
Adapt TASKS / CLASS_NAMES_FALLBACK below if your project stores labels elsewhere.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.f1 import resolve_f1_best_epoch

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from sklearn.metrics import ConfusionMatrixDisplay
except Exception:  # pragma: no cover
    ConfusionMatrixDisplay = None

# Prefer your project's canonical class names if available.
try:
    from src.eval.evaluate import CLASS_NAMES as PROJECT_CLASS_NAMES
except Exception:  # pragma: no cover
    PROJECT_CLASS_NAMES = None

TASKS = ("manner", "place", "voicing", "vowel_backness")
#: 分类头顺序：plot_fold_head_loss 的默认子图顺序（与 TASKS 同源，单独命名以表“逐头”语义）
_HEAD_TASKS = TASKS
PAPER_MACRO_F1 = {
    "manner": 0.81,
    "place": 0.78,
    "voicing": 0.88,
}

# Fallback only; replace with your actual labels if import above is unavailable.
CLASS_NAMES_FALLBACK: Dict[str, List[str]] = {
    "manner": [],
    "place": [],
    "voicing": [],
    "vowel_backness": [],
}


# -----------------------------
# Generic loading helpers
# -----------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def natural_key(path: Path) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def find_first_existing(candidates: Iterable[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def unwrap_records(obj: Any) -> Any:
    """Unwrap common metric containers."""
    if isinstance(obj, dict):
        for key in ("history", "epochs", "records", "metrics", "log"):
            if key in obj:
                return obj[key]
    return obj


def history_to_dataframe(obj: Any) -> pd.DataFrame:
    obj = unwrap_records(obj)
    if isinstance(obj, list):
        df = pd.DataFrame(obj)
    elif isinstance(obj, dict):
        # dict of lists/scalars -> DataFrame
        df = pd.DataFrame(obj)
    else:
        raise ValueError("Unsupported history JSON structure; expected list[dict] or dict.")

    # Normalize common alternative names.
    rename = {
        "epoch_idx": "epoch",
        "epochs": "epoch",
        "training_loss": "train_loss",
        "valid_loss": "val_loss",
        "validation_loss": "val_loss",
        "train_classification_loss": "train_cls_loss",
        "val_classification_loss": "val_cls_loss",
        "valid_cls_loss": "val_cls_loss",
        "validation_cls_loss": "val_cls_loss",
        "train_contrastive_loss": "train_contrast_loss",
        "val_contrastive_loss": "val_contrast_loss",
        "valid_contrast_loss": "val_contrast_loss",
        "validation_contrast_loss": "val_contrast_loss",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    if "epoch" not in df.columns:
        df.insert(0, "epoch", np.arange(1, len(df) + 1))

    df["epoch"] = pd.to_numeric(df["epoch"], errors="coerce")
    # If epochs are zero-based, display as 1-based.
    if len(df) and df["epoch"].min() == 0:
        df["epoch"] = df["epoch"] + 1

    for col in df.columns:
        if col != "epoch":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("epoch").reset_index(drop=True)


def load_history(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return history_to_dataframe(pd.read_csv(path))
    if path.suffix.lower() == ".json":
        return history_to_dataframe(read_json(path))
    raise ValueError(f"Unsupported history file: {path}")


def discover_history_files(history_dir: Path) -> Dict[int, Path]:
    patterns = ["fold*_history.json", "history_fold*.json", "fold*_metrics.json", "fold*.json",
                "fold*_history.csv", "history_fold*.csv", "fold*_metrics.csv", "fold*.csv"]
    files: List[Path] = []
    for pat in patterns:
        files.extend(history_dir.glob(pat))
    files = sorted(set(files), key=natural_key)

    out: Dict[int, Path] = {}
    for p in files:
        m = re.search(r"fold[_-]?(\d+)", p.stem, flags=re.IGNORECASE)
        if m:
            out.setdefault(int(m.group(1)), p)
    return out


def safe_torch_load(path: Path) -> Mapping[str, Any]:
    if torch is None or not path.exists():
        return {}
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return {}


def extract_meta(ckpt: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("meta", "metadata", "checkpoint_meta"):
        if isinstance(ckpt.get(key), Mapping):
            return ckpt[key]  # type: ignore[index]
    return ckpt


def discover_checkpoint_for_fold(checkpoint_dir: Path, fold: int) -> Optional[Path]:
    candidates = [
        checkpoint_dir / f"fold{fold}_best.pt",
        checkpoint_dir / f"fold{fold}.pt",
        checkpoint_dir / f"best_fold{fold}.pt",
        checkpoint_dir / f"fold_{fold}_best.pt",
        checkpoint_dir / f"fold_{fold}.pt",
    ]
    found = find_first_existing(candidates)
    if found:
        return found
    matches = sorted(checkpoint_dir.glob(f"*fold*{fold}*.pt"), key=natural_key)
    return matches[0] if matches else None


def load_checkpoint_meta(checkpoint_dir: Path, fold: Optional[int] = None, best_model_name: str = "best_model.pt") -> Mapping[str, Any]:
    if fold is None:
        path = checkpoint_dir / best_model_name
    else:
        path = discover_checkpoint_for_fold(checkpoint_dir, fold)
        if path is None:
            return {}
    return extract_meta(safe_torch_load(path))


#: 每类流水线的 loss 分项子图配置：``(子图标题, train 列, val 列或 None)``。
#: ``val`` 为 ``None`` 表示该分项只在训练期存在（如 kd 的蒸馏项，验证不跑教师）。
#: 不在表里的流水线（image / audio / fusion）不画 components 图。
LOSS_COMPONENTS_BY_FAMILY: Dict[str, Tuple[Tuple[str, str, Optional[str]], ...]] = {
    "contrast": (
        ("Classification Loss", "train_cls_loss", "val_cls_loss"),
        ("Contrast Loss", "train_contrast_loss", "val_contrast_loss"),
    ),
    "kd": (
        ("Classification Loss", "train_cls_loss", "val_cls_loss"),
        ("KD Loss (logit)", "train_kd_loss", None),
        ("KD Feature Loss", "train_kd_feat_loss", None),
        ("Total Loss (cls + distill)", "train_loss", None),
    ),
}


def plot_fold_loss(df: pd.DataFrame, fold: int, out_dir: Path) -> None:
    """绘制单折的 train/val 总损失曲线。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch`` 与 ``train_loss``/``val_loss``。
        fold: 折号，用于标题与文件名 ``fold{N}_loss.png``。
        out_dir: 图片输出目录（已存在）。

    Note:
        这里刻意不标 best epoch：五个流水线的选模已统一为验证集 F1 均值，最优 epoch 的
        竖线画在 ``fold{N}_f1.png`` 上（见 :func:`plot_fold_f1`）。在 loss 图上标 F1 选出的
        epoch 只会让人误以为它是 loss 最小值。
    """
    fig, ax = plt.subplots(figsize=(9, 5.2))

    # 两条曲线口径：均来自日志的 ``loss`` 字段（各流水线的总损失）
    if "train_loss" in df.columns:
        ax.plot(df["epoch"], df["train_loss"], linestyle="-", label="train_loss")
    if "val_loss" in df.columns:
        val_df = df[["epoch", "val_loss"]].dropna()
        ax.plot(val_df["epoch"], val_df["val_loss"], linestyle="--", marker="*", markersize=9, label="val_loss")

    ax.set_title(f"Fold {fold} Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"fold{fold}_loss.png", dpi=200)
    plt.close(fig)


def plot_fold_loss_components(
    df: pd.DataFrame,
    fold: int,
    out_dir: Path,
    components: Optional[Sequence[Tuple[str, str, Optional[str]]]] = None,
) -> None:
    """绘制单折的损失分项曲线（每个分项一个子图）。

    分项内容按流水线不同，由调用方传 ``LOSS_COMPONENTS_BY_FAMILY[family]``；
    不传时用旧的 cls + contrast 两格（兼容 ``python -m src.eval.visualize``）。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch``。
        fold: 折号，用于标题与文件名 ``fold{N}_loss_components.png``。
        out_dir: 图片输出目录（已存在）。
        components: ``(子图标题, train 列, val 列或 None)`` 序列；``val`` 为 ``None``
            或该列全为 NaN 时只画 train 曲线（图例标 ``train only``）。

    Note:
        整个分项都无数据时该子图只标注 ``n/a``，不会抛异常——单任务 run 的验证
        分项、旧日志里缺失的 kd 分项都会走到这条路径。
    """
    if components is None:
        components = LOSS_COMPONENTS_BY_FAMILY["contrast"]

    # 子图布局：≤3 个时分一行，4 个（kd）用 2×2，避免子图过扁
    n_panels = len(components)
    if n_panels <= 3:
        fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 4.8), sharex=True, squeeze=False)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

    for ax, (title, train_col, val_col) in zip(axes.flat, components):
        plotted = False

        # train 侧：实线，每个 epoch 都有点
        if train_col in df.columns and df[train_col].notna().any():
            ax.plot(df["epoch"], df[train_col], linestyle="-", label=train_col)
            plotted = True

        # val 侧：只在验证 epoch 有点；列不存在或全 NaN（如 kd 的蒸馏项）就不画
        has_val = val_col is not None and val_col in df.columns and df[val_col].notna().any()
        if has_val:
            val_df = df[["epoch", val_col]].dropna()
            ax.plot(val_df["epoch"], val_df[val_col], linestyle="--", marker="*", markersize=8, label=val_col)
            plotted = True

        ax.set_title(title if plotted else f"{title} (n/a)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        if plotted:
            if not has_val:
                # 显式标注“只有训练曲线”，避免读者误以为验证段全为 0 或被裁掉。
                # 图内文本保持 ASCII：matplotlib 默认字体没有中文字形，中文会渲染成方块。
                ax.plot([], [], linestyle="--", color="none", label="train only (no val term)")
            ax.legend()

    fig.suptitle(f"Fold {fold} Loss Components")
    fig.tight_layout()
    fig.savefig(out_dir / f"fold{fold}_loss_components.png", dpi=200)
    plt.close(fig)


def plot_fold_head_loss(
    df: pd.DataFrame,
    fold: int,
    out_dir: Path,
    tasks: Sequence[str] = _HEAD_TASKS,
) -> None:
    """绘制单折四个分类头的 train/val 损失曲线（2×2 子图）。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch`` 与 ``{train,val}_loss_{task}`` 列。
        fold: 折号，用于标题与文件名 ``fold{N}_head_loss.png``。
        out_dir: 图片输出目录（已存在）。
        tasks: 分类头名序列，默认四个头。

    Note:
        单任务 run 只有被训练的那个头有值，其余子图标 ``n/a``；两列全 NaN 时
        该子图不会产生任何曲线，也不会报错。
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, task in zip(axes.flat, tasks):
        train_col = f"train_loss_{task}"
        val_col = f"val_loss_{task}"
        plotted = False

        if train_col in df.columns and df[train_col].notna().any():
            ax.plot(df["epoch"], df[train_col], linestyle="-", label=train_col)
            plotted = True
        if val_col in df.columns and df[val_col].notna().any():
            val_df = df[["epoch", val_col]].dropna()
            ax.plot(val_df["epoch"], val_df[val_col], linestyle="--", marker="*", markersize=8, label=val_col)
            plotted = True

        ax.set_title(task.capitalize() if plotted else f"{task.capitalize()} (n/a)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        if plotted:
            ax.legend()

    fig.suptitle(f"Fold {fold} Per-head Loss")
    fig.tight_layout()
    fig.savefig(out_dir / f"fold{fold}_head_loss.png", dpi=200)
    plt.close(fig)


#: 从 experiment_name / ckpt 目录名推断画图族的关键词表：顺序敏感（``kd_…_ResNet50``
#: 同时含 kd 与 resnet，必须先命中蒸馏）。
_PLOT_FAMILY_NAME_KEYWORDS = (
    ("kd", ("kd_", "distill")),
    ("contrast", ("contrast",)),
    ("fusion", ("fusion", "multimodal")),
    ("audio", ("wav2vec", "hubert", "xlsr", "wav_baseline", "audio")),
    ("image", ("img", "resnet", "vit")),
)

#: ``--model`` 的内部标签（inference 模块的四类）→ 画图族
_HINT_TO_PLOT_FAMILY = {
    "image": "image",
    # mask oracle 与 image 共用一套 loss 曲线（多出来的 mask 输入不产生新的 loss 分项）
    "image_mask": "image",
    # img_organ 也算 image：分割损失只写进 metrics.jsonl，首版不画 seg 面板
    "image_organ": "image",
    "audio": "audio",
    "multimodal_fusion": "fusion",
    "contrastive": "contrast",
}


def _load_checkpoint_config(checkpoint_path: Path) -> Mapping[str, Any]:
    """读取 ckpt 内嵌的 ``config``，只用于画图时的流水线判定。

    Args:
        checkpoint_path: ckpt 文件路径，或包含 ckpt 的目录。目录时优先
            ``best_model.pt``，其次取排序后的第一个 ``*.pt``。

    Returns:
        ckpt 里的 ``config`` 字典；文件缺失、加载失败或没有 ``config`` 键时返回空 dict
        （调用方据此走后续兜底）。

    Note:
        ``weights_only=False`` 与仓库其余脚本一致；加载只发生在 CPU，不占显存。
    """
    if checkpoint_path.is_dir():
        preferred = checkpoint_path / "best_model.pt"
        candidates = [preferred] if preferred.exists() else sorted(checkpoint_path.glob("*.pt"))
        if not candidates:
            return {}
        checkpoint_path = candidates[0]
    ckpt = safe_torch_load(checkpoint_path)
    config = ckpt.get("config") if isinstance(ckpt, Mapping) else None
    return config if isinstance(config, Mapping) else {}


def resolve_plot_family(
    checkpoint_path: Path,
    log_df: Optional[pd.DataFrame] = None,
    hint: Optional[str] = None,
) -> str:
    """判定该 run 属于哪条流水线，决定出哪一套 loss 图。

    优先级：ckpt 内嵌 config（最可靠，可区分 kd 与 image）→ ``hint``（``--model``
    的翻译结果）→ 日志列特征 → 默认 ``image``。

    Args:
        checkpoint_path: ckpt 路径或其所在目录；读不到 config 时不影响后续兜底。
        log_df: :func:`src.eval.parse_logs.parse_training_log` 的输出；用其列判断
            是否出现过 kd / contrast / f1 专属字段。可为 ``None``。
        hint: 内部模型族标签（``image`` / ``audio`` / ``multimodal_fusion`` /
            ``contrastive``），通常来自 CLI ``--model``；``None`` 表示未指定。

    Returns:
        ``"image"`` / ``"audio"`` / ``"fusion"`` / ``"contrast"`` / ``"kd"`` 之一。

    Note:
        本函数与 :func:`src.eval.inference._resolve_model_family` **刻意分开**：后者的
        返回值会进 ``_build_model``，不能多出 ``kd`` 这个标签（kd 学生就是 image 分支）。
        判定结果会打印到 stdout 便于在集群上核对。
    """
    config = _load_checkpoint_config(Path(checkpoint_path))

    # 1) ckpt 内嵌 config：distill > contrast > fusion > 实验名关键词
    family, reason = None, ""
    if config:
        model_cfg = config.get("model") or {}
        if config.get("distill"):
            family, reason = "kd", "ckpt config 含 distill 块"
        elif (model_cfg.get("contrast") or {}).get("enabled"):
            family, reason = "contrast", "ckpt config model.contrast.enabled=true"
        elif model_cfg.get("fusion"):
            family, reason = "fusion", "ckpt config 含 model.fusion"
        else:
            name = str(config.get("experiment_name") or "").lower()
            for candidate, keywords in _PLOT_FAMILY_NAME_KEYWORDS:
                if any(keyword in name for keyword in keywords):
                    family, reason = candidate, f"ckpt config experiment_name={name!r}"
                    break

    # 2) CLI hint（只覆盖四类，kd 必须靠 config 或日志列）
    if family is None and hint in _HINT_TO_PLOT_FAMILY:
        family, reason = _HINT_TO_PLOT_FAMILY[hint], f"--model hint={hint!r}"

    # 3) 日志列特征：蒸馏 / 对比分项只由对应流水线写出。
    #    注意不要再拿 ``val_f1_*`` 判 fusion：F1 选模推广后所有流水线都写这些列，会误判。
    if family is None and log_df is not None:
        if "train_kd_loss" in log_df.columns and log_df["train_kd_loss"].notna().any():
            family, reason = "kd", "日志含 loss_kd 分项"
        elif "train_contrast_loss" in log_df.columns and log_df["train_contrast_loss"].notna().any():
            family, reason = "contrast", "日志含 contrast_loss 分项"

    if family is None:
        family, reason = "image", "无判定信息，默认按 image 处理"

    print(f"[visualize] plot family = {family}  ({reason})")
    return family


def plot_all_folds_val_loss(histories: Mapping[int, pd.DataFrame], best_meta: Mapping[str, Any], out_dir: Path) -> None:
    """绘制跨折验证损失对比图（每条曲线一折）。

    Args:
        histories: ``{fold: DataFrame}``，每个 DataFrame 需含 ``epoch`` 与 ``val_loss``；
            没有该列或全 NaN 的折会被跳过。
        best_meta: 全局 ``best_model.pt`` 的元信息，仅用于标题里标出它属于哪一折。
        out_dir: 图片输出目录（已存在）。

    Note:
        曲线取自日志的 ``val_loss``，即验证集总损失；对 kd 来说它就是分类损失
        （验证不跑教师）。不画 train 曲线，避免同一图里混入不同口径。
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for fold, df in sorted(histories.items()):
        if "val_loss" not in df.columns:
            continue
        val_df = df[["epoch", "val_loss"]].dropna()
        ax.plot(val_df["epoch"], val_df["val_loss"], marker="*", linestyle="--", label=f"Fold {fold}")

    best_fold = best_meta.get("fold")
    title = "All Folds Validation Loss"
    if best_fold is not None:
        title += f"  (best_model.pt: Fold {best_fold})"
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Folds")
    fig.tight_layout()
    fig.savefig(out_dir / "all_folds_val_loss.png", dpi=200)
    plt.close(fig)


_F1_TASKS = ("manner", "place", "voicing", "vowel_backness")

#: ``--model`` / plot family → 主曲线的图例名。multimodal 保持旧行为不变；其余流水线
#: 用各自的模型名，避免所有模型都显示成 multimodal。
_F1_MODEL_LABELS = {
    "image": "image_model",
    "audio": "audio_model",
    "fusion": "multimodal",
    "contrast": "contrast_model",
    "kd": "kd_student",
}


def _f1_at_epoch(df: pd.DataFrame, task: str, epoch: Optional[int]) -> Optional[float]:
    """取某头在指定 epoch 的验证 macro-F1，缺失时返回 None。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch``。
        task: 头名。
        epoch: 1-based epoch；``None`` 直接返回 None。

    Returns:
        该头的 F1；无该列、该 epoch 无记录或对应值为 NaN 时返回 None，供调用方退回
        不带数值的图例文字。
    """
    column = f"val_f1_{task}"
    if epoch is None or column not in df.columns:
        return None
    sub = df.loc[df["epoch"] == epoch, column].dropna()
    return float(sub.iloc[0]) if not sub.empty else None


def plot_fold_f1(
    df: pd.DataFrame,
    fold: int,
    out_dir: Path,
    meta: Optional[Mapping[str, Any]] = None,
    family: Optional[str] = None,
    tasks: Sequence[str] = _F1_TASKS,
) -> None:
    """绘制单折验证 F1（四个头各一格），并标出被选中的 epoch。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch`` 与 ``val_f1_<task>``；缺列的头子图标
            ``n/a``（单任务 run 属正常）。
        fold: 折号，用于标题与文件名 ``fold{N}_f1.png``。
        out_dir: 图片输出目录（已存在）。
        meta: 该折 ckpt 的元信息；用于取被选中的 epoch（优先 ``epoch`` 字段）。
        family: :func:`resolve_plot_family` 的返回值，决定主曲线的图例名（image_model /
            audio_model / multimodal / contrast_model / kd_student）；``None`` 时回退成
            ``val_f1``。
        tasks: 要画的四个头。

    Note:
        竖线的 epoch 由 :func:`src.eval.f1.resolve_f1_best_epoch` 给：与训练脚本的 F1 选模
        完全同口径（四头 F1 均值最大）。竖线的图例写的是**每个头自己**在该 epoch 的 F1，
        不是四头均值。fusion 的 ``val_image_only_f1_*`` / ``val_audio_only_f1_*`` 诊断曲线
        在其他流水线不存在时自动跳过。
    """
    best_epoch, _ = resolve_f1_best_epoch(df, meta, tasks=tasks)
    model_label = _F1_MODEL_LABELS.get(family or "", "val_f1")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, task in zip(axes.flat, tasks):
        columns = (
            (f"val_f1_{task}", model_label, "o", "-"),
            (f"val_image_only_f1_{task}", "img_only", "^", "--"),
            (f"val_audio_only_f1_{task}", "audio_only", "s", ":"),
        )
        for column, label, marker, linestyle in columns:
            if column not in df.columns:
                continue
            sub = df[["epoch", column]].dropna()
            if not sub.empty:
                ax.plot(
                    sub["epoch"],
                    sub[column],
                    marker=marker,
                    linestyle=linestyle,
                    label=label,
                )

        if not ax.lines:
            # 单任务 run 里未训练的头：标 n/a，与 fold{N}_head_loss 的做法一致
            ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=14, color="gray",
                    transform=ax.transAxes)

        if best_epoch is not None:
            # 图例里的数值必须是本头自己在该 epoch 的 F1，不是四头均值
            head_value = _f1_at_epoch(df, task, best_epoch)
            marker_label = (
                f"best epoch={best_epoch} (F1={head_value:.4f})"
                if head_value is not None
                else f"best epoch={best_epoch}"
            )
            ax.axvline(best_epoch, linestyle="--", linewidth=1.2, color="gray",
                       label=marker_label)

        ax.set_title(task.capitalize())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)

    fig.suptitle(f"Fold {fold} Validation F1 ({model_label})")
    fig.tight_layout()
    fig.savefig(out_dir / f"fold{fold}_f1.png", dpi=200)
    plt.close(fig)


#: img_organ 的器官名，与 ``data.mask_values`` 的**顺序**一一对应（默认灰度 1..4 =
#: tongue / velum / upper_lips / lower_lips）。图例优先用 ckpt config 里的
#: ``model.organ.names``，缺失时回退到这里。
_ORGAN_DEFAULT_NAMES = ("tongue", "velum", "upper_lips", "lower_lips")


def _organ_label(organ: int, names: Sequence[str]) -> str:
    """器官编号 → 图例用的名字（越界时退回 ``organ{k}``）。

    Args:
        organ: 器官编号，1-based（与 ``names`` 的下标差 1）。
        names: 器官名字序列，长度应 >= ``organ``。

    Returns:
        图例字符串，形如 ``tongue``；配置里的名字个数不足时退回 ``organ3`` 这类通用名，
        而不是抛错——画图不应因为日志 / ckpt 里少一个名字就中止。
    """
    if 1 <= organ <= len(names):
        return str(names[organ - 1])
    return f"organ{organ}"


def _organ_names_from_meta(meta: Optional[Mapping[str, Any]]) -> Sequence[str]:
    """从 ckpt 元信息里取器官名，取不到就用默认值。

    Args:
        meta: :func:`load_checkpoint_meta` 的输出（本质是 ckpt 内容）；可为 ``None``。

    Returns:
        器官名字序列；优先读 ``config.model.organ.names``（训练配置里的标注），缺失、类型
        不对或长度不等于 4 时回退到 :data:`_ORGAN_DEFAULT_NAMES`。
    """
    config = (meta or {}).get("config") or {}
    names = ((config.get("model") or {}).get("organ") or {}).get("names")
    if isinstance(names, (list, tuple)) and len(names) == len(_ORGAN_DEFAULT_NAMES):
        return tuple(str(name) for name in names)
    return _ORGAN_DEFAULT_NAMES


def _organ_dice_columns(df: pd.DataFrame, organs: Sequence[int]) -> List[int]:
    """返回 ``df`` 里真实存在且有非 NaN 值的器官编号列表。

    Args:
        df: 单折历史 DataFrame（:func:`src.eval.parse_logs.parse_training_log` 产物）。
        organs: 候选器官编号（1..4，与 ``data.mask_values`` 顺序一致）。

    Returns:
        按 ``organs`` 顺序排列、``val_seg_dice_o{k}`` 列存在且至少有一个非 NaN 值的器官编号。

    Note:
        逐器官列在非 img_organ 的 run 里也会存在（但全 NaN），所以必须用 ``notna().any()``
        而不能只看列名。
    """
    present: List[int] = []
    for organ in organs:
        column = f"val_seg_dice_o{organ}"
        if column in df.columns and df[column].notna().any():
            present.append(organ)
    return present


def plot_fold_seg_dice_hard(
    df: pd.DataFrame,
    fold: int,
    out_dir: Path,
    meta: Optional[Mapping[str, Any]] = None,
    organs: Sequence[int] = (1, 2, 3, 4),
) -> bool:
    """绘制单折验证集**硬 Dice** 走势（img_organ 专属），写出 ``fold{N}_seg_dice_hard.png``。

    Args:
        df: 单折历史 DataFrame，需含 ``epoch`` 与 ``val_seg_dice_hard``；逐器官列
            ``val_seg_dice_o{k}`` 存在时会一并画成细虚线。
        fold: 折号，用于标题与文件名。
        out_dir: 图片输出目录（已存在）。
        meta: 该折 ckpt 的元信息，用于取被选中的 epoch（优先 ``epoch`` 字段）。
        organs: 要画的器官编号。

    Returns:
        True 表示已写出图片；没有可用的硬 Dice 列（非 img_organ 的 run）时返回 False，
        不写文件且不报错，由调用方决定要不要告警。

    Note:
        主曲线是 ``val_seg_dice_hard``（逐器官硬 Dice 的均值），细虚线是单个器官（图例用器官名，
        优先从 ckpt config 的 ``model.organ.names`` 取，默认 tongue / velum / upper_lips /
        lower_lips，对应 ``data.mask_values`` 的灰度 1..4）。竖线标的是
        **被 F1 选中的 epoch**（与其它流水线的竖线口径一致），不是 Dice 最大的 epoch——
        选模不看 Dice，两者可能不在同一个 epoch，图例里已写明。
        验证集的 Dice 只在前 ``train.seg_eval_batches`` 个 batch 上抽算，本身有采样噪声，
        不要把它当成全量验证精度。
    """
    column = "val_seg_dice_hard"
    if column not in df.columns or not df[column].notna().any():
        return False

    main_curve = df[["epoch", column]].dropna()
    if main_curve.empty:
        return False

    organ_names = _organ_names_from_meta(meta)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(
        main_curve["epoch"],
        main_curve[column],
        marker="o",
        linewidth=2.0,
        color="tab:blue",
        label="mean of organs (hard)",
    )

    for organ in _organ_dice_columns(df, organs):
        sub = df[["epoch", f"val_seg_dice_o{organ}"]].dropna()
        ax.plot(
            sub["epoch"],
            sub[f"val_seg_dice_o{organ}"],
            marker=".",
            linewidth=1.0,
            linestyle="--",
            alpha=0.75,
            # 图例带灰度值，方便和 data.mask_values 的顺序对回去
            label=f"{_organ_label(organ, organ_names)} (gray={organ})",
        )

    best_epoch, _ = resolve_f1_best_epoch(df, meta, tasks=_F1_TASKS)
    if best_epoch is not None:
        # 竖线图例必须写明这是 F1 选模的 epoch，否容易被误读成“Dice 最优 epoch”
        value = df.loc[df["epoch"] == best_epoch, column].dropna()
        marker_label = (
            f"best epoch={best_epoch} (F1-selected, dice={float(value.iloc[0]):.3f})"
            if not value.empty
            else f"best epoch={best_epoch} (F1-selected)"
        )
        ax.axvline(best_epoch, linestyle="--", linewidth=1.2, color="gray", label=marker_label)

    ax.set_title(f"Fold {fold} Validation Hard Dice (img_organ)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Hard Dice")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"fold{fold}_seg_dice_hard.png", dpi=200)
    plt.close(fig)
    return True


def plot_all_folds_f1(histories: Mapping[int, pd.DataFrame], out_dir: Path) -> bool:
    """绘制跳折验证 F1 对比图（四头 F1 均值，每折一条曲线）。

    Args:
        histories: ``{fold: DataFrame}``，需含 ``epoch`` 与 ``val_f1_<task>``；没有可用 F1
            列的折会被跳过。
        out_dir: 图片输出目录（已存在）。

    Returns:
        True 表示已写出 ``all_folds_f1.png``；一个可用折都没有时返回 False（不写文件、
        不抛异常，调用方据此打印不同的日志）。

    Note:
        纵轴是四头 macro-F1 的未加权平均，即训练脚本的选模指标 ``f1 mean``，因此可以
        直接对照 ckpt 的 ``best_select_value``。
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    plotted = 0
    for fold, df in sorted(histories.items()):
        columns = [f"val_f1_{task}" for task in _F1_TASKS if f"val_f1_{task}" in df.columns]
        if not columns:
            continue
        subset = df[["epoch", *columns]].dropna(subset=columns, how="all")
        if subset.empty:
            continue
        mean_f1 = subset[columns].mean(axis=1, skipna=True)
        ax.plot(subset["epoch"], mean_f1, marker="o", linestyle="--", label=f"Fold {fold}")
        plotted += 1

    if plotted == 0:
        print("[visualize] WARNING: 没有可用于 all_folds_f1.png 的验证 F1 列，跳过该图")
        plt.close(fig)
        return False

    ax.set_title("All Folds Validation F1 (mean of 4 heads)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1 (mean)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Folds")
    fig.tight_layout()
    fig.savefig(out_dir / "all_folds_f1.png", dpi=200)
    plt.close(fig)
    return True


def plot_heads_test_set_performance(
    summary: Mapping[str, Mapping[str, Mapping[str, Any]]],
    out_path: Path,
    heads: Sequence[str] = (*_F1_TASKS, "overall"),
) -> None:
    """绘制「按分类头 × 测试集」的 macro-F1 柱状图（跨折均值 ± 标准差）。

    Args:
        summary: ``{mode: {head: {"mean": float, "std": float, ...}}}``；由
            ``evaluate.main`` 从 ``--eval-folds`` 的跳折汇总（或单 ckpt 结果）拼成。
            ``head`` 除四个头外还应有 ``overall``（四头逐折平均）。
        out_path: PNG 输出路径。
        heads: x 轴上的头序列，最后一个通常是 ``overall``。

    Returns:
        None。副作用：写 PNG，并在没有可画数据时打 WARN 后返回。

    Note:
        每个柱用的是它自己的跳折标准差（ddof=0，与 ``*_prf1_fold_comparison.png` 一致）；
        某头某集不足 2 折时只该柱不画误差线，不会把整张图的误差线全关掉。
    """
    modes = list(summary.keys())
    if not modes:
        print("[visualize] WARNING: 没有测试集汇总数据，跳过 heads_test_set_performance.png")
        return

    # 逐柱各自判断能否画误差线：某头某集只有 1 折（或没有 folds）时该柱不画误差线，
    # 但不能因为某一柱缺折就把整张图的误差线全关掉。
    fold_counts_by_mode = {
        mode: {
            head: len((summary[mode].get(head, {}) or {}).get("folds") or {})
            for head in heads
        }
        for mode in modes
    }
    all_counts = {count for per_head in fold_counts_by_mode.values() for count in per_head.values()}
    multi_fold_counts = {count for count in all_counts if count > 1}
    # 不能用 pop()：那会把集合清空，后面的 `if not multi_fold_counts` 就会误判成单折
    n_folds = next(iter(multi_fold_counts)) if len(multi_fold_counts) == 1 else None

    if not multi_fold_counts:
        print("[visualize] WARNING: 汇总只有 1 折（或没有 folds 数据），不画标准差误差线")
    elif n_folds is None or 0 in all_counts or 1 in all_counts:
        # 折数不一致或部分柱缺折：照常画有折的那些柱，但 y 轴不能声称“across N folds”
        print(
            "[visualize] WARNING: 各测试集 / 各头的折数不一致 "
            f"{fold_counts_by_mode}；逐柱画各自可用的标准差误差线"
        )

    x = np.arange(len(heads))
    width = 0.8 / max(len(modes), 1)
    fig, ax = plt.subplots(figsize=(13, 7))

    for index, mode in enumerate(modes):
        stats_by_head = summary[mode]
        means: List[float] = []
        stds: List[float] = []
        bar_has_err = False
        for head in heads:
            stats = stats_by_head.get(head, {}) or {}
            means.append(float(stats.get("mean", float("nan"))))
            # 该柱自己的跳折标准差；不足 2 折时记 0（画出来只是长度为 0 的误差线）
            if fold_counts_by_mode[mode][head] > 1:
                stds.append(float(stats.get("std", 0.0)))
                bar_has_err = True
            else:
                stds.append(0.0)

        offset = (index - (len(modes) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds if bar_has_err else None,
            capsize=4,
            label=mode.replace("_", " "),
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    only_unseen = all(mode.startswith("unseen_") for mode in modes)
    ax.set_title(
        "Unseen-set performance by feature head"
        if only_unseen
        else "Test-set performance by feature head"
    )
    ax.set_xlabel("Phonological feature head")
    if n_folds is not None and n_folds > 1:
        ylabel = f"Mean macro-F1 across {n_folds} folds"
    elif multi_fold_counts:
        ylabel = "Mean macro-F1 (± std across folds)"
    else:
        ylabel = "Macro-F1"
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(heads)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Evaluation set")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# -----------------------------
# Plot 4 & 5: task metrics
# -----------------------------

def get_class_names(task: str, report_obj: Optional[Mapping[str, Any]] = None) -> List[str]:
    if report_obj:
        names = report_obj.get("class_names") or report_obj.get("labels")
        if isinstance(names, list) and names:
            return [str(x) for x in names]
    if isinstance(PROJECT_CLASS_NAMES, Mapping) and task in PROJECT_CLASS_NAMES:
        return list(PROJECT_CLASS_NAMES[task])
    return CLASS_NAMES_FALLBACK.get(task, [])


def discover_task_report(report_dir: Path, task: str) -> Optional[Path]:
    candidates = [
        report_dir / f"{task}_report.json",
        report_dir / f"{task}_classification_report.json",
        report_dir / f"classification_report_{task}.json",
        report_dir / f"{task}_metrics.json",
        report_dir / f"{task}_eval.json",
    ]
    found = find_first_existing(candidates)
    if found:
        return found
    matches = sorted(report_dir.glob(f"*{task}*.json"), key=natural_key)
    return matches[0] if matches else None


def normalize_metric_key(metrics: Mapping[str, Any], *keys: str) -> float:
    for k in keys:
        if k in metrics:
            try:
                return float(metrics[k])
            except Exception:
                return math.nan
    return math.nan


def extract_prf1(report_obj: Mapping[str, Any], task: str) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    class_names = get_class_names(task, report_obj)
    source: Mapping[str, Any]
    if isinstance(report_obj.get("per_class"), Mapping):
        source = report_obj["per_class"]  # type: ignore[index]
    else:
        source = report_obj

    # If class_names is unavailable, infer from report keys excluding averages.
    if not class_names:
        excluded = {"accuracy", "macro avg", "weighted avg", "micro avg", "confusion_matrix", "class_names", "labels", "per_class"}
        class_names = [k for k, v in source.items() if k not in excluded and isinstance(v, Mapping)]

    labels = list(class_names)
    rows = []
    for label in labels:
        m = source.get(label, {}) if isinstance(source, Mapping) else {}
        if not isinstance(m, Mapping):
            m = {}
        rows.append((
            normalize_metric_key(m, "precision", "p"),
            normalize_metric_key(m, "recall", "r"),
            normalize_metric_key(m, "f1", "f1-score", "f1_score"),
        ))

    macro = report_obj.get("macro avg") or report_obj.get("macro_avg") or report_obj.get("macro")
    if isinstance(macro, Mapping):
        labels.append("Macro Avg")
        rows.append((
            normalize_metric_key(macro, "precision", "p"),
            normalize_metric_key(macro, "recall", "r"),
            normalize_metric_key(macro, "f1", "f1-score", "f1_score"),
        ))

    arr = np.array(rows, dtype=float) if rows else np.empty((0, 3))
    return labels, arr[:, 0], arr[:, 1], arr[:, 2]


def plot_task_prf1(
    report_obj: Mapping[str, Any],
    task: str,
    out_dir: Path,
    show_paper_ref: bool = True,
) -> None:
    """画单次评估的逐类 Precision / Recall / F1 柱状图。

    Args:
        report_obj: ``evaluate._build_report_obj`` 产出的报表（需含 ``per_class`` 与
            ``macro avg``）。
        task: 头名（``manner`` / ``place`` / ``voicing`` / ``vowel_backness``）。
        out_dir: 图片输出目录（已存在）。
        show_paper_ref: 是否画 :data:`PAPER_MACRO_F1` 参考线。该字典是 in-domain 论文数字，
            跨域（USC-TIMIT）结果与它不可比，调用方应传 False 否则图会误导。

    Returns:
        None。副作用：写 ``<task>_prf1.png``，无标签时只打印 WARN 并跳过。
    """
    labels, precision, recall, f1 = extract_prf1(report_obj, task)
    if not labels:
        print(f"[WARN] No PRF1 labels found for task={task}; skip prf1 plot.")
        return

    x = np.arange(len(labels))
    width = 0.25
    fig_width = max(9.0, 0.65 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))
    precision_bars = ax.bar(x - width, precision, width, label="Precision")
    recall_bars = ax.bar(x, recall, width, label="Recall")
    f1_bars = ax.bar(x + width, f1, width, label="F1")

    ax.bar_label(precision_bars, fmt="%.2f", padding=2)
    ax.bar_label(recall_bars, fmt="%.2f", padding=2)
    ax.bar_label(f1_bars, fmt="%.2f", padding=2)

    ref = PAPER_MACRO_F1.get(task) if show_paper_ref else None
    if ref is not None:
        ax.axhline(ref, linestyle="--", linewidth=1.2, color="gray", label=f"Paper macro F1={ref:.2f}")

    ax.set_title(f"{task.capitalize()} Per-class Precision / Recall / F1")
    ax.set_xlabel("Class")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{task}_prf1.png", dpi=200)
    plt.close(fig)


def plot_task_prf1_fold_comparison(
    agg: Mapping[str, Any],
    task: str,
    out_dir: Path,
    show_paper_ref: bool = True,
) -> None:
    """Plot N-fold mean ± std precision/recall/F1 with per-bar labels.

    Args:
        agg: ``evaluate._aggregate_fold_metrics`` 的输出（每类 + ``Macro Avg``，
            各自含 ``folds`` / ``mean`` / ``std``）。
        task: 头名。
        out_dir: 图片输出目录（已存在）。
        show_paper_ref: 是否画 :data:`PAPER_MACRO_F1` 参考线；该字典是 in-domain 论文数字，
            跨域（USC-TIMIT）图应传 False。

    Returns:
        None。副作用：写 ``<task>_prf1_fold_comparison.png``；无标签时只打印 WARN 并跳过。
    """
    labels = [key for key in agg.keys() if key != "Macro Avg"]
    if "Macro Avg" in agg:
        labels.append("Macro Avg")
    if not labels:
        print(f"[WARN] No fold-comparison labels found for task={task}; skip prf1 plot.")
        return

    metric_names = ("precision", "recall", "f1")
    x = np.arange(len(labels))
    width = 0.25
    fig_width = max(9.0, 0.65 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))

    for offset, metric_name in zip((-width, 0.0, width), metric_names):
        means = [float(agg[label][metric_name]["mean"]) for label in labels]
        stds = [float(agg[label][metric_name]["std"]) for label in labels]
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=metric_name.capitalize(),
        )
        ax.bar_label(bars, fmt="%.2f", padding=2)

    ref = PAPER_MACRO_F1.get(task) if show_paper_ref else None
    if ref is not None:
        ax.axhline(ref, linestyle="--", linewidth=1.2, color="gray", label=f"Paper macro F1={ref:.2f}")

    n_folds = 0
    first_label = labels[0]
    first_metric = agg[first_label].get("precision", {})
    if isinstance(first_metric, Mapping):
        folds = first_metric.get("folds", {})
        if isinstance(folds, Mapping):
            n_folds = len(folds)

    title_suffix = f"({n_folds}-fold mean ± std)" if n_folds else "(mean ± std)"
    ax.set_title(f"{task.capitalize()} Per-class Precision / Recall / F1 {title_suffix}")
    ax.set_xlabel("Class")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{task}_prf1_fold_comparison.png", dpi=200)
    plt.close(fig)


def extract_confusion_matrix(report_obj: Mapping[str, Any], task: str) -> Tuple[Optional[np.ndarray], List[str]]:
    cm = report_obj.get("confusion_matrix") or report_obj.get("cm")
    labels = get_class_names(task, report_obj)
    if cm is None:
        return None, labels
    arr = np.asarray(cm, dtype=float)
    if not labels:
        labels = [str(i) for i in range(arr.shape[0])]
    return arr, labels


def row_normalize(cm: np.ndarray) -> np.ndarray:
    denom = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, denom, out=np.zeros_like(cm, dtype=float), where=denom != 0)


def plot_task_confusion(report_obj: Mapping[str, Any], task: str, out_dir: Path) -> None:
    cm, labels = extract_confusion_matrix(report_obj, task)
    if cm is None:
        print(f"[WARN] No confusion_matrix found for task={task}; skip confusion plot.")
        return
    cm_norm = row_normalize(cm)

    fig_size = max(6.5, 0.55 * len(labels) + 2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    if ConfusionMatrixDisplay is not None:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=labels)
        disp.plot(include_values=True, cmap="Blues", ax=ax, values_format=".2f", colorbar=True)
    else:
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")

    ax.set_title(f"{task.capitalize()} Confusion Matrix (Row-normalized)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(out_dir / f"{task}_confusion.png", dpi=200)
    plt.close(fig)


def plot_task_multilabel_confusion(
    report_obj: Mapping[str, Any],
    task: str,
    out_dir: Path,
) -> None:
    """Plot per-label 2×2 confusion matrices for multilabel tasks (e.g. vowel_backness)."""
    mcm = np.asarray(report_obj.get("multilabel_confusion_matrix"))
    labels = report_obj.get("class_names", [])
    if mcm.size == 0 or not labels:
        print(f"[WARN] No multilabel_confusion_matrix for task={task}; skip.")
        return

    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3.2))
    for ax, name, cm in zip(np.atleast_1d(axes), labels, mcm):
        cm_norm = row_normalize(cm.astype(float))
        if ConfusionMatrixDisplay is not None:
            ConfusionMatrixDisplay(cm_norm, display_labels=["Neg", "Pos"]).plot(
                ax=ax, cmap="Blues", values_format=".2f", colorbar=False
            )
        ax.set_title(name)
    fig.suptitle(f"{task.capitalize()} Per-label Confusion (row-normalized)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{task}_confusion.png", dpi=200)
    plt.close(fig)


# -----------------------------
# Orchestration
# -----------------------------

def generate_all(args: argparse.Namespace) -> None:
    """Generate every figure the legacy history/report layout can produce.

    Args:
        args: argparse 命名空间，需含 ``history_dir`` / ``checkpoint_dir`` /
            ``report_dir`` / ``output_dir`` / ``best_model_name`` / ``tasks``。

    Note:
        本入口只用于旧的逐折 history JSON/CSV；主流程（训练日志 + ckpt）的画图入口是
        ``src/eval/evaluate.py::_generate_loss_plots``，那里会按流水线分派图集。
        这里固定用 contrast 的两格 components 作为兼容默认值。
    """
    history_dir = Path(args.history_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    report_dir = Path(args.report_dir)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    history_files = discover_history_files(history_dir)
    if not history_files:
        print(f"[WARN] No fold history files found in {history_dir}")

    # 逐折：total loss + 分项 + 逐头 loss（history 带 *_loss_<head> 列时后者才有内容）
    histories: Dict[int, pd.DataFrame] = {}
    for fold, path in sorted(history_files.items()):
        try:
            df = load_history(path)
        except Exception as exc:
            print(f"[WARN] Failed to load history {path}: {exc}")
            continue
        histories[fold] = df
        plot_fold_loss(df, fold, out_dir)
        plot_fold_loss_components(df, fold, out_dir)
        plot_fold_head_loss(df, fold, out_dir)
        print(f"[OK] Saved fold {fold} loss plots from {path.name}")

    best_meta = load_checkpoint_meta(checkpoint_dir, fold=None, best_model_name=args.best_model_name)
    if histories:
        plot_all_folds_val_loss(histories, best_meta, out_dir)
        print("[OK] Saved all_folds_val_loss.png")

    for task in args.tasks:
        report_path = discover_task_report(report_dir, task)
        if report_path is None:
            print(f"[WARN] No report JSON found for task={task} in {report_dir}; skip.")
            continue
        try:
            report_obj = read_json(report_path)
            if not isinstance(report_obj, Mapping):
                raise ValueError("report JSON root must be an object/dict")
        except Exception as exc:
            print(f"[WARN] Failed to load report {report_path}: {exc}")
            continue
        plot_task_prf1(report_obj, task, out_dir)
        plot_task_confusion(report_obj, task, out_dir)
        print(f"[OK] Saved {task} PRF1/confusion plots from {report_path.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations as PNG files.")
    parser.add_argument("--history_dir", type=str, default="outputs/history", help="Directory containing fold history JSON/CSV files.")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs/checkpoints", help="Directory containing .pt checkpoints.")
    parser.add_argument("--report_dir", type=str, default="outputs/eval", help="Directory containing task report JSON files.")
    parser.add_argument("--output_dir", type=str, default="outputs/figures", help="Directory to save PNG figures.")
    parser.add_argument("--best_model_name", type=str, default="best_model.pt", help="Filename of global best checkpoint.")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), help="Tasks to visualize.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    generate_all(args)


if __name__ == "__main__":
    main()
