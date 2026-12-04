"""
src/eval/evaluate.py

CLI entry point for the full evaluation pipeline.

Usage:
    # Explicit log directory
    python -m src.eval.evaluate --checkpoint checkpoints/best_model.pt \\
        --log-dir logs/wav_baseline_20260627_081322 --output-dir eval_output
    # Pin the model family instead of relying on checkpoint auto-detection
    python -m src.eval.evaluate --checkpoint checkpoints/best_model.pt \
        --model image --log-dir logs/img_baseline_20260728_160114 \
        --output-dir eval_output
    # Auto-discover the most-recent run in a parent directory
    python -m src.eval.evaluate --checkpoint checkpoints/best_model.pt \\
        --runs-dir logs/ --run-prefix wav_baseline --output-dir eval_output

    # Skip training-curve plots entirely
    python -m src.eval.evaluate --checkpoint checkpoints/best_model.pt \\
        --output-dir eval_output --skip-inference

Pipeline:
    1. Parse CLI arguments
    2. (optional) find_latest_run_dir()  → resolve log directory
    3. (optional) parse_training_log()   → loss curves
    4. run_inference()                   → results, meta
    5. For each active task: compute_metrics() + confusion_matrix
    6. Generate all visualizations (loss curves, PRF1 bars, confusion matrices)
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix

from src.eval.inference import (
    MODEL_FAMILY_ALIASES,
    TASKS,
    TIMIT_MODE,
    resolve_model_family_override,
    run_inference,
)
from src.eval.metrics import compute_metrics
from src.eval.parse_logs import parse_training_log
from src.eval.visualize import (
    LOSS_COMPONENTS_BY_FAMILY,
    ensure_dir,
    plot_fold_loss,
    plot_fold_loss_components,
    plot_fold_head_loss,
    plot_all_folds_val_loss,
    plot_all_folds_f1,
    plot_fold_f1,
    plot_fold_seg_dice_hard,
    plot_heads_test_set_performance,
    plot_task_prf1,
    plot_task_confusion,
    plot_task_multilabel_confusion,
    plot_task_prf1_fold_comparison,
    resolve_plot_family,
)


# ---------------------------------------------------------------------------
# Class names — aligned with USCAnnot16Loader label_columns
# ---------------------------------------------------------------------------
CLASS_NAMES: Dict[str, List[str]] = {
    "manner": [
        "Silence", "Stop", "Nasal", "Fricative", "Approximant", "Vowel",
    ],
    "place": [
        "Labial", "Dental", "Alveolar", "Postalveolar",
        "Palatal", "Velar", "Glottal",
    ],
    "voicing": [
        "Voiced", "Voiceless",
    ],
    "vowel_backness": [
        "Front", "Central", "Back",
    ],
}


# ---------------------------------------------------------------------------
# Evaluation sets
# ---------------------------------------------------------------------------
#: 全部可用测试集：前三个是 USC-annot-16 的 in-domain 划分，最后一个是从未参与训练的跨域语料
EVAL_SET_CHOICES: Tuple[str, ...] = (
    "unseen_speaker", "unseen_task", "unseen_both", TIMIT_MODE,
)
#: 不传 ``--eval-sets`` 时的默认行为：与引入 TIMIT 之前完全一致
DEFAULT_EVAL_SETS: Tuple[str, ...] = EVAL_SET_CHOICES[:3]


# ---------------------------------------------------------------------------
# Run-directory auto-discovery
# ---------------------------------------------------------------------------

_DATE_SUFFIX_RE = re.compile(r"_(\d{8}_\d{6})$")


def find_latest_run_dir(
    base_dir: str | Path,
    prefix: str | None = None,
) -> Path:
    """
    Scan *base_dir* and return the subdirectory whose name ends with the
    most-recent ``_YYYYMMDD_HHMMSS`` timestamp.

    Example folder names that are matched:
        wav_baseline_20260627_081322
        contrast_contrastive_20260614_123456
        run_20260628_090000

    Args:
        base_dir: parent directory to scan (must exist).
        prefix:   optional name-prefix filter, e.g. ``"wav_baseline"``
                  (matched with ``str.startswith``; ``None`` = no filter).

    Returns:
        ``Path`` to the latest matching subdirectory.

    Raises:
        FileNotFoundError: when no matching subdirectory is found.
    """
    base = Path(base_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"runs-dir does not exist or is not a directory: {base!r}")

    candidates: list[tuple[datetime, Path]] = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        if prefix and not entry.name.startswith(prefix):
            continue
        m = _DATE_SUFFIX_RE.search(entry.name)
        if m:
            dt = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
            candidates.append((dt, entry))

    if not candidates:
        msg = f"No timestamped run directories found in {base!r}"
        if prefix:
            msg += f" with prefix {prefix!r}"
        raise FileNotFoundError(msg)

    _, latest = max(candidates, key=lambda t: t[0])
    return latest


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained audio-visual contrastive model."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to best_model.pt checkpoint",
    )

    # ── log-dir sources (mutually exclusive; --log-dir takes priority) ──────
    log_group = parser.add_argument_group(
        "training-log source",
        "Supply one of these to enable loss-curve plots. "
        "--log-dir takes priority over --runs-dir.",
    )
    log_group.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help=(
            "Explicit run directory containing training.log / metrics.jsonl. "
            "If omitted, --runs-dir is used for auto-discovery."
        ),
    )
    log_group.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help=(
            "Parent directory to scan for the most-recently dated run folder "
            "(e.g. logs/).  Folders must match the pattern "
            "*_YYYYMMDD_HHMMSS (e.g. wav_baseline_20260627_081322). "
            "Ignored when --log-dir is provided."
        ),
    )
    log_group.add_argument(
        "--run-prefix",
        type=str,
        default=None,
        help=(
            "Optional name-prefix filter applied when scanning --runs-dir "
            "(e.g. 'wav_baseline').  Has no effect if --log-dir is given."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Directory to store all evaluation outputs. If omitted, the "
            "explicit or auto-detected log directory is used."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device (default: 'cuda' if available else 'cpu')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=sorted(MODEL_FAMILY_ALIASES),
        help=(
            "Model family to evaluate, bypassing checkpoint auto-detection "
            "(which otherwise infers it from the checkpoint config, a nearby "
            "YAML file, or the run-folder name). 'multi' selects the "
            "multimodal-fusion model. Omit to keep auto-detection."
        ),
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="default",
        choices=["default"],
        help="Evaluation configuration (currently only 'default')",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip re-running inference; load cached results from raw/results.pkl",
    )
    parser.add_argument(
        "--eval-folds",
        action="store_true",
        help="Run fold-comparison evaluation for best_model_fold_*.pt checkpoints",
    )
    parser.add_argument(
        "--no-frame-cache",
        action="store_true",
        help=(
            "Ignore the whole-sentence frame cache path embedded in the checkpoint "
            "and read PNG / wav directly (path comes from the training machine)."
        ),
    )
    timit_group = parser.add_argument_group(
        "cross-domain (USC-TIMIT) evaluation",
        "Only used when 'timit' appears in --eval-sets. USC-TIMIT is eval-only: "
        "it never enters training and uses its own dataset loader.",
    )
    timit_group.add_argument(
        "--eval-sets",
        nargs="+",
        default=list(DEFAULT_EVAL_SETS),
        choices=list(EVAL_SET_CHOICES),
        help=(
            "Test sets to evaluate (default: the three USC-annot-16 splits). "
            "Add 'timit' for the cross-domain USC-TIMIT set; each set is written "
            "to its own eval/<set>/ subdirectory."
        ),
    )
    timit_group.add_argument(
        "--timit-root",
        type=str,
        default="data/USC-TIMIT",
        help=(
            "USC-TIMIT root directory containing labels/ images/ audios/ "
            "(default: data/USC-TIMIT). Ignored unless 'timit' is in --eval-sets."
        ),
    )
    timit_group.add_argument(
        "--timit-subjects",
        nargs="+",
        default=None,
        help=(
            "Restrict the USC-TIMIT evaluation to these subject directories "
            "(e.g. --timit-subjects f1). Default: every subject under labels/."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def _resolve_device(args_device: Optional[str]) -> str:
    if args_device is not None:
        return args_device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _active_tasks_from_meta(meta: Dict[str, Any]) -> Tuple[str, ...]:
    """Return the tasks that were active during inference."""
    classification_task = meta.get("classification_task", "")
    if classification_task == "":
        return TASKS
    if classification_task in TASKS:
        return (classification_task,)
    return tuple(TASKS)


def _timit_cache_mismatch(
    meta: Dict[str, Any],
    mode: str,
    timit_root: Optional[Path],
    timit_subjects: Optional[List[str]],
) -> Optional[str]:
    """检查缓存 meta 与本次 TIMIT 评估参数是否一致。

    Args:
        meta: 缓存里存下的推理 meta。
        mode: 本次测试集模式。
        timit_root: 本次解析后的 USC-TIMIT 根目录（绝对路径）；非 timit 模式可为 None。
        timit_subjects: 本次的被试过滤列表；None 表示全部被试。

    Returns:
        不一致时返回中文原因（供日志打印），一致或无需校验（非 timit 模式）时返回 None。

    Note:
        只拿 ``timit_root`` / ``timit_subjects`` 作废缓存：换了数据目录或换了被试后读到旧结果，
        指标会全部错位且从输出上完全看不出来。非 timit 模式不受影响（其数据源由 config 决定）。
        以库方式调用时可能仍未给 ``timit_root``（CLI 在选 timit 时必给），此时一律作废而不是
        拿 None 去做路径比较（那会抛掩蔽真因的 TypeError）。
    """
    if mode != TIMIT_MODE:
        return None

    if timit_root is None:
        return "本次调用未提供 timit_root（缓存里的数据目录无从比较）"

    cached_root = meta.get("timit_root")
    if cached_root is None:
        return "缓存 meta 中没有 timit_root（早于跨域评估功能写下）"
    if Path(cached_root) != Path(timit_root):
        return f"缓存的 timit_root={cached_root} 与当前的 {timit_root} 不同"

    cached_subjects = meta.get("timit_subjects")
    if list(cached_subjects or []) != list(timit_subjects or []):
        return f"缓存的 timit_subjects={cached_subjects} 与当前的 {timit_subjects} 不同"
    return None


def _run_or_load_inference(
    checkpoint_path: str,
    device: str,
    mode: str,
    skip_inference: bool,
    raw_dir: Path,
    model_family: Optional[str] = None,
    timit_root: Optional[Path] = None,
    timit_subjects: Optional[List[str]] = None,
    use_frame_cache: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:
    """跑推理（或读缓存），返回 ``(results, meta)``。

    Args:
        checkpoint_path: checkpoint 路径，透传给 ``run_inference``。
        device: 推理设备字符串。
        mode: 测试集模式，见 ``run_inference``。
        skip_inference: True 时优先复用 ``raw/results.pkl``，不存在或不一致才重跑。
        raw_dir: 缓存 pickle 的所在目录（不存在时自动创建）。
        model_family: ``--model`` 解析后的内部模型族标签，见 ``_run_eval_for_mode``；
            ``None`` 表示自动识别（此时无条件信任缓存）。
        timit_root: 本次解析后的 USC-TIMIT 根目录（绝对路径）；``mode == "timit"`` 时必填。
        timit_subjects: 本次的 TIMIT 被试过滤列表；None 表示全部被试。
        use_frame_cache: 是否使用 ckpt 里的整句帧缓存路径（``--no-frame-cache`` 置 False）。

    Returns:
        ``results``：``{task: {"preds": ndarray, "labels": ndarray}}``；
        ``meta``：checkpoint 元信息 + ``model_family`` 等推理期字段。

    Note:
        缓存里存了上次推理实际用的 ``model_family`` / ``timit_root`` / ``timit_subjects``。
        任一项与本次请求不一致时缓存作废（日志会说明原因），否则会把旧模型或旧数据目录的
        结果当成新配置的指标，且从输出上完全看不出来。
    """
    results_pkl = raw_dir / "results.pkl"

    if skip_inference and results_pkl.exists():
        with results_pkl.open("rb") as f:
            cached_results, cached_meta = pickle.load(f)

        # 两道校验：模型族（仅在显式给了 --model 时有约束）与 TIMIT 数据源
        family_stale = (
            model_family is not None and cached_meta.get("model_family") != model_family
        )
        timit_stale = _timit_cache_mismatch(cached_meta, mode, timit_root, timit_subjects)
        if not family_stale and timit_stale is None:
            print(f"[evaluate] Loading cached results from {results_pkl}")
            return cached_results, cached_meta

        if family_stale:
            print(
                f"[evaluate] Cached results are model_family={cached_meta.get('model_family')!r} "
                f"but --model requested {model_family!r}; re-running inference."
            )
        if timit_stale is not None:
            print(f"[evaluate] Cached TIMIT results are stale: {timit_stale}; re-running.")

    print("[evaluate] Running inference ...")
    results, meta = run_inference(
        checkpoint_path=checkpoint_path,
        device=device,
        mode=mode,
        model_family=model_family,
        timit_root=timit_root,
        timit_subjects=timit_subjects,
        use_frame_cache=use_frame_cache,
    )

    raw_dir.mkdir(parents=True, exist_ok=True)
    with results_pkl.open("wb") as f:
        pickle.dump((results, meta), f)
    print(f"[evaluate] Cached results to {results_pkl}")

    return results, meta


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _build_report_obj(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    multilabel: bool = False,
) -> Dict[str, Any]:
    metrics = compute_metrics(y_true, y_pred, class_names)

    per_class: Dict[str, Dict[str, float]] = {}
    for name in class_names:
        if name in metrics["per_class"]:
            per_class[name] = {
                "precision": float(metrics["per_class"][name]["precision"]),
                "recall":    float(metrics["per_class"][name]["recall"]),
                "f1":        float(metrics["per_class"][name]["f1"]),
            }

    result: Dict[str, Any] = {
        "per_class": per_class,
        "macro avg": {
            "precision": float(metrics["macro_precision"]),
            "recall":    float(metrics["macro_recall"]),
            "f1":        float(metrics["macro_f1"]),
        },
        "class_names": class_names,
    }

    if multilabel:
        mcm = multilabel_confusion_matrix(y_true, y_pred)
        result["multilabel_confusion_matrix"] = mcm.tolist()
    else:
        cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
        result["confusion_matrix"] = cm.tolist()

    return result


def _save_metrics_json(
    report_obj: Dict[str, Any],
    task: str,
    metrics_dir: Path,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out = metrics_dir / f"{task}_metrics.json"
    slim = {k: v for k, v in report_obj.items() if k != "confusion_matrix"}
    with out.open("w", encoding="utf-8") as f:
        json.dump(slim, f, indent=2, ensure_ascii=False)
    print(f"[evaluate] Saved metrics → {out}")


def _aggregate_fold_metrics(
    per_fold_reports: dict[int, dict],
    class_names: list[str],
) -> dict[str, dict]:
    """Aggregate per-fold precision/recall/F1 into mean/std summaries."""
    def _summary(values_by_fold: dict[int, float]) -> Dict[str, Any]:
        ordered_folds = dict(sorted(values_by_fold.items()))
        values = np.asarray(list(ordered_folds.values()), dtype=float)
        return {
            "folds": ordered_folds,
            "mean": float(values.mean()) if values.size else float("nan"),
            "std": float(values.std(ddof=0)) if values.size else float("nan"),
        }

    def _collect_metric(source_key: str, metric_name: str) -> dict[int, float]:
        collected: dict[int, float] = {}
        for fold_id, report_obj in sorted(per_fold_reports.items()):
            source = report_obj.get(source_key)
            if not isinstance(source, dict):
                continue
            metric_block = source.get(metric_name)
            if metric_block is None:
                continue
            try:
                collected[fold_id] = float(metric_block)
            except Exception:
                continue
        return collected

    aggregated: dict[str, dict] = {}
    per_class_source = {fold_id: report.get("per_class", {}) for fold_id, report in per_fold_reports.items()}

    for class_name in class_names:
        class_metrics: dict[str, Dict[str, Any]] = {}
        for metric_name in ("precision", "recall", "f1"):
            values_by_fold: dict[int, float] = {}
            for fold_id, per_class in sorted(per_class_source.items()):
                if not isinstance(per_class, dict):
                    continue
                metric_block = per_class.get(class_name, {})
                if not isinstance(metric_block, dict) or metric_name not in metric_block:
                    continue
                try:
                    values_by_fold[fold_id] = float(metric_block[metric_name])
                except Exception:
                    continue
            class_metrics[metric_name] = _summary(values_by_fold)
        aggregated[class_name] = class_metrics

    macro_metrics: dict[str, Dict[str, Any]] = {}
    for metric_name in ("precision", "recall", "f1"):
        values_by_fold: dict[int, float] = {}
        for fold_id, report_obj in sorted(per_fold_reports.items()):
            macro = report_obj.get("macro avg", {})
            if not isinstance(macro, dict) or metric_name not in macro:
                continue
            try:
                values_by_fold[fold_id] = float(macro[metric_name])
            except Exception:
                continue
        macro_metrics[metric_name] = _summary(values_by_fold)
    aggregated["Macro Avg"] = macro_metrics

    return aggregated


def _save_fold_comparison_json(report_obj: Dict[str, Any], task: str, metrics_dir: Path) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out = metrics_dir / f"{task}_fold_comparison.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(report_obj, f, indent=2, ensure_ascii=False)
    print(f"[evaluate] Saved fold-comparison metrics → {out}")


def _run_fold_comparison(
    checkpoint_dir: str | Path,
    device: str,
    mode: str,
    out_dir: Path,
    skip_inference: bool = False,
    allowed_folds: set[int] | None = None,
    model_family: Optional[str] = None,
    timit_root: Optional[Path] = None,
    timit_subjects: Optional[List[str]] = None,
    use_frame_cache: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """跑 ``best_model_fold_*.pt`` 的逐折对比评估。

    与单份 ``best_model.pt`` 评估路径刻意保持分离（见仓库记忆）：这里只产出折间汇总的
    PRF1 图与 ``*_fold_comparison.json``，不写混淆矩阵/逐头指标。

    Args:
        checkpoint_dir: 存放 ``best_model_fold_*.pt`` 的目录；无匹配文件时直接返回。
        device: 推理设备字符串。
        mode: 测试集模式。
        out_dir: 本次 fold 对比的输出根目录，内部再分子目录 ``figures/``、``metrics/``、
            ``raw/``（逐折缓存写 ``raw/results_fold{n}.pkl``）。
        skip_inference: True 时优先复用逐折缓存；缺失或与 ``model_family`` / TIMIT 数据源
            不符的折才重跑。
        model_family: ``--model`` 解析后的内部模型族标签；``None`` 表示自动识别。
        allowed_folds: 仅比较这些折；None 表示全部已发现折。
        timit_root: USC-TIMIT 根目录（绝对路径）；``mode == "timit"`` 时必填。
        timit_subjects: TIMIT 被试过滤列表；None 表示全部被试。
        use_frame_cache: 是否使用 ckpt 里的整句帧缓存路径。

    Returns:
        ``{task: {"folds": {fold_id: f1}, "mean": float, "std": float}}``（std 为 ddof=0）；
        无逐折 ckpt 或无可用任务时返回空 dict。这是 ``evaluate.main`` 拼按分类头柱状图的
        数据来源。

    Side effects:
        创建输出目录、写入逐折 pickle 缓存、逐任务 JSON 与 PNG 图；全部通过 ``print`` 汇报。
    """
    from src.eval.inference import discover_fold_checkpoints, run_inference_all_folds

    checkpoint_dir = Path(checkpoint_dir)
    figures_dir = out_dir / "figures"
    metrics_dir = out_dir / "metrics"
    raw_dir = out_dir / "raw"

    ensure_dir(figures_dir)
    ensure_dir(metrics_dir)
    ensure_dir(raw_dir)

    fold_checkpoints = discover_fold_checkpoints(checkpoint_dir)
    if allowed_folds is not None:
        fold_checkpoints = {
            fold_id: path
            for fold_id, path in fold_checkpoints.items()
            if fold_id in allowed_folds
        }
    if not fold_checkpoints:
        folds_text = (
            f" for folds {sorted(allowed_folds)}" if allowed_folds is not None else ""
        )
        print(
            f"[evaluate] No best_model_fold_*.pt files{folds_text} "
            f"found in {checkpoint_dir}; skipping fold comparison."
        )
        return {}

    per_fold: Dict[int, Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]] = {}
    if skip_inference:
        stale_folds: list[int] = []
        for fold_id in fold_checkpoints:
            cache_path = raw_dir / f"results_fold{fold_id}.pkl"
            if not cache_path.exists():
                stale_folds.append(fold_id)
                continue

            with cache_path.open("rb") as f:
                cached = pickle.load(f)

            # 缓存是 (results, meta) 二元组；meta 里记录着该折实际用的模型族与 TIMIT 数据源。
            cached_family = cached[1].get("model_family")
            if model_family is not None and cached_family != model_family:
                print(
                    f"[evaluate] Fold {fold_id} cache is model_family={cached_family!r} but "
                    f"--model requested {model_family!r}; re-running this fold."
                )
                stale_folds.append(fold_id)
                continue

            timit_stale = _timit_cache_mismatch(cached[1], mode, timit_root, timit_subjects)
            if timit_stale is not None:
                print(
                    f"[evaluate] Fold {fold_id} cached TIMIT results are stale: "
                    f"{timit_stale}; re-running this fold."
                )
                stale_folds.append(fold_id)
                continue

            print(f"[evaluate] Loading cached fold results from {cache_path}")
            per_fold[fold_id] = cached

        if stale_folds:
            print(f"[evaluate] Running inference for folds: {stale_folds}")
            fresh = run_inference_all_folds(
                checkpoint_dir,
                device=device,
                mode=mode,
                allowed_folds=allowed_folds,
                model_family=model_family,
                timit_root=timit_root,
                timit_subjects=timit_subjects,
                use_frame_cache=use_frame_cache,
            )
            for fold_id, value in fresh.items():
                cache_path = raw_dir / f"results_fold{fold_id}.pkl"
                with cache_path.open("wb") as f:
                    pickle.dump(value, f)
                per_fold[fold_id] = value
    else:
        print("[evaluate] Running fold-comparison inference ...")
        per_fold = run_inference_all_folds(
            checkpoint_dir,
            device=device,
            mode=mode,
            allowed_folds=allowed_folds,
            model_family=model_family,
            timit_root=timit_root,
            timit_subjects=timit_subjects,
            use_frame_cache=use_frame_cache,
        )
        for fold_id, value in per_fold.items():
            cache_path = raw_dir / f"results_fold{fold_id}.pkl"
            with cache_path.open("wb") as f:
                pickle.dump(value, f)
            print(f"[evaluate] Cached fold {fold_id} results to {cache_path}")

    # 逐头跳折汇总：{task: {"folds", "mean", "std"}}，供 main 拼按分类头柱状图
    head_scores: Dict[str, Dict[str, Any]] = {}
    for task in TASKS:
        per_fold_reports: dict[int, dict] = {}
        for fold_id, (results, meta) in sorted(per_fold.items()):
            if task not in results:
                print(f"[evaluate] WARNING: fold {fold_id} missing task={task}; skipping fold.")
                continue
            per_fold_reports[fold_id] = _build_report_obj(
                results[task]["labels"],
                results[task]["preds"],
                CLASS_NAMES[task],
                multilabel=(task == "vowel_backness"),
            )

        if not per_fold_reports:
            print(f"[evaluate] WARNING: no fold reports available for task={task}; skipping.")
            continue

        agg = _aggregate_fold_metrics(per_fold_reports, CLASS_NAMES[task])
        _save_fold_comparison_json(agg, task, metrics_dir)
        # 顺手留下该头的跳折汇总（含 folds/mean/std），供 main 拼按分类头柱状图
        head_scores[task] = agg["Macro Avg"]["f1"]
        # 论文 macro F1 是 in-domain 数字，画在 TIMIT 图上会误导
        plot_task_prf1_fold_comparison(
            agg, task, figures_dir, show_paper_ref=(mode != TIMIT_MODE)
        )
        print(f"[evaluate] Saved fold-comparison PRF1 plot for task={task}")

    return head_scores


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _generate_loss_plots(
    log_dir: str,
    checkpoint_path: str,
    figures_dir: Path,
    model_family_hint: Optional[str] = None,
) -> None:
    """根据训练日志与 ckpt 生成逐折 loss 曲线，图集按流水线类型分化。

    图集规则（详见 ``docs/plans/eval_loss_plots_by_pipeline.md``）：

    - 所有流水线：``all_folds_val_loss.png`` + ``fold{N}_head_loss.png`` +（有 F1 列时）
      ``fold{N}_f1.png`` + ``all_folds_f1.png``；
    - 除 kd 外：再加 ``fold{N}_loss.png``（train/val 总损失）；
    - contrast：再加 ``fold{N}_loss_components.png``（CLS / Contrast）；
    - kd：再加 ``fold{N}_loss_components.png``（CLS / KD / KD-Feat / Total，
      前三格里的蒸馏项只有 train 侧）；kd **不出** ``fold{N}_loss.png``，因为它的
      train loss 含蒸馏而 val loss 不含，两者不同口径。
    - img_organ（仅当日志里有验证硬 Dice 列）：再加 ``fold{N}_seg_dice_hard.png``
      （主曲线 = 逐器官硬 Dice 均值，细虚线 = 每个器官），竖线仍是“被 F1 选中的 epoch”。

    Note:
        best epoch 的竖线只画在 F1 图上（F1 是五个流水线的选模口径），loss 图不再标记最优
        验证 epoch；旧 run 的 ``metrics.jsonl`` 无 ``f1`` 字段时只有告警、不出 F1 图。

    Args:
        log_dir: run 目录（含 ``metrics.jsonl`` 或 ``training.log``）。
        checkpoint_path: 全局最优 ckpt 路径；其所在目录用于逐折元信息与流水线判定。
        figures_dir: 图片输出目录（已存在）。
        model_family_hint: CLI ``--model`` 翻译后的内部模型族标签，作为流水线判定的
            次级依据；``None`` 表示完全依赖 ckpt config 与日志列。

    Returns:
        None。副作用：写 PNG 图与 ``raw/loss.csv``，并向 stdout 打印进度/告警。
    """
    from src.eval.visualize import load_checkpoint_meta

    print(f"[evaluate] Parsing training log from {log_dir} ...")
    loss_df = parse_training_log(log_dir)

    loss_csv = figures_dir.parent / "raw" / "loss.csv"
    loss_csv.parent.mkdir(parents=True, exist_ok=True)
    loss_df.to_csv(loss_csv, index=False)
    print(f"[evaluate] Saved parsed log → {loss_csv}")

    ckpt_path = Path(checkpoint_path)
    family = resolve_plot_family(ckpt_path, loss_df, hint=model_family_hint)
    _warn_missing_plot_columns(family, loss_df)

    histories: Dict[int, Any] = {}
    components = LOSS_COMPONENTS_BY_FAMILY.get(family)

    for fold in sorted(loss_df["fold"].unique()):
        df_fold = loss_df[loss_df["fold"] == fold].copy().reset_index(drop=True)
        histories[fold] = df_fold

        meta = load_checkpoint_meta(ckpt_path.parent, fold=fold)
        # kd 的 train/val 口径不同（训练含蒸馏、验证不含），因此不出 total loss 单折图
        if family != "kd":
            plot_fold_loss(df_fold, fold, figures_dir)
        plot_fold_head_loss(df_fold, fold, figures_dir)
        if components is not None:
            plot_fold_loss_components(df_fold, fold, figures_dir, components)
        # F1 曲线是选模依据，所有流水线都出；旧 run 没有 val_f1_* 列时跳过并告警
        if _has_f1_data(df_fold):
            # family 决定图例名（image_model / audio_model / multimodal / …），
            # 不能硬编码成 multimodal，否则五条流水线看起来都一样
            plot_fold_f1(df_fold, fold, figures_dir, meta=meta, family=family)
        # img_organ 才有验证硬 Dice 列；其它流水线该列全 NaN，这里直接跳过
        if _has_seg_dice_data(df_fold):
            plot_fold_seg_dice_hard(df_fold, fold, figures_dir, meta=meta)
        print(f"[evaluate] Saved loss/F1 plots for fold {fold} (family={family})")

    if histories:
        best_meta = load_checkpoint_meta(
            ckpt_path.parent, fold=None, best_model_name=ckpt_path.name
        )
        plot_all_folds_val_loss(histories, best_meta, figures_dir)
        print("[evaluate] Saved all_folds_val_loss.png")
        if plot_all_folds_f1(histories, figures_dir):
            print("[evaluate] Saved all_folds_f1.png")


def _has_f1_data(df) -> bool:
    """判断该折的日志里是否存在可画的验证 F1 列。

    Args:
        df: 单折 DataFrame。

    Returns:
        ``val_f1_<head>`` 中任一头有非 NaN 值时返回 True。F1 选模推广后所有流水线都会写
        这些列；改造前的历史 run（`metrics.jsonl` 无 `f1` 字段）只能得到 False，
        此时不生成空白 f1 图，只保留上游告警。
    """
    for task in TASKS:
        column = f"val_f1_{task}"
        if column in df.columns and df[column].notna().any():
            return True
    return False


def _has_seg_dice_data(df) -> bool:
    """判断该折日志里是否有可画的验证硬 Dice（``img_organ`` 专属）。

    Args:
        df: 单折 DataFrame。

    Returns:
        ``val_seg_dice_hard`` 存在且有非 NaN 值时返回 True。列本身对所有 run 都存在
        （:mod:`src.eval.parse_logs` 统一建列），所以必须看值；非 img_organ 的 run 恒为
        False，也就不会多出空白的 Dice 图。
    """
    column = "val_seg_dice_hard"
    return column in df.columns and df[column].notna().any()


def _warn_missing_plot_columns(family: str, loss_df) -> None:
    """对“该流水线本应可画、但数据缺失”的字段给出 WARNING。

    Args:
        family: :func:`resolve_plot_family` 的返回值。
        loss_df: :func:`parse_training_log` 的输出。

    Returns:
        None；只打印告警，不改变后续流程，确保缺数据时画图不中断。
    """
    # F1 曲线：所有流水线都应有；缺失通常是改造前的旧 run（metrics.jsonl 无 f1 字段）
    f1_col = "val_f1_manner"
    if f1_col not in loss_df.columns or not loss_df[f1_col].notna().any():
        print(
            "[evaluate] WARNING: 没有验证 F1 字段，跳过 fold{N}_f1.png 与 all_folds_f1.png"
            "（F1 只写在 metrics.jsonl 里；旧 run 需用新代码重训才会有）"
        )

    if family in LOSS_COMPONENTS_BY_FAMILY:
        missing = [
            train_col
            for _, train_col, _ in LOSS_COMPONENTS_BY_FAMILY[family]
            if train_col not in loss_df.columns or not loss_df[train_col].notna().any()
        ]
        if missing:
            print(f"[evaluate] WARNING: {family} 的 loss 分项缺失 {missing}，对应子图将标 n/a")

    # 改造前的 kd run 把总损失记在 loss_total 里，loss 只是分类项；此时 Total 格与 CLS 格重合
    if family == "kd":
        both = loss_df[["train_loss", "train_cls_loss"]].dropna()
        if not both.empty and (both["train_loss"] == both["train_cls_loss"]).all():
            print(
                "[evaluate] WARNING: kd 的 train loss 与 cls_loss 全程相等，"
                "可能是改造前的旧 run（总损失当年记在 loss_total）；"
                "此时 Total Loss 格与 CLS 格重合，需用新代码重训才有真实曲线"
            )

    missing_heads = [
        task
        for task in TASKS
        if f"train_loss_{task}" not in loss_df.columns
        or not loss_df[f"train_loss_{task}"].notna().any()
    ]
    if missing_heads:
        print(
            f"[evaluate] WARNING: 分类头 {missing_heads} 没有 loss 曲线，"
            "fold{N}_head_loss.png 中对应子图将标 n/a（单任务 run 属正常）"
        )


def _generate_task_plots(
    results: Dict[str, Dict[str, np.ndarray]],
    figures_dir: Path,
    metrics_dir: Path,
    show_paper_ref: bool = True,
) -> Dict[str, float]:
    """逐任务写 PRF1 图 / 混淆矩阵图与 metrics JSON。

    Args:
        results: ``run_inference`` 的输出（已按 manner 门控）。
        figures_dir: 图片输出目录（已存在）。
        metrics_dir: JSON 输出目录（不存在时自动创建）。
        show_paper_ref: 是否在 PRF1 图上画论文的 in-domain macro F1 参考线。
            TIMIT 是跨域结果，与论文数字不可比，调用方应传 False。

    Returns:
        ``{task: macro_f1}``。这是单 ckpt 路径下「按分类头汇总图」的数据来源；
        无类别名的任务不计入。

    Side effects:
        写 PNG / JSON，并向 stdout 打印进度。
    """
    scores: Dict[str, float] = {}
    for task in results:
        y_true = results[task]["labels"]
        y_pred = results[task]["preds"]
        class_names = CLASS_NAMES.get(task, [])

        if not class_names:
            print(f"[evaluate] WARNING: no class names for task={task}, skipping plots")
            continue

        if task == "vowel_backness":
            report_obj = _build_report_obj(y_true, y_pred, class_names, multilabel=True)
            _save_metrics_json(report_obj, task, metrics_dir)
            plot_task_prf1(report_obj, task, figures_dir, show_paper_ref=show_paper_ref)
            plot_task_multilabel_confusion(report_obj, task, figures_dir)
            scores[task] = float(report_obj["macro avg"]["f1"])
            print(f"[evaluate] Saved PRF1 & multilabel confusion plots for task={task}")
            continue

        n_expected = len(class_names)
        n_observed  = int(max(np.max(y_true), np.max(y_pred))) + 1
        if n_observed != n_expected:
            print(
                f"[evaluate] WARNING: task={task} has {n_expected} class names "
                f"but data uses {n_observed} classes. Clamping to {n_expected}."
            )

        report_obj = _build_report_obj(y_true, y_pred, class_names)
        _save_metrics_json(report_obj, task, metrics_dir)
        plot_task_prf1(report_obj, task, figures_dir, show_paper_ref=show_paper_ref)
        plot_task_confusion(report_obj, task, figures_dir)
        scores[task] = float(report_obj["macro avg"]["f1"])
        print(f"[evaluate] Saved PRF1 & confusion plots for task={task}")
    return scores

def _run_eval_for_mode(
    mode: str,
    eval_root: Path,
    checkpoint_path: str,
    device: str,
    skip_inference: bool,
    run_fold_comparison: bool,
    checkpoint_dir: Path,
    model_family: Optional[str] = None,
    timit_root: Optional[Path] = None,
    timit_subjects: Optional[List[str]] = None,
    use_frame_cache: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """跑一次 inference + per-task 图/metrics + meta，全部写入 eval_root 下。

    Args:
        mode: 测试集模式（``unseen_speaker`` / ``unseen_task`` / ``unseen_both`` / ``timit``），
            也作为子目录名与 meta 里的标记。
        eval_root: 本模式的输出根目录（内部分 ``figures/``/``raw/``/``metrics/``
            /``fold_comparison/``）。
        checkpoint_path: checkpoint 路径。
        device: 推理设备字符串。
        skip_inference: True 时优先复用 ``raw/results.pkl``。
        run_fold_comparison: 是否额外跑逐折对比评估（写入 ``fold_comparison/``）。
        checkpoint_dir: checkpoint 所在目录，逐折发现时用。
        model_family: ``--model`` 解析后的内部模型族标签；``None`` 表示自动识别。
        timit_root: USC-TIMIT 根目录（绝对路径）；``mode == "timit"`` 时必填。
        timit_subjects: TIMIT 被试过滤列表；None 表示全部被试。
        use_frame_cache: 是否使用 ckpt 里的整句帧缓存路径。

    Returns:
        ``{task: {"folds", "mean", "std"}}``：``--eval-folds`` 时为跳折汇总，否则为
        单份 ``best_model.pt`` 的结果（``folds`` 为空、``std`` 为 0）。

    Side effects:
        创建目录、写图/JSON/pickle 缓存；均通过 ``print`` 汇报。
    """
    figures_dir = eval_root / "figures"
    raw_dir     = eval_root / "raw"
    metrics_dir = eval_root / "metrics"
    fold_comparison_dir = eval_root / "fold_comparison"

    ensure_dir(figures_dir)
    ensure_dir(raw_dir)

    results, meta = _run_or_load_inference(
        checkpoint_path=checkpoint_path,
        device=device,
        mode=mode,
        skip_inference=skip_inference,
        raw_dir=raw_dir,
        model_family=model_family,
        timit_root=timit_root,
        timit_subjects=timit_subjects,
        use_frame_cache=use_frame_cache,
    )

    active_tasks = _active_tasks_from_meta(meta)
    n_samples = len(results[active_tasks[0]]["labels"]) if active_tasks else 0
    print(
        f"[evaluate][{mode}] Inference complete — "
        f"model_family={meta.get('model_family')}, "
        f"active tasks: {active_tasks}, samples: {n_samples}"
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    task_scores = _generate_task_plots(
        results, figures_dir, metrics_dir, show_paper_ref=(mode != TIMIT_MODE)
    )

    meta["mode"] = mode
    meta["n_samples"] = n_samples
    meta_path = eval_root / "meta.json"
    meta_serialisable: Dict[str, Any] = {}
    for k, v in meta.items():
        if k == "config":
            meta_serialisable[k] = str(v) if not isinstance(v, dict) else v
        elif isinstance(v, np.integer):
            meta_serialisable[k] = int(v)
        elif isinstance(v, np.floating):
            meta_serialisable[k] = float(v)
        else:
            try:
                json.dumps(v)
                meta_serialisable[k] = v
            except (TypeError, ValueError):
                meta_serialisable[k] = str(v)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_serialisable, f, indent=2, ensure_ascii=False)
    print(f"[evaluate][{mode}] Saved meta → {meta_path}")

    if run_fold_comparison:
        # 只对比本次训练实际跑过的折（data.train_fold），跳过目录中的历史遗留 checkpoint
        data_cfg = (meta.get("config") or {}).get("data", {})
        train_fold = data_cfg.get("train_fold")
        if isinstance(train_fold, int):
            allowed_folds = {train_fold}
        elif train_fold:
            allowed_folds = {int(fold) for fold in train_fold}
        else:
            allowed_folds = None
        return _run_fold_comparison(
            checkpoint_dir=checkpoint_dir,
            device=device,
            mode=mode,
            out_dir=fold_comparison_dir,
            skip_inference=skip_inference,
            allowed_folds=allowed_folds,
            model_family=model_family,
            timit_root=timit_root,
            timit_subjects=timit_subjects,
            use_frame_cache=use_frame_cache,
        )

    # 单 ckpt 路径：没有跳折数据，标准差记 0（柱状图会自动不画误差线）
    return {
        task: {"folds": {}, "mean": value, "std": 0.0}
        for task, value in task_scores.items()
    }

def _overall_head_stats(head_stats: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """在四个头之外补一条 ``overall``：逐折先对可用头取平均，再跳折求 mean/std。

    这个定义与训练脚本的选模指标 ``f1 mean`` 完全一致（四头等权），所以图上的 ``overall``
    柱就是训练时用来选 ckpt 的那个量。单 ckpt 路径（无 ``folds``）退化为「四头 mean 的均值」，
    标准差记 0。

    Args:
        head_stats: ``{head: {"folds": {fold_id: f1}, "mean": float, "std": float}}``；
            来自 :func:`_run_fold_comparison` 或单 ckpt 路径的包装。

    Returns:
        新的字典，保留原头并在末尾追加 ``overall``（若四头均无数据则不追加）。
    """
    stats_by_head: Dict[str, Dict[str, Any]] = {
        task: {
            "folds": dict(values.get("folds") or {}),
            "mean": float(values.get("mean", float("nan"))),
            "std": float(values.get("std", 0.0)),
        }
        for task, values in head_stats.items()
    }

    # 逐折平均：只在该折有值的头之间平均，避免某个头整折无有效帧时被当成 0 稀释
    fold_ids = sorted({fid for values in stats_by_head.values() for fid in values["folds"]})
    overall_folds: Dict[int, float] = {}
    for fold_id in fold_ids:
        fold_values = [
            values["folds"][fold_id]
            for values in stats_by_head.values()
            if fold_id in values["folds"]
        ]
        if fold_values:
            overall_folds[fold_id] = float(np.mean(fold_values))

    if overall_folds:
        array = np.asarray(list(overall_folds.values()), dtype=float)
        stats_by_head["overall"] = {
            "folds": dict(sorted(overall_folds.items())),
            "mean": float(array.mean()),
            "std": float(array.std(ddof=0)),
        }
    else:
        means = [
            values["mean"]
            for values in stats_by_head.values()
            if not np.isnan(values["mean"])
        ]
        if means:
            stats_by_head["overall"] = {
                "folds": {},
                "mean": float(np.mean(means)),
                "std": 0.0,
            }
    return stats_by_head


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """评测入口：画 loss 图 → 按 ``--eval-sets`` 逐个测试集推理 → 逐任务图/指标。

    流程：解析路径（``--log-dir`` 优先，其次 ``--runs-dir`` 自动挑选最新 run）→
    按 ckpt 自动识别流水线并生成对应 loss 图集 → 对 ``--eval-sets`` 指定的测试集
    （默认 ``unseen_speaker`` / ``unseen_task`` / ``unseen_both``，可选加 ``timit``）
    逐个推理并出 PRF1/混淆矩阵（``--skip-inference`` 时复用缓存，``--eval-folds`` 额外
    做逐折对比）。

    Args:
        None；参数全部来自 CLI（见 :func:`build_parser`）。

    Returns:
        None。副作用：创建 ``<output_dir>/eval/`` 目录树并写 PNG / JSON / pickle。

    Note:
        ``timit`` 的目录完整性（``labels/`` / ``images/`` / ``audios/`` 均存在）在启动时
        校验：跨域推理动辄要跑几十万帧，跑到一半才因为路径错而挂掉代价太高。
    """
    parser = build_parser()
    args = parser.parse_args()

    print("[evaluate] Resolving paths ...")
    checkpoint_path = str(Path(args.checkpoint).resolve())
    # ── Resolve log directory ────────────────────────────────────────────────
    # Priority: --log-dir > --runs-dir auto-discovery > None (skip curves)
    log_dir: Path | None = Path(args.log_dir).resolve() if args.log_dir else None

    if log_dir is None and args.runs_dir is not None:
        log_dir = find_latest_run_dir(
            args.runs_dir, prefix=args.run_prefix
        ).resolve()
        print(f"[evaluate] Auto-detected latest run: {log_dir.name}  ({log_dir})")

    # If --output-dir is omitted, use the explicit or auto-detected log_dir.
    if args.output_dir is not None:
        output_dir = Path(args.output_dir).resolve()
    elif log_dir is not None:
        output_dir = log_dir
        print(f"[evaluate] No --output-dir provided; using log directory: {output_dir}")
    else:
        parser.error(
            "--output-dir is required when neither --log-dir nor --runs-dir "
            "provides a log directory"
        )

    # ── Resolve paths ────────────────────────────────────────────────────────
    eval_dir    = output_dir / "eval"
    figures_dir = eval_dir / "figures"
    raw_dir     = eval_dir / "raw"
    metrics_dir = eval_dir / "metrics"
    fold_comparison_dir = eval_dir / "fold_comparison"

    ensure_dir(figures_dir)
    ensure_dir(raw_dir)

    # 在入口处就把 --model 的别名翻译成内部标签（``multi`` → ``multimodal_fusion``），
    # 下游的缓存校验拿 meta["model_family"] 直接比字符串即可。
    # 提前到画图之前：_generate_loss_plots 拿它作为流水线判定的次级依据。
    model_family = resolve_model_family_override(args.model)
    if model_family is not None:
        print(f"[evaluate] Model family pinned via --model: {model_family}")

    # ── 1. Training loss plots (optional) ───────────────────────────────────
    if log_dir is not None:
        _generate_loss_plots(log_dir, checkpoint_path, figures_dir, model_family_hint=model_family)
    else:
        print("[evaluate] No log directory provided; skipping loss curves.")

    # ── Resolve TIMIT root (仅选到 timit 时才解析与校验) ────────────────────
    timit_root: Optional[Path] = None
    if TIMIT_MODE in args.eval_sets:
        timit_root = Path(args.timit_root).resolve()
        missing_dirs = [
            sub for sub in ("labels", "images", "audios")
            if not (timit_root / sub).is_dir()
        ]
        if missing_dirs:
            parser.error(
                f"--timit-root {timit_root} 缺少子目录 {missing_dirs}；"
                "USC-TIMIT 需包含 labels/ images/ audios/。"
            )
        print(f"[evaluate] USC-TIMIT root: {timit_root}")
        if args.timit_subjects:
            print(f"[evaluate] USC-TIMIT subjects: {args.timit_subjects}")

    # ── 2. Inference ─────────────────────────────────────────────────────────
    device = _resolve_device(args.device)
    checkpoint_dir = Path(args.checkpoint).resolve().parent

    # 去重保序：重复的 mode 会重建同一目录两次，等于把最贵的推理跑两遍
    eval_sets = list(dict.fromkeys(args.eval_sets))
    # 按分类头汇总：{mode: {head: {"folds", "mean", "std"}}}，跳 mode 累加
    heads_by_mode: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mode in eval_sets:
        print(f"[evaluate] === Running eval_mode={mode} ===")
        head_stats = _run_eval_for_mode(
            mode=mode,
            eval_root=eval_dir / mode,
            checkpoint_path=checkpoint_path,
            device=device,
            skip_inference=args.skip_inference,
            run_fold_comparison=args.eval_folds,
            checkpoint_dir=checkpoint_dir,
            model_family=model_family,
            timit_root=timit_root,
            timit_subjects=args.timit_subjects,
            use_frame_cache=not args.no_frame_cache,
        )
        if head_stats:
            heads_by_mode[mode] = _overall_head_stats(head_stats)

    # 按分类头柱状图：跳过所有测试集拼一张图；失败不影响已跑完的推理与单集结果
    if heads_by_mode:
        try:
            metrics_dir.mkdir(parents=True, exist_ok=True)
            summary_path = metrics_dir / "heads_test_set_summary.json"
            with summary_path.open("w", encoding="utf-8") as f:
                json.dump(heads_by_mode, f, indent=2, ensure_ascii=False)
            print(f"[evaluate] Saved head summary → {summary_path}")
            plot_heads_test_set_performance(
                heads_by_mode, figures_dir / "heads_test_set_performance.png"
            )
            print("[evaluate] Saved heads_test_set_performance.png")
        except Exception as exc:  # noqa: BLE001 —— 画图失败不该让昂贵的评测总进程崩掉
            print(f"[evaluate] WARNING: 按分类头汇总图生成失败（{exc}），跳过")
    else:
        print("[evaluate] WARNING: 没有可汇总的分类头指标，跳过 heads_test_set_performance.png")

    print("[evaluate] Done.")


if __name__ == "__main__":
    main()
