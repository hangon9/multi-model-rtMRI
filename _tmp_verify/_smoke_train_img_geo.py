"""img_geo（纯几何量）的端到端小规模冒烟：真数据子集 + 1 epoch + 1 折。

与 `test_img_geo.py` 的分工：那边用假数据测几何量本身与模型/循环，不需要数据集；
这里用**真实图像的极小子集**跑一遍 `train_img_mask.py`（`mode: "only"`）的完整入口，验证配置
解析、loader 接线、日志字段（`geo_conv1 |W|=`）、checkpoint 落盘与 `run_inference` 读回。

数据做法：在临时目录里生成一份**过滤后的 CSV**（只留 3 名被试 × 2 个任务），其中的
`image_path` / `audio_path` 直接指向真实文件，因此 `data.root` 可以指到临时目录而不用复制
几十 GB 图像。每个被试的每个任务只取前若干帧，保证本机 CPU 上几十秒内跑完。

用法::

    conda activate rtmri
    python _tmp_verify/_smoke_train_img_geo.py

注意：全量训练（5 折 × 30 epochs）请交给 HPC，本脚本只验证「代码能跑通」。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]
#: 真实 annot-16 数据根目录（只读，本脚本不改它）
REAL_ROOT = REPO_ROOT / "data" / "USC-annot-16"
#: 冒烟用的三个被试与两个任务：两个 task_type（bvt / topic）才能让 unseen_speaker、
#: unseen_task、unseen_both 三个测试集都非空，而 train_val 仍有两个 group 可以做 2 折
SUBJECTS = ("sub009", "sub013", "sub030")
TASKS = ("bvt", "topic2")
#: 每个被试的每个任务最多取多少帧（越小越快；11 帧窗口会再丢掉首尾各 5 帧）
MAX_FRAMES_PER_SUBJECT = 200


def _build_small_root(tmp: Path) -> Path:
    """在 ``tmp`` 下生成过滤后的 CSV，返回新的 ``data.root``。

    Args:
        tmp: 临时根目录。

    Returns:
        新建的数据集根目录（内含 ``DataFrame-annot-16.csv``）。

    Raises:
        FileNotFoundError: 真实数据集或指定被试/任务缺失时抛出。
    """
    real_csv = REAL_ROOT / "DataFrame-annot-16.csv"
    if not real_csv.exists():
        raise FileNotFoundError(f"找不到真实数据索引：{real_csv}")

    df = pd.read_csv(real_csv)
    keep = df["subject"].isin(SUBJECTS) & df["task"].isin(TASKS)
    small = df[keep].groupby(["subject", "task"], group_keys=False).head(
        MAX_FRAMES_PER_SUBJECT
    )
    if small.empty:
        raise FileNotFoundError(
            f"{real_csv} 里没有 subject∈{SUBJECTS} 且 task∈{TASKS} 的行"
        )

    # 路径改成绝对路径：临时 root 与真实数据目录不再有相对关系
    small = small.copy()
    for column in ("image_path", "audio_path"):
        small[column] = small[column].map(lambda p: str((REPO_ROOT / p).resolve()))

    out_root = tmp / "annot16_small"
    out_root.mkdir(parents=True, exist_ok=True)
    small.to_csv(out_root / "DataFrame-annot-16.csv", index=False)
    return out_root


def _write_config(tmp: Path, data_root: Path, mode: str) -> Path:
    """以对应的真实配置为模板，改小规模冒烟所需的键，写到 ``tmp`` 下。

    Args:
        tmp: 临时根目录（checkpoint / log 都落在它下面，不污染仓库）。
        data_root: :func:`_build_small_root` 产出的数据集根目录。
        mode: ``model.geometry.mode``，``"only"``（G0）或 ``"fuse"``（E2），决定用哪份模板
            （``configs/img_geo_only_ResNet50.yaml`` / ``configs/img_mask_geo_fuse_ResNet50.yaml``）。

    Returns:
        生成的 YAML 路径。

    Raises:
        ValueError: ``mode`` 不是 ``only`` / ``fuse`` 时抛出（本冒烟不测 ``none``）。

    Note:
        只改「规模」与「路径」相关的键；``model.geometry`` 与 ``loss`` / ``train`` 的其它键
        原样继承模板，这样冒烟跑的就是真实配置。E2 的模型仍是 ResNet50（本机 CPU 上 84×84
        的几十步可以接受），所以它的冒烟比 G0 慢。
    """
    if mode == "only":
        template = REPO_ROOT / "configs" / "img_geo_only_ResNet50.yaml"
        exp_name = "img_geo_only_smoke"
    elif mode == "fuse":
        template = REPO_ROOT / "configs" / "img_mask_geo_fuse_ResNet50.yaml"
        exp_name = "img_mask_geo_fuse_smoke"
    else:
        raise ValueError(f"--mode 只能是 only / fuse，实际 {mode!r}")

    with template.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["experiment_name"] = exp_name
    config["data"].update(
        {
            "root": str(data_root),
            # 只留一个 unseen 被试、一个 unseen 任务类型：三个测试集都非空，
            # train_val 剩 sub009 + sub030 两个 group，刚好能分 2 折
            "unseen_speakers": ["sub013"],
            "unseen_task_types": ["topic"],
            "n_splits": 2,
            "train_fold": [1],
        }
    )
    config["model"]["geometry"]["hidden_dim"] = 32       # 冒烟用小模型，CPU 上秒级
    config["train"].update(
        {
            "epochs": 1,              # 第 0 个 epoch 就是最后一个 ⇒ 一定会跑验证
            "batch_size": 8,
            "num_workers": 0,
        }
    )
    config["paths"] = {
        "checkpoint_dir": str(tmp / "checkpoints"),
        "log_dir": str(tmp / "logs"),
    }

    config_path = tmp / f"{config['experiment_name']}.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return config_path


def _close_log_handlers() -> None:
    """关掉 TrainingLogger 注册到 `logging.getLogger('training')` 上的文件 handler。

    Note:
        Windows 上 FileHandler 没关就删不掉文件（shutil.rmtree 会报 WinError 32）。
        训练脚本本身不负责关 logger（进程退出时由解释器收尾），临时目录的清理必须先调本函数。
    """
    import logging

    logger = logging.getLogger("training")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _find_run_dir(log_root: Path, experiment_name: str) -> Path:
    """返回 ``log_root`` 下本次冒烟的运行目录。

    Args:
        log_root: ``paths.log_dir``（TrainingLogger 会在它下面按 experiment_name + 时间建目录）。
        experiment_name: 本次冒烟使用的实验名前缀。

    Returns:
        运行目录路径（时间戳最大者）。

    Raises:
        FileNotFoundError: 没有找到任何运行目录时抛出。
    """
    runs = sorted(log_root.glob(f"{experiment_name}_*"))
    if not runs:
        raise FileNotFoundError(f"{log_root} 下没有 {experiment_name}_* 运行目录")
    return runs[-1]


def main() -> int:
    """跑一次 1 折 1 epoch 的训练 + 推理，校验输出文件与关键日志行。

    用法::

        python _tmp_verify/_smoke_train_img_geo.py              # G0（mode: only）
        python _tmp_verify/_smoke_train_img_geo.py --mode fuse   # E2（mode: fuse，慢 ~1 分钟）
    """
    import argparse
    import shutil

    parser = argparse.ArgumentParser(description="img_geo / E2 的真实数据小规模冒烟")
    parser.add_argument("--mode", default="only", choices=("only", "fuse"))
    args = parser.parse_args()
    mode = args.mode

    # 延迟 import：train_img_mask 会连带 import 整个训练栈，失败时应先看到真实报错位置
    from train_img_mask import main as train_main

    tmp = Path(tempfile.mkdtemp(prefix=f"geo_smoke_{mode}_"))
    print(f"[smoke] mode={mode}，临时目录 → {tmp}")
    try:
        data_root = _build_small_root(tmp)
        config_path = _write_config(tmp, data_root, mode)
        print(f"[smoke] config → {config_path}")

        argv_backup = sys.argv
        sys.argv = ["train_img_mask.py", "--config", str(config_path)]
        try:
            train_main()
        finally:
            sys.argv = argv_backup

        # ---- 1) checkpoint 落盘（全局 + 单折） ----
        ckpt_dir = tmp / "checkpoints"
        best = ckpt_dir / "best_model.pt"
        fold_best = ckpt_dir / "best_model_fold_1.pt"
        assert best.exists(), f"没有写出 {best}"
        assert fold_best.exists(), f"没有写出 {fold_best}"

        # ---- 2) 日志：metrics.jsonl 有验证 f1，training.log 有对应模式的范数记录 ----
        run_dir = _find_run_dir(tmp / "logs", config_path.stem)
        metrics = pd.read_json(run_dir / "metrics.jsonl", lines=True)
        val_rows = metrics[metrics["phase"] == "validation"]
        assert not val_rows.empty, "metrics.jsonl 里没有 validation 行"
        assert "f1" in val_rows.columns, f"validation 行缺少 f1 列：{list(metrics.columns)}"
        assert val_rows["f1"].notna().any(), "validation 的 f1 全为空"

        log_text = (run_dir / "training.log").read_text(encoding="utf-8")
        assert "geo_conv1 |W|=" in log_text, "training.log 里缺少几何编码器的范数"
        if mode == "only":
            assert "mask_conv |W|=" not in log_text, "G0 不应记录 mask_conv 范数"
        else:
            # E2 的两路上游都要能看到：mask 卷积 + 零初始化的残差投影
            assert "mask_conv |W|=" in log_text, "E2 应记录 mask_conv 范数"
            assert "geo_fusion |W|=" in log_text, "E2 应记录 geo_fusion 范数"

        # ---- 3) 推理读回：同一份 ckpt 走 run_inference（unseen_speaker = sub013） ----
        from src.eval.inference import run_inference

        results, meta = run_inference(best, device="cpu", mode="unseen_speaker")
        expect_family = "image_geo" if mode == "only" else "image_mask"
        assert meta["model_family"] == expect_family, (
            f"模型族应为 {expect_family}，实际 {meta['model_family']}"
        )
        assert meta["geo_mode"] == "gt", f"geo_mode 不对：{meta['geo_mode']}"
        assert results["manner"]["preds"].size > 0, "推理没有产出任何预测"
        print(
            f"[smoke] run_inference 产出 {results['manner']['preds'].size} 帧预测，"
            f"fold={meta['fold']} epoch={meta['epoch']}"
        )
    finally:
        # 先关文件 handler，再删临时目录（Windows 上不关就会 WinError 32）
        _close_log_handlers()
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n[_smoke_train_img_geo] 端到端冒烟通过（mode={mode}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
