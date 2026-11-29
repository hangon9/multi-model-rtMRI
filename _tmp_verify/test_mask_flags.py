"""器官 mask 开关（data.train_mask / data.eval_mask）的本地验证（假数据、CPU、秒级）。

覆盖：
- T1 ``resolve_mask_flags``：新键齐全 / 只有旧键 ``use_mask`` / 都没有 / 新旧混写；
- T2 ``resolve_use_mask``：train 与 eval 两个 phase 的取值，以及非法 phase 的失败语义；
- T3 ``create_dataloader``：默认按阶段解析（train → train_mask，val/test → eval_mask）与显式覆盖；
- T4 ``create_timit_dataloader``：固定按评估阶段解析；
- T5 ``_require_eval_mask``：``image_mask`` 族缺 ``eval_mask`` 时响亮失败，其它族放行。

用法::

    conda activate rtmri
    python _tmp_verify/test_mask_flags.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import splits  # noqa: E402
from data.splits import (  # noqa: E402
    MASK_FLAG_EVAL,
    MASK_FLAG_LEGACY,
    MASK_FLAG_TRAIN,
    create_dataloader,
    create_timit_dataloader,
    resolve_mask_flags,
    resolve_use_mask,
)
from src.eval.inference import _require_eval_mask  # noqa: E402

#: 累积失败项；全部跑完再统一报告，避免第一处断言就中断看不到其它结论
FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    """记录一条断言结果并打印。

    Args:
        label: 断言的可读描述，失败时直接进报告。
        condition: 断言是否成立。
        detail: 失败时附加的实际值/上下文；成功时也会打印，便于对照预期。

    Returns:
        None。副作用：打印一行；失败时把 ``label`` 追加到模块级 ``FAILURES``。
    """
    if condition:
        print(f"[PASS] {label}" + (f" — {detail}" if detail else ""))
    else:
        print(f"[FAIL] {label}" + (f" — {detail}" if detail else ""))
        FAILURES.append(label)


# ---------------------------------------------------------------------------
# 假数据集：只记录 create_dataloader 传下来的 use_mask
# ---------------------------------------------------------------------------

class _RecordingDataset(Dataset):
    """把构造实参记录下来的假数据集，取代真实的 USCAnnot16Dataset / USCTIMITDataset。

    Note:
        ``create_dataloader`` 在本模块里通过 monkeypatch 拿到本类，因此这里不需要任何
        真实图像 / 音频文件；``__getitem__`` 也不会被调用（只构造 DataLoader）。
    """

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        # 真实数据集把开关存成 self.use_mask，下面的断言直接读这个属性
        self.use_mask = bool(kwargs.get("use_mask", False))

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> dict:
        return {}


def _annot16_config(**data_overrides) -> dict:
    """构造一份足够让 ``create_dataloader`` 跑完的最小配置。

    Args:
        **data_overrides: 覆盖 ``data`` 块的键（例如 ``train_mask=True``）。

    Returns:
        完整配置字典；其余取值与真实配置同构但都是最小化常量。
    """
    data = {
        "dataset": "USC-annot-16",
        "root": "unused",
        "fps": 15,
        "audio_sample_rate": 16000,
        "window_frames": 1,
    }
    data.update(data_overrides)
    return {
        "data": data,
        "model": {"image_encoder": {"img_size": 8}},
        "train": {"batch_size": 1, "num_workers": 0},
    }


# ---------------------------------------------------------------------------
# T1：只有新键 / 只有旧键 / 都没有 / 新旧混写
# ---------------------------------------------------------------------------

def test_resolve_mask_flags() -> None:
    """``resolve_mask_flags`` 四种输入组合下的返回值与告警行为。"""
    # 新键齐全：原样返回，不告警
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flags = resolve_mask_flags({MASK_FLAG_TRAIN: True, MASK_FLAG_EVAL: False})
    check(
        "新键齐全时原样返回",
        flags == (True, False),
        f"{flags}",
    )
    check("新键齐全时不告警", len(caught) == 0, f"warnings={len(caught)}")

    # 只有旧键：按历史语义（训练与推理都开）兼容，并告警
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flags = resolve_mask_flags({MASK_FLAG_LEGACY: True})
    check("只有旧 use_mask=true 时兼容成 (True, True)", flags == (True, True), f"{flags}")
    check(
        "旧键兼容时给出 FutureWarning",
        any(issubclass(w.category, FutureWarning) for w in caught),
        f"categories={[w.category.__name__ for w in caught]}",
    )

    # 什么都没有：不读 mask
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flags = resolve_mask_flags({})
    check("两个新键都没有时返回 (False, False)", flags == (False, False), f"{flags}")
    check("缺键时不告警", len(caught) == 0, f"warnings={len(caught)}")

    # 新旧混写：新键说了算，旧键只告警
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flags = resolve_mask_flags(
            {MASK_FLAG_LEGACY: True, MASK_FLAG_TRAIN: False, MASK_FLAG_EVAL: False}
        )
    check("新旧混写时新键优先", flags == (False, False), f"{flags}")
    check(
        "新旧混写时告警旧键被忽略",
        any(issubclass(w.category, FutureWarning) for w in caught),
        f"categories={[w.category.__name__ for w in caught]}",
    )


# ---------------------------------------------------------------------------
# T2：按阶段取值
# ---------------------------------------------------------------------------

def test_resolve_use_mask() -> None:
    """``resolve_use_mask`` 只认对应阶段的键，非法 phase 必须抛错。"""
    cfg = {MASK_FLAG_TRAIN: True, MASK_FLAG_EVAL: False}
    check("phase=train 取 train_mask", resolve_use_mask(cfg, "train") is True)
    check("phase=eval 取 eval_mask", resolve_use_mask(cfg, "eval") is False)

    try:
        resolve_use_mask(cfg, "validation")
    except ValueError as exc:
        check("非法 phase 抛 ValueError", "train" in str(exc), str(exc))
    else:
        check("非法 phase 抛 ValueError", False, "没有抛错")


# ---------------------------------------------------------------------------
# T3 / T4：create_dataloader 与 create_timit_dataloader 的解析结果
# ---------------------------------------------------------------------------

def test_create_dataloader_mask_resolution() -> None:
    """train loader 跟 train_mask、val/test loader 跟 eval_mask，显式覆盖优先。"""
    original_annot = splits.USCAnnot16Dataset
    original_timit = splits.USCTIMITDataset
    splits.USCAnnot16Dataset = _RecordingDataset
    splits.USCTIMITDataset = _RecordingDataset
    try:
        cfg = _annot16_config(train_mask=True, eval_mask=False)

        train_mask_seen = create_dataloader(None, cfg, train=True).dataset.use_mask
        check("train=True 读 train_mask", train_mask_seen is True, f"{train_mask_seen}")

        eval_mask_seen = create_dataloader(None, cfg, train=False).dataset.use_mask
        check("train=False 读 eval_mask", eval_mask_seen is False, f"{eval_mask_seen}")

        override_true = create_dataloader(
            None, cfg, train=False, use_mask=True
        ).dataset.use_mask
        check("显式 use_mask=True 覆盖 eval_mask", override_true is True, f"{override_true}")

        override_false = create_dataloader(
            None, cfg, train=True, use_mask=False
        ).dataset.use_mask
        check("显式 use_mask=False 覆盖 train_mask", override_false is False, f"{override_false}")

        # 历史 ckpt 的内嵌 config：只有 use_mask，训练与评估都应读 mask
        legacy_cfg = _annot16_config(**{MASK_FLAG_LEGACY: True})
        legacy_train = create_dataloader(None, legacy_cfg, train=True).dataset.use_mask
        legacy_eval = create_dataloader(None, legacy_cfg, train=False).dataset.use_mask
        check(
            "旧键 ckpt 在训/评两侧都读 mask",
            legacy_train is True and legacy_eval is True,
            f"train={legacy_train} eval={legacy_eval}",
        )

        # TIMIT 只出现在评估链路，固定按 eval 阶段解析
        timit_cfg_eval = _annot16_config(train_mask=True, eval_mask=True)
        timit_on = create_timit_dataloader(None, timit_cfg_eval).dataset.use_mask
        check("timit loader 读 eval_mask=True", timit_on is True, f"{timit_on}")

        timit_off = create_timit_dataloader(None, cfg).dataset.use_mask
        check("timit loader 读 eval_mask=False", timit_off is False, f"{timit_off}")
    finally:
        splits.USCAnnot16Dataset = original_annot
        splits.USCTIMITDataset = original_timit


# ---------------------------------------------------------------------------
# T5：image_mask 族在评估期的 mask 前置校验
# ---------------------------------------------------------------------------

def test_require_eval_mask() -> None:
    """image_mask 族缺 eval_mask 时抛错；其它族与历史 ckpt 均放行。"""
    ckpt_path = "checkpoints/img_mask_oracle_ResNet50/best_model.pt"

    try:
        _require_eval_mask(
            {"data": {MASK_FLAG_TRAIN: True, MASK_FLAG_EVAL: False}},
            "image_mask",
            ckpt_path,
        )
    except ValueError as exc:
        check("image_mask + eval_mask=false 抛 ValueError", "eval_mask" in str(exc), str(exc))
    else:
        check("image_mask + eval_mask=false 抛 ValueError", False, "没有抛错")

    # eval_mask=true：正常放行
    _require_eval_mask(
        {"data": {MASK_FLAG_TRAIN: True, MASK_FLAG_EVAL: True}}, "image_mask", ckpt_path
    )
    check("image_mask + eval_mask=true 放行", True)

    # 历史 ckpt（只有 use_mask=true）：兼容成读 mask，放行
    _require_eval_mask({"data": {MASK_FLAG_LEGACY: True}}, "image_mask", ckpt_path)
    check("image_mask + 旧 use_mask=true 兼容放行", True)

    # 非 mask 族：即使 eval_mask=false 也不该被这条校验拦住（img_organ 就靠它）
    _require_eval_mask({"data": {MASK_FLAG_TRAIN: True, MASK_FLAG_EVAL: False}}, "image", ckpt_path)
    check("其它族在 eval_mask=false 下放行", True)


def main() -> None:
    """依次跑完各组断言，最后汇总失败项并以退出码反映结果。"""
    test_resolve_mask_flags()
    test_resolve_use_mask()
    test_create_dataloader_mask_resolution()
    test_require_eval_mask()

    if FAILURES:
        raise SystemExit(f"\n{len(FAILURES)} 项失败：" + "；".join(FAILURES))
    print("\n全部通过")


if __name__ == "__main__":
    main()
