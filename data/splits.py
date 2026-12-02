import warnings

import pandas as pd
from pathlib import Path

from torch.utils.data import DataLoader

from data.annot_16_prepare import build_dataframe_annot_16
from data.mask_geometry import resolve_geometry_mode
from data.USCAnnot16Loader import USCAnnot16Dataset
from data.USCTIMITLoader import USCTIMITDataset
from data.timit_prepare import build_timit_dataframe


def _get_window_frames(data_cfg: dict) -> int:
    if "window_frames" in data_cfg and data_cfg["window_frames"] is not None:
        return max(int(data_cfg["window_frames"]), 1)

    return 1


# ---------------------------------------------------------------------------
# 器官 mask 开关：data.train_mask / data.eval_mask
# ---------------------------------------------------------------------------
# 两个键分别控制「训练脚本建的 loader」与「评估入口建的 loader」是否读取器官 mask。
# 分开的理由：img_organ 训练期要把 GT mask 当分割监督，推理期只有图像不能读 mask；
# 而 oracle（img_mask）流水线两处都要读。旧键 data.use_mask 无法表达这层区别。

#: 训练阶段读的键（train/val loader 都按它解析）
MASK_FLAG_TRAIN = "train_mask"
#: 评估阶段读的键（inference / evaluate / TIMIT loader 按它解析）
MASK_FLAG_EVAL = "eval_mask"
#: 已废弃的旧键：只出现在历史 YAML 与历史 checkpoint 的内嵌 config 里
MASK_FLAG_LEGACY = "use_mask"


def resolve_mask_flags(cfg_data: dict) -> tuple[bool, bool]:
    """解析本次 run 在训练期与评估期是否需要读器官 mask。

    Args:
        cfg_data: 完整配置的 ``data`` 块；可以来自 YAML，也可以是 checkpoint 内嵌的
            历史 config（后者可能只有旧键 ``use_mask``）。

    Returns:
        ``(train_mask, eval_mask)``。两个键缺失时均为 ``False``，与旧基线（不读 mask）
        的行为一致。

    Warns:
        FutureWarning: 出现旧键 ``data.use_mask`` 时告警其已废弃；只在该键单独存在时
            按历史语义兼容成 ``(True, True)``。

    Note:
        旧键 ``use_mask`` 的兼容规则：单独出现时视为训练与评估都开——那是 oracle 流水线
        本来的语义（推理期也把真值 mask 当输入），否则历史 checkpoint 会静默退化成
        3 通道输入。新旧键混写时新键优先、旧键只告警不生效（不做隐式补齐，避免少写
        一个键仍然能跑）。``warnings`` 默认过滤器按告警位置去重，所以每进程只打印一次，
        不会在每折建 loader 时刷屏。
    """
    has_new_flag = MASK_FLAG_TRAIN in cfg_data or MASK_FLAG_EVAL in cfg_data

    # 情况一：只有旧键（或什么都没有）。use_mask=True 曾是「训练与推理都读 mask」
    if not has_new_flag:
        if bool(cfg_data.get(MASK_FLAG_LEGACY, False)):
            warnings.warn(
                f"data.{MASK_FLAG_LEGACY} 已废弃：按历史语义视为 data.{MASK_FLAG_TRAIN}=true "
                f"且 data.{MASK_FLAG_EVAL}=true；新配置请改用这两个键",
                FutureWarning,
                stacklevel=2,
            )
            return True, True
        return False, False

    # 情况二：新旧键混写。新键说了算，旧键被忽略——oracle 若要两处都开必须显式写
    if MASK_FLAG_LEGACY in cfg_data:
        warnings.warn(
            f"data.{MASK_FLAG_LEGACY} 已废弃并被忽略，只读 data.{MASK_FLAG_TRAIN} / "
            f"data.{MASK_FLAG_EVAL}",
            FutureWarning,
            stacklevel=2,
        )

    return (
        bool(cfg_data.get(MASK_FLAG_TRAIN, False)),
        bool(cfg_data.get(MASK_FLAG_EVAL, False)),
    )


def resolve_use_mask(cfg_data: dict, phase: str = "train") -> bool:
    """按阶段取 mask 开关，供建 loader 的代码调用。

    Args:
        cfg_data: 完整配置的 ``data`` 块。
        phase: ``"train"`` 取 ``data.train_mask``，``"eval"`` 取 ``data.eval_mask``。

    Returns:
        该阶段是否读器官 mask。

    Raises:
        ValueError: ``phase`` 不是上面两个取值时抛出（写错了键会默默变成「不读 mask」，
            必须响亮失败）。

    Note:
        这里**不做** ``train_mask or eval_mask``：评估入口只认 ``eval_mask``，否则
        ``train_mask: true`` 的 checkpoint 在评估时又会被 OR 回 true，问题原地复现。
        需要「本次 run 是否用到 mask 基础设施」的判定（``mask_values`` 校验、模型通道数）
        请用 :func:`resolve_mask_flags` 自己取 OR。
    """
    train_mask, eval_mask = resolve_mask_flags(cfg_data)
    if phase == "train":
        return train_mask
    if phase == "eval":
        return eval_mask
    raise ValueError(f"phase 只能是 'train' 或 'eval'，实际得到: {phase!r}")


def resolve_geometry_cfg(config: dict):
    """按 ``model.geometry.mode`` 决定要不要给 loader 传几何特征配置。

    Args:
        config: 完整配置；只读 ``model.geometry``。

    Returns:
        ``mode == "none"``（或没写 ``model.geometry``）时返回 ``None``，此时 loader 不会
        多返回 ``geometry`` 键，batch 内容与改动前一致；``"only"`` / ``"fuse"`` 时返回
        ``model.geometry`` 块本体，由 loader 自己用 ``resolve_feature_cfg`` 解析
        ``dist_topk`` / ``smooth_kernel`` / ``velocity``。

    Raises:
        ValueError: ``mode`` 不是 ``none`` / ``only`` / ``fuse`` 时由
            :func:`data.mask_geometry.resolve_geometry_mode` 抛出（包括 YAML 把 ``off``
            解析成布尔值的情形）。

    Note:
        几何量由 mask 推出，所以返回值非 None 时 loader 会要求 ``use_mask=True``——
        这个校验在 ``USCAnnot16Dataset`` 构造期，不在这里重复。
    """
    cfg = (config.get("model") or {}).get("geometry")
    if resolve_geometry_mode(cfg) == "none":
        return None
    return cfg


def create_dataframe_annot_16(config: dict) -> pd.DataFrame:
    """
    Build a DataFrame for the USC-annot-16 dataset if it doesn't exist.
    """
    data_cfg = config["data"]

    root = Path(data_cfg["root"])
    metadata_path = Path(data_cfg["root"]) / "DataFrame-annot-16.csv"

    if metadata_path.exists():
        print(f"[DataFrame] Found existing CSV: {metadata_path}")
        df = pd.read_csv(metadata_path)
    else:
        print(f"[DataFrame] CSV not found, building: {metadata_path}")

        df = build_dataframe_annot_16(
            output_csv_path=metadata_path,

            # there are kwargs 
            root=root,
            phonemic_table_path=data_cfg["phonemic_table"],
            fps=data_cfg.get("fps", 15),
        )

        print(f"[DataFrame] Saved new CSV to: {metadata_path}")

    return df


def create_dataframe(config):
    dataset_name = config["data"]["dataset"]

    if dataset_name == "USC-annot-16":
        df = create_dataframe_annot_16(config)

    elif dataset_name == "USC-TIMIT":
        raise NotImplementedError("USC-TIMIT dataset loading not implemented yet.")

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return df

def _add_task_type(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize task names by stripping a trailing repetition index,
    e.g. 'topic1'/'topic2' -> 'topic', 'vcv1'/'vcv3' -> 'vcv'."""
    df = df.copy()
    df["task_type"] = df["task"].str.replace(r"\d+$", "", regex=True)
    return df

DEFAULT_UNSEEN_SPEAKERS = ["sub023", "sub028", "sub043", "sub061"]
DEFAULT_UNSEEN_TASK_TYPES = ["topic"]

def make_train_test_split(config: dict):
    """
    Grouped by speaker x task：

    """

    df = create_dataframe(config)
    data_cfg = config["data"]

    df = _add_task_type(df)

    unseen_speakers = data_cfg.get("unseen_speakers", DEFAULT_UNSEEN_SPEAKERS)
    unseen_task_types = data_cfg.get("unseen_task_types", DEFAULT_UNSEEN_TASK_TYPES)

    is_unseen_spk = df["subject"].isin(unseen_speakers)
    is_unseen_tsk = df["task_type"].isin(unseen_task_types)

    train_val_df = df[~is_unseen_spk & ~is_unseen_tsk].reset_index(drop=True)

    test_sets = {
        "unseen_speaker": df[is_unseen_spk & ~is_unseen_tsk].reset_index(drop=True),
        "unseen_task":    df[~is_unseen_spk & is_unseen_tsk].reset_index(drop=True),
        "unseen_both":    df[is_unseen_spk & is_unseen_tsk].reset_index(drop=True),
    }

    for name, tdf in test_sets.items():
        if len(tdf) == 0:
            raise RuntimeError(
                f"Speaker-task split produced an empty test set: '{name}'. "
                f"Check unseen_speakers={unseen_speakers} / "
                f"unseen_task_types={unseen_task_types} against the dataset's "
                f"subject x task_type coverage."
            )

    return train_val_df, test_sets

def create_dataloader(
    dataframe,
    config: dict,
    train=True,
    use_mask: bool | None = None,
):
    """按配置构建 USC-annot-16 的 DataLoader。

    Args:
        dataframe: 该划分的帧级 DataFrame（训练折 / 验证折 / 测试集）。
        config: 完整配置；窗长、采样率、fps 取自 ``data``，batch_size / num_workers /
            data_augment / drop_last 取自 ``train``，图像尺寸取自 ``model.image_encoder``。
        train: True 构建训练集（打乱 + 应用 data_augment），False 构建验证/测试集。
        use_mask: 显式覆盖本 loader 是否读器官 mask；``None`` 时按 ``train`` 取
            ``data.train_mask``（True）或 ``data.eval_mask``（False）。训练脚本若要
            让验证集也带 GT mask（例如算分割 Dice），必须显式传 ``data.train_mask``，
            因为验证 loader 的 ``train=False`` 会默认跟 ``eval_mask`` 走。

    Returns:
        ``torch.utils.data.DataLoader``，逐 batch 产出 ``image`` / ``audio`` / ``labels``。

    Note:
        ``train.data_augment`` 同时兼容旧的布尔写法（True 等价于开 RandomAffine 加时间平移）
        与新的字典写法；``drop_last`` 仅在 train 上生效，供需要 batch 内负样本的对比学习使用。
        是否读 mask 由 :func:`resolve_use_mask` 决定（旧键 ``data.use_mask`` 走兼容分支），
        开关只看阶段、不看两者的 OR——详见该函数的 Note。
        ``model.geometry.mode != "none"`` 时 batch 会多一个 ``geometry`` 键（``[B, T, 48]``），
        由 :func:`resolve_geometry_cfg` 判定；其余情况 batch 键集合不变。
    """
    cfg_data = config["data"]
    cfg_img = config["model"]["image_encoder"]
    cfg_train = config["train"]
    untrained_subjects = cfg_data.get("untrained_subjects", None)
    untrained_tasks = cfg_data.get("untrained_tasks", None)
    image_size = cfg_img.get("img_size", 128)
    target_sample_rate = cfg_data.get("audio_sample_rate", 16000)
    batch_size = cfg_train.get("batch_size", 16)
    num_workers = cfg_train.get("num_workers", 4)
    fps = cfg_data.get("fps", 15)
    window_frames = _get_window_frames(cfg_data)
    aug_raw = cfg_train.get("data_augment", False)

    # mask 输入：默认按阶段解析（train → data.train_mask，val/test → data.eval_mask）；
    # 显式传入时优先，只有「验证集也要 GT mask」的训练脚本会用到
    if use_mask is None:
        use_mask = resolve_use_mask(cfg_data, "train" if train else "eval")
    use_mask = bool(use_mask)

    # Normalize data_augment: accept bool (backward compat) or dict (new format)
    if isinstance(aug_raw, bool):
        aug_cfg = {
            "Random_Affine": aug_raw,
            "random_time_shift": 1 if aug_raw else 0,
            "VTLP": False,
            "pitch_shift": False,
        }
    else:
        aug_cfg = aug_raw

    if cfg_data["dataset"] == "USC-annot-16":
        dataset = USCAnnot16Dataset(
        dataframe,
        untrained_subjects=untrained_subjects,
        untrained_tasks=untrained_tasks,
        image_size=image_size,
        target_sample_rate=target_sample_rate,
        fps=fps,
        window_frames=window_frames,
        label_columns=None,
        cache_audio=True,
        train=train,
        data_augment=aug_cfg,
        # mask 输入（oracle / img_organ）：默认关闭，关闭时数据集行为与旧版逐字节一致
        use_mask=use_mask,
        mask_values=cfg_data.get("mask_values"),
        # 几何特征（model.geometry.mode != "none"）：多返回一个 "geometry" 键
        geometry_cfg=resolve_geometry_cfg(config),
        )
    

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        # 对比损失（InfoNCE）的负样本全部来自 batch 内，只对训练集开放丢弃最后一个不满批，
        # 默认 False 以保持既有三个 pipeline 的 batch 组成不变
        drop_last=bool(cfg_train.get("drop_last", False)) if train else False,
    )

    return loader

    # elif cfg_data["dataset"] == "USC-TIMIT":


# ---------------------------------------------------------------------------
# USC-TIMIT（跨域评估专用）
# ---------------------------------------------------------------------------
# 下面两个函数只服务评估链路：USC-TIMIT 永不进入 train/val，因此这里没有 train 分支、
# 没有数据增强、也没有缓存 CSV 的逻辑（见 data/timit_prepare.py 的模块说明）。

#: 未显式给出 root 时使用的 USC-TIMIT 目录（相对仓库根，与其它 data 路径同风格）
DEFAULT_TIMIT_ROOT = "data/USC-TIMIT"


def make_timit_test_set(
    root=None,
    config: dict | None = None,
    subjects: list[str] | None = None,
) -> pd.DataFrame:
    """构建 USC-TIMIT 测试集 DataFrame。

    Args:
        root: USC-TIMIT 根目录；None 时取 ``config["data"]["timit_root"]``，
            再退回 :data:`DEFAULT_TIMIT_ROOT`。
        config: 完整配置，只读取 ``data`` 块里的 ``timit_root`` / ``timit_drop_unlabeled`` /
            ``fps``；None 表示全部用默认值。
        subjects: 只评估这些被试目录（例如 ``["f1"]``）；None 表示 ``labels/`` 下全部。

    Returns:
        帧级 DataFrame，列与 :func:`data.timit_prepare.build_timit_dataframe` 一致。

    Raises:
        RuntimeError: 没有任何可评估帧时抛出。
        ValueError: 被试目录不存在 / 标签 CSV 缺列 / 图像文件名无法解析帧号。

    Note:
        与 USC-annot-16 的 ``create_dataframe_annot_16`` 不同，这里不做 CSV 缓存：
        TIMIT 的元数据来自逐句标签 CSV，一次目录扫描即可重建，没有缓存过期问题。
    """
    data_cfg = (config or {}).get("data", {})
    timit_root = Path(root) if root is not None else Path(
        data_cfg.get("timit_root", DEFAULT_TIMIT_ROOT)
    )

    return build_timit_dataframe(
        timit_root,
        subjects=subjects,
        drop_unlabeled=bool(data_cfg.get("timit_drop_unlabeled", True)),
        fps=data_cfg.get("fps", 15),
    )


def create_timit_dataloader(dataframe, config: dict) -> DataLoader:
    """按配置构建 USC-TIMIT 的评估 DataLoader（永远 shuffle=False、drop_last=False）。

    Args:
        dataframe: :func:`make_timit_test_set` 产出的帧级表。
        config: checkpoint 内嵌的完整配置；窗长 / fps / 采样率取自 ``data``，
            图像边长取自 ``model.image_encoder``，``batch_size`` / ``num_workers`` 取自
            ``train``——与训练时完全同源，因此 TIMIT 上的切窗口径与 USC-16 一致。

    Returns:
        ``torch.utils.data.DataLoader``，逐 batch 产出 ``image`` / ``audio`` / ``labels``，
        结构与 ``create_dataloader(..., train=False)`` 相同。

    Note:
        音频缓存按句做 LRU（``data.timit_audio_cache_size``，默认 8 句）：TIMIT 全量 wav
        解码后约 1GB，永久缓存会在每个 worker 里各占一份。
        是否读 mask 固定按评估阶段解析（``data.eval_mask``）：TIMIT 只出现在评估链路，
        因此不需要覆盖参数；oracle 流水线的历史 ckpt 靠 ``data.use_mask`` 兼容成 true。
        ``model.geometry.mode != "none"`` 时 batch 多一个 ``geometry`` 键，与训练侧同源。
    """
    cfg_data = config["data"]
    cfg_img = config["model"]["image_encoder"]
    cfg_train = config["train"]

    dataset = USCTIMITDataset(
        dataframe,
        image_size=cfg_img.get("img_size", 128),
        target_sample_rate=cfg_data.get("audio_sample_rate", 16000),
        fps=cfg_data.get("fps", 15),
        window_frames=_get_window_frames(cfg_data),
        label_columns=None,
        cache_audio=True,
        audio_cache_size=cfg_data.get("timit_audio_cache_size", 8),
        # 评估时从 ckpt 内嵌 config 按评估阶段解析（data.eval_mask，旧键走兼容分支），
        # 因此 run_inference 不需要为 mask 单独选 loader；开启时 _audit_mask_coverage
        # 会在构造期拦截缺 mask 的被试。几何支线（mode != "none"）同样靠 ckpt 内嵌的
        # model.geometry 启用，取帧规则由 USCTIMITDataset 的类属性自动生效。
        use_mask=resolve_use_mask(cfg_data, "eval"),
        mask_values=cfg_data.get("mask_values"),
        geometry_cfg=resolve_geometry_cfg(config),
    )

    return DataLoader(
        dataset,
        batch_size=cfg_train.get("batch_size", 16),
        shuffle=False,
        num_workers=cfg_train.get("num_workers", 4),
        pin_memory=True,
        drop_last=False,
    )