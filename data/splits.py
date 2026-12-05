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
# 模态按需加载：data.modalities
# ---------------------------------------------------------------------------
# 三个阶段各自声明要加载的模态（image / audio / mask），loader 只为请求的模态付 I/O：
# 图像族不解码音频、音频族不读 PNG、推理端不多读 GT mask。未请求的模态不会出现在
# batch 里，误访问即 KeyError。历史 config 只写 data.train_mask / data.eval_mask
# （或更早的 data.use_mask）时按旧语义还原，见 _resolve_legacy_modalities。

#: data.modalities 允许的阶段键；val / eval 缺省继承 train
PHASES = ("train", "val", "eval")
#: 允许请求的模态；mask 是 image 的后 4 通道，不能脱离 image 单独请求
MODALITIES = ("image", "audio", "mask")
#: 配置键名
MODALITIES_KEY = "modalities"

#: 整句帧缓存目录（阶段 B）：null / 缺省 = 走原始 PNG + wav 路径
FRAME_CACHE_KEY = "frame_cache"
#: USC-TIMIT 专用帧缓存目录；只有 ``--eval-sets timit`` 会读它
TIMIT_FRAME_CACHE_KEY = "timit_frame_cache"

# 已废弃的 mask 开关键：只出现在历史 YAML 与历史 checkpoint 的内嵌 config 里
#: 训练与验证阶段读的键（历史语义）
MASK_FLAG_TRAIN = "train_mask"
#: 评估阶段读的键（历史语义）
MASK_FLAG_EVAL = "eval_mask"
#: 更早的旧键：曾同时控制训练与评估
MASK_FLAG_LEGACY = "use_mask"


def resolve_frame_cache(cfg_data: dict, key: str = FRAME_CACHE_KEY):
    """读取帧缓存目录配置（未配置时返回 None = 走 PNG 路径）。

    Args:
        cfg_data: 完整配置的 ``data`` 块（YAML 或 ckpt 内嵌的历史 config）。
        key: 要读的键，``frame_cache`` 或 ``timit_frame_cache``。

    Returns:
        缓存目录字符串；``None`` 表示不启用缓存。

    Raises:
        ValueError: 值既不是路径也不是表示“关闭”的空值（写成了数字 / 列表等）时抛出。

    Note:
        空值兼容 ``null`` / ``False`` / ``""`` 三种写法：YAML 里 ``off`` 会被解析成布尔
        ``False``（与 ``data.geometry.mode`` 同一个坑），这里直接当作关闭而不是报错。
        目录**存不存在**不在这里判：那一步由
        :meth:`data.frame_cache.FrameCache.open` 在数据集构造时做，报错信息里带重建命令。
    """
    value = cfg_data.get(key)
    if value is None or value is False or value == "":
        return None
    if not isinstance(value, (str, Path)):
        raise ValueError(
            f"data.{key} 必须是缓存目录字符串（或 null 表示关闭），实际得到: {value!r}"
        )
    return str(value)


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

        本函数只为兼容历史 config 保留，新代码请用 :func:`resolve_modalities`。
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


def resolve_modalities(cfg_data: dict, phase: str = "train") -> frozenset[str]:
    """返回某阶段真正要加载的模态集合。

    Args:
        cfg_data: 完整配置的 ``data`` 块；可以是 YAML，也可以是 checkpoint 内嵌的历史
            config（后者只有 ``train_mask`` / ``eval_mask`` 或 ``use_mask``）。
        phase: ``"train"`` / ``"val"`` / ``"eval"``；后两者缺省继承 ``train``。

    Returns:
        ``frozenset``，元素取自 :data:`MODALITIES`。

    Raises:
        ValueError: phase 非法、``data.modalities`` 结构或取值写错、请求了 ``mask``
            但缺 ``image`` 或 ``data.mask_values`` 时抛出。

    Warns:
        FutureWarning: 只有已废弃的 mask 开关键时告警（每进程一次）。

    Note:
        几何量（``model.geometry.mode != "none"``）要求三阶段都含 ``mask``，这条校验在
        :func:`resolve_geometry_cfg` 里做——本函数只拿得到 ``data`` 块。
    """
    if phase not in PHASES:
        raise ValueError(f"phase 只能是 {list(PHASES)}，实际得到: {phase!r}")

    block = cfg_data.get(MODALITIES_KEY)
    modalities = (
        _resolve_modalities_block(block, phase)
        if block is not None
        else _resolve_legacy_modalities(cfg_data, phase)
    )
    _validate_modalities(modalities, cfg_data, phase)
    return modalities


def _resolve_modalities_block(block, phase: str) -> frozenset[str]:
    """从 ``data.modalities`` 块取某阶段的模态集合。

    Args:
        block: ``data.modalities`` 的原文（未校验的 YAML 值）。
        phase: 目标阶段。

    Returns:
        该阶段的模态集合；``val`` / ``eval`` 缺失时继承 ``train``。

    Raises:
        ValueError: 不是映射、出现未知阶段键、缺 ``train``，或某阶段取值非法。
    """
    if not isinstance(block, dict):
        raise ValueError(
            f"data.{MODALITIES_KEY} 必须是 {{train/val/eval: [模态...]}} 的映射，"
            f"实际得到: {block!r}"
        )
    unknown = [str(key) for key in block if key not in PHASES]
    if unknown:
        raise ValueError(
            f"data.{MODALITIES_KEY} 出现未知阶段键 {unknown}，只允许 {list(PHASES)}"
        )
    if phase not in block:
        # 单一缺省规则：没写就继承 train。train 自己缺失直接报错，避免整块写错仍静默通过
        if phase == "train":
            raise ValueError(
                f"data.{MODALITIES_KEY} 必须显式给出 train，例如 train: [image]"
            )
        return _parse_modality_list(block["train"], f"data.{MODALITIES_KEY}.train")
    return _parse_modality_list(block[phase], f"data.{MODALITIES_KEY}.{phase}")


def _parse_modality_list(value, where: str) -> frozenset[str]:
    """把配置里的模态名列表规范化成集合。

    Args:
        value: 配置原文；必须是 list/tuple，例如 ``[image, audio]``。
        where: 出错信息里的位置描述，如 ``data.modalities.train``。

    Returns:
        模态名集合。

    Raises:
        ValueError: 不是列表、为空、含未知模态名，或含 ``mask`` 却缺 ``image``。
    """
    # 字符串会按字符迭代成单字母集合，必须单独拦下
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{where} 必须是模态名列表（如 [image, audio]），实际得到: {value!r}"
        )
    if not value:
        raise ValueError(f"{where} 不能是空列表；不需要任何模态请删掉该阶段键")
    unknown = [token for token in value if token not in MODALITIES]
    if unknown:
        raise ValueError(
            f"{where} 含未知模态名 {unknown}，只允许 {list(MODALITIES)}"
        )
    modalities = frozenset(value)
    if "mask" in modalities and "image" not in modalities:
        # mask 拼在 image 通道后面，没有 image 就没有载体
        raise ValueError(f"{where} 含 mask 但缺 image：mask 是 image 的后 4 通道，必须一起请求")
    return modalities


def _validate_modalities(modalities, cfg_data: dict, phase: str) -> None:
    """模态集合对 ``data`` 块的连带要求（早于建 loader 报错）。

    Args:
        modalities: :func:`_parse_modality_list` 的产物。
        cfg_data: 完整配置的 ``data`` 块。
        phase: 阶段名，只用于错误信息。

    Raises:
        ValueError: 请求了 ``mask`` 但 ``data.mask_values`` 不是 4 个灰度值。
    """
    if "mask" not in modalities:
        return
    mask_values = cfg_data.get("mask_values")
    if not mask_values or len(mask_values) != 4:
        raise ValueError(
            f"data.{MODALITIES_KEY}.{phase} 请求了 mask，但 data.mask_values 须为 4 个器官"
            f"灰度值，实际得到: {mask_values!r}"
        )


def _resolve_legacy_modalities(cfg_data: dict, phase: str) -> frozenset[str]:
    """按已废弃的 mask 开关键还原模态集合（历史 config / 历史 ckpt 用）。

    Args:
        cfg_data: 完整配置的 ``data`` 块。
        phase: 目标阶段。

    Returns:
        旧语义下的集合：``{image, audio}``，需要 mask 时再加 ``mask``。

    Warns:
        FutureWarning: 出现 ``train_mask`` / ``eval_mask`` 时告警迁移；``use_mask`` 的
            告警由 :func:`resolve_mask_flags` 负责，这里不重复。

    Note:
        旧配置没有 ``val`` 概念：验证 loader 历史上要么跟 ``eval_mask``，要么（img_organ）
        被显式覆盖成 ``train_mask``。这里统一按 ``train_mask`` 还原——与 img_organ 的实际
        行为一致，对其余流水线（``train_mask`` 全为 false）两种解析等价。
    """
    if MASK_FLAG_TRAIN in cfg_data or MASK_FLAG_EVAL in cfg_data:
        warnings.warn(
            f"data.{MASK_FLAG_TRAIN} / data.{MASK_FLAG_EVAL} 已废弃：请改用 "
            f"data.{MODALITIES_KEY} 按 train/val/eval 声明模态；当前按历史语义还原",
            FutureWarning,
            stacklevel=3,
        )
    train_mask, eval_mask = resolve_mask_flags(cfg_data)
    mask_on = train_mask if phase in ("train", "val") else eval_mask
    return frozenset({"image", "audio"} | ({"mask"} if mask_on else set()))


def check_pipeline_modalities(
    config: dict, required: dict[str, set[str]], script: str
) -> None:
    """启动期自检：所需模态必须在配置里；多余模态只告警。

    Args:
        config: 完整配置。
        required: ``{phase: {模态...}}``，只写该流水线真正访问的键；顺序即检查顺序。
        script: 脚本名，仅用于错误信息（让日志一眼看出是哪个入口配错了）。

    Raises:
        ValueError: 任一阶段缺少所需模态，或 ``required`` 里的阶段名非法。

    Warns:
        UserWarning: 某阶段声明了用不到的多余模态（例如 ``add_mask: false`` +
            ``model.geometry.mode: none`` 时仍然读了 ``mask``）。多余模态**不报错**：
            它们只是白花 I/O，不影响结果；这种情况下本 run 实际退化成音频/图像基线。
    """
    for phase, need in required.items():
        if phase not in PHASES:
            raise ValueError(
                f"{script} 的 required 声明含未知阶段 {phase!r}，只允许 {list(PHASES)}"
            )
        got = resolve_modalities(config["data"], phase)
        missing = frozenset(need) - got
        if missing:
            raise ValueError(
                f"{script} 在 {phase} 阶段需要模态 {sorted(missing)}，但 data.{MODALITIES_KEY} "
                f"只给了 {sorted(got)}；请补齐，例如 {phase}: "
                f"[{', '.join(sorted(got | frozenset(need)))}]"
            )
        extra = got - frozenset(need)
        if extra:
            warnings.warn(
                f"{script} 在 {phase} 阶段读了用不到的模态 {sorted(extra)}"
                f"（data.{MODALITIES_KEY} 给的是 {sorted(got)}，本 run 只需要 {sorted(need)}）："
                "不影响结果，但会白花 I/O；如果本意是用它，请检查 data.add_mask / "
                "model.geometry.mode",
                UserWarning,
                stacklevel=3,
            )


#: ``data`` 块里声明“是否把 mask 拼成像素通道”的键（真值 = 加入，假 = 不使用 mask）
ADD_MASK_KEY = "add_mask"


def resolve_add_mask(config: dict) -> bool:
    """解析 ``data.add_mask``：是否把 mask 拼成图像后面的像素通道。

    Args:
        config: 完整配置（只读 ``data``）。

    Returns:
        ``True``：通道数 = ``len(data.mask_values)``（4），模型建 ``mask_conv``。
        ``False``：不用 mask 做像素输入（只给 3 通道图像），但**不影响模态加载**——
        ``modalities`` 里有 ``mask`` 时依然读（几何量的原料）。
        缺省值：``modalities`` 任一阶段含 ``mask`` 则为 ``True``（兼容旧 config）。

    Raises:
        ValueError: 取值不是布尔值。

    Note:
        与模态是正交的两件事：``modalities`` 决定**读什么**，``add_mask`` 只决定**拼不拼
        通道**。所以 ``add_mask: false`` + ``modalities`` 含 ``mask`` 是合法的（典型组合是
        图像 + 几何量），而 ``add_mask: false`` + ``geometry.mode: none`` 时 mask 确实读了没人
        用——那属于“多余模态”，只告警不报错（见 :func:`check_pipeline_modalities`）。
    """
    raw = ((config or {}).get("data", {})).get(ADD_MASK_KEY, None)
    if raw is None:
        # 旧 config / 旧 ckpt 没有这个键：模态里要 mask 就沿用旧行为（拼通道）
        cfg_data = (config or {}).get("data", {})
        return any("mask" in resolve_modalities(cfg_data, phase) for phase in PHASES)
    if not isinstance(raw, bool):
        raise ValueError(
            f"data.{ADD_MASK_KEY} 必须是布尔值（YAML 的 true / false），"
            f"实际得到 {raw!r}（{type(raw).__name__}）"
        )
    return raw


def resolve_mask_model_channels(config: dict) -> int:
    """模型输入里 mask 占几个通道（训练与推理共用同一入口）。

    Args:
        config: 完整配置；读 ``data.add_mask`` 与 ``data.mask_values``。

    Returns:
        ``data.add_mask: false`` 时为 ``0``（模型只吃 3 通道图像，也不建 ``mask_conv``）；
        否则为 ``len(data.mask_values)``（4）。

    Note:
        通道数**完全派生**，config 里不需要（也不读）``model.image_encoder.mask_channels``：
        写在那里的旧值对通道数没有任何作用，旧 checkpoint 因为旧 config 的 ``add_mask``
        缺省为 ``True`` 仍能派生回 4，严格加载照旧通过。
    """
    if not resolve_add_mask(config):
        return 0
    mask_values = (config.get("data") or {}).get("mask_values") or []
    return int(len(mask_values)) if mask_values else 4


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
            解析成布尔值的情形）；或三阶段里有任一阶段没请求 ``mask`` 时抛出。

    Note:
        几何量由 mask 推出，所以这里要求 ``data.modalities`` 的**三阶段**都含 ``mask``：
        评估阶段缺 mask 就取不到几何量，模型会在 forward 里缺键报错，早失败更清楚。
        ``USCAnnot16Dataset`` 构造期仍保留一条 ``geometry_cfg ⇒ use_mask`` 的兜底校验。
    """
    cfg = (config.get("model") or {}).get("geometry")
    mode = resolve_geometry_mode(cfg)
    if mode == "none":
        return None

    for phase in PHASES:
        if "mask" not in resolve_modalities(config["data"], phase):
            raise ValueError(
                f"model.geometry.mode={mode!r} 需要三阶段都读 mask，但 "
                f"data.{MODALITIES_KEY}.{phase} 不含 mask"
            )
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
    phase: str | None = None,
    modalities=None,
):
    """按配置构建 USC-annot-16 的 DataLoader。

    Args:
        dataframe: 该划分的帧级 DataFrame（训练折 / 验证折 / 测试集）。
        config: 完整配置；窗长、采样率、fps / 模态取自 ``data``，batch_size /
            num_workers / data_augment / drop_last 取自 ``train``，图像尺寸取自
            ``model.image_encoder``。
        train: True 构建训练集（打乱 + 应用 data_augment），False 构建验证/测试集。
        phase: ``"train"`` / ``"val"`` / ``"eval"``，决定读哪一块 ``data.modalities``；
            ``None`` 时按 ``"train" if train else "eval"``（历史行为）。
        modalities: 显式覆盖模态集合（如 ``{"image", "audio"}``）；用于校验，丢错即
            ``ValueError``。仅诊断类 loader 需要（distill 的教师一致率），其余走配置。

    Returns:
        ``torch.utils.data.DataLoader``，逐 batch 产出 ``labels`` 与请求的
        ``image`` / ``audio``（``geometry`` 在几何支线开启时也存在）；未请求的模态
        不会出现在 batch 里。

    Raises:
        ValueError: ``phase`` 非法、``phase`` 与 ``train`` 矛盾，或模态解析失败。

    Note:
        ``train.data_augment`` 同时兼容旧的布尔写法（True 等价于开 RandomAffine 加时间平移）
        与新的字典写法；``drop_last`` 仅在 train 上生效，供需要 batch 内负样本的对比学习使用。
        ``model.geometry.mode != "none"`` 时 batch 会多一个 ``geometry`` 键（``[B, T, 48]``），
        由 :func:`resolve_geometry_cfg` 判定。
        ``data.frame_cache`` 非空时数据集改从整句帧缓存切片（输出与 PNG 路径逐位相同），
        缓存目录不存在 / 参数对不上会在构造数据集时直接报错，不静默回退。
    """
    # 阶段缺省与一致性：train=True 配 phase="val" 一律视为写错
    if phase is None:
        phase = "train" if train else "eval"
    if phase not in PHASES:
        raise ValueError(f"phase 只能是 {list(PHASES)}，实际得到: {phase!r}")
    if (phase == "train") != bool(train):
        raise ValueError(
            f"train={train} 与 phase={phase!r} 矛盾：只有训练 loader 能用 phase=\"train\""
        )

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

    # 模态：覆盖值也要走同一套校验，避免绕过 mask ⇒ image / mask_values 的约束
    if modalities is None:
        mods = resolve_modalities(cfg_data, phase)
    else:
        mods = _parse_modality_list(list(modalities), "create_dataloader 的 modalities 参数")
        _validate_modalities(mods, cfg_data, phase)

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
        # 模态按需加载：未请求的键不会出现在 batch 里
        modalities=mods,
        mask_values=cfg_data.get("mask_values"),
        add_mask=resolve_add_mask(config),
        geometry_cfg=resolve_geometry_cfg(config),
        frame_cache=resolve_frame_cache(cfg_data),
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
        ``torch.utils.data.DataLoader``，逐 batch 产出 ``labels`` 与 ``data.modalities.eval``
        请求的 ``image`` / ``audio``，结构与 ``create_dataloader(..., phase="eval")`` 相同。

    Note:
        音频缓存按句做 LRU（``data.timit_audio_cache_size``，默认 8 句）：TIMIT 全量 wav
        解码后约 1GB，永久缓存会在每个 worker 里各占一份；eval 不请求 audio 时这条
        路径完全不会启用（图像族评估不再付波形解码代价）。
        模态固定按评估阶段解析（``data.modalities.eval``）：TIMIT 只出现在评估链路，
        因此不需要覆盖参数；历史 ckpt 靠旧键兼容映射。
        ``model.geometry.mode != "none"`` 时 batch 多一个 ``geometry`` 键，与训练侧同源。
        ``data.timit_frame_cache`` 非空时取帧与音频都走帧缓存（与 ``data.frame_cache``
        分开配，因为跨域评估通常只用本项目自己的缓存而训练集用另一份）。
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
        # 模态按评估阶段解析；请求 mask 时 _audit_mask_coverage 会在构造期拦截缺 mask
        # 的被试。几何支线（mode != "none"）同样靠 ckpt 内嵌的 model.geometry 启用。
        modalities=resolve_modalities(cfg_data, "eval"),
        mask_values=cfg_data.get("mask_values"),
        add_mask=resolve_add_mask(config),
        geometry_cfg=resolve_geometry_cfg(config),
        frame_cache=resolve_frame_cache(cfg_data, TIMIT_FRAME_CACHE_KEY),
    )

    return DataLoader(
        dataset,
        batch_size=cfg_train.get("batch_size", 16),
        shuffle=False,
        num_workers=cfg_train.get("num_workers", 4),
        pin_memory=True,
        drop_last=False,
    )