from __future__ import annotations

import copy
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.contrastive_model import AudioVisionContrastiveModel
from src.models.audio_only_model import AudioMultiHeadClassifier
from src.models.img_geo_model import (
    GEO_MODES,
    GeometryOnlyClassifier,
    resolve_geometry_config,
)
from src.models.img_mask_model import ImageMaskMultiheadClassifier
from src.models.img_only_model import ImageMultiheadClassifier
from src.models.img_organ_model import (
    DEFAULT_ORGAN_EPS,
    NUM_ORGANS,
    ImageOrganMultiheadClassifier,
    resolve_organ_fusion_cfg,
)
from src.models.multiscale import resolve_ms_config
from src.models.multimodal_fusion import AudioVisionFusionModel
from data.splits import (
    make_train_test_split,
    create_dataloader,
    create_timit_dataloader,
    make_timit_test_set,
    resolve_add_mask,
    resolve_mask_model_channels,
    resolve_modalities,
)
from data.mask_geometry import resolve_geometry_mode


NUM_CLASSES: dict[str, int] = {
    "": 18,
    "manner": 6,
    "place": 7,
    "voicing": 2,
    "vowel_backness": 3,
}

TASKS: tuple[str, ...] = ("manner", "place", "voicing", "vowel_backness")

# Maps experiment_name values → model family tag
_EXPERIMENT_TO_FAMILY: dict[str, str] = {
    "contrast_contrastive":               "contrastive",
    "contrast_post_temporal":             "contrastive",
    "contrast_pre_temporal":              "contrastive",
    "wav2vec2-base-960h_baseline":        "audio",
    "wav2vec2-xlsr-53-espeak-cv-ft_baseline": "audio",
    "hubert_baseline":                    "audio",   # same forward interface
    "wav_baseline":                       "audio",
    "img_baseline":                       "image",
    "img_ResNet18":                       "image",
    "img_ResNet50":                       "image",
    "img_ViT":                            "image",
    # oracle 上界实验：结构与 image 同构但多一路 mask 输入，必须单独建模型
    "img_mask_oracle_ResNet50":           "image_mask",
    # E2：同样的 mask 模型 + 零初始化的几何支线（仍属 image_mask 族）
    "img_mask_geo_fuse":                  "image_mask",
    # 纯几何量实验（输入是 [B,T,48]）：仍归 image_mask 族，模型类由 model.geometry.mode 决定
    "img_geo_only":                       "image_mask",
    # 训练期用 mask 做分割监督、推理只用图像（可部署）：器官 masked pooling
    "img_organ_ResNet50":                 "image_organ",
    # 教师模式：同一模型加上音频（+ 几何量）支线，推理也要音频/mask，不可部署
    "img_organ_audio_geo":                "image_organ",
    "img_organ_audio":                    "image_organ",
    "img_organ_geo":                      "image_organ",
    "multimodal_fusion_concat":           "multimodal_fusion",
    "multimodal_fusion_gated":            "multimodal_fusion",
    "multimodal_fusion_cross_attn":       "multimodal_fusion",
    "kd_img_ResNet50_logit":              "image",
    "kd_img_ResNet50_logit_feat":         "image",
}

# CLI ``--model`` 取值 → 内部模型族标签（``_build_model`` / ``_load_state`` /
# ``_forward`` 认的就是内部标签）。单独留一层映射是因为用户口中的「多模态」在内部叫
# ``multimodal_fusion``，而 ``contrast`` 对应 ``contrastive``。
MODEL_FAMILY_ALIASES: dict[str, str] = {
    "audio":    "audio",
    "image":    "image",
    "multi":    "multimodal_fusion",
    "contrast": "contrastive",
    "image_mask": "image_mask",
    "image_organ": "image_organ",
}

# 内部标签集合：``resolve_model_family_override`` 用它保证幂等（内部标签原样返回），
# 于是 ``--model`` 的取值与自动识别出的标签可以混用而不报错。
_MODEL_FAMILY_TAGS: frozenset[str] = frozenset(MODEL_FAMILY_ALIASES.values())


def resolve_model_family_override(value: str | None) -> str | None:
    """把 ``--model`` 的用户取值翻译成内部模型族标签。

    Args:
        value: CLI 上的模型族取值，``audio`` / ``image`` / ``multi`` / ``contrast``；
            也接受内部标签（``audio`` / ``image`` / ``multimodal_fusion`` /
            ``contrastive``）以便重复调用。``None`` 表示未指定。

    Returns:
        内部模型族标签；``value`` 为 ``None`` 时返回 ``None``，调用方据此退回自动识别。

    Raises:
        ValueError: ``value`` 既不是 CLI 取值也不是内部标签时抛出。拼错的模型名必须
            立刻报错，不能静默退回自动识别——那样会拿到一份「看起来正常」的错误结果。
    """
    if value is None:
        return None
    if value in _MODEL_FAMILY_TAGS:          # 已是内部标签，原样返回
        return value
    try:
        return MODEL_FAMILY_ALIASES[value]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model family {value!r}; expected one of "
            f"{sorted(MODEL_FAMILY_ALIASES)} or an internal tag {sorted(_MODEL_FAMILY_TAGS)}."
        ) from exc


# ---------------------------------------------------------------------------
# YAML / experiment-name discovery
# ---------------------------------------------------------------------------

def _find_yaml_in_dir(directory: Path) -> Path | None:
    """Return the first .yaml/.yml file found in *directory* (sorted)."""
    for ext in ("*.yaml", "*.yml"):
        matches = sorted(directory.glob(ext))
        if matches:
            return matches[0]
    return None


def _experiment_name_from_yaml(yaml_path: Path) -> str | None:
    """Load *yaml_path* and return the experiment_name value, if present."""
    try:
        import yaml
    except ImportError:
        return None
    try:
        with yaml_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return (
            cfg.get("experiment_name")
            or cfg.get("experiment", {}).get("name")
            or cfg.get("name")
        )
    except Exception:
        return None


def _experiment_name_from_folder(checkpoint_path: Path) -> str | None:
    """
    Heuristic: if the run folder name starts with a known experiment prefix
    (e.g. wav_baseline_20260627_081322), extract it.
    """
    _DATE_SUFFIX = re.compile(r"_\d{8}_\d{6}$")
    # Walk up: checkpoint_path → checkpoints/ → run_dir/
    for candidate_dir in [checkpoint_path.parent, checkpoint_path.parent.parent]:
        name = candidate_dir.name
        stripped = _DATE_SUFFIX.sub("", name)
        if stripped and stripped != name:
            return stripped   # e.g. "wav_baseline" or "contrast_contrastive"
    return None


def discover_experiment_name(checkpoint_path: Path) -> str | None:
    """
    Determine experiment_name for a checkpoint, trying (in order):
        1. checkpoint config dict  (ckpt["config"].experiment_name etc.)
        2. YAML file in the checkpoint's parent directories
        3. Run folder-name heuristic

    Returns None when all methods fail (caller falls back to default model).
    """
    return None   # placeholder; called AFTER config is loaded — see _resolve_model_family


def _resolve_model_family(
    config: dict,
    checkpoint_path: Path,
    override: str | None = None,
) -> str:
    """
    Return the model-family tag ("contrastive" | "audio" | "image" |
    "image_mask" | "image_organ" | "multimodal_fusion") for a checkpoint.

    Resolution order
    ────────────────
    0. ``override`` when given (``--model`` on the CLI) — beats everything below
    1. config["experiment_name"]  (or config["experiment"]["name"] / config["name"])
    2. YAML file found in checkpoint_dir or its parent
    3. Run-folder name heuristic (strips trailing _YYYYMMDD_HHMMSS)
    4. Default → "contrastive"

    Args:
        config: checkpoint 内嵌的 config 字典（``ckpt["config"]``）。
        checkpoint_path: checkpoint 路径；YAML / 目录名两级兜底都从它推导。
        override: CLI ``--model`` 指定的模型族，``None`` 表示走下面的启发式判断；
            取值见 :func:`resolve_model_family_override`（``multi`` 等别名会被翻译）。

    Returns:
        内部模型族标签，可直接交给 ``_build_model`` / ``_load_state`` / ``_forward``；
        自动识别全部失败时返回 ``"contrastive"``。

    Note:
        训练时 ``experiment_name`` 与实际网络结构可能不一致（例如拿图像实验的 config
        去载对比权重），所以显式 override 的优先级高于一切启发式信息。
    """
    # 0. 显式指定优先：跳过 config / YAML / 目录名三级推断
    if override is not None:
        return resolve_model_family_override(override)

    # 1. From checkpoint's embedded config
    experiment_name = (
        config.get("experiment_name")
        or config.get("experiment", {}).get("name")
        or config.get("name")
    )

    # 2. YAML search — look in checkpoint dir then its parent
    if not experiment_name:
        for search_dir in [checkpoint_path.parent, checkpoint_path.parent.parent]:
            yaml_path = _find_yaml_in_dir(search_dir)
            if yaml_path:
                experiment_name = _experiment_name_from_yaml(yaml_path)
                if experiment_name:
                    break

    # 3. Folder-name heuristic
    if not experiment_name:
        experiment_name = _experiment_name_from_folder(checkpoint_path)

    if experiment_name:
        family = _EXPERIMENT_TO_FAMILY.get(experiment_name)
        if family:
            return family
        # Soft match for partial names (e.g. "wav_baseline" → audio)
        lname = experiment_name.lower()
        # organ / mask / geo 必须先判：下面的 ("img", "resnet", ...) 会把含 img 的实验名判成
        # image，那样新 ckpt 会被当普通 image 模型建出来，直到 load_state_dict 才报错。
        # organ 比 mask 更特定（img_organ_maskpool 归 organ）；geo 也算 mask 族——几何量由
        # mask 推出，且模型类由 ckpt 里的 model.geometry.mode 决定，不需要另一族。
        if "organ" in lname:
            return "image_organ"
        if "mask" in lname or "geo" in lname:
            return "image_mask"
        if any(k in lname for k in ("img", "resnet", "vit", "distill", "kd")):
            return "image"
        if any(k in lname for k in ("fusion", "multimodal")):
            return "multimodal_fusion"
        if any(k in lname for k in ("wav2vec", "hubert", "wav_baseline")):
            return "audio"

    # 4. Default
    return "contrastive"


# ---------------------------------------------------------------------------
# Test-set helper
# ---------------------------------------------------------------------------
_SPEAKER_TASK_MODES = ("unseen_speaker", "unseen_task", "unseen_both")

#: 跨域（USC-TIMIT）测试集模式名；也是 ``evaluate.py`` 的子目录名与 meta 标记
TIMIT_MODE = "timit"


def _get_test_dataframe(
    config: dict[str, Any],
    mode: str,
    timit_root: str | Path | None = None,
    timit_subjects: list[str] | None = None,
) -> pd.DataFrame:
    """按测试集模式重建待推理的帧级 DataFrame。

    Args:
        config: checkpoint 内嵌的完整配置（取 ``data.fps`` 等字段）。
        mode: ``unseen_speaker`` / ``unseen_task`` / ``unseen_both`` / ``timit``。
        timit_root: USC-TIMIT 根目录；``mode == "timit"`` 时必填。这里刻意不回落到任何
            默认路径——静默用错目录会产出一份「看起来正常」的跨域指标。
        timit_subjects: 只评估这些被试目录；None 表示全部。仅 ``mode == "timit"`` 有效。

    Returns:
        帧级 DataFrame（列约定见 ``data/timit_prepare.py``）。

    Raises:
        ValueError: ``mode`` 未知，或 ``mode == "timit"`` 却没有给 ``timit_root``。
    """
    if mode in _SPEAKER_TASK_MODES:
        _, test_sets = make_train_test_split(config)
        return test_sets[mode]
    if mode == TIMIT_MODE:
        if timit_root is None:
            raise ValueError(
                "mode='timit' 需要显式提供 timit_root（USC-TIMIT 根目录）；"
                "不提供默认值以避免读到错误的数据目录。"
            )
        return make_timit_test_set(timit_root, config, subjects=timit_subjects)
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Active tasks
# ---------------------------------------------------------------------------

def _active_tasks(classification_task: str) -> tuple[str, ...]:
    """Single-task mode → 1 task; multi-task (empty string) → all 3."""
    if classification_task == "":
        return TASKS
    if classification_task not in TASKS:
        raise ValueError(
            f"Unknown classification_task: {classification_task!r}. "
            f"Expected one of {TASKS} or empty string for multi-task mode."
        )
    return (classification_task,)


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def _build_contrastive_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> AudioVisionContrastiveModel:
    """构建对比模型的推理副本：只含图像分支与分类头。

    对比模型把音频分支当训练期教师，权重里不带 ``audio_branch.*`` /
    ``contrast.*``（冻结教师不入档、投影头推理无用），因此这里以 ``inference_only=True``
    构建，推理既不需要音频 checkpoint，也不需要下载 wav2vec2。
    """
    return AudioVisionContrastiveModel(
        num_classes=NUM_CLASSES[classification_task],
        model_cfg=config.get("model", {}),
        classification_task=classification_task,
        inference_only=True,
    ).to(device)


def _build_audio_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> AudioMultiHeadClassifier:
    model_root = config.get("model", {})
    model_cfg = model_root.get("audio_backbone", {})
    encoder_cfg = model_root.get("audio_encoder", {})
    data_cfg = config.get("data", {})

    return AudioMultiHeadClassifier(
        num_classes=NUM_CLASSES[classification_task],
        model_name=model_cfg.get("model_name", "facebook/wav2vec2-base"),
        freeze_feature_extractor=model_cfg.get("freeze_feature_extractor", True),
        freeze_transformer_layers=model_cfg.get("freeze_transformer_layers", 0),
        attn_dim=model_cfg.get("attn_dim", 256),
        clf_hidden_dim=model_cfg.get("clf_hidden_dim", 256),
        dropout=model_cfg.get("dropout", 0.1),
        classification_task=classification_task,
        encoder_type=encoder_cfg.get("encoder_type", "attention"),
        conformer_layers=encoder_cfg.get("conformer_layers", 2),
        conformer_heads=encoder_cfg.get("conformer_heads", 8),
        conv_kernel_size=encoder_cfg.get("conv_kernel_size", 17),
        window_frames=data_cfg.get("window_frames", 1),
        fps=data_cfg.get("fps", 15),
        sample_rate=data_cfg.get("audio_sample_rate", 16000),
    ).to(device)

def _image_model_kwargs(
    config: dict[str, Any],
    classification_task: str,
) -> dict[str, Any]:
    """汇总 `ImageMultiheadClassifier` 系列模型共用的构造实参。

    Args:
        config: checkpoint 内嵌的配置，读 `model.image_encoder` / `model.classifier` /
            `model.image_temporal`。
        classification_task: "" 表示四头多任务，否则为单任务名。

    Returns:
        可直接展开成 `ImageMultiheadClassifier(**kwargs)` 的字典；缺失键回退到模型默认值。

    Note:
        图像 baseline 与 mask oracle 的差别只在后者多一个 `mask_channels`，其余超参必须逐项相同，
        否则两边指标不可比；共用本函数是让这一点写不进两个地方的唯一办法。

        多尺度相关三个键（`multi_scale` / `ms_layers` / `ms_fusion_dim`）由
        `multiscale.resolve_ms_config` 解析，与 `train_img_baseline.resolve_model_params`
        共用同一入口：开启时 `ms_layers` 是解析后的实际层号（`None` → 该系列默认值），
        因此重建出的模型与训练时同构，严格加载不会缺 `multiscale.*`。
        `ImageMultiheadClassifier` / `ImageMaskMultiheadClassifier` /
        `ImageOrganMultiheadClassifier` 都显式接收这三个键（只支持 ResNet 系列）；
        `GeometryOnlyClassifier` 对多尺度开关直接报错（它没有图像编码器）。
    """
    model_cfg = config.get("model", {})
    img_cfg = model_cfg.get("image_encoder", {})
    clf_cfg = model_cfg.get("classifier", {})
    temporal_cfg = model_cfg.get("image_temporal", {})
    ms_cfg = img_cfg.get("multi_scale") or {}

    model_name = img_cfg.get("model_name", "vit")

    return {
        "num_classes": NUM_CLASSES[classification_task],
        "img_size": img_cfg.get("img_size", 128),
        "patch_size": img_cfg.get("patch_size", 16),
        "hidden_size": img_cfg.get("hidden_size", 768),
        "mlp_dim": img_cfg.get("mlp_dim", 3072),
        "clf_hidden_dim": clf_cfg.get("clf_hidden_dim", 256),
        "num_layers": img_cfg.get("num_layers", 12),
        "num_heads": img_cfg.get("num_heads", 12),
        "dropout": img_cfg.get("dropout", 0.1),
        "classification_task": classification_task,
        "model_name": model_name,
        "pretrained": img_cfg.get("pretrained", True),
        "freeze_layers": int(img_cfg.get("freeze_layers", 0)),
        "temporal_type": temporal_cfg.get("temporal_type", "none"),
        "conformer_layers": temporal_cfg.get("conformer_layers", 2),
        "conformer_heads": temporal_cfg.get("conformer_heads", 8),
        "conv_kernel_size": temporal_cfg.get("conv_kernel_size", 5),
        # 多尺度旁路：与训练侧共用同一个解析入口，保证两边建出同构模型
        **resolve_ms_config(ms_cfg, model_name),
    }


def _build_image_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> ImageMultiheadClassifier:
    return ImageMultiheadClassifier(
            **_image_model_kwargs(config, classification_task),
    ).to(device)


def _build_image_mask_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> nn.Module:
    """构建 img_mask 族（含几何量模式）的推理副本。

    Args:
        config: checkpoint 内嵌配置；除图像族的键外还读
            `data.add_mask`（决定模型输入是 3 还是 3+len(mask_values) 通道）/ `img_size` 与
            `model.geometry`。
        classification_task: "" 表示四头多任务，否则为单任务名。
        device: 建好模型随手 `.to(device)`。

    Returns:
        按 ``model.geometry.mode`` 选类：

        * ``"none"``（E1）/ ``"fuse"``（E2）→ :class:`ImageMaskMultiheadClassifier`
          （``fuse`` 时它内部自带零初始化的几何支线）；
        * ``"only"``（G0）→ :class:`src.models.img_geo_model.GeometryOnlyClassifier`。

    Note:
        `mask_mode` / `geo_mode` 不在这里决定（默认 `gt`），由 :func:`run_inference` 在载入
        权重后设置，供诊断（置零 / 打乱）复用同一个 ckpt。
        两类模型的构造实参来自同一份 `_image_model_kwargs` + `mask_channels` + `geometry`，
        与训练侧 `resolve_mask_model_params` 同源；否则 ``velocity`` / ``data.add_mask``
        一改就会出现「训练 26 维、推理 48 维」或“通道数不符”这种直到 ``load_state_dict`` /
        ``forward`` 才暴露的错位。
    """
    kwargs = _image_model_kwargs(config, classification_task)
    kwargs["mask_channels"] = resolve_mask_model_channels(config)
    geometry_cfg = resolve_geometry_config((config.get("model") or {}).get("geometry"))
    kwargs["geometry"] = geometry_cfg
    if geometry_cfg["mode"] == "only":
        # G0：几何量 + 分类头；kwargs 里的图像专用键被 GeometryOnlyClassifier 的 **_ 吸收
        return GeometryOnlyClassifier(**kwargs).to(device)
    return ImageMaskMultiheadClassifier(**kwargs).to(device)


def _build_image_organ_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> ImageOrganMultiheadClassifier:
    """构建 img_organ（图像 + 预测软 mask，可选音频/几何支线）流水线的推理副本。

    Args:
        config: checkpoint 内嵌配置；除图像族的键外还读 ``model.organ.*``（``organ_pooling`` /
            ``detach_maps`` / ``eps`` / ``names``）、``model.organ_fusion``、
            ``model.audio_backbone`` / ``audio_encoder`` 与 ``model.geometry``。器官数固定为 4
            （``NUM_ORGANS``，与 ``data.mask_values`` 的长度一致；训练侧启动时已校验过）。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        device: 建好模型随手 ``.to(device)``。

    Returns:
        已移到目标设备的 :class:`ImageOrganMultiheadClassifier`；参数未载入，由
        :func:`_load_state` 严格加载。

    Note:
        多尺度三个键由 :func:`_image_model_kwargs` 与训练侧共用同一解析入口，器官/音频/几何
        的键则由本函数补齐，取值来源与 ``train_img_organ.resolve_organ_model_params`` 同源
        ——两边任一处不同构都只会在 ``load_state_dict`` 时才暴露。
        音频开关关闭时 ``audio=None``，模型因此不建任何音频参数（旧 ckpt 严格加载不受影响）。
    """
    kwargs = _image_model_kwargs(config, classification_task)
    model_cfg = config.get("model") or {}
    organ_cfg = model_cfg.get("organ") or {}
    fusion_cfg = resolve_organ_fusion_cfg(model_cfg.get("organ_fusion"))
    kwargs.update(
        {
            "organ_pooling": bool(organ_cfg.get("organ_pooling", True)),
            "detach_maps": bool(organ_cfg.get("detach_maps", False)),
            "organ_eps": float(organ_cfg.get("eps", DEFAULT_ORGAN_EPS)),
            "num_organs": NUM_ORGANS,
            "organ_names": organ_cfg.get("names") or None,
            "organ_fusion": fusion_cfg,
            "audio": (
                {
                    "backbone": model_cfg.get("audio_backbone") or {},
                    "encoder": model_cfg.get("audio_encoder") or {},
                }
                if fusion_cfg["enabled"]
                else None
            ),
            "geometry": resolve_geometry_config(model_cfg.get("geometry")),
        }
    )
    return ImageOrganMultiheadClassifier(**kwargs).to(device)


def _build_multimodal_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
) -> AudioVisionFusionModel:
    return AudioVisionFusionModel(
        num_classes=NUM_CLASSES[classification_task],
        model_cfg=config.get("model", {}),
        classification_task=classification_task,
    ).to(device)


def _build_model(
    config: dict[str, Any],
    classification_task: str,
    device: torch.device,
    model_family: str,
) -> nn.Module:
    """Dispatch to the appropriate model constructor."""
    if model_family == "contrastive":
        return _build_contrastive_model(config, classification_task, device)
    if model_family == "audio":
        return _build_audio_model(config, classification_task, device)
    if model_family == "image":
        return _build_image_model(config, classification_task, device)
    if model_family == "image_mask":
        return _build_image_mask_model(config, classification_task, device)
    if model_family == "image_organ":
        return _build_image_organ_model(config, classification_task, device)
    if model_family == "multimodal_fusion":
        return _build_multimodal_model(config, classification_task, device)
    raise ValueError(f"Unknown model_family: {model_family!r}")


def _load_state(model: nn.Module, state_dict: dict, model_family: str) -> None:
    """把 checkpoint 权重载入模型。

    Args:
        model: 已构建的模型实例。
        state_dict: ``ckpt["model_state_dict"]``。
        model_family: 模型族标签；``"contrastive"`` 走宽松加载，其余严格加载。

    Raises:
        RuntimeError: 模型需要的参数在 checkpoint 里找不到时抛出。

    Note:
        对比模型训练时含音频教师与投影头，推理副本不含它们，所以两侧键集合天然不同：
        多出来的键（``audio_branch.*`` / ``contrast.*``）丢弃并打印条数，缺少的键仍然报错
        ——缺键意味着模型结构或 image_encoder 配置与训练时不一致，静默忽略会得到随机权重。
    """
    if model_family != "contrastive":
        model.load_state_dict(state_dict)
        return

    model_keys = set(model.state_dict().keys())
    matched = {key: value for key, value in state_dict.items() if key in model_keys}

    missing = sorted(model_keys - set(matched))
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"contrastive checkpoint 缺少模型需要的 {len(missing)} 个参数，例如 {preview}。"
            "请确认 config 的 model.image_encoder / image_temporal 与训练时一致。"
        )

    extra = sorted(set(state_dict.keys()) - model_keys)
    if extra:
        print(
            f"[inference] 丢弃推理不需要的 {len(extra)} 个参数（如 {', '.join(extra[:3])}）"
        )

    model.load_state_dict(matched, strict=True)


#: 各族在评估期真正需要的模态；缺一个就建不了 loader / forward 会缺键。
#: ``image_mask`` 的 mask 需求是**动态**的（add_mask 或几何支线需要才读），
_FAMILY_REQUIRED_MODALITIES: dict[str, set[str]] = {
    "image": {"image"},
    "image_mask": {"image"},
    "image_organ": {"image"},
    "audio": {"audio"},
    "contrastive": {"image"},
    "multimodal_fusion": {"image", "audio"},
}


def _required_eval_modalities(config: dict, model_family: str) -> set[str] | None:
    """算某个模型族在评估期的**实际**必需模态集合。

    Args:
        config: checkpoint 内嵌配置。
        model_family: 模型族标签。

    Returns:
        必需模态集合；未知族返回 ``None``（放行）。

    Note:
        ``image_mask`` 族（E1 / G0 / E2 / 图像+几何量）是否要读 mask 取决于配置：
        ``add_mask`` 为真（拼通道）或 ``model.geometry.mode != "none"``（算几何量）才需要；
        两者都不成立时 mask 只是多余模态——退化为 img baseline，不报错（下层会告警）。
        ``image_organ`` 族的音频与 mask 同理是**动态**的：音频由 ``organ_fusion.enabled``
        决定，mask 只由几何支线引入（分割损失在评估阶段不参与，后 4 通道可缺）。
    """
    base = _FAMILY_REQUIRED_MODALITIES.get(model_family)
    if base is None:
        return None
    model_cfg = config.get("model") or {}
    if model_family == "image_organ":
        need = set(base)
        if resolve_organ_fusion_cfg(model_cfg.get("organ_fusion"))["enabled"]:
            need.add("audio")
        if resolve_geometry_mode(model_cfg.get("geometry")) != "none":
            need.add("mask")
        return need
    if model_family != "image_mask":
        return set(base)

    add_mask = resolve_add_mask(config)
    mode = resolve_geometry_mode(model_cfg.get("geometry"))
    need = {"image"}
    if add_mask or mode != "none":
        need.add("mask")
    return need


def _require_eval_modalities(config: dict, model_family: str, checkpoint_path) -> None:
    """校核评估期要加载的模态：必需的一个不能少，多出来的告警（不报错）。

    Args:
        config: checkpoint 内嵌配置。
        model_family: 模型族标签；未知族放行（由 ``_forward`` 兜底）。
        checkpoint_path: 仅用于错误信息，便于定位是哪个 ckpt / 配置对不上。

    Raises:
        ValueError: 该族需要的模态没在 ``data.modalities.eval`` 里。

    Note:
        必需模态表由 :func:`_required_eval_modalities` 按 ckpt 配置算（mask 只在真用得到时
        才必需）；多余模态只告警不裁剪——配置是唯一事实来源，静默裁剪会藏起配置错误。
        历史 checkpoint 只有 ``data.use_mask`` / ``data.eval_mask``，旧键兼容映射会还原。
    """
    need = _required_eval_modalities(config, model_family)
    if need is None:
        return

    got = resolve_modalities(config["data"], "eval")
    missing = frozenset(need) - got
    if missing:
        raise ValueError(
            f"{checkpoint_path} 属于 {model_family} 族，评估需要模态 {sorted(missing)}，"
            f"但 data.modalities.eval 只有 {sorted(got)}（dataloader 不会产出对应键）。"
            f"请把它加进 data.modalities.eval，例如 eval: "
            f"[{', '.join(sorted(got | frozenset(need)))}]"
        )

    extra = got - frozenset(need)
    if extra:
        print(
            f"[inference] data.modalities.eval 含模型用不到的 {sorted(extra)}："
            "评估会白读这些模态，建议从配置里去掉"
        )


# ---------------------------------------------------------------------------
# Logit extraction
# ---------------------------------------------------------------------------

def _extract_logits(
    model_output: Any,
    task: str,
    active_tasks: tuple[str, ...],
) -> torch.Tensor:
    """
    Pull logits for *task* out of a model output that may be:
        dict  {"manner": T, "place": T, ...}
        dict  {"logits": T or {...}}
        Tensor  (single-task)
        tuple/list containing any of the above
    """
    output = model_output

    if isinstance(output, (tuple, list)):
        dict_items   = [item for item in output if isinstance(item, dict)]
        tensor_items = [item for item in output if torch.is_tensor(item)]
        output = dict_items[-1] if dict_items else (tensor_items[-1] if tensor_items else output)

    if isinstance(output, dict):
        if task in output:
            return output[task]
        if "logits" in output:
            logits = output["logits"]
            if isinstance(logits, dict):
                return logits[task]
            if len(active_tasks) == 1:
                return logits
        raise KeyError(
            f"Cannot find logits for task {task!r} in model output keys: {list(output.keys())}"
        )

    if torch.is_tensor(output):
        if len(active_tasks) != 1:
            raise ValueError(
                "Multi-task inference expects model output to be a dict keyed by task names."
            )
        return output

    raise TypeError(f"Unsupported model output type: {type(output)!r}")


def _extract_labels(batch: dict[str, Any], task: str) -> torch.Tensor:
    """Return batch labels for *task*; handles dict or plain-tensor label formats."""
    labels = batch["labels"]
    if isinstance(labels, dict):
        return labels[task]
    return labels


# ---------------------------------------------------------------------------
# Model-family-aware forward pass
# ---------------------------------------------------------------------------

def _forward(
    model: nn.Module,
    batch: dict[str, Any],
    model_family: str,
    device: torch.device,
) -> Any:
    """Run one forward pass, routing inputs by model family."""
    if model_family == "contrastive":
        image = batch["image"].to(device)
        return model(image=image, audio=None)

    if model_family == "audio":
        audio = batch["audio"].to(device)
        attn_mask = batch.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        return model(audio=audio, attention_mask=attn_mask)

    if model_family in ("image", "image_mask", "image_organ"):
        # image_mask 族（含 G0 / E2）的 mask 已经在 image 张量里（数据层拼好的 [B,T,3+4,H,W]），
        # 因此与 image 族同一路调用；不能只传 3 通道灰度图，模型会因通道数不符而报错。
        # image_organ 族反过来：训练期可能给 7 通道，模型内部只取前 3 通道，评估期
        # data.modalities.eval 不含 mask 时给 3 通道，两种情况输出相同。
        # 可选模态按**模型能力**（是否真建了该支线）而不是 batch 是否带键决定：
        # image 族没有这些形参，把 geometry/audio 传进去只会得到一个语义模糊的 TypeError。
        # 反过来，「模型建了支线但 batch 缺键」不在这里拦——留给模型抛那一条指向
        # data.modalities 的报错，信息更准。
        image = batch["image"].to(device)
        kwargs = {}
        if getattr(model, "geometry", None) is not None and batch.get("geometry") is not None:
            kwargs["geometry"] = batch["geometry"].to(device)
        if getattr(model, "audio_branch", None) is not None and batch.get("audio") is not None:
            kwargs["audio"] = batch["audio"].to(device)
        return model(image=image, **kwargs)

    if model_family == "multimodal_fusion":
        image = batch["image"].to(device)
        audio = batch["audio"].to(device)
        attn_mask = batch.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        return model(image=image, audio=audio, attention_mask=attn_mask)

    raise ValueError(f"Unknown model_family: {model_family!r}")


# ---------------------------------------------------------------------------
# Fold checkpoint discovery
# ---------------------------------------------------------------------------

def discover_fold_checkpoints(checkpoint_dir: Path) -> dict[int, Path]:
    """Return {fold_id: checkpoint_path} for best_model_fold_*.pt files."""
    checkpoint_dir = Path(checkpoint_dir)
    pattern = re.compile(r"^best_model_fold_(\d+)\.pt$")

    discovered: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("best_model_fold_*.pt"):
        match = pattern.match(path.name)
        if match:
            discovered.append((int(match.group(1)), path))

    discovered.sort(key=lambda item: item[0])
    return {fold_id: path for fold_id, path in discovered}


def run_inference_all_folds(
    checkpoint_dir: str | Path,
    device: str = "cuda",
    mode: str = "default",
    model_family: str | None = None,
    allowed_folds: set[int] | None = None,
    timit_root: str | Path | None = None,
    timit_subjects: list[str] | None = None,
    mask_mode: str = "gt",
    geo_mode: str = "gt",
    use_frame_cache: bool = True,
) -> dict[int, tuple[dict, dict]]:
    """Run run_inference() for every discovered fold checkpoint.

    Args:
        checkpoint_dir: 存放 ``best_model_fold_*.pt`` 的目录；没有匹配文件时返回空字典。
        device: 推理设备字符串（``"cuda"`` / ``"cpu"``）。
        mode: 测试集模式（``unseen_speaker`` / ``unseen_task`` / ``unseen_both`` / ``timit``）。
        model_family: 可选的模型族覆盖，取值同 ``--model``；``None`` 时逐折自动识别。
        allowed_folds: 仅推理这些折号；None 表示全部折。
        timit_root: USC-TIMIT 根目录，仅 ``mode == "timit"`` 时使用，透传给 ``run_inference``。
        timit_subjects: 仅评估这些被试验；None 表示全部。
        mask_mode: 仅 ``image_mask`` 族有效，透传给 ``run_inference``。
        geo_mode: 仅 ``image_mask`` 族里带几何支线的 ckpt 有效，透传给 ``run_inference``。
        use_frame_cache: 是否允许用整句帧缓存（ckpt 内嵌 config 里的缓存路径），
            透传给 ``run_inference``。

    Returns:
        ``{fold_id: (results, meta)}``，键按 fold 升序（``discover_fold_checkpoints`` 已排序）。
    """
    checkpoint_dir = Path(checkpoint_dir)
    fold_checkpoints = discover_fold_checkpoints(checkpoint_dir)
    if allowed_folds is not None:
        fold_checkpoints = {
            fold_id: path
            for fold_id, path in fold_checkpoints.items()
            if fold_id in allowed_folds
        }

    results: dict[int, tuple[dict, dict]] = {}
    for fold_id, checkpoint_path in fold_checkpoints.items():
        results[fold_id] = run_inference(
            checkpoint_path=checkpoint_path,
            device=device,
            mode=mode,
            model_family=model_family,
            timit_root=timit_root,
            timit_subjects=timit_subjects,
            mask_mode=mask_mode,
            geo_mode=geo_mode,
            use_frame_cache=use_frame_cache,
        )
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_inference(
    checkpoint_path: str | Path,
    device: str = "cuda",
    mode: str = "default",
    model_family: str | None = None,
    timit_root: str | Path | None = None,
    timit_subjects: list[str] | None = None,
    mask_mode: str = "gt",
    geo_mode: str = "gt",
    use_frame_cache: bool = True,
) -> tuple[dict, dict]:
    """
    Load a checkpoint, detect its model type, run inference on the held-out
    test set, and return predictions + metadata.

    Parameters
    ──────────
    checkpoint_path : 训练脚本保存的 checkpoint 路径；``ckpt["config"]`` 必须存在。
    device          : 推理设备；CUDA 不可用时静默退到 CPU。
    mode            : 测试集模式，决定取哪一份 held-out 数据（``unseen_*`` 或 ``timit``）。
    model_family    : ``--model`` 指定的模型族覆盖（``audio`` / ``image`` / ``multi`` /
                      ``contrast``）；``None`` 时走下面的自动识别。
    timit_root      : USC-TIMIT 根目录；``mode == "timit"`` 时必填，否则不会被读取。
    timit_subjects  : 只评估这些被试目录；None 表示全部。
    mask_mode       : 仅 ``image_mask`` 族有效；``"gt"`` 用真值 mask、``"zero"`` 置零、
                      ``"shuffle"`` 按样本打乱。E2/E3 诊断靠它复用同一份 ckpt。
    geo_mode        : 仅带几何支线的 ckpt（``model.geometry.mode != "none"``）有效；
                      ``"gt"`` 用真值几何量、``"zero"`` 置零、``"shuffle"`` 按样本打乱。
    use_frame_cache : 是否使用 ckpt 内嵌 config 里的整句帧缓存路径。ckpt 里的路径来自
                      训练机器，换机器时可能不存在；``False`` 时把 ``data.frame_cache`` /
                      ``data.timit_frame_cache`` 置 None，强制走 PNG 路径。

    Model-family detection order
    ────────────────────────────
    0. model_family 参数（``--model`` 覆盖，跳过下面全部启发式）
    1. ckpt["config"]["experiment_name"]  (or ["experiment"]["name"] / ["name"])
    2. YAML file in checkpoint_dir / its parent
    3. Run-folder name heuristic  (strips _YYYYMMDD_HHMMSS suffix)
    4. Default → AudioVisionContrastiveModel

    Supported families
    ──────────────────
    • "contrastive"  → AudioVisionContrastiveModel   (image branch only)
    • "audio"        → AudioMultiHeadClassifier      (audio branch)
    • "image"        → ImageMultiheadClassifier      (image branch)
    • "image_mask"   → ImageMaskMultiheadClassifier  (image + 真值 mask，oracle)
                       或 GeometryOnlyClassifier        (``mode: "only"``，纯几何量) 
    • "image_organ"  → ImageOrganMultiheadClassifier (image + 预测软 mask，可部署)
    • "multimodal_fusion" → AudioVisionFusionModel   (image + audio)

    Returns
    ───────
    results : dict[task, {"preds": ndarray, "labels": ndarray}]
    meta    : {fold, epoch, best_val_loss, classification_task, config,
               model_family, mask_mode, geo_mode, experiment_name, domain,
               timit_root, timit_subjects,
               n_frames_df, n_frames_evaluated, dropped_boundary_frames}

    Note
    ────
    Contrastive checkpoints carry audio-teacher and projection weights that the
    image-only inference copy does not build, so they are loaded leniently (extra
    keys dropped, missing keys still fatal) — see :func:`_load_state`.
    ``mode == "timit"`` 走 ``create_timit_dataloader``（TIMIT 的取邻帧规则与 USC-16
    不同，交给 ``create_dataloader`` 会把多帧窗口退化成重复中心帧）。
    ``image_mask`` 族要求 ckpt 内嵌 config 的 ``data.modalities.eval`` 含 ``mask``（历史 ckpt
    的 ``data.eval_mask`` / ``data.use_mask`` 也兼容），否则在建模后、建 dataloader 前就抛
    ``ValueError``——见 :func:`_require_eval_modalities`；其余族同理按族查必需模态。

    Note
    ────
    ``data.modalities.eval`` 是评估期加载什么模态的唯一依据：图像族的 ckpt
    （image / contrast / distill / img_organ）在该阶段不请求 audio 时，数据层完全不会解码波形。
    """
    checkpoint_path = Path(checkpoint_path)
    device_obj = torch.device(
        device if (torch.cuda.is_available() or device == "cpu") else "cpu"
    )

    ckpt = torch.load(
        checkpoint_path,
        map_location=device_obj,
        weights_only=False,  # checkpoint 内含嵌套 config 等普通对象，显式关闭 weights_only
    )
    config = ckpt["config"]
    if not use_frame_cache:
        # 深拷贝：ckpt 里的 config 会被写进 meta 并随结果缓存下去，不能就地改
        config = copy.deepcopy(config)
        config.get("data", {}).pop("frame_cache", None)
        config.get("data", {}).pop("timit_frame_cache", None)
        print("[inference] 已禁用整句帧缓存，走 PNG 路径")
    classification_task = config["data"].get("classification_task") or ""
    active_tasks = _active_tasks(classification_task)

    # ── Resolve model family: ``--model`` override > config/YAML/folder heuristic ──
    # 参数里是 CLI 别名（或 None），这一步换成内部标签后下面的分支只认内部标签。
    model_family = _resolve_model_family(config, checkpoint_path, override=model_family)

    # ── Build & load model ───────────────────────────────────────────────────
    model = _build_model(config, classification_task, device_obj, model_family)
    _load_state(model, ckpt["model_state_dict"], model_family)
    model.eval()

    # 模态：模型族需要的键必须在 data.modalities.eval 里（早于建 dataloader 报错）
    _require_eval_modalities(config, model_family, checkpoint_path)

    # mask 族：载入权重之后再设诊断开关（只影响 forward，不改变参数）
    if model_family == "image_mask":
        if mask_mode not in ("gt", "zero", "shuffle"):
            raise ValueError(
                f"mask_mode 只能是 gt / zero / shuffle，实际得到: {mask_mode!r}"
            )
        model.mask_mode = mask_mode
        print(f"[inference] image_mask mask_mode={mask_mode}")

    # 几何流水线：同样在载入权重后设置（只对带 geo_mode 属性的模型生效）
    if hasattr(model, "geo_mode"):
        if geo_mode not in GEO_MODES:
            raise ValueError(
                f"geo_mode 只能是 {list(GEO_MODES)}，实际得到: {geo_mode!r}"
            )
        model.geo_mode = geo_mode
        print(f"[inference] geometry geo_mode={geo_mode}")

    # ── Test data ────────────────────────────────────────────────────────────
    # 同名实验可能因音频/几何开关不同而结构完全不同，写进 meta 才能事后区分
    organ_fusion_info = None
    if model_family == "image_organ":
        fusion_cfg = resolve_organ_fusion_cfg(
            (config.get("model") or {}).get("organ_fusion")
        )
        organ_fusion_info = {
            "audio_enabled": fusion_cfg["enabled"],
            "fusion_type": fusion_cfg["fusion_type"] if fusion_cfg["enabled"] else None,
            "geometry_mode": resolve_geometry_mode(
                (config.get("model") or {}).get("geometry")
            ),
        }
        print(f"[inference] image_organ 支线: {organ_fusion_info}")
    # TIMIT 必须走专用 dataloader：它的图像命名不匹配基类的取邻帧正则
    test_df = _get_test_dataframe(config, mode, timit_root, timit_subjects)
    if mode == TIMIT_MODE:
        test_loader = create_timit_dataloader(test_df, config)
    else:
        # 评估阶段显式传 eval：训练期验证集走 phase="val"，两者模态可以不同
        test_loader = create_dataloader(test_df, config, train=False, phase="eval")
    n_frames_in_df = len(test_df)
    # 多帧窗口会在数据集构造时丢首尾边界帧；把两个数都带进 meta，便于核对 samples 差值来源
    n_frames_evaluated = len(test_loader.dataset)
    dropped_boundary_frames = int(
        getattr(test_loader.dataset, "dropped_boundary_frames", 0)
    )

    # ── Inference loop ───────────────────────────────────────────────────────
    preds_by_task:  dict[str, list[torch.Tensor]] = {t: [] for t in active_tasks}
    labels_by_task: dict[str, list[torch.Tensor]] = {t: [] for t in active_tasks}
    manner_chunks:  list[torch.Tensor] = []

    with torch.no_grad():
        for batch in test_loader:
            output = _forward(model, batch, model_family, device_obj)
            manner_chunks.append(_extract_labels(batch, "manner").detach().cpu())

            for task in active_tasks:
                logits = _extract_logits(output, task, active_tasks)
                if task == "vowel_backness":
                    # BCE: sigmoid + threshold 0.5 → binary predictions
                    preds = (torch.sigmoid(logits) >= 0.5).float()
                else:
                    preds = torch.argmax(logits, dim=-1)
                labels = _extract_labels(batch, task)

                preds_by_task[task].append(preds.detach().cpu())
                labels_by_task[task].append(labels.detach().cpu())

    # ── Gate by manner class ─────────────────────────────────────────────────
    manner_all = torch.cat(manner_chunks, dim=0).numpy()
    cons_mask  = (manner_all >= 1) & (manner_all <= 4)   # Stop/Nasal/Fricative/Approximant
    vowel_mask = manner_all == 5

    results: dict[str, dict[str, np.ndarray]] = {}
    for task in active_tasks:
        preds  = torch.cat(preds_by_task[task],  dim=0).numpy()
        labels = torch.cat(labels_by_task[task], dim=0).numpy()
        if task in ("place", "voicing"):
            mask = cons_mask
        elif task == "vowel_backness":
            mask = vowel_mask
        else:  # manner
            mask = np.ones_like(manner_all, dtype=bool)
        results[task] = {"preds": preds[mask], "labels": labels[mask]}

    meta = {
        "fold":                ckpt.get("fold"),
        "epoch":               ckpt.get("epoch"),
        "best_val_loss":       ckpt.get("best_val_loss"),
        "classification_task": classification_task,
        "config":              config,
        "model_family":        model_family,
        # mask 族的诊断开关（其余族为 None）：追溯结果时必须能看出 mask 是否被置零/打乱
        "mask_mode":           mask_mode if model_family == "image_mask" else None,
        # 几何支线的诊断开关（无支线的模型为 None），与 mask_mode 同口径
        "geo_mode":            geo_mode if hasattr(model, "geo_mode") else None,
        # image_organ 族的音频/几何开关（其它族为 None）
        "organ_fusion":        organ_fusion_info,
        "experiment_name":     (
            config.get("experiment_name")
            or config.get("experiment", {}).get("name")
            or config.get("name")
        ),
        # 域标记与 TIMIT 根目录写进 meta：既便于结果追溯，也是 evaluate 端缓存失效的依据
        "domain":              TIMIT_MODE if mode == TIMIT_MODE else "in_domain",
        "timit_root":          (
            str(Path(timit_root).resolve()) if mode == TIMIT_MODE else None
        ),
        "timit_subjects":      (
            list(timit_subjects) if (mode == TIMIT_MODE and timit_subjects) else None
        ),
        # 帧数流水：DataFrame 行数 → 多帧窗口丢边界后的实际评估帧数
        "n_frames_df":          n_frames_in_df,
        "n_frames_evaluated":   n_frames_evaluated,
        "dropped_boundary_frames": dropped_boundary_frames,
    }

    return results, meta
