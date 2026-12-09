"""img_mask_oracle 训练入口：图像 + 真值器官 mask → gated 4 头分类。

这条流水线回答「器官形状被完美提取时，图像分类最多能涨多少」，训练与测试都输入**真值
mask**，所以它是 **oracle 上界，不可部署**（推理期没有 mask 的场景不能直接用它的权重）。

职责与复用边界（见 `AGENTS.md`）：
- 复用 img baseline 的训练辅助函数（`get_class_weights` / `get_bce_pos_weight` /
  `build_loss_from_config` / `compute_accuracy` / `shuffle_val_dataframe` /
  `train_one_epoch` / `evaluate` / `set_seed` / `get_fold_indices` / `resolve_train_folds`），
  这些是 `AGENTS.md` 允许跨流水线复用的 image baseline 组件；
- 不复用 `train_img_baseline.build_optimizer`，因为本流水线多一个 `image_mask` 学习率组；
- 不改动 `train_img_baseline.py` / `ImageMultiheadClassifier` 的任何行为。

训练循环、GroupKFold、验证集固定种子打乱、F1 选模、OneCycleLR 与 checkpoint 字段全部与
`train_img_baseline.py` 一致，目的是让 oracle 结果能和控制实验逐项对照。

几何量（``model.geometry.mode``）由本脚本统一训练，三个取值的语义：
- ``"none"``（E1）：行为与改动前逐字节一致（不建几何模块、batch 无 ``geometry`` 键）；
- ``"only"``（G0）：模型换成 :class:`src.models.img_geo_model.GeometryOnlyClassifier`，
  训练/验证走本文件的 ``train_one_epoch_geo`` / ``evaluate_geo``（多传 ``geometry``）；
- ``"fuse"``（E2）：沿用 :class:`ImageMaskMultiheadClassifier`，但它内部多了一路
  **零初始化**的几何支线（图像/mask 主干 + 几何向量残差相加），同样走几何版循环。

三种模式共用同一条数据层（``data/splits.py`` 按 mode 决定是否返回 ``geometry``），因此
loader 与训练/选模/日志口径完全一致，差别只在模型与是否多传一个键。

用法（本机仅做小规模冒烟，全量交给 HPC）：
    python train_img_mask.py --config configs/img_mask_oracle_ResNet50.yaml   # E1
    python train_img_mask.py --config configs/img_geo_only_ResNet50.yaml     # G0
    python train_img_mask.py --config configs/img_mask_geo_fuse_ResNet50.yaml # E2
"""

import argparse
from pathlib import Path

import yaml
import torch
from torch.optim import AdamW
from tqdm import tqdm

from data.splits import (
    check_pipeline_modalities,
    create_dataloader,
    make_train_test_split,
    resolve_add_mask,
    resolve_mask_model_channels,
    resolve_modalities,
)
from src.eval.f1 import (
    collect_predictions_for_f1,
    finalize_f1_scores,
    new_f1_buffers,
)
from src.models.img_geo_model import GeometryOnlyClassifier, resolve_geometry_config
from src.models.img_mask_model import ImageMaskMultiheadClassifier
from utils.logger import TrainingLogger
from utils.model_params import log_model_params

# 训练辅助函数全部来自 img baseline：改造为 mask / 几何输入不改变优化/选模/日志口径，
# 这样 E0（baseline）/ E1（oracle）/ G0 / E2 之间只在「输入与模型」上有差别
from train_img_baseline import (
    build_loss_from_config,
    compute_accuracy,
    evaluate,
    get_bce_pos_weight,
    get_class_weights,
    get_fold_indices,
    move_labels_to_device,
    resolve_model_params,
    resolve_train_folds,
    set_seed,
    shuffle_val_dataframe,
    train_one_epoch,
)

#: `PIPELINE_NAME` 写进日志，便于在 HPC 日志里区分本流水线与 img baseline
PIPELINE_NAME = "img_mask"

#: 逐头 loss 的键，与 baseline 的训练/验证循环保持一致（日志与 metrics.jsonl 靠它对齐）
_TASK_LOSS_KEYS = ("loss_manner", "loss_place", "loss_voicing", "loss_vowel_backness")


def resolve_mask_model_params(config, classification_task: str) -> dict:
    """在 baseline 的模型实参上补 `mask_channels` 与几何量配置，供日志与构造共用。

    Args:
        config: 完整训练配置；读取 `data.add_mask` / `data.mask_values`（mask 通道数的
            唯一权威）与 `model.geometry`。
        classification_task: "" 表示四头多任务，否则为单个头名。

    Returns:
        dict，键名与 `ImageMaskMultiheadClassifier` / `GeometryOnlyClassifier` 的形参名一致；
        几何量的解析结果（含 `mode`）放在 `geometry` 键下。多余的 ViT 专用键（`patch_size` 等）
        会被模型用 `**_` 吸收，不会被使用。

    Raises:
        ValueError: `model.geometry` 的 `mode`、`data.add_mask` 类型或结构参数非法时抛出
            （见 :func:`data.splits.resolve_mask_model_channels` /
            :func:`src.models.img_geo_model.resolve_geometry_config`）。

    Note:
        复用 `train_img_baseline.resolve_model_params` 是为了保证「日志里记录的取值 == 模型真正
        收到的取值」这一约定在各条流水线上同源，避免出现只在 mask 版本里漂移的默认值。
        `geometry` 始终放在返回字典里（即使 `mode == "none"`）：`ImageMaskMultiheadClassifier`
        用 `**_` 吸收它，而日志里能看出「本 run 用哪个几何模式」。
        `mask_channels` 取自数据层（`data.add_mask` 派生）而不是 `model.image_encoder`：
        `add_mask: false` 时模型必须只吃 3 通道，两边由同一个函数派生才不会错位。
    """
    params = resolve_model_params(config, classification_task)
    params["mask_channels"] = resolve_mask_model_channels(config)
    params["geometry"] = resolve_geometry_config(
        (config.get("model") or {}).get("geometry")
    )
    return params


def build_optimizer(model, config, logger=None):
    """按参数前缀分组构建 AdamW；相对 baseline 多 `image_mask` 与 `geometry` 两组。

    Args:
        model: 待优化的 `ImageMaskMultiheadClassifier`（E1/E2）或
            `GeometryOnlyClassifier`（G0）。
        config: 完整配置；读 `train.lr_image_mask` / `lr_geometry` / `lr_image_multiscale` /
            `lr_image_encoder` / `lr_image_temporal` / `lr_classifier` / `weight_decay`。
        logger: 可选日志器，用于输出每组参数数量与超参。

    Returns:
        配置好的 `AdamW`。

    Raises:
        ValueError: 没有任何可训练参数时抛出。

    Note:
        `mask_conv` 的权重是零初始化的，必须从「分类头量级」的学习率开始学，因此单独成组放在
        最前面判断——它的名字以 `image_encoder.` 开头，前缀判断顺序错了会被并进编码器组，
        跟着编码器的较小学习率一起慢慢长起来。

        几何组（`geometry.*` = 几何编码器，`geo_fusion.*` = E2 的零初始化残差投影）同样单独成
        组，学习率 `train.lr_geometry`（缺省等于 `lr_classifier`）。G0 没有图像编码器与
        `mask_conv`，那几个组自然为空，不会出现在优化器里。

        多尺度组（顶层 `multiscale.*`，与 `norm` 同级）的组名与学习率键跟 baseline 一致
        （`image_multiscale` / `train.lr_image_multiscale`，缺省等于 `lr_classifier`）：
        `MultiScaleFusion.proj` 也是零初始化。它的名字不以 `image_encoder.` 开头，所
        以必须显式判断，否则会落进 `else` 分支、跟编码器的小学习率一起慢慢长起来。
    """
    train_cfg = config.get("train", {})
    encoder_lr = float(train_cfg.get("lr_image_encoder", 1e-4))
    temporal_lr = float(train_cfg.get("lr_image_temporal", 1e-4))
    classifier_lr = float(train_cfg.get("lr_classifier", 1e-4))
    # mask 权重从零开始学，默认取分类头量级；配置里没写时与 lr_classifier 对齐
    mask_lr = float(train_cfg.get("lr_image_mask", classifier_lr))
    # 几何模块同样是从头学的（geo_fusion 还是零初始化），默认取分类头量级
    geometry_lr = float(train_cfg.get("lr_geometry", classifier_lr))
    # 多尺度融合模块也是从头学 + 零初始化投影，默认同分类头量级
    multiscale_lr = float(train_cfg.get("lr_image_multiscale", classifier_lr))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    buckets = {
        f"{group}_{decay}": []
        for group in (
            "image_mask",
            "geometry",
            "image_multiscale",
            "image_encoder",
            "image_temporal",
            "classifier",
        )
        for decay in ("decay", "no_decay")
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = _is_no_decay_param(name)
        if name.startswith("image_encoder.mask_conv."):
            group = "image_mask"
        elif name.startswith(("geometry.", "geo_fusion.")):
            group = "geometry"
        elif name.startswith("multiscale."):
            group = "image_multiscale"
        elif name.startswith("image_encoder."):
            group = "image_encoder"
        elif name.startswith("temporal."):
            group = "image_temporal"
        elif name.startswith("classifier."):
            group = "classifier"
        else:
            group = "image_encoder"  # 顶层 norm 等参数归入图像编码器组

        decay = "no_decay" if is_no_decay else "decay"
        buckets[f"{group}_{decay}"].append(param)

    group_specs = [
        ("image_mask_decay", mask_lr, weight_decay),
        ("image_mask_no_decay", mask_lr, 0.0),
        ("geometry_decay", geometry_lr, weight_decay),
        ("geometry_no_decay", geometry_lr, 0.0),
        ("image_multiscale_decay", multiscale_lr, weight_decay),
        ("image_multiscale_no_decay", multiscale_lr, 0.0),
        ("image_encoder_decay", encoder_lr, weight_decay),
        ("image_encoder_no_decay", encoder_lr, 0.0),
        ("image_temporal_decay", temporal_lr, weight_decay),
        ("image_temporal_no_decay", temporal_lr, 0.0),
        ("classifier_decay", classifier_lr, weight_decay),
        ("classifier_no_decay", classifier_lr, 0.0),
    ]

    param_groups = []
    for group_name, lr, wd in group_specs:
        params = buckets[group_name]
        if not params:
            continue
        param_groups.append({
            "name": group_name,
            "params": params,
            "lr": lr,
            "weight_decay": wd,
        })

    if not param_groups:
        raise ValueError("No trainable parameters found.")

    if logger is not None:
        for group in param_groups:
            n_params = sum(p.numel() for p in group["params"])
            logger.info(
                f"Optimizer group {group['name']}: "
                f"tensors={len(group['params'])}, params={n_params}, "
                f"lr={group['lr']}, weight_decay={group['weight_decay']}"
            )

    return AdamW(param_groups)


def _is_no_decay_param(name: str) -> bool:
    """判断参数是否应排除权重衰减（bias 与各类 norm 的仿射参数）。

    Args:
        name: 参数的点号全名。

    Returns:
        True 表示放进 `no_decay` 子组。

    Note:
        规则与 `train_img_baseline._is_no_decay_param` 逐字相同；刻意不 import 它，是因为它是
        带下划线的私有辅助，baseline 端一改就会把本流水线的分组口径悄悄带走。
    """
    name_lower = name.lower()
    no_decay_keywords = (
        "bias",
        "layernorm.weight",
        "layer_norm.weight",
        "norm.weight",
    )
    return any(keyword in name_lower for keyword in no_decay_keywords)


def _geometry_on_device(batch, device):
    """把 batch 里的几何量搬到目标设备。

    Args:
        batch: 数据层产出的 batch 字典；需要键 ``geometry``（数据层在
            ``model.geometry.mode != "none"`` 时才会放进去）。
        device: 目标设备。

    Returns:
        ``[B, T, 48]`` 的 float32 张量。

    Raises:
        KeyError: batch 里没有 ``geometry`` 时抛出（意味着 config 的 mode 与数据层不一致）。

    Note:
        单独抽成一行函数只是为了在两份循环里共用同一处 KeyError 语义：缺键不应该退化成
        「不传几何量、模型自己报错」，而是在取数据的这一步就能看出是配置错位。
    """
    return batch["geometry"].to(device, non_blocking=True)


def train_one_epoch_geo(model, loader, criterion, optimizer, scheduler, device,
                       classification_task="", grad_clip=0.5):
    """一个 epoch 的训练循环：与 baseline 的 ``train_one_epoch`` 逐行对齐，只多传 ``geometry``。

    Args:
        model: :class:`src.models.img_geo_model.GeometryOnlyClassifier`（G0）或带几何支线的
            :class:`ImageMaskMultiheadClassifier`（E2）。
        loader: 训练 DataLoader；``model.geometry.mode != "none"`` 时 batch 带 ``geometry`` 键。
        criterion: :class:`BuildLoss` 实例；``visual_flat`` 仍传 ``pooled_embedding``。
        optimizer: :func:`build_optimizer` 建出的优化器。
        scheduler: OneCycleLR；每步调用一次。
        device: 训练设备。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        grad_clip: 梯度裁剪的 max_norm；``None`` 或非正数表示不裁剪。

    Returns:
        ``{"loss", "cls_loss", "acc", 逐头 loss}``，统计口径（按样本数加权）与 baseline 相同。

    Note:
        刻意另开一份而不是给 baseline 的循环加开关：baseline 的循环是 `AGENTS.md` 明确允许
        复用的共享组件，改它会把几何量这个 oracle 概念渗到图像基线与 kd 两条流水线里。
        代价是两份循环需要手工保持同步——`_tmp_verify/test_img_geo.py` 的 T7 拿同一个假模型
        对比两边的 loss / acc / macro-F1。
    """
    model.train()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_task_loss = {k: 0.0 for k in _TASK_LOSS_KEYS}
    total_acc = {"mean": 0.0}
    n = 0

    for batch in tqdm(loader, desc="train", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        geometry = _geometry_on_device(batch, device)
        labels = move_labels_to_device(batch["labels"], device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(image, classification_task=classification_task, geometry=geometry)
        logits = outputs["logits"]

        loss_dict = criterion(
            logits=logits,
            labels=labels,
            visual_flat=outputs.get("pooled_embedding"),
            audio_flat=None,
            classification_task=classification_task,
        )
        loss = loss_dict["loss"]
        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            params_to_clip = [
                p
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=grad_clip)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        bs = image.size(0)
        total_loss += loss.item() * bs
        total_cls_loss += loss_dict.get("cls_loss", torch.tensor(0.0)).item() * bs
        for k in _TASK_LOSS_KEYS:
            if k in loss_dict:
                total_task_loss[k] += loss_dict[k].item() * bs
        batch_acc = compute_accuracy(logits, labels, classification_task)
        for k in batch_acc:
            total_acc.setdefault(k, 0.0)
            total_acc[k] += batch_acc[k] * bs
        n += bs

    result = {
        "loss": total_loss / n,
        "cls_loss": total_cls_loss / n,
        "acc": {k: v / n for k, v in total_acc.items()},
    }
    result.update({k: v / n for k, v in total_task_loss.items()})
    return result


@torch.no_grad()
def evaluate_geo(model, loader, criterion, device, classification_task="", name="val"):
    """验证循环：与 baseline 的 ``evaluate`` 逐行对齐，只多传 ``geometry``。

    Args:
        model: 带几何输入的模型（同 :func:`train_one_epoch_geo`）。
        loader: 验证 DataLoader（``train=False``，已按 fold 固定种子全局打乱）。
        criterion: :class:`BuildLoss` 实例。
        device: 推理设备。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        name: tqdm 进度条前缀。

    Returns:
        ``{"loss", "cls_loss", "acc", "f1", 逐头 loss}``；``f1`` 为
        ``{<task>: macro_f1, "mean": 四头未加权平均}``，与 baseline 同口径，可直接用于选模。

    Note:
        本函数内部切到 ``eval()``，不负责切回训练态（与 baseline 一致）。F1 必须整集累积后
        算一次（:func:`src.eval.f1.collect_predictions_for_f1`），逐 batch 平均会给出不同的值。
    """
    model.eval()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_task_loss = {k: 0.0 for k in _TASK_LOSS_KEYS}
    total_acc = {"mean": 0.0}
    f1_buffers = new_f1_buffers()
    n = 0

    for batch in tqdm(loader, desc=name, leave=False):
        image = batch["image"].to(device, non_blocking=True)
        geometry = _geometry_on_device(batch, device)
        labels = move_labels_to_device(batch["labels"], device)

        outputs = model(image, classification_task=classification_task, geometry=geometry)
        logits = outputs["logits"]

        loss_dict = criterion(
            logits=logits,
            labels=labels,
            visual_flat=outputs.get("pooled_embedding"),
            audio_flat=None,
            classification_task=classification_task,
        )
        loss = loss_dict["loss"]

        bs = image.size(0)
        total_loss += loss.item() * bs
        total_cls_loss += loss_dict.get("cls_loss", torch.tensor(0.0)).item() * bs
        for k in _TASK_LOSS_KEYS:
            if k in loss_dict:
                total_task_loss[k] += loss_dict[k].item() * bs
        batch_acc = compute_accuracy(logits, labels, classification_task)
        for k in batch_acc:
            total_acc.setdefault(k, 0.0)
            total_acc[k] += batch_acc[k] * bs
        collect_predictions_for_f1(logits, labels, classification_task, f1_buffers)
        n += bs

    result = {
        "loss": total_loss / n,
        "cls_loss": total_cls_loss / n,
        "acc": {k: v / n for k, v in total_acc.items()},
        "f1": finalize_f1_scores(f1_buffers, classification_task),
    }
    result.update({k: v / n for k, v in total_task_loss.items()})
    return result


def _geometry_norm(model) -> float:
    """返回几何编码器第一层卷积权的范数，作为「几何模块真的在学」的最小可观察证据。

    Args:
        model: 带几何输入的模型；要求存在 ``geometry.conv[0].conv``（only 与 fuse 同名）。

    Returns:
        float：该层权重矩阵的 L2 范数。

    Note:
        只取第一层卷积而不是整条支线，是为了看图时能区分「输入层在动」与「只有分类头在动」。
    """
    return float(model.geometry.conv[0].conv.weight.norm().item())


def main():
    """训练入口：解析 `--config` 指定的 YAML 并执行完整交叉验证流程。

    副作用：在 `paths.checkpoint_dir` 写 `best_model*.pt`，在 `paths.log_dir` 下创建运行目录
    （同名目录已存在会被删除重建，见 `utils/logger.py`）。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/img_mask_oracle_ResNet50.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    classification_task = data_cfg.get("classification_task", "") or ""
    grad_clip = train_cfg.get("grad_clip", 0.5)

    if classification_task == "vowel_backness":
        # 与 baseline 同一条限制：该头是多标签 BCE，F1 收集走单标签 argmax 会给出错误的 macro-F1
        raise ValueError(
            "classification_task='vowel_backness' 不支持 F1 选模：该头是多标签 BCE，"
            "请留空（多任务）或改用 manner/place/voicing。"
        )

    model_params = resolve_mask_model_params(config, classification_task)
    geometry_cfg = model_params["geometry"]
    geometry_mode = geometry_cfg["mode"]
    # 几何量由 mask 推出，且模型每步都要多传一个 ``geometry`` 键：用同一个开关控制循环与模型
    use_geometry = geometry_mode != "none"
    add_mask = resolve_add_mask(config)

    # 本流水线需要的模态：图像必读；mask 只在“拼通道”或“算几何量”时必读。
    # 缺必需模态 → 报错；多余模态（例如 add_mask=false 且 mode=none 时仍读 mask）→ 只告警，
    # 此时本 run 实际上退化成 img baseline。
    need_mask = add_mask or use_geometry
    check_pipeline_modalities(
        config,
        {
            phase: {"image"} | ({"mask"} if need_mask else set())
            for phase in ("train", "val", "eval")
        },
        "train_img_mask.py",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- logger ----
    logger = TrainingLogger(
        log_dir=config["paths"]["log_dir"],
        config=config,
        config_path=args.config,
    )
    logger.info(f"Pipeline: {PIPELINE_NAME}（oracle：训练与测试都用真值 mask，不可部署）")
    logger.info(f"Config loaded from {args.config}")
    logger.info(f"Using device: {device}")

    # ---- data ----
    train_val_df, _test_sets = make_train_test_split(config)
    logger.info(
        f"unseen_speakers={data_cfg.get('unseen_speakers')} "
        f"unseen_task_types={data_cfg.get('unseen_task_types')}"
    )
    logger.info(
        "Modalities: "
        + ", ".join(
            f"{phase}={sorted(resolve_modalities(data_cfg, phase))}"
            for phase in ("train", "val", "eval")
        )
    )
    logger.info(
        f"add_mask={add_mask}（{'把 mask 拼成 ' + str(model_params['mask_channels']) + ' 通道' if add_mask else '不把 mask 拼成通道'}）"
        f" | 实际输入通道数={3 + model_params['mask_channels']}、"
        f"mask_values={data_cfg.get('mask_values')}（顺序即 one-hot 通道顺序）、"
        f"lr_image_mask={train_cfg.get('lr_image_mask', train_cfg.get('lr_classifier'))}"
    )
    if not add_mask and not use_geometry:
        logger.warning(
            "add_mask=false 且 model.geometry.mode=none：mask 读了没人用，"
            "本 run 退化为 img baseline（建议把 mask 从 modalities 里去掉）"
        )
    if use_geometry:
        logger.info(
            f"几何量：mode={geometry_mode}、feature_dim={geometry_cfg['feature_dim']}"
            f"（dist_topk={geometry_cfg['dist_topk']}, velocity={geometry_cfg['velocity']}, "
            f"smooth_kernel={list(geometry_cfg['smooth_kernel'])}）、"
            f"hidden_dim={geometry_cfg['hidden_dim']}、"
            f"lr_geometry={train_cfg.get('lr_geometry', train_cfg.get('lr_classifier'))}"
        )
    else:
        logger.info("几何量：关闭（model.geometry.mode=none，batch 与模型结构与旧版一致）")

    n_splits = data_cfg.get("n_splits", 5)
    train_folds = resolve_train_folds(data_cfg, n_splits)
    num_epochs = train_cfg.get("epochs", 10)
    seed = int(data_cfg.get("seed", 42))  # 缺省 42：与历史 config 一致
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Image encoder: {model_params['model_name']}, "
        f"freeze_layers: {model_params['freeze_layers']}"
    )
    if geometry_mode == "only":
        # G0 不构建 ResNet，上面两行只是把 config 里写的值留个记录
        logger.info("G0：不构建图像编码器与 mask_conv，只吃数据层算好的几何量（[T, 48]）")
    elif geometry_mode == "fuse":
        logger.info("E2：图像/mask 主干 + 零初始化几何支线（残差相加到池化特征）")
    logger.info(f"Temporal encoder: {model_params['temporal_type']}")
    logger.info(f"Classification task: {classification_task or 'multi-task'}")
    logger.info("Checkpoint select metric: val F1 mean（四头 macro-F1 的未加权平均）")
    logger.info(f"Cross-validation: {n_splits} folds, {num_epochs} epochs each")
    logger.info(f"Global seed: {seed}（每折使用 seed + fold_id）")
    if train_folds is None:
        logger.info(f"train_fold: 留空，跑全部 {n_splits} 折")
    else:
        logger.info(f"train_fold: 只跑折 {sorted(train_folds)}（共 {n_splits} 折）")

    log_model_params(
        logger,
        "GeometryOnlyClassifier" if geometry_mode == "only" else "ImageMaskMultiheadClassifier",
        model_params,
    )

    global_best_f1 = float("-inf")
    global_best_ckpt_path = None

    for fold, (train_idx, val_idx) in enumerate(get_fold_indices(train_val_df, config)):
        fold_id = fold + 1
        if train_folds is not None and fold_id not in train_folds:
            continue
        # 每折独立播种：单跑某折与全 5 折中的该折采样序列一致（与 baseline 同口径）
        set_seed(seed + fold_id)
        logger.info(f"{'=' * 60}")
        logger.info(f"Fold {fold_id}/{n_splits}")
        logger.info(f"{'=' * 60}")

        train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
        logger.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

        train_loader = create_dataloader(train_df, config, train=True, phase="train")
        # 验证集固定种子全局打乱；phase="val" 读 data.modalities.val
        val_loader = create_dataloader(
            shuffle_val_dataframe(val_df, seed + fold_id),
            config,
            train=False,
            phase="val",
        )

        # ---- model ----
        if geometry_mode == "only":
            model = GeometryOnlyClassifier(**model_params).to(device)
        else:
            model = ImageMaskMultiheadClassifier(**model_params).to(device)

        # 多尺度旁路：日志写的是模型解析后的实际层号（None 已在构造期解成默认值）。
        # G0（GeometryOnlyClassifier）没有 multiscale 属性，开启时已在构造期报错
        if getattr(model, "multiscale", None) is None:
            logger.info("Multi-scale fusion: 关闭（参数键名与旧 checkpoint 保持一致）")
        else:
            logger.info(
                f"Multi-scale fusion: 开启，层={list(model.ms_layers)} "
                f"fusion_dim={model.multiscale.fusion_dim} "
                f"（optimizer 组 image_multiscale 的学习率取自 train.lr_image_multiscale，"
                f"缺省等于 lr_classifier）"
            )

        # ---- loss & optimizer & scheduler ----
        class_weights = get_class_weights(train_df, config)
        bce_pos_weight = get_bce_pos_weight(train_df, config)
        criterion = build_loss_from_config(
            config, device, class_weights=class_weights, bce_pos_weight=bce_pos_weight,
        )

        optimizer = build_optimizer(model, config, logger=logger)

        max_lrs = [group["lr"] for group in optimizer.param_groups]

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            epochs=num_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
            anneal_strategy="cos",
        )

        fold_best_f1 = float("-inf")
        fold_best_ckpt_path = checkpoint_dir / f"best_model_fold_{fold_id}.pt"

        # ---- training loop ----
        for epoch in range(num_epochs):
            # 几何输入需要多传一个键：走本文件的对齐副本（mode=only/fuse）
            if use_geometry:
                train_log = train_one_epoch_geo(
                    model, train_loader, criterion, optimizer, scheduler, device,
                    classification_task=classification_task, grad_clip=grad_clip,
                )
            else:
                train_log = train_one_epoch(
                    model, train_loader, criterion, optimizer, scheduler, device,
                    classification_task=classification_task, grad_clip=grad_clip,
                )

            _lr_lookup = {
                group["name"]: group["lr"]
                for group in optimizer.param_groups
            }

            logger.log_metrics(
                fold_id=fold_id,
                epoch=epoch,
                phase="training",
                metrics=train_log,
                lr_encoder=_lr_lookup.get(
                    "image_encoder_decay", _lr_lookup.get("image_encoder_no_decay", 0.0)
                ),
                lr_pooling=_lr_lookup.get(
                    "image_temporal_decay", _lr_lookup.get("image_temporal_no_decay", 0.0)
                ),
                lr_classifier=_lr_lookup.get(
                    "classifier_decay", _lr_lookup.get("classifier_no_decay", 0.0)
                ),
                classification_task=classification_task,
                log_to_console=False,
            )

            log_msg = (
                f"Fold {fold_id}, Epoch {epoch + 1}: "
                f"L={train_log['loss']:.3f} "
                f"(m={train_log.get('loss_manner', 0):.3f} "
                f"p={train_log.get('loss_place', 0):.3f} "
                f"v={train_log.get('loss_voicing', 0):.3f} "
                f"vb={train_log.get('loss_vowel_backness', 0):.3f}) "
                f"acc={train_log['acc']['mean']:.3f}"
            )

            if epoch % 5 == 0 or epoch == num_epochs - 1:
                if use_geometry:
                    val_log = evaluate_geo(
                        model, val_loader, criterion, device,
                        classification_task=classification_task, name="val",
                    )
                else:
                    val_log = evaluate(
                        model, val_loader, criterion, device,
                        classification_task=classification_task, name="val",
                    )

                logger.log_metrics(
                    fold_id=fold_id,
                    epoch=epoch,
                    phase="validation",
                    metrics=val_log,
                    lr_encoder=_lr_lookup.get(
                        "image_encoder_decay", _lr_lookup.get("image_encoder_no_decay", 0.0)
                    ),
                    lr_pooling=_lr_lookup.get(
                        "image_temporal_decay", _lr_lookup.get("image_temporal_no_decay", 0.0)
                    ),
                    lr_classifier=_lr_lookup.get(
                        "classifier_decay", _lr_lookup.get("classifier_no_decay", 0.0)
                    ),
                    classification_task=classification_task,
                    log_to_console=False,
                )

                f1 = val_log["f1"]
                # 被选中 epoch 的 cls_loss：best_val_loss 保持「loss 量级」，
                # 避免推理 / 可视化脚本把 F1 当成 loss 画出来（与 baseline 字段语义一致）
                val_cls_loss = val_log.get("cls_loss", val_log["loss"])
                log_msg += (
                    f" | val L={val_log['loss']:.3f} "
                    f"acc={val_log['acc']['mean']:.3f}"
                    f" | val f1={f1['mean']:.4f} "
                    f"(manner={f1.get('manner', 0.0):.4f} place={f1.get('place', 0.0):.4f} "
                    f"voicing={f1.get('voicing', 0.0):.4f} "
                    f"vowel_backness={f1.get('vowel_backness', 0.0):.4f})"
                )

                # 把「新模块是否真的在学」记进日志：范数增长是可观察的最小证据。
                # 这一段必须按 mode / 通道开关分支，否则第一次验证就因属性不存在而崩：
                #   only        → 没有 image_encoder / mask_conv
                #   fuse + mask_channels=0 → 有 mask_conv 但它是 None
                if geometry_mode == "only":
                    log_msg += f" | geo_conv1 |W|={_geometry_norm(model):.4f}"
                else:
                    if model.image_encoder.mask_conv is not None:
                        mask_norm = float(model.image_encoder.mask_conv.weight.norm().item())
                        log_msg += f" | mask_conv |W|={mask_norm:.4f}"
                    if geometry_mode == "fuse":
                        # E2 的关键量：零初始化的残差投影到底有没有长起来
                        fusion_norm = float(model.geo_fusion.weight.norm().item())
                        log_msg += (
                            f" | geo_fusion |W|={fusion_norm:.4f}"
                            f" | geo_conv1 |W|={_geometry_norm(model):.4f}"
                        )

                logger.info(log_msg)

                # 选模用 val F1 mean：loss 不参与择优，严格改善才覆盖
                select_value = f1["mean"]

                if select_value > fold_best_f1:
                    fold_best_f1 = select_value
                    torch.save(
                        {
                            "fold": fold_id,
                            "epoch": epoch + 1,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_val_loss": val_cls_loss,
                            "select_metric": "f1_mean",
                            "best_select_value": fold_best_f1,
                            "checkpoint_type": "fold_best",
                            "config": config,
                        },
                        fold_best_ckpt_path,
                    )
                    logger.info(
                        f"Fold best checkpoint saved (Fold {fold_id}, "
                        f"Epoch {epoch + 1}, val F1 mean={fold_best_f1:.4f}, "
                        f"cls_loss={val_cls_loss:.4f}): {fold_best_ckpt_path}"
                    )

                if select_value > global_best_f1:
                    global_best_f1 = select_value
                    if global_best_ckpt_path is not None and global_best_ckpt_path.exists():
                        global_best_ckpt_path.unlink()

                    ckpt_path = checkpoint_dir / "best_model.pt"
                    global_best_ckpt_path = ckpt_path
                    torch.save(
                        {
                            "fold": fold_id,
                            "epoch": epoch + 1,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_val_loss": val_cls_loss,
                            "select_metric": "f1_mean",
                            "best_select_value": global_best_f1,
                            "config": config,
                        },
                        ckpt_path,
                    )
                    logger.info(
                        f"Global best checkpoint saved (Fold {fold_id}, "
                        f"Epoch {epoch + 1}, val F1 mean={global_best_f1:.4f}, "
                        f"cls_loss={val_cls_loss:.4f}): {ckpt_path}"
                    )
            else:
                logger.info(log_msg)

    logger.info(f"{'=' * 60}")
    logger.info(
        f"Training finished. Best val F1 mean across all folds: {global_best_f1:.4f}"
    )
    logger.info(f"Best checkpoint: {global_best_ckpt_path}")


if __name__ == "__main__":
    main()
