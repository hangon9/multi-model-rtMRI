"""`img_geo` 训练入口：只用器官边界几何量 → gated 4 头分类。

这条流水线回答「几何量本身含多少发音信息」。输入不是图像，而是 ``data/mask_geometry.py``
从**真值**器官 mask 上算出的逐帧几何量（质心相对位置 / 面积 / 间距 / 速度 / 存在标志，
默认 48 维）。几何量由 mask 推出、推理期没有 mask 就没有这个输入，因此整条流水线是
**不可部署的诊断实验**（G0）。

职责与复用边界（见 `AGENTS.md`）：
- 复用 img baseline 的训练辅助函数（``get_class_weights`` / ``get_bce_pos_weight`` /
  ``build_loss_from_config`` / ``compute_accuracy`` / ``shuffle_val_dataframe`` /
  ``set_seed`` / ``get_fold_indices`` / ``resolve_train_folds`` / ``NUM_CLASSES`` /
  ``_is_no_decay_param`` 的规则），这些是 `AGENTS.md` 明确允许跨流水线复用的 image baseline 组件；
- **不 import** ``train_img_mask.py`` / ``img_mask_model.py`` / ``img_organ_model.py``：
  mask / organ 是要对照的两条独立实验线，跨线复用会把这些概念渗进本流水线；
- 训练循环自己写一份（``train_one_epoch_geo`` / ``evaluate_geo``）：baseline 的循环不接受
  ``geometry`` 形参，而给共享组件加开关会把几何概念带回 baseline；
- 不改动 ``train_img_baseline.py`` / ``ImageMultiheadClassifier`` 的任何行为。

数据侧的约定：``model.geometry.enabled: true`` 会让 loader 多返回一个 ``geometry`` 键
（见 ``data/splits.py::resolve_geometry_cfg``）。几何量由 mask 推出，所以 ``data.train_mask``
与 ``data.eval_mask`` 必须同时为 true；图像通道仍会照常解码（首版接受这份 I/O 开销）。

其它口径（GroupKFold / 验证集固定种子打乱 / F1 选模 / OneCycleLR / checkpoint 字段）与
`train_img_baseline.py` 逐项一致，便于与 E0/E1/E2 对照。

用法（本机仅做小规模冒烟，全量训练交给 HPC）：
    python train_img_geo.py --config configs/img_geo_only_ResNet50.yaml
"""

import argparse
from pathlib import Path

import yaml
import torch
from torch.optim import AdamW
from tqdm import tqdm

from data.splits import make_train_test_split, create_dataloader, resolve_mask_flags
from src.eval.f1 import (
    collect_predictions_for_f1,
    finalize_f1_scores,
    new_f1_buffers,
)
from src.models.img_geo_model import GeometryOnlyClassifier, resolve_geo_model_params
from utils.logger import TrainingLogger
from utils.model_params import log_model_params

# 训练辅助函数全部来自 img baseline：几何输入不改变优化/选模/日志口径
from train_img_baseline import (
    NUM_CLASSES,
    build_loss_from_config,
    compute_accuracy,
    get_bce_pos_weight,
    get_class_weights,
    get_fold_indices,
    move_labels_to_device,
    resolve_train_folds,
    set_seed,
    shuffle_val_dataframe,
)

#: `PIPELINE_NAME` 写进日志，便于在 HPC 日志里区分本流水线与其它实验线
PIPELINE_NAME = "img_geo"

#: 逐头 loss 的键，与 baseline 的训练/验证循环保持一致（日志与 metrics.jsonl 靠它对齐）
_TASK_LOSS_KEYS = ("loss_manner", "loss_place", "loss_voicing", "loss_vowel_backness")


def build_optimizer(model, config, logger=None):
    """按参数前缀分组构建 AdamW：几何编码器与分类头各自一个学习率。

    Args:
        model: 待优化的 :class:`src.models.img_geo_model.GeometryOnlyClassifier`。
        config: 完整配置；读 ``train.lr_geometry`` / ``lr_classifier`` / ``weight_decay``。
        logger: 可选日志器，用于输出每组参数数量与超参。

    Returns:
        配置好的 ``AdamW``。

    Raises:
        ValueError: 没有任何可训练参数时抛出。

    Note:
        分组规则与其它流水线一致：按 ``geometry.`` / ``classifier.`` 前缀切两组，每组再按
        ``_is_no_decay_param`` 拆成 decay / no_decay。几何编码器是新初始化的模块，学习率
        ``train.lr_geometry`` 缺省等于 ``lr_classifier``（两者同量级起步，便于对照）。
        模型没有图像编码器与 ``mask_conv``，因此不会出现那几个参数组。
    """
    train_cfg = config.get("train", {})
    classifier_lr = float(train_cfg.get("lr_classifier", 5e-4))
    geometry_lr = float(train_cfg.get("lr_geometry", classifier_lr))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    buckets = {
        f"{group}_{decay}": []
        for group in ("geometry", "classifier")
        for decay in ("decay", "no_decay")
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = "geometry" if name.startswith("geometry.") else "classifier"
        decay = "no_decay" if _is_no_decay_param(name) else "decay"
        buckets[f"{group}_{decay}"].append(param)

    group_specs = [
        ("geometry_decay", geometry_lr, weight_decay),
        ("geometry_no_decay", geometry_lr, 0.0),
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
        True 表示放进 ``no_decay`` 子组。

    Note:
        规则与 ``train_img_baseline._is_no_decay_param`` 逐字相同；刻意不 import 它，是因为
        那是带下划线的私有辅助，baseline 端一改就会把本流水线的分组口径悄悄带走。几何编码器
        的 ``ConvBlock.norm`` 与 Conformer 的 ``layer_norm`` 都靠 ``norm.weight`` /
        ``layer_norm.weight`` 这两个关键字命中。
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
        batch: 数据层产出的 batch 字典；需要键 ``geometry``。
        device: 目标设备。

    Returns:
        ``[B, T, 48]`` 的 float32 张量。

    Raises:
        KeyError: batch 里没有 ``geometry`` 时抛出——说明 ``model.geometry.enabled`` 与数据层
            不一致，在取数据这一步就失败比让模型报「没有输入」更直观。
    """
    return batch["geometry"].to(device, non_blocking=True)


def train_one_epoch_geo(model, loader, criterion, optimizer, scheduler, device,
                        classification_task="", grad_clip=0.5):
    """一个 epoch 的训练循环：与 baseline 的 ``train_one_epoch`` 逐行对齐，只多传 ``geometry``。

    Args:
        model: :class:`src.models.img_geo_model.GeometryOnlyClassifier`。
        loader: 训练 DataLoader；每个 batch 带 ``geometry`` / ``image`` / ``labels``。
        criterion: :class:`BuildLoss` 实例；``visual_flat`` 仍传 ``pooled_embedding``。
        optimizer: :func:`build_optimizer` 建出的优化器。
        scheduler: OneCycleLR；每步调用一次。
        device: 训练设备。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        grad_clip: 梯度裁剪的 max_norm；``None`` 或非正数表示不裁剪。

    Returns:
        ``{"loss", "cls_loss", "acc", 逐头 loss}``，统计口径（按样本数加权）与 baseline 相同。

    Note:
        ``image`` 仍会被搬到设备并只用于取 ``bs``：模型完全忽略它（见模型说明），但它就是
        batch 里那个 batch-size 的来源，也是与其它流水线共用数据层的证据。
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
        model: :class:`src.models.img_geo_model.GeometryOnlyClassifier`。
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
    """返回几何编码器第一层卷积权的范数，作为「编码器真的在学」的最小可观察证据。

    Args:
        model: :class:`src.models.img_geo_model.GeometryOnlyClassifier`。

    Returns:
        float：该层权重矩阵的 L2 范数。

    Note:
        只取第一层卷积而不是整条支线，是为了看图时能区分「输入层在动」与「只有分类头在动」。
        本流水线没有 ``image_encoder.mask_conv``，所以不能沿用 mask 流水线的范数日志。
    """
    return float(model.geometry.conv[0].conv.weight.norm().item())


def main():
    """训练入口：解析 ``--config`` 指定的 YAML 并执行完整交叉验证流程。

    副作用：在 ``paths.checkpoint_dir`` 写 ``best_model*.pt``，在 ``paths.log_dir`` 下创建
    运行目录（同名目录已存在会被删除重建，见 ``utils/logger.py``）。

    Raises:
        ValueError: ``data.classification_task`` 是 ``vowel_backness``（多标签 BCE 与 F1 选模
            不兼容）、mask 开关不满足几何量的前提、或 ``model.geometry.enabled`` 不为真时抛出。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/img_geo_only_ResNet50.yaml")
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

    # 几何量由 mask 推出：两个开关都得开，配错时早失败胜过训完才发现
    train_mask, eval_mask = resolve_mask_flags(data_cfg)
    if not (train_mask and eval_mask):
        raise ValueError(
            "train_img_geo.py 要求 data.train_mask=true 且 data.eval_mask=true"
            "（几何量由真值 mask 推出）；"
            f"当前 train_mask={train_mask} / eval_mask={eval_mask}。"
        )
    mask_values = data_cfg.get("mask_values")
    if not mask_values or len(mask_values) != 4:
        raise ValueError(
            f"data.mask_values 必须是 4 个器官灰度值，实际得到: {mask_values!r}"
        )

    model_params = resolve_geo_model_params(
        config, classification_task, NUM_CLASSES[classification_task]
    )
    geometry_cfg = model_params["geometry"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- logger ----
    logger = TrainingLogger(
        log_dir=config["paths"]["log_dir"],
        config=config,
        config_path=args.config,
    )
    logger.info(f"Pipeline: {PIPELINE_NAME}（只用几何量；几何量由真值 mask 推出，不可部署）")
    logger.info(f"Config loaded from {args.config}")
    logger.info(f"Using device: {device}")

    # ---- data ----
    train_val_df, _test_sets = make_train_test_split(config)
    logger.info(
        f"unseen_speakers={data_cfg.get('unseen_speakers')} "
        f"unseen_task_types={data_cfg.get('unseen_task_types')}"
    )
    logger.info(
        f"几何量：feature_dim={geometry_cfg['feature_dim']}"
        f"（dist_topk={geometry_cfg['dist_topk']}, velocity={geometry_cfg['velocity']}, "
        f"smooth_kernel={list(geometry_cfg['smooth_kernel'])}）、"
        f"hidden_dim={geometry_cfg['hidden_dim']}、"
        f"lr_geometry={train_cfg.get('lr_geometry', train_cfg.get('lr_classifier'))}"
    )
    logger.info(
        f"mask 输入：mask_values={mask_values}（顺序即器官编号 1..4）、"
        "窗内每帧 mask 会被读两次（图像窗口一次、几何量一次）"
    )

    n_splits = data_cfg.get("n_splits", 5)
    train_folds = resolve_train_folds(data_cfg, n_splits)
    num_epochs = train_cfg.get("epochs", 10)
    seed = int(data_cfg.get("seed", 42))  # 缺省 42：与历史 config 一致
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Encoder: GeometryEncoder（卷积 + Conformer），不含图像编码器")
    logger.info(f"Classification task: {classification_task or 'multi-task'}")
    logger.info("Checkpoint select metric: val F1 mean（四头 macro-F1 的未加权平均）")
    logger.info(f"Cross-validation: {n_splits} folds, {num_epochs} epochs each")
    logger.info(f"Global seed: {seed}（每折使用 seed + fold_id）")
    if train_folds is None:
        logger.info(f"train_fold: 留空，跑全部 {n_splits} 折")
    else:
        logger.info(f"train_fold: 只跑折 {sorted(train_folds)}（共 {n_splits} 折）")

    log_model_params(logger, "GeometryOnlyClassifier", model_params)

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

        train_loader = create_dataloader(train_df, config, train=True)
        val_loader = create_dataloader(
            shuffle_val_dataframe(val_df, seed + fold_id), config, train=False
        )

        # ---- model ----
        model = GeometryOnlyClassifier(**model_params).to(device)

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
            train_log = train_one_epoch_geo(
                model, train_loader, criterion, optimizer, scheduler, device,
                classification_task=classification_task, grad_clip=grad_clip,
            )

            _lr_lookup = {group["name"]: group["lr"] for group in optimizer.param_groups}

            logger.log_metrics(
                fold_id=fold_id,
                epoch=epoch,
                phase="training",
                metrics=train_log,
                # 本流水线没有 pooling 模块：只把几何编码器的学习率记到 lr_encoder
                lr_encoder=_lr_lookup.get(
                    "geometry_decay", _lr_lookup.get("geometry_no_decay", 0.0)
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
                val_log = evaluate_geo(
                    model, val_loader, criterion, device,
                    classification_task=classification_task, name="val",
                )

                logger.log_metrics(
                    fold_id=fold_id,
                    epoch=epoch,
                    phase="validation",
                    metrics=val_log,
                    lr_encoder=_lr_lookup.get(
                        "geometry_decay", _lr_lookup.get("geometry_no_decay", 0.0)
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

                # 几何编码器是否真的在学：范数增长是可观察的最小证据
                log_msg += f" | geo_conv1 |W|={_geometry_norm(model):.4f}"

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
