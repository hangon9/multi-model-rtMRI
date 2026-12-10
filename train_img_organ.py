"""训练 `img_organ` 流水线：训练期用器官 mask 当分割监督，推理期只用图像。

与 `train_img_baseline.py` 的关系：数据划分、损失工厂、类别权重、时序/分类头、验证集 F1
选模、checkpoint 字段全部复用 img baseline 的组件（``AGENTS.md`` 允许复用 baseline），
本脚本只新增三件事：

1. 器官头的**分割损失**：``loss = cls_loss + lambda_seg · (CE + seg_dice_weight · (1 - Dice))``；
2. 多一个优化器参数组 ``organ``（分割头 + 零件残差投影），学习率 ``train.lr_organ``；
3. 验证期额外算每个器官的 Dice（只看前 ``train.seg_eval_batches`` 个 batch；验证集已在
   ``shuffle_val_dataframe`` 里全局打乱，取前几批就是随机子集）。

mask 的读取口径：缺省（两条支线全关）时 ``data.modalities.train`` / ``.val`` 含 ``mask``、
``.eval`` 不含；``model.geometry.mode != "none"`` 时 ``.eval`` 也必须含（几何量由真值 mask 推出）。
训练与验证 loader 都读 GT mask（val 靠 ``phase="val"``，缺省继承 train），推理入口按
``data.modalities.eval`` 决定通道数——模型本身只取前 3 通道，两条路径逐元素同构。

两种可选的额外模态（都不改变上面的图像通路）：

- ``model.geometry.mode != "none"``：多一路逐帧几何量（batch 里多 ``geometry`` 键，由
  真值 mask 推出，所以三阶段都要读 mask）；
- ``model.organ_fusion.enabled: true``：多一路音频 + 两路融合（batch 里多 ``audio`` 键）。

同时开启时模型就不再可部署（推理也要 mask 与音频），它存在的目的是当蒸馏教师的
上界实验：``docs/plans/img_organ_audio_geo_plan.md``。

不 import `img_mask_model.py` / `train_img_mask.py`：那是 oracle（推理也用真值 mask）的
不可部署上界，与本流水线是两条独立实验线。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from data.splits import (
    check_pipeline_modalities,
    create_dataloader,
    make_train_test_split,
    resolve_add_mask,
    resolve_modalities,
)
from src.eval.f1 import (
    collect_predictions_for_f1,
    finalize_f1_scores,
    new_f1_buffers,
)
from src.models.img_geo_model import resolve_geometry_config
from src.models.img_organ_model import (
    DEFAULT_ORGAN_EPS,
    DEFAULT_ORGAN_NAMES,
    NUM_ORGANS,
    SEG_CLASSES,
    ImageOrganMultiheadClassifier,
    resolve_organ_fusion_cfg,
)
from utils.logger import TrainingLogger
from utils.model_params import log_model_params

# 复用 img baseline 的组件：数据划分、损失、权重、验证循环与选模口径都不重写，
# 这样 E0（baseline）/ E1（多尺度）/ E3（本方案）之间只有「模型结构 + 分割损失」的差别。
# ``evaluate`` 不在这里引入：它只传 ``image``，对带音频/几何支线的模型会静默退化成图像指标，
# 本文件另写 ``evaluate_organ``（见下文）。
from train_img_baseline import (
    build_loss_from_config,
    compute_accuracy,
    get_bce_pos_weight,
    get_class_weights,
    get_fold_indices,
    move_labels_to_device,
    resolve_model_params,
    resolve_train_folds,
    set_seed,
    shuffle_val_dataframe,
)

#: `PIPELINE_NAME` 写进日志，便于在 HPC 日志里区分本流水线与 img baseline / mask oracle
PIPELINE_NAME = "img_organ"

#: 训练/验证循环累积的逐头 loss 键，与 baseline 保持一致
_TASK_LOSS_KEYS = ("loss_manner", "loss_place", "loss_voicing", "loss_vowel_backness")


def _is_no_decay_param(name: str) -> bool:
    """判断参数是否应排除权重衰减（bias 与各类 norm 的仿射参数）。

    Args:
        name: 参数的点号全名。

    Returns:
        True 表示放进 ``no_decay`` 子组。

    Note:
        规则与 ``train_img_baseline._is_no_decay_param`` 逐字相同；刻意不 import 它，
        是因为那是私有辅助，baseline 端一改就会把本流水线的分组口径悄悄带走
        （与 ``train_img_mask.py`` 的处理一致）。
    """
    name_lower = name.lower()
    no_decay_keywords = (
        "bias",
        "layernorm.weight",
        "layer_norm.weight",
        "norm.weight",
    )
    return any(keyword in name_lower for keyword in no_decay_keywords)


# ---------------------------------------------------------------------------
# 模型实参 / 优化器
# ---------------------------------------------------------------------------

def resolve_organ_model_params(config, classification_task: str) -> dict:
    """在 baseline 的模型实参上补器官头、音频与几何支线的键，供日志与构造共用。

    Args:
        config: 完整训练配置。读取 ``model.image_encoder``（含 ``multi_scale``）、
            ``model.classifier``、``model.image_temporal``、``model.organ``、
            ``model.organ_fusion``、``model.audio_backbone`` / ``audio_encoder``、
            ``model.geometry`` 与 ``data.mask_values``。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。

    Returns:
        dict，键名与 :class:`ImageOrganMultiheadClassifier.__init__` 的形参名一致；日志里
        记录的取值就是构造函数真正收到的取值。``organ_names`` 在配置里没写 ``model.organ.names``
        时显式回退到 :data:`DEFAULT_ORGAN_NAMES`（tongue / velum / upper_lips / lower_lips）。
        ``audio`` 在音频分支关闭时为 ``None``（模型据此完全不建音频参数）。

    Raises:
        ValueError: ``multi_scale.enabled`` 不为真（没有融合图可用）、``data.mask_values``
            不是 4 个器官灰度值、``model.geometry.mode == "only"``（那是另一条流水线）、
            或 ``organ_fusion.enabled`` 为真但缺 ``audio_backbone``。

    Note:
        复用 ``train_img_baseline.resolve_model_params`` 让多尺度的三个键与 baseline /
        推理侧走同一个解析入口（``multiscale.resolve_ms_config``），避免训练与评估建出
        不同构的模型；``geometry`` / ``organ_fusion`` 同样走模型文件里的解析入口。
    """
    params = resolve_model_params(config, classification_task)
    if not params["multi_scale"]:
        raise ValueError(
            "img_organ 需要多尺度融合图作为器官 pooling 的输入："
            "请把 model.image_encoder.multi_scale.enabled 设为 true"
        )

    mask_values = config.get("data", {}).get("mask_values")
    if not mask_values or len(mask_values) != NUM_ORGANS:
        raise ValueError(
            f"data.mask_values 必须是 {NUM_ORGANS} 个器官灰度值，实际得到: {mask_values!r}"
        )

    model_cfg = config.get("model", {}) or {}
    geo_cfg = resolve_geometry_config(model_cfg.get("geometry"))
    # 纯几何模型是另一条流水线（没有图像编码器），在这里报错才能指向本脚本的语境
    if geo_cfg["mode"] == "only":
        raise ValueError(
            "train_img_organ.py 不支持 model.geometry.mode == \"only\"："
            "只用几何量请用 configs/img_geo_only_ResNet50.yaml + train_img_mask.py"
        )
    organ_cfg = model_cfg.get("organ", {}) or {}
    params.update(
        {
            "organ_pooling": bool(organ_cfg.get("organ_pooling", True)),
            "detach_maps": bool(organ_cfg.get("detach_maps", False)),
            "organ_eps": float(organ_cfg.get("eps", DEFAULT_ORGAN_EPS)),
            "num_organs": NUM_ORGANS,
            # 名字只用于日志 / 图例：显式回退到默认名字，避免日志里出现 ``list(None)``
            "organ_names": list(organ_cfg.get("names") or DEFAULT_ORGAN_NAMES),
            "organ_fusion": resolve_organ_fusion_cfg(model_cfg.get("organ_fusion")),
            "audio": None,
            "geometry": geo_cfg,
        }
    )

    # 音频骨干缺失时不能默默建成「随机初始化的默认 backbone」：那会把实验对象悄悄换掉
    if params["organ_fusion"]["enabled"]:
        backbone = model_cfg.get("audio_backbone") or {}
        if not backbone.get("model_name"):
            raise ValueError(
                "model.organ_fusion.enabled 为真时必须给出 model.audio_backbone.model_name"
                "（以及 model.audio_encoder）"
            )
        params["audio"] = {
            "backbone": backbone,
            "encoder": model_cfg.get("audio_encoder") or {},
        }
    return params


def resolve_organ_required_modalities(config) -> dict[str, set[str]]:
    """按模型开关算出三阶段真正需要的模态集合（启动自检用）。

    Args:
        config: 完整训练配置；只读 ``model.organ_fusion`` / ``model.geometry`` 与 ``data``。

    Returns:
        ``{"train": set, "val": set, "eval": set}``，可直接交给
        :func:`data.splits.check_pipeline_modalities`。

    Note:
        train / val 恒需 mask：分割 GT 是从 ``image`` 的后 4 通道还原的，没有 mask 通道就没有
        监督信号。eval 侧的 mask 只由几何支线引入（几何量从真值 mask 算），分割损失在评估
        阶段不参与；音频三个阶段都必需（融合模型推理也吃音频）。
    """
    model_cfg = config.get("model", {}) or {}
    audio_on = resolve_organ_fusion_cfg(model_cfg.get("organ_fusion"))["enabled"]
    geo_on = resolve_geometry_config(model_cfg.get("geometry"))["mode"] != "none"

    train_val = {"image", "mask"}
    if audio_on:
        train_val.add("audio")
    eval_set = {"image"}
    if audio_on:
        eval_set.add("audio")
    if geo_on:
        eval_set.add("mask")
    return {"train": train_val, "val": set(train_val), "eval": eval_set}


def build_optimizer_organ(model, config, logger=None):
    """按参数前缀分组构建 AdamW，比 baseline 多 ``organ`` / 音频 / 融合 / 几何 四类组。

    分组：``image_encoder.`` / ``multiscale.`` / ``temporal.`` / ``classifier.`` /
    ``organ.`` / ``audio_branch.backbone.`` / ``audio_branch.``（其余）/ ``fusion.`` /
    ``geometry.`` + ``geo_fusion.``，每组再按是否权重衰减拆成 decay / no_decay 两个子组。

    Args:
        model: 待优化的 :class:`ImageOrganMultiheadClassifier`。
        config: 完整配置；读 ``train.lr_image_encoder`` / ``lr_image_multiscale`` /
            ``lr_organ`` / ``lr_image_temporal`` / ``lr_classifier`` / ``lr_audio_backbone`` /
            ``lr_audio_encoder`` / ``lr_fusion`` / ``lr_geometry`` / ``weight_decay``。
        logger: 可选日志器，用于输出每组参数统计。

    Returns:
        配置好的 ``AdamW``。音频/几何关闭时这些组为空，会被直接跳过，参数组与改造前一致。

    Raises:
        ValueError: 没有任何可训练参数，或有参数的前缀不在分组表里（说明新模块漏了一组）。

    Note:
        ``organ.*`` 单独成组是必需的：残差投影是零初始化、分割头是全新模块，跟着编码器
        学习率（ViT 常见 1e-5）会几乎不动；``train.lr_organ`` 缺省等于 ``lr_classifier``。
        ``geometry.*`` / ``geo_fusion.*`` 同属几何组：一个是编码器、一个是零初始化残差投影，
        两者必须同步长，否则“支线长不出来”会被误读成“几何没用”。
        前缀不匹配时不再兜底归进编码器组：静默归组会把新模块的学习率悄悄换掉。
    """
    train_cfg = config.get("train", {})
    encoder_lr = float(train_cfg.get("lr_image_encoder", 1e-4))
    temporal_lr = float(train_cfg.get("lr_image_temporal", 1e-4))
    classifier_lr = float(train_cfg.get("lr_classifier", 1e-4))
    # 多尺度与器官头都是零初始化 / 全新模块，默认取「分类头量级」的学习率
    multiscale_lr = float(train_cfg.get("lr_image_multiscale", classifier_lr))
    organ_lr = float(train_cfg.get("lr_organ", classifier_lr))
    # 音频/融合的缺省值跟随 multimodal_fusion 的配置口径（部分冻结的骨干用小步长）
    audio_backbone_lr = float(train_cfg.get("lr_audio_backbone", 3.0e-5))
    audio_encoder_lr = float(train_cfg.get("lr_audio_encoder", 1e-4))
    fusion_lr = float(train_cfg.get("lr_fusion", 3.0e-4))
    geometry_lr = float(train_cfg.get("lr_geometry", classifier_lr))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    groups = (
        "image_encoder",
        "image_multiscale",
        "image_temporal",
        "classifier",
        "organ",
        "audio_backbone",
        "audio_encoder",
        "fusion",
        "geometry",
    )
    buckets = {f"{group}_{decay}": [] for group in groups for decay in ("decay", "no_decay")}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("image_encoder."):
            group = "image_encoder"
        elif name.startswith("multiscale."):
            group = "image_multiscale"
        elif name.startswith("temporal."):
            group = "image_temporal"
        elif name.startswith("classifier."):
            group = "classifier"
        elif name.startswith("organ."):
            group = "organ"
        elif name.startswith("audio_branch.backbone."):
            group = "audio_backbone"
        elif name.startswith("audio_branch."):
            group = "audio_encoder"
        elif name.startswith("fusion."):
            group = "fusion"
        elif name.startswith(("geometry.", "geo_fusion.")):
            group = "geometry"
        elif name.startswith("norm."):
            group = "image_encoder"  # 分类前的顶层 LayerNorm，沿用改造前的归属
        else:
            raise ValueError(
                f"参数 {name!r} 没有对应的优化器组：请先在 build_optimizer_organ "
                "的分组表里补一项，不要让它悄悄落入编码器组"
            )

        decay = "no_decay" if _is_no_decay_param(name) else "decay"
        buckets[f"{group}_{decay}"].append(param)

    group_specs = [
        ("image_encoder_decay", encoder_lr, weight_decay),
        ("image_encoder_no_decay", encoder_lr, 0.0),
        ("image_multiscale_decay", multiscale_lr, weight_decay),
        ("image_multiscale_no_decay", multiscale_lr, 0.0),
        ("image_temporal_decay", temporal_lr, weight_decay),
        ("image_temporal_no_decay", temporal_lr, 0.0),
        ("classifier_decay", classifier_lr, weight_decay),
        ("classifier_no_decay", classifier_lr, 0.0),
        ("organ_decay", organ_lr, weight_decay),
        ("organ_no_decay", organ_lr, 0.0),
        ("audio_backbone_decay", audio_backbone_lr, weight_decay),
        ("audio_backbone_no_decay", audio_backbone_lr, 0.0),
        ("audio_encoder_decay", audio_encoder_lr, weight_decay),
        ("audio_encoder_no_decay", audio_encoder_lr, 0.0),
        ("fusion_decay", fusion_lr, weight_decay),
        ("fusion_no_decay", fusion_lr, 0.0),
        ("geometry_decay", geometry_lr, weight_decay),
        ("geometry_no_decay", geometry_lr, 0.0),
    ]

    param_groups = []
    for group_name, lr, wd in group_specs:
        params = buckets[group_name]
        if not params:
            continue
        param_groups.append(
            {"name": group_name, "params": params, "lr": lr, "weight_decay": wd}
        )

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


# ---------------------------------------------------------------------------
# 分割目标 / 分割损失 / Dice
# ---------------------------------------------------------------------------

def segmentation_targets(image):
    """把数据层拼好的器官 one-hot 通道还原成类别图。

    Args:
        image: ``[B, C, H, W]``（单帧）或 ``[B, T, 3 + K, H, W]``；前 3 通道是灰度图，
            后 K 通道是 ``data.mask_values`` 顺序的器官 one-hot（背景为全 0）。数据层在
            ``window_frames=1`` 时给的是 4 维张量，这里统一补成 ``T=1``。

    Returns:
        ``[B, T, H, W]`` 的 ``int64`` 类别图，取值 ``0``（背景）~ ``K``（器官），可直接作为
        ``cross_entropy`` 的目标与 Dice 的 GT。

    Raises:
        ValueError: 通道数不足 ``3 + 1`` 时抛出（说明配置里 train/val 阶段没请求 ``mask``
            或 ``mask_values`` 写错）
            长度不对，早失败胜过训完才发现分割损失是空的）。

    Note:
        用加权求和 + ``round`` 而不是 ``argmax``：``argmax`` 对「全 0 行」（背景）会返回 0，
        看似等价，但会把 one-hot 之外的多热噪声静默解释成某个器官；``round`` 在 one-hot
        输入下逐元素精确。
    """
    if image.dim() == 4:
        image = image.unsqueeze(1)  # [B, C, H, W] -> [B, 1, C, H, W]

    mask_channels = image.shape[2] - 3
    if mask_channels < 1:
        raise ValueError(
            f"输入通道数 {image.shape[2]} 不足 3+1：img_organ 训练需要 data.modalities 的 "
            "train/val 含 mask，"
            "后 4 个通道是器官 one-hot"
        )

    weights = torch.arange(
        1, mask_channels + 1, device=image.device, dtype=image.dtype
    ).view(1, 1, -1, 1, 1)
    return (image[:, :, 3:] * weights).sum(dim=2).round().long()


def organ_dice_from_probs(probs, target, eps: float = 1.0):
    """按器官算软 Dice（用于分割损失），**逐样本算再平均**，只统计含该器官的样本。

    Args:
        probs: ``[N, K+1, H, W]`` 的 softmax 概率。
        target: ``[N, H, W]`` 的类别图（0 = 背景，1..K = 器官）。
        eps: 分子分母的平滑项，避免空预测 / 空目标出现 0/0。

    Returns:
        ``(mean_dice, per_organ)``：``mean_dice`` 是出现过的器官的 Dice 均值（Tensor，无器官时
        为 0）；``per_organ`` 是 ``{器官编号: Dice Tensor}``。

    Note:
        先把分子分母在**每个样本内**求和、得到每个样本的 Dice，再对本器官出现的样本取均值。
        如果把整个 batch 的像素先加在一起再除，Dice 的梯度量级会被 ``1/(N·H·W)`` 磨平，
        ``seg_dice_weight`` 就等于形同虚设（只剩 CE 在起作用）。
        某器官在整个 batch 里都不存在时直接跳过：不然 0/0 会污染平均（此时分割头对不该出现
        的器官没有任何约束信号）。
    """
    per_organ = {}
    dice_sum = probs.new_zeros(())
    for organ in range(1, probs.shape[1]):
        gt = target == organ                        # [N, H, W]
        present = gt.flatten(1).any(dim=1)          # [N]：哪些样本里有这个器官
        if not bool(present.any()):
            continue
        gt_f = gt.to(probs.dtype)
        prob = probs[:, organ]                      # [N, H, W]
        inter = (prob * gt_f).sum(dim=(1, 2))       # [N]
        denom = prob.sum(dim=(1, 2)) + gt_f.sum(dim=(1, 2))  # [N]
        dice_per_sample = (2.0 * inter + eps) / (denom + eps)
        dice = dice_per_sample[present].mean()
        per_organ[organ] = dice
        dice_sum = dice_sum + dice

    mean_dice = dice_sum / len(per_organ) if per_organ else probs.new_zeros(())
    return mean_dice, per_organ


def organ_dice_from_ids(pred_ids, target):
    """按器官算硬 Dice（用于验证期监控），只统计 GT 里出现过的器官。

    Args:
        pred_ids: ``[N, H, W]`` 的预测类别图（``argmax`` 后的整数）。
        target: ``[N, H, W]`` 的 GT 类别图。

    Returns:
        ``{器官编号: Dice 浮点值}``；GT 里不存在的器官不出现在键里（分母必 >0）。

    Note:
        验证监控用硬 Dice（可解释、与论文口径一致），损失用软 Dice（可导）。两者口径不同是
        刻意的，日志里不要混着比较。
    """
    per_organ = {}
    for organ in range(1, SEG_CLASSES):
        gt = target == organ
        if not bool(gt.any()):
            continue  # GT 里没这个器官：分母必大于 0，但 Dice 无意义，不进平均
        pred = pred_ids == organ
        inter = (pred & gt).sum().item()
        denom = pred.sum().item() + gt.sum().item()
        per_organ[organ] = 2.0 * inter / denom
    return per_organ


def segmentation_loss(seg_logits, target_ids, dice_weight: float = 1.0):
    """把辅助分割头的 logits 抬到输入分辨率后算 ``CE + dice_weight · (1 - Dice)``。

    Args:
        seg_logits: ``[B, T, K+1, h, w]``，模型输出的低分辨率 logits（融合图尺寸）。
        target_ids: ``[B, T, H, W]`` 的类别图，来自 :func:`segmentation_targets`。
        dice_weight: Dice 项的系数（``loss.seg_dice_weight``）。

    Returns:
        ``(total, ce, mean_dice, per_organ)``：``total = ce + dice_weight · (1 - mean_dice)``；
        ``ce`` 与 ``mean_dice`` 均为已 detach 的标量 Tensor（供日志 / 监控），``per_organ``
        是逐器官软 Dice 字典。

    Note:
        写成 ``1 - Dice`` 而不是 ``+Dice``：这个返回值会被加进**要最小化**的总损失，Dice 越大
        分割越好，所以必须取补；直接用 ``+Dice`` 会让“预测与 GT 重叠”变成负奖励。
        分割损失在**输入分辨率**上算，而不是在低分辨率特征图上：软腭、舌尖这类薄结构在
        16×16 上只占一两格，降采样后再算 CE 会把它们当成背景，Dice 也几乎不动。
        插值用双线性 + ``align_corners=False``（与项目内其它插值同一约定）。
    """
    n, t, classes, height, width = seg_logits.shape
    flat_logits = seg_logits.reshape(n * t, classes, height, width)
    flat_target = target_ids.reshape(n * t, target_ids.shape[-2], target_ids.shape[-1])

    if flat_logits.shape[-2:] != flat_target.shape[-2:]:
        flat_logits = F.interpolate(
            flat_logits,
            size=flat_target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    ce = F.cross_entropy(flat_logits, flat_target)
    probs = F.softmax(flat_logits, dim=1)
    mean_dice, per_organ = organ_dice_from_probs(probs, flat_target)
    total = ce + float(dice_weight) * (1.0 - mean_dice)
    return total, ce.detach(), mean_dice.detach(), per_organ


# ---------------------------------------------------------------------------
# 训练 / 验证循环
# ---------------------------------------------------------------------------

def _extra_modalities_on_device(batch, device):
    """取出可选模态（音频 / 几何量）并送到设备。

    Args:
        batch: 数据层产出的 batch 字典；含有哪些键由 ``data.modalities`` 与
            ``model.geometry.mode`` 决定。
        device: 目标设备。

    Returns:
        ``(audio, geometry)``：未请求的模态为 ``None``（模型会据此报错，缺键不该静默）。
    """
    audio = batch.get("audio")
    geometry = batch.get("geometry")
    return (
        audio.to(device, non_blocking=True) if audio is not None else None,
        geometry.to(device, non_blocking=True) if geometry is not None else None,
    )


def geo_fusion_norm(model) -> float:
    """``geo_fusion`` 权重的范数，用于观察几何支线到底长出来没有。

    Args:
        model: :class:`ImageOrganMultiheadClassifier`。

    Returns:
        权重范数（float）；本 run 没有几何支线时返回 ``NaN``，日志里据此区分「支线没开」
        与「支线开着但没学动」。

    Note:
        零初始化让第 0 步恒为 0：这个数字一直停在 0 就说明几何没被用上，是最廉价的诊断。
    """
    geo_fusion = getattr(model, "geo_fusion", None)
    if geo_fusion is None:
        return float("nan")
    return float(geo_fusion.weight.norm().item())


def train_one_epoch_organ(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    device,
    classification_task="",
    grad_clip=0.5,
    lambda_seg=0.5,
    seg_dice_weight=1.0,
    seg_target_shuffle=False,
):
    """一个 epoch：分类损失 + ``lambda_seg`` 倍分割损失，梯度裁剪与 OneCycleLR 同 baseline。

    Args:
        model: :class:`ImageOrganMultiheadClassifier`。
        loader: 训练 DataLoader；``batch["image"]`` 必须是带 mask 的 ``[B,T,3+4,H,W]``。
        criterion: ``BuildLoss`` 实例（只负责分类部分）。
        optimizer: :func:`build_optimizer_organ` 建出的优化器。
        scheduler: OneCycleLR；每步调用一次。
        device: 训练设备。
        classification_task: ``""`` 表示四头多任务，否则为单任务名。
        grad_clip: 梯度裁剪的 max_norm；``None`` 或非正数表示不裁剪。
        lambda_seg: 分割损失权重（``loss.lambda_seg``）。
        seg_dice_weight: Dice 项系数（``loss.seg_dice_weight``）。
        seg_target_shuffle: 为真时在 batch 内打乱 GT 类别图（E4 对照：确认增益真的来自 mask
            内容，而不是「多一个辅助任务」本身）。

    Returns:
        ``{"loss", "cls_loss", "acc", "seg_loss", "seg_ce", "seg_dice",
        "seg_dice_o{k}", 逐头 loss}``；``loss`` 是**总**损失（含分割项），``cls_loss`` 只含
        分类部分，``seg_loss`` 是乘 ``lambda_seg`` 的那一项（``CE + w·(1-Dice)``），因此
        ``loss ≈ cls_loss + lambda_seg · seg_loss``。

    Note:
        模型吃完整的 ``[B,T,3+4,H,W]``（内部只取前 3 通道），与推理期 ``[B,T,3,H,W]`` 走同一条
        前向路径——不要在训练循环里手工切成 3 通道，那会让两条路径的代码分叉。
        验证集 ``loss`` 只含分类部分（与 `img baseline` / kd 同一口径，保证选模与 loss 曲线
        可比），因此 train/val 的 ``loss`` 量级不相等。
        音频与几何量按 batch 里的键直接透传：模型建了哪条支线就必需哪个键，缺键在那里报错。
    """
    model.train()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_seg_loss = 0.0
    total_seg_ce = 0.0
    total_seg_dice = 0.0
    total_organ_dice = {organ: 0.0 for organ in range(1, NUM_ORGANS + 1)}
    organ_samples = {organ: 0 for organ in range(1, NUM_ORGANS + 1)}
    total_task_loss = {k: 0.0 for k in _TASK_LOSS_KEYS}
    total_acc = {"mean": 0.0}
    n = 0

    for batch in tqdm(loader, desc="train", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        labels = move_labels_to_device(batch["labels"], device)

        # 分割目标来自同一帧的 mask 通道；打乱开关只为 E4 对照服务
        target_ids = segmentation_targets(image)
        if seg_target_shuffle:
            perm = torch.randperm(target_ids.size(0), device=target_ids.device)
            target_ids = target_ids[perm]

        optimizer.zero_grad(set_to_none=True)

        audio, geometry = _extra_modalities_on_device(batch, device)
        outputs = model(
            image,
            classification_task=classification_task,
            audio=audio,
            geometry=geometry,
        )
        loss_dict = criterion(
            logits=outputs["logits"],
            labels=labels,
            visual_flat=outputs.get("pooled_embedding"),
            audio_flat=None,
            classification_task=classification_task,
        )
        cls_loss = loss_dict["loss"]

        seg_total, seg_ce, seg_dice, per_organ = segmentation_loss(
            outputs["seg_logits"], target_ids, dice_weight=seg_dice_weight
        )
        loss = cls_loss + float(lambda_seg) * seg_total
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
        total_cls_loss += cls_loss.item() * bs
        total_seg_loss += (
            float(seg_ce) + seg_dice_weight * (1.0 - float(seg_dice))
        ) * bs
        total_seg_ce += float(seg_ce) * bs
        total_seg_dice += float(seg_dice) * bs
        for organ, dice in per_organ.items():
            total_organ_dice[organ] += float(dice) * bs
            organ_samples[organ] += bs
        for k in _TASK_LOSS_KEYS:
            if k in loss_dict:
                total_task_loss[k] += loss_dict[k].item() * bs
        batch_acc = compute_accuracy(outputs["logits"], labels, classification_task)
        for k in batch_acc:
            total_acc.setdefault(k, 0.0)
            total_acc[k] += batch_acc[k] * bs
        n += bs

    result = {
        "loss": total_loss / n,
        "cls_loss": total_cls_loss / n,
        "acc": {k: v / n for k, v in total_acc.items()},
        # seg_loss 是**乘 lambda_seg 的那一项**（CE + w·(1-Dice)），所以
        # loss ≈ cls_loss + lambda_seg · seg_loss，日志里三项能对上；seg_ce 单列供看趋势
        "seg_loss": total_seg_loss / n,
        "seg_ce": total_seg_ce / n,
        "seg_dice": total_seg_dice / n,
    }
    # 逐器官 Dice：按**样本数**加权（与 seg_dice 同口径，不能按 batch 数除）；该器官在本
    # epoch 一次都没出现时记 NaN，图里才看得出「没有信号」
    for organ in range(1, NUM_ORGANS + 1):
        seen = organ_samples[organ]
        result[f"seg_dice_o{organ}"] = (
            total_organ_dice[organ] / seen if seen else float("nan")
        )
    result.update({k: v / n for k, v in total_task_loss.items()})
    # 几何支线强度：只进日志，不参与选模（与 seg_dice 同口径）
    result["geo_fusion_norm"] = geo_fusion_norm(model)
    return result


@torch.no_grad()
def evaluate_segmentation(
    model,
    loader,
    device,
    classification_task="",
    max_batches: int = 50,
):
    """验证期分割质量：前 ``max_batches`` 个 batch 上的逐器官硬 Dice。

    Args:
        model: :class:`ImageOrganMultiheadClassifier`；内部切 ``eval()``，不负责切回训练态。
        loader: 验证 DataLoader（验证集已全局打乱，取前几批即随机子集）。
        device: 推理设备。
        classification_task: 传给模型的分类任务名（只影响分类头，不影响分割头）。
        max_batches: 最多看多少个 batch；``<= 0`` 表示全量（长验证集上会明显变慢）。

    Returns:
        ``{"seg_dice_hard": float, "seg_dice_o{k}": float, "seg_batches": int}``：
        ``seg_dice_hard`` 是逐器官硬 Dice 的均值（出现过的器官才参与），``seg_dice_o{k}`` 是单个
        器官的硬 Dice；某器官在抽样 batch 里没出现时该键为 NaN（不是 0——0 会被误读成「分割
        全错」）。

    Note:
        这是**监控**指标，不参与选模：选模仍是验证集四头 macro-F1 的未加权平均（与其它
        流水线统一）。验证集带 GT mask 的前提是 ``data.modalities.val`` 含 ``mask``（缺省继承
        train）。

        训练期日志里的 ``seg_dice``（无后缀）是**软** Dice，只用来看损失趋势；这里的是
        ``argmax`` 后的**硬** Dice，两者不可混着比（名字也不同，以免读图时误判）。
        音频/几何量必须一并传入：带音频支线的模型在缺 ``audio`` 时会直接报错。
    """
    model.eval()
    per_organ_sum = {organ: 0.0 for organ in range(1, NUM_ORGANS + 1)}
    organ_batches = {organ: 0 for organ in range(1, NUM_ORGANS + 1)}
    n_batches = 0

    for batch in tqdm(loader, desc="val-seg", leave=False):
        if max_batches > 0 and n_batches >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        target_ids = segmentation_targets(image)

        audio, geometry = _extra_modalities_on_device(batch, device)
        outputs = model(
            image,
            classification_task=classification_task,
            audio=audio,
            geometry=geometry,
        )
        seg_logits = outputs["seg_logits"]
        n, t, classes, height, width = seg_logits.shape
        flat_logits = seg_logits.reshape(n * t, classes, height, width)
        flat_target = target_ids.reshape(n * t, target_ids.shape[-2], target_ids.shape[-1])
        if flat_logits.shape[-2:] != flat_target.shape[-2:]:
            flat_logits = F.interpolate(
                flat_logits,
                size=flat_target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        pred_ids = flat_logits.argmax(dim=1)

        for organ, dice in organ_dice_from_ids(pred_ids, flat_target).items():
            per_organ_sum[organ] += dice
            organ_batches[organ] += 1
        n_batches += 1

    result = {"seg_batches": n_batches}
    present = []
    for organ in range(1, NUM_ORGANS + 1):
        seen = organ_batches[organ]
        value = per_organ_sum[organ] / seen if seen else float("nan")
        result[f"seg_dice_o{organ}"] = value
        if seen:
            present.append(value)
    result["seg_dice_hard"] = float(np.mean(present)) if present else float("nan")
    return result


@torch.no_grad()
def evaluate_organ(model, loader, criterion, device, classification_task="", name="val"):
    """验证循环：返回 loss / cls_loss / 逐头 loss / 准确率，以及整集累积的 macro-F1。

    Args:
        model: :class:`ImageOrganMultiheadClassifier`；内部切 ``eval()``，不负责切回训练态。
        loader: 验证 DataLoader；迭代顺序即传入 DataFrame 的行序。
        criterion: :class:`BuildLoss` 实例（只算分类部分）。
        device: 推理设备。
        classification_task: 空串表示四头多任务，否则为单任务名。
        name: tqdm 进度条前缀。

    Returns:
        ``{"loss", "cls_loss", "acc", "f1", ...逐头 loss}``；``f1`` 为
        ``{<task>: macro_f1, "mean": 四头未加权平均}``。

    Note:
        与 ``train_img_baseline.evaluate`` 逐行对齐，唯一差别是额外把音频与几何量传给模型。
        **不能直接用 baseline 那个**：它只传 ``image``，带音频支线的模型要么报错，要么（若
        支线被设为可选）静默变成一个“只靠图像”的验证指标，而它正是选模依据。
        ``loss`` 与 ``acc`` 按样本数加权，``f1`` 必须整集累积后算一次（逐 batch 平均会让
        小类别被重复计权）。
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
        labels = move_labels_to_device(batch["labels"], device)

        audio, geometry = _extra_modalities_on_device(batch, device)
        outputs = model(
            image,
            classification_task=classification_task,
            audio=audio,
            geometry=geometry,
        )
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


def _read_seg_cfg(config):
    """读取分割损失相关配置（缺失时用代码默认值）。

    Args:
        config: 完整训练配置。

    Returns:
        ``{"lambda_seg", "seg_dice_weight"}``：前者默认 0.5（计划里的经验起点），后者默认 1.0。

    Note:
        ``seg_dice_weight`` 作用于 ``(1 - Dice)`` 项，所以它是「把 Dice 往 1 推」的正系数；
        写入日志时以 ``seg_ce`` 与 ``seg_dice`` 分开记录，便于判断是 CE 还是 Dice 在主导。
    """
    loss_cfg = config.get("loss", {})
    return {
        "lambda_seg": float(loss_cfg.get("lambda_seg", 0.5)),
        "seg_dice_weight": float(loss_cfg.get("seg_dice_weight", 1.0)),
    }


def main():
    """训练入口：解析 ``--config`` 指定的 YAML 并执行完整交叉验证流程。

    副作用：在 ``paths.checkpoint_dir`` 写 ``best_model*.pt``，在 ``paths.log_dir`` 下创建
    运行目录（同名目录已存在会被删除重建，见 ``utils/logger.py``）。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/img_organ_ResNet50.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    classification_task = data_cfg.get("classification_task", "") or ""
    grad_clip = train_cfg.get("grad_clip", 0.5)
    if classification_task == "vowel_backness":
        # 与其它流水线同一条限制：该头是多标签 BCE，F1 收集走单标签 argmax 会给出错误的 macro-F1
        raise ValueError(
            "classification_task='vowel_backness' 不支持 F1 选模：该头是多标签 BCE，"
            "请留空（多任务）或改用 manner/place/voicing。"
        )

    # 分割 GT 从 ``image`` 的后 4 通道还原：``data.add_mask`` 为假时根本没有 GT，训练无从谈起
    if not resolve_add_mask(config):
        raise ValueError(
            "img_organ 需要 data.add_mask: true：分割损失的目标是从 image 后 4 个通道"
            "（器官 one-hot）还原的，add_mask 为假时训练无从谈起"
        )

    # 模态按模型开关自检：train/val 恒需 mask（分割 GT），eval 的 mask 只由几何支线引入
    check_pipeline_modalities(
        config,
        resolve_organ_required_modalities(config),
        "train_img_organ.py",
    )

    seg_cfg = _read_seg_cfg(config)
    seg_dice_weight = seg_cfg["seg_dice_weight"]
    lambda_seg = seg_cfg["lambda_seg"]
    seg_eval_batches = int(train_cfg.get("seg_eval_batches", 50))
    seg_target_shuffle = bool(train_cfg.get("seg_target_shuffle", False))

    model_params = resolve_organ_model_params(config, classification_task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- logger ----
    logger = TrainingLogger(
        log_dir=config["paths"]["log_dir"],
        config=config,
        config_path=args.config,
    )
    deployable = model_params["audio"] is None and model_params["geometry"]["mode"] == "none"
    logger.info(
        f"Pipeline: {PIPELINE_NAME}"
        + ("（训练期 mask 只做分割监督，推理只用图像）" if deployable else
           "（教师模式：推理也要音频/几何量，指标不可与可部署流水线并列比较）")
    )
    logger.info(f"Config loaded from {args.config}")
    logger.info(f"Using device: {device}")

    # ---- data ----
    train_val_df, _test_sets = make_train_test_split(config)
    logger.info(
        f"unseen_speakers={data_cfg.get('unseen_speakers')} "
        f"unseen_task_types={data_cfg.get('unseen_task_types')}"
    )

    n_splits = data_cfg.get("n_splits", 5)
    train_folds = resolve_train_folds(data_cfg, n_splits)
    num_epochs = train_cfg.get("epochs", 10)
    seed = int(data_cfg.get("seed", 42))
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Image encoder: {model_params['model_name']}, "
        f"freeze_layers: {model_params['freeze_layers']}"
    )
    logger.info(
        f"Multi-scale fusion: 层={list(model_params['ms_layers'])} "
        f"fusion_dim={model_params['ms_fusion_dim']}（器官 pooling 的输入就是这张融合图）"
    )
    logger.info(
        f"Organ head: pooling={model_params['organ_pooling']} "
        f"detach_maps={model_params['detach_maps']} eps={model_params['organ_eps']} "
        f"names={list(model_params['organ_names'])}"
    )
    # 音频/几何支线的结构摘要：同名实验可能因开关不同而完全不可比，日志必须能回溯
    fusion_cfg = model_params["organ_fusion"]
    if fusion_cfg["enabled"]:
        logger.info(
            f"Audio fusion: fusion_type={fusion_cfg['fusion_type']} "
            f"fusion_dim={fusion_cfg['fusion_dim']} "
            f"backbone={model_params['audio']['backbone'].get('model_name')} "
            f"freeze_transformer_layers="
            f"{model_params['audio']['backbone'].get('freeze_transformer_layers', 0)}"
        )
    else:
        logger.info("Audio fusion: 关闭（model.organ_fusion.enabled=false）")
    geo_cfg = model_params["geometry"]
    if geo_cfg["mode"] == "fuse":
        logger.info(
            f"Geometry: mode=fuse feature_dim={geo_cfg['feature_dim']} "
            f"hidden_dim={geo_cfg['hidden_dim']} velocity={geo_cfg['velocity']} "
            f"dist_topk={geo_cfg['dist_topk']}（零初始化残差加在融合特征上）"
        )
    else:
        logger.info(f"Geometry: mode={geo_cfg['mode']}（无几何支线）")
    logger.info(
        "Modalities: "
        + ", ".join(
            f"{phase}={sorted(resolve_modalities(data_cfg, phase))}"
            for phase in ("train", "val", "eval")
        )
    )
    logger.info(
        f"Seg loss: lambda_seg={lambda_seg} seg_dice_weight={seg_dice_weight} "
        f"seg_eval_batches={seg_eval_batches} seg_target_shuffle={seg_target_shuffle}"
    )
    logger.info(f"Temporal encoder: {model_params['temporal_type']}")
    logger.info(f"Classification task: {classification_task or 'multi-task'}")
    logger.info("Checkpoint select metric: val F1 mean（四头 macro-F1 的未加权平均）")
    logger.info("Val shuffle seed: data.seed + fold_id")
    logger.info(f"Cross-validation: {n_splits} folds, {num_epochs} epochs each")
    logger.info(f"Global seed: {seed}（每折使用 seed + fold_id）")
    if train_folds is None:
        logger.info(f"train_fold: 留空，跑全部 {n_splits} 折")
    else:
        logger.info(f"train_fold: 只跑折 {sorted(train_folds)}（共 {n_splits} 折）")

    log_model_params(logger, "ImageOrganMultiheadClassifier", model_params)

    global_best_f1 = float("-inf")
    global_best_ckpt_path = None

    for fold, (train_idx, val_idx) in enumerate(get_fold_indices(train_val_df, config)):
        fold_id = fold + 1
        if train_folds is not None and fold_id not in train_folds:
            continue
        set_seed(seed + fold_id)
        logger.info(f"{'=' * 60}")
        logger.info(f"Fold {fold_id}/{n_splits}")
        logger.info(f"{'=' * 60}")

        train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
        logger.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

        # val 走 data.modalities.val（本流水线声明了 mask，分割 Dice 才能算）
        train_loader = create_dataloader(train_df, config, train=True, phase="train")
        val_loader = create_dataloader(
            shuffle_val_dataframe(val_df, seed + fold_id),
            config,
            train=False,
            phase="val",
        )

        # ---- model ----
        model = ImageOrganMultiheadClassifier(**model_params).to(device)

        # ---- loss & optimizer & scheduler ----
        class_weights = get_class_weights(train_df, config)
        bce_pos_weight = get_bce_pos_weight(train_df, config)
        criterion = build_loss_from_config(
            config, device, class_weights=class_weights, bce_pos_weight=bce_pos_weight,
        )

        optimizer = build_optimizer_organ(model, config, logger=logger)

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

        for epoch in range(num_epochs):
            train_log = train_one_epoch_organ(
                model,
                train_loader,
                criterion,
                optimizer,
                scheduler,
                device,
                classification_task=classification_task,
                grad_clip=grad_clip,
                lambda_seg=lambda_seg,
                seg_dice_weight=seg_dice_weight,
                seg_target_shuffle=seg_target_shuffle,
            )

            _lr_lookup = {group["name"]: group["lr"] for group in optimizer.param_groups}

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
                f"(cls={train_log['cls_loss']:.3f} "
                f"seg={train_log['seg_loss']:.3f} "
                f"dice={train_log['seg_dice']:.3f}) "
                f"acc={train_log['acc']['mean']:.3f}"
            )
            # 几何支线强度：无支线时是 NaN，直接不打印（不占日志宽度）
            if not np.isnan(train_log["geo_fusion_norm"]):
                log_msg += f" | geo|W|={train_log['geo_fusion_norm']:.4f}"

            if epoch % 5 == 0 or epoch == num_epochs - 1:
                val_log = evaluate_organ(
                    model, val_loader, criterion, device,
                    classification_task=classification_task, name="val",
                )
                val_seg = evaluate_segmentation(
                    model,
                    val_loader,
                    device,
                    classification_task=classification_task,
                    max_batches=seg_eval_batches,
                )
                # 分割监控只进日志，不进选模：选模口径与其它流水线严格一致
                val_metrics = {**val_log, **val_seg}
                val_metrics.pop("seg_batches", None)

                logger.log_metrics(
                    fold_id=fold_id,
                    epoch=epoch,
                    phase="validation",
                    metrics=val_metrics,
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
                val_cls_loss = val_log.get("cls_loss", val_log["loss"])
                log_msg += (
                    f" | val L={val_log['loss']:.3f} "
                    f"acc={val_log['acc']['mean']:.3f}"
                    f" | val f1={f1['mean']:.4f} "
                    f"(manner={f1.get('manner', 0.0):.4f} place={f1.get('place', 0.0):.4f} "
                    f"voicing={f1.get('voicing', 0.0):.4f} "
                    f"vowel_backness={f1.get('vowel_backness', 0.0):.4f})"
                    f" | val dice={val_seg['seg_dice_hard']:.3f} "
                    f"({val_seg['seg_batches']} batches)"
                )

                logger.info(log_msg)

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
