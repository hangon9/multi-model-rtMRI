# AGENTS.md

Read the [Research plan](Research_plan.md) first — it contains the core project guide, dataset description, architecture overview, and evaluation plan. This document is a quick reference for the codebase.

Multi-modal real-time MRI (rtMRI) speech articulography research project — frame-level phonological feature classification from rtMRI video. 
Two multimodal designs coexist:
- **Contrastive pipeline**: audio is a training-time teacher only; **inference uses only the image branch**.
- **Multimodal fusion pipeline** (`train_multimodal_fusion.py`): image **and** audio are both used at training **and** inference time.

## Notes

- Using simplified Chinese for conversation and comments.
- Do not run whole train and interference pipelines on this machine. If needed, tell the user to run on HPC. This machine is for code development and small-scale testing only.
- The configs and checkpoints are unreliable and didn't use or generate by real experiments, do not use them for resoning and evaluation.
- Except for the audio only and image only baselines, functions from all other pipelines CANNOT be introduced by other pipelines. **例外（共享组件）**：`multimodal_fusion.{AudioBranch,FusionModule}`、`fusion_blocks.{CrossAttentionFusion,MBTFusion}`、`img_geo_model.{resolve_geometry_config,build_geometry_encoder,apply_geo_mode}` 视为共享组件，任何流水线可以 import；仍然禁止的是 `img_mask_model`（oracle 上界）、`contrastive_model`、`multi_distill_teacher`，以及 `train_*.py` 之间的函数引入。

## Quick start

- **Environment**: conda env `rtmri` (activated in terminal). Core deps: `torch==2.5.1+cu121`, `torchaudio`, `torchvision`, `transformers`, `monai`, `scikit-learn`, `PyYAML`, `matplotlib`, `pandas`.
*use 'conda activate rtmri' before running python scripts in this project*
- **Run all commands from the repo root** (`f:\schoolworks\FAU\ss26\mt\multi-model-rtMRI`) — code uses relative paths like `data/`, `checkpoints/`, `logs/`.
- Train image baseline: `python train_img_baseline.py --config configs/img_baseline_config.yaml`
- Train audio baseline: `python train_wav_baseline.py --config configs/wav_baseline_config.yaml`
- Train contrastive model: `python train_contrast.py --config configs/contrast_baseline_config.yaml`(teacher defaults to `hpc/audio_only_best_model.pt`; set `model.audio_branch.checkpoint` to `null` to fall back to the yaml structure + HF-pretrained backbone)
- Train multimodal fusion: `python train_multimodal_fusion.py --config configs/multimodal_fusion_concat.yaml` (`fusion_type` ∈ concat | gated | cross_attention | mbt)
- Train distillation (fusion teacher → img student): `python train_distill.py --config configs/distill_img_ResNet50_logit.yaml`（必须先在 `distill.teacher_ckpt` 填教师 ckpt 目录）
- Train img_organ (训练期 mask 分割监督 → 推理只用图像): `python train_img_organ.py --config configs/img_organ_ResNet50.yaml`（要求 `data.modalities` 的 train/val 含 `mask` + `model.image_encoder.multi_scale.enabled: true`）
  - 教师模式（不可部署，推理也要音频/几何量，为蒸馏提供上界）: `configs/img_organ_audio_geo_ResNet50.yaml`（图像 + 音频 + 几何量）、`configs/img_organ_audio_ResNet50.yaml`（无几何量）、`configs/img_organ_geo_ResNet50.yaml`（无音频）。见 `docs/plans/img_organ_audio_geo_plan.md`
- Build frame cache (阶段 B，可选加速): `python -m data.build_frame_cache --dataset annot16 --csv data/USC-annot-16/DataFrame-annot-16.csv --out data/USC-annot-16/frame_cache_s128 --image-size 128 --modalities image mask audio --workers 8 [--dry-run] [--verify 200]`
  - TIMIT：`--dataset timit --root data/USC-TIMIT --out data/USC-TIMIT/frame_cache_s128 --subjects f1`
  - 构建完在 config 里写 `data.frame_cache: <out>`（TIMIT 跨域评估写 `data.timit_frame_cache`）；置 `null` 即回到 PNG 路径。
  - 带几何支线（`model.geometry.mode != "none"`）再加 `--geometry --mask-values 1 2 3 4`（灰度值必须等于 config 的 `data.mask_values`；`dist_topk` 不一致就加 `--geometry-topk`），几何量从 22.7 → 3.1 ms/样本。
- Train img_mask 的三个几何模式（E1 / G0 / E2，均由 `train_img_mask.py` 训练）：
  - E1 对照: `python train_img_mask.py --config configs/img_mask_oracle_ResNet50.yaml`
  - G0 只用几何量（`mode: "only"`）: `python train_img_mask.py --config configs/img_geo_only_ResNet50.yaml`
  - E2 图像+mask+几何支线（`mode: "fuse"`）: `python train_img_mask.py --config configs/img_mask_geo_fuse_ResNet50.yaml`
  - E2' 图像+几何量（mask 只用来算几何量，`data.add_mask: false`）: `python train_img_mask.py --config configs/img_geo_fuse_image_ResNet50.yaml`
  - 三者都要求三阶段的 `data.modalities` 都含 `mask`（`train/val/eval: [image, mask]`）；`mode != "none"` 还要求 `model.geometry` 块存在
- Evaluate: `python -m src.eval.evaluate --checkpoint checkpoints/best_model.pt --log-dir logs/<experiment>_<YYYYMMDD_HHMMSS>`
  - `--no-frame-cache`：忽略 ckpt 里的整句帧缓存路径（路径来自训练机器，换机器 / 缓存已删时用）。
  - `--eval-folds`: compare per-fold checkpoints (`checkpoints/best_model_fold_{1..5}.pt`).
  - `--eval-folds` 只对比 `data.train_fold` 中列出的折（未列出时对比全部已发现折），避免历史遗留折 checkpoint 干扰。
  - `--skip-inference`: reuse cached `raw/results.pkl` instead of re-running inference.
  - `--eval-sets`: 选测试集，取值 ∈ {`unseen_speaker`,`unseen_task`,`unseen_both`,`timit`}；**默认仍是前三个**（不加参数行为与以前一致）。
  - `--timit-root`（默认 `data/USC-TIMIT`，需含 `labels/ images/ audios/`，缺失在启动时 `parser.error`）、`--timit-subjects`（只评估指定被试目录，如 `f1`）。跨域结果写到 `eval/timit/`，结构同 `unseen_*`；换 root/被试会让 `raw/results.pkl` 缓存作废。
  - `timit` 模式下 `plot_task_prf1*` 不画论文 in-domain macro F1 参考线（不可比）。
  - 只跑跨域：`--eval-sets timit --timit-subjects f1`（不传 `--timit-subjects` 即全部 10 位被试 ≈ 303,055 帧 × 折数，只适合 HPC）。
  - Loss 曲线按 pipeline 自动分化（`visualize.resolve_plot_family` 读 ckpt config 判定）：所有 pipeline 出
  - 图集：**所有 pipeline** 都出 `all_folds_val_loss.png` + `fold{N}_head_loss.png` + `fold{N}_f1.png` +
    `all_folds_f1.png`；除 kd 外还出 `fold{N}_loss.png`；contrast / kd 另出
    `fold{N}_loss_components.png`（kd 为 cls/kd/kd_feat/total 四格）；**img_organ** 额外出一套
    `fold{N}_seg_dice_hard.png`（验证集硬 Dice 走势：主线 = 逐器官均值，细虚线 = 每个器官，
    图例用真实器官名 tongue / velum / upper_lips / lower_lips 并附灰度值；
    由日志里是否有 `seg_dice_hard` 决定，其它 pipeline 不受影响）。
  - best epoch 竖线**只画在 F1 图**上（取自 ckpt 的 `epoch`，缺失时退回 `val_f1_*` 逐 epoch 均值 argmax）；
    loss 图不标 best epoch。`fold{N}_seg_dice_hard.png` 上也有竖线，那是“被 F1 选中的 epoch”
    （选模不看 Dice，图例已写明），不是 Dice 最优 epoch。旧 run 的 `metrics.jsonl` 无 `f1` 字段 →
    只告警、不出 F1 图。
  - 跑完所有 `--eval-sets` 后额外产出 `eval/figures/heads_test_set_performance.png` +
    `eval/metrics/heads_test_set_summary.json`：x 轴四个头 + `overall`，按测试集分组，
    每个柱用**它自己的**跳折标准差作误差线（ddof=0）；单独某柱不足 2 折时只该柱不画误差线，
    整张图 1 折时全部不画（y 轴标题也会随之改写）。
    详见 `docs/plans/eval_loss_plots_by_pipeline.md`。

## Architecture overview — six pipelines

All training pipelines share the same data layer, gated heads, loss factory, and eval harness. **选模与验证集顺序（六条流水线统一）**：checkpoint 按**验证集四头 macro-F1 的未加权平均**（`val f1 mean`）选模（实现集中在 `src/eval/f1.py`，`train.select_metric` 已废弃，写了只告警）；ckpt 写 `select_metric="f1_mean"`、`best_select_value`=被选中 epoch 的 F1、`best_val_loss`=同一 epoch 的 `cls_loss`（保持 loss 量级以兼容推理/可视化）；验证集按 `data.seed + fold_id` 固定种子全局打乱（独立 RNG，不消耗全局流）。单任务 `vowel_backness` 被拒（多标签 BCE 与 argmax 口径不兼容）。详见 `docs/plans/f1_select_eval_rollout_plan.md`。

1. **Img-only pipeline** (`train_img_baseline.py`): MRI frame → ViT (`vit`/`ViT-Base`/`ResNet50`) → optional Conformer temporal encoder (multi-frame, center readout) → gated 4-head classifier. See `src/models/img_encoder.py`, `src/models/img_only_model.py`.
2. **Audio-only pipeline** (`train_wav_baseline.py`): frozen HF `Wav2Vec2`/`HuBERT`/`XLSR` → AttentionPooling or Conformer → gated classifier. See `src/models/audio_ssl_encoder.py`, `src/models/audio_only_model.py`.
3. **Contrastive pipeline** (`train_contrast.py`): `ContrastImageBackbone` (own implementation in `src/models/contrastive_model.py`, layer order identical to `ImageMultiheadClassifier`) + frozen audio teacher `ContrastAudioTeacher` → two `ProjectionHead`s (`contrast.visual_proj` / `contrast.audio_proj`) → InfoNCE/cosine alignment loss added to the gated 4-head classification loss. The teacher comes from a wav-baseline checkpoint (`model.audio_branch.checkpoint`, supports a directory, a file, or a `{fold}` placeholder — each fold auto-picks `best_model_fold_{fold}.pt` and falls back to `best_model.pt` with a warning); without any checkpoint it falls back to the yaml-config structure with HF-pretrained backbone weights. Audio is a training-time teacher only, **inference uses only the image backbone** (`inference_only=True` skips the teacher entirely). `model.contrast.enabled: false` degenerates to the image-only baseline (`image_branch.*` loads into `ImageMultiheadClassifier` verbatim). `model.contrast.position` ∈ {post_temporal, pre_temporal} selects whether alignment happens after or before the image temporal encoder. `src/models/contrastive_model.py` deliberately does not import `multimodal_fusion.py`. See `src/losses/contrast_losses.py`. InfoNCE 负样本来自 batch 内，因此验证集打乱对 `contrast_loss`/`contrast_acc_*` 尤其关键。详见 `docs/plans/contrast_val_shuffle_f1_select_plan.md`。
4. **Multimodal fusion pipeline** (`train_multimodal_fusion.py`): `ImageBranch` + `AudioBranch` → fusion module → gated 4-head classifier. `model.fusion.fusion_type` ∈ {concat, gated, cross_attention, mbt}. **Unlike contrast, both image and audio are used at inference.** 可选 `model.audio_modality_dropout`（训练期把音频换成可学习 null 表征）与 `model.ogm_ge`（训练期 OGM-GE 梯度调制：按模态贡献差异压制占优一侧的编码器梯度 + GE 高斯噪声）。See `src/models/multimodal_fusion.py`, `src/models/fusion_blocks.py`, `docs/plans/OGM_GE.md`.
5. **Distillation pipeline** (`train_distill.py`): frozen fusion teacher (**per-fold** `best_model_fold_{n}.pt`, same fold as the student) → img-only student, gated 4-head classifier. `distill.mode` ∈ {`logit`, `logit_feat`}; `distill.teacher_ckpt` may be a directory / `best_model.pt` / a `{fold}` template. Data fields `window_frames`/`fps`/`audio_sample_rate`/`img_size` are **inherited from the teacher ckpt config**; the CV pool fields (`unseen_*`, `n_splits`, `dataset`, `classification_task`) are asserted equal. Inference needs the image branch only. See `src/models/multi_distill_teacher.py`, `src/losses/distill_loss.py`.
6. **Img + 器官 mask 分割监督 pipeline** (`train_img_organ.py`): 多尺度融合图 (`MultiScaleFusion.fuse_map`) → 辅助 5 类分割头（背景 + 4 器官）→ softmax 软 mask → 器官 masked pooling → `[GAP(F), f_1..f_4]` 零初始化残差相加 → 时序模块 → gated 4-head classifier。**mask 只在训练期当监督**（`loss = cls_loss + lambda_seg·(CE + seg_dice_weight·(1 - Dice))`，`1 - Dice` 才是可最小化项），推理只用图像，模型自己预测软 mask（可部署；对照 oracle 的 `img_mask_oracle` 则推理也读真值 mask）。要求 `data.modalities` 的 train/val 含 `mask` + `data.add_mask: true`（分割 GT 从 image 后 4 通道还原）+ `model.image_encoder.multi_scale.enabled: true`（融合图是 pooling 的输入，关闭会启动即报错）；`model.organ.{organ_pooling,detach_maps,eps,names}`、`train.{lr_organ,seg_eval_batches,seg_target_shuffle}`、`loss.{lambda_seg,seg_dice_weight}` 是 organ 专属配置键。验证集 Dice 只进日志，不参与选模；验证集 `loss` 只含分类（与 kd 同口径），所以 train/val 的 loss 不可直接比大小。
   **两条可选支线**（默认全关，关闭时参数键与前向数值与改造前逐字相同）：`model.organ_fusion.{enabled,fusion_type,fusion_dim,dropout}` 打开**音频**（`AudioBranch` + `FusionModule`，concat → 2·fusion_dim、gated → fusion_dim，优化器组 `audio_branch.backbone.` / `audio_branch.*` / `fusion.`，学习率 `lr_audio_backbone` / `lr_audio_encoder` / `lr_fusion`）；`model.geometry.mode: "fuse"` 打开**几何量**（`GeometryEncoder` + 零初始化 `geo_fusion` 残差加在**融合特征**上，组 `geometry.`，学习率 `lr_geometry`）。两者都开即三模态教师，推理要音频 + 真值 mask，**不可部署**、不能与可部署流水线并列比较。验证循环用本脚本的 `evaluate_organ`（baseline 的 `evaluate` 只传 `image`，会让验证 F1 静默退化成图像指标）。See `src/models/img_organ_model.py`, `docs/plans/img_organ_plan.md`, `docs/plans/img_organ_audio_geo_plan.md`.

Shared across all pipelines:

- **Gated 4 heads**: manner (6), place (7, consonants only), voicing (2, consonants only), vowel_backness (3, multi-hot BCE). See `src/models/classifier.py`, `src/losses/loss_factory.py`.
- **Data**: `data/USCAnnot16Loader.py` (per-frame audio windows centered on frame timestamp; multi-frame image windows), `data/splits.py` (GroupKFold over subjects + unseen_speaker/unseen_task/unseen_both test sets). USC-TIMIT is **eval-only**, never in train/val: 它的 DataFrame 由 `data/timit_prepare.py` 汇总逐句标签 CSV 生成，图像由 `data/USCTIMITLoader.py`（继承 `USCAnnot16Dataset`，只换取邻帧与音频 LRU 缓存）读取，`create_timit_dataloader` 专供 `--eval-sets timit` 使用。

## Config conventions (`configs/*.yaml`)

- Top-level keys: `experiment_name`, `data`, `model`, `train`, `loss`, `paths`. Everything is YAML-driven.
- `data.classification_task`: `""` = multi-task (all 4 heads); otherwise one of `manner|place|voicing|vowel_backness`.
- `data.window_frames`: `1` = single-frame; `5` = multi-frame (image + audio share the window; must be odd).
- `data.phonemic_table` must point to `data/Phonemic_Table.xlsx`.
- 模态按需加载：`data.modalities.{train,val,eval}` 各自声明要读的模态（`image` / `audio` / `mask`），未声明的模态**不出现在 batch 里**（误访问即 `KeyError`），数据层也不为它付 I/O。解析入口 `data/splits.py::resolve_modalities(cfg_data, phase)`：`val` / `eval` 缺省继承 `train`；`mask` 必须与 `image` 同时请求（mask 是 image 的后 4 通道）；任一阶段含 `mask` 则 `mask_values` 必填（4 个器官灰度值，顺序即 one-hot 通道顺序）；`model.geometry.mode != "none"` 要求三阶段都含 `mask`。各流水线矩阵：img baseline `[image]`、wav baseline `[audio]`、contrast train/val `[image,audio]` + eval `[image]`、fusion 三阶段 `[image,audio]`、distill train `[image,audio]` + val/eval `[image]`、img_organ train/val `[image,mask]` + eval `[image]`（教师模式再按开关加 `audio`，几何开启时 eval 也含 `mask`；由 `train_img_organ.resolve_organ_required_modalities` 算，评估端 `_required_eval_modalities` 同口径）、img_mask oracle / E1 / G0 / E2 三阶段 `[image,mask]`。`create_dataloader(..., train=, phase=, modalities=)` 的 `phase` 决定读哪一块（`train=False` 缺省仍是 `eval`，训练脚本的验证 loader 必须显式传 `phase="val"`）；训练脚本启动时用 `check_pipeline_modalities` 自检，评估入口用 `src/eval/inference.py::_require_eval_modalities`（模型族 → 必需模态表，多余模态只告警）。边界帧裁剪只看 `window_frames`、与模态无关，否则 audio-only 与 image-only 的帧集合不同、指标不可对照。旧的 `data.train_mask` / `data.eval_mask` / `data.use_mask` 已废弃，只在读历史 config / ckpt 时按旧语义还原（`FutureWarning`）。
- mask 是否作为**像素通道**进网络：`data.add_mask: true|false`（缺省：`modalities` 任一阶段含 `mask` 则为 `true`，见 `data/splits.py::resolve_add_mask`）。它**只管拼不拼通道，不管读什么模态**（后者由 `data.modalities` 决定）：
  - `true`：通道数 = `len(data.mask_values)`（4），模型建 `mask_conv`；
  - `false`：图像只给 3 通道，模型不建 `mask_conv`（参数名与 img baseline 逐字相同）；`modalities` 里的 `mask` 仍会读——它是几何量的原料。

  模型通道数由 `resolve_mask_model_channels(config)` **派生**（`true` ⇒ `len(mask_values)`，`false` ⇒ 0），config 里**不再需要**（也不读）`model.image_encoder.mask_channels`。典型组合：`modalities` 三阶段 `[image, mask]` + `add_mask: false` + `mode: "fuse"` ⇒ **图像 + 几何量**（`configs/img_geo_fuse_image_ResNet50.yaml`）；`add_mask: false` + `mode: "none"` ⇒ mask 读了没人用，**只告警**并退化为 img baseline（`check_pipeline_modalities` 的多余模态告警）。模态契约：**缺必需模态 → 报错；多余模态 → 告警**（训练端 `check_pipeline_modalities`、评估端 `_require_eval_modalities` 同口径，`image_mask` 族的 mask 需求按 `add_mask or mode != "none"` 动态算）。
- 整句帧缓存（阶段 B，可选）：`data.frame_cache`（训练 / 评估）与 `data.timit_frame_cache`（只 `--eval-sets timit`）指向 `python -m data.build_frame_cache --out` 的产物，为 `null` / 缺省即走 PNG 路径。缓存内置 PNG 解码 + Resize / mask 缩放 / wav 解码，Dataset 输出与 PNG 路径**逐位相同**（含训练期增强：缓存分支不增减、不重排 RNG 调用）。配置了但目录不存在 / 缺 `meta.json` → 直接 `ValueError`，不静默回退；**改 `model.image_encoder.img_size` 或 `data.audio_sample_rate` 必须重建**（`FrameCache.check_compat` 启动期拦下）。`mask` 存原始灰度，改 `data.mask_values` 无需重建；但 `--geometry` 构建的几何量间定了 `mask_values` 与 `geometry_topk`（两者都会改变 22 维数值），不一致时 `check_compat` 直接报错。
- Image model: `model.image_encoder.model_name` ∈ {vit, ViT-Base, ResNet50}; `model.temporal.temporal_type` ∈ {none, conformer}.
- 多尺度旁路 `model.image_encoder.multi_scale.{enabled,layers,fusion_dim}`：适用于 img baseline / distill 学生 / img_organ / img_mask（`mode: none` / `fuse` 两种几何模式）/ fusion / contrast 的**图像编码器**，只支持 ResNet 系列（ViT 开启即抛 `NotImplementedError`；`mode: "only"`（G0）没有图像编码器，开启即抛 `ValueError`）。`layers: null` = 该系列默认 `[2, 4]`；融合特征在 `norm` 之前残差相加、输出维度不变。`train.lr_image_multiscale`（缺省 = `lr_classifier`）对应独立的 `image_multiscale` 优化器组（fusion/contrast 为 `image_branch.multiscale.*`，img_mask 为顶层 `multiscale.*`）。
- Audio model: `model.backbone.model_name` (HF id); `model.encoder.encoder_type` ∈ {attention, conformer}.
- LR groups: img → `lr_encoder`/`lr_temporal`/`lr_classifier`; wav → `lr_backbone`/`lr_encoder`/`lr_classifier`/`lr_global`.
- Loss: `loss.lambda_*` per task; `loss.contrast_loss_name` ∈ {null, cosine, info_nce/infonce/nt_xent}; `loss.contrast_loss_kwargs` (`temperature`, `mask_same_label`); `loss.use_class_weights: true`.
- Contrast model (`configs/contrast_post_temporal.yaml`): `model.contrast.{enabled,position,proj_dim,proj_hidden,dropout}`; `model.audio_branch.{checkpoint,freeze,cfg_from_checkpoint}` (`freeze` ∈ {all, backbone, none}; `checkpoint` may be a directory / file / `{fold}` template / `null` for the pretrained-only fallback — per-fold `best_model_fold_{fold}.pt` is auto-selected, with a warned fallback to `best_model.pt`); `train.{lr_contrast,drop_last}`（旧的 `select_metric` 已废弃，写了只会告警）；`model.contrast.enabled` and `loss.contrast_loss_name` must agree or startup raises. `configs/contrast_baseline_config.yaml` documents the removed token-projection (65→31) variant and no longer matches the code.
- Fusion extras (`configs/multimodal_fusion_*.yaml`): `model.audio_modality_dropout.enabled`（训练期音频模态 dropout）；`model.ogm_ge.{enabled,alpha,modulation_starts_epoch,modulation_ends_epoch,noise_scale_multiplier,min_kept_batch_size,modulation_target}`（训练期 OGM-GE 梯度调制，默认 `enabled: false`；`modulation_target: auto` 在 Adam/AdamW 上把 k 施加到分支 param-group lr，因为梯度缩放会被 Adam 的 `m/sqrt(v)` 归一化抵消；默认值只在 `train_multimodal_fusion.resolve_ogm_ge_cfg` 维护，模型不读该块）。
- 几何量 (`model.geometry.mode` ∈ {`"none"`, `"only"`, `"fuse"`}，只影响 `train_img_mask.py`，不要写 `off`——YAML 会解析成 `False` 并报错，见 `data.mask_geometry.resolve_geometry_mode`)：
  - `"none"`（E1）：batch 无 `geometry` 键、模型无几何参数，行为与旧 checkpoint 完全一致；
  - `"only"`（G0，`configs/img_geo_only_ResNet50.yaml`）：模型换成 `src/models/img_geo_model.py::GeometryOnlyClassifier`（不建 ResNet）；
  - `"fuse"`（E2，`configs/img_mask_geo_fuse_ResNet50.yaml`）：`ImageMaskMultiheadClassifier` 多一路几何编码器 + **零初始化**的 `geo_fusion` 残差投影（第 0 步与 E1 逐元素相同）。

  三者评估端都归 **`image_mask` 模型族**（实验名含 `mask` 或 `geo` 即可识别），具体建哪个类由 ckpt 里的 `mode` 决定，不单列 `image_geo` 族。

  其它几何键：`{dist_topk,smooth_kernel,velocity,hidden_dim,conv_layers,conv_kernel_size,conformer_layers,conformer_heads,conformer_kernel_size,dropout}` + `train.lr_geometry`。几何量由 `data/mask_geometry.py` 从**原尺寸** mask 算出（48 维 = 22 静态 + 22 速度 + 4 存在标志；`velocity: false` 时 26 维），因此 `mode != "none"` 要求 `data.modalities` 的**三阶段**都含 `mask`；几何编码器只定义一处（`img_geo_model.py`，`build_geometry_encoder`），`img_mask_model.py` 的 E2、`img_organ_model.py` 的 organ 变体与 `only` 共用它，构造实参统一由 `resolve_geometry_config` 解析。
- img_organ 的音频支线 (`model.organ_fusion.{enabled,fusion_type,fusion_dim,dropout}`，解析入口 `img_organ_model.resolve_organ_fusion_cfg`)：`enabled: true` 时必须有 `model.audio_backbone` / `model.audio_encoder`（键与 `multimodal_fusion_*` 同口径）；`fusion_type` ∈ {concat, gated}；`train.{lr_audio_backbone,lr_audio_encoder,lr_fusion}` 对应独立优化器组。评估端 `image_organ` 族的必需模态是**动态**的（音频看这个开关，`mask` 看 `model.geometry.mode`）。

## Conventions & pitfalls

- **Checkpoints**: `checkpoints/best_model.pt` (global best across folds) + `checkpoints/best_model_fold_{n}.pt`; saved dict contains `{fold, epoch, model_state_dict, optimizer_state_dict, best_val_loss, config}`. The contrast script additionally writes `select_metric="f1_mean"` (selection is the unweighted mean of the four heads' val macro-F1) plus `best_select_value` (= that epoch's F1) and `audio_checkpoint`; its `best_val_loss` holds the same epoch's val `cls_loss`, not an F1, so `visualize`/`inference` keep treating it as a loss. The contrast script omits `audio_branch.*` when the teacher is fully frozen (`freeze: all`) so the ~1.2 GB teacher is not duplicated per fold. Because every pipeline writes this same naming scheme, point `model.audio_branch.checkpoint` at a **different** directory than `paths.checkpoint_dir` — otherwise a rerun would load the contrast model's own fold checkpoints as the audio teacher.
- **Logs**: `logs/<experiment_name>_<YYYYMMDD_HHMMSS>/` with `training.log`, `metrics.jsonl` (primary source, has `fold_id` key), `config.yaml`. The run dir is **deleted and recreated** if it already exists.
- Comments and figures must be in **Chinese** (user preference). Plotting relevant could be in English.
- Labels are multi-hot rows in the DataFrame (Silence, Stop, …, Voiceless); the dataset derives per-head targets with gating — silence/vowel → `-100` (ignored) for place/voicing; vowel_backness is multi-hot BCE on vowel frames only.
- Class weights are computed at train time from the training fold (Silence ≈ 29% of data — severe imbalance).
- **Fusion ≠ contrast**: `AudioVisionFusionModel` requires **both** `image` and `audio` at inference (contrast is image-only). Eval family = `multimodal_fusion` — `src/eval/inference.py` maps concat/gated/cross_attn explicitly in `_EXPERIMENT_TO_FAMILY`; `mbt` is caught by the `"fusion"/"multimodal"` soft match.
- Fusion modules carry a class attribute `requires_sequence_input`: `FusionModule` (concat/gated) = `False` (pooled input); `CrossAttentionFusion`/`MBTFusion` = `True` (sequence input) — controls whether `AudioVisionFusionModel.forward` feeds pooled or seq-level features.
- ViT input: grayscale image duplicated to 3 channels.
- Audio window is centered on the frame timestamp (~66.67 ms at 15 fps / 16 kHz), not from 0.
- `train.data_augment.random_time_shift > 0` 时音频靠 `torch.roll` 跟随图像窗口平移：`roll(x, +s)` 是“内容延迟 s 个采样”，所以代码里传的是 `-s`（`USCAnnot16Loader._sample_shift` 返回的是窗口中心位移）。两个已知限制：`window_frames == 1` 时位移恰等于单帧采样数，roll 退化成整窗循环（音频实际不平移）；`window_frames > 1` 时滚出窗口的样本会从另一端绕回（窗口内 `|位移|/窗口长度` 的部分来自旧窗口边缘）。现行配置全为 `0`，未启用该增强。见 `_tmp_verify/test_shift_alignment.py`。
- All-ignored validation batch → NaN: the loss factory uses `reduction="sum"` + manual normalization to avoid it.
- Scheduler: OneCycleLR (`pct_start=0.3`, cosine anneal); validation every 5 epochs + last epoch; AdamW with separate decay/no-decay param groups per module.
- Keep fold-comparison eval (`--eval-folds`) separate from the single `best_model.pt` eval path.
- **USC-TIMIT 取帧不可复用 `create_dataloader`**：TIMIT 图像名是 `{stem}_{i}.png`（帧号不补零），基类 `_load_image_window` 的 `_(\d{4})_image\.png$` 正则匹配不上时 `re.sub` 会**静默原样返回**，5 帧窗口退化成重复中心帧。所以 `timit` 模式固定走 `create_timit_dataloader`，且 `USCTIMITDataset._frame_path` 匹配失败直接抛 `ValueError`。
- USC-TIMIT 数据实况（`data/USC-TIMIT`，10 位被试 f1–f5/m1–m5）：851 句可用、303,055 帧（图像∩标签 307,860 帧，再去掉 4,805 个全 0 标签行）；42 句整句跳过 —— 41 句在 `images/<subject>/` 下没有图像目录（f4 35 句 + m5 6 句，标签与 wav 都在），1 句（`m3_331_335`）连 wav 缺。标签行数常多于图像帧（13,676 帧无图，全在句尾，故按标签帧裁剪不会错位），图像多出 518 帧（永不采样）。标签 CSV 的 `Filename` 决定 `frame_idx`，行序不可信。模型只读 `labels/ images/ audios/` 三个子目录。
- USC-TIMIT 的 18 个标签全 0 的行默认丢弃（`argmax([0]*6)=0` 会被当 Silence 抬高占比），`data.timit_drop_unlabeled: false` 可关闭。图像存在性按**文件名**比对（不按帧号），保留帧区间内出现缺图帧则整句跳过（句中空洞会让多帧窗口读不存在的文件）。
- TIMIT 单句 wav ≈19s @20kHz，全量解码约 1GB：`USCTIMITDataset` 用 LRU 缓存（`data.timit_audio_cache_size`，默认 8 句），不要退回基类的永久缓存。

## Docs — link, don't duplicate

| Doc | Topic |
|---|---|
| `docs/Research_plan.md` | **Core project guide**: task, dataset, architecture, 3-stage roadmap, eval splits, reference metrics. Read first. |
| `docs/structure_from_paper.txt` | Paper pipeline diagram + extracted text. |
| `docs/evaluation_plan.md` | Eval system design (log format, checkpoint content, label structures). |
| `docs/gated_classifier_plan.md` | Gating design for the 4 heads. |
| `docs/conformer_integration_plan.md` | Conformer branch in the audio baseline. |
| `docs/multiframe_temporal_plan.md` | Multi-frame image temporal encoder (implemented 2026-08-04). |
| `docs/plans/contrast_update_plan.md` | Contrast model redesign (v2): audio-teacher loading/freezing, per-fold teacher auto-search, InfoNCE with false-negative masking, per-head param groups, eval/inference changes. |
| `docs/test_plan.md` | Shape/overfit test plan. |
| `docs/plans/distillation_plan.md` | Fusion → img distillation design: per-fold teacher (`src/models/multi_distill_teacher.py`), per-head KD + feature alignment (`src/losses/distill_loss.py`), `train_distill.py`, config inheritance/alignment rules, experiment matrix, test list. |
| `docs/plans/OGM_GE.md` | 多模态融合的 OGM-GE 梯度调制：单模态 logits 估计（`AudioVisionFusionModel.estimate_unimodal_logits`）、多任务置信度聚合（`compute_modality_confidence`）、系数/噪声公式、训练脚本接入点与消融计划。 |
| `docs/plans/timit_cross_domain_plan.md` | USC-TIMIT 跨域评估改造：`data/timit_prepare.py` + `data/USCTIMITLoader.py` + `--eval-sets/--timit-root`，TIMIT 仅测试集、训练链路零改动。 |
| `docs/plans/img_organ_plan.md` | `img_organ` 流水线（阶段 0 多尺度、阶段 0.5 mask 开关拆分、阶段 1~4 模型/训练/评估）+ `img_mask` oracle 对照与实验矩阵。 |
| `docs/plans/img_organ_audio_geo_plan.md` | `img_organ` + 几何量 + 音频的三模态教师改造：双支线结构（音频走 `FusionModule`、几何走零初始化残差）、模态矩阵、优化器分组、实验阶梯 T0–T9、蒸馏教师接口预留。 |
| `docs/plans/img_mask_geometry_plan.md` | 几何量支线设计：几何量定义（质心/面积/间距/速度/存在标志）、`data/mask_geometry.py`、`GeometryEncoder`，以及 G0（已实现，`mode: "only"`）/ E2（已实现，`mode: "fuse"`）的实验设计与判定准则。 |
| `docs/plans/modality_on_demand_plan.md` | 模态按需加载：`data.modalities` 取代 `train_mask` / `eval_mask`，三阶段解析、旧键兼容映射、数据集按需产出键、评估端模型族 → 必需模态表。 |
| `docs/plans/frame_cache_and_gpu_assemble_plan.md` | 数据加载加速：阶段 B（整句帧缓存，memmap）+ 阶段 C（uint8 传输 + GPU 组装，**未实现**）。阶段 B 已落地（`data/frame_cache.py` + `data/build_frame_cache.py` + 数据集缓存分支）。 |

## Results clearfication
Every result in the 'hpc' folder are the results of the experiments conducted on the HPC cluster. Other results outside the 'hpc' folder are the results of the experiments conducted on the local machine. DO NOT cofuse them.
