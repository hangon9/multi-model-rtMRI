import os
import re
import random
from pathlib import Path

import pandas as pd
import numpy as np

from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F
import torchaudio

from data.frame_cache import FrameCache, frame_key
from data.mask_geometry import (
    STATIC_DIM,
    frame_geometry,
    resolve_feature_cfg,
    window_geometry,
)
from data.slice_audio import extract_audio_segment


class USCAnnot16Dataset(Dataset):
    """
    Load USC-annot-16 dataset directly from a DataFrame CSV.
    All sample metadata (paths, labels, frame indices) are read from the CSV,
    eliminating filesystem scanning.

    ``use_mask=True`` 时额外把同一帧的器官分割 mask 读成 one-hot，拼在图像通道后面
    （``[3+4, H, W]``），供 ``img_mask_oracle`` 这条 oracle 上界流水线使用。mask 逻辑
    与数据源无关，因此 USC-TIMIT 子类只需覆盖四个命名规则类属性即可复用。

    给了 ``geometry_cfg`` 时还会多返回键 ``"geometry"``（``[T, 48]`` 的逐帧几何量，
    见 ``data/mask_geometry.py``）。几何量必须由 mask 推出，所以它与 ``mask`` 模态绑定。

    给了 ``frame_cache`` 时改从整句帧缓存（``data/frame_cache.py``）切窗口，不再逐个
    ``Image.open`` / 解码 wav；返回的张量与 PNG 路径**逐位相同**（含训练期的
    ``Random_Affine`` / ``random_time_shift`` / VTLP / pitch shift，因为缓存分支不增减、
    不重排任何 RNG 调用）。

    模态按需加载（``modalities``）：只读取被请求的模态，未请求的键不会出现在样本里。
    帧集合与模态无关——边界帧裁剪只看 ``window_frames``（图像窗口要能凑齐 T 帧），
    与音频无关：音频窗口在句首/句尾由 ``data/slice_audio.py`` 零填充合法存在。

    Attributes:
        modalities: 本实例要加载的模态集合，元素取自 ``{"image", "audio", "mask"}``。
            ``"mask"`` 表示图像带器官 one-hot 通道（后 4 通道）。
        use_mask: 即 ``"mask" in modalities``；保留旧属性名供子类与测试读取。由
            ``data/splits.py`` 按阶段解析后传入，本类不读配置。
        mask_values: ``use_mask=True`` 时的 4 个器官灰度值，顺序即 one-hot 通道顺序。
        geometry_cfg: ``model.geometry`` 配置块（或只含 ``dist_topk`` / ``smooth_kernel`` /
            ``velocity`` 的子字典）；``None`` 表示不算几何量。
        frame_cache: 整句帧缓存目录（``data.build_frame_cache --out``）；``None`` 表示
            走原始 PNG / wav 路径。目录不存在或参数对不上直接 ``ValueError``，不静默回退。
    """

    # 取邻帧用的文件名规则：类属性而非硬编码，USC-TIMIT 子类覆盖它们即可换命名习惯。
    # ``_IMG_*`` 供图像与 mask 共用的窗口读取使用；改写用 ``_rewrite_frame``（严格）或
    # 直接在旧路径里 ``sub``（保持历史行为）。
    _IMG_RE = re.compile(r"_(\d{4})_image\.png$")
    _IMG_FMT = "_{:04d}_image.png"
    _MASK_RE = re.compile(r"_(\d{4})_mask\.png$")
    _MASK_FMT = "_{:04d}_mask.png"

    def __init__(
        self,
        dataframe,
        untrained_subjects=None,
        untrained_tasks=None,
        image_size=128,
        target_sample_rate=16000,
        fps=15,
        window_frames=1,
        train=True,
        label_columns=None,
        cache_audio=True,
        data_augment: bool | dict | None = False,
        use_mask: bool = False,
        modalities=None,
        mask_values=None,
        mask_channels: bool = True,
        geometry_cfg=None,
        frame_cache=None,
    ):
        """扫描 df、裁剪边界帧、按需准备 mask LUT 与几何配置。

        Args:
            dataframe: 帧级 DataFrame，需含 ``subject`` / ``task`` / ``frame_idx`` /
                ``image_path`` / ``audio_path`` 与 18 个标签列。
            untrained_subjects / untrained_tasks: 需要从 df 中剔除的被试 / 任务；None 表示不删。
            image_size: 图像缩放后的边长；mask 也缩到同一尺寸。
            target_sample_rate: 波形重采样目标采样率（Hz）。
            fps: 帧率，用于把帧号换算成音频时间戳。
            window_frames: 图像 / 音频窗口覆盖的帧数，奇数；>1 时丢首尾越界帧（与模态无关）。
            train: True 时启用 data_augment（打乱由外层 DataLoader 负责）。
            label_columns: 标签列名与顺序；None 用默认 18 列。
            cache_audio: 是否永久缓存解码后的整段波形。
            data_augment: 布尔或字典形式的增强配置（键见 ``__getitem__`` 路径）。
            use_mask: 旧别名，只在没给 ``modalities`` 时生效。
            modalities: 要加载的模态集合，元素取自 ``{"image", "audio", "mask"}``；
                None 表示按旧语义（image + audio，``use_mask`` 为真时再加 mask）。
            mask_values: ``mask`` 在模态里时的 4 个器官灰度值，顺序即 one-hot 通道顺序。
            mask_channels: mask 是否拼成图像的 4 个通道。``False`` 时仍读 mask（算几何量与
                可审计性），但图像窗口只有 3 通道；要求 ``model.geometry.mode != "none"``，
                否则 mask 将成为“读了没人用”的纯开销（该约束在
                ``data/splits.py::resolve_mask_channels`` 里检查）。
            geometry_cfg: ``model.geometry`` 块；非 None 时要求模态含 ``mask``。
            frame_cache: 可选的整句帧缓存目录；非 None 时
                :meth:`_setup_frame_cache` 在建完 df 之后打开并核对它。

        Raises:
            ValueError: 缺必需列、``modalities`` 与 ``use_mask`` 矛盾、
                ``geometry_cfg`` 缺 ``mask`` 模态、``mask`` 缺 ``mask_values``，或帧缓存
                与本数据集参数不兼容。
            RuntimeError: 过滤 / 裁剪后没有任何样本。
        """
        self.df = dataframe.reset_index(drop=True)
        self.image_size = image_size
        self.target_sample_rate = target_sample_rate
        self.fps = fps
        self.window_frames = max(int(window_frames), 1)
        self.train = train
        self.cache_audio = cache_audio
        self.audio_cache = {}
        self.data_root = None
        # 整句帧缓存（阶段 B）：None 表示走原始 PNG / wav 路径；真正的打开放在构造器末尾，
        # 因为兼容性核对需要已过滤 / 已裁剪的 df
        self._frame_cache = None
        # 模态：给了 modalities 就以它为准；use_mask 只是没给 modalities 时的旧别名
        if modalities is None:
            self.modalities = frozenset(
                {"image", "audio"} | ({"mask"} if use_mask else set())
            )
        else:
            self.modalities = frozenset(modalities)
            # use_mask 的默认值是 False，不能据此判“矛盾”；只有显式要求 mask 才算冲突
            if use_mask and "mask" not in self.modalities:
                raise ValueError(
                    f"use_mask=True 但 modalities={sorted(self.modalities)} 不含 mask："
                    "mask 是否加载只由 modalities 决定"
                )
        # mask 输入开关就是「模态里有 mask」：mask 是 image 的后 4 通道，构建 LUT 需要
        # 整个 df（要派生 mask_path 列），所以真正的初始化放到末尾
        self.use_mask = "mask" in self.modalities
        # mask 像素通道（image 的后 4 通道）与“读 mask 文件”是两件事：后者是几何量的原料。
        # 缺 mask 时 mask_channels 无意义，归一为 False，免得下游误判成 7 通道。
        self.use_mask_channels = bool(mask_channels) and self.use_mask
        self.mask_values = list(mask_values) if mask_values else None
        self._mask_lut = None
        # 几何支线：几何量由 mask 推出，没有 mask 就没有输入，配置冲突必须早失败
        self.geometry_cfg = None
        if geometry_cfg is not None and not self.use_mask:
            raise ValueError(
                "geometry_cfg 需要模态里含 mask（几何量由器官 mask 推出）；"
                "请把 mask 加进 data.modalities 的对应阶段"
            )

        # Normalize aug config: bool → dict for backward compat
        if isinstance(data_augment, bool):
            self.aug_cfg = {
                "Random_Affine": data_augment,
                "random_time_shift": 2 if data_augment else 0,
                "VTLP": False,
                "pitch_shift": False,
            } if (data_augment and train) else {}
        elif data_augment and train:
            self.aug_cfg = data_augment
        else:
            self.aug_cfg = {}  

        # ------------------------------------------------------------------
        # 2. Validate required columns
        # ------------------------------------------------------------------
        required_cols = ["subject", "task", "frame_idx", "image_path", "audio_path"]
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Required column '{col}' not found in DataFrame")

        # ------------------------------------------------------------------
        # 3. Filter by subjects / tasks (optional)
        # ------------------------------------------------------------------
        if untrained_subjects is not None:
            self.df = self.df[~self.df["subject"].isin(untrained_subjects)]
        if untrained_tasks is not None:
            self.df = self.df[~self.df["task"].isin(untrained_tasks)]
        self.df = self.df.reset_index(drop=True)

        # ------------------------------------------------------------------
        # 4. Label columns
        # ------------------------------------------------------------------
        if label_columns is None:
            self.label_columns = [
                "Silence", "Stop", "Nasal", "Fricative", "Approximant",
                "Vowel", "Labial", "Dental", "Alveolar", "Postalveolar",
                "Palatal", "Velar", "Glottal", "Front", "Central", "Back",
                "Voiced", "Voiceless",
            ]
        else:
            self.label_columns = label_columns

        for col in self.label_columns:
            if col not in self.df.columns:
                raise ValueError(f"Label column '{col}' not found in DataFrame")

        # ------------------------------------------------------------------
        # 5. Transforms, per-subject-task max frame index & sanity check
        # ------------------------------------------------------------------
        self.image_transform = self._build_image_transform(
            train, self.aug_cfg.get("Random_Affine", False)
        )

        # Precompute max frame_idx per (subject, task) for clamping random shift
        # and for dropping boundary samples of the multi-frame image window.
        self._half = (self.window_frames - 1) // 2  # 0 for single frame
        self._max_frame = {}
        if self.aug_cfg.get("random_time_shift", 0) > 0 or self.window_frames > 1:
            grouped = self.df.groupby(["subject", "task"])["frame_idx"]
            self._max_frame = grouped.max().to_dict()

        # 丢弃窗口越界的首尾帧：图像窗口要能凑齐 T 帧。判据只能是 window_frames，
        # 与模态无关——否则 audio-only 与 image-only 的帧集合不同，指标无法逐帧对照
        if self.window_frames > 1:
            half = self._half
            keys = list(zip(self.df["subject"], self.df["task"]))
            max_vals = np.array([
                self._max_frame.get(k, fi)
                for k, fi in zip(keys, self.df["frame_idx"].tolist())
            ])
            frame = self.df["frame_idx"].to_numpy()
            keep = (frame >= half) & (frame <= max_vals - half)
            self.df = self.df[keep].reset_index(drop=True)

        if len(self.df) == 0:
            raise RuntimeError(
                "No samples found after filtering. Please check subjects, tasks, "
                "and the provided DataFrame."
            )

        # ------------------------------------------------------------------
        # 6. mask 输入（oracle 实验）：把灰度值查表标为类别 id 的 LUT 建好，并按需
        #    从 image_path 派生 mask_path。放在边界帧裁剪之后，避免给已丢弃的行算路径。
        # ------------------------------------------------------------------
        if self.use_mask:
            self._setup_mask_input()

        # 放在 _setup_mask_input() 之后：解析参数不依赖 LUT，但依赖 mask_values 已校验
        if geometry_cfg is not None:
            self.geometry_cfg = resolve_feature_cfg(geometry_cfg)

        # 帧缓存必须最后接：上面几步会过滤 / 裁剪 df、派生 mask_path，而 check_compat
        # 要按最终的 df 核对句子覆盖与最大帧号
        if frame_cache is not None:
            self._setup_frame_cache(frame_cache)

    # ------------------------------------------------------------------
    # 整句帧缓存（阶段 B）
    # ------------------------------------------------------------------
    def _setup_frame_cache(self, root) -> None:
        """打开整句帧缓存并与本数据集的 df 做一次兼容性核对。

        放在构造器末尾（df 已过滤 / 裁剪、mask_path 已派生）调用，把缓存过期 /
        参数不一致 / mask 覆盖不全这类问题提前到启动期。

        Args:
            root: 缓存目录，需含 ``meta.json`` 与 ``index.json``。

        Raises:
            ValueError: 目录未构建、schema / 参数不符、句子或 mask 覆盖不全。
        """
        cache = FrameCache.open(root)
        # 只看本 loader 实际会访问的句子：未参与本折的句子不需要覆盖
        max_frames = self.df.groupby(["subject", "task"])["frame_idx"].max()
        key_max_frame = {
            frame_key(subject, task): int(max_frame)
            for (subject, task), max_frame in max_frames.items()
        }
        cache.check_compat(
            image_size=self.image_size,
            target_sample_rate=self.target_sample_rate,
            need=self.modalities,
            key_max_frame=key_max_frame,
            # 几何支线：多校验 dist_topk 与 mask_values（两者会改变 22 维数值）
            geometry_cfg=self.geometry_cfg,
            mask_values=self.mask_values,
        )
        self._frame_cache = cache

    # ------------------------------------------------------------------
    # mask 输入（灰度值 → 类别 id 的查表与路径派生）
    # ------------------------------------------------------------------
    def _setup_mask_input(self):
        """校验 ``mask_values``、建灰度→类别 LUT、必要时派生 ``mask_path`` 列。

        本方法只在 ``use_mask=True`` 时被构造器调用，因此关闭时不会多出任何行为
        （不读文件、不加列、不打印）。

        Raises:
            ValueError: ``mask_values`` 不是长度 4 的序列时抛出。器官通道数固定为 4
                （对应上游分割的 4 个器官），写错的 LUT 会把器官当背景，无法从指标上发觉。
        """
        if not self.mask_values or len(self.mask_values) != 4:
            raise ValueError(
                "use_mask=True 需要 data.mask_values 给出 4 个器官灰度值，"
                f"实际得到: {self.mask_values!r}"
            )

        # 查表：灰度值 → 类别 id（1..4）；未列入的灰度值（含背景 0）一律映射到 0
        lut = np.zeros(256, dtype=np.uint8)
        for idx, value in enumerate(self.mask_values):
            lut[int(value)] = idx + 1   # +1 留出 0 号给背景，one-hot 后丢掉第 0 通道
        self._mask_lut = lut

        # 旧缓存 CSV 没有 mask_path 列：按图像路径派生，不必重建 DataFrame
        if "mask_path" not in self.df.columns:
            self.df["mask_path"] = self.df["image_path"].map(self._mask_path_from_image)

        self._log_first_mask_values()

    def _log_first_mask_values(self):
        """打印首张 mask 的灰度唯一值，并对未列入 ``mask_values`` 的灰度值告警。

        灰度值是上游分割工具定的，仓库里没有权威文档；构造时看一眼是发现
        「器官顺序写反 / 包含中间灰度值」的唯一早期信号。
        """
        first_path = Path(self.df["mask_path"].iloc[0])
        unique = np.unique(np.array(Image.open(first_path)))
        known = {int(v) for v in np.nonzero(self._mask_lut)[0]}
        unknown = [int(v) for v in unique if int(v) != 0 and int(v) not in known]
        print(
            f"[mask] 首张 mask {first_path.name}: 灰度唯一值 {unique.tolist()}；"
            f"data.mask_values={self.mask_values}（顺序即 one-hot 通道顺序）"
        )
        if unknown:
            print(
                f"[mask] WARNING: 出现未列入 data.mask_values 的灰度值 {unknown}，"
                "这些像素会被当成背景，请核对 config"
            )

    @staticmethod
    def _mask_path_from_image(image_path) -> str:
        """把图像路径映射到同一帧的 mask 路径。

        规则：把最靠右的 ``images`` 目录换成 ``masks``（目录层级不变），文件名里的
        ``_image.png`` 或纯 ``_<帧号>.png`` 换成 ``_mask.png``。annot-16
        （``.../<subj>/images/<task>/<subj>_<task>_0007_image.png``）与 USC-TIMIT
        （``.../images/f1/<stem>/<stem>_7.png``）两份数据都遵守这个形状，所以 TIMIT
        不需要覆盖本方法。

        Args:
            image_path: DataFrame 里的一帧图像路径（相对或绝对、任意平台分隔符）。

        Returns:
            同一句同一帧的 mask 路径字符串；不检查文件是否存在。

        Raises:
            ValueError: 路径里没有 ``images`` 目录时抛出（说明传错了数据集路径）。
        """
        parts = list(Path(image_path).parts)
        reversed_parts = parts[::-1]
        if "images" not in reversed_parts:
            raise ValueError(
                f"图像路径中没有 images 目录，无法派生 mask 路径: {image_path!r}"
            )
        # 取最靠右的 images：路径前缀里可能还有别的同名目录
        parts[len(parts) - 1 - reversed_parts.index("images")] = "masks"
        parts[-1] = re.sub(r"(?:_image)?\.png$", "_mask.png", parts[-1])
        return str(Path(*parts))

    @staticmethod
    def _rewrite_frame(path, frame_idx: int, pattern, fmt: str) -> str:
        """把路径改写到第 ``frame_idx`` 帧；必须恰好匹配一次，否则抛错。

        基类旧路径用的是 ``re.sub``：匹配不上时它静默原样返回，多帧窗口会退化成
        「中心帧复制 T 次」而指标看上去正常（见 AGENTS.md）。mask 窗口这里改用
        ``subn`` 并检查次数，不匹配就响亮失败。

        Args:
            path: 原始帧路径（图像或 mask）。
            frame_idx: 目标帧号，非负整数。
            pattern: 匹配帧号字段的正则（``_IMG_RE`` / ``_MASK_RE``）。
            fmt: 替换用的格式串（``_IMG_FMT`` / ``_MASK_FMT``），可用 ``{}`` 或 ``{:04d}``。

        Returns:
            指向目标帧的新路径。

        Raises:
            ValueError: 正则匹配次数不为 1 时抛出。
        """
        new_path, n_replaced = pattern.subn(fmt.format(frame_idx), str(path))
        if n_replaced != 1:
            raise ValueError(
                f"无法把 {path!r} 重写到帧 {frame_idx}（规则 {pattern.pattern!r}）"
            )
        return new_path

    # ------------------------------------------------------------------
    # Image transform
    # ------------------------------------------------------------------
    def _build_image_transform(self, train, data_augment=False):
        # Base spatial + pixel transform (no randomness).
        base = [
            T.Resize((self.image_size, self.image_size)),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
        ]
        # Random affine is kept separate so a multi-frame window can share ONE
        # sampled transform across all frames (window-consistent aug); the
        # single-frame path still applies it per-frame (unchanged behavior).
        self._random_affine = None
        if train and data_augment:
            self._random_affine = T.RandomAffine(
                degrees=3, translate=(0.02, 0.02), scale=(0.98, 1.02)
            )
        return T.Compose(base)

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------
    def _load_image(self, image_path):
        image = Image.open(image_path).convert("L")
        image = self.image_transform(image)  # base -> [C, H, W]
        if self._random_affine is not None:
            image = self._random_affine(image)  # per-frame affine (single-frame path)
        return image

    def _sample_window_affine(self):
        """Sample one random affine transform shared by all frames in a window.
        Returns None when Random_Affine is disabled."""
        ra = self._random_affine
        if ra is None:
            return None
        angle = random.uniform(*ra.degrees)
        scale = random.uniform(*ra.scale) if ra.scale is not None else 1.0
        if ra.translate is not None:
            tx = random.uniform(-ra.translate[0], ra.translate[0]) * self.image_size
            ty = random.uniform(-ra.translate[1], ra.translate[1]) * self.image_size
            translate = [round(tx), round(ty)]  # ints, matches RandomAffine sampling
        else:
            translate = [0, 0]
        shear = [0.0, 0.0]  # config uses no shear
        return angle, translate, scale, shear

    def _load_image_window(self, row, center_idx):
        """读取以 ``center_idx`` 为中心的图像窗口（``window_frames=1`` 时无时间维）。

        Args:
            row: DataFrame 的一行，需含 ``image_path``（``use_mask`` 时还需 ``mask_path``）
                与 ``subject`` / ``task``（缓存分支拼 key 用）。
            center_idx: 窗口中心帧号；``random_time_shift`` 平移后的值，与音频 / 几何量共用。

        Returns:
            ``float32``：``window_frames > 1`` 时 ``[T, C, H, W]``，否则 ``[C, H, W]``；
            ``C`` 在 ``use_mask_channels`` 时为 7，否则 3。

        Note:
            三条路径返回值逐位相同，差别只在 I/O：``use_mask_channels`` 交给
            :meth:`_load_image_mask_window`（图像 / mask 必须同一循环才能共用仿射）、
            配了缓存交给 :meth:`_load_cached_image_window`、否则走 PNG。
            模态里有 mask 但 ``use_mask_channels=False``（mask 只用于算几何量）时走普通
            3 通道路径：mask 由 :meth:`_load_geometry_window` 单独读（原分辨率）。
        """
        if self.use_mask_channels:
            # mask 模式：图像与 mask 必须共用同一组窗口中心、同一组仿射参数，
            # 所以必须在同一个循环里读，不能复用下面的单路实现
            return self._load_image_mask_window(row, center_idx)

        if self._frame_cache is not None:
            return self._load_cached_image_window(row, center_idx)

        if self.window_frames <= 1:
            if center_idx == int(row["frame_idx"]):
                return self._load_image(row["image_path"])
            # With random_time_shift the center moved; load the shifted frame
            # so T=1 keeps the same image-shift augmentation as before.
            path = self._IMG_RE.sub(
                self._IMG_FMT.format(center_idx), row["image_path"]
            )
            return self._load_image(path)

        half = self._half
        affine_params = self._sample_window_affine()
        frames = []
        for offset in range(-half, half + 1):
            fidx = center_idx + offset
            path = self._IMG_RE.sub(
                self._IMG_FMT.format(fidx), row["image_path"]
            )
            img = torch.as_tensor(self.image_transform(Image.open(path).convert("L")))
            if affine_params is not None:
                # Apply the SAME affine to every frame of the window.
                angle, translate, scale, shear = affine_params
                img = F.affine(img, angle, translate, scale, shear)
            frames.append(img)
        return torch.stack(frames, dim=0)

    def _load_cached_image_window(self, row, center_idx):
        """从整句帧缓存取图像窗口（不读 PNG，结果与 PNG 路径逐位相同）。

        为什么能逐位相同：缓存里的 uint8 就是 PNG 路径 ``T.Resize`` 之后的像素，而
        ``ToTensor`` 的 ``/255`` 与 ``Grayscale(3)`` 的通道复制都是逐元素运算；仿射是
        最近邻，先除 255 再采样与先采样再除 255 得到同一批浮点数。

        Args:
            row: DataFrame 的一行，需含 ``subject`` / ``task``。
            center_idx: 窗口中心帧号。

        Returns:
            ``float32``：``window_frames > 1`` 时 ``[T, 3, H, W]``（contiguous），否则 ``[3, H, W]``。

        Note:
            RNG 不变量：不增减、不重排任何 RNG 调用（窗口 >1 用 ``_sample_window_affine``，
            单帧用 ``self._random_affine``）。
        """
        half = self._half
        frames_u8 = self._frame_cache.image_window(
            frame_key(row["subject"], row["task"]), center_idx, half
        )

        # 单帧：与 PNG 路径一样把 torchvision 的 RandomAffine 作用在 [3, H, W] 浮点张量上
        if self.window_frames <= 1:
            img = torch.from_numpy(frames_u8[0]).float().div_(255.0)  # [H, W]，等价 ToTensor
            # expand 而非 repeat：通道维是广播视图，RandomAffine 内部会拷贝成真实 3 通道
            img = img.unsqueeze(0).expand(3, -1, -1)
            if self._random_affine is not None:
                return self._random_affine(img)
            return img.contiguous()

        affine_params = self._sample_window_affine()
        frames = torch.from_numpy(frames_u8)  # uint8 [T, H, W]（memmap 视图，不可原地写）
        if affine_params is not None:
            angle, translate, scale, shear = affine_params
            # 对 [T, H, W] 一次仿射：torchvision 把 3 维输入当成 [C, H, W]，结果仍为 uint8
            frames = F.affine(frames, angle, translate, scale, shear)
        # .float() 会拷贝，因此 memmap 不被原地除 255；通道维 expand 后由 contiguous 落实
        frames = frames.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        return frames.contiguous()

    # ------------------------------------------------------------------
    # mask 窗口读取（use_mask=True 专用）
    # ------------------------------------------------------------------
    def _load_mask_ids(self, mask_path) -> torch.Tensor:
        """读一张 mask，NEAREST 缩放到 ``image_size``，再把灰度值查表为类别 id。

        Args:
            mask_path: 该帧的 mask 文件路径。

        Returns:
            ``uint8`` 张量 ``[1, H, W]``，取值 {0=背景, 1..4=器官}（由 ``mask_values``
            的顺序决定编号），未列入 ``mask_values`` 的灰度值为 0。

        Raises:
            ValueError: mask 不是 8 位单通道时抛出（多通道或 16 位会导致查表下标越界，
                或静默得到错误的类别）。

        Note:
            缩放固定用 ``NEAREST``：双线性会在器官边界造出并不存在的灰度值，查表后
            又会产生伪器官。
        """
        mask = Image.open(mask_path)
        if mask.size != (self.image_size, self.image_size):
            mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        arr = np.array(mask)
        if arr.ndim != 2 or arr.dtype != np.uint8:
            raise ValueError(
                f"mask 须为 8 位单通道: {mask_path} "
                f"(mode={mask.mode}, shape={arr.shape}, dtype={arr.dtype})"
            )
        # 查表得到 [H, W] 的类别 id（fancy indexing 会拷贝一份）；unsqueeze 补上通道维
        return torch.from_numpy(self._mask_lut[arr]).unsqueeze(0)

    def _read_mask_ids(self, mask_path) -> np.ndarray:
        """读一张 mask 并查表成 id 图，**保持原始分辨率**（不缩放）。

        Args:
            mask_path: 该帧的 mask 文件路径。

        Returns:
            ``uint8 [H, W]``，取值 {0=背景, 1..4=器官}，编号由 ``mask_values`` 的顺序决定。

        Raises:
            ValueError: mask 不是 8 位单通道时抛出（多通道 / 16 位会让查表下标越界或
                静默得到错误类别）。

        Note:
            与 :meth:`_load_mask_ids` 的区别只有「不缩放到 ``image_size``」：几何量在
            缩放与仿射**之前**的原图上计算，尺度靠除以图边长归一化，因此与 ``img_size``
            无关。这里刻意不复用后者，避免为了共用一行代码而改变已经过验证的 one-hot 路径。
        """
        mask = Image.open(mask_path)
        arr = np.array(mask)
        if arr.ndim != 2 or arr.dtype != np.uint8:
            raise ValueError(
                f"mask 须为 8 位单通道: {mask_path} "
                f"(mode={mask.mode}, shape={arr.shape}, dtype={arr.dtype})"
            )
        return self._mask_lut[arr]

    def _load_geometry_window(self, row, center_idx) -> torch.Tensor:
        """读取窗口内 T 帧的几何特征 ``[T, 48]``，帧号与图像 / 音频窗口完全一致。

        Args:
            row: DataFrame 的一行，需含 ``mask_path``（``use_mask=True`` 时由
                :meth:`_setup_mask_input` 派生）。
            center_idx: 窗口中心帧号；与图像 / 音频共用同一个值，保证三者时间对齐
                （``random_time_shift`` 平移后仍一致）。

        Returns:
            ``float32 [T, 48]``；``window_frames=1`` 时为 ``[1, 48]``（速度恒为 0）。

        Raises:
            ValueError: 邻帧路径改写到失败（见 :meth:`_rewrite_frame`），或 mask 不是
                8 位单通道时抛出。

        Note:
            每帧 mask 会被读两次（图像窗口一次、这里一次）。首版接受这个 I/O 开销：
            走图像窗口那条路时 mask 已缩到 ``image_size`` 并做了仿射，几何量不能再从
            那里取。只读窗口内的 T 帧，不外扩（速度在窗口边界用单侧差分）。
            配了帧缓存时只切 ``[T, 26]`` 静态量，平滑 / 差分仍在这里算。
        """
        if self._frame_cache is not None:
            # 缓存里只有逐帧静态量 + 存在标志，48 维仍由 window_geometry 在读取端拼
            rows = self._frame_cache.geometry_window(
                frame_key(row["subject"], row["task"]), center_idx, self._half
            )
            geometry = window_geometry(
                rows[:, :STATIC_DIM],
                rows[:, STATIC_DIM:],
                kernel=self.geometry_cfg["smooth_kernel"],
                velocity=self.geometry_cfg["velocity"],
            )
            return torch.from_numpy(geometry)

        statics, valids = [], []
        topk = self.geometry_cfg["dist_topk"]
        for offset in range(-self._half, self._half + 1):
            fidx = center_idx + offset
            mask_file = self._rewrite_frame(
                row["mask_path"], fidx, self._MASK_RE, self._MASK_FMT
            )
            static, valid = frame_geometry(self._read_mask_ids(mask_file), topk=topk)
            statics.append(static)
            valids.append(valid)

        geometry = window_geometry(
            np.stack(statics),
            np.stack(valids),
            kernel=self.geometry_cfg["smooth_kernel"],
            velocity=self.geometry_cfg["velocity"],
        )
        # from_numpy 共享内存但不复制；window_geometry 每次都新分配，故可安全零拷贝
        return torch.from_numpy(geometry)

    def _load_image_mask_window(self, row, center_idx):
        """读一个窗口的图像 + 同帧 mask，拼成 ``[T, 7, H, W]``（T=1 时 ``[7, H, W]``）。

        Args:
            row: DataFrame 的一行，需含 ``image_path``、``mask_path``。
            center_idx: 窗口中心帧号（可能因 ``random_time_shift`` 偏离 ``frame_idx``）。

        Returns:
            ``window_frames > 1`` 时 ``[T, 3+4, H, W]``，否则 ``[3+4, H, W]``；前 3 通道与
            baseline 的灰度图逐元素相同，后 4 通道是器官 one-hot（float32）。

        Raises:
            ValueError: 图像或 mask 的路径改写到邻帧时正则匹配不到（见 ``_rewrite_frame``）。

        Note:
            图像与 mask 共用 ``_sample_window_affine()`` 采样的同一组参数；mask 先对
            **类别 id** 做 NEAREST 仿射再 one-hot，保证器官互斥、不出现插值中间值。
            配了帧缓存时整段交给 :meth:`_load_cached_image_mask_window`，返回值逐位相同。
        """
        if self._frame_cache is not None:
            return self._load_cached_image_mask_window(row, center_idx)

        affine_params = self._sample_window_affine()
        frames = []
        for offset in range(-self._half, self._half + 1):
            fidx = center_idx + offset
            image_file = self._rewrite_frame(
                row["image_path"], fidx, self._IMG_RE, self._IMG_FMT
            )
            mask_file = self._rewrite_frame(
                row["mask_path"], fidx, self._MASK_RE, self._MASK_FMT
            )
            img = self.image_transform(Image.open(image_file).convert("L"))
            ids = self._load_mask_ids(mask_file)
            if affine_params is not None:
                angle, translate, scale, shear = affine_params
                img = F.affine(img, angle, translate, scale, shear)
                # 仿射填充值 0 = 背景；F.affine 会把非浮点输入原样按最近邻重采样，
                # 类别 id 不会因归一化而被缩放到 [0,1]（torchvision 0.20 实测）
                ids = F.affine(
                    ids, angle, translate, scale, shear,
                    interpolation=F.InterpolationMode.NEAREST, fill=0,
                )
            # 5 类 = 背景 + 4 个器官；丢掉第 0 通道（背景）后转成 [4, H, W]
            onehot = torch.nn.functional.one_hot(ids[0].long(), 5)[..., 1:]
            frames.append(torch.cat([img, onehot.permute(2, 0, 1).float()], dim=0))
        out = torch.stack(frames, dim=0)
        return out if self.window_frames > 1 else out[0]

    def _load_cached_image_mask_window(self, row, center_idx):
        """从整句帧缓存取图像 + mask 窗口（不读 PNG，结果与 PNG 路径逐位相同）。

        一致性靠三点：缓存里的图像是 ``T.Resize`` 之后的 uint8、mask 是 ``NEAREST``
        缩放后的原始灰度（查表在读取端对 ``[T, H, W]`` 一次做完）、仿射是最近邻，
        对整窗口一次做与逐帧做像素完全一样。

        Args:
            row: DataFrame 的一行，需含 ``subject`` / ``task``。
            center_idx: 窗口中心帧号。

        Returns:
            ``window_frames > 1`` 时 ``[T, 7, H, W]``，否则 ``[7, H, W]``；通道顺序：
            前 3 为灰度复制，后 4 为器官 one-hot（对应 ``data.mask_values`` 顺序）。

        Note:
            RNG 不变量：先调 ``_sample_window_affine()``（与 PNG 路径同位置），之后无 RNG。
        """
        affine_params = self._sample_window_affine()
        key = frame_key(row["subject"], row["task"])
        half = self._half
        image_u8 = self._frame_cache.image_window(key, center_idx, half)
        # 查表得到类别 id（fancy indexing 会拷贝一份，之后的仿射不会污染 memmap）
        mask_ids = self._mask_lut[self._frame_cache.mask_window(key, center_idx, half)]

        images = torch.from_numpy(image_u8)   # uint8 [T, H, W]
        ids = torch.from_numpy(mask_ids)      # uint8 [T, H, W]，取值 0..4
        if affine_params is not None:
            angle, translate, scale, shear = affine_params
            # 对 [T, H, W] 一次仿射（torchvision 把 3 维输入当 [C, H, W]），与逐帧结果相同
            images = F.affine(images, angle, translate, scale, shear)
            # 填充值 0 = 背景；mask 用 NEAREST，避免插值出并不存在的类别 id
            ids = F.affine(
                ids, angle, translate, scale, shear,
                interpolation=F.InterpolationMode.NEAREST, fill=0,
            )

        # 5 类 = 背景 + 4 个器官；丢掉背景通道后转成 [T, 4, H, W]
        onehot = torch.nn.functional.one_hot(ids.long(), 5)[..., 1:]
        onehot = onehot.permute(0, 3, 1, 2).float()
        # .float() 已拷贝，memmap 不会被原地除 255；通道维原地 expand 后由 cat 落实
        gray = images.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        out = torch.cat([gray, onehot], dim=1)
        return out if self.window_frames > 1 else out[0]

    # ------------------------------------------------------------------
    # 音频读取（现场解码，或从帧缓存切 memmap）
    # ------------------------------------------------------------------
    def _load_full_audio(self, audio_path):
        """读取整段单声道波形（重采样到 ``target_sample_rate``），带路径缓存。

        Args:
            audio_path: wav 路径；同一句的所有帧共享同一个 path。

        Returns:
            float32 ``[num_samples]``；可能是缓存中的共享数组或 memmap 切片，
            调用方不得原地修改。

        Note:
            配了帧缓存时直接返回 ``audio.f32`` 切片，不再解码也不再进 ``audio_cache``。
        """
        if self._frame_cache is not None:
            return self._frame_cache.audio_by_path(audio_path)

        if self.cache_audio and audio_path in self.audio_cache:
            return self.audio_cache[audio_path]

        waveform, sample_rate = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate,
            )
            waveform = resampler(waveform)

        waveform = waveform.squeeze(0)
        audio_np = waveform.cpu().numpy().astype(np.float32)

        if self.cache_audio:
            self.audio_cache[audio_path] = audio_np

        return audio_np

    def _load_audio_segment(self, audio_path, frame_idx):
        full_audio = self._load_full_audio(audio_path)
        segment = extract_audio_segment(
            audio=full_audio,
            frame_idx=frame_idx,
            fps=self.fps,
            sr=self.target_sample_rate,
            window_frames=self.window_frames,
        )
        segment = torch.tensor(segment, dtype=torch.float32)
        return segment

    # ------------------------------------------------------------------
    # Random time shift（图像窗口中心 + 音频 roll 量）
    # ------------------------------------------------------------------
    def _sample_shift(self, row) -> tuple[int, int]:
        """采样时间平移，返回 ``(窗口中心帧号, 窗口中心位移采样数)``。

        Args:
            row: DataFrame 的一行，需含 ``subject`` / ``task`` / ``frame_idx``。

        Returns:
            ``center_idx`` 是图像 / mask / 几何窗口的中心帧；``center_shift_samples`` 是该
            中心相对原帧的位移（单位采样，可为负，0 表示不平移）。

        Note:
            无论本 loader 是否加载音频都会调用：随机数消费位置固定，音频开关不能改变
            图像窗口的平移序列。``random_time_shift <= 0`` 时不消费随机数（与旧实现一致）。

            返回的是**窗口中心的位移**；``torch.roll`` 吃的是“内容延迟量”，方向相反，
            调用方必须取相反数（见 ``__getitem__``）。

            已知限制：``window_frames == 1`` 时 ``|位移|`` 恰等于单帧采样数，roll 退化成整窗
            循环（恒等），音频实际不平移；``window_frames > 1`` 时 roll 会把移出窗口的样本
            从另一端绕回，窗口内有 ``|位移|/窗口长度`` 的部分来自旧窗口边缘。
        """
        frame_idx = int(row["frame_idx"])
        max_f = self._max_frame.get((row["subject"], row["task"]), frame_idx)
        half = self._half
        # 平移后窗口仍须落在 [0, max_frame] 内，可移动范围被 half 夹住
        lo = half
        hi = max_f - half

        max_shift_frames = self.aug_cfg.get("random_time_shift", 0)
        if max_shift_frames <= 0:
            return frame_idx, 0

        delta_t = random.randint(-max_shift_frames, max_shift_frames)
        new_frame_idx = min(max(frame_idx + delta_t, lo), hi)
        applied = new_frame_idx - frame_idx
        # 一帧对应 sr/fps 个采样点；取整避免逐帧累积偏差
        shift_samples = int(round(applied * self.target_sample_rate / self.fps))
        return new_frame_idx, shift_samples

    # ------------------------------------------------------------------
    # VTLP: Vocal Tract Length Perturbation
    # ------------------------------------------------------------------
    VTLP_PROB = 0.3          # probability of applying VTLP
    VTLP_ALPHA_MIN = 0.95    # min warping factor
    VTLP_ALPHA_MAX = 1.05    # max warping factor

    def _apply_vtlp(self, audio_segment):
        """Apply VTLP by resampling: sr → alpha*sr → sr, then pad/trim to original length."""
        if not self.aug_cfg.get("VTLP", False):
            return audio_segment
        if random.random() > self.VTLP_PROB:
            return audio_segment

        alpha = random.uniform(self.VTLP_ALPHA_MIN, self.VTLP_ALPHA_MAX)
        orig_len = audio_segment.shape[-1]
        sr = self.target_sample_rate

        # Step 1: resample to alpha * sr (stretches/compresses waveform)
        resampler1 = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=int(sr * alpha)
        )
        warped = resampler1(audio_segment.unsqueeze(0)).squeeze(0)

        # Step 2: resample back to original sr
        resampler2 = torchaudio.transforms.Resample(
            orig_freq=int(sr * alpha), new_freq=sr
        )
        warped = resampler2(warped.unsqueeze(0)).squeeze(0)

        # Pad or trim to match original length
        if warped.shape[-1] < orig_len:
            warped = torch.nn.functional.pad(warped, (0, orig_len - warped.shape[-1]))
        elif warped.shape[-1] > orig_len:
            warped = warped[:orig_len]

        return warped

    # ------------------------------------------------------------------
    # Pitch shift
    # ------------------------------------------------------------------
    PITCH_PROB = 0.25         # probability of applying pitch shift
    PITCH_SEMITONES = 1.0     # ± semitones range

    def _apply_pitch_shift(self, audio_segment):
        """Apply random pitch shift within ±1 semitone."""
        if not self.aug_cfg.get("pitch_shift", False):
            return audio_segment
        if random.random() > self.PITCH_PROB:
            return audio_segment

        n_steps = int(round(random.uniform(-self.PITCH_SEMITONES, self.PITCH_SEMITONES)))
        shifted = torchaudio.functional.pitch_shift(
            audio_segment.unsqueeze(0),
            sample_rate=self.target_sample_rate,
            n_steps=n_steps,
        ).squeeze(0)
        return shifted

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """取一帧样本：只加载 ``modalities`` 请求的模态 + 四头标签。

        Args:
            idx: DataFrame 行号，取值 ``[0, len(self.df))``；行内提供 image_path /
                audio_path / frame_idx 与 18 个标签列。

        Returns:
            字典，``labels`` / ``subject`` / ``task`` / ``frame`` / ``frame_idx`` 恒定存在，
            另有：

            - ``image``（请求 image 时）：``[C,H,W]``（单帧）或 ``[T,C,H,W]``；请求 mask 时
              C = 3 + 4（后 4 通道是器官 one-hot）；
            - ``audio``（请求 audio 时）：居中截取的波形窗口 ``[num_samples]``；
            - ``geometry``（启用几何支线时）：``[T, 48]`` 逐帧几何量。

            place / voicing 在 silence/vowel 帧上是 ``-100``（CE 忽略值）。

        Note:
            未请求的模态不会出现在返回值里，训练循环误访问即 ``KeyError``；只请求 audio
            时完全不读图像文件，只请求 image 时完全不解码波形。
        """
        row = self.df.iloc[idx]
        frame_idx = int(row["frame_idx"])

        # ── 音频：未请求就完全不解码，省掉 load + 重采样 + VTLP/pitch 两次增强 ──
        audio_segment = None
        if "audio" in self.modalities:
            audio_segment = self._load_audio_segment(row["audio_path"], frame_idx)
            audio_segment = self._apply_vtlp(audio_segment)
            audio_segment = self._apply_pitch_shift(audio_segment)

        # ── 时间平移：无条件采样（随机数消费与模态无关），只把 roll 施加到音频 ──
        # center_idx 同时决定图像 / mask / 几何窗口中心，保证三者对齐
        center_idx, center_shift_samples = self._sample_shift(row)
        if audio_segment is not None and center_shift_samples:
            # roll(x, +s) 是“内容延迟 s 个采样”（窗口向 -s 方向滑）；要让音频窗口跟图像
            # 窗口朝同一方向移动，位移必须取相反数
            audio_segment = torch.roll(audio_segment, shifts=-center_shift_samples)

        # ── 图像（含 mask 通道）与几何量：几何量只读 mask，不依赖 image ──
        image = (
            self._load_image_window(row, center_idx)
            if "image" in self.modalities
            else None
        )
        # 几何量与图像共用同一个 center_idx：几何窗口与图像窗口必须是同一批帧
        geometry = (
            self._load_geometry_window(row, center_idx)
            if self.geometry_cfg is not None
            else None
        )

        vals = row[self.label_columns].values.astype(np.float32)

        # ── Manner: argmax over [Silence, Stop, Nasal, Fricative, Approximant, Vowel] ──
        manner_idx = int(vals[0:6].argmax())          # 0-5

        # ── Place: consonant → 0-6; silence/vowel → -100 (CE ignore_index) ──
        if vals[0] == 1.0 or vals[5] == 1.0:
            place_idx = -100
        else:
            place_idx = int(vals[6:13].argmax())  # 0-6

        # ── Voicing: consonant → 0-1; silence/vowel → -100 ──
        if vals[0] == 1.0 or vals[5] == 1.0:
            voicing_idx = -100
        else:
            voicing_idx = int(vals[16:18].argmax())  # 0-1

        # ── Vowel Backness: multi-hot [Front, Central, Back] for BCE loss.
        #     Only vowel samples are trained; non-vowel rows are masked in loss.
        vowel_backness = vals[13:16].copy()  # cols: Front, Central, Back

        labels = {
            "manner":         torch.tensor(manner_idx, dtype=torch.long),
            "place":          torch.tensor(place_idx,  dtype=torch.long),
            "voicing":        torch.tensor(voicing_idx, dtype=torch.long),
            "vowel_backness": torch.tensor(vowel_backness, dtype=torch.float32),
        }

        sample = {
            "labels": labels,
            "subject": row["subject"],
            "task": row["task"],
            "frame": f"frame_{frame_idx:04d}",
            "frame_idx": frame_idx,
        }
        if image is not None:
            sample["image"] = image
        if audio_segment is not None:
            sample["audio"] = audio_segment
        if geometry is not None:
            # 只有显式启用几何支线时才多这个键
            sample["geometry"] = geometry
        return sample