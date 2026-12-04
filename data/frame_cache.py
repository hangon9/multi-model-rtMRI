"""整句帧缓存：PNG / mask / 音频的只读 memmap 视图。

把「每读一帧都要 Image.open + Resize + 整段音频解码」的一次性开销挪到离线构建
（:mod:`data.build_frame_cache`），训练 / 评估时只对 memmap 做一次连续切片。
本模块同时是预处理口径的唯一实现：构建脚本、``--verify`` 抽检、USC-TIMIT 的音频解码
都调它，避免两份实现漂移。

边界（非职责）
──────────────
- 不做标签、不做几何量、不做数据增强：那些仍在
  :class:`data.USCAnnot16Loader.USCAnnot16Dataset` 里。
- 不写缓存文件：唯一写入入口是 :func:`data.build_frame_cache.build_frame_cache`。
- 不做兼容性判断之外的猜测：参数对不上直接抛 ``ValueError``，绝不静默回退到 PNG。

目录格式（``root`` 下，文件名见本模块的 :data:`META_NAME` 等常量）
────────────────────────────────────────────────────────────────
``meta.json``            元数据 + 构建完整性标记（最后写入，存在即表示可读）
``index.json``           ``{"<subject>/<task>": {row0, n_frames, audio_off, audio_len, ...}}``
``image.u8``             ``uint8 [n_rows, S, S]``：PIL ``L`` 图经 ``T.Resize((S, S))`` 后的像素
``image_present.u8``     ``uint8 [n_rows]``：该帧图像文件是否存在（0 = 缺帧）
``mask.u8``              ``uint8 [n_rows, S, S]``：mask **原始灰度值**（``NEAREST`` 缩放后、未查表）
``mask_present.u8``      ``uint8 [n_rows]``：该帧 mask 文件是否存在
``audio.f32``            ``float32 [n_audio_samples]``：重采样后的整句波形，按句拼接

索引按**真实帧号**而不是 DataFrame 行号：句子 ``key`` 的第 ``f`` 帧固定落在
``row0 + f``。DataFrame 会丢掉全 0 标签行（USC-TIMIT）与缺图行，而多帧窗口要读邻帧
——只有按帧号索引才能读到被 DataFrame 丢掉的那些帧。

图像存单通道 uint8、mask 存原始灰度而不存类别 id：``/255`` 与通道复制、``NEAREST``
缩放与逐点查表在这些表示上可交换，所以读取端补做这几步与 PNG 路径逐位相同，而
``data.mask_values`` 改变**不需要**重建缓存。

每个 DataLoader worker 各持一份 :class:`FrameCache`；memmap 延迟到首次访问才打开
（:meth:`FrameCache.__getstate__` 丢掉句柄），因此 fork / spawn 都可用。多个 worker
共享同一份 OS page cache；第一次遍历是冷 page cache，与后续 epoch 分开计时。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 格式常量
# ---------------------------------------------------------------------------
#: 缓存格式版本；任何文件 dtype / shape 语义变化都必须 +1，读取端据此拒绝旧缓存
SCHEMA_VERSION = 1

#: 元数据文件名（最后写入，存在即表示构建完整）
META_NAME = "meta.json"
#: 句子索引文件名
INDEX_NAME = "index.json"
#: 图像窗口文件（uint8，``[n_rows, S, S]``）
IMAGE_FILE = "image.u8"
#: 图像存在性文件（uint8，``[n_rows]``）
IMAGE_PRESENT_FILE = "image_present.u8"
#: mask 灰度窗口文件（uint8，``[n_rows, S, S]``）
MASK_FILE = "mask.u8"
#: mask 存在性文件（uint8，``[n_rows]``）
MASK_PRESENT_FILE = "mask_present.u8"
#: 整句音频文件（float32，``[n_audio_samples]``）
AUDIO_FILE = "audio.f32"
#: 逐帧几何量（float32，``[n_rows, 26]`` = static 22 + valid 4）
GEOMETRY_FILE = "geometry.f32"

#: 允许出现在 ``meta.json["modalities"]`` 里的模态名；前三项与 ``data.splits.MODALITIES`` 同集合，
#: ``geometry`` 是从 ``mask`` 派生的可选产物
CACHE_MODALITIES = ("image", "mask", "audio")

#: 重建缓存的命令行提示；所有「参数对不上」的错误信息都会带上它
_REBUILD_HINT = (
    "请重建缓存：python -m data.build_frame_cache --dataset {dataset} --out {out} ..."
)


# ---------------------------------------------------------------------------
# 预处理口径（构建 / 抽检 / 数据集共用同一份实现）
# ---------------------------------------------------------------------------
def read_image_u8(path, image_size: int) -> np.ndarray:
    """读一张图并缩放到 (S, S)，返回 uint8 [S, S]。

    与数据集 PNG 路径分工：数据集再做 ``Grayscale(3)`` + ``ToTensor``（通道复制与
    ``/255``），两者都是确定的逐元素运算，所以结果逐位相同。

    Args:
        path: 该帧 PNG 路径。
        image_size: 目标边长 S。

    Returns:
        uint8 [S, S]，取值 0..255。

    Raises:
        OSError: 文件缺失或无法解码（与 PNG 路径同时机）。
    """
    # with 只包住 open/convert/resize：PIL 惰性解码，convert 触发 load 后即可关文件
    with Image.open(path) as img:
        gray = img.convert("L")
        resized = _resize_pil(gray, image_size)
        return np.asarray(resized, dtype=np.uint8)


def _resize_pil(gray: Image.Image, image_size: int) -> Image.Image:
    """按数据集的插值口径缩放 PIL 灰度图；尺寸已一致时原样返回。"""
    import torchvision.transforms as T

    if gray.size == (image_size, image_size):
        return gray
    return T.Resize((image_size, image_size))(gray)


def read_mask_u8(path, image_size: int) -> np.ndarray:
    """读一张 mask 并 NEAREST 缩放到 (S, S)，返回未查表的原始灰度 uint8 [S, S]。

    存灰度而非类别 id：NEAREST 缩放与逐点查表可交换，所以 ``data.mask_values`` 改了
    不需要重建缓存。

    Args:
        path: 该帧 mask PNG 路径。
        image_size: 目标边长 S。

    Returns:
        uint8 [S, S]。

    Raises:
        ValueError: mask 不是 8 位单通道（查表会下标越界或静默得到错误类别）。
    """
    with Image.open(path) as img:
        # 尺寸已一致就跳过缩放：PIL 的 resize 即使同尺寸也会重采样一次
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.NEAREST)
        arr = np.array(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"mask 须为 8 位单通道: {path} (shape={arr.shape}, dtype={arr.dtype})"
        )
    return arr


def read_mask_ids(path, lut) -> np.ndarray:
    """读一张 mask 并**保持原分辨率**查表成类别 id（几何量专用）。

    几何量刻意在缩放与仿射前的原图上算（尺度靠除以图边长归一化），所以不能用
    :func:`read_mask_u8` 的缩放结果。

    Args:
        path: mask PNG 路径。
        lut: 长度 256 的 uint8 查表（灰度 → 类别 id），由 ``data.mask_values`` 生成。

    Returns:
        ``uint8 [H, W]``，取值 0（背景）/ 1..4（器官）。

    Raises:
        ValueError: mask 不是 8 位单通道（LUT 下标会越界）。
    """
    with Image.open(path) as img:
        arr = np.array(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"mask 须为 8 位单通道: {path} (shape={arr.shape}, dtype={arr.dtype})"
        )
    return lut[arr]


def decode_mono_resampled(audio_path, target_sample_rate: int) -> np.ndarray:
    """解码 wav → 单声道 float32，重采样到 target_sample_rate。

    多声道取均值 → Resample → numpy。缓存存 float32 不降位，因此读取端拿到的波形与
    现场解码逐位相同。本函数不带缓存，策略由调用方决定。

    Args:
        audio_path: wav 路径。
        target_sample_rate: 目标采样率（Hz），必须 > 0。

    Returns:
        float32 [num_samples]；幅值不做归一化。

    Raises:
        RuntimeError: 文件无法解码时由 ``torchaudio.load`` 抛出。
    """
    import torchaudio  # 延迟导入：只有真要读音频时才需要 torchaudio 后端

    waveform, sample_rate = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # 多声道 → 单声道
    if sample_rate != target_sample_rate:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=target_sample_rate,
        )(waveform)
    return waveform.squeeze(0).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 句子 key
# ---------------------------------------------------------------------------
def frame_key(subject, task) -> str:
    """句子 key：``"<subject>/<task>"``；构建端与读取端只保留这一处拼接。"""
    return f"{subject}/{task}"


def _norm_path(path) -> str:
    """规范分隔符，供 audio_path → key 反查（DataFrame 里是反斜杠）。"""
    return str(Path(path))


# ---------------------------------------------------------------------------
# 只读视图
# ---------------------------------------------------------------------------
class FrameCache:
    """整句帧缓存的只读视图：按句子 key + 帧号切 memmap。

    构造走 :meth:`open`（只读 ``meta.json`` / ``index.json`` 两个小文件），大文件的
    memmap 延迟到首次访问才创建，因此「构造 → pickle 给 worker → worker 访问」不会
    把文件句柄带过进程边界。

    Attributes:
        root: 缓存目录（``Path``）。
        meta: ``meta.json`` 的内容，含 ``image_size`` / ``target_sample_rate`` /
            ``modalities`` / ``n_rows`` / ``n_audio_samples``。
        index: ``{key: {row0, n_frames, audio_off, audio_len, audio_path, ...}}``。

    Note:
        非线程安全，但进程私有：每个 ``DataLoader`` worker 各持一份，无需加锁。
        多个 worker 共享同一份 OS page cache，所以 ``num_workers`` 不会放大内存占用。
    """

    def __init__(self, root, meta: dict, index: dict):
        """保存元数据并建立 ``audio_path → key`` 反查表；不打开任何大文件。

        Args:
            root: 缓存目录。
            meta: 已解析的 ``meta.json`` 内容（调用方负责校验 ``schema_version``）。
            index: 已解析的 ``index.json`` 内容。
        """
        self.root = Path(root)
        self.meta = meta
        self.index = index
        #: 已打开的 memmap：{文件名: np.memmap}；延迟填充，pickle 前会被丢掉
        self._maps: dict[str, np.memmap] = {}
        # 音频按路径反查：基类的 _load_full_audio 只拿得到 audio_path，拿不到 row
        self._audio_by_path = {
            _norm_path(entry["audio_path"]): key
            for key, entry in index.items()
            if entry.get("audio_path")
        }

    # -- 打开 / 校验 ------------------------------------------------------
    @classmethod
    def open(cls, root) -> "FrameCache":
        """打开一个已构建完成的缓存目录。

        Args:
            root: 缓存目录；必须含 ``meta.json`` 与 ``index.json``。

        Returns:
            只读视图（尚未打开任何大文件）。

        Raises:
            ValueError: ``meta.json`` 不存在（未构建 / 构建中断 / 路径写错）或
                ``schema_version`` 与本模块不一致时抛出——刻意不静默回退到 PNG，
                否则「以为在用缓存」会一直骗过所有人。
        """
        root = Path(root)
        meta_path = root / META_NAME
        index_path = root / INDEX_NAME
        if not meta_path.is_file():
            raise ValueError(
                f"帧缓存不可用：{meta_path} 不存在（目录不存在、构建未完成或路径写错）。"
                "把 data.frame_cache / data.timit_frame_cache 置空即回到 PNG 路径，"
                "或重建缓存：python -m data.build_frame_cache --out " + str(root)
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(
                f"帧缓存 schema_version={meta.get('schema_version')!r} 与本代码要求的 "
                f"{SCHEMA_VERSION} 不一致：{root} 需重建"
            )
        if not index_path.is_file():
            raise ValueError(f"帧缓存不完整：{index_path} 缺失，请重建 {root}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return cls(root, meta, index)

    # -- 延迟打开的 memmap ------------------------------------------------
    def _mem(self, filename: str, dtype, shape) -> np.memmap:
        """按文件名取 memmap（首次访问才 mmap，同进程内复用句柄）。

        Args:
            filename: 缓存目录下的文件名（本模块的 ``*_FILE`` 常量）。
            dtype: 元素类型，必须与构建时写入的一致。
            shape: 数组形状，必须与构建时一致（``meta.json`` 只记 ``n_rows`` 等标量）。

        Returns:
            只读语义的 memmap；调用方不得原地写入（``mode="c"`` 是写时复制，真写了
            也只会改到私有页，磁盘文件不变）。

        Raises:
            ValueError: 文件缺失（构建被删了一半）或形状与预期不符时抛出。

        Note:
            用 ``mode="c"`` 而不是 ``"r"``：``torch.from_numpy`` 对只读数组会发
            ``UserWarning``，而写时复制映射的 ``writeable`` 为 True，读取端不必为了
            消除告警多拷一份数据。
        """
        cached = self._maps.get(filename)
        if cached is not None:
            return cached
        path = self.root / filename
        if not path.is_file():
            raise ValueError(f"帧缓存缺文件：{path}（缓存被删了一半？请重建）")
        arr = np.memmap(path, dtype=dtype, mode="c", shape=tuple(shape))
        self._maps[filename] = arr
        return arr

    def _image_rows(self) -> np.memmap:
        """``image.u8`` 的 ``[n_rows, S, S]`` 视图。"""
        size = int(self.meta["image_size"])
        return self._mem(IMAGE_FILE, np.uint8, (int(self.meta["n_rows"]), size, size))

    def _mask_rows(self) -> np.memmap:
        """``mask.u8`` 的 ``[n_rows, S, S]`` 视图。"""
        size = int(self.meta["image_size"])
        return self._mem(MASK_FILE, np.uint8, (int(self.meta["n_rows"]), size, size))

    def _present(self, filename: str) -> np.memmap:
        """``image_present.u8`` / ``mask_present.u8`` 的 ``[n_rows]`` 视图。"""
        return self._mem(filename, np.uint8, (int(self.meta["n_rows"]),))

    def _geometry_rows(self) -> np.memmap:
        """``geometry.f32`` 的 ``[n_rows, 26]`` 视图；维数取自 meta，不在这里硬编码。"""
        return self._mem(
            GEOMETRY_FILE, np.float32,
            (int(self.meta["n_rows"]), int(self.meta["geometry_dim"])),
        )

    def _entry(self, key: str) -> dict:
        """取句子索引项；句子不在缓存里时抛 ``ValueError``。

        Args:
            key: :func:`frame_key` 的产物。

        Returns:
            ``{row0, n_frames, audio_off, audio_len, ...}``。

        Raises:
            ValueError: 该句尚未构建（缓存早了/晚了于当前 DataFrame）时抛出，消息里给出
                缓存已覆盖的句子数与目录，便于判断是漏建还是 key 拼错。
        """
        entry = self.index.get(key)
        if entry is None:
            raise ValueError(
                f"帧缓存 {self.root} 里没有句子 {key!r}（已构建 {len(self.index)} 句）。"
                "缓存与当前 DataFrame 不同源，请重建"
            )
        return entry

    def _window(
        self, key: str, center: int, half: int, *, rows: np.memmap,
        present: np.memmap, what: str,
    ) -> np.ndarray:
        """窗口切片的公共实现：越界与缺帧都响亮失败。

        Args:
            key: 句子 key。
            center: 窗口中心帧号（可能因 ``random_time_shift`` 偏离 DataFrame 的
                ``frame_idx``）。
            half: 单侧窗口半径，``window_frames = 2 * half + 1``。
            rows: 该模态的 ``[n_rows, S, S]`` memmap。
            present: 该模态的 ``[n_rows]`` 存在性数组。
            what: 模态中文名，只用于错误信息。

        Returns:
            ``uint8 [2*half+1, S, S]`` 的 memmap 切片（视图，不复制）。

        Raises:
            ValueError: 窗口越出该句帧区间，或窗口内存在缺帧时抛出。缺帧**不能**静默
                跳过：PNG 路径在这种情形下抛 ``FileNotFoundError``，若缓存路径悄悄返回
                短切片，多帧窗口会整体错位而指标看上去正常。

        Note:
            越界检查用 ``hi >= n_frames`` 而不是 ``>``：``n_frames`` 是帧数，合法帧号
            上界是 ``n_frames - 1``。
        """
        entry = self._entry(key)
        lo = int(center) - int(half)
        hi = int(center) + int(half)
        n_frames = int(entry["n_frames"])
        if lo < 0 or hi >= n_frames:
            raise ValueError(
                f"帧缓存窗口越界：句子 {key} 帧 {lo}..{hi} 超出该句 0..{n_frames - 1}"
            )
        row0 = int(entry["row0"])
        flags = np.asarray(present[row0 + lo : row0 + hi + 1])
        if not flags.all():
            # +i 把窗口内相对下标还原成真实帧号，报错信息要能直接拿去核对目录
            missing = [lo + i for i, ok in enumerate(flags) if not ok]
            raise ValueError(
                f"帧缓存缺{what}帧：句子 {key} 的帧 {missing} 在建缓存时不存在"
            )
        return rows[row0 + lo : row0 + hi + 1]

    # -- 读取接口 --------------------------------------------------------
    def image_window(self, key: str, center: int, half: int = 0) -> np.ndarray:
        """取以 ``center`` 为中心的图像窗口，返回 ``uint8 [2*half+1, S, S]``。

        Args:
            key: 句子 key（:func:`frame_key`）。
            center: 窗口中心帧号；``random_time_shift`` 平移后的值，不是 DataFrame 的
                ``frame_idx``。
            half: 单侧半径，默认 0（单帧）。

        Returns:
            memmap 视图，取值 0..255；``/255`` 与通道复制由调用方补做。

        Raises:
            ValueError: 句子不在索引、窗口越界或窗口内有缺帧时抛出。
        """
        return self._window(
            key, center, half,
            rows=self._image_rows(),
            present=self._present(IMAGE_PRESENT_FILE),
            what="图像",
        )

    def mask_window(self, key: str, center: int, half: int = 0) -> np.ndarray:
        """取以 ``center`` 为中心的 mask 窗口，返回 ``uint8 [2*half+1, S, S]`` 灰度值。

        Args:
            key: 句子 key。
            center: 窗口中心帧号。
            half: 单侧半径，默认 0。

        Returns:
            memmap 视图，值为 mask 文件里的**原始灰度**；查表成类别 id 由调用方做。

        Raises:
            ValueError: 句子不在索引、窗口越界或窗口内有缺 mask 帧时抛出。
        """
        return self._window(
            key, center, half,
            rows=self._mask_rows(),
            present=self._present(MASK_PRESENT_FILE),
            what="mask",
        )

    def audio(self, key: str) -> np.ndarray:
        """取该句重采样后的整段波形。

        Args:
            key: 句子 key。

        Returns:
            ``float32 [num_samples]`` 的 memmap 切片（视图）；调用方不得原地修改。

        Raises:
            ValueError: 句子不在索引，或本次缓存没有构建 audio 模态时抛出。
        """
        if "audio" not in self.meta["modalities"]:
            raise ValueError(f"帧缓存 {self.root} 未构建 audio 模态，无法提供整句波形")
        entry = self._entry(key)
        rows = self._mem(
            AUDIO_FILE, np.float32, (int(self.meta["n_audio_samples"]),)
        )
        off = int(entry["audio_off"])
        return rows[off : off + int(entry["audio_len"])]

    def geometry_window(self, key: str, center: int, half: int = 0) -> np.ndarray:
        """取几何窗口 ``float32 [T, 26]``（列序 = ``static 22 → valid 4``）。

        只提供**逐帧静态量**：平滑与差分（``window_geometry``）依赖窗长 /
        ``smooth_kernel`` / ``velocity``，由调用方在读取端算。

        Raises:
            ValueError: 本次缓存未建 geometry，或窗口越界。
        """
        if "geometry" not in self.meta["modalities"]:
            raise ValueError(f"帧缓存 {self.root} 未建 geometry，请用 --geometry 重建")
        entry = self._entry(key)
        lo = int(center) - int(half)
        hi = int(center) + int(half)
        n_frames = int(entry["n_frames"])
        if lo < 0 or hi >= n_frames:
            raise ValueError(
                f"帧缓存几何窗口越界：句子 {key} 帧 {lo}..{hi} 超出 0..{n_frames - 1}"
            )
        row0 = int(entry["row0"])
        return self._geometry_rows()[row0 + lo : row0 + hi + 1]

    def audio_by_path(self, audio_path) -> np.ndarray:
        """按 ``audio_path`` 取整段波形（基类 ``_load_full_audio`` 只拿得到路径）。

        Args:
            audio_path: DataFrame 里的 ``audio_path``（任意平台分隔符）。

        Returns:
            ``float32 [num_samples]`` 的 memmap 切片。

        Raises:
            ValueError: 该路径不在缓存索引里时抛出（多半是缓存与 DataFrame 不同源）。
        """
        key = self._audio_by_path.get(_norm_path(audio_path))
        if key is None:
            raise ValueError(
                f"帧缓存 {self.root} 里没有 audio_path={audio_path!r} 对应的句子，"
                "缓存与当前 DataFrame 不同源，请重建"
            )
        return self.audio(key)

    # -- 兼容性检查 ------------------------------------------------------
    def check_compat(
        self,
        image_size: int,
        target_sample_rate: int,
        need,
        key_max_frame: dict[str, int],
        geometry_cfg: dict | None = None,
        mask_values=None,
    ) -> None:
        """核对缓存与本次 run 的配置 / DataFrame 是否同源，并对缺帧做汇总。

        在数据集构造末尾调用一次，把「跑了一小时才在某个 batch 里炸」的问题提前到启动。

        Args:
            image_size: 本次 run 的图像边长（``model.image_encoder.img_size``）。
            target_sample_rate: 本次 run 的音频采样率（``data.audio_sample_rate``）。
            need: 本次 run 要加载的模态集合（``data.modalities.<phase>``）；只检查它，
                缓存里有而本次不用的模态不算缺失。
            key_max_frame: ``{句子 key: 该句在 DataFrame 里的最大帧号}``；用来校验句子
                覆盖与「缓存长度 ≥ DataFrame 最大帧号」。
            geometry_cfg: ``resolve_feature_cfg`` 的产物；非 None 时额外校验几何缓存的
                ``dist_topk`` 与维数。
            mask_values: ``data.mask_values``；``geometry_cfg`` 非 None 时用来校验
                几何缓存的器官 id 顺序。

        Raises:
            ValueError: 图像边长 / 采样率与缓存不一致、请求的模态没构建、某些句子不在
                索引里、缓存比 DataFrame 短，或（请求 mask 时）mask 覆盖不全。所有消息
                都带重建命令，避免有人手工删半份缓存。

        Note:
            图像缺帧**不**在这里报错：PNG 路径也是读到那一帧才抛 ``FileNotFoundError``，
            这里只打印汇总（缺多少帧、涉及多少句），真正的失败点仍留在
            :meth:`_window`，语义与改动前一致。mask 例外——mask 覆盖不全时整批评估全是
            假 oracle 结果，必须在启动时按被试汇总拦下。
        """
        meta = self.meta
        # 1) 影响像素 / 波形的两个参数：不一致时缓存内容根本不可比
        if int(meta["image_size"]) != int(image_size):
            raise ValueError(
                f"帧缓存 {self.root} 的 image_size={meta['image_size']} 与本次 run 的 "
                f"{image_size} 不一致：改过 model.image_encoder.img_size 必须重建缓存"
            )
        if int(meta["target_sample_rate"]) != int(target_sample_rate):
            raise ValueError(
                f"帧缓存 {self.root} 的 target_sample_rate={meta['target_sample_rate']} "
                f"与本次 run 的 {target_sample_rate} 不一致：改过 data.audio_sample_rate "
                "必须重建缓存"
            )

        # 2) 模态：只要求本次真的会读的那些
        have = set(meta["modalities"])
        missing_modalities = sorted(set(need) - have)
        if missing_modalities:
            raise ValueError(
                f"帧缓存 {self.root} 只构建了模态 {sorted(have)}，本次 run 需要 "
                f"{missing_modalities}；请用 --modalities 重建缓存"
            )

        # 3) 句子覆盖 + 长度：缓存必须覆盖 DataFrame 的每一句、且不短于其最大帧号
        absent = [key for key in key_max_frame if key not in self.index]
        if absent:
            preview = absent[:5]
            raise ValueError(
                f"帧缓存 {self.root} 缺少 {len(absent)}/{len(key_max_frame)} 句，"
                f"例如 {preview}；缓存与当前 DataFrame 不同源，请重建"
            )
        for key, max_frame in key_max_frame.items():
            n_frames = int(self.index[key]["n_frames"])
            if n_frames <= int(max_frame):
                raise ValueError(
                    f"帧缓存句子 {key} 只有 {n_frames} 帧，"
                    f"但 DataFrame 里最大帧号是 {max_frame}；请重建缓存"
                )

        # 4) mask 覆盖：缺一个就整批失败，必须提前按被试汇总报错
        if "mask" in need:
            self._audit_mask_coverage(key_max_frame)

        # 4.5) 几何量：只校验两个会改变特征值的参数（器官 id 顺序、dist_topk）
        if geometry_cfg is not None:
            self._check_geometry(geometry_cfg, mask_values)

        # 5) 图像缺帧只做汇总（真正的失败点与 PNG 路径一致，在读那一帧时）
        n_missing, n_affected = self._count_missing(IMAGE_PRESENT_FILE, key_max_frame)
        print(
            f"[frame_cache] {self.root}：{len(self.index)} 句 / {meta['n_rows']} 帧，"
            f"模态 {sorted(have)}，S={meta['image_size']}，"
            f"sr={meta['target_sample_rate']}；图像缺 {n_missing} 帧"
            f"（涉及 {n_affected} 句，读到即报错）"
        )

    def _count_missing(self, filename: str, key_max_frame: dict[str, int]) -> tuple[int, int]:
        """统计某模态在 ``[0, 该句最大帧号]`` 区间内的缺帧数与涉及句数。

        Args:
            filename: ``IMAGE_PRESENT_FILE`` / ``MASK_PRESENT_FILE``。
            key_max_frame: ``{句子 key: 最大帧号}``。

        Returns:
            ``(缺帧总数, 有缺帧的句数)``。

        Note:
            只统计 DataFrame 会访问到的区间：句子尾部没被采样的帧不计入，否则报告里
            会混进大量与本次 run 无关的缺帧。
        """
        present = self._present(filename)
        n_missing = 0
        n_affected = 0
        for key, max_frame in key_max_frame.items():
            row0 = int(self.index[key]["row0"])
            flags = np.asarray(present[row0 : row0 + int(max_frame) + 1])
            missing = int(flags.size - np.count_nonzero(flags))
            if missing:
                n_missing += missing
                n_affected += 1
        return n_missing, n_affected

    def _check_geometry(self, geometry_cfg: dict, mask_values) -> None:
        """校验几何缓存与 ``model.geometry`` / ``data.mask_values`` 一致。

        只比两个会改变 22 维数值的参数：器官 id 顺序与 ``dist_topk``。算法改版导致的
        旧缓存由构建时的 ``--verify`` 抽检发现。

        Raises:
            ValueError: 未建几何缓存、维数不是 26、``dist_topk`` 或 ``mask_values`` 不一致。
        """
        meta = self.meta
        if "geometry" not in meta["modalities"]:
            raise ValueError(
                f"本次 run 启用了几何支线，但帧缓存 {self.root} 未建几何量；"
                "请重建并加 --geometry --mask-values ..."
            )
        # 延迟导入：scipy 只在真的带几何支线时才需要
        from data.mask_geometry import STATIC_DIM, VALID_DIM

        expected_dim = STATIC_DIM + VALID_DIM
        if int(meta.get("geometry_dim", -1)) != expected_dim:
            raise ValueError(
                f"帧缓存 {self.root} 的 geometry_dim={meta.get('geometry_dim')} 与代码的 "
                f"{expected_dim} 不一致（特征定义改过？）；请重建缓存"
            )
        if int(meta.get("geometry_topk", -1)) != int(geometry_cfg["dist_topk"]):
            raise ValueError(
                f"帧缓存 {self.root} 的 geometry_topk={meta.get('geometry_topk')} 与 "
                f"model.geometry.dist_topk={geometry_cfg['dist_topk']} 不一致；请重建缓存"
            )
        cached_values = [int(v) for v in (meta.get("geometry_mask_values") or [])]
        if cached_values != [int(v) for v in (mask_values or [])]:
            raise ValueError(
                f"帧缓存 {self.root} 的 geometry_mask_values={cached_values} 与 "
                f"data.mask_values={list(mask_values or [])} 不一致（器官 id 顺序变了）；"
                "请重建缓存"
            )

    def _audit_mask_coverage(self, key_max_frame: dict[str, int]) -> None:
        """请求 mask 时按被试汇总缺 mask 的帧数，有缺失直接报错。

        取代 :meth:`data.USCTIMITLoader.USCTIMITDataset._audit_mask_coverage` 的逐目录
        ``listdir``：缓存里已经有逐帧存在性标记，一次向量化统计就够，不再为 30 万帧
        各做一次文件名比对。

        Args:
            key_max_frame: ``{句子 key: 最大帧号}``。

        Raises:
            ValueError: 任一被试有缺 mask 帧时抛出；消息里给出每被试的缺帧数与前三例，
                并提示用 ``--subjects`` 只评估有 mask 的被试。

        Note:
            统计区间是 ``[0, 最大帧号]``，即所有可能进入窗口的帧：中心帧被裁到
            ``[half, max-half]`` 之后，邻帧恰好覆盖这一段，因此这一段必须全覆盖。
        """
        present = self._present(MASK_PRESENT_FILE)
        missing_by_subject: dict[str, int] = {}
        examples: list[str] = []
        for key, max_frame in key_max_frame.items():
            row0 = int(self.index[key]["row0"])
            flags = np.asarray(present[row0 : row0 + int(max_frame) + 1])
            bad = np.flatnonzero(flags == 0)
            if bad.size == 0:
                continue
            # key 形如 "<subject>/<task>"，被试就是第一段；按被试聚合才看得出该剔除谁
            subject = key.split("/", 1)[0]
            missing_by_subject[subject] = missing_by_subject.get(subject, 0) + int(bad.size)
            if len(examples) < 3:
                examples.append(f"{key} 帧 {int(bad[0])}")

        if missing_by_subject:
            raise ValueError(
                f"帧缓存 {self.root} 的 mask 覆盖不全：被试 {missing_by_subject}"
                f"（共 {sum(missing_by_subject.values())} 帧，示例 {examples}）。\n"
                "本地 mask 只覆盖部分被试，请只评估有 mask 的被试，或补齐 mask 后重建缓存"
            )

    # -- pickle 支持（Windows spawn / fork 都要能过） ---------------------
    def __getstate__(self):
        """pickle 前丢掉 memmap 句柄：句柄不能跨进程传递，且延迟重开没有代价。

        Returns:
            状态字典副本，其中 ``_maps`` 被清空；``meta`` / ``index`` / ``root`` 原样保留。
        """
        state = self.__dict__.copy()
        state["_maps"] = {}
        return state

    def __setstate__(self, state):
        """反 pickle：恢复状态；memmap 在 worker 里首次访问时重新 mmap。"""
        self.__dict__.update(state)


__all__ = [
    "SCHEMA_VERSION",
    "FrameCache",
    "CACHE_MODALITIES",
    "frame_key",
    "read_image_u8",
    "read_mask_u8",
    "read_mask_ids",
    "decode_mono_resampled",
    "IMAGE_FILE",
    "IMAGE_PRESENT_FILE",
    "MASK_FILE",
    "MASK_PRESENT_FILE",
    "AUDIO_FILE",
    "GEOMETRY_FILE",
    "META_NAME",
    "INDEX_NAME",
]
