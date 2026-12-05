"""整句帧缓存的构建脚本（``python -m data.build_frame_cache``）。

把「每个样本都要做的 PNG 解码 + Resize / mask 缩放 / 整段音频解码」一次性烘焙进
memmap（格式见 :mod:`data.frame_cache`）。缓存对读取端逐位等价：`/255`、通道复制、
mask 查表、仿射、音频切窗仍由数据集按原顺序做。

构建流程：

1. **枚举**：按 ``(subject, task)`` 分组，列目录得到每帧是否存在，
   ``n_frames = max(目录最大帧号, DataFrame 最大帧号) + 1``。命名规则
   （``_IMG_RE`` / ``_MASK_RE`` / ``_mask_path_from_image``）一律取自数据集类，
   因此 USC-TIMIT 的「帧号不补零」不会被写成第二份。
2. **填充**：进程池按句并行（各句帧区间互不重）。音频先解到 ``_audio_tmp/``，
   等全局采样点偏移算出来后再拷进 ``audio.f32``。

全部写入 ``<out>.building/``，``meta.json`` 最后写、写完才改名成 ``<out>``；
读取端以 ``meta.json`` 存在作为「构建完整」的唯一标记，中断只会留下 ``.building/``。

不缓存几何量（几何量要在原分辨率 mask 上算），带几何支线的流水线仍会读 mask PNG。

用法::

    # USC-annot-16（帧级 DataFrame 由训练脚本首次运行时生成）
    python -m data.build_frame_cache --dataset annot16 \
    --csv /home/woody/iwi5/iwi5377h/rtmri/data/USC-annot-16/DataFrame-annot-16.csv \
    --out /home/woody/iwi5/iwi5377h/rtmri/data/preprocessed/USC-annot-16/frame_cache_s128 --image-size 128 \
    --modalities image mask audio \
    --geometry --mask-values 1 2 3 4 --workers 8 --verify 200


    # USC-TIMIT（跨域评估专用，可只构建部分被试）
    python -m data.build_frame_cache --dataset timit --root /home/woody/iwi5/iwi5377h/rtmri/data/USC-TIMIT \\
        --out /home/woody/iwi5/iwi5377h/rtmri/data/preprocessed/USC-TIMIT/frame_cache_s128 --modalities image mask audio --subjects f1

先估体积再构建：加 ``--dry-run``。构建完抽检：加 ``--verify 200``。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data.frame_cache import (
    AUDIO_FILE,
    CACHE_MODALITIES,
    GEOMETRY_FILE,
    IMAGE_FILE,
    IMAGE_PRESENT_FILE,
    INDEX_NAME,
    MASK_FILE,
    MASK_PRESENT_FILE,
    META_NAME,
    SCHEMA_VERSION,
    FrameCache,
    decode_mono_resampled,
    frame_key,
    read_image_u8,
    read_mask_ids,
    read_mask_u8,
)
from data.mask_geometry import (
    DEFAULT_DIST_TOPK,
    STATIC_DIM,
    VALID_DIM,
    frame_geometry,
)

#: 构建期音频临时文件目录名（位于 ``<out>.building/`` 内，重命名前删除）
_AUDIO_TMP_DIR = "_audio_tmp"
#: 几何量每帧维数（static 22 + valid 4）；写到 meta 供读取端校验
GEOMETRY_DIM = STATIC_DIM + VALID_DIM
#: 进度打印间隔（句数）：太密会淹没日志，太疏看不出卡住
_PROGRESS_EVERY = 25
#: ``--verify`` 默认抽检种子；固定值让「同一缓存重跑抽检」结果可复现
_VERIFY_SEED = 20240601


# ---------------------------------------------------------------------------
# 句子枚举
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class _Sentence:
    """一句话在缓存里的落位信息。

    Attributes:
        key: 缓存 key（``"<subject>/<task>"``）。
        subject / task: 被试与任务（TIMIT 的 task 是句子 stem）；只用于统计与日志。
        image_dir / mask_dir: 该句图像 / mask 目录；``None`` 表示本次不构建该模态。
        image_names / mask_names: ``{帧号: 文件名}``，来自目录列表；缺帧不在字典里。
        audio_path: 该句 wav 路径；``None`` 表示本次不构建 audio。
        n_frames: 该句帧数（帧号 0..n_frames-1）。
        row0: 第 0 帧在 memmap 里的行偏移（枚举阶段为 0，分配后回填）。
        audio_off / audio_len: 该句波形在 ``audio.f32`` 里的偏移与采样点数（回填）。
    """

    key: str
    subject: str
    task: str
    image_dir: Path | None
    image_names: dict[int, str]
    mask_dir: Path | None
    mask_names: dict[int, str] | None
    audio_path: Path | None
    n_frames: int
    row0: int = 0
    audio_off: int = 0
    audio_len: int = 0


def _list_frames(directory: Path | None, pattern) -> dict[int, str]:
    """列出一个帧目录并按数据集的正则解析帧号，返回 ``{帧号: 文件名}``。

    Args:
        directory: 帧文件目录；``None`` 或不存在时返回空字典（整个被试没 mask 是常态）。
        pattern: 数据集类属性 ``_IMG_RE`` / ``_MASK_RE``，必须含一个捕获帧号的组。

    Note:
        用 ``search``：两个数据集的文件名都以句子 stem 开头、帧号在末尾。正则取自数据集类，
        所以 TIMIT 的「不补零帧号」不会在这里被重新定义一次。
    """
    if directory is None or not directory.is_dir():
        return {}
    frames: dict[int, str] = {}
    for name in os.listdir(directory):
        match = pattern.search(name)
        if match is not None:
            frames[int(match.group(1))] = name
    return frames


def enumerate_sentences(
    dataframe, dataset_cls, modalities, geometry: bool = False
) -> list[_Sentence]:
    """把 DataFrame 归纳成「一句一条」的缓存落位表。

    Args:
        dataframe: 帧级 DataFrame，需含 ``subject`` / ``task`` / ``frame_idx`` /
            ``image_path`` / ``audio_path``；应当是完整帧集合（与 train/val 划分无关）。
        dataset_cls: 数据集类，命名规则与 ``_mask_path_from_image`` 全部取自它。
        modalities: 本次要构建的模态集合。
        geometry: 是否同时构建几何量；几何量要读**原分辨率** mask，所以为 True 时
            无论 ``modalities`` 是否含 mask 都会列 mask 目录。

    Returns:
        按 ``(subject, task)`` 顺序排列的句子列表；``row0`` / ``audio_off`` / ``audio_len``
        尚未回填。

    Raises:
        ValueError: 模态非法、DataFrame 缺列，或某句图像目录不存在。
        RuntimeError: DataFrame 里没有任何句子。
    """
    unknown = sorted(set(modalities) - set(CACHE_MODALITIES))
    if unknown:
        raise ValueError(
            f"未知模态 {unknown}，只允许 {list(CACHE_MODALITIES)}"
        )
    need_image = "image" in modalities
    need_mask = "mask" in modalities
    need_audio = "audio" in modalities
    # 几何量必须读 mask 文件（原分辨率），因此与 mask 模态共用目录列表
    need_mask_files = need_mask or geometry

    required = ["subject", "task", "frame_idx", "image_path", "audio_path"]
    missing_cols = [col for col in required if col not in dataframe.columns]
    if missing_cols:
        raise ValueError(f"DataFrame 缺列 {missing_cols}，无法枚举句子")

    sentences: list[_Sentence] = []
    for (subject, task), group in dataframe.groupby(["subject", "task"], sort=False):
        # 同一句的所有行共享同一个图像目录 / wav 路径，取首行即可
        first_image = str(group["image_path"].iloc[0])
        image_dir = Path(first_image).parent
        mask_path_of_first = dataset_cls._mask_path_from_image(first_image)
        mask_dir = Path(mask_path_of_first).parent

        if need_image and not image_dir.is_dir():
            raise ValueError(
                f"句子 {frame_key(subject, task)} 的图像目录不存在: {image_dir}；"
                "DataFrame 与数据集目录不同源，请重建 DataFrame"
            )

        image_names = _list_frames(image_dir, dataset_cls._IMG_RE) if need_image else {}
        mask_names = (
            _list_frames(mask_dir, dataset_cls._MASK_RE) if need_mask_files else {}
        )

        max_df_frame = int(group["frame_idx"].max())
        # 帧数取「目录最大帧号」与「DataFrame 最大帧号」的较大者：多帧窗口要读邻帧，
        # 目录里可能存在 DataFrame 因丢标签行而没列出的帧（USC-TIMIT 的常态）
        max_dir_frame = max(image_names) if image_names else 0
        sentences.append(
            _Sentence(
                key=frame_key(subject, task),
                subject=str(subject),
                task=str(task),
                image_dir=image_dir if need_image else None,
                image_names=image_names,
                mask_dir=mask_dir if need_mask_files else None,
                mask_names=mask_names if need_mask_files else None,
                audio_path=Path(str(group["audio_path"].iloc[0])) if need_audio else None,
                n_frames=max(max_dir_frame, max_df_frame) + 1,
            )
        )

    if not sentences:
        raise RuntimeError("DataFrame 里没有任何 (subject, task) 组合，无法构建缓存")
    return sentences


# ---------------------------------------------------------------------------
# 并行填充：worker 侧
# ---------------------------------------------------------------------------
#: worker 进程内缓存的 memmap：{building 目录: {名字: memmap}}；每个进程只需打开一次
_WORKER_MAPS: dict[str, dict] = {}


def _worker_maps(job: dict) -> dict:
    """在 worker 进程里打开（并复用）构建目录下的 memmap。

    Args:
        job: 单个句子的任务字典，需要 ``building`` / ``image_size`` / ``n_rows`` /
            ``n_audio_samples`` / ``need_image`` / ``need_mask`` / ``need_audio`` /
            ``need_geometry``。

    Returns:
        ``{"image", "image_present", "mask", "mask_present", "audio", "geometry"}``
        中实际需要的键 → ``np.memmap``（``mode="r+"``，可写）。

    Note:
        进程池按句分散写入，各句区间互不重叠，所以多个 worker 同时写同一个文件是安全的
        （不同文件偏移）。这里不做任何加锁。
    """
    building = job["building"]
    maps = _WORKER_MAPS.get(building)
    if maps is not None:
        return maps

    root = Path(building)
    n_rows = int(job["n_rows"])
    image_size = int(job["image_size"])
    maps = {}
    if job["need_image"]:
        maps["image"] = np.memmap(
            root / IMAGE_FILE, np.uint8, mode="r+",
            shape=(n_rows, image_size, image_size),
        )
        maps["image_present"] = np.memmap(
            root / IMAGE_PRESENT_FILE, np.uint8, mode="r+", shape=(n_rows,),
        )
    if job["need_mask"]:
        maps["mask"] = np.memmap(
            root / MASK_FILE, np.uint8, mode="r+",
            shape=(n_rows, image_size, image_size),
        )
        maps["mask_present"] = np.memmap(
            root / MASK_PRESENT_FILE, np.uint8, mode="r+", shape=(n_rows,),
        )
    if job["need_audio"]:
        maps["audio"] = np.memmap(
            root / AUDIO_FILE, np.float32, mode="r+",
            shape=(int(job["n_audio_samples"]),),
        )
    if job["need_geometry"]:
        maps["geometry"] = np.memmap(
            root / GEOMETRY_FILE, np.float32, mode="r+",
            shape=(n_rows, int(job["geometry_dim"])),
        )
    _WORKER_MAPS[building] = maps
    return maps


def _fill_sentence(job: dict) -> int:
    """填充单个句子的图像 / mask 帧行与该句音频波形，返回写入的图像帧数。

    Args:
        job: 任务字典（见 :func:`_build_job`）。

    Raises:
        ValueError: 图像缺失 / mask 不是 8 位单通道。
        OSError: PNG 无法解码。

    Note:
        缺帧写 ``present=0`` 且像素留 0，**不**报错：真正读取时
        :meth:`data.frame_cache.FrameCache._window` 会报，与 PNG 路径的
        FileNotFoundError 时机一致（读到那一帧才炸）。
    """
    maps = _worker_maps(job)
    image_size = int(job["image_size"])
    row0 = int(job["row0"])
    n_written = 0

    # 1) 图像：逐帧解码 + Resize，写到该句自己的行区间
    if job["need_image"]:
        rows = maps["image"]
        present = maps["image_present"]
        image_dir = Path(job["image_dir"])
        for frame in range(int(job["n_frames"])):
            name = job["image_names"].get(frame)
            row = row0 + frame
            if name is None:
                present[row] = 0
                rows[row] = 0
                continue
            rows[row] = read_image_u8(image_dir / name, image_size)
            present[row] = 1
            n_written += 1

    # 2) mask：同一套行区间，存原始灰度（查表在读取端做，mask_values 变了不用重建）
    if job["need_mask"]:
        rows = maps["mask"]
        present = maps["mask_present"]
        mask_dir = Path(job["mask_dir"]) if job["mask_dir"] else None
        for frame in range(int(job["n_frames"])):
            name = job["mask_names"].get(frame) if job["mask_names"] else None
            row = row0 + frame
            if name is None:
                present[row] = 0
                rows[row] = 0
                continue
            rows[row] = read_mask_u8(mask_dir / name, image_size)
            present[row] = 1

    # 3) 音频：把第一步解码好的临时文件拷贝到全局波形的本句区间
    if job["need_audio"]:
        audio = maps["audio"]
        off = int(job["audio_off"])
        length = int(job["audio_len"])
        if length:
            waveform = np.fromfile(job["audio_tmp"], dtype=np.float32, count=length)
            if waveform.size != length:
                raise ValueError(
                    f"句子 {job['key']} 的临时音频只有 {waveform.size} 个采样点，"
                    f"预期 {length}（临时文件被截断？请重跑）"
                )
            audio[off : off + length] = waveform

    # 4) 几何量：读**原分辨率** mask 查表后逐帧算静态量（不能用 mask.u8 的缩放结果）
    if job["need_geometry"]:
        rows = maps["geometry"]
        mask_dir = Path(job["mask_dir"]) if job["mask_dir"] else None
        # 灰度 → 类别 id 的 LUT，与数据集的 data.mask_values 同口径
        lut = np.zeros(256, dtype=np.uint8)
        for idx, value in enumerate(job["geometry_mask_values"]):
            lut[int(value)] = idx + 1
        for frame in range(int(job["n_frames"])):
            name = job["mask_names"].get(frame) if job["mask_names"] else None
            row = row0 + frame
            if name is None:
                # 缺 mask：整行留 0（valid 全 0）。几何流水线的 modalities 含 mask，
                # 缺失会在 check_compat 的 mask 审计里提前报错
                rows[row] = 0.0
                continue
            static, valid = frame_geometry(
                read_mask_ids(mask_dir / name, lut), topk=int(job["geometry_topk"])
            )
            rows[row] = np.concatenate([static, valid])

    return n_written


def _decode_sentence_audio(job: dict) -> int:
    """解码该句波形到临时文件，返回采样点数（用于算全局偏移）。

    Note:
        单独一遍解码：``audio.f32`` 长度只有解完才知道，没长度无法预分配 memmap；
        落临时文件是为了避免 TIMIT 全量 ~1GB 波形解两次。
    """
    waveform = decode_mono_resampled(job["audio_path"], int(job["target_sample_rate"]))
    Path(job["audio_tmp"]).parent.mkdir(parents=True, exist_ok=True)
    waveform.tofile(job["audio_tmp"])
    return int(waveform.size)


# ---------------------------------------------------------------------------
# 构建主流程
# ---------------------------------------------------------------------------
def _allocate(path: Path, nbytes: int) -> None:
    """创建一个正好 ``nbytes`` 字节的空文件，供 memmap 预分配。

    Args:
        path: 目标文件路径（父目录必须已存在）。
        nbytes: 字节数；0 表示空文件（该模态没有任何帧）。

    Note:
        用 ``truncate`` 而不是真写零：Linux 上得到稀疏文件，几十 GB 的缓存不会把磁盘
        立刻写满；``memmap`` 读未写过的区域得到 0，正是我们要的初始值。
    """
    with open(path, "wb") as handle:
        handle.truncate(nbytes)


def _run_jobs(jobs: list[dict], func, workers: int, label: str) -> list:
    """把 ``func`` 并行映射到 ``jobs`` 并打进度，返回与输入同序的结果。

    Args:
        jobs: 每句的任务字典（只含 str / int / dict / list，可 pickle）。
        func: 模块级 worker 函数；spawn 模式下必须是模块级。
        workers: 进程数；``<= 1`` 时当前进程串行（便于调试与打栈）。
        label: 进度日志前缀。

    Note:
        逐句提交而不切块：句子大小差异很大，均匀切块会造成长尾。
    """
    if workers <= 1:
        results = []
        for done, job in enumerate(jobs, start=1):
            results.append(func(job))
            if done % _PROGRESS_EVERY == 0 or done == len(jobs):
                print(f"[build_frame_cache] {label} {done}/{len(jobs)}", flush=True)
        return results

    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(func, job): idx for idx, job in enumerate(jobs)}
        for done, future in enumerate(futures, start=1):
            idx = futures[future]
            results[idx] = future.result()
            if done % _PROGRESS_EVERY == 0 or done == len(jobs):
                print(f"[build_frame_cache] {label} {done}/{len(jobs)}", flush=True)
    return results


def _build_job(
    sentence: _Sentence,
    building: Path,
    image_size: int,
    target_sample_rate: int,
    n_rows: int,
    n_audio_samples: int,
    need,
    geometry: bool = False,
    geometry_topk: int = 0,
    geometry_mask_values=None,
    audio_tmp: Path | None = None,
) -> dict:
    """把一个 :class:`_Sentence` 摊平成可以 pickle 给 worker 的任务字典。

    Args:
        sentence: 句子落位信息（含已回填的 ``row0`` / ``audio_off`` / ``audio_len``）。
        building: 构建中的临时目录（``<out>.building``）。
        image_size: 图像边长。
        target_sample_rate: 目标采样率（只在解码任务里用到）。
        n_rows: 全局帧数（memmap 第一维）。
        n_audio_samples: 全局采样点数（``audio.f32`` 长度）。
        need: 要构建的模态集合。
        geometry: 是否同时构建几何量。
        geometry_topk: 几何量器官间距的 top-k（``model.geometry.dist_topk``）。
        geometry_mask_values: 4 个器官灰度值（几何 LUT 用）。
        audio_tmp: 该句音频临时文件路径；解码任务必填，填充任务可缺省。

    Returns:
        纯数据字典：不含对象引用，跨进程 pickle 成本只与句内帧数有关。
    """
    return {
        "key": sentence.key,
        "building": str(building),
        "image_size": int(image_size),
        "target_sample_rate": int(target_sample_rate),
        "n_rows": int(n_rows),
        "n_audio_samples": int(n_audio_samples),
        "need_image": "image" in need,
        "need_mask": "mask" in need,
        "need_audio": "audio" in need,
        "need_geometry": bool(geometry),
        "geometry_topk": int(geometry_topk),
        "geometry_mask_values": list(geometry_mask_values or []),
        "geometry_dim": GEOMETRY_DIM,
        "image_dir": str(sentence.image_dir) if sentence.image_dir else None,
        "image_names": sentence.image_names,
        "mask_dir": str(sentence.mask_dir) if sentence.mask_dir else None,
        "mask_names": sentence.mask_names,
        "audio_path": str(sentence.audio_path) if sentence.audio_path else None,
        "audio_tmp": str(audio_tmp) if audio_tmp is not None else None,
        "row0": int(sentence.row0),
        "n_frames": int(sentence.n_frames),
        "audio_off": int(sentence.audio_off),
        "audio_len": int(sentence.audio_len),
    }


def _estimate_size(
    sentences: list[_Sentence], image_size: int, target_sample_rate: int, modalities,
    geometry: bool = False,
) -> dict:
    """估算缓存体积（构建前先看能不能塞进磁盘 / 配额）。

    Args:
        sentences: 枚举产物（``audio_len`` 尚未解码，用 wav 头部信息估算）。
        image_size: 图像边长。
        target_sample_rate: 音频目标采样率；用于把原始采样点数换算成重采样后的长度。
        modalities: 要构建的模态集合。
        geometry: 是否包含几何量（104 B/帧）。

    Returns:
        ``{"帧级模态字节": int, "音频字节(估)": int, "总字节(估)": int, "帧数": int}``。
        帧级部分（图像 / mask / 存在性标记）是精确值；音频部分是估算——重采样后的精确
        采样点数只有解码后才知道。

    Note:
        "精确 / 估算"的标注很重要：``--dry-run`` 的数字是用来决定「要不要构建」的，
        音频部分差几十个采样点不影响判断，但把它当精确值去核对构建结果就会误报。
    """
    n_frames = sum(int(s.n_frames) for s in sentences)
    rows = {"image": 0, "mask": 0, "geometry": 0}
    for sentence in sentences:
        if "image" in modalities:
            # 逐帧 S*S 像素 + 1 字节存在性标记
            rows["image"] += int(sentence.n_frames) * (image_size * image_size + 1)
        if "mask" in modalities:
            rows["mask"] += int(sentence.n_frames) * (image_size * image_size + 1)
    if geometry:
        rows["geometry"] = n_frames * GEOMETRY_DIM * 4  # float32 × 26 维
    frame_bytes = sum(rows.values())

    audio_bytes = 0
    if "audio" in modalities:
        audio_bytes = _estimate_audio_bytes(sentences, target_sample_rate)

    return {
        "帧数": n_frames,
        "帧级模态字节": frame_bytes,
        "音频字节(估)": audio_bytes,
        "总字节(估)": frame_bytes + audio_bytes,
    }


def _estimate_audio_bytes(sentences: list[_Sentence], target_sample_rate: int) -> int:
    """用 wav 头部的采样点数估算重采样后的音频体积（只读头部，不解码）。

    Args:
        sentences: 枚举产物，``audio_path`` 必须已填。
        target_sample_rate: 音频目标采样率（Hz）。

    Returns:
        估算字节数（``4 字节/采样点 × 估算采样点数`` 之和）。

    Raises:
        RuntimeError: ``torchaudio.info`` 读不到某个 wav 时由 torchaudio 抛出。

    Note:
        30 万帧对应 851 个 wav，头部读取足够快。重采样后的长度与
        ``num_frames * target / orig`` 可能差一个采样点（滤波核边界），所以调用方必须
        把它当估算值。
    """
    import torchaudio

    total = 0
    for sentence in sentences:
        if sentence.audio_path is None:
            continue
        info = torchaudio.info(str(sentence.audio_path))
        # 4 字节/采样点 × 重采样后长度；长度按比例换算，取整误差 ±1 采样点
        total += int(round(info.num_frames * 4 * target_sample_rate / info.sample_rate))
    return total


def build_frame_cache(
    dataframe,
    out_dir,
    *,
    dataset_cls,
    image_size: int = 128,
    target_sample_rate: int = 16000,
    modalities=("image", "mask", "audio"),
    workers: int = 1,
    dry_run: bool = False,
    overwrite: bool = False,
    verify: int = 0,
    dataset_name: str = "",
    source_root=None,
    geometry: bool = False,
    geometry_topk: int = DEFAULT_DIST_TOPK,
    mask_values=None,
) -> dict:
    """构建整句帧缓存（枚举 → 并行填充）。

    Args:
        dataframe: 完整帧级 DataFrame（不做 train/val 过滤）。
        out_dir: 目标缓存目录；构建期间写到 ``<out_dir>.building``。
        dataset_cls: 数据集类，命名规则与 mask 路径派生取自它。
        image_size: 图像边长 S，必须与 ``model.image_encoder.img_size`` 一致。
        target_sample_rate: 音频目标采样率，必须与 ``data.audio_sample_rate`` 一致。
        modalities: 要构建的模态集合。
        workers: 并行进程数；1 表示串行。
        dry_run: True 时只打印体积估算，不写文件。
        overwrite: True 时允许覆盖已存在的 ``out_dir``。
        verify: >0 时构建完抽检这么多帧，与直接解码 PNG 的结果比较。
        dataset_name / source_root: 只能写进 ``meta.json``（源追溯用）。
        geometry: True 时额外构建逐帧几何量（``geometry.f32``，26 维静态量）。
        geometry_topk: 几何量器官间距的 top-k（``model.geometry.dist_topk``）。
        mask_values: 4 个器官灰度值；``geometry=True`` 时必填（几何 LUT 用）。

    Returns:
        ``meta.json`` 内容；``dry_run=True`` 时返回估算字典。

    Raises:
        ValueError: 模态非法、目录已存在且未给 ``overwrite``、几何缺 ``mask_values``、
            抽检不一致。
        RuntimeError: 枚举不到任何句子。

    Note:
        结果与并行度无关：每帧只取决于自己的 PNG，音频只取决于自己的 wav，所以两次构建
        的数据文件逐字节相同（``meta.json`` 里的 ``built_at`` 除外）。
    """
    need = tuple(modalities)
    if geometry and (not mask_values or len(mask_values) != 4):
        raise ValueError(
            "构建几何量需要 --mask-values 给出 4 个器官灰度值（灰度→器官 id 的顺序会影响"
            f"特征值），实际得到: {mask_values!r}"
        )
    sentences = enumerate_sentences(dataframe, dataset_cls, need, geometry=geometry)
    n_rows = sum(int(sentence.n_frames) for sentence in sentences)

    if dry_run:
        estimate = _estimate_size(
            sentences, image_size, target_sample_rate, need, geometry=geometry
        )
        print(
            f"[build_frame_cache] (dry-run) {len(sentences)} 句 / {estimate['帧数']} 帧，"
            f"模态 {sorted(need)}，S={image_size}，sr={target_sample_rate}"
        )
        print(
            "[build_frame_cache] (dry-run) 帧级精确 "
            f"{estimate['帧级模态字节'] / 2**30:.2f} GiB；音频估算 "
            f"{estimate['音频字节(估)'] / 2**30:.2f} GiB；合计约 "
            f"{estimate['总字节(估)'] / 2**30:.2f} GiB"
        )
        return estimate

    out_dir = Path(out_dir)
    building = _prepare_building_dir(out_dir, overwrite=overwrite)

    # ── 第 1 步：先解码音频 ──────────────────────────────────────────────
    # audio.f32 的长度只有解完才知道，没长度就无法预分配 memmap，所以音频单独走一遍；
    # 临时文件避免把 ~1GB 的 TIMIT 波形解码两次
    if "audio" in need:
        audio_tmp_dir = building / _AUDIO_TMP_DIR
        audio_jobs = [
            _build_job(
                sentence, building, image_size, target_sample_rate, n_rows, 0, need,
                audio_tmp=audio_tmp_dir / f"{index:06d}.f32",
            )
            for index, sentence in enumerate(sentences)
        ]
        lengths = _run_jobs(audio_jobs, _decode_sentence_audio, workers, "音频解码")
        for sentence, length in zip(sentences, lengths):
            sentence.audio_len = int(length)
    n_audio_samples = sum(int(sentence.audio_len) for sentence in sentences)

    # ── 第 2 步：算偏移并预分配文件 ──────────────────────────────────────
    row_cursor = 0
    audio_cursor = 0
    for sentence in sentences:
        sentence.row0 = row_cursor
        row_cursor += int(sentence.n_frames)
        sentence.audio_off = audio_cursor
        audio_cursor += int(sentence.audio_len)
    # 两处累加都必须与枚举阶段的统计一致；不一致说明 n_frames / audio_len 被改过
    if row_cursor != n_rows:
        raise ValueError(
            f"帧数统计不一致：累加 {row_cursor} vs 枚举 {n_rows}"
        )
    if audio_cursor != n_audio_samples:
        raise ValueError(
            f"采样点数统计不一致：累加 {audio_cursor} vs 解码 {n_audio_samples}"
        )

    if "image" in need:
        _allocate(building / IMAGE_FILE, n_rows * image_size * image_size)
        _allocate(building / IMAGE_PRESENT_FILE, n_rows)
    if "mask" in need:
        _allocate(building / MASK_FILE, n_rows * image_size * image_size)
        _allocate(building / MASK_PRESENT_FILE, n_rows)
    if "audio" in need:
        _allocate(building / AUDIO_FILE, n_audio_samples * 4)
    if geometry:
        _allocate(building / GEOMETRY_FILE, n_rows * GEOMETRY_DIM * 4)

    # ── 第 3 步：并行填充帧行（顺带把临时音频拷进 audio.f32） ────────────
    fill_jobs = [
        _build_job(
            sentence, building, image_size, target_sample_rate, n_rows, n_audio_samples,
            need,
            geometry=geometry,
            geometry_topk=geometry_topk,
            geometry_mask_values=mask_values,
            # 临时文件编号必须与第 1 步一致，否则拷贝会读到别人的句子
            audio_tmp=(
                building / _AUDIO_TMP_DIR / f"{index:06d}.f32"
                if "audio" in need else None
            ),
        )
        for index, sentence in enumerate(sentences)
    ]
    started = time.time()
    _run_jobs(fill_jobs, _fill_sentence, workers, "帧填充")
    print(
        f"[build_frame_cache] 填充完成，用时 {time.time() - started:.1f}s", flush=True
    )

    # ── 第 4 步：索引 + 元数据（meta.json 最后写，它是完整性标记） ────────
    index = {
        sentence.key: {
            "row0": int(sentence.row0),
            "n_frames": int(sentence.n_frames),
            "audio_off": int(sentence.audio_off),
            "audio_len": int(sentence.audio_len),
            "audio_path": str(sentence.audio_path) if sentence.audio_path else None,
            "image_dir": str(sentence.image_dir) if sentence.image_dir else None,
            "mask_dir": str(sentence.mask_dir) if sentence.mask_dir else None,
        }
        for sentence in sentences
    }
    (building / INDEX_NAME).write_text(
        json.dumps(index, ensure_ascii=False), encoding="utf-8"
    )
    meta = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "source_root": str(source_root) if source_root else None,
        "image_size": int(image_size),
        "target_sample_rate": int(target_sample_rate),
        "modalities": sorted(need) + (["geometry"] if geometry else []),
        "n_rows": int(n_rows),
        "n_sentences": len(sentences),
        "n_audio_samples": int(n_audio_samples),
        # 几何量：只记影响特征值的三个量（读取端 check_compat 校验前两项）
        "geometry_dim": GEOMETRY_DIM,
        "geometry_topk": int(geometry_topk) if geometry else None,
        "geometry_mask_values": [int(v) for v in (mask_values or [])] if geometry else None,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (building / META_NAME).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ── 第 5 步：抽检（在 building 目录里做，通过后才对外发布） ──────────
    if verify and verify > 0:
        _verify_against_png(sentences, building, verify, seed=_VERIFY_SEED)
        print(f"[build_frame_cache] --verify {verify} 抽检通过", flush=True)

    # ── 第 6 步：删临时目录并原子发布 ────────────────────────────────────
    _release_maps(building)
    _remove_tree(building / _AUDIO_TMP_DIR)
    _publish(building, out_dir)
    print(f"[build_frame_cache] 完成：{out_dir}", flush=True)
    return meta


def _prepare_building_dir(out_dir: Path, *, overwrite: bool) -> Path:
    """准备 ``<out>.building`` 临时目录，并检查目标目录是否已存在。

    Args:
        out_dir: 最终缓存目录。
        overwrite: 是否允许覆盖已存在的最终目录。

    Returns:
        构建用的临时目录（已创建且为空）。

    Raises:
        ValueError: 最终目录已存在且未给 ``overwrite`` 时抛出。

    Note:
        最终目录在构建完成前完全不动：只有 :func:`_publish` 才会改名。因此「训练正在
        读旧缓存时误跑构建」不会让训练读到半份数据；但要在读端真正换新缓存，仍需自己
        停掉训练（memmap 已打开的文件句柄不会跟着改名）。
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and not overwrite:
        raise ValueError(
            f"{out_dir} 已存在；要重建请加 --overwrite（会先删掉旧缓存）"
        )
    building = out_dir.parent / f"{out_dir.name}.building"
    _remove_tree(building)
    building.mkdir(parents=True)
    return building


def _release_maps(building: Path) -> None:
    """释放本进程持有的 building 目录 memmap 句柄。

    WINDOWS: 目录内还有打开的句柄时 Path.rename 会报 WinError 5，因此发布前必须丢句柄；
    np.memmap 在对象被回收时解除映射。
    """
    maps = _WORKER_MAPS.pop(str(building), None)
    if maps:
        maps.clear()
    import gc

    gc.collect()


def _publish(building: Path, out_dir: Path) -> None:
    """把构建好的临时目录改名成最终目录（``overwrite`` 时先删旧的）。

    Args:
        building: 已完成后缀为 ``.building`` 的临时目录。
        out_dir: 最终缓存目录。

    Note:
        改名在同一文件系统内是原子的；读者看到 ``out_dir`` 时它一定完整（``meta.json``
        已在改名之前写好）。
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        _remove_tree(out_dir)
    building.rename(out_dir)


def _remove_tree(path: Path) -> None:
    """递归删除目录（不存在时静默返回）。

    Args:
        path: 要删除的目录。

    Note:
        Windows 上 memmap 句柄未关闭时会删不掉；``--overwrite`` 若报 ``PermissionError``，
        说明还有别的进程（训练 / 评估）在使用旧缓存，先停掉它。
    """
    if not path.exists():
        return
    import shutil

    shutil.rmtree(path)


# ---------------------------------------------------------------------------
# 抽检
# ---------------------------------------------------------------------------
def _verify_against_png(
    sentences: list[_Sentence], cache_root: Path, n_samples: int, seed: int = _VERIFY_SEED
) -> None:
    """随机抽检「句子-帧」，与直接解码 PNG / wav 的结果做逐位比较。

    Args:
        sentences: 枚举产物（含已回填的 ``row0`` / ``audio_off``）。
        cache_root: 待检查的缓存目录（可以还是 ``.building``）。
        n_samples: 抽样帧数；句子数少于该值时按句均匀抽取。
        seed: 抽样随机种子；固定值让「同一份缓存重跑抽检」结论可复现。

    Raises:
        ValueError: 任一抽检帧的图像 / mask 像素 / 几何量 / 音频波形不一致时抛出，
            消息里给出句子 key、帧号与不一致的像素（维）数。

    Note:
        音频额外抽 5 句整段比较：音频不按帧抽，单独比较更能反映「重采样配置变了」这类问题。
    """
    cache = FrameCache.open(cache_root)
    image_size = int(cache.meta["image_size"])
    rng = random.Random(seed)

    # 候选帧：有图像用图像，纯几何构建（未建 image）时用 mask
    candidates = [
        (sentence, frame)
        for sentence in sentences
        if sentence.image_names or sentence.mask_names
        for frame in sorted(sentence.image_names or sentence.mask_names or {})
    ]
    if not candidates:
        print("[build_frame_cache] --verify 无可用帧，跳过抽检")
        return

    has_mask = "mask" in cache.meta["modalities"]
    has_geometry = "geometry" in cache.meta["modalities"]
    geo_lut = np.zeros(256, dtype=np.uint8)
    for idx, value in enumerate(cache.meta.get("geometry_mask_values") or []):
        geo_lut[int(value)] = idx + 1
    geo_topk = int(cache.meta.get("geometry_topk") or DEFAULT_DIST_TOPK)

    picked = rng.sample(candidates, min(int(n_samples), len(candidates)))
    for sentence, frame in picked:
        image_name = sentence.image_names.get(frame) if sentence.image_names else None
        if image_name is not None:
            actual = cache.image_window(sentence.key, frame, 0)[0]
            expected = read_image_u8(sentence.image_dir / image_name, image_size)
            if not np.array_equal(actual, expected):
                diff = int(np.count_nonzero(actual != expected))
                raise ValueError(
                    f"抽检失败（图像）：{sentence.key} 帧 {frame} 有 {diff} 个像素不一致"
                )

        mask_name = (sentence.mask_names or {}).get(frame)
        if has_mask:
            if mask_name is None:
                # 构建时记为缺 mask；抽检只要求存在性标记一致
                if cache.mask_window(sentence.key, frame, 0)[0].any():
                    raise ValueError(
                        f"抽检失败（mask 存在性）：{sentence.key} 帧 {frame} 缺 mask，"
                        "但缓存里不是全 0"
                    )
            else:
                actual_mask = cache.mask_window(sentence.key, frame, 0)[0]
                expected_mask = read_mask_u8(sentence.mask_dir / mask_name, image_size)
                if not np.array_equal(actual_mask, expected_mask):
                    diff = int(np.count_nonzero(actual_mask != expected_mask))
                    raise ValueError(
                        f"抽检失败（mask）：{sentence.key} 帧 {frame} 有 {diff} 个像素不一致"
                    )

        if has_geometry:
            actual_geo = cache.geometry_window(sentence.key, frame, 0)[0]
            if mask_name is None:
                expected_geo = np.zeros(GEOMETRY_DIM, dtype=np.float32)
            else:
                static, valid = frame_geometry(
                    read_mask_ids(sentence.mask_dir / mask_name, geo_lut), topk=geo_topk
                )
                expected_geo = np.concatenate([static, valid])
            if not np.array_equal(actual_geo, expected_geo):
                diff = int(np.count_nonzero(actual_geo != expected_geo))
                raise ValueError(
                    f"抽检失败（几何量）：{sentence.key} 帧 {frame} 有 {diff} 维不一致"
                )

    if "audio" in cache.meta["modalities"]:
        audio_sentences = rng.sample(sentences, min(5, len(sentences)))
        for sentence in audio_sentences:
            actual = np.asarray(cache.audio(sentence.key))
            expected = decode_mono_resampled(
                sentence.audio_path, int(cache.meta["target_sample_rate"])
            )
            if actual.shape != expected.shape or not np.array_equal(actual, expected):
                raise ValueError(
                    f"抽检失败（音频）：{sentence.key} 长度 {actual.shape[0]} vs "
                    f"{expected.shape[0]}，或采样值不一致"
                )

    # 抽检用的 memmap 必须先释放，否则 Windows 上无法重命名 building 目录
    cache._maps.clear()
    import gc

    gc.collect()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。

    Returns:
        已注册全部参数的 ``ArgumentParser``。
    """
    parser = argparse.ArgumentParser(
        description="构建整句帧缓存（PNG / mask / wav → memmap）",
    )
    parser.add_argument(
        "--dataset",
        choices=("annot16", "timit"),
        required=True,
        help="annot16：读帧级 DataFrame CSV；timit：扫 data/USC-TIMIT 目录树",
    )
    parser.add_argument(
        "--csv",
        default="data/USC-annot-16/DataFrame-annot-16.csv",
        help="annot16 的帧级 DataFrame；缺失时先跑一次训练脚本让它自动生成",
    )
    parser.add_argument(
        "--root",
        default="data/USC-TIMIT",
        help="timit 的数据集根目录（需含 labels/ images/ audios/）",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="缓存输出目录，例如 data/USC-annot-16/frame_cache_s128",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="图像边长；必须与训练配置的 model.image_encoder.img_size 一致",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="音频目标采样率；必须与训练配置的 data.audio_sample_rate 一致",
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=list(CACHE_MODALITIES),
        choices=list(CACHE_MODALITIES),
        help="要构建的模态（默认全部）；audio-only 流水线可以只构建 audio",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="只构建这些被试（如 f1 m1）；None 表示全部",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并行进程数；1 表示串行",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印体积估算，不写任何文件",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的 --out 目录（先删掉旧缓存）",
    )
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="额外构建逐帧几何量（geometry.f32，26 维静态量）；需要 --mask-values",
    )
    parser.add_argument(
        "--geometry-topk",
        type=int,
        default=DEFAULT_DIST_TOPK,
        help=f"几何量器官间距的 top-k，必须与 model.geometry.dist_topk 一致（默认 {DEFAULT_DIST_TOPK}）",
    )
    parser.add_argument(
        "--mask-values",
        nargs=4,
        type=int,
        default=None,
        help="4 个器官灰度值（顺序即 one-hot 通道顺序），几何量的灰度→id 查表用",
    )
    parser.add_argument(
        "--verify",
        type=int,
        default=0,
        help="构建后随机抽检 N 帧，与直接解码 PNG 的结果逐位比较；0 表示不抽检",
    )
    return parser


def _load_dataframe(args: argparse.Namespace):
    """按 ``--dataset`` 载入帧级 DataFrame 与对应的数据集类。

    Args:
        args: 解析后的命令行参数（读 ``dataset`` / ``csv`` / ``root`` / ``subjects``）。

    Returns:
        ``(dataframe, dataset_cls, dataset_name, source_root)``。

    Raises:
        ValueError: annot16 的 CSV 不存在时抛出（提示先跑一次训练脚本）。

    Note:
        TIMIT 用 ``drop_unlabeled=False`` 建表：缓存按句构建、与标签无关，保留全部帧
        只是为了让枚举不依赖标签状态；帧号仍取自图像文件名。
    """
    if args.dataset == "annot16":
        import pandas as pd

        from data.USCAnnot16Loader import USCAnnot16Dataset

        csv_path = Path(args.csv)
        if not csv_path.is_file():
            raise ValueError(
                f"帧级 DataFrame 不存在: {csv_path}；先跑一次训练脚本（或 "
                "data.annot_16_prepare.build_dataframe_annot_16）生成它"
            )
        dataframe = pd.read_csv(csv_path)
        if args.subjects:
            dataframe = dataframe[dataframe["subject"].isin(args.subjects)]
            if dataframe.empty:
                raise ValueError(f"--subjects {args.subjects} 过滤后没有任何帧")
        return dataframe, USCAnnot16Dataset, "USC-annot-16", csv_path.parent.parent

    from data.USCTIMITLoader import USCTIMITDataset
    from data.timit_prepare import build_timit_dataframe

    root = Path(args.root)
    dataframe = build_timit_dataframe(
        root, subjects=args.subjects, drop_unlabeled=False
    )
    return dataframe, USCTIMITDataset, "USC-TIMIT", root


def main(argv=None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；None 表示用 ``sys.argv[1:]``。

    Returns:
        进程退出码：0 成功，1 抽检 / 参数错误。

    Note:
        ``sys.path`` 修补让 ``python data/build_frame_cache.py`` 也能跑（不推荐，``python -m``
        才是标准用法）：脚本方式运行时 ``sys.path[0]`` 是 ``data/``，``import data.*`` 会失败。
    """
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    args = build_parser().parse_args(argv)
    try:
        dataframe, dataset_cls, dataset_name, source_root = _load_dataframe(args)
        print(
            f"[build_frame_cache] {dataset_name}：{len(dataframe)} 帧，"
            f"{dataframe.groupby(['subject', 'task']).ngroups} 句"
        )
        build_frame_cache(
            dataframe,
            args.out,
            dataset_cls=dataset_cls,
            image_size=args.image_size,
            target_sample_rate=args.sample_rate,
            modalities=args.modalities,
            workers=args.workers,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            verify=args.verify,
            dataset_name=dataset_name,
            source_root=source_root,
            geometry=args.geometry,
            geometry_topk=args.geometry_topk,
            mask_values=args.mask_values,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[build_frame_cache] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
