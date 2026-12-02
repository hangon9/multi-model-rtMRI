"""器官 mask → 逐帧几何量（纯 numpy / scipy；不读文件、不依赖 torch）。

职责：
    把一张**原分辨率**的器官 id 图（``[H, W]``，取值 ``0=背景、1..4=器官``，编号由
    ``data.mask_values`` 的顺序决定）换算成每帧 22 维静态几何量 + 4 维存在标志，再把
    窗口内的逐帧结果拼成 ``[T, 48]``（``velocity=True``）或 ``[T, 26]``。

    特征分块与顺序（``static`` 内部按此顺序拼接，模型侧靠 :func:`feature_organs`
    判断「哪个特征依赖哪些器官」，两处必须一致）::

        [0:12]  质心相对位置  每对 (dx, dy) / 图边长
        [12:16] 面积          sqrt(像素数) / 图边长
        [16:22] 器官间距      max(top-k 距离 - 1, 0) / 图边长
        （之后可选）速度      上述 22 维的逐帧差分
        [末尾 4] 存在标志     器官在该帧是否存在（1/0）

非职责：
    - 不读 mask 文件、不做灰度→id 查表、不做缩放与仿射：那些在
      ``data/USCAnnot16Loader.py``（``_mask_lut`` / ``_load_geometry_window``）。
      几何量刻意在**缩放与仿射之前**的原始 mask 上算，所以尺度一律按图边长归一化，
      与 ``model.image_encoder.img_size`` 无关；
    - 不做标准化、不做卷积：``BatchNorm1d`` 与卷积在 ``src/models/img_mask_model.py``；
    - 不依赖 torch：下游用 ``torch.as_tensor`` 包一层；本模块可单独在本机跑单测。

层次：数据层，纯函数。线程/生命周期：无可变全局状态；模块级常量只读，可被
``DataLoader`` 的多个 worker 进程共享（每个进程各自 import 一份，无需加锁）。
"""

import itertools

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

#: 器官数，必须等于 ``data.mask_values`` 的长度（4 个器官 one-hot 的通道数）
NUM_ORGANS = 4
#: 器官对的固定顺序 ``(1,2) (1,3) (1,4) (2,3) (2,4) (3,4)``；编号来自 ``mask_values`` 的
#: 顺序（默认灰度 1..4 = tongue / velum / upper_lips / lower_lips）
ORGAN_PAIRS = list(itertools.combinations(range(1, NUM_ORGANS + 1), 2))
#: 质心相对位置维数：每对 2 个数（dx, dy）
REL_DIM = 2 * len(ORGAN_PAIRS)
#: 面积维数：每个器官 1 个
AREA_DIM = NUM_ORGANS
#: 器官间距维数：每个器官对 1 个
GAP_DIM = len(ORGAN_PAIRS)
#: 单帧静态几何量维数（不含速度、不含存在标志）
STATIC_DIM = REL_DIM + AREA_DIM + GAP_DIM
#: 存在标志维数：每个器官 1 个
VALID_DIM = NUM_ORGANS

#: 距离量的默认 top-k：取两侧边界上各自的 k 个最近距离再平均（``1`` = 单一最小值）。
#: 取 5 是在示例 mask 上做边界扰动模拟后的折中（见 docs/plans/img_mask_geometry_plan.md
#: 第 1 节）：三对器官的距离抖动变小，但「已接触」的一对反而变大，是否保留由 G0 消融决定。
DEFAULT_DIST_TOPK = 5
#: 速度的时间平滑核，默认 ``[0.25, 0.5, 0.25]``（二项式三点，和为 1）。平滑只作用于速度，
#: 静态量保留逐帧原值，避免把「单帧闭合」这类短事件抹平。
DEFAULT_SMOOTH_KERNEL = (0.25, 0.5, 0.25)

#: ``model.geometry.mode`` 的合法取值：
#: - ``"none"``：不启用（batch 无 ``geometry`` 键，模型与旧 checkpoint 完全一致）；
#: - ``"only"``：只用几何量的独立模型（G0，``img_geo_model.GeometryOnlyClassifier``）；
#: - ``"fuse"``：图像/mask 主干 + 几何支线残差相加（E2）。
GEOMETRY_MODES = ("none", "only", "fuse")


def geometry_feature_dim(velocity: bool = True) -> int:
    """返回一帧几何特征的总维数（静态 + 可选速度 + 存在标志）。

    Args:
        velocity: 是否把 22 维速度拼在静态量后面。

    Returns:
        ``48``（``velocity=True``）或 ``26``（``velocity=False``）。模型的输入通道数与
        训练/推理的构造实参都从这里取，避免「配置写 48、实现改了维数」静默不匹配。
    """
    return STATIC_DIM * (2 if velocity else 1) + VALID_DIM


def resolve_geometry_mode(cfg) -> str:
    """解析并校验 ``model.geometry.mode``（``none`` / ``only`` / ``fuse``）。

    Args:
        cfg: ``model.geometry`` 配置块；``None`` / 空字典表示未启用（返回 ``"none"``）。

    Returns:
        ``"none"`` / ``"only"`` / ``"fuse"`` 之一（小写化、去空白）。

    Raises:
        ValueError: 取值不是字符串，或不在 :data:`GEOMETRY_MODES` 内时抛出。

    Note:
        布尔值被显式拒绝：YAML 里写 ``mode: off`` 会被解析成 ``False``，写 ``mode: on``
        会被解析成 ``True``，两者都会静默变成「看起来配了但没生效」。这里响亮失败，要求写
        带引号的 ``"none"`` / ``"only"`` / ``"fuse"``。
    """
    raw = (cfg or {}).get("mode", "none")
    if isinstance(raw, bool):
        raise ValueError(
            "model.geometry.mode 不能写成 YAML 布尔值（off/on 会被解析成 False/True）；"
            f"请写 \"none\" / \"only\" / \"fuse\"，实际得到 {raw!r}"
        )
    mode = str(raw).strip().lower()
    if mode not in GEOMETRY_MODES:
        raise ValueError(
            f"model.geometry.mode 只能是 {list(GEOMETRY_MODES)}，实际得到 {raw!r}"
        )
    return mode


def resolve_feature_cfg(cfg) -> dict:
    """解析数据侧几何特征的计算参数（top-k、平滑核、是否算速度）。

    Args:
        cfg: ``model.geometry`` 配置块（或只含这三个键的子字典）；``None`` 用默认值。

    Returns:
        ``{"dist_topk": int, "smooth_kernel": tuple[float, ...], "velocity": bool,
        "feature_dim": int}``；``feature_dim`` 由 ``velocity`` 派生
        （见 :func:`geometry_feature_dim`），供 loader / 模型 / 日志共用。

    Raises:
        ValueError: ``dist_topk < 1``、平滑核长度为偶数、或平滑核权重和不为 1 时抛出。

    Note:
        平滑核权重和必须为 1：否则差分（速度）会被整体放大或缩小，而「速度为每帧多少」
        这个物理单位会随之漂移，日志里看不出异常。核长度必须为奇数，差分才能对齐中心帧。
    """
    cfg = cfg or {}
    topk = int(cfg.get("dist_topk", DEFAULT_DIST_TOPK))
    if topk < 1:
        raise ValueError(f"model.geometry.dist_topk 必须 >= 1，实际得到 {topk}")

    kernel = tuple(float(w) for w in cfg.get("smooth_kernel", DEFAULT_SMOOTH_KERNEL))
    if len(kernel) % 2 == 0:
        raise ValueError(
            f"model.geometry.smooth_kernel 长度必须是奇数（中心帧对齐），实际 {kernel}"
        )
    if abs(sum(kernel) - 1.0) > 1e-6:
        raise ValueError(
            f"model.geometry.smooth_kernel 权重和必须为 1，实际 {sum(kernel)}（{kernel}）"
        )

    velocity = bool(cfg.get("velocity", True))
    return {
        "dist_topk": topk,
        "smooth_kernel": kernel,
        "velocity": velocity,
        "feature_dim": geometry_feature_dim(velocity),
    }


def frame_geometry(ids, topk: int = DEFAULT_DIST_TOPK):
    """把一张原分辨率的器官 id 图换算成单帧静态几何量与存在标志。

    质心与面积按 ``size = max(shape)`` 归一化（mask 为方图，故等价于按边长归一）。
    器官间距用**边界像素**之间的最近距离：先对每个器官取 ``region & ~erosion(region)``
    得到边界点集，再对每一对器官各取「离对方最近的 k 个距离」的平均，两侧再取均值，
    最后减 1 px（相邻两像素记为接触，gap 归零）并除以图边长。

    Args:
        ids: ``[H, W]`` 的整型数组，取值 ``0=背景、1..4=器官``；非方图也接受（按最长边
            归一化）。取值不在 ``0..4`` 时该像素被当成背景。
        topk: 距离平均用的边界点个数，``1`` 表示退化成单一最小距离。

    Returns:
        ``(static, valid)``：``static`` 为 ``float32 [22]``（顺序见模块说明），
        ``valid`` 为 ``float32 [4]``（1 = 该器官在该帧存在）。器官在整帧缺失时它的质心/
        面积置 0、相关器官对的相对位置与间距置 0，只能靠 ``valid`` 区分「真的是 0」与
        「这一帧没有」。

    Raises:
        ValueError: ``ids`` 不是二维数组时抛出。

    Note:
        纯函数、无 I/O；单帧 84×84 mask 的耗时为亚毫秒级（6 次 ``cdist``，边界点数
        通常 < 300），可以直接在 ``DataLoader`` worker 里逐帧调用。
    """
    ids = np.asarray(ids)
    if ids.ndim != 2:
        raise ValueError(f"frame_geometry 需要 [H, W] 的 id 图，实际 shape={ids.shape}")
    size = float(max(ids.shape))  # 归一化尺度：与 img_size 无关，几何量对分辨率无感

    # 逐器官算质心 / 面积 / 边界点集：缺失器官保持全 0，只把 valid 记成 0
    centroid = np.zeros((NUM_ORGANS, 2), dtype=np.float64)
    area = np.zeros(NUM_ORGANS, dtype=np.float64)
    valid = np.zeros(NUM_ORGANS, dtype=np.float64)
    border = {}
    for organ in range(1, NUM_ORGANS + 1):
        region = ids == organ
        if not region.any():
            continue
        ys, xs = np.nonzero(region)
        centroid[organ - 1] = xs.mean() / size, ys.mean() / size  # (x, y) 顺序，与 dx/dy 对应
        area[organ - 1] = np.sqrt(region.sum()) / size  # 开方 = 直径意义上的等效长度
        valid[organ - 1] = 1.0
        # 边界 = 前景减去「腐蚀后仍在前景」的部分；只有 1 个像素的器官腐蚀后为空，
        # 整个单像素即边界（下面的 cdist 仍可用）
        border[organ] = np.argwhere(region & ~ndimage.binary_erosion(region))

    # 逐器官对算相对质心位置与最近间距；任一器官缺失时该对保持 0
    rel = np.zeros((len(ORGAN_PAIRS), 2), dtype=np.float64)
    gap = np.zeros(len(ORGAN_PAIRS), dtype=np.float64)
    for n, (i, j) in enumerate(ORGAN_PAIRS):
        if i not in border or j not in border:
            continue
        rel[n] = centroid[j - 1] - centroid[i - 1]
        dist = cdist(border[i], border[j])
        # 两侧各取「最近的 topk 个距离」的平均：单向最小值对边界像素抖动很敏感
        near_i = float(np.sort(dist.min(axis=1))[:topk].mean())
        near_j = float(np.sort(dist.min(axis=0))[:topk].mean())
        # 减 1：相邻像素（距离 1）视为接触，gap 归 0；top-k 下接触不会严格等于 0，
        # 所以这里用 max(..., 0) 兜住负值
        gap[n] = max((near_i + near_j) / 2.0 - 1.0, 0.0) / size

    static = np.concatenate([rel.ravel(), area, gap])
    return static.astype(np.float32), valid.astype(np.float32)


def feature_organs() -> np.ndarray:
    """返回 ``[22, 4]`` 的依赖矩阵：第 f 个静态特征需要哪些器官同时存在。

    质心相对位置与器官间距依赖两个器官（对应位置为 1），面积只依赖自己。数据侧的
    :func:`fill_missing` 与模型侧「按存在标志置零」共用本函数，因此特征顺序只在一处定义。

    Returns:
        ``float32 [STATIC_DIM, NUM_ORGANS]``，取值 0/1。
    """
    one = np.eye(NUM_ORGANS, dtype=np.float32)
    pair = np.stack([one[i - 1] + one[j - 1] for i, j in ORGAN_PAIRS])
    # 顺序必须与 frame_geometry 的 static 拼接顺序一致：rel（每对 2 列）→ area → gap
    return np.concatenate([np.repeat(pair, 2, axis=0), one, pair])


def fill_missing(static, valid):
    """用窗口内最近的有效帧填补缺失器官的特征，避免差分造出假速度。

    Args:
        static: ``[T, 22]`` 逐帧静态几何量（:func:`frame_geometry` 的第一项）。
        valid: ``[T, 4]`` 逐帧存在标志。

    Returns:
        ``[T, 22]`` 的副本：第 f 个特征在所有所需器官均存在的帧上保持原值，在缺失帧上
        取时间上最近的有效帧的值（距离相同取更早的帧）。整窗都缺该器官时保持全 0。

    Raises:
        ValueError: ``static`` 与 ``valid`` 的时间长度不一致时抛出。

    Note:
        只填补、不插值：在速度里，任一填充帧与最近有效帧之间的差分恰为 0，因此缺失期间
        不会出现「凭空的速度尖峰」。模型侧还会用 ``valid`` 把这些帧的相关特征置零，
        所以填补值只服务于差分，不会被当成真观测。
    """
    static = np.asarray(static, dtype=np.float32)
    valid = np.asarray(valid, dtype=np.float32)
    if len(static) != len(valid):
        raise ValueError(
            f"static 与 valid 的时间长度不一致：{len(static)} vs {len(valid)}"
        )
    out = static.copy()
    need = feature_organs()
    steps = np.arange(len(static))
    for f in range(static.shape[1]):
        # 该特征所需的器官**全部**存在的帧才算有效帧
        ok = (valid[:, need[f] > 0] > 0).all(axis=1)
        if ok.any() and not ok.all():
            good = steps[ok]
            # argmin 在距离并列时返回第一个下标 → 天然「同距取更早的帧」
            nearest = good[np.abs(steps[:, None] - good[None, :]).argmin(axis=1)]
            out[:, f] = static[nearest, f]
    return out


def window_geometry(
    static,
    valid,
    kernel=DEFAULT_SMOOTH_KERNEL,
    velocity: bool = True,
):
    """把窗口内逐帧的静态几何量拼成模型输入 ``[T, 48]``（或 ``[T, 26]``）。

    速度 = 平滑后静态量的帧间差分：先按 ``kernel`` 做时间平滑（首尾复制边缘值），再用
    ``np.gradient`` 求差分——内部用中心差分、首尾用单侧差分，所以中心帧（第 ``T//2`` 帧）
    的结果不受边界处理影响。

    Args:
        static: ``[T, 22]`` 逐帧静态几何量；缺失会在内部先被 :func:`fill_missing` 填补。
        valid: ``[T, 4]`` 逐帧存在标志，原样拼到输出末尾。
        kernel: 平滑核，默认 ``[0.25, 0.5, 0.25]``；权重和必须为 1（见
            :func:`resolve_feature_cfg`）。
        velocity: 是否输出速度。``False`` 时只返回 ``[T, 26]``（静态 + 标志），用于
            G0 的特征消融。

    Returns:
        ``float32 [T, 48]``（``velocity=True``）或 ``[T, 26]``。列顺序：
        静态 22 维 →（可选）速度 22 维 → 存在标志 4 维。

    Note:
        只读窗口内的 ``T`` 帧，不向外多读一帧：速度在窗口边界用单侧差分，这是刻意选择。
        多读会让「中心帧」依赖窗口外的数据，几何特征与图像窗口的帧范围就不再一一对应。
        静态量不做平滑（只平滑速度的输入），避免抹掉单帧闭合这类短事件。
    """
    static = fill_missing(static, valid)
    kernel = tuple(float(w) for w in kernel)
    parts = [static]

    if velocity:
        if len(static) > 1:
            half = len(kernel) // 2
            # 首尾复制边缘值：'edge' 填充让第 0/T-1 帧的平滑结果仍落在数据范围内
            padded = np.pad(static, ((half, half), (0, 0)), mode="edge")
            smoothed = sum(
                w * padded[k:k + len(static)] for k, w in enumerate(kernel)
            )
            # np.gradient：内部中心差分、两端单侧差分，单位是「每帧」
            parts.append(np.gradient(smoothed, axis=0))
        else:
            # 单帧窗口没有差分可言：速度恒为 0，保持列数不变
            parts.append(np.zeros_like(static))

    parts.append(np.asarray(valid, dtype=np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


__all__ = [
    "NUM_ORGANS",
    "ORGAN_PAIRS",
    "STATIC_DIM",
    "VALID_DIM",
    "GEOMETRY_MODES",
    "DEFAULT_DIST_TOPK",
    "DEFAULT_SMOOTH_KERNEL",
    "geometry_feature_dim",
    "resolve_geometry_mode",
    "resolve_feature_cfg",
    "frame_geometry",
    "feature_organs",
    "fill_missing",
    "window_geometry",
]
