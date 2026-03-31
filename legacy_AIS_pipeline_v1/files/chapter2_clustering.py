"""
chapter2_clustering.py — 第二章：两级聚类架构
================================================
严格按照方案 §20 至 §32 实现：
  粗聚类：8 维行为特征 + MinMax 归一化 + PCA + HDBSCAN    [§20–26]
  粗簇 SSPD 矩阵与 Medoid 提取（步骤 11.5）              [§26.5]
  细聚类：SSPD 矩阵 + DBSCAN(metric='precomputed')       [§27]
  聚类后处理：噪声/小簇管理                               [§28]
  三层样本质量分级                                         [§31]
  推断时簇分配策略                                         [§32]

关键修复点：
  [N11] traj_order_C{c}.json 在步骤 11.5 中同步保存，细簇子矩阵提取依赖此文件
  [N10] 推断噪声阈值使用 L_in=10 步前缀计算（步骤 14）
  [P2-F] 转向签名使用原始 COG 列（§23），原始 COG 在 §13 后保留
  [A-Plus] SSPD 精确矩阵并行：initializer 注入 trajs；主进程预热全局以兼容 joblib 内联任务

正确性验收（并行 vs 串行）：
  在 files 目录执行:  python chapter2_clustering.py --verify-sspd
  更大 N（如 500）可自行在 REPL 调用 verify_sspd_parallel_correctness 并扩展循环，注意耗时与内存。
"""

from __future__ import annotations

import os

# BLAS / 数值库线程约束：必须在 import numpy、sklearn 之前设置 [A-Plus A3]
for _k, _v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    os.environ.setdefault(_k, _v)

import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.lib.format as npy_fmt
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

try:
    from joblib import Parallel, delayed
except ImportError:  # pragma: no cover
    Parallel = None  # type: ignore[misc, assignment]
    delayed = None  # type: ignore[misc, assignment]

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    warnings.warn("hdbscan 未安装，请执行 pip install hdbscan")

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    warnings.warn("numba 未安装，SSPD 将使用纯 Python 实现（较慢）。建议执行 pip install numba")

from config import CFG, CLUSTER_DIR, OUTPUT_DIR

logger = logging.getLogger("ClusteringPipeline")


# ══════════════════════════════════════════════════════════════════════════════
# §21 — SSPD 距离函数库
# ══════════════════════════════════════════════════════════════════════════════

def _point_to_segment_dist(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    """
    点 p 到线段 ab 的最短距离（正交投影夹紧方法）[§21.3]。

    公式：
      u = b - a
      v = p - a
      t* = clip(v·u / |u|², 0, 1)
      d = ‖(p - a) - t*·(b - a)‖₂

    若线段退化为点（|u|²=0），直接返回 ‖p - a‖₂。

    参数：
        p, a, b: 各为 shape (2,) 的 numpy 数组（UTM 坐标，米）

    返回：
        距离（米），标量
    """
    u = b - a
    v = p - a
    u_sq = np.dot(u, u)

    if u_sq == 0.0:
        # 线段退化为点
        return float(np.linalg.norm(v))

    t_star = np.clip(np.dot(v, u) / u_sq, 0.0, 1.0)
    proj = t_star * u
    diff = v - proj
    return float(np.linalg.norm(diff))


def _point_to_trajectory_dist(
    p: np.ndarray,
    traj: np.ndarray,
) -> float:
    """
    点 p 到整条轨迹 traj 的最短距离（点到最近线段的距离）[§21.4]。

    参数：
        p   : shape (2,)，查询点 UTM 坐标
        traj: shape (T, 2)，轨迹点 UTM 坐标序列，T ≥ 2

    返回：
        最短距离（米）
    """
    min_dist = np.inf
    for i in range(len(traj) - 1):
        d = _point_to_segment_dist(p, traj[i], traj[i + 1])
        if d < min_dist:
            min_dist = d
    return min_dist


def compute_spd(traj1: np.ndarray, traj2: np.ndarray) -> float:
    """
    单向路径距离 SPD(traj1 → traj2) [§21.5]。

    SPD = traj1 上每个点到 traj2 的距离的均值。

    参数：
        traj1, traj2: 各为 shape (T, 2) 的 UTM 坐标数组（T ≥ 2）

    返回：
        SPD 值（米）
    """
    if len(traj1) < 2 or len(traj2) < 2:
        # 轨迹退化，返回端点距离
        return float(np.linalg.norm(traj1[0] - traj2[0]))

    dists = np.array([_point_to_trajectory_dist(p, traj2) for p in traj1])
    return float(dists.mean())


def compute_sspd(traj1: np.ndarray, traj2: np.ndarray) -> float:
    """
    对称路径距离 SSPD = (SPD(T₁→T₂) + SPD(T₂→T₁)) / 2 [§21.5]。

    SSPD 的物理意义：两条轨迹在几何形状上的平均偏差距离（米）。
    SSPD 的计算复杂度为 O(T₁ + T₂)，优于 DTW 的 O(T₁ × T₂）[§21.1]。

    所有计算在 UTM 米制空间进行 [§21.1]。

    当 Numba 可用时自动走 JIT 编译快速路径（C 级别性能）。
    np.ascontiguousarray 确保内存连续，规避 Numba Strided Array 隐患。
    """
    if NUMBA_AVAILABLE:
        t1_x = np.ascontiguousarray(traj1[:, 0], dtype=np.float64)
        t1_y = np.ascontiguousarray(traj1[:, 1], dtype=np.float64)
        t2_x = np.ascontiguousarray(traj2[:, 0], dtype=np.float64)
        t2_y = np.ascontiguousarray(traj2[:, 1], dtype=np.float64)
        return float(_sspd_njit(t1_x, t1_y, t2_x, t2_y))
    return (compute_spd(traj1, traj2) + compute_spd(traj2, traj1)) / 2.0


def _zero_length_guard(traj: np.ndarray) -> Optional[np.ndarray]:
    """
    零长度轨迹段防护检验 [§21.2]。

    去除连续重复点（坐标完全相同的相邻点对），保留第一个。
    若清洗后轨迹长度 < 2，返回 None（调用方应丢弃该轨迹）。

    参数：
        traj: shape (T, 2) UTM 坐标数组

    返回：
        清洗后的轨迹，或 None（轨迹退化为单点）
    """
    if len(traj) < 2:
        return None

    # 保留第一个点，以及与前一点不完全相同的点
    keep = np.ones(len(traj), dtype=bool)
    for i in range(1, len(traj)):
        if np.allclose(traj[i], traj[i - 1], atol=1e-6):
            keep[i] = False

    cleaned = traj[keep]
    return cleaned if len(cleaned) >= 2 else None


# ══════════════════════════════════════════════════════════════════════════════
# §21 Numba JIT 加速内核（Core-Wrapper 设计：纯数学编译区，严禁传入 DataFrame）
# ══════════════════════════════════════════════════════════════════════════════

if NUMBA_AVAILABLE:
    @njit(fastmath=True, cache=False)
    def _point_to_segment_dist_njit(px, py, x1, y1, x2, y2):
        """点到线段的最短投影距离（Numba 编译）"""
        l2 = (x2 - x1)**2 + (y2 - y1)**2
        if l2 == 0.0:
            return np.sqrt((px - x1)**2 + (py - y1)**2)
        t = max(0.0, min(1.0, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2))
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)
        return np.sqrt((px - proj_x)**2 + (py - proj_y)**2)

    @njit(fastmath=True, cache=False)
    def _point_to_traj_dist_njit(px, py, traj_x, traj_y):
        """点到整条轨迹所有线段的最短距离（Numba 编译）"""
        min_dist = np.inf
        n = len(traj_x)
        if n == 1:
            return np.sqrt((px - traj_x[0])**2 + (py - traj_y[0])**2)
        for i in range(n - 1):
            d = _point_to_segment_dist_njit(
                px, py,
                traj_x[i], traj_y[i],
                traj_x[i + 1], traj_y[i + 1],
            )
            if d < min_dist:
                min_dist = d
        return min_dist

    @njit(fastmath=True, cache=False)
    def _spd_njit(traj1_x, traj1_y, traj2_x, traj2_y):
        """单向路径距离 SPD(traj1 → traj2)（Numba 编译）"""
        total_dist = 0.0
        n1 = len(traj1_x)
        for i in range(n1):
            total_dist += _point_to_traj_dist_njit(traj1_x[i], traj1_y[i], traj2_x, traj2_y)
        return total_dist / n1 if n1 > 0 else 0.0

    @njit(fastmath=True, cache=False)
    def _sspd_njit(traj1_x, traj1_y, traj2_x, traj2_y):
        """对称 SSPD 距离（Numba 编译）"""
        spd12 = _spd_njit(traj1_x, traj1_y, traj2_x, traj2_y)
        spd21 = _spd_njit(traj2_x, traj2_y, traj1_x, traj1_y)
        return (spd12 + spd21) / 2.0


# ══════════════════════════════════════════════════════════════════════════════
# §21.6 — SSPD 矩阵计算（含规模控制与存储策略）
# ══════════════════════════════════════════════════════════════════════════════

def _extract_traj_coords(df_group: pd.DataFrame) -> np.ndarray:
    """从一个 traj_id 分组中提取 UTM 坐标数组 (T, 2)。"""
    coords = df_group.sort_values("BaseDateTime")[["x_m", "y_m"]].to_numpy(dtype=np.float64)
    return coords


def compute_sspd_matrix(
    trajs: List[np.ndarray],
    traj_ids: List[str],
    save_dir: Path,
    cluster_id: str,
) -> Tuple[np.ndarray, List[str]]:
    """
    计算粗簇或细簇内全量两两 SSPD 距离矩阵 [§21.6, §26.5.3]。

    存储策略（按规模自动选择）：
      N < 500   → numpy.ndarray 内存存储
      500–2000  → numpy.memmap 磁盘存储（避免内存溢出）
      N > 2000  → 近似方案（起点欧氏距离预筛 Top-50 候选）

    计算完成后执行对称性修正（与转置取平均），满足 DBSCAN 严格对称性要求。
    矩阵显式转换为 float64（DBSCAN(metric='precomputed') 对 float32 有已知 dtype 问题）。

    [N11 修复] 同步保存 traj_order_{cluster_id}.json（轨迹排列顺序索引文件）。

    参数：
        trajs      : 各轨迹的 UTM 坐标数组列表（已通过零长度防护）
        traj_ids   : 与 trajs 一一对应的轨迹 ID 列表（顺序严格一致）
        save_dir   : 矩阵文件保存目录
        cluster_id : 簇标识符（用于文件命名，如 "C2"）

    返回：
        (sspd_matrix, traj_ids)  矩阵与对应的轨迹 ID 有序列表
    """
    N = len(trajs)
    assert N == len(traj_ids), "trajs 与 traj_ids 长度不一致"

    logger.info(f"  计算 SSPD 矩阵 (N={N}) for cluster {cluster_id}…")

    # [N11 修复] 保存轨迹排列顺序索引文件
    order_file = save_dir / f"traj_order_{cluster_id}.json"
    with open(order_file, "w") as f:
        json.dump(traj_ids, f, indent=2)
    logger.info(f"  已保存 {order_file.name}")

    # ── 按规模选择存储方式 ────────────────────────────────────────────────────
    matrix_file = save_dir / f"sspd_matrix_{cluster_id}.npy"

    if N < CFG.SSPD_MEM_THRESH_SMALL:
        # 内存存储
        sspd_mat = np.zeros((N, N), dtype=np.float64)
        _fill_sspd_full(trajs, sspd_mat)

    elif N < CFG.SSPD_MEM_THRESH_MED:
        # memmap 磁盘存储
        dat_file = save_dir / f"sspd_matrix_{cluster_id}.dat"
        sspd_mat = np.memmap(str(dat_file), dtype=np.float64, mode="w+", shape=(N, N))
        _fill_sspd_full(trajs, sspd_mat)
        matrix_file = dat_file  # 保存 .dat 路径

    else:
        # 近似方案：起点欧氏距离预筛 Top-50 候选 [§21.6]
        sspd_mat = np.zeros((N, N), dtype=np.float64)
        _fill_sspd_approx(trajs, sspd_mat, top_k=CFG.SSPD_APPROX_TOPK)

    # 对称性修正：与转置取平均，消除浮点精度引起的细微不对称
    sspd_mat[:] = (sspd_mat + sspd_mat.T) / 2.0

    # 对角线置零（自身距离为 0）
    np.fill_diagonal(sspd_mat, 0.0)

    # 保存矩阵
    if isinstance(sspd_mat, np.memmap):
        sspd_mat.flush()
    else:
        np.save(str(save_dir / f"sspd_matrix_{cluster_id}.npy"), sspd_mat)

    logger.info(
        f"  SSPD 矩阵计算完成: shape={sspd_mat.shape}, "
        f"均值={sspd_mat.mean():.1f}m, 最大值={sspd_mat.max():.1f}m"
    )
    return sspd_mat, traj_ids


def load_coarse_sspd_matrix_from_disk(
    save_dir: Path,
    cluster_id: str,
    n_expected: int,
) -> Optional[np.ndarray]:
    """
    加载粗簇 SSPD 矩阵（步骤 12 / Medoid 子矩阵共用）。

    粗簇重划分后，旧运行的 sspd_matrix_*.npy 可能残留且尺寸与当前 N 不符；
    步骤 11.5 对中等规模簇只写 .dat memmap。此处优先匹配形状，避免误读过期 .npy。
    """
    mat_path = save_dir / f"sspd_matrix_{cluster_id}.npy"
    dat_path = save_dir / f"sspd_matrix_{cluster_id}.dat"
    want = (n_expected, n_expected)

    if mat_path.exists():
        cand = np.load(str(mat_path))
        if cand.shape == want:
            return cand.astype(np.float64)
        logger.warning(
            f"  忽略过期 SSPD 缓存 {mat_path.name} "
            f"(shape={cand.shape}，期望 {want})"
        )
    if dat_path.exists():
        try:
            mm = np.memmap(
                str(dat_path), dtype=np.float64, mode="r", shape=want
            )
            return mm.copy().astype(np.float64)
        except (ValueError, OSError, TypeError) as e:
            logger.warning(f"  读取 {dat_path.name} 失败: {e}")
    return None


# ── SSPD 并行填充：子进程通过 initializer 注入轨迹，避免每个 chunk 重复 pickle [A-Plus] ─

_TRAJS_GLOBAL: Optional[List[np.ndarray]] = None

# 无序对数低于此阈值时走串行，避免进程池启动开销
_SSPD_PARALLEL_MIN_PAIRS: int = 200


def _sspd_init_worker(trajs: List[np.ndarray]) -> None:
    """joblib Parallel(initializer=...)：每个 worker 进程/线程启动时调用一次。"""
    global _TRAJS_GLOBAL
    _TRAJS_GLOBAL = trajs


def _sspd_worker(pairs: List[Tuple[int, int]]) -> List[Tuple[int, int, float]]:
    """
    计算一批无序对 (i,j) 的 SSPD。轨迹列表来自模块全局 _TRAJS_GLOBAL（由 initializer 注入）。
    必须为顶层函数以便 loky/multiprocessing pickle。
    """
    global _TRAJS_GLOBAL
    if _TRAJS_GLOBAL is None:
        raise RuntimeError("SSPD worker: _TRAJS_GLOBAL 未初始化（缺少 initializer？）")
    tr = _TRAJS_GLOBAL
    out: List[Tuple[int, int, float]] = []
    for i, j in pairs:
        d = compute_sspd(tr[i], tr[j])
        out.append((i, j, float(d)))
    return out


def _fill_sspd_full_serial(trajs: List[np.ndarray], mat: np.ndarray) -> None:
    """精确计算所有轨迹对的 SSPD（上三角，复制到下三角），串行参考实现。"""
    N = len(trajs)
    for i in range(N):
        for j in range(i + 1, N):
            d = compute_sspd(trajs[i], trajs[j])
            mat[i, j] = d
            mat[j, i] = d


def _fill_sspd_full(trajs: List[np.ndarray], mat: np.ndarray) -> None:
    """
    精确计算所有轨迹对的 SSPD（上三角，复制到下三角）。

    当 CFG.SSPD_ENABLE_PARALLEL 为 True 且 joblib 可用、无序对数足够多时，
    使用 initializer 将 trajs 注入各 worker 全局变量，按块并行计算，主进程写回矩阵。
    """
    N = len(trajs)
    total_pairs = N * (N - 1) // 2

    use_parallel = (
        CFG.SSPD_ENABLE_PARALLEL
        and Parallel is not None
        and delayed is not None
        and total_pairs >= _SSPD_PARALLEL_MIN_PAIRS
        and CFG.SSPD_N_JOBS >= 1
    )

    if not use_parallel:
        _fill_sspd_full_serial(trajs, mat)
        return

    pairs: List[Tuple[int, int]] = [(i, j) for i in range(N) for j in range(i + 1, N)]
    # 对超大 N 做更保守的块大小控制，避免 _sspd_worker 返回大量 Python tuple
    # 导致内存峰值过高（典型在 N≈千级的 coarse 簇上）。
    raw_chunk_sz = int(CFG.SSPD_PAIR_CHUNK_SIZE)
    if N >= 1200:
        raw_chunk_sz = min(raw_chunk_sz, 1000)
    chunk_sz = max(200, raw_chunk_sz)
    chunks: List[List[Tuple[int, int]]] = [
        pairs[k : k + chunk_sz] for k in range(0, len(pairs), chunk_sz)
    ]
    n_jobs = max(1, min(int(CFG.SSPD_N_JOBS), len(chunks)))
    if N >= 1200:
        n_jobs = min(n_jobs, 2)
    # joblib==1.4.x 的 Parallel 不支持 initializer/initargs 这类参数；
    # 同时为避免进程间传递 trajs/触发 numba 缓存竞争，选择 threading。
    backend = "threading"

    # 使用 threading 后同一进程内共享全局变量，直接注入一次即可。
    _sspd_init_worker(trajs)

    try:
        # 关键：避免一次性把所有 chunk 结果收集到内存
        # 使用 generator 流式返回，边计算边写回矩阵
        results = Parallel(
            n_jobs=n_jobs,
            backend=backend,
            verbose=0,
            batch_size="auto",
            return_as="generator",
            pre_dispatch="1 * n_jobs",
        )(delayed(_sspd_worker)(chunk) for chunk in chunks)
    except Exception as e:
        logger.warning(f"SSPD 并行填充失败，回退串行: {type(e).__name__}: {e}")
        _fill_sspd_full_serial(trajs, mat)
        return

    n_computed = 0
    for chunk_result in results:
        # chunk_result: List[(i, j, d)]
        for i, j, d in chunk_result:
            mat[i, j] = d
            mat[j, i] = d
        n_computed += len(chunk_result)

    if n_computed != total_pairs:
        logger.error(
            f"SSPD 并行 pair 计数异常: 期望 {total_pairs}，实际 {n_computed}，回退串行"
        )
        mat.fill(0.0)
        _fill_sspd_full_serial(trajs, mat)
        return

    global _TRAJS_GLOBAL
    _TRAJS_GLOBAL = None

    logger.debug(
        f"SSPD 并行填充: N={N}, pairs={total_pairs}, chunks={len(chunks)}, "
        f"n_jobs={n_jobs}, backend={backend}, chunk_sz≈{chunk_sz}"
    )


def verify_sspd_parallel_correctness() -> bool:
    """
    正确性验收（A-Plus §六，可复现实验）：

    1. 固定随机轨迹，串行 _fill_sspd_full_serial 与并行 _fill_sspd_full 结果矩阵
       最大绝对误差 < 1e-9（上三角非对角）。
    2. 并行路径累计 pair 数 == N*(N-1)/2（由 _fill_sspd_full 内断言逻辑保证）。

    用法：在 `files` 目录下执行
      python chapter2_clustering.py --verify-sspd
    """
    if Parallel is None or delayed is None:
        logger.error("verify_sspd_parallel_correctness: 需要安装 joblib")
        return False

    ok = True
    rng = np.random.default_rng(12345)
    for N in (30, 50):
        trajs = [
            rng.standard_normal((int(rng.integers(5, 40)), 2)).astype(np.float64) * 100.0
            for _ in range(N)
        ]
        mat_s = np.zeros((N, N), dtype=np.float64)
        mat_p = np.zeros((N, N), dtype=np.float64)
        _fill_sspd_full_serial(trajs, mat_s)

        old_en = CFG.SSPD_ENABLE_PARALLEL
        old_nj = CFG.SSPD_N_JOBS
        old_bk = CFG.SSPD_PARALLEL_BACKEND
        try:
            CFG.SSPD_ENABLE_PARALLEL = True
            CFG.SSPD_N_JOBS = max(2, min(4, old_nj))
            CFG.SSPD_PARALLEL_BACKEND = "loky"
            _fill_sspd_full(trajs, mat_p)
        finally:
            CFG.SSPD_ENABLE_PARALLEL = old_en
            CFG.SSPD_N_JOBS = old_nj
            CFG.SSPD_PARALLEL_BACKEND = old_bk

        diff = np.abs(mat_s - mat_p)
        np.fill_diagonal(diff, 0.0)
        max_err = float(diff.max())
        if max_err >= 1e-9:
            logger.error(f"verify_sspd: N={N} 最大误差 {max_err:.3e} >= 1e-9")
            ok = False
        else:
            logger.info(f"verify_sspd: N={N} max|Δ|={max_err:.3e} < 1e-9 ✓")

    return ok


def _fill_sspd_approx(
    trajs: List[np.ndarray],
    mat: np.ndarray,
    top_k: int = 50,
) -> None:
    """
    近似 SSPD 矩阵计算（N > 2000 时使用）[§21.6]。

    方法：以各轨迹起点的欧氏距离预筛每条轨迹的最近 top_k 个候选轨迹，
    只对这些候选对计算精确 SSPD，其余轨迹对的距离设为候选集内最大 SSPD 的 2 倍。
    """
    N = len(trajs)
    start_points = np.array([t[0] for t in trajs])  # shape (N, 2)

    nbrs = NearestNeighbors(n_neighbors=min(top_k + 1, N), algorithm="ball_tree")
    nbrs.fit(start_points)
    _, indices = nbrs.kneighbors(start_points)  # indices[i][0] 是自身

    # 先计算所有候选对的精确 SSPD
    computed_pairs = set()
    local_max = 0.0
    for i in range(N):
        for j in indices[i][1:]:  # 跳过自身
            key = (min(i, j), max(i, j))
            if key not in computed_pairs:
                d = compute_sspd(trajs[i], trajs[j])
                mat[i, j] = d
                mat[j, i] = d
                local_max = max(local_max, d)
                computed_pairs.add(key)

    # 未计算的轨迹对：填充为候选集内最大 SSPD 的 2 倍（保守估计）
    fill_value = local_max * 2.0
    for i in range(N):
        for j in range(i + 1, N):
            if mat[i, j] == 0.0 and i != j:
                mat[i, j] = fill_value
                mat[j, i] = fill_value


# ══════════════════════════════════════════════════════════════════════════════
# §22–23 — 粗聚类特征向量（12 维：行为特征 + 空间特征）
# ══════════════════════════════════════════════════════════════════════════════

def compute_turn_signature(
    cog_series: pd.Series,
    traj_len: int,
) -> Tuple[float, float]:
    """
    转向签名计算：左转得分和右转得分 [§23]。

    使用标准圆周差分公式 [§23.1]：
      signed_diff = (COG_t - COG_{t-1} + 180) % 360 - 180

    正值 = 右转（顺时针），负值 = 左转（逆时针）。

    权重函数（三档）[§23.3]：
      |signed_diff| > 15°  → w = 1.0（显著转向）
      5° < |diff| ≤ 15°   → w = 0.25（小转向）
      |diff| ≤ 5°          → w = 0.0（微小方向抖动，过滤）

    得分进行长度归一化（除以轨迹总点数 T）[§23.4]，
    使物理意义为"单位步的平均加权转向量"，与轨迹长度无关。

    参数：
        cog_series: 原始 COG 角度序列（度，保留原始列值，见审计 P2-F）
        traj_len  : 轨迹点数 T（用于长度归一化）

    返回：
        (left_score, right_score)
    """
    cog_arr = cog_series.to_numpy(dtype=np.float64)
    if len(cog_arr) < 2:
        return 0.0, 0.0

    # 圆周差分（向量化）
    raw_diffs = np.diff(cog_arr)
    signed_diffs = (raw_diffs + 180.0) % 360.0 - 180.0  # 映射到 [-180, 180]

    abs_diffs = np.abs(signed_diffs)

    # 权重分档
    weights = np.where(
        abs_diffs > CFG.TURN_THRESH_MAJOR,
        CFG.TURN_WEIGHT_MAJOR,
        np.where(
            abs_diffs > CFG.TURN_THRESH_MINOR,
            CFG.TURN_WEIGHT_MINOR,
            CFG.TURN_WEIGHT_ZERO,
        )
    )

    # 左转（signed_diff < 0）加权和
    left_mask  = signed_diffs < 0
    right_mask = signed_diffs > 0

    left_score  = float((weights[left_mask]  * abs_diffs[left_mask]).sum())  / traj_len
    right_score = float((weights[right_mask] * abs_diffs[right_mask]).sum()) / traj_len

    return left_score, right_score


def compute_coarse_features(
    df_train: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    """
    为训练集所有轨迹段计算 12 维粗聚类特征向量 [§22+空间扩展]。

    12 维特征（行为特征 + 空间位置特征）：
      dim 0–1:  净位移方向圆周编码 (sin θ_net, cos θ_net) [§22.2]
      dim 2–3:  速度统计 (SOG_ms_mean, SOG_ms_max) [§22.3]
      dim 4–5:  路径统计 (L_total_m, T_points) [§22.4]
      dim 6–7:  转向签名 (left_score_norm, right_score_norm) [§22.5]
      dim 8–9:  起点 UTM 坐标 (start_x_m, start_y_m)
      dim 10–11: 终点 UTM 坐标 (end_x_m, end_y_m)

    空间特征使得 HDBSCAN 能区分物理位置不同但运动学相似的航段，
    避免纯行为特征导致的碎片化聚类。

    返回：
        features_matrix : shape (N_trajs, 12)，float64
        traj_ids_ordered: 与矩阵行对应的 traj_id 列表（有序）
    """
    logger.info("计算 12 维粗聚类特征向量（含空间特征）…")

    traj_ids_ordered = []
    feature_rows = []

    for traj_id, group in df_train.groupby("traj_id", sort=False):
        group = group.sort_values("BaseDateTime")
        T = len(group)
        if T < 2:
            continue

        # ── dim 0–1：净位移方向 [§22.2] ──────────────────────────────────────
        dx_total = group["delta_x_m"].sum()
        dy_total = group["delta_y_m"].sum()
        theta_net = np.arctan2(dx_total, dy_total)  # atan2(东向, 北向)
        sin_net = np.sin(theta_net)
        cos_net = np.cos(theta_net)

        # ── dim 2–3：速度统计 [§22.3] ────────────────────────────────────────
        sog_ms_mean = group["SOG_ms"].mean()
        sog_ms_max  = group["SOG_ms"].max()

        # ── dim 4–5：路径统计 [§22.4] ────────────────────────────────────────
        dx_arr = group["delta_x_m"].to_numpy(dtype=np.float64)
        dy_arr = group["delta_y_m"].to_numpy(dtype=np.float64)
        step_dists = np.sqrt(dx_arr ** 2 + dy_arr ** 2)
        L_total = float(step_dists.sum())  # 总路径长度（米）

        # ── dim 6–7：转向签名 [§22.5, §23] ──────────────────────────────────
        # [P2-F 修复] 必须使用原始 COG 列（不是 sin_COG/cos_COG）
        if "COG" not in group.columns:
            raise KeyError(
                "原始 COG 列不存在！请确认 §13 COG 圆周编码时未删除原始 COG 列。"
                "（审计修复点 P2-F）"
            )
        left_score, right_score = compute_turn_signature(group["COG"], T)

        # ── dim 8–11：起终点 UTM 空间坐标 ─────────────────────────────────────
        start_x = float(group["x_m"].iloc[0])
        start_y = float(group["y_m"].iloc[0])
        end_x   = float(group["x_m"].iloc[-1])
        end_y   = float(group["y_m"].iloc[-1])

        feature_row = [
            sin_net, cos_net,           # 净位移方向
            sog_ms_mean, sog_ms_max,    # 速度统计
            L_total, float(T),          # 路径统计
            left_score, right_score,    # 转向签名
            start_x, start_y,          # 起点 UTM 坐标
            end_x, end_y,              # 终点 UTM 坐标
        ]

        feature_rows.append(feature_row)
        traj_ids_ordered.append(traj_id)

    features_matrix = np.array(feature_rows, dtype=np.float64)
    logger.info(
        f"粗聚类特征矩阵: shape={features_matrix.shape}, "
        f"traj_id 总数={len(traj_ids_ordered)}"
    )
    return features_matrix, traj_ids_ordered


# ══════════════════════════════════════════════════════════════════════════════
# §24 — MinMax 归一化 + PCA 降维
# ══════════════════════════════════════════════════════════════════════════════

def fit_scaler_and_pca(
    features: np.ndarray,
    save_dir: Path,
) -> Tuple[MinMaxScaler, PCA, np.ndarray]:
    """
    对训练集特征执行退化列剔除 + MinMax 归一化 + PCA 降维 [§24]。

    步骤：
      0. 剔除方差为 0 的退化特征列（防止 PCA 数值不稳定）
      1. MinMaxScaler.fit_transform（只在训练集上拟合）[§24.1]
      2. 全维 PCA 拟合，找到使累积方差超过 90% 的最小主成分数 K [§24.3]
      3. 用最优 K 重新拟合 PCA，保存对象

    返回：
        (scaler, pca, features_pca) 归一化器、PCA 对象、PCA 变换后的特征矩阵
    """
    logger.info("MinMax 归一化 + PCA 降维…")

    features = np.asarray(features, dtype=np.float64)
    tail = float(getattr(CFG, "COARSE_WINSORIZE_TAIL_PCT", 0.0) or 0.0)
    if tail > 0.0 and features.ndim == 2 and features.shape[0] > 0:
        lo_p, hi_p = tail, 100.0 - tail
        for j in range(features.shape[1]):
            col = features[:, j]
            if not np.isfinite(col).any():
                continue
            a, b = np.percentile(col[np.isfinite(col)], [lo_p, hi_p])
            features[:, j] = np.clip(col, a, b)
        logger.info(
            f"  已对粗聚类特征按列 Winsorize（尾部各 {tail:g}%）以降低极端值对 PCA 的影响"
        )

    # ── 预处理：剔除方差为 0 的退化特征列 ────────────────────────────────────
    col_var = np.var(features, axis=0)
    degenerate_mask = col_var < 1e-12
    if degenerate_mask.any():
        n_deg = int(degenerate_mask.sum())
        deg_dims = list(np.where(degenerate_mask)[0])
        logger.warning(
            f"  剔除 {n_deg} 个方差为 0 的退化特征维度 {deg_dims}，"
            f"原始 {features.shape[1]} 维 → {features.shape[1] - n_deg} 维"
        )
        features = features[:, ~degenerate_mask]

    np.save(str(save_dir / "degenerate_mask.npy"), degenerate_mask)

    # ── NaN/Inf 清理（避免 MinMax/PCA 出现 overflow 与 matmul 告警）──────────
    features = np.asarray(features, dtype=np.float64)
    if not np.isfinite(features).all():
        n_bad = int(np.sum(~np.isfinite(features)))
        logger.warning(
            f"  粗聚类特征含 {n_bad} 个 NaN/Inf，已用列中位数替换后再归一化"
        )
        col_med = np.nanmedian(features, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        bad = ~np.isfinite(features)
        features = features.copy()
        features[bad] = np.take(col_med, np.where(bad)[1])
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # ── 空间特征独立标准化（先 Z-score，再 MinMax）──────────────────────────
    # 目的：UTM 绝对坐标量纲远大于其他行为特征，直接 MinMax 会放大病态协方差风险。
    spatial_orig_idxs = tuple(getattr(CFG, "COARSE_SPATIAL_FEATURE_IDXS", ()))
    spatial_new_idxs: List[int] = []
    if len(spatial_orig_idxs) > 0:
        kept_orig_idx = np.where(~degenerate_mask)[0]
        orig_to_new = {
            int(orig_idx): int(new_idx)
            for new_idx, orig_idx in enumerate(kept_orig_idx)
        }
        spatial_new_idxs = [
            orig_to_new[int(i)]
            for i in spatial_orig_idxs
            if int(i) in orig_to_new
        ]

    idx_path = save_dir / "coarse_spatial_scaled_idx.npy"
    mu_path = save_dir / "coarse_spatial_mu.npy"
    sigma_path = save_dir / "coarse_spatial_sigma.npy"

    if spatial_new_idxs:
        spatial_block = features[:, spatial_new_idxs].astype(np.float64)
        spatial_mu = np.mean(spatial_block, axis=0)
        spatial_sigma = np.std(spatial_block, axis=0, ddof=0)
        eps = float(getattr(CFG, "COARSE_SPATIAL_STD_EPS", 1e-6))
        spatial_sigma = np.where(spatial_sigma < eps, 1.0, spatial_sigma)
        features[:, spatial_new_idxs] = (spatial_block - spatial_mu) / spatial_sigma

        np.save(str(idx_path), np.array(spatial_new_idxs, dtype=np.int64))
        np.save(str(mu_path), spatial_mu.astype(np.float64))
        np.save(str(sigma_path), spatial_sigma.astype(np.float64))
        logger.info(
            f"  空间特征列 {spatial_new_idxs} 已做 Z-score 标准化后再 MinMax"
        )
    else:
        for p in (idx_path, mu_path, sigma_path):
            if p.exists():
                p.unlink()

    # ── MinMax 归一化 [§24.1] ────────────────────────────────────────────────
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    features_scaled = np.nan_to_num(
        features_scaled, nan=0.5, posinf=1.0, neginf=0.0
    )

    # ── 全维 PCA 确定 K [§24.3] ──────────────────────────────────────────────
    _solver = getattr(CFG, "COARSE_PCA_SVD_SOLVER", "randomized")
    pca_full = PCA(
        n_components=None, random_state=CFG.SEED, svd_solver=_solver
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        pca_full.fit(features_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    K = int(np.argmax(cumvar >= CFG.PCA_VAR_RATIO) + 1)
    K = max(K, 2)  # 至少保留 2 个主成分

    logger.info(
        f"  累积方差 ≥ {CFG.PCA_VAR_RATIO*100:.0f}% 需要 K={K} 个主成分"
        f"（原始 {features.shape[1]} 维）"
    )
    logger.info(f"  各主成分方差贡献率: {pca_full.explained_variance_ratio_[:K+2].round(3)}")

    # 用最优 K 重新拟合
    pca = PCA(n_components=K, random_state=CFG.SEED, svd_solver=_solver)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        features_pca = pca.fit_transform(features_scaled)
    features_pca = np.nan_to_num(features_pca, nan=0.0, posinf=0.0, neginf=0.0)

    # 持久化保存 [§24.4]
    import joblib
    joblib.dump(scaler, save_dir / "coarse_minmax_scaler.pkl")
    joblib.dump(pca,    save_dir / "coarse_pca.pkl")

    logger.info(f"  PCA 变换后特征矩阵 shape: {features_pca.shape}")
    return scaler, pca, features_pca


def transform_features(
    features: np.ndarray,
    scaler: MinMaxScaler,
    pca: PCA,
    save_dir: Optional[Path] = None,
) -> np.ndarray:
    """
    对新特征应用已拟合的退化列掩码 + MinMaxScaler + PCA（不重新拟合）[§24.4]。
    """
    if save_dir is not None:
        deg_path = save_dir / "degenerate_mask.npy"
        if deg_path.exists():
            degenerate_mask = np.load(str(deg_path))
            features = features[:, ~degenerate_mask]

        idx_path = save_dir / "coarse_spatial_scaled_idx.npy"
        mu_path = save_dir / "coarse_spatial_mu.npy"
        sigma_path = save_dir / "coarse_spatial_sigma.npy"
        if idx_path.exists() and mu_path.exists() and sigma_path.exists():
            spatial_new_idxs = np.load(str(idx_path)).astype(np.int64)
            spatial_mu = np.load(str(mu_path)).astype(np.float64)
            spatial_sigma = np.load(str(sigma_path)).astype(np.float64)
            if (
                len(spatial_new_idxs) > 0
                and len(spatial_new_idxs) == len(spatial_mu)
                and len(spatial_new_idxs) == len(spatial_sigma)
            ):
                features = np.asarray(features, dtype=np.float64)
                features[:, spatial_new_idxs] = (
                    features[:, spatial_new_idxs] - spatial_mu
                ) / spatial_sigma

    features_scaled = scaler.transform(features)
    features_scaled = np.nan_to_num(features_scaled, nan=0.5)

    return pca.transform(features_scaled)


# ══════════════════════════════════════════════════════════════════════════════
# §25–26 — HDBSCAN 粗聚类
# ══════════════════════════════════════════════════════════════════════════════

def search_hdbscan_params(
    features_pca: np.ndarray,
    traj_ids: List[str],
    save_dir: Path,
) -> Dict[str, Any]:
    """
    HDBSCAN 三步参数搜索 [§25]。

    步骤：
      1. k-distance 图（k=5），确定 cluster_selection_epsilon 参考量级 [§25.1]
      2. 三指标网格扫描（轮廓系数 S、CH 指数、DBI 指数）[§25.2]
      3. 返回前 5 组候选参数（地理可解释性人工验证由用户自行完成 [§25.3]）

    返回：
        含候选参数列表的字典
    """
    if not HDBSCAN_AVAILABLE:
        raise ImportError("请安装 hdbscan: pip install hdbscan")

    N = len(features_pca)
    logger.info(f"HDBSCAN 参数搜索 (N={N} 条训练轨迹)…")
    if N < 2:
        raise RuntimeError(
            "训练轨迹数量不足（N < 2），无法执行 HDBSCAN 参数搜索。"
            "请增加训练数据后重试。"
        )

    # ── 步骤 1：k-distance 图 [§25.1] ────────────────────────────────────────
    # 小样本保护：n_neighbors 必须 <= 样本数；k 为“第 k 近邻”，需满足 k >= 1。
    k = min(CFG.HDBSCAN_KDIST_K, N - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(features_pca)
    distances, _ = nbrs.kneighbors(features_pca)
    k_dist = np.sort(distances[:, k])  # 每个点到第 k 个最近邻的距离

    eps_ref = float(np.percentile(k_dist, 75))  # k-distance 图肘点估计
    logger.info(f"  k-distance 图肘点参考 ε ≈ {eps_ref:.4f}")

    # ── 步骤 2：三指标网格扫描 [§25.2] ──────────────────────────────────────
    min_cluster_size_range = range(5, min(101, N // 10 + 1), max(1, N // 100))
    min_samples_range = range(1, 11)

    best_candidates = []

    for mcs in min_cluster_size_range:
        for ms in min_samples_range:
            try:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=ms,
                    cluster_selection_epsilon=eps_ref,
                    cluster_selection_method="eom",   # [§26.2]
                    metric="euclidean",
                )
                labels = clusterer.fit_predict(features_pca)
            except Exception:
                continue

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_ratio = (labels == -1).mean()

            # 约束条件：噪声比例 [5%, 40%]，簇数量 [5, 10] [§25.2]
            if not (
                CFG.HDBSCAN_NOISE_MIN <= noise_ratio <= CFG.HDBSCAN_NOISE_MAX and
                CFG.HDBSCAN_N_COARSE_MIN <= n_clusters <= CFG.HDBSCAN_N_COARSE_MAX
            ):
                continue

            # 仅对有簇标签的轨迹计算三指标（跳过噪声点）
            non_noise = labels != -1
            if non_noise.sum() < 2 * n_clusters:
                continue  # 样本量过少

            X_nn = features_pca[non_noise]
            L_nn = labels[non_noise]

            try:
                s  = silhouette_score(X_nn, L_nn, metric="euclidean")
                ch = calinski_harabasz_score(X_nn, L_nn)
                db = davies_bouldin_score(X_nn, L_nn)
            except Exception:
                continue

            best_candidates.append({
                "min_cluster_size": mcs,
                "min_samples": ms,
                "n_clusters": n_clusters,
                "noise_ratio": float(noise_ratio),
                "silhouette": float(s),
                "calinski_harabasz": float(ch),
                "davies_bouldin": float(db),
            })

    if not best_candidates:
        logger.warning(
            "参数网格扫描未找到满足严格约束的组合，"
            "使用宽松搜索（簇数硬上限 = 2 × HDBSCAN_N_COARSE_MAX）…"
        )
        hard_max_clusters = CFG.HDBSCAN_N_COARSE_MAX * 2
        fallback_candidates = []
        for mcs in min_cluster_size_range:
            for ms in min_samples_range:
                try:
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=mcs,
                        min_samples=ms,
                        cluster_selection_epsilon=eps_ref,
                        cluster_selection_method="eom",
                        metric="euclidean",
                    )
                    labels = clusterer.fit_predict(features_pca)
                except Exception:
                    continue

                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                noise_ratio = float((labels == -1).mean())
                non_noise = labels != -1
                if n_clusters < 2 or non_noise.sum() < 4:
                    continue
                if n_clusters > hard_max_clusters:
                    continue

                X_nn = features_pca[non_noise]
                L_nn = labels[non_noise]
                try:
                    s = float(silhouette_score(X_nn, L_nn, metric="euclidean"))
                except Exception:
                    s = -1.0

                fallback_candidates.append({
                    "min_cluster_size": mcs,
                    "min_samples": ms,
                    "n_clusters": n_clusters,
                    "noise_ratio": noise_ratio,
                    "silhouette": s,
                    "calinski_harabasz": 0.0,
                    "davies_bouldin": 999.0,
                })

        if not fallback_candidates:
            raise RuntimeError(
                "参数网格扫描中未找到可用 HDBSCAN 参数组合。"
                "请检查输入数据规模或质量。"
            )

        target_clusters = (CFG.HDBSCAN_N_COARSE_MIN + CFG.HDBSCAN_N_COARSE_MAX) / 2
        target_noise = (CFG.HDBSCAN_NOISE_MIN + CFG.HDBSCAN_NOISE_MAX) / 2
        best_candidates = sorted(
            fallback_candidates,
            key=lambda x: (
                abs(x["n_clusters"] - target_clusters),
                abs(x["noise_ratio"] - target_noise),
                -x["silhouette"],
            ),
        )[:5]

    # 综合排名：轮廓系数降序（越高越好）+ CH 降序 + DBI 升序
    df_cand = pd.DataFrame(best_candidates)
    df_cand["rank_s"]  = df_cand["silhouette"].rank(ascending=False)
    df_cand["rank_ch"] = df_cand["calinski_harabasz"].rank(ascending=False)
    df_cand["rank_db"] = df_cand["davies_bouldin"].rank(ascending=True)
    df_cand["composite_rank"] = df_cand[["rank_s", "rank_ch", "rank_db"]].mean(axis=1)
    df_cand = df_cand.sort_values("composite_rank").head(5)

    logger.info(f"\n前 5 组候选 HDBSCAN 参数（请进行地理可解释性人工验证 [§25.3]）：")
    logger.info(df_cand[[
        "min_cluster_size", "min_samples", "n_clusters",
        "noise_ratio", "silhouette", "calinski_harabasz", "davies_bouldin"
    ]].to_string(index=False))

    result = {
        "eps_ref": eps_ref,
        "k_dist_sorted": k_dist.tolist(),
        "candidates": df_cand.to_dict(orient="records"),
        "recommended": df_cand.iloc[0].to_dict(),
    }

    # 保存搜索结果
    with open(save_dir / "hdbscan_param_search.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    return result


def run_coarse_clustering(
    features_pca: np.ndarray,
    traj_ids: List[str],
    min_cluster_size: int,
    min_samples: int,
    eps_ref: float,
    save_dir: Path,
) -> np.ndarray:
    """
    执行 HDBSCAN 粗聚类并持久化保存结果 [§26]。

    [§26.1] 防泄露断言：确认输入轨迹均属于训练集。
    [§26.3] 持久化保存：标签数组、HDBSCAN 模型、元信息 JSON。
    注意：Medoid 不在本步保存（在步骤 11.5 中计算）。

    参数：
        features_pca  : PCA 变换后的特征矩阵 (N, K)
        traj_ids      : 与矩阵行对应的训练集轨迹 ID 列表
        min_cluster_size, min_samples, eps_ref: HDBSCAN 参数

    返回：
        labels: 各轨迹的粗聚类标签数组（-1 表示噪声）
    """
    if not HDBSCAN_AVAILABLE:
        raise ImportError("请安装 hdbscan: pip install hdbscan")

    logger.info(
        f"执行 HDBSCAN 粗聚类 "
        f"(min_cluster_size={min_cluster_size}, min_samples={min_samples})…"
    )

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=eps_ref,
        cluster_selection_method="eom",
        metric="euclidean",
        prediction_data=True,   # 保留预测数据，支持 approximate_predict
    )
    labels = clusterer.fit_predict(features_pca)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_ratio = (labels == -1).mean()
    logger.info(
        f"粗聚类完成: {n_clusters} 个簇, 噪声比例 {noise_ratio*100:.1f}%"
    )

    # 健全性验证 [§46.1]
    if not (CFG.HDBSCAN_NOISE_MIN <= noise_ratio <= CFG.HDBSCAN_NOISE_MAX):
        logger.warning(
            f"粗聚类噪声比例 {noise_ratio*100:.1f}% 不在 "
            f"[{CFG.HDBSCAN_NOISE_MIN*100:.0f}%, {CFG.HDBSCAN_NOISE_MAX*100:.0f}%] 范围内，"
            "请返回参数搜索步骤"
        )

    # 持久化保存
    import joblib
    joblib.dump(clusterer, save_dir / "hdbscan_model.pkl")
    np.save(save_dir / "coarse_labels.npy", labels)

    # 元信息 JSON（不含 medoid，medoid 在步骤 11.5 中计算）
    coarse_meta = {}
    for c_id in np.unique(labels):
        if c_id == -1:
            continue
        mask = labels == c_id
        coarse_meta[f"C{c_id}"] = {
            "n_trajs": int(mask.sum()),
            "traj_ids": [traj_ids[i] for i in np.where(mask)[0]],
        }

    with open(save_dir / "coarse_cluster_meta.json", "w") as f:
        json.dump(coarse_meta, f, indent=2)

    return labels


# ══════════════════════════════════════════════════════════════════════════════
# §26.5 — 粗簇 SSPD 矩阵计算与 Medoid 提取（步骤 11.5）
# ══════════════════════════════════════════════════════════════════════════════

def compute_coarse_cluster_sspd_and_medoid(
    df_train: pd.DataFrame,
    coarse_labels: np.ndarray,
    traj_ids_ordered: List[str],
    save_dir: Path,
) -> Dict[int, Dict]:
    """
    步骤 11.5：对每个粗簇计算两两 SSPD 矩阵并提取 Medoid [§26.5]。

    此步骤在 HDBSCAN 完成后立即执行，细聚类（步骤 12）直接复用此矩阵。
    消除重复计算：步骤 11.5 和步骤 12 共用同一份 SSPD 矩阵。

    [N11 修复] 同步保存 traj_order_C{c}.json（轨迹排列顺序索引文件）。

    持久化文件（每个粗簇）：
      medoid_full_C{c}.npy    : 完整 medoid 轨迹 UTM 坐标，shape (T, 2)
      medoid_prefix_C{c}.npy  : medoid 前 50% 段落，shape (T//2, 2)
      sspd_matrix_C{c}.npy    : SSPD 矩阵（或 .dat 用于 memmap）
      traj_order_C{c}.json    : 轨迹排列顺序索引文件 [N11 修复]

    返回：
        coarse_medoid_info: {coarse_id: {"medoid_traj_id": ..., "medoid_idx": ..., ...}}
    """
    logger.info("步骤 11.5：粗簇 SSPD 矩阵计算与 Medoid 提取…")

    # 构建 traj_id → DataFrame 的索引（避免重复 groupby）
    traj_df_map: Dict[str, pd.DataFrame] = {
        tid: grp.sort_values("BaseDateTime")
        for tid, grp in df_train.groupby("traj_id", sort=False)
    }

    coarse_medoid_info: Dict[int, Dict] = {}
    unique_coarse_ids = sorted(set(coarse_labels) - {-1})

    for c_id_raw in unique_coarse_ids:
        c_id = int(c_id_raw)
        mask = coarse_labels == c_id
        c_traj_ids = [traj_ids_ordered[i] for i in np.where(mask)[0]]
        N_c = len(c_traj_ids)
        logger.info(f"  粗簇 C{c_id}: {N_c} 条训练轨迹")

        # 提取各轨迹的 UTM 坐标，执行零长度防护
        trajs: List[np.ndarray] = []
        valid_traj_ids: List[str] = []

        for tid in c_traj_ids:
            if tid not in traj_df_map:
                logger.warning(f"  轨迹 {tid} 不在 df_train 中，跳过")
                continue
            coords = traj_df_map[tid][["x_m", "y_m"]].to_numpy(dtype=np.float64)
            cleaned = _zero_length_guard(coords)
            if cleaned is None:
                logger.warning(f"  轨迹 {tid} 零长度防护后退化为单点，丢弃")
                continue
            trajs.append(cleaned)
            valid_traj_ids.append(tid)

        if len(trajs) < 2:
            logger.warning(f"  粗簇 C{c_id} 有效轨迹数 < 2，跳过 SSPD 计算")
            continue

        # 计算 SSPD 矩阵（同时保存 traj_order_C{c}.json）[N11 修复]
        sspd_mat, _ = compute_sspd_matrix(
            trajs, valid_traj_ids, save_dir, f"C{c_id}"
        )

        # Medoid 提取 [§26.5.4]
        row_sums = sspd_mat.sum(axis=1)
        medoid_local_idx = int(np.argmin(row_sums))
        medoid_traj_id = valid_traj_ids[medoid_local_idx]
        medoid_coords = trajs[medoid_local_idx]  # shape (T, 2)

        # 保存完整 medoid 轨迹 [§26.5.5]
        np.save(save_dir / f"medoid_full_C{c_id}.npy", medoid_coords.astype(np.float64))

        # 保存前 50% 段落（用于快速近似分配）[§26.5.5]
        prefix_len = max(2, len(medoid_coords) // 2)
        medoid_prefix = medoid_coords[:prefix_len]
        np.save(save_dir / f"medoid_prefix_C{c_id}.npy", medoid_prefix.astype(np.float64))

        logger.info(
            f"  C{c_id} Medoid: {medoid_traj_id} "
            f"(T={len(medoid_coords)}, SSPD 行和={row_sums[medoid_local_idx]:.1f})"
        )

        coarse_medoid_info[c_id] = {
            "medoid_traj_id":  medoid_traj_id,
            "medoid_idx":      medoid_local_idx,
            "n_trajs":         len(valid_traj_ids),
            "valid_traj_ids":  valid_traj_ids,
        }

    # 保存元信息
    with open(save_dir / "coarse_medoid_info.json", "w") as f:
        json.dump(
            {k: {kk: vv for kk, vv in v.items() if kk != "medoid_coords"}
             for k, v in coarse_medoid_info.items()},
            f, indent=2
        )

    return coarse_medoid_info


# ══════════════════════════════════════════════════════════════════════════════
# §27 — 细聚类：SSPD 矩阵 + DBSCAN(metric='precomputed')
# ══════════════════════════════════════════════════════════════════════════════

def run_fine_clustering(
    coarse_medoid_info: Dict[int, Dict],
    save_dir: Path,
) -> Tuple[Dict[str, Dict], Dict[int, np.ndarray]]:
    """
    步骤 12：细聚类，直接加载步骤 11.5 中的 SSPD 矩阵（无需重新计算）[§27]。

    对每个粗聚类簇（噪声簇标签 -1 跳过）独立执行：
      1. 加载 sspd_matrix_C{c}.npy [§27.1]
      2. 零长度一致性确认 [§27.2]
      3. ε 参数确定（物理上下界约束 [200m, 2000m]）[§27.3]
      4. DBSCAN(metric='precomputed') [§27.4]
      5. 持久化保存细聚类标签及元信息

    细粒度簇 ID 格式：C{coarse_id}_F{fine_id}。

    返回：
        fine_cluster_meta       : {"C{c}_F{f}": {"traj_ids": [...], "eps": ..., ...}}
        fine_labels_per_cluster : {coarse_id: np.ndarray of fine labels}
    """
    logger.info("步骤 12：细聚类（DBSCAN + SSPD precomputed）…")

    fine_cluster_meta: Dict[str, Dict] = {}
    fine_labels_per_cluster: Dict[int, np.ndarray] = {}
    global_fine_subclusters = 0

    for c_id, c_info in coarse_medoid_info.items():
        valid_traj_ids = c_info["valid_traj_ids"]
        N_c = len(valid_traj_ids)

        if N_c < 2:
            continue

        # 加载步骤 11.5 中计算的 SSPD 矩阵（无需重新计算）
        sspd_mat = load_coarse_sspd_matrix_from_disk(
            save_dir, f"C{c_id}", N_c
        )
        if sspd_mat is None:
            logger.error(
                f"  粗簇 C{c_id} 无与当前轨迹数 {N_c} 一致的 SSPD 矩阵，跳过细聚类"
            )
            continue

        # ── ε 参数确定 [§27.3] ────────────────────────────────────────────────
        # 基础候选值：非零值的第 25 百分位数
        nonzero_vals = sspd_mat[sspd_mat > 0]
        if len(nonzero_vals) == 0:
            logger.warning(f"  粗簇 C{c_id} SSPD 矩阵全为 0，跳过细聚类")
            continue

        eps_q25 = float(np.percentile(nonzero_vals, 25))
        eps_base = float(np.clip(eps_q25, CFG.FINE_EPS_LB_M, CFG.FINE_EPS_UB_M))

        # 以对数等间隔方式取候选点
        # 大 N 情况下 silhouette_score(预计算距离) 代价很高，容易触发 OOM
        num_eps = 5
        if N_c >= 1000:
            num_eps = 3
        eps_candidates = np.logspace(
            np.log10(max(eps_base * 0.5, CFG.FINE_EPS_LB_M)),
            np.log10(min(eps_base * 2.0, CFG.FINE_EPS_UB_M)),
            num=num_eps,
        )

        # MinPts 参数扫描
        min_pts_end = min(21, N_c // 5 + 1)
        if N_c >= 1000:
            min_pts_end = min(10, N_c // 5 + 1)
        min_pts_range = range(5, min_pts_end)

        best_eps, best_minpts = eps_base, 5
        best_silhouette = -np.inf

        for eps_cand in eps_candidates:
            for min_pts in min_pts_range:
                db = DBSCAN(
                    eps=eps_cand,
                    min_samples=min_pts,
                    metric="precomputed",
                )
                fine_labels = db.fit_predict(sspd_mat)
                n_fine = len(set(fine_labels)) - (1 if -1 in fine_labels else 0)
                noise_r = (fine_labels == -1).mean()

                if not (
                    CFG.FINE_N_SUBCLUSTERS_MIN <= n_fine <= CFG.FINE_N_SUBCLUSTERS_MAX and
                    CFG.FINE_NOISE_MIN <= noise_r <= CFG.FINE_NOISE_MAX
                ):
                    continue

                non_noise = fine_labels != -1
                if non_noise.sum() < 2 * n_fine:
                    continue

                try:
                    s = silhouette_score(
                        sspd_mat[non_noise][:, non_noise],
                        fine_labels[non_noise],
                        metric="precomputed",
                    )
                except Exception:
                    continue

                if s > best_silhouette:
                    best_silhouette = s
                    best_eps = eps_cand
                    best_minpts = min_pts

        if not np.isfinite(best_silhouette):
            logger.error(
                f"  粗簇 C{c_id}: 细聚类搜索失败（轮廓非有限），退化为单细簇占位 "
                f"（degenerate_fallback；推断不路由至该细簇，仅用粗簇 global）"
            )
            fine_labels = np.zeros(N_c, dtype=int)
            global_fine_subclusters += 1
            cluster_key = f"C{c_id}_F0"
            fine_cluster_meta[cluster_key] = {
                "coarse_id": c_id,
                "fine_id": 0,
                "traj_ids": list(valid_traj_ids),
                "n_trajs": N_c,
                "eps": -1.0,
                "min_pts": -1,
                "degenerate_fallback": True,
            }
            fine_labels_per_cluster[c_id] = fine_labels
            np.save(save_dir / f"fine_labels_C{c_id}.npy", fine_labels)
            continue

        logger.info(
            f"  粗簇 C{c_id}: 最优细聚类参数 ε={best_eps:.1f}m, "
            f"MinPts={best_minpts}, 轮廓系数={best_silhouette:.3f}"
        )

        # ── 执行最终细聚类 [§27.4] ──────────────────────────────────────────
        db_final = DBSCAN(eps=best_eps, min_samples=best_minpts, metric="precomputed")
        fine_labels = db_final.fit_predict(sspd_mat)

        n_fine_clusters = len(set(fine_labels)) - (1 if -1 in fine_labels else 0)
        global_fine_subclusters += n_fine_clusters

        # 整理细聚类元信息
        for f_id in sorted(set(fine_labels)):
            if f_id == -1:
                continue
            f_mask = fine_labels == f_id
            f_traj_ids = [valid_traj_ids[i] for i in np.where(f_mask)[0]]
            cluster_key = f"C{c_id}_F{f_id}"
            fine_cluster_meta[cluster_key] = {
                "coarse_id":  c_id,
                "fine_id":    f_id,
                "traj_ids":   f_traj_ids,
                "n_trajs":    len(f_traj_ids),
                "eps":        float(best_eps),
                "min_pts":    best_minpts,
            }

        fine_labels_per_cluster[c_id] = fine_labels

        # 持久化保存细聚类标签
        np.save(
            save_dir / f"fine_labels_C{c_id}.npy",
            fine_labels
        )

    logger.info(
        f"细聚类完成：全局共 {global_fine_subclusters} 个细粒度子簇"
    )

    # 健全性验证 [§46.2]
    if not (8 <= global_fine_subclusters <= 20):
        logger.warning(
            f"全局细粒度子簇总数 {global_fine_subclusters} 不在 [8, 20] 范围内"
        )

    with open(save_dir / "fine_cluster_meta.json", "w") as f:
        json.dump(
            fine_cluster_meta,
            f,
            indent=2,
            default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else x,
        )

    return fine_cluster_meta, fine_labels_per_cluster


# ══════════════════════════════════════════════════════════════════════════════
# §28 — 聚类后处理：噪声与小簇管理
# ══════════════════════════════════════════════════════════════════════════════

def merge_small_coarse_clusters(
    features_pca: np.ndarray,
    traj_ids_ordered: List[str],
    coarse_labels: np.ndarray,
    save_dir: Path,
) -> np.ndarray:
    """
    粗聚类小簇合并 [§28.2]。

    训练轨迹数少于 COARSE_MIN_TRAIN_TRAJS 的粗聚类小簇，
    通过特征空间最近邻合并到相邻粗簇（不重新执行 HDBSCAN）。

    返回：更新后的 coarse_labels 数组（小簇已重新标记）
    """
    logger.info("粗聚类小簇合并处理…")
    labels = coarse_labels.copy()

    unique_ids, counts = np.unique(labels[labels != -1], return_counts=True)
    small_ids = unique_ids[counts < CFG.COARSE_MIN_TRAIN_TRAJS]

    if len(small_ids) == 0:
        logger.info("  无粗聚类小簇，跳过合并")
        return labels

    # 计算各粗簇的质心（特征均值）
    cluster_centroids: Dict[int, np.ndarray] = {}
    for c_id in unique_ids:
        if c_id in small_ids:
            continue
        mask = labels == c_id
        cluster_centroids[c_id] = features_pca[mask].mean(axis=0)

    for s_id in small_ids:
        s_mask = labels == s_id
        s_centroid = features_pca[s_mask].mean(axis=0)

        # 找最近邻有效粗簇
        best_target = min(
            cluster_centroids.keys(),
            key=lambda c: np.linalg.norm(s_centroid - cluster_centroids[c]),
        )
        labels[s_mask] = best_target
        logger.info(f"  小簇 C{s_id} ({s_mask.sum()} 条) → 合并到 C{best_target}")

    # 更新保存
    np.save(save_dir / "coarse_labels_merged.npy", labels)
    return labels


# ══════════════════════════════════════════════════════════════════════════════
# §30 — 细粒度子簇 Medoid 提取
# ══════════════════════════════════════════════════════════════════════════════

def extract_fine_medoids(
    df_train: pd.DataFrame,
    fine_cluster_meta: Dict[str, Dict],
    save_dir: Path,
) -> Dict[str, Dict]:
    """
    步骤 13：细粒度子簇 Medoid 提取与簇半径计算 [§30]。

    [N11 修复] 必须通过 traj_order_C{c}.json 中记录的轨迹排列顺序，
    确定细簇各轨迹在粗簇 SSPD 矩阵中对应的行列索引，
    用 np.ix_(fine_indices, fine_indices) 提取细簇子矩阵。

    不可直接对全量粗簇矩阵执行行和最小值（会将非细簇轨迹的距离纳入计算）。

    同时计算每个细粒度子簇的高质量训练轨迹到 medoid 的 SSPD 均值+2σ（簇半径）。

    返回：
        更新后的 fine_cluster_meta（含 medoid_traj_id、cluster_radius 等）
    """
    logger.info("步骤 13：细粒度子簇 Medoid 提取…")

    traj_df_map = {
        tid: grp.sort_values("BaseDateTime")
        for tid, grp in df_train.groupby("traj_id", sort=False)
    }

    for cluster_key, c_meta in fine_cluster_meta.items():
        if c_meta.get("degenerate_fallback"):
            logger.info(
                f"  {cluster_key}: degenerate_fallback，跳过 Medoid/簇半径及磁盘产物"
            )
            continue

        c_id = c_meta["coarse_id"]
        fine_traj_ids = c_meta["traj_ids"]
        N_f = len(fine_traj_ids)

        if N_f < 2:
            logger.warning(f"  {cluster_key}: 轨迹数 < 2，跳过 Medoid 提取")
            continue

        # [N11 修复] 加载粗簇轨迹排列顺序索引文件
        order_file = save_dir / f"traj_order_C{c_id}.json"
        if not order_file.exists():
            raise FileNotFoundError(
                f"traj_order_C{c_id}.json 不存在！"
                "请确认步骤 11.5 中已同步保存此文件（N11 修复）"
            )
        with open(order_file) as f:
            traj_order = json.load(f)  # traj_order[i] = 矩阵第 i 行对应的 traj_id

        traj_to_idx = {tid: i for i, tid in enumerate(traj_order)}

        # 获取细簇轨迹对应的粗簇 SSPD 矩阵行列索引
        fine_indices = []
        valid_fine_ids = []
        for tid in fine_traj_ids:
            if tid in traj_to_idx:
                fine_indices.append(traj_to_idx[tid])
                valid_fine_ids.append(tid)
            else:
                logger.warning(f"  {cluster_key}: 轨迹 {tid} 不在 traj_order 中")

        if len(fine_indices) < 2:
            continue

        # 加载粗簇 SSPD 矩阵
        N_c = len(traj_order)
        sspd_full = load_coarse_sspd_matrix_from_disk(
            save_dir, f"C{c_id}", N_c
        )
        if sspd_full is None:
            logger.error(f"  粗簇 C{c_id} 无与 traj_order 长度 {N_c} 一致的 SSPD 矩阵")
            continue

        # 提取细簇子矩阵（N11 修复核心步骤）
        sub_matrix = sspd_full[np.ix_(fine_indices, fine_indices)]

        # 在子矩阵上提取细簇 Medoid（行和最小值）[§30.1]
        medoid_local_idx = int(np.argmin(sub_matrix.sum(axis=1)))
        medoid_traj_id = valid_fine_ids[medoid_local_idx]

        # 获取 Medoid 的 UTM 坐标（完整轨迹和前 50% 段落）[§30.2]
        if medoid_traj_id in traj_df_map:
            medoid_coords = traj_df_map[medoid_traj_id][["x_m", "y_m"]].to_numpy(dtype=np.float64)
        else:
            logger.warning(f"  {cluster_key} Medoid {medoid_traj_id} 不在 traj_df_map 中")
            continue

        prefix_len = max(2, len(medoid_coords) // 2)
        medoid_prefix = medoid_coords[:prefix_len]

        # 保存 Medoid 文件
        np.save(save_dir / f"medoid_full_{cluster_key}.npy",   medoid_coords.astype(np.float64))
        np.save(save_dir / f"medoid_prefix_{cluster_key}.npy", medoid_prefix.astype(np.float64))

        # 计算簇半径：高质量训练样本到 medoid 的 SSPD 均值+2σ [§30.2]
        medoid_distances = sub_matrix[:, medoid_local_idx]  # 各轨迹到 medoid 的 SSPD
        q75 = float(np.percentile(medoid_distances, 75))
        high_quality_dists = medoid_distances[medoid_distances <= q75]
        cluster_radius = float(high_quality_dists.mean() + 2 * high_quality_dists.std())

        c_meta["medoid_traj_id"] = medoid_traj_id
        c_meta["cluster_radius_m"] = cluster_radius
        c_meta["medoid_distances"] = medoid_distances.tolist()

        logger.info(
            f"  {cluster_key}: Medoid={medoid_traj_id}, "
            f"簇半径={cluster_radius:.1f}m"
        )

    # 更新保存
    with open(save_dir / "fine_cluster_meta.json", "w") as f:
        # 序列化时过滤不可 JSON 化的字段
        meta_clean = {}
        for k, v in fine_cluster_meta.items():
            meta_clean[k] = {kk: vv for kk, vv in v.items()
                             if kk != "medoid_distances"}
        json.dump(
            meta_clean,
            f,
            indent=2,
            default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else x,
        )

    return fine_cluster_meta


# ══════════════════════════════════════════════════════════════════════════════
# §31 — 三层样本质量分级
# ══════════════════════════════════════════════════════════════════════════════

def grade_sample_quality(
    fine_cluster_meta: Dict[str, Dict],
    save_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """
    三层样本质量分级 [§31]。

    只用于细粒度簇专属模型的训练权重设置，不用于粗簇通用模型。
    以各轨迹到其所在细粒度子簇 Medoid 的 SSPD 距离为依据：
      ≤ Q75 → 高质量 (tier='high')，权重 1.0
      Q75 到 Q95 → 次要 (tier='secondary')，权重 0.4
      > Q95 → 离群 (tier='outlier')，排除出常规训练集

    返回：
        quality_map: {cluster_key: {"traj_id": {"tier": ..., "weight": ...}}}
    """
    logger.info("三层样本质量分级…")
    quality_map: Dict[str, Dict] = {}

    for cluster_key, c_meta in fine_cluster_meta.items():
        if c_meta.get("degenerate_fallback"):
            continue

        medoid_dists = c_meta.get("medoid_distances")
        traj_ids = c_meta["traj_ids"]

        if medoid_dists is None or len(traj_ids) < 2:
            continue

        dists = np.array(medoid_dists[:len(traj_ids)])
        q75 = float(np.percentile(dists, CFG.QUALITY_Q_HIGH * 100))
        q95 = float(np.percentile(dists, CFG.QUALITY_Q_MED  * 100))

        traj_quality: Dict[str, Dict] = {}
        for tid, d in zip(traj_ids, dists):
            if d <= q75:
                tier = "high"
                weight = CFG.QUALITY_W_HIGH
            elif d <= q95:
                tier = "secondary"
                weight = CFG.QUALITY_W_MED
            else:
                tier = "outlier"
                weight = 0.0
            traj_quality[tid] = {"tier": tier, "weight": weight, "sspd_to_medoid": float(d)}

        quality_map[cluster_key] = traj_quality

        n_high = sum(1 for v in traj_quality.values() if v["tier"] == "high")
        n_sec  = sum(1 for v in traj_quality.values() if v["tier"] == "secondary")
        n_out  = sum(1 for v in traj_quality.values() if v["tier"] == "outlier")
        logger.info(
            f"  {cluster_key}: 高质量={n_high}, 次要={n_sec}, 离群={n_out}"
        )

    with open(save_dir / "sample_quality_map.json", "w") as f:
        json.dump(quality_map, f, indent=2)

    return quality_map


# ══════════════════════════════════════════════════════════════════════════════
# §32 / §49.14 — 推断时噪声阈值计算（步骤 14）
# ══════════════════════════════════════════════════════════════════════════════

def compute_coarse_assignment_noise_threshold(
    df_train: pd.DataFrame,
    coarse_medoid_info: Dict[int, Dict],
    save_dir: Path,
    l_in: int = CFG.L_IN,
) -> Dict[str, float]:
    """
    步骤 14：计算粗聚类分配的推断噪声阈值 [§49.15, N10 修复]。

    [N10 修复] 必须使用训练集每条轨迹的前 L_in=10 步作为前缀，
    与推断时的分配场景完全一致。
    不得使用完整训练轨迹（完整轨迹 SSPD 系统性小于前缀 SSPD，
    导致阈值偏低，推断时误将正常轨迹路由到 CV 回退模型）。

    阈值 = 均值 + 2σ（对所有训练轨迹的最小 SSPD 距离）

    返回：
        {"noise_threshold_mean": ..., "noise_threshold_2sigma": ...}
    """
    logger.info(f"步骤 14：计算推断噪声阈值（L_in={l_in} 步前缀）…")

    traj_df_map = {
        tid: grp.sort_values("BaseDateTime")
        for tid, grp in df_train.groupby("traj_id", sort=False)
    }

    # 加载所有粗簇 medoid 前缀
    medoid_prefixes: Dict[int, np.ndarray] = {}
    for c_id in sorted(coarse_medoid_info.keys()):
        prefix_file = save_dir / f"medoid_prefix_C{c_id}.npy"
        if prefix_file.exists():
            medoid_prefixes[c_id] = np.load(str(prefix_file))

    if not medoid_prefixes:
        raise FileNotFoundError("未找到任何粗簇 medoid 前缀文件，请先执行步骤 11.5")

    min_sspd_dists: List[float] = []

    for tid, grp in traj_df_map.items():
        # 取前 L_in 步作为前缀（若轨迹长度不足则取全部）
        coords = grp[["x_m", "y_m"]].to_numpy(dtype=np.float64)
        prefix = coords[:l_in]

        if len(prefix) < 2:
            continue

        # 计算到各粗簇 medoid 前缀的最小 SSPD
        min_dist = np.inf
        for c_id, med_prefix in medoid_prefixes.items():
            align_len = min(len(prefix), len(med_prefix))
            if align_len < 2:
                continue
            d = compute_sspd(prefix[:align_len], med_prefix[:align_len])
            min_dist = min(min_dist, d)

        if np.isfinite(min_dist):
            min_sspd_dists.append(min_dist)

    dists_arr = np.array(min_sspd_dists)
    threshold_mean = float(dists_arr.mean())
    threshold_2sigma = float(dists_arr.mean() + 2 * dists_arr.std())

    result = {
        "noise_threshold_mean":   threshold_mean,
        "noise_threshold_2sigma": threshold_2sigma,
        "n_trajs_used": len(dists_arr),
        "dist_stats": {
            "min": float(dists_arr.min()),
            "max": float(dists_arr.max()),
            "median": float(np.median(dists_arr)),
        }
    }

    with open(save_dir / "coarse_assignment_meta.json", "w") as f:
        json.dump(result, f, indent=2)

    logger.info(
        f"噪声阈值: 均值={threshold_mean:.1f}m, "
        f"均值+2σ={threshold_2sigma:.1f}m（使用 {len(dists_arr)} 条训练轨迹前缀）"
    )
    return result


# ══════════════════════════════════════════════════════════════════════════════
# §32 — 推断时前缀 SSPD 簇分配
# ══════════════════════════════════════════════════════════════════════════════

def assign_to_coarse_cluster(
    obs_prefix: np.ndarray,
    medoid_prefixes: Dict[int, np.ndarray],
    noise_threshold: float,
) -> int:
    """
    推断时粗聚类分配：前缀 SSPD 最近邻 [§32.1]。

    参数：
        obs_prefix    : 观测前缀 UTM 坐标，shape (T_obs, 2)
        medoid_prefixes: {coarse_id: medoid_prefix_coords}
        noise_threshold: 最大允许距离（来自步骤 14）

    返回：
        最近粗簇 ID（若超过噪声阈值则返回 -1，调用方路由到 CV 回退）
    """
    if len(obs_prefix) < 2:
        return -1  # 前缀过短，无法分配

    best_c_id = -1
    best_dist = np.inf

    for c_id, med_prefix in medoid_prefixes.items():
        align_len = min(len(obs_prefix), len(med_prefix))
        if align_len < 2:
            continue
        d = compute_sspd(obs_prefix[:align_len], med_prefix[:align_len])
        if d < best_dist:
            best_dist = d
            best_c_id = c_id

    if best_dist > noise_threshold:
        return -1  # 超过噪声阈值，路由到 CV 回退

    return best_c_id


def assign_to_fine_cluster(
    obs_prefix: np.ndarray,
    coarse_id: int,
    fine_cluster_meta: Dict[str, Dict],
    save_dir: Path,
) -> str:
    """
    推断时细聚类分配：在已确定粗簇内，用前缀 SSPD 最近邻分配到细粒度子簇 [§32.2]。

    返回：最近细粒度子簇的 cluster_key（如 "C2_F1"）
    """
    best_key = None
    best_dist = np.inf

    for cluster_key, c_meta in fine_cluster_meta.items():
        if c_meta["coarse_id"] != coarse_id:
            continue

        prefix_file = save_dir / f"medoid_prefix_{cluster_key}.npy"
        if not prefix_file.exists():
            continue

        med_prefix = np.load(str(prefix_file)).astype(np.float64)
        align_len = min(len(obs_prefix), len(med_prefix))
        if align_len < 2:
            continue

        d = compute_sspd(obs_prefix[:align_len], med_prefix[:align_len])
        if d < best_dist:
            best_dist = d
            best_key = cluster_key

    return best_key


def determine_model_key(
    cluster_key: str,
    fine_cluster_meta: Dict[str, Dict],
) -> Tuple[str, str]:
    """
    三级模型路由逻辑 [§29.3]。

    第三级：判断该细粒度子簇是否有专属模型（轨迹数 ≥ FINE_MIN_TRAIN_TRAJS）。
      - 有专属模型 → 使用细粒度专属 GRU 模型和细粒度归一化参数
      - 无专属模型 → 退化到所属粗簇的通用 GRU 模型和粗簇归一化参数

    返回：
        (model_key, scaler_key)
        例：("C2_F1", "C2_F1") 或 ("C2_global", "C2_global")
    """
    c_meta = fine_cluster_meta.get(cluster_key, {})
    n_trajs = c_meta.get("n_trajs", 0)
    coarse_id = c_meta.get("coarse_id", -1)

    if n_trajs >= CFG.FINE_MIN_TRAIN_TRAJS:
        return cluster_key, cluster_key  # 专属模型
    else:
        global_key = f"C{coarse_id}_global"
        return global_key, global_key    # 退化到粗簇通用模型 [§28.5]


# ══════════════════════════════════════════════════════════════════════════════
# §39.4 — 验证集簇分配预计算（Method B）
# ══════════════════════════════════════════════════════════════════════════════

def _val_assignment_fields_from_model_key(
    model_key: str, scaler_key: str
) -> Dict[str, Any]:
    """由 route_trajectory 输出的 model_key 反推 coarse_id / fine_id（供 JSON 兼容）。"""
    if model_key == "cv_fallback":
        return {
            "coarse_id": -1,
            "fine_id": -1,
            "model_key": model_key,
            "scaler_key": scaler_key,
        }
    m_g = re.match(r"^C(\d+)_global$", model_key)
    if m_g:
        return {
            "coarse_id": int(m_g.group(1)),
            "fine_id": -1,
            "model_key": model_key,
            "scaler_key": scaler_key,
        }
    m_f = re.match(r"^C(\d+)_F(\d+)$", model_key)
    if m_f:
        return {
            "coarse_id": int(m_f.group(1)),
            "fine_id": int(m_f.group(2)),
            "model_key": model_key,
            "scaler_key": scaler_key,
        }
    logger.warning(f"无法解析 model_key={model_key}，按 cv_fallback 写入")
    return {
        "coarse_id": -1,
        "fine_id": -1,
        "model_key": "cv_fallback",
        "scaler_key": "cv_fallback",
    }


def precompute_val_cluster_assignments(
    df_val: pd.DataFrame,
    fine_cluster_meta: Dict[str, Dict],
    save_dir: Path,
    l_in: int = CFG.L_IN,
) -> Dict[str, Dict[str, str]]:
    """
    步骤 15：一次性为全部验证轨迹预计算簇分配标签（Method B）[§39.4]。

    与线上一致：使用 routing_protocol.route_trajectory（含按最近粗簇的噪声阈值门控）。

    保存 val_cluster_assignments.json：schema_version=2，轨迹表位于 per_traj。
    """
    logger.info(f"步骤 15：验证集簇分配预计算（L_in={l_in} 步前缀，routing_protocol）…")

    coarse_meta_path = save_dir / "coarse_cluster_meta.json"
    if not coarse_meta_path.exists():
        raise FileNotFoundError("coarse_cluster_meta.json 不存在")
    with open(coarse_meta_path, encoding="utf-8") as f:
        coarse_cluster_meta = json.load(f)

    meta_file = save_dir / "coarse_assignment_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError("coarse_assignment_meta.json 不存在，请先执行步骤 14")
    with open(meta_file, encoding="utf-8") as f:
        assign_meta_raw = json.load(f)

    from routing_protocol import (
        ROUTING_SEG_DROPNA_COLS,
        expand_coarse_assignment_meta,
        route_trajectory,
        save_val_cluster_assignments,
    )

    coarse_assignment_meta = expand_coarse_assignment_meta(
        assign_meta_raw, coarse_cluster_meta
    )

    val_assignments: Dict[str, Dict[str, Any]] = {}

    for traj_id, group in df_val.groupby("traj_id", sort=False):
        group = group.sort_values("BaseDateTime")
        seg = group.dropna(subset=list(ROUTING_SEG_DROPNA_COLS)).reset_index(drop=True)
        if len(seg) < l_in:
            val_assignments[traj_id] = {
                "coarse_id": -1,
                "fine_id": -1,
                "model_key": "cv_fallback",
                "scaler_key": "cv_fallback",
            }
            continue
        coords = seg[["x_m", "y_m"]].to_numpy(dtype=np.float64)
        prefix = coords[:l_in]

        if len(prefix) < 2:
            val_assignments[traj_id] = {
                "coarse_id": -1,
                "fine_id": -1,
                "model_key": "cv_fallback",
                "scaler_key": "cv_fallback",
            }
            continue

        model_key, scaler_key = route_trajectory(
            prefix,
            coarse_cluster_meta,
            fine_cluster_meta,
            coarse_assignment_meta,
            save_dir,
        )
        val_assignments[traj_id] = _val_assignment_fields_from_model_key(
            model_key, scaler_key
        )

    out_path = save_dir / "val_cluster_assignments.json"
    save_val_cluster_assignments(out_path, val_assignments)

    n_cv = sum(1 for v in val_assignments.values() if v["model_key"] == "cv_fallback")
    logger.info(
        f"验证集分配完成: {len(val_assignments)} 条验证轨迹, "
        f"其中 {n_cv} 条路由到 CV 回退"
    )

    # 健全性验证 [§46.4]
    val_traj_ids = set(df_val["traj_id"].unique())
    missing = val_traj_ids - set(val_assignments.keys())
    if missing:
        logger.error(f"验证集分配遗漏 {len(missing)} 条轨迹！补充计算后重新保存")

    return val_assignments


# ══════════════════════════════════════════════════════════════════════════════
# 主管线入口：按 §49.10–49.16 顺序执行
# ══════════════════════════════════════════════════════════════════════════════

def run_clustering_pipeline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    save_dir: Path = CLUSTER_DIR,
    min_cluster_size: Optional[int] = None,
    min_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    完整两级聚类管线，按 §49.10–§49.16 顺序执行。

    参数：
        df_train, df_val   : 预处理后的训练/验证数据集
        save_dir           : 聚类结果保存目录
        min_cluster_size   : HDBSCAN 参数（None=自动搜索）
        min_samples        : HDBSCAN 参数（None=自动搜索）

    返回：
        clustering_result 字典，含所有中间结果的引用
    """
    logger.info("=" * 70)
    logger.info("第二章：两级聚类架构")
    logger.info("=" * 70)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── 步骤 10 [§49.10]：粗聚类特征构造与 PCA ─────────────────────────────
    logger.info("\n【步骤 10】粗聚类特征构造与归一化 PCA")
    features_raw, traj_ids_ordered = compute_coarse_features(df_train)

    # [§18.4] 防泄露断言：聚类输入轨迹均属于训练集
    train_traj_set = set(df_train["traj_id"].unique())
    input_set = set(traj_ids_ordered)
    assert input_set.issubset(train_traj_set), \
        "防泄露断言失败：聚类输入包含非训练集轨迹！"
    logger.info(f"防泄露断言通过: 聚类输入 {len(input_set)} 条轨迹均属于训练集")

    scaler, pca, features_pca = fit_scaler_and_pca(features_raw, save_dir)

    # ── 步骤 11 [§49.11]：HDBSCAN 参数搜索与粗聚类 ───────────────────────────
    logger.info("\n【步骤 11】HDBSCAN 粗聚类")
    search_result = search_hdbscan_params(features_pca, traj_ids_ordered, save_dir)

    if min_cluster_size is None or min_samples is None:
        recommended = search_result["recommended"]
        min_cluster_size = int(recommended["min_cluster_size"])
        min_samples      = int(recommended["min_samples"])
        logger.info(
            f"使用自动推荐参数: min_cluster_size={min_cluster_size}, "
            f"min_samples={min_samples}"
        )

    coarse_labels = run_coarse_clustering(
        features_pca, traj_ids_ordered,
        min_cluster_size, min_samples,
        search_result["eps_ref"], save_dir,
    )

    # 小簇合并 [§28.2]
    coarse_labels = merge_small_coarse_clusters(
        features_pca, traj_ids_ordered, coarse_labels, save_dir
    )

    # ── 步骤 11.5 [§49.12]：粗簇 SSPD 矩阵计算与 Medoid 提取 ─────────────────
    logger.info("\n【步骤 11.5】粗簇 SSPD 矩阵计算与 Medoid 提取")
    coarse_medoid_info = compute_coarse_cluster_sspd_and_medoid(
        df_train, coarse_labels, traj_ids_ordered, save_dir
    )

    # ── 步骤 12 [§49.13]：细聚类 ─────────────────────────────────────────────
    logger.info("\n【步骤 12】细聚类（DBSCAN + SSPD precomputed）")
    fine_cluster_meta, fine_labels_per_cluster = run_fine_clustering(coarse_medoid_info, save_dir)

    # ── 步骤 13 [§49.14]：细簇 Medoid 提取与样本质量分级 ──────────────────────
    logger.info("\n【步骤 13】细簇 Medoid 提取与样本质量分级")
    fine_cluster_meta = extract_fine_medoids(df_train, fine_cluster_meta, save_dir)
    quality_map = grade_sample_quality(fine_cluster_meta, save_dir)

    # ── 步骤 14 [§49.15]：计算推断噪声阈值 ───────────────────────────────────
    logger.info("\n【步骤 14】计算推断噪声阈值（L_in 步前缀）")
    noise_threshold_meta = compute_coarse_assignment_noise_threshold(
        df_train, coarse_medoid_info, save_dir
    )

    # ── 步骤 15 [§49.16]：验证集簇分配预计算（Method B）─────────────────────
    logger.info("\n【步骤 15】验证集簇分配预计算（Method B）")
    val_assignments = precompute_val_cluster_assignments(
        df_val, fine_cluster_meta, save_dir
    )

    logger.info("\n两级聚类管线完成！")

    return {
        "scaler":                   scaler,
        "pca":                      pca,
        "features_pca":             features_pca,
        "traj_ids_ordered":         traj_ids_ordered,
        "coarse_labels":            coarse_labels,
        "coarse_medoid_info":       coarse_medoid_info,
        "fine_cluster_meta":        fine_cluster_meta,
        "fine_labels_per_cluster":  fine_labels_per_cluster,
        "quality_map":              quality_map,
        "noise_threshold_meta":     noise_threshold_meta,
        "val_assignments":          val_assignments,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--verify-sspd":
        logging.basicConfig(level=logging.INFO)
        passed = verify_sspd_parallel_correctness()
        print("SSPD 并行正确性验收:", "通过" if passed else "失败")
        sys.exit(0 if passed else 1)

    import pandas as pd
    prep_dir = OUTPUT_DIR / "preprocessing"
    df_train = pd.read_parquet(prep_dir / "train_df.parquet")
    df_val   = pd.read_parquet(prep_dir / "val_df.parquet")
    result = run_clustering_pipeline(df_train, df_val, save_dir=CLUSTER_DIR)
    print("聚类管线完成")
