"""
chapter4_evaluation.py
======================
第四章：评估与验证
对应技术方案 §42–48 + §49.18–49.20

执行步骤：
  步骤 18：测试集评估（推断→反归一化→UTM 累加→坐标反投影→Haversine）
  步骤 19：（可选）后处理聚类验证

评估内容：
  §42   完整反向评估链路
  §43   ADE/FDE 计算口径（以窗口为单位均值）
  §44   三种基线：CV、NN History、全局混合 GRU
  §45   预处理阶段健全性验证
  §46   聚类阶段健全性验证
  §47   模型训练阶段健全性验证
  §48   后处理聚类验证（固定簇半径外部验证）
"""

import json
import logging
import math
import os
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CFG
from chapter2_clustering import compute_sspd
from chapter3_model_training import (
    TrajectorySeq2Seq,
    TrajectoryWindowDataset,
    denormalize_increments,
    fit_cluster_scaler,
    normalize_features,
    predict_cv,
    select_hidden_units,
)

# 日志由入口（如 run_pipeline）统一 basicConfig
logger = logging.getLogger("ch4_evaluation")

_GLOBAL_SCALER_REQUIRED_KEYS = (
    "delta_x_m_mu",
    "delta_x_m_sigma",
    "delta_y_m_mu",
    "delta_y_m_sigma",
    "SOG_ms_max",
    "sin_COG_mu",
    "sin_COG_sigma",
    "cos_COG_mu",
    "cos_COG_sigma",
)


def _is_complete_global_scaler(params: Optional[dict]) -> bool:
    return isinstance(params, dict) and all(k in params for k in _GLOBAL_SCALER_REQUIRED_KEYS)


# ══════════════════════════════════════════════════════════════════════════════
#  §42  完整反向评估链路工具函数
# ══════════════════════════════════════════════════════════════════════════════

def _get_utm_transformer():
    """获取 UTM Zone 11N ↔ WGS84 的 pyproj Transformer（单例缓存）。"""
    from pyproj import Transformer
    # always_xy=True：输入/输出顺序均为 (LON, LAT)，不可颠倒
    return Transformer.from_crs("EPSG:32611", "EPSG:4326", always_xy=True)


_UTM_TO_WGS84_TRANSFORMER = None


def utm_to_wgs84_vectorized(
    x_m: np.ndarray, y_m: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量 UTM Zone 11N → WGS84（§42.3）。
    always_xy=True 时 transform(x, y) 输出顺序为 (LON, LAT)。
    本函数统一返回 (LAT, LON) 以便 Haversine 计算。
    """
    global _UTM_TO_WGS84_TRANSFORMER
    if _UTM_TO_WGS84_TRANSFORMER is None:
        _UTM_TO_WGS84_TRANSFORMER = _get_utm_transformer()
    lons, lats = _UTM_TO_WGS84_TRANSFORMER.transform(x_m, y_m)
    return lats, lons  # (LAT, LON)


def haversine_nm_vectorized(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """
    Haversine 地理距离，单位：海里（§42.4）。
    输入角度（度），内部转换为弧度。
    支持任意形状广播。
    """
    R = 6371000.0  # 地球平均半径（米）
    lat1r = np.deg2rad(lat1)
    lon1r = np.deg2rad(lon1)
    lat2r = np.deg2rad(lat2)
    lon2r = np.deg2rad(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    )
    dist_m = 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return dist_m / 1852.0  # 海里


def inverse_chain(
    pred_norm: np.ndarray,           # (N, L_out, 2) 归一化预测增量
    last_utm: np.ndarray,            # (N, 2) 历史序列最后一步 UTM 绝对坐标
    scaler_params: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    完整反向链路（§42.1–§42.4）：
      1. 反归一化增量 → UTM 米制增量（§42.1）
      2. 递推累加 → UTM 绝对坐标（§42.2）
      3. UTM → WGS84（§42.3）
      返回 (pred_lat, pred_lon, pred_x_utm, pred_y_utm)

    注意（§42.2）：递推累加必须以预测增量为基础，不可以真实坐标为基础。
    """
    N, L_out, _ = pred_norm.shape

    # §42.1 反归一化
    dx_pred, dy_pred = denormalize_increments(
        pred_norm[:, :, 0], pred_norm[:, :, 1], scaler_params
    )  # (N, L_out)

    # §42.2 递推累加 UTM 绝对坐标
    start_x = last_utm[:, 0:1]  # (N, 1)
    start_y = last_utm[:, 1:2]
    pred_x_utm = start_x + np.cumsum(dx_pred, axis=1)  # (N, L_out)
    pred_y_utm = start_y + np.cumsum(dy_pred, axis=1)

    # §42.3 UTM → WGS84（always_xy=True，输出 LON 在前，需交换为 LAT,LON）
    pred_lat, pred_lon = utm_to_wgs84_vectorized(
        pred_x_utm.ravel(), pred_y_utm.ravel()
    )
    pred_lat = pred_lat.reshape(N, L_out)
    pred_lon = pred_lon.reshape(N, L_out)

    return pred_lat, pred_lon, pred_x_utm, pred_y_utm


def compute_errors_from_utm(
    pred_x_utm: np.ndarray,   # (N, L_out)
    pred_y_utm: np.ndarray,
    true_x_utm: np.ndarray,   # (N, L_out)
    true_y_utm: np.ndarray,
) -> np.ndarray:
    """
    通过 UTM 坐标计算 Haversine 误差（海里），返回 (N, L_out)。
    先将 UTM 反投影为 WGS84，再计算 Haversine。
    """
    N, L_out = pred_x_utm.shape
    pred_lat, pred_lon = utm_to_wgs84_vectorized(
        pred_x_utm.ravel(), pred_y_utm.ravel()
    )
    true_lat, true_lon = utm_to_wgs84_vectorized(
        true_x_utm.ravel(), true_y_utm.ravel()
    )
    pred_lat = pred_lat.reshape(N, L_out)
    pred_lon = pred_lon.reshape(N, L_out)
    true_lat = true_lat.reshape(N, L_out)
    true_lon = true_lon.reshape(N, L_out)
    return haversine_nm_vectorized(pred_lat, pred_lon, true_lat, true_lon)


# ══════════════════════════════════════════════════════════════════════════════
#  §43  ADE/FDE 计算（以窗口为单位均值）
# ══════════════════════════════════════════════════════════════════════════════

def compute_ade_fde(
    errors: np.ndarray,  # (N_windows, L_out) 海里
    label: str = "",
) -> Tuple[float, float, float]:
    """
    §43.1 ADE：所有窗口所有预测步的均值（以窗口为单位，§43.3）。
    §43.2 FDE：所有窗口最后一步预测步的均值。

    返回 (ade, fde, nonfinite_ratio)。
    非有限值仍用 nanmean 聚合以产出指标，但同时输出非有限比例供上层判断。
    """
    flat = np.asarray(errors).ravel()
    n_tot = flat.size
    n_ok = int(np.isfinite(flat).sum())
    n_bad = n_tot - n_ok
    nonfinite_ratio = n_bad / max(n_tot, 1)

    if n_tot == 0:
        return float("nan"), float("nan"), 0.0
    if n_ok == 0:
        logger.warning(f"[ADE/FDE]{label} 误差全部非有限 (size={n_tot})")
        return float("nan"), float("nan"), 1.0
    if n_bad > 0:
        logger.warning(
            f"[ADE/FDE]{label} 误差含 {n_bad}/{n_tot} 个非有限值 "
            f"(比例={nonfinite_ratio:.6f})，使用 nanmean 聚合"
        )
    ade = float(np.nanmean(errors))
    fde = float(np.nanmean(errors[:, -1]))
    return ade, fde, nonfinite_ratio


# ══════════════════════════════════════════════════════════════════════════════
#  §41/§44.1  CV 基线推断
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_cv_baseline(
    test_df: pd.DataFrame,
    test_traj_ids: List[str],
    l_in: int = None,
    l_out: int = None,
) -> Tuple[float, float, np.ndarray]:
    """
    §44.1 恒速恒向（CV）基线评估。

    从每个测试窗口取历史序列最后一步 UTM 位移增量进行递推预测。
    因数据已 120 秒等间隔重采样，每步位移即对应 120 秒物理位移。

    返回
    ----
    cv_ade, cv_fde : float（海里）
    errors         : (N_windows, L_out) 每步 Haversine 误差
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    pred_x_list, pred_y_list = [], []
    true_x_list, true_y_list = [], []

    for tid in test_traj_ids:
        seg = test_df[test_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=["x_m", "y_m", "delta_x_m", "delta_y_m"]).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        dx_arr = seg["delta_x_m"].values.astype(np.float64)
        dy_arr = seg["delta_y_m"].values.astype(np.float64)

        n_windows = (T - L_in - L_out) + 1
        for i in range(n_windows):
            in_end = i + L_in
            out_end = in_end + L_out

            # 最后一步位移增量（CV 预测基础，§41.2）
            last_dx = dx_arr[in_end - 1]
            last_dy = dy_arr[in_end - 1]
            start_x = x_arr[in_end - 1]
            start_y = y_arr[in_end - 1]

            # CV 预测：递推 L_out 步
            pred_utm = predict_cv(last_dx, last_dy, start_x, start_y, L_out)
            pred_x_list.append(pred_utm[:, 0])
            pred_y_list.append(pred_utm[:, 1])

            # 真实坐标
            true_x_list.append(x_arr[in_end:out_end])
            true_y_list.append(y_arr[in_end:out_end])

    if not pred_x_list:
        logger.warning("[CV 基线] 无有效测试窗口！")
        return float("inf"), float("inf"), np.array([])

    pred_x = np.stack(pred_x_list, axis=0)  # (N, L_out)
    pred_y = np.stack(pred_y_list, axis=0)
    true_x = np.stack(true_x_list, axis=0)
    true_y = np.stack(true_y_list, axis=0)

    errors = compute_errors_from_utm(pred_x, pred_y, true_x, true_y)
    ade, fde, _ = compute_ade_fde(errors, label=" CV基线")
    logger.info(f"[CV 基线] ADE={ade:.4f} nm | FDE={fde:.4f} nm | N_windows={len(errors)}")
    return ade, fde, errors


# ══════════════════════════════════════════════════════════════════════════════
#  §44.2  最近邻历史轨迹基线（NN History）
# ══════════════════════════════════════════════════════════════════════════════

def build_training_prefix_database(
    train_df: pd.DataFrame,
    train_traj_ids: List[str],
    l_in: int,
    l_out: int,
) -> List[Dict]:
    """
    构建训练集轨迹前缀数据库，用于 NN History 查询（§44.2）。
    每条记录包含：轨迹 ID、前缀 UTM 序列、后续 L_out 步 UTM 绝对坐标。
    """
    database = []
    for tid in train_traj_ids:
        seg = train_df[train_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=["x_m", "y_m"]).reset_index(drop=True)
        T = len(seg)
        if T < l_in + l_out:
            continue
        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)

        n_windows = (T - l_in - l_out) + 1
        for i in range(n_windows):
            in_end = i + l_in
            out_end = in_end + l_out
            prefix_xy = np.stack([x_arr[i:in_end], y_arr[i:in_end]], axis=-1)   # (L_in, 2)
            future_xy = np.stack([x_arr[in_end:out_end], y_arr[in_end:out_end]], axis=-1)  # (L_out, 2)
            database.append({
                "traj_id": tid,
                "prefix_xy": prefix_xy,
                "future_xy": future_xy,
                "start_x": x_arr[in_end - 1],
                "start_y": y_arr[in_end - 1],
                "last_dx": x_arr[in_end - 1] - x_arr[in_end - 2] if in_end >= 2 else 0.0,
                "last_dy": y_arr[in_end - 1] - y_arr[in_end - 2] if in_end >= 2 else 0.0,
            })
    return database


def evaluate_nn_history_baseline(
    test_df: pd.DataFrame,
    test_traj_ids: List[str],
    train_database: List[Dict],
    l_in: int = None,
    l_out: int = None,
) -> Tuple[float, float, np.ndarray]:
    """
    §44.2 最近邻历史轨迹基线（NN History）。

    对每个测试窗口，计算到训练集所有前缀的 SSPD 距离，
    选择最近的历史轨迹后续段作为预测。
    若最近邻剩余长度不足 L_out，以 CV 方式补齐（§44.2）。
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    pred_x_list, pred_y_list = [], []
    true_x_list, true_y_list = [], []

    logger.info(f"[NN 基线] 训练集数据库大小: {len(train_database)} 个前缀")

    for tid in test_traj_ids:
        seg = test_df[test_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=["x_m", "y_m"]).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)

        n_windows = (T - L_in - L_out) + 1
        for i in range(n_windows):
            in_end = i + L_in
            out_end = in_end + L_out
            query_prefix = np.stack(
                [x_arr[i:in_end], y_arr[i:in_end]], axis=-1
            )  # (L_in, 2)

            # 寻找 SSPD 最近邻（§44.2 只使用前缀段）
            best_dist = float("inf")
            best_entry = None
            for entry in train_database:
                dist = compute_sspd(query_prefix, entry["prefix_xy"])
                if dist < best_dist:
                    best_dist = dist
                    best_entry = entry

            if best_entry is None:
                continue

            # 使用最近邻的后续段作为预测（§44.2）
            future_xy = best_entry["future_xy"]  # (L_out, 2) 或更短
            if len(future_xy) >= L_out:
                pred_fut = future_xy[:L_out]
            else:
                # CV 补充不足部分（§44.2）
                n_existing = len(future_xy)
                cv_ext = predict_cv(
                    best_entry["last_dx"], best_entry["last_dy"],
                    best_entry["future_xy"][-1, 0] if n_existing > 0 else best_entry["start_x"],
                    best_entry["future_xy"][-1, 1] if n_existing > 0 else best_entry["start_y"],
                    L_out - n_existing,
                )
                pred_fut = np.vstack([future_xy, cv_ext]) if n_existing > 0 else cv_ext

            pred_x_list.append(pred_fut[:, 0])
            pred_y_list.append(pred_fut[:, 1])
            true_x_list.append(x_arr[in_end:out_end])
            true_y_list.append(y_arr[in_end:out_end])

    if not pred_x_list:
        logger.warning("[NN 基线] 无有效测试窗口！")
        return float("inf"), float("inf"), np.array([])

    pred_x = np.stack(pred_x_list, axis=0)
    pred_y = np.stack(pred_y_list, axis=0)
    true_x = np.stack(true_x_list, axis=0)
    true_y = np.stack(true_y_list, axis=0)

    errors = compute_errors_from_utm(pred_x, pred_y, true_x, true_y)
    ade, fde, _ = compute_ade_fde(errors, label=" NN基线")
    logger.info(f"[NN 基线] ADE={ade:.4f} nm | FDE={fde:.4f} nm | N_windows={len(errors)}")
    return ade, fde, errors


# ══════════════════════════════════════════════════════════════════════════════
#  §44  分簇 GRU 专家模型推断
# ══════════════════════════════════════════════════════════════════════════════

def load_model(
    model_key: str,
    model_dir: Path,
    device: torch.device,
) -> Optional[TrajectorySeq2Seq]:
    """
    加载最优 checkpoint 的 GRU 模型（§40）。
    返回 eval 模式的模型；若文件不存在或为 fallback（无有效验证）则返回 None。
    """
    ckpt_path = model_dir / f"model_cluster_{model_key}_best.pt"
    if not ckpt_path.exists():
        logger.warning(f"  模型文件不存在: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device)

    if ckpt.get("fallback_no_finite_val", False):
        logger.warning(
            f"  拒绝加载 {model_key}：该模型无有效验证 ADE（fallback checkpoint），"
            f"推断将回退到粗簇通用模型或 CV"
        )
        return None

    d_h = ckpt.get("d_h", 128)
    model = TrajectorySeq2Seq(d_h=d_h).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(
        f"  加载 {model_key}（d_h={d_h}，"
        f"最优 val_ADE={ckpt.get('val_ade_tf0', 'N/A'):.4f} nm @ epoch {ckpt.get('epoch','?')}）"
    )
    return model


def _parse_cluster_id(raw_id: Any) -> Optional[int]:
    """兼容 0 / '0' / 'C0' 三种键格式，无法解析时返回 None。"""
    if isinstance(raw_id, (int, np.integer)):
        return int(raw_id)
    s = str(raw_id).strip()
    if s == "":
        return None
    if s[:1].lower() in ("c", "f"):
        s = s[1:]
    try:
        return int(s)
    except ValueError:
        return None


def _get_fine_map_for_coarse(
    fine_cluster_meta: Dict,
    coarse_id: int,
) -> Dict[str, Dict]:
    """统一读取指定粗簇下的细簇字典，兼容 nested 与 flat 两种元数据结构。"""
    for k in (str(coarse_id), coarse_id, f"C{coarse_id}"):
        v = fine_cluster_meta.get(k)
        if isinstance(v, dict):
            if all(isinstance(vv, dict) for vv in v.values()):
                return v

    # 兼容扁平格式：{"C2_F0": {...}, ...}
    out: Dict[str, Dict] = {}
    prefix = f"C{coarse_id}_F"
    for k, v in fine_cluster_meta.items():
        if not isinstance(v, dict):
            continue
        ks = str(k)
        if ks.startswith(prefix):
            fid = ks.split("_F", 1)[1]
            out[fid] = v
    return out


def _get_noise_threshold_for_coarse(
    coarse_assignment_meta: Dict,
    coarse_id: int,
) -> float:
    """读取粗簇噪声阈值，兼容按粗簇键与全局 noise_threshold_2sigma 两种格式。"""
    if not isinstance(coarse_assignment_meta, dict):
        return float("inf")

    for k in (str(coarse_id), coarse_id, f"C{coarse_id}"):
        v = coarse_assignment_meta.get(k)
        if isinstance(v, dict) and "noise_threshold" in v:
            try:
                return float(v["noise_threshold"])
            except (TypeError, ValueError):
                pass

    if "noise_threshold_2sigma" in coarse_assignment_meta:
        try:
            return float(coarse_assignment_meta["noise_threshold_2sigma"])
        except (TypeError, ValueError):
            pass
    return float("inf")


def _route_trajectory(
    prefix_xy: np.ndarray,                # (≤L_in, 2)
    coarse_cluster_meta: Dict,
    fine_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    model_dir: Path,
) -> Tuple[str, str]:
    """
    推断时路由：前缀 SSPD 分配到 (model_key, scaler_key)（§49.18）。
    [N10] 必须使用 L_in=10 步前缀；此函数接收已截取好的前缀。
    """
    # 粗簇分配
    best_coarse_id = -1
    best_coarse_dist = float("inf")
    for coarse_id_raw in coarse_cluster_meta:
        coarse_id = _parse_cluster_id(coarse_id_raw)
        if coarse_id is None:
            continue

        med_path = model_dir / f"medoid_prefix_C{coarse_id}.npy"
        if not med_path.exists():
            continue
        medoid = np.load(med_path)
        align_len = min(len(prefix_xy), len(medoid))
        if align_len < 2:
            continue
        dist = compute_sspd(prefix_xy[:align_len], medoid[:align_len])
        if dist < best_coarse_dist:
            best_coarse_dist = dist
            best_coarse_id = coarse_id

    if best_coarse_id < 0 or not np.isfinite(best_coarse_dist):
        return "cv_fallback", "cv_fallback"

    noise_threshold = _get_noise_threshold_for_coarse(
        coarse_assignment_meta, best_coarse_id
    )

    if best_coarse_dist > noise_threshold:
        return "cv_fallback", "cv_fallback"

    # 细粒度分配
    best_fine_id = -1
    best_fine_dist = float("inf")
    fine_map = _get_fine_map_for_coarse(fine_cluster_meta, best_coarse_id)
    for fine_id_raw, _fmeta in fine_map.items():
        fine_id = _parse_cluster_id(fine_id_raw)
        if fine_id is None:
            continue

        fp = model_dir / f"medoid_fine_C{best_coarse_id}_F{fine_id}_prefix.npy"
        if not fp.exists():
            continue
        fine_med = np.load(fp)
        align_len = min(len(prefix_xy), len(fine_med))
        if align_len < 2:
            continue
        dist = compute_sspd(prefix_xy[:align_len], fine_med[:align_len])
        if dist < best_fine_dist:
            best_fine_dist = dist
            best_fine_id = fine_id

    if best_fine_id < 0:
        key = f"C{best_coarse_id}_global"
        return key, key

    fine_meta = (
        fine_map.get(str(best_fine_id))
        or fine_map.get(best_fine_id)
        or fine_map.get(f"F{best_fine_id}")
        or {}
    )
    fine_n = len(fine_meta.get("traj_ids", []))
    if fine_n >= CFG.FINE_CLUSTER_MIN_SIZE:
        key = f"C{best_coarse_id}_F{best_fine_id}"
    else:
        key = f"C{best_coarse_id}_global"

    return key, key


def collect_routing_statistics(
    df: pd.DataFrame,
    traj_ids: List[str],
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    model_dir: Path,
    oracle_assignments: Optional[Dict[str, Dict[str, str]]] = None,
    l_in: Optional[int] = None,
    l_out: Optional[int] = None,
) -> Dict[str, Any]:
    """
    仅统计推断路由（不做前向），用于测试/验证集窗口级 model_key 分布与可选 oracle 对照。

    oracle_assignments: val_cluster_assignments.json 内容；对每条轨迹的 **首个** 滑动窗口
    （i=0，与 chapter2 步骤 15 Method B 一致）比较 model_key 是否与预计算一致。
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT
    route_counts: Counter = Counter()
    n_windows = 0
    oracle_n = 0
    oracle_match = 0

    for tid in traj_ids:
        seg = df[df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(
            subset=[
                "x_m", "y_m", "delta_x_m", "delta_y_m",
                "SOG_ms", "sin_COG", "cos_COG",
            ]
        ).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)

        n_w = (T - L_in - L_out) + 1
        for i in range(n_w):
            in_end = i + L_in
            prefix_xy = np.stack(
                [x_arr[i:in_end], y_arr[i:in_end]], axis=-1
            )
            model_key, _ = _route_trajectory(
                prefix_xy, coarse_cluster_meta, fine_cluster_meta,
                coarse_assignment_meta, model_dir,
            )
            route_counts[model_key] += 1
            n_windows += 1

            if oracle_assignments is not None and i == 0 and tid in oracle_assignments:
                expected = oracle_assignments[tid].get("model_key", "")
                oracle_n += 1
                if model_key == expected:
                    oracle_match += 1

    out: Dict[str, Any] = {
        "n_windows": n_windows,
        "route_counts": dict(sorted(route_counts.items(), key=lambda x: (-x[1], x[0]))),
        "cv_fallback_ratio": (
            float(route_counts.get("cv_fallback", 0)) / max(n_windows, 1)
        ),
    }
    if oracle_assignments is not None:
        out["oracle_first_window"] = {
            "n_compared": oracle_n,
            "n_match": oracle_match,
            "match_rate": float(oracle_match) / max(oracle_n, 1),
        }
    return out


def predict_single_window_gru(
    model: TrajectorySeq2Seq,
    x_window: np.ndarray,           # (L_in, 5) 归一化特征
    scaler_params: Dict[str, float],
    last_utm_xy: np.ndarray,        # (2,) 历史序列最后一步 UTM 坐标
    device: torch.device,
    l_out: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    单窗口 GRU 推断（TF=0，完全自回归）。

    返回
    ----
    pred_lat, pred_lon  : (L_out,) WGS84 坐标
    pred_x_utm, pred_y_utm : (L_out,) UTM 坐标
    """
    L_out = l_out or CFG.L_OUT
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(x_window).unsqueeze(0).to(device, dtype=torch.float32)  # (1, L_in, 5)
        s0 = x_t[:, -1, :2]  # [P1-E] 历史序列最后一步的归一化增量 (1, 2)
        pred = model(x_t, s0, target_seq=None, tf_ratio=0.0, l_out=L_out)
        pred_norm = pred.squeeze(0).cpu().numpy()  # (L_out, 2)

    pred_norm_3d = pred_norm[np.newaxis, ...]  # (1, L_out, 2)
    last_utm_3d = last_utm_xy[np.newaxis, :]   # (1, 2)

    pred_lat, pred_lon, pred_x, pred_y = inverse_chain(
        pred_norm_3d, last_utm_3d, scaler_params
    )
    return pred_lat[0], pred_lon[0], pred_x[0], pred_y[0]


def evaluate_expert_models(
    test_df: pd.DataFrame,
    test_traj_ids: List[str],
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    all_scalers: Dict[str, Dict],
    model_dir: Path,
    device: torch.device,
    l_in: int = None,
    l_out: int = None,
    routing_stats: Optional[Dict[str, Any]] = None,
    global_fallback_model: Optional[TrajectorySeq2Seq] = None,
    global_fallback_scaler: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, np.ndarray, Dict[str, List[float]], Optional[Tuple[float, float]]]:
    """
    步骤 18：分簇专家 GRU 模型测试集评估（§49.19）。

    推断路由优先级：
      细粒度专属模型 → 粗簇通用模型（退化） → CV 回退（噪声轨迹）

    同时统计各细粒度子簇的独立 ADE（§43.3）。

    routing_stats
        若传入非空 dict，将写入本函数内窗口级路由计数（由调用方预置 key）。
    global_fallback_model / global_fallback_scaler
        若同时提供：在原先走 CV 回退的窗口上改用全局 GRU，得到第二组 (ADE, FDE)
        并通过 routing_stats[\"expert_gru_global_fallback\"] 返回。

    返回
    ----
    gru_ade, gru_fde, errors, per_cluster_ade, optional (ade_gfb, fde_gfb)
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    model_cache: Dict[str, Optional[TrajectorySeq2Seq]] = {}

    use_gfb = (
        global_fallback_model is not None
        and global_fallback_scaler is not None
        and _is_complete_global_scaler(global_fallback_scaler)
    )

    pred_x_list, pred_y_list = [], []
    pred_x_gfb, pred_y_gfb = ([], []) if use_gfb else (None, None)
    true_x_list, true_y_list = [], []
    per_cluster_errors: Dict[str, List[float]] = {}
    n_gfb_used = 0

    for tid in test_traj_ids:
        seg = test_df[test_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(
            subset=[
                "x_m", "y_m", "delta_x_m", "delta_y_m",
                "SOG_ms", "sin_COG", "cos_COG",
            ]
        ).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        dx_arr = seg["delta_x_m"].values.astype(np.float64)
        dy_arr = seg["delta_y_m"].values.astype(np.float64)

        # ── 构造归一化特征（多次路由用同一归一化，避免重复计算）─────────────
        # 注：每条轨迹可能被路由到不同模型；此处先路由再归一化
        feat_cols_raw = {
            "delta_x_m": dx_arr,
            "delta_y_m": dy_arr,
            "SOG_ms": seg["SOG_ms"].values.astype(np.float64),
            "sin_COG": seg["sin_COG"].values.astype(np.float64),
            "cos_COG": seg["cos_COG"].values.astype(np.float64),
        }

        def _global_window_pred(i_local: int, in_end_local: int) -> Tuple[np.ndarray, np.ndarray]:
            assert global_fallback_model is not None and global_fallback_scaler is not None
            seg_norm_g = pd.DataFrame({
                "delta_x_m": feat_cols_raw["delta_x_m"][i_local:in_end_local],
                "delta_y_m": feat_cols_raw["delta_y_m"][i_local:in_end_local],
                "SOG_ms": feat_cols_raw["SOG_ms"][i_local:in_end_local],
                "sin_COG": feat_cols_raw["sin_COG"][i_local:in_end_local],
                "cos_COG": feat_cols_raw["cos_COG"][i_local:in_end_local],
            })
            seg_norm_g = normalize_features(seg_norm_g, global_fallback_scaler)
            x_w = seg_norm_g[[
                "delta_x_m_norm", "delta_y_m_norm",
                "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm",
            ]].values.astype(np.float32)
            last_utm_xy_g = np.array([x_arr[in_end_local - 1], y_arr[in_end_local - 1]])
            _, _, px, py = predict_single_window_gru(
                global_fallback_model, x_w, global_fallback_scaler,
                last_utm_xy_g, device, L_out,
            )
            return px, py

        n_windows = (T - L_in - L_out) + 1
        for i in range(n_windows):
            in_end = i + L_in
            out_end = in_end + L_out

            # [N10] 取前 L_in=10 步作为路由前缀
            prefix_xy = np.stack(
                [x_arr[i:in_end], y_arr[i:in_end]], axis=-1
            )  # (L_in, 2)

            # 推断路由
            model_key, scaler_key = _route_trajectory(
                prefix_xy, coarse_cluster_meta, fine_cluster_meta,
                coarse_assignment_meta, model_dir
            )

            # 真实坐标
            true_x_win = x_arr[in_end:out_end]
            true_y_win = y_arr[in_end:out_end]

            if model_key == "cv_fallback":
                last_dx = dx_arr[in_end - 1]
                last_dy = dy_arr[in_end - 1]
                cv_pred = predict_cv(
                    last_dx, last_dy, x_arr[in_end - 1], y_arr[in_end - 1], L_out
                )
                pred_x_list.append(cv_pred[:, 0])
                pred_y_list.append(cv_pred[:, 1])
                if use_gfb:
                    n_gfb_used += 1
                    gx, gy = _global_window_pred(i, in_end)
                    pred_x_gfb.append(gx)
                    pred_y_gfb.append(gy)
            else:
                if model_key not in model_cache:
                    model_cache[model_key] = load_model(model_key, model_dir, device)

                mdl = model_cache[model_key]
                scaler_p = all_scalers.get(scaler_key)

                if mdl is None or scaler_p is None:
                    last_dx = dx_arr[in_end - 1]
                    last_dy = dy_arr[in_end - 1]
                    cv_pred = predict_cv(
                        last_dx, last_dy, x_arr[in_end - 1], y_arr[in_end - 1], L_out
                    )
                    pred_x_list.append(cv_pred[:, 0])
                    pred_y_list.append(cv_pred[:, 1])
                    if use_gfb:
                        n_gfb_used += 1
                        gx, gy = _global_window_pred(i, in_end)
                        pred_x_gfb.append(gx)
                        pred_y_gfb.append(gy)
                else:
                    seg_norm = pd.DataFrame({
                        "delta_x_m": feat_cols_raw["delta_x_m"][i:in_end],
                        "delta_y_m": feat_cols_raw["delta_y_m"][i:in_end],
                        "SOG_ms": feat_cols_raw["SOG_ms"][i:in_end],
                        "sin_COG": feat_cols_raw["sin_COG"][i:in_end],
                        "cos_COG": feat_cols_raw["cos_COG"][i:in_end],
                    })
                    seg_norm = normalize_features(seg_norm, scaler_p)
                    x_window = seg_norm[[
                        "delta_x_m_norm", "delta_y_m_norm",
                        "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm",
                    ]].values.astype(np.float32)

                    last_utm_xy = np.array([x_arr[in_end - 1], y_arr[in_end - 1]])
                    _, _, pred_x_w, pred_y_w = predict_single_window_gru(
                        mdl, x_window, scaler_p, last_utm_xy, device, L_out
                    )
                    pred_x_list.append(pred_x_w)
                    pred_y_list.append(pred_y_w)
                    if use_gfb:
                        pred_x_gfb.append(pred_x_w)
                        pred_y_gfb.append(pred_y_w)

                    err_w = compute_errors_from_utm(
                        pred_x_w[np.newaxis], pred_y_w[np.newaxis],
                        true_x_win[np.newaxis], true_y_win[np.newaxis],
                    )
                    per_cluster_errors.setdefault(model_key, []).append(
                        float(np.mean(err_w))
                    )

            true_x_list.append(true_x_win)
            true_y_list.append(true_y_win)

    if not pred_x_list:
        logger.warning("[专家模型] 无有效测试窗口！")
        return float("inf"), float("inf"), np.array([]), {}, None

    pred_x = np.stack(pred_x_list, axis=0)
    pred_y = np.stack(pred_y_list, axis=0)
    true_x = np.stack(true_x_list, axis=0)
    true_y = np.stack(true_y_list, axis=0)

    errors = compute_errors_from_utm(pred_x, pred_y, true_x, true_y)
    ade, fde, overall_nonfinite = compute_ade_fde(errors, label=" 专家模型")

    ade_gfb_pair: Optional[Tuple[float, float]] = None
    if use_gfb and pred_x_gfb is not None and pred_y_gfb is not None:
        pred_xg = np.stack(pred_x_gfb, axis=0)
        pred_yg = np.stack(pred_y_gfb, axis=0)
        err_g = compute_errors_from_utm(pred_xg, pred_yg, true_x, true_y)
        ade_g, fde_g, _nf = compute_ade_fde(err_g, label=" 专家+全局回退")
        ade_gfb_pair = (ade_g, fde_g)
        logger.info(
            f"[专家模型·全局回退] ADE={ade_g:.4f} nm | FDE={fde_g:.4f} nm "
            f"| 以全局 GRU 替代原 CV 回退的窗口数={n_gfb_used}"
        )

    if routing_stats is not None:
        routing_stats["n_windows_evaluated"] = int(len(pred_x_list))
        routing_stats["global_gru_substituted_windows"] = int(n_gfb_used)
        if ade_gfb_pair is not None:
            routing_stats["expert_gru_global_fallback"] = {
                "ade": float(ade_gfb_pair[0]),
                "fde": float(ade_gfb_pair[1]),
            }

    per_cluster_ade = {}
    per_cluster_nonfinite = {}
    for k, v in per_cluster_errors.items():
        arr = np.array(v)
        n_finite = int(np.isfinite(arr).sum())
        n_total = len(arr)
        per_cluster_ade[k] = float(np.nanmean(arr)) if n_finite > 0 else float("nan")
        ratio = (n_total - n_finite) / max(n_total, 1)
        per_cluster_nonfinite[k] = ratio
        if ratio > 0.01:
            logger.warning(
                f"  {k}: 非有限误差比例={ratio:.4f} ({n_total - n_finite}/{n_total})"
            )

    logger.info(f"[专家模型] ADE={ade:.4f} nm | FDE={fde:.4f} nm | N_windows={len(errors)}")
    logger.info(f"[专家模型] 总体非有限比例={overall_nonfinite:.6f}")
    for k, v in sorted(per_cluster_ade.items()):
        nf = per_cluster_nonfinite.get(k, 0.0)
        suffix = f" [!非有限={nf:.2%}]" if nf > 0 else ""
        logger.info(f"  {k}: ADE={v:.4f} nm{suffix}")

    return ade, fde, errors, per_cluster_ade, ade_gfb_pair


def evaluate_global_gru_baseline(
    test_df: pd.DataFrame,
    test_traj_ids: List[str],
    global_scaler: Dict[str, float],
    model_dir: Path,
    device: torch.device,
    l_in: int = None,
    l_out: int = None,
) -> Tuple[float, float]:
    """
    §44.3 全局混合 GRU 基线评估。
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    model = load_model("global_baseline", model_dir, device)
    if model is None:
        logger.warning("[全局基线] 模型文件未找到，跳过评估")
        return float("inf"), float("inf")

    pred_x_list, pred_y_list = [], []
    true_x_list, true_y_list = [], []

    for tid in test_traj_ids:
        seg = test_df[test_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=["x_m", "y_m"]).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        seg_norm = normalize_features(
            seg[["delta_x_m", "delta_y_m", "SOG_ms", "sin_COG", "cos_COG"]].copy(),
            global_scaler
        )
        feat = seg_norm[[
            "delta_x_m_norm", "delta_y_m_norm",
            "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm"
        ]].values.astype(np.float32)

        n_windows = (T - L_in - L_out) + 1
        for i in range(n_windows):
            in_end = i + L_in
            out_end = in_end + L_out
            x_window = feat[i:in_end]  # (L_in, 5)
            last_utm_xy = np.array([x_arr[in_end - 1], y_arr[in_end - 1]])
            _, _, pred_x_w, pred_y_w = predict_single_window_gru(
                model, x_window, global_scaler, last_utm_xy, device, L_out
            )
            pred_x_list.append(pred_x_w)
            pred_y_list.append(pred_y_w)
            true_x_list.append(x_arr[in_end:out_end])
            true_y_list.append(y_arr[in_end:out_end])

    if not pred_x_list:
        return float("inf"), float("inf")

    errors = compute_errors_from_utm(
        np.stack(pred_x_list), np.stack(pred_y_list),
        np.stack(true_x_list), np.stack(true_y_list),
    )
    ade, fde, _ = compute_ade_fde(errors, label=" 全局基线")
    logger.info(f"[全局基线] ADE={ade:.4f} nm | FDE={fde:.4f} nm")
    return ade, fde


# ══════════════════════════════════════════════════════════════════════════════
#  §45  预处理阶段健全性验证
# ══════════════════════════════════════════════════════════════════════════════

def validate_preprocessing_sanity(df: pd.DataFrame) -> Dict[str, any]:
    """
    §45.1–§45.6 预处理健全性验证。
    df: 经过完整预处理的数据帧（含 interp_flag、sin_COG、cos_COG、traj_id 等）。
    """
    results = {}

    # §45.1 插值比例
    if "interp_flag" in df.columns:
        interp_ratio = float(df["interp_flag"].mean())
        results["interp_ratio"] = interp_ratio
        status = "优良" if interp_ratio < 0.1 else ("可接受" if interp_ratio < 0.3 else "超限！")
        logger.info(f"[§45.1] 插值比例 = {interp_ratio:.4f} ({status})")
        if interp_ratio >= 0.3:
            logger.warning("  插值比例 ≥ 30%，建议将重采样步长从 120s 提升至 180s 或 240s")
    else:
        logger.warning("[§45.1] 数据帧中缺少 interp_flag 列！")
        results["interp_ratio"] = None

    # §45.2 sin²+cos² 归一化误差（仅在插值点上计算）
    if all(c in df.columns for c in ["interp_flag", "sin_COG", "cos_COG"]):
        interp_mask = df["interp_flag"] == 1
        n_interp = interp_mask.sum()
        if n_interp > 0:
            sin_c = df.loc[interp_mask, "sin_COG"].values
            cos_c = df.loc[interp_mask, "cos_COG"].values
            unit_err = float(np.mean(np.abs(sin_c ** 2 + cos_c ** 2 - 1.0)))
            results["unit_circle_error"] = unit_err
            status = "通过" if unit_err < 1e-4 else "失败！"
            logger.info(f"[§45.2] 单位圆误差 = {unit_err:.2e} ({status})")
            if unit_err >= 1e-4:
                logger.error("  单位圆归一化误差过大，请检查重归一化代码！")
        else:
            logger.info("[§45.2] 无插值点，跳过单位圆误差检查")
            results["unit_circle_error"] = 0.0
    else:
        results["unit_circle_error"] = None

    # §45.3 静止剔除率（需要对比剔除前的总点数，此处使用代理指标）
    # 注：实际剔除率需要在预处理函数中统计，此处仅检查 SOG 分布
    if "SOG_ms" in df.columns:
        sog_vals = df["SOG_ms"].dropna()
        static_ratio_proxy = float((sog_vals < 0.5).mean())
        results["static_ratio_proxy"] = static_ratio_proxy
        logger.info(f"[§45.3] 残留静止点（SOG<0.5m/s）比例 = {static_ratio_proxy:.4f}")
        if static_ratio_proxy > 0.1:
            logger.warning("  残留静止点比例偏高，检查停泊检测参数")

    # §45.4 MMSI 碰撞比例
    if "mmsi_collision" in df.columns:
        collision_ratio = float(df["mmsi_collision"].mean())
        results["collision_ratio"] = collision_ratio
        status = "通过" if collision_ratio < 0.05 else "超限！"
        logger.info(f"[§45.4] MMSI 碰撞比例 = {collision_ratio:.4f} ({status})")
        if collision_ratio >= 0.05:
            logger.warning("  碰撞比例 ≥ 5%，检查地理边界过滤范围是否过宽")

    # §45.5 interp_flag 格式
    if "interp_flag" in df.columns:
        unique_vals = set(df["interp_flag"].dropna().unique())
        has_nan = df["interp_flag"].isna().any()
        valid_format = unique_vals.issubset({0, 1}) and not has_nan
        results["interp_flag_format_ok"] = valid_format
        status = "通过" if valid_format else "失败！"
        logger.info(f"[§45.5] interp_flag 格式检查 = {status}（唯一值: {unique_vals}，含NaN: {has_nan}）")
        if not valid_format:
            logger.error("  interp_flag 含 NaN，检查 dropna 与 interp_flag 赋值的执行顺序！")

    # §45.6 sub_seg 点数
    if "traj_id" in df.columns:
        seg_counts = df.groupby("traj_id").size()
        min_pts = int(seg_counts.min())
        min_required = CFG.MIN_SUBSEG_POINTS
        n_short = int((seg_counts < min_required).sum())
        results["min_seg_points"] = min_pts
        results["n_short_segs"] = n_short
        logger.info(f"[§45.6] 最短轨迹段 = {min_pts} pts | 少于 {min_required}pts 的段 = {n_short}")
        if n_short > 0:
            short_ids = seg_counts[seg_counts < min_required].index.tolist()
            logger.warning(f"  存在少于 {min_required} 点的子段: {short_ids[:5]}{'...' if len(short_ids)>5 else ''}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  §46  聚类阶段健全性验证
# ══════════════════════════════════════════════════════════════════════════════

def validate_clustering_sanity(
    coarse_labels: np.ndarray,
    fine_labels_per_cluster: Dict[int, np.ndarray],
    coarse_cluster_meta: Dict,
    fine_cluster_meta: Dict,
    model_dir: Path,
) -> Dict[str, any]:
    """
    §46.1–§46.4 聚类健全性验证。
    """
    results = {}

    # §46.1 粗聚类噪声比例
    n_total = len(coarse_labels)
    n_noise = int((coarse_labels == -1).sum())
    noise_ratio = n_noise / max(n_total, 1)
    results["coarse_noise_ratio"] = noise_ratio
    coarse_noise_ok = CFG.HDBSCAN_NOISE_MIN <= noise_ratio <= CFG.HDBSCAN_NOISE_MAX
    status = "通过" if coarse_noise_ok else "超限！"
    logger.info(f"[§46.1] 粗聚类噪声比例 = {noise_ratio:.4f} ({status})")
    if noise_ratio < CFG.HDBSCAN_NOISE_MIN:
        logger.warning(f"  粗聚类噪声比例 < {CFG.HDBSCAN_NOISE_MIN}，min_cluster_size 可能过小")
    elif noise_ratio > CFG.HDBSCAN_NOISE_MAX:
        logger.warning(f"  粗聚类噪声比例 > {CFG.HDBSCAN_NOISE_MAX}，min_cluster_size 可能过大，需重新参数搜索")

    # §46.2 细聚类噪声比例和子簇数量
    fine_noise_ratios = {}
    fine_cluster_counts = {}
    for coarse_id, fine_labels in fine_labels_per_cluster.items():
        n_fine_total = len(fine_labels)
        n_fine_noise = int((fine_labels == -1).sum())
        fine_noise_ratio = n_fine_noise / max(n_fine_total, 1)
        fine_noise_ratios[coarse_id] = fine_noise_ratio
        n_fine_clusters = len(set(fine_labels)) - (1 if -1 in fine_labels else 0)
        fine_cluster_counts[coarse_id] = n_fine_clusters

        noise_ok = CFG.FINE_NOISE_MIN <= fine_noise_ratio <= CFG.FINE_NOISE_MAX
        count_ok = CFG.FINE_N_SUBCLUSTERS_MIN <= n_fine_clusters <= CFG.FINE_N_SUBCLUSTERS_MAX
        logger.info(
            f"[§46.2] C{coarse_id} 细聚类噪声={fine_noise_ratio:.4f}"
            f"({'通过' if noise_ok else '超限!'}) | "
            f"子簇数={n_fine_clusters}({'通过' if count_ok else '超限!'})"
        )

    total_fine_clusters = sum(fine_cluster_counts.values())
    results["total_fine_clusters"] = total_fine_clusters
    global_fine_min = CFG.HDBSCAN_N_COARSE_MIN * CFG.FINE_N_SUBCLUSTERS_MIN
    global_fine_max = CFG.HDBSCAN_N_COARSE_MAX * CFG.FINE_N_SUBCLUSTERS_MAX
    fine_total_ok = global_fine_min <= total_fine_clusters <= global_fine_max
    logger.info(
        f"[§46.2] 全局细粒度子簇总数 = {total_fine_clusters}"
        f"（目标 {global_fine_min}–{global_fine_max}，"
        f"{'通过' if fine_total_ok else '超限！'}）"
    )

    # §46.4 [N11] traj_order 文件完整性
    for coarse_id, meta in coarse_cluster_meta.items():
        traj_order_path = model_dir / f"traj_order_C{coarse_id}.json"
        if not traj_order_path.exists():
            logger.error(f"[§46.4-N11] traj_order_C{coarse_id}.json 缺失！")
            results[f"traj_order_C{coarse_id}_ok"] = False
            continue
        with open(traj_order_path) as f:
            order_ids = set(json.load(f))
        meta_ids = set(meta.get("traj_ids", []))
        match = order_ids == meta_ids
        results[f"traj_order_C{coarse_id}_ok"] = match
        logger.info(
            f"[§46.4-N11] C{coarse_id} traj_order 一致性: {'通过' if match else '失败！'}"
        )
        if not match:
            diff = order_ids.symmetric_difference(meta_ids)
            logger.error(f"  差异 traj_ids（前5）: {list(diff)[:5]}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  §47  模型训练阶段健全性验证
# ══════════════════════════════════════════════════════════════════════════════

def validate_training_sanity(
    training_results: Dict,
    cv_ade: float,
    gru_ade: float,
    model_dir: Path,
    global_gru_ade: Optional[float] = None,
) -> Dict[str, any]:
    """
    §47.1–§47.3 模型训练阶段健全性验证。

    §47.3 拆分为两项：
      - 全局混合 GRU / CV：验证单模型反传与评估链路是否正常；
      - 分簇专家 GRU / CV：验证 MoE 路由与专家集成是否优于 CV。
    """
    results: Dict[str, Any] = {}
    expert_pass = False
    global_pass = False

    # §47.3a 分簇专家 GRU / CV（与历史字段 gru_cv_ratio 兼容）
    if not math.isfinite(gru_ade) or not math.isfinite(cv_ade):
        results["expert_gru_cv_ratio"] = float("nan")
        results["gru_cv_ratio"] = float("nan")
        logger.warning("[§47.3a] 专家 GRU 或 CV ADE 非有限，跳过分簇专家/CV 比验收")
    else:
        ratio_e = gru_ade / max(cv_ade, 1e-9)
        results["expert_gru_cv_ratio"] = ratio_e
        results["gru_cv_ratio"] = ratio_e
        expert_pass = ratio_e < 1.0
        logger.info(
            f"[§47.3a] 分簇专家 GRU ADE / CV ADE = {ratio_e:.4f} "
            f"({'通过' if expert_pass else '未通过（优先排查聚类与推断路由）'})"
        )
        if not expert_pass:
            logger.error(
                "  分簇专家混合未超越 CV。若全局混合 GRU 已优于 CV，则问题多在：\n"
                "  1. 滑动窗口路由与训练簇标签不一致\n"
                "  2. 细簇样本过少或专家欠拟合\n"
                "  3. cv_fallback / 模型缺失降级比例过高\n"
                "  若全局 GRU 亦未优于 CV，再排查归一化、UTM 增量与反投影链路。"
            )
        elif ratio_e < 0.7:
            logger.info("  [优秀] 分簇专家 GRU/CV < 0.7")

    # §47.3b 全局混合 GRU / CV
    if global_gru_ade is not None and math.isfinite(global_gru_ade) and math.isfinite(cv_ade):
        ratio_g = global_gru_ade / max(cv_ade, 1e-9)
        results["global_gru_cv_ratio"] = ratio_g
        global_pass = ratio_g < 1.0
        logger.info(
            f"[§47.3b] 全局混合 GRU ADE / CV ADE = {ratio_g:.4f} "
            f"({'通过' if global_pass else '失败！需全面排查 GRU 数据链路'})"
        )
        if global_pass and ratio_g < 0.7:
            logger.info("  [优秀] 全局 GRU/CV < 0.7")
    else:
        results["global_gru_cv_ratio"] = float("nan")
        logger.info("[§47.3b] 未提供有效全局 GRU ADE，跳过全局/CV 比验收")

    if global_gru_ade is not None and math.isfinite(global_gru_ade) and math.isfinite(cv_ade):
        results["performance_ok"] = global_pass
    else:
        results["performance_ok"] = expert_pass

    # §47.1 训练曲线单调性检查
    for model_key, result in training_results.items():
        log_path = model_dir / f"training_log_{model_key}.json"
        if not log_path.exists():
            continue
        with open(log_path) as f:
            log = json.load(f)
        if len(log) < 10:
            continue

        val_ades = [entry.get("val_ade_tf0", float("inf")) for entry in log]
        n_ep = len(val_ades)

        # 取后 20% 和中间 30%-60% 区段比较
        late_start = max(int(n_ep * 0.8), 1)
        mid_start = max(int(n_ep * 0.3), 0)
        mid_end = max(int(n_ep * 0.6), mid_start + 1)

        late_vals = val_ades[late_start:]
        mid_vals = val_ades[mid_start:mid_end]

        if not late_vals or not mid_vals:
            continue

        late_mean = float(np.mean(late_vals))
        mid_mean = float(np.mean(mid_vals))

        if not np.isfinite(late_mean) or not np.isfinite(mid_mean):
            logger.warning(
                f"[§47.1] {model_key}: 无效验证（late={late_mean}, mid={mid_mean}，"
                f"含非有限值，无法判定训练曲线质量）"
            )
        elif late_mean > mid_mean:
            logger.warning(
                f"[§47.1] {model_key}: 后期 ADE ({late_mean:.4f}) "
                f"> 中期 ADE ({mid_mean:.4f})，可能存在过拟合"
            )
        else:
            logger.info(
                f"[§47.1] {model_key}: 训练曲线正常（late={late_mean:.4f} ≤ mid={mid_mean:.4f}）"
            )

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  §48  后处理聚类验证（固定簇半径外部验证）
# ══════════════════════════════════════════════════════════════════════════════

def compute_point_to_trajectory_dist(
    point: np.ndarray, traj: np.ndarray
) -> float:
    """计算点到轨迹的最短距离（用于 §48.1 的簇验证）。"""
    if len(traj) == 0:
        return float("inf")
    if len(traj) == 1:
        return float(np.linalg.norm(point - traj[0]))
    min_dist = float("inf")
    for i in range(len(traj) - 1):
        a = traj[i].astype(float)
        b = traj[i + 1].astype(float)
        ab = b - a
        denom = np.dot(ab, ab)
        if denom < 1e-12:
            dist = float(np.linalg.norm(point.astype(float) - a))
        else:
            t = np.clip(np.dot(point.astype(float) - a, ab) / denom, 0.0, 1.0)
            proj = a + t * ab
            dist = float(np.linalg.norm(point.astype(float) - proj))
        if dist < min_dist:
            min_dist = dist
    return min_dist


def validate_prediction_cluster(
    pred_x_utm: np.ndarray,   # (L_out,) 预测 UTM 坐标
    pred_y_utm: np.ndarray,
    medoid_x_utm: np.ndarray, # (T_medoid,) medoid 完整序列 UTM 坐标
    medoid_y_utm: np.ndarray,
    cluster_radius: float,    # 训练时确定的簇半径（米）
) -> Dict[str, any]:
    """
    §48.1 固定簇半径外部验证。

    对每个预测时步计算到 medoid 完整序列的点到轨迹距离，
    统计不超过簇半径的比例 r_valid（§48.2）。
    """
    L_out = len(pred_x_utm)
    medoid_xy = np.stack([medoid_x_utm, medoid_y_utm], axis=-1)  # (T_med, 2)

    valid_count = 0
    step_dists = []
    for k in range(L_out):
        pt = np.array([pred_x_utm[k], pred_y_utm[k]])
        dist = compute_point_to_trajectory_dist(pt, medoid_xy)
        step_dists.append(dist)
        if dist <= cluster_radius:
            valid_count += 1

    r_valid = valid_count / max(L_out, 1)

    # §48.2 置信度判断
    if r_valid >= 0.8:
        confidence = "high"
        action = "正常输出"
    elif r_valid >= 0.5:
        confidence = "medium"
        action = "输出但附加警告标记"
    else:
        confidence = "low"
        action = "建议调用 CV 回退，记录异常事件"

    return {
        "r_valid": r_valid,
        "confidence": confidence,
        "action": action,
        "step_dists_m": step_dists,
        "cluster_radius_m": cluster_radius,
    }


def run_postprocessing_cluster_validation(
    test_df: pd.DataFrame,
    test_traj_ids: List[str],
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    all_scalers: Dict[str, Dict],
    model_dir: Path,
    device: torch.device,
    l_in: int = None,
    l_out: int = None,
    sample_n: int = 200,  # 随机抽样测试窗口数（计算量大，不全量评估）
) -> Dict[str, any]:
    """
    步骤 19（§48）：后处理聚类验证。

    统计不同置信度档次的比例，用于论文展示。
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    confidence_counts = {"high": 0, "medium": 0, "low": 0, "no_medoid": 0}
    r_valid_list = []
    n_evaluated = 0

    # 加载 medoid 和簇半径
    cluster_info: Dict[str, Dict] = {}
    for coarse_id, fine_clusters in fine_cluster_meta.items():
        for fine_id, fmeta in fine_clusters.items():
            key = f"C{coarse_id}_F{fine_id}"
            medoid_path = model_dir / f"medoid_full_{key}.npy"
            meta_path = model_dir / f"fine_cluster_meta_{key}.json"
            if not medoid_path.exists():
                continue
            medoid_full = np.load(medoid_path)  # (T, 2)
            radius = fmeta.get("cluster_radius_m", float("inf"))
            cluster_info[key] = {
                "medoid_xy": medoid_full,
                "radius": radius,
            }

    # 随机抽样测试窗口
    all_windows = []
    for tid in test_traj_ids:
        seg = test_df[test_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=["x_m", "y_m"]).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue
        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        n_windows = (T - L_in - L_out) + 1
        for i in range(n_windows):
            all_windows.append((tid, i, x_arr, y_arr, seg))

    if len(all_windows) > sample_n:
        import random as rnd
        sampled_windows = rnd.sample(all_windows, sample_n)
    else:
        sampled_windows = all_windows

    model_cache: Dict[str, Optional[TrajectorySeq2Seq]] = {}

    for (tid, i, x_arr, y_arr, seg) in sampled_windows:
        in_end = i + L_in
        out_end = in_end + L_out

        prefix_xy = np.stack([x_arr[i:in_end], y_arr[i:in_end]], axis=-1)
        model_key, scaler_key = _route_trajectory(
            prefix_xy, coarse_cluster_meta, fine_cluster_meta,
            coarse_assignment_meta, model_dir
        )

        if model_key == "cv_fallback" or model_key not in cluster_info:
            confidence_counts["no_medoid"] += 1
            continue

        # 加载模型
        if model_key not in model_cache:
            model_cache[model_key] = load_model(model_key, model_dir, device)
        mdl = model_cache[model_key]
        scaler_p = all_scalers.get(scaler_key)
        if mdl is None or scaler_p is None:
            confidence_counts["no_medoid"] += 1
            continue

        # GRU 预测
        seg_norm = normalize_features(
            seg[["delta_x_m", "delta_y_m", "SOG_ms", "sin_COG", "cos_COG"]].iloc[i:in_end].copy(),
            scaler_p
        )
        x_window = seg_norm[[
            "delta_x_m_norm", "delta_y_m_norm",
            "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm"
        ]].values.astype(np.float32)
        last_utm_xy = np.array([x_arr[in_end - 1], y_arr[in_end - 1]])
        _, _, pred_x_w, pred_y_w = predict_single_window_gru(
            mdl, x_window, scaler_p, last_utm_xy, device, L_out
        )

        # 簇验证
        cinfo = cluster_info[model_key]
        medoid_xy = cinfo["medoid_xy"]
        radius = cinfo["radius"]
        val_result = validate_prediction_cluster(
            pred_x_w, pred_y_w,
            medoid_xy[:, 0], medoid_xy[:, 1],
            radius
        )
        confidence_counts[val_result["confidence"]] += 1
        r_valid_list.append(val_result["r_valid"])
        n_evaluated += 1

    # 汇总
    summary = {
        "n_evaluated": n_evaluated,
        "confidence_counts": confidence_counts,
        "mean_r_valid": float(np.mean(r_valid_list)) if r_valid_list else None,
        "high_confidence_ratio": (
            confidence_counts["high"] / max(n_evaluated, 1)
        ),
        "low_confidence_ratio": (
            confidence_counts["low"] / max(n_evaluated, 1)
        ),
    }
    logger.info(
        f"[§48] 后处理聚类验证 | N={n_evaluated} | "
        f"高置信={summary['high_confidence_ratio']:.2%} | "
        f"低置信={summary['low_confidence_ratio']:.2%} | "
        f"mean r_valid={summary['mean_r_valid']}"
    )
    return summary


# ══════════════════════════════════════════════════════════════════════════════
#  顶层入口：步骤 18 + 19
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessed_full_df: pd.DataFrame,        # 用于 §45 健全性验证
    coarse_labels: np.ndarray,                  # 用于 §46
    fine_labels_per_cluster: Dict[int, np.ndarray],
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    all_scalers: Dict[str, Dict],
    training_results: Dict,
    model_dir: Path,
    output_dir: Path,
    run_postprocessing: bool = True,
    run_nn_history_baseline: Optional[bool] = None,
) -> Dict:
    """
    第四章完整评估流程入口。

    执行：
      §45  预处理健全性验证
      §46  聚类健全性验证
      §47  训练健全性验证（需要先完成测试集评估才能获得 GRU ADE）
      §44  三种基线 + 专家模型测试集评估
      §48  后处理聚类验证（可选）

    run_nn_history_baseline
        None 时使用 CFG.RUN_NN_HISTORY_BASELINE；False 时跳过 §44.2（全库最近邻，大数据极慢）。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    if run_nn_history_baseline is None:
        run_nn_history_baseline = bool(
            getattr(CFG, "RUN_NN_HISTORY_BASELINE", True)
        )

    logger.info("\n" + "═" * 60)
    logger.info("[第四章] 评估与验证流程开始")
    logger.info("═" * 60)

    eval_results: Dict = {}

    # ── §45 预处理健全性验证 ─────────────────────────────────────────────
    logger.info("\n[§45] 预处理阶段健全性验证")
    preproc_sanity = validate_preprocessing_sanity(preprocessed_full_df)
    eval_results["preprocessing_sanity"] = preproc_sanity

    # ── §46 聚类健全性验证 ───────────────────────────────────────────────
    logger.info("\n[§46] 聚类阶段健全性验证")
    cluster_sanity = validate_clustering_sanity(
        coarse_labels=coarse_labels,
        fine_labels_per_cluster=fine_labels_per_cluster,
        coarse_cluster_meta=coarse_cluster_meta,
        fine_cluster_meta=fine_cluster_meta,
        model_dir=model_dir,
    )
    eval_results["clustering_sanity"] = cluster_sanity

    # ── §44 三种基线 ──────────────────────────────────────────────────────
    logger.info("\n[§44.1] CV 基线评估")
    test_traj_ids = list(test_df["traj_id"].unique()) if "traj_id" in test_df.columns else []
    cv_ade, cv_fde, cv_errors = evaluate_cv_baseline(
        test_df, test_traj_ids
    )
    eval_results["cv_baseline"] = {"ade": cv_ade, "fde": cv_fde}

    # §44.2 NN History 基线（计算量大，视数据集规模决定是否执行）
    if run_nn_history_baseline:
        logger.info("\n[§44.2] NN History 基线评估（构建训练集前缀数据库）")
        train_traj_ids = (
            list(train_df["traj_id"].unique()) if "traj_id" in train_df.columns else []
        )
        train_database = build_training_prefix_database(
            train_df, train_traj_ids, CFG.L_IN, CFG.L_OUT
        )
        nn_ade, nn_fde, nn_errors = evaluate_nn_history_baseline(
            test_df, test_traj_ids, train_database
        )
        eval_results["nn_history_baseline"] = {"ade": nn_ade, "fde": nn_fde}
    else:
        logger.info(
            "\n[§44.2] NN History 基线 — 已跳过（"
            "config.RUN_NN_HISTORY_BASELINE=False 或命令行 --skip-nn-baseline）"
        )
        nn_ade, nn_fde = None, None
        eval_results["nn_history_baseline"] = {
            "ade": None,
            "fde": None,
            "skipped": True,
        }

    # §44.3 全局混合 GRU 基线
    logger.info("\n[§44.3] 全局混合 GRU 基线评估")
    global_scaler_path = model_dir / "scaler_global_baseline.json"
    global_scaler = None
    if global_scaler_path.exists():
        with open(global_scaler_path) as f:
            global_scaler = json.load(f)
    if not _is_complete_global_scaler(global_scaler):
        logger.warning(
            "[全局基线] scaler_global_baseline.json 缺失或字段不完整，跳过全局混合 GRU 评估"
        )
        global_ade, global_fde = float("nan"), float("nan")
        eval_results["global_gru_baseline"] = {
            "ade": None,
            "fde": None,
            "skipped": True,
        }
    else:
        global_ade, global_fde = evaluate_global_gru_baseline(
            test_df, test_traj_ids, global_scaler, model_dir, device
        )
        eval_results["global_gru_baseline"] = {"ade": global_ade, "fde": global_fde}

    # ── 路由诊断：测试集分布 + 验证集首个窗口与 Method B oracle 一致性 ───────
    logger.info("\n[§44.0] 推断路由统计（SSPD 前缀，无模型前向）")
    val_assign_path = CFG.CLUSTER_DIR / "val_cluster_assignments.json"
    val_assignments_loaded: Optional[Dict[str, Dict[str, str]]] = None
    if val_assign_path.exists():
        with open(val_assign_path, encoding="utf-8") as f:
            val_assignments_loaded = json.load(f)
    val_traj_ids = (
        list(val_df["traj_id"].unique()) if "traj_id" in val_df.columns else []
    )
    routing_test = collect_routing_statistics(
        test_df,
        test_traj_ids,
        fine_cluster_meta,
        coarse_cluster_meta,
        coarse_assignment_meta,
        model_dir,
    )
    logger.info(
        f"  测试集窗口数={routing_test['n_windows']}, "
        f"cv_fallback 比例={routing_test['cv_fallback_ratio']:.4f}"
    )
    routing_val: Optional[Dict[str, Any]] = None
    if val_assignments_loaded and val_traj_ids:
        routing_val = collect_routing_statistics(
            val_df,
            val_traj_ids,
            fine_cluster_meta,
            coarse_cluster_meta,
            coarse_assignment_meta,
            model_dir,
            oracle_assignments=val_assignments_loaded,
        )
        ow = routing_val.get("oracle_first_window", {})
        logger.info(
            f"  验证集窗口数={routing_val['n_windows']}, cv_fallback 比例="
            f"{routing_val['cv_fallback_ratio']:.4f}, "
            f"首窗口 model_key 与 val_cluster_assignments 一致率="
            f"{ow.get('match_rate', 0.0):.4f} ({ow.get('n_match', 0)}/"
            f"{ow.get('n_compared', 0)})"
        )
    eval_results["routing_diagnostics"] = {
        "test_windows": routing_test,
        "val_windows": routing_val,
    }

    # ── §44 分簇专家模型评估 ─────────────────────────────────────────────
    logger.info("\n[§44] 分簇专家 GRU 模型测试集评估")
    global_fb_model: Optional[TrajectorySeq2Seq] = None
    if _is_complete_global_scaler(global_scaler) and not eval_results[
        "global_gru_baseline"
    ].get("skipped"):
        global_fb_model = load_model("global_baseline", model_dir, device)

    expert_route_stats: Dict[str, Any] = {}
    gru_ade, gru_fde, gru_errors, per_cluster_ade, ade_gfb_pair = (
        evaluate_expert_models(
            test_df=test_df,
            test_traj_ids=test_traj_ids,
            fine_cluster_meta=fine_cluster_meta,
            coarse_cluster_meta=coarse_cluster_meta,
            coarse_assignment_meta=coarse_assignment_meta,
            all_scalers=all_scalers,
            model_dir=model_dir,
            device=device,
            routing_stats=expert_route_stats,
            global_fallback_model=global_fb_model,
            global_fallback_scaler=global_scaler if global_fb_model else None,
        )
    )
    eval_results["expert_gru"] = {
        "ade": gru_ade,
        "fde": gru_fde,
        "per_cluster_ade": per_cluster_ade,
        "routing_eval_stats": expert_route_stats,
    }
    if ade_gfb_pair is not None:
        eval_results["expert_gru"]["with_global_fallback"] = {
            "ade": float(ade_gfb_pair[0]),
            "fde": float(ade_gfb_pair[1]),
        }

    # ── §47 训练健全性验证 ───────────────────────────────────────────────
    logger.info("\n[§47] 模型训练阶段健全性验证")
    global_ade_for_sanity: Optional[float] = None
    if not eval_results["global_gru_baseline"].get("skipped") and math.isfinite(
        float(global_ade)
    ):
        global_ade_for_sanity = float(global_ade)

    training_sanity = validate_training_sanity(
        training_results=training_results,
        cv_ade=cv_ade,
        gru_ade=gru_ade,
        model_dir=model_dir,
        global_gru_ade=global_ade_for_sanity,
    )
    eval_results["training_sanity"] = training_sanity

    # ── 性能对比汇总 ──────────────────────────────────────────────────────
    logger.info("\n" + "─" * 60)
    logger.info("[性能汇总] 所有方法对比")
    logger.info(f"  CV 基线        ADE={cv_ade:.4f} nm  FDE={cv_fde:.4f} nm")
    if nn_ade is None:
        logger.info("  NN History     (已跳过)")
    else:
        logger.info(f"  NN History     ADE={nn_ade:.4f} nm  FDE={nn_fde:.4f} nm")
    if eval_results["global_gru_baseline"].get("skipped"):
        logger.info("  全局混合 GRU   (已跳过)")
    else:
        logger.info(f"  全局混合 GRU   ADE={global_ade:.4f} nm  FDE={global_fde:.4f} nm")
    logger.info(f"  分簇专家 GRU   ADE={gru_ade:.4f} nm  FDE={gru_fde:.4f} nm")
    if ade_gfb_pair is not None:
        logger.info(
            f"  专家+全局回退   ADE={ade_gfb_pair[0]:.4f} nm  FDE={ade_gfb_pair[1]:.4f} nm "
            f"（原 CV 回退窗口改走全局 GRU）"
        )
    if math.isfinite(gru_ade) and math.isfinite(cv_ade) and cv_ade > 0:
        gru_cv_ratio = gru_ade / cv_ade
        logger.info(
            f"\n  分簇专家/ CV  = {gru_cv_ratio:.4f}（< 1.0 为合格，< 0.7 为优秀）"
        )
    else:
        logger.info("\n  分簇专家/ CV  = N/A（专家 GRU 或 CV 指标非有限）")
    if (
        global_ade_for_sanity is not None
        and math.isfinite(global_ade_for_sanity)
        and math.isfinite(cv_ade)
        and cv_ade > 0
    ):
        logger.info(
            f"  全局 GRU / CV  = {global_ade_for_sanity / cv_ade:.4f} "
            f"（单模型链路验收）"
        )
    if eval_results["global_gru_baseline"].get("skipped") or not math.isfinite(
        global_ade
    ) or not math.isfinite(gru_ade):
        logger.info("  聚类贡献量化（全局混合 - 分簇专家）= N/A")
    else:
        logger.info(
            f"  聚类贡献量化（全局混合 - 分簇专家）= {global_ade - gru_ade:.4f} nm"
        )

    # ── §48 后处理聚类验证（可选）────────────────────────────────────────
    if run_postprocessing:
        logger.info("\n[步骤 19] 后处理聚类验证（§48）")
        postprocess_result = run_postprocessing_cluster_validation(
            test_df=test_df,
            test_traj_ids=test_traj_ids,
            fine_cluster_meta=fine_cluster_meta,
            coarse_cluster_meta=coarse_cluster_meta,
            coarse_assignment_meta=coarse_assignment_meta,
            all_scalers=all_scalers,
            model_dir=model_dir,
            device=device,
        )
        eval_results["postprocessing_validation"] = postprocess_result

    # ── 保存评估结果 ──────────────────────────────────────────────────────
    eval_output_path = output_dir / "evaluation_results.json"
    # numpy float 序列化处理
    def _default_serializer(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"不可序列化类型: {type(obj)}")

    with open(eval_output_path, "w") as f:
        json.dump(eval_results, f, indent=2, default=_default_serializer)
    logger.info(f"\n[第四章] 评估结果保存至 {eval_output_path}")

    summary_path = output_dir / "evaluation_summary.json"
    ts = eval_results.get("training_sanity") or {}
    summary = {
        "cv_baseline": eval_results.get("cv_baseline"),
        "nn_history_baseline": eval_results.get("nn_history_baseline"),
        "global_gru_baseline": {
            "ade": (eval_results.get("global_gru_baseline") or {}).get("ade"),
            "fde": (eval_results.get("global_gru_baseline") or {}).get("fde"),
            "skipped": (eval_results.get("global_gru_baseline") or {}).get("skipped"),
        },
        "expert_gru": {
            "ade": (eval_results.get("expert_gru") or {}).get("ade"),
            "fde": (eval_results.get("expert_gru") or {}).get("fde"),
            "n_per_cluster_keys": len(
                (eval_results.get("expert_gru") or {}).get("per_cluster_ade") or {}
            ),
            "with_global_fallback": (eval_results.get("expert_gru") or {}).get(
                "with_global_fallback"
            ),
        },
        "routing_diagnostics": eval_results.get("routing_diagnostics"),
        "training_sanity": {
            "performance_ok": ts.get("performance_ok"),
            "expert_gru_cv_ratio": ts.get("expert_gru_cv_ratio"),
            "global_gru_cv_ratio": ts.get("global_gru_cv_ratio"),
            "gru_cv_ratio": ts.get("gru_cv_ratio"),
        },
        "training_performance_ok": ts.get("performance_ok"),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=_default_serializer)
    logger.info(f"[第四章] 评估摘要保存至 {summary_path}")

    return eval_results
