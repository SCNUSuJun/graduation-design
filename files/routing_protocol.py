"""
routing_protocol.py
===================
与训练/验证/测试共享的推断路由协议（SSPD 前缀 → model_key / scaler_key）。

从 chapter4 抽出，避免 Method B、collect_routing_statistics、训练验证与评估实现漂移。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config import CFG
from chapter2_clustering import compute_sspd

# 与 evaluate_expert_models / collect_routing_statistics 的段预处理一致（原始列 dropna）
ROUTING_SEG_DROPNA_COLS: Tuple[str, ...] = (
    "x_m",
    "y_m",
    "delta_x_m",
    "delta_y_m",
    "SOG_ms",
    "sin_COG",
    "cos_COG",
)

VAL_ASSIGNMENTS_SCHEMA_VERSION = 2


def expand_coarse_assignment_meta(
    raw: Optional[Dict[str, Any]],
    coarse_cluster_meta: Dict[Any, Any],
) -> Dict[str, Any]:
    """
    与 run_pipeline._expand_coarse_assignment_meta 一致：全局 2σ 广播到各粗簇键。
    """
    if not raw:
        return {}
    if "noise_threshold_2sigma" in raw:
        return {
            str(cid): {"noise_threshold": float(raw["noise_threshold_2sigma"])}
            for cid in coarse_cluster_meta.keys()
        }
    return raw


def parse_cluster_id(raw_id: Any) -> Optional[int]:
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


def get_fine_map_for_coarse(
    fine_cluster_meta: Dict[Any, Any],
    coarse_id: int,
) -> Dict[str, Dict]:
    """统一读取指定粗簇下的细簇字典，兼容 nested 与 flat 两种元数据结构。"""
    for k in (str(coarse_id), coarse_id, f"C{coarse_id}"):
        v = fine_cluster_meta.get(k)
        if isinstance(v, dict):
            if all(isinstance(vv, dict) for vv in v.values()):
                return v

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


def get_noise_threshold_for_coarse(
    coarse_assignment_meta: Dict[str, Any],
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


def _route_prefix_core(
    prefix_xy: np.ndarray,
    coarse_cluster_meta: Dict[Any, Any],
    fine_cluster_meta: Dict[Any, Any],
    coarse_assignment_meta: Dict[str, Any],
    model_dir: Path,
) -> Dict[str, Any]:
    best_coarse_id = -1
    best_coarse_dist = float("inf")
    for coarse_id_raw in coarse_cluster_meta:
        coarse_id = parse_cluster_id(coarse_id_raw)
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
        return {
            "model_key": "cv_fallback",
            "scaler_key": "cv_fallback",
            "coarse_dist": None,
            "fine_dist": None,
        }

    noise_threshold = get_noise_threshold_for_coarse(
        coarse_assignment_meta, best_coarse_id
    )

    if best_coarse_dist > noise_threshold:
        return {
            "model_key": "cv_fallback",
            "scaler_key": "cv_fallback",
            "coarse_dist": float(best_coarse_dist),
            "fine_dist": None,
        }

    best_fine_id = -1
    best_fine_dist = float("inf")
    fine_map = get_fine_map_for_coarse(fine_cluster_meta, best_coarse_id)
    for fine_id_raw, fmeta in fine_map.items():
        if isinstance(fmeta, dict) and fmeta.get("degenerate_fallback"):
            continue
        fine_id = parse_cluster_id(fine_id_raw)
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

    coarse_dist_f = float(best_coarse_dist)
    if best_fine_id < 0:
        key = f"C{best_coarse_id}_global"
        return {
            "model_key": key,
            "scaler_key": key,
            "coarse_dist": coarse_dist_f,
            "fine_dist": None,
        }

    fine_meta = (
        fine_map.get(str(best_fine_id))
        or fine_map.get(best_fine_id)
        or fine_map.get(f"F{best_fine_id}")
        or {}
    )
    fine_n = len(fine_meta.get("traj_ids", []))
    if fine_n >= CFG.FINE_CLUSTER_MIN_SIZE:
        key = f"C{best_coarse_id}_F{best_fine_id}"
        return {
            "model_key": key,
            "scaler_key": key,
            "coarse_dist": coarse_dist_f,
            "fine_dist": float(best_fine_dist),
        }

    key = f"C{best_coarse_id}_global"
    return {
        "model_key": key,
        "scaler_key": key,
        "coarse_dist": coarse_dist_f,
        "fine_dist": float(best_fine_dist),
    }


def route_trajectory(
    prefix_xy: np.ndarray,
    coarse_cluster_meta: Dict[Any, Any],
    fine_cluster_meta: Dict[Any, Any],
    coarse_assignment_meta: Dict[str, Any],
    model_dir: Path,
) -> Tuple[str, str]:
    """推断时路由：前缀 SSPD 分配到 (model_key, scaler_key)。"""
    r = _route_prefix_core(
        prefix_xy,
        coarse_cluster_meta,
        fine_cluster_meta,
        coarse_assignment_meta,
        model_dir,
    )
    return r["model_key"], r["scaler_key"]


def route_trajectory_with_distances(
    prefix_xy: np.ndarray,
    coarse_cluster_meta: Dict[Any, Any],
    fine_cluster_meta: Dict[Any, Any],
    coarse_assignment_meta: Dict[str, Any],
    model_dir: Path,
) -> Tuple[str, str, Optional[float], Optional[float]]:
    """与 route_trajectory 相同，额外返回 (coarse_sspd_m, fine_sspd_m) 供导出/诊断。"""
    r = _route_prefix_core(
        prefix_xy,
        coarse_cluster_meta,
        fine_cluster_meta,
        coarse_assignment_meta,
        model_dir,
    )
    return (
        r["model_key"],
        r["scaler_key"],
        r.get("coarse_dist"),
        r.get("fine_dist"),
    )


def group_windows_by_routed_model_key(
    df: pd.DataFrame,
    traj_ids: List[str],
    coarse_cluster_meta: Dict[Any, Any],
    fine_cluster_meta: Dict[Any, Any],
    coarse_assignment_meta: Dict[str, Any],
    model_dir: Path,
    l_in: int,
    l_out: int,
) -> Dict[str, Dict[str, Set[int]]]:
    """
    在「原始列 ROUTING_SEG_DROPNA_COLS」对齐的段上枚举滑动窗口，
    按 route_trajectory 结果将窗口起点索引 i 归入各 model_key。

    返回: { model_key: { traj_id: {i, ...}, ... }, ... }
    """
    out: Dict[str, Dict[str, Set[int]]] = defaultdict(lambda: defaultdict(set))
    for tid in traj_ids:
        seg = df[df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=list(ROUTING_SEG_DROPNA_COLS)).reset_index(drop=True)
        t = len(seg)
        if t < l_in + l_out:
            continue
        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        n_w = (t - l_in - l_out) + 1
        for i in range(n_w):
            in_end = i + l_in
            prefix_xy = np.stack([x_arr[i:in_end], y_arr[i:in_end]], axis=-1)
            mk, _ = route_trajectory(
                prefix_xy,
                coarse_cluster_meta,
                fine_cluster_meta,
                coarse_assignment_meta,
                model_dir,
            )
            out[mk][tid].add(i)
    return {mk: {t: set(idxs) for t, idxs in tm.items()} for mk, tm in out.items()}


def load_val_assignments_payload(data: Any) -> Dict[str, Dict[str, Any]]:
    """兼容旧版平铺 dict 与 schema_version=2 的 {\"per_traj\": ...} 包装。"""
    if isinstance(data, dict) and "per_traj" in data:
        inner = data["per_traj"]
        return inner if isinstance(inner, dict) else {}
    return data if isinstance(data, dict) else {}


def save_val_cluster_assignments(
    path: Path,
    per_traj: Dict[str, Dict[str, Any]],
    schema_version: int = VAL_ASSIGNMENTS_SCHEMA_VERSION,
) -> None:
    payload = {
        "schema_version": schema_version,
        "per_traj": per_traj,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)


def _json_default(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    raise TypeError(type(x))


def load_val_cluster_assignments_file(path: Path) -> Dict[str, Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return load_val_assignments_payload(raw)
