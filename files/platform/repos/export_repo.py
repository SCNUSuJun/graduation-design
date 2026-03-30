from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_TEST_COLUMNS = (
    "traj_id",
    "x_m",
    "y_m",
    "delta_x_m",
    "delta_y_m",
    "SOG_ms",
    "sin_COG",
    "cos_COG",
)


@dataclass
class ExportResult:
    ok: bool
    message: str
    output_path: str
    manifest_path: str
    n_total_windows: int
    n_exported_windows: int
    n_diverged: int
    elapsed_seconds: float


def _safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _load_scalers(model_dir: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(model_dir.glob("scaler_*.json")):
        key = path.stem.replace("scaler_", "")
        payload = _safe_json_load(path)
        if payload is None:
            continue
        out[key] = payload
    return out


def _parse_model_key(model_key: str) -> Tuple[Optional[int], Optional[int]]:
    m_fine = re.match(r"^C(\d+)_F(\d+)$", model_key)
    if m_fine:
        return int(m_fine.group(1)), int(m_fine.group(2))

    m_coarse = re.match(r"^C(\d+)_global$", model_key)
    if m_coarse:
        return int(m_coarse.group(1)), None

    return None, None


def _route_label_from_key(model_key: str, used_cv: bool, diverged: bool) -> str:
    if diverged:
        return "diverged"
    if used_cv or model_key == "cv_fallback":
        return "cv_fallback"
    if re.match(r"^C\d+_global$", model_key):
        return "coarse_global"
    if re.match(r"^C\d+_F\d+$", model_key):
        return "expert"
    return "diverged"


def _to_iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return str(value)


def _select_evenly_spaced(n_windows: int, sample_count: int) -> List[int]:
    if sample_count <= 0 or n_windows <= 0:
        return []
    if sample_count >= n_windows:
        return list(range(n_windows))
    if sample_count == 1:
        return [n_windows // 2]

    raw = np.linspace(0, n_windows - 1, num=sample_count)
    starts: List[int] = []
    used = set()
    for val in raw:
        idx = int(round(float(val)))
        idx = max(0, min(n_windows - 1, idx))
        if idx not in used:
            used.add(idx)
            starts.append(idx)

    if len(starts) < sample_count:
        for idx in range(n_windows):
            if idx in used:
                continue
            starts.append(idx)
            used.add(idx)
            if len(starts) >= sample_count:
                break

    starts.sort()
    return starts


def _allocate_samples(window_counts: Dict[str, int], max_windows: int) -> Dict[str, int]:
    total = int(sum(window_counts.values()))
    if total <= 0:
        return {key: 0 for key in window_counts}

    if max_windows <= 0 or max_windows >= total:
        return dict(window_counts)

    quotas: Dict[str, float] = {
        key: (count / total) * max_windows for key, count in window_counts.items()
    }
    base: Dict[str, int] = {
        key: min(window_counts[key], int(math.floor(val))) for key, val in quotas.items()
    }

    assigned = sum(base.values())
    remaining = max(0, max_windows - assigned)

    # Fill remainder by highest fractional part first.
    ranked = sorted(
        window_counts.keys(),
        key=lambda key: (quotas[key] - math.floor(quotas[key]), window_counts[key]),
        reverse=True,
    )

    for key in ranked:
        if remaining <= 0:
            break
        if base[key] >= window_counts[key]:
            continue
        base[key] += 1
        remaining -= 1

    # Guarantee at least one sample for trajectories with windows when budget allows.
    if max_windows >= len([k for k, v in window_counts.items() if v > 0]):
        for key, count in window_counts.items():
            if count > 0 and base[key] == 0:
                base[key] = 1

        # If the pass above exceeded budget, trim from large buckets.
        overflow = sum(base.values()) - max_windows
        if overflow > 0:
            shrink_order = sorted(base.keys(), key=lambda key: base[key], reverse=True)
            for key in shrink_order:
                if overflow <= 0:
                    break
                if base[key] <= 1:
                    continue
                delta = min(base[key] - 1, overflow)
                base[key] -= delta
                overflow -= delta

    return base


def _run_id_from_root(root: Path) -> str:
    if root.name == "outputs":
        return "current_outputs"
    return root.name


def _load_model_if_available(
    ch4_module: Any,
    model_cache: Dict[str, Any],
    model_dir: Path,
    device: Any,
    model_key: str,
) -> Any:
    if model_key in model_cache:
        return model_cache[model_key]

    ckpt_path = model_dir / f"model_cluster_{model_key}_best.pt"
    if not ckpt_path.exists():
        model_cache[model_key] = None
        return None

    model_cache[model_key] = ch4_module.load_model(model_key, model_dir, device)
    return model_cache[model_key]


def _parse_coarse_token(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value

    text = str(value)
    m = re.match(r"^C(\d+)$", text)
    if m:
        return int(m.group(1))
    if text.isdigit():
        return int(text)
    return None


def _coarse_ids(coarse_cluster_meta: Dict[str, Any]) -> List[int]:
    ids: List[int] = []
    for key in coarse_cluster_meta.keys():
        parsed = _parse_coarse_token(key)
        if parsed is not None:
            ids.append(parsed)
    return sorted(set(ids))


def _fine_ids_for_coarse(fine_cluster_meta: Dict[str, Any], coarse_id: int) -> List[int]:
    out: List[int] = []

    # New format: {"C0_F0": {...}, ...}
    for key in fine_cluster_meta.keys():
        m = re.match(r"^C(\d+)_F(\d+)$", str(key))
        if m and int(m.group(1)) == coarse_id:
            out.append(int(m.group(2)))

    if out:
        return sorted(set(out))

    # Legacy format: {"0": {"0": {...}}}
    nested = fine_cluster_meta.get(str(coarse_id), {})
    if isinstance(nested, dict):
        for key in nested.keys():
            if str(key).isdigit():
                out.append(int(str(key)))

    return sorted(set(out))


def _fine_cluster_size(fine_cluster_meta: Dict[str, Any], coarse_id: int, fine_id: int) -> int:
    # New format first.
    new_key = f"C{coarse_id}_F{fine_id}"
    node = fine_cluster_meta.get(new_key)
    if isinstance(node, dict):
        n_trajs = node.get("n_trajs")
        if isinstance(n_trajs, int):
            return n_trajs
        traj_ids = node.get("traj_ids")
        if isinstance(traj_ids, list):
            return len(traj_ids)

    # Legacy format fallback.
    nested = fine_cluster_meta.get(str(coarse_id), {})
    if isinstance(nested, dict):
        sub = nested.get(str(fine_id), {})
        if isinstance(sub, dict):
            traj_ids = sub.get("traj_ids")
            if isinstance(traj_ids, list):
                return len(traj_ids)

    return 0


def _noise_threshold(coarse_assignment_meta: Dict[str, Any], coarse_id: int) -> float:
    # Legacy per-coarse format.
    for key in (str(coarse_id), f"C{coarse_id}"):
        node = coarse_assignment_meta.get(key)
        if isinstance(node, dict) and isinstance(node.get("noise_threshold"), (int, float)):
            return float(node["noise_threshold"])

    # New global-stats format.
    for key in ("noise_threshold_2sigma", "noise_threshold_mean"):
        value = coarse_assignment_meta.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    return float("inf")


def _route_window(
    ch4_module: Any,
    prefix_xy: np.ndarray,
    coarse_cluster_meta: Dict[str, Any],
    fine_cluster_meta: Dict[str, Any],
    coarse_assignment_meta: Dict[str, Any],
    model_dir: Path,
    fine_min_size: int,
) -> Tuple[str, str, Optional[float], Optional[float]]:
    coarse_ids = _coarse_ids(coarse_cluster_meta)
    if not coarse_ids:
        return "cv_fallback", "cv_fallback", None, None

    best_coarse_id: Optional[int] = None
    best_coarse_dist = float("inf")

    for coarse_id in coarse_ids:
        coarse_medoid_candidates = [
            model_dir / f"medoid_prefix_C{coarse_id}.npy",
            model_dir / f"medoid_prefix_{coarse_id}.npy",
        ]
        medoid_path = next((path for path in coarse_medoid_candidates if path.exists()), None)
        if medoid_path is None:
            continue

        medoid = np.load(medoid_path)
        align_len = min(len(prefix_xy), len(medoid))
        if align_len < 2:
            continue

        dist = ch4_module.compute_sspd(prefix_xy[:align_len], medoid[:align_len])
        if dist < best_coarse_dist:
            best_coarse_dist = float(dist)
            best_coarse_id = coarse_id

    if best_coarse_id is None:
        return "cv_fallback", "cv_fallback", None, None

    if best_coarse_dist > _noise_threshold(coarse_assignment_meta, best_coarse_id):
        return "cv_fallback", "cv_fallback", best_coarse_dist, None

    fine_ids = _fine_ids_for_coarse(fine_cluster_meta, best_coarse_id)
    if not fine_ids:
        key = f"C{best_coarse_id}_global"
        return key, key, best_coarse_dist, None

    best_fine_id: Optional[int] = None
    best_fine_dist = float("inf")

    for fine_id in fine_ids:
        fine_medoid_candidates = [
            model_dir / f"medoid_fine_C{best_coarse_id}_F{fine_id}_prefix.npy",
            model_dir / f"medoid_prefix_C{best_coarse_id}_F{fine_id}.npy",
            model_dir / f"medoid_prefix_C{best_coarse_id}_F{fine_id}_prefix.npy",
        ]
        medoid_path = next((path for path in fine_medoid_candidates if path.exists()), None)
        if medoid_path is None:
            continue

        medoid = np.load(medoid_path)
        align_len = min(len(prefix_xy), len(medoid))
        if align_len < 2:
            continue

        dist = ch4_module.compute_sspd(prefix_xy[:align_len], medoid[:align_len])
        if dist < best_fine_dist:
            best_fine_dist = float(dist)
            best_fine_id = fine_id

    if best_fine_id is None:
        key = f"C{best_coarse_id}_global"
        return key, key, best_coarse_dist, None

    if _fine_cluster_size(fine_cluster_meta, best_coarse_id, best_fine_id) >= fine_min_size:
        key = f"C{best_coarse_id}_F{best_fine_id}"
        return key, key, best_coarse_dist, best_fine_dist

    key = f"C{best_coarse_id}_global"
    return key, key, best_coarse_dist, best_fine_dist


def _coord_pairs_from_utm(ch4_module: Any, x_vals: np.ndarray, y_vals: np.ndarray) -> List[List[float]]:
    lats, lons = ch4_module.utm_to_wgs84_vectorized(x_vals, y_vals)
    return [[float(lon), float(lat)] for lat, lon in zip(lats, lons)]


def _coord_pairs_from_latlon_or_utm(
    ch4_module: Any,
    lat_vals: Optional[np.ndarray],
    lon_vals: Optional[np.ndarray],
    x_vals: np.ndarray,
    y_vals: np.ndarray,
) -> List[List[float]]:
    if lat_vals is not None and lon_vals is not None:
        if np.all(np.isfinite(lat_vals)) and np.all(np.isfinite(lon_vals)):
            return [[float(lon), float(lat)] for lat, lon in zip(lat_vals, lon_vals)]
    return _coord_pairs_from_utm(ch4_module, x_vals, y_vals)


def _build_manifest(
    run_id: str,
    n_total_windows: int,
    n_exported_windows: int,
    n_diverged: int,
    max_windows: int,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "full" if n_exported_windows >= n_total_windows else "sampled",
        "n_total_windows": n_total_windows,
        "n_windows": n_exported_windows,
        "n_diverged": n_diverged,
        "sampling": {
            "max_windows": max_windows,
        },
        "paths": {
            "windows_parquet": "visualization/windows.parquet",
            "evaluation_summary": "evaluation/evaluation_summary.json",
            "evaluation_results": "evaluation/evaluation_results.json",
            "test_df": "preprocessing/test_df.parquet",
        },
    }


def export_windows_parquet(
    run_root: str,
    max_windows: int = 5000,
    overwrite: bool = True,
) -> ExportResult:
    started = time.time()

    root = Path(run_root)
    output_dir = root / "visualization"
    output_dir.mkdir(parents=True, exist_ok=True)

    windows_path = output_dir / "windows.parquet"
    manifest_path = output_dir / "manifest.json"

    if windows_path.exists() and not overwrite:
        elapsed = time.time() - started
        return ExportResult(
            ok=True,
            message="windows.parquet already exists, skipped by overwrite=False",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=0,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    preprocessing_path = root / "preprocessing" / "test_df.parquet"
    coarse_meta_path = root / "clustering" / "coarse_cluster_meta.json"
    fine_meta_path = root / "clustering" / "fine_cluster_meta.json"
    coarse_assignment_path = root / "clustering" / "coarse_assignment_meta.json"
    model_dir = root / "models"

    required_paths: List[Path] = [
        preprocessing_path,
        coarse_meta_path,
        fine_meta_path,
        coarse_assignment_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        elapsed = time.time() - started
        return ExportResult(
            ok=False,
            message=f"missing required files: {', '.join(missing)}",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=0,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    try:
        from config import CFG
        import chapter4_evaluation as ch4
        import torch
    except Exception as exc:
        elapsed = time.time() - started
        return ExportResult(
            ok=False,
            message=f"failed to import pipeline modules: {exc}",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=0,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    test_df = pd.read_parquet(preprocessing_path)

    missing_cols = [col for col in REQUIRED_TEST_COLUMNS if col not in test_df.columns]
    if missing_cols:
        elapsed = time.time() - started
        return ExportResult(
            ok=False,
            message=f"test_df missing required columns: {', '.join(missing_cols)}",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=0,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    L_in = int(CFG.L_IN)
    L_out = int(CFG.L_OUT)

    coarse_cluster_meta = _safe_json_load(coarse_meta_path) or {}
    fine_cluster_meta = _safe_json_load(fine_meta_path) or {}
    coarse_assignment_meta = _safe_json_load(coarse_assignment_path) or {}
    all_scalers = _load_scalers(model_dir)

    # Pre-split by trajectory to avoid repeated DataFrame filters in the main loop.
    traj_segments: Dict[str, pd.DataFrame] = {}
    window_counts: Dict[str, int] = {}

    for traj_id, seg in test_df.groupby("traj_id", sort=False):
        seg = seg.sort_values("BaseDateTime")
        seg = seg.dropna(subset=list(REQUIRED_TEST_COLUMNS)).reset_index(drop=True)
        T = len(seg)
        if T < L_in + L_out:
            continue

        tid = str(traj_id)
        traj_segments[tid] = seg
        window_counts[tid] = T - L_in - L_out + 1

    n_total_windows = int(sum(window_counts.values()))
    if n_total_windows <= 0:
        elapsed = time.time() - started
        return ExportResult(
            ok=False,
            message="no valid windows after filtering test trajectories",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=0,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    sample_plan = _allocate_samples(window_counts, max_windows=max_windows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows: List[Dict[str, Any]] = []
    n_diverged = 0
    run_id = _run_id_from_root(root)

    model_cache: Dict[str, Any] = {}

    for tid, seg in traj_segments.items():
        n_windows = window_counts.get(tid, 0)
        sample_count = sample_plan.get(tid, 0)
        if n_windows <= 0 or sample_count <= 0:
            continue

        starts = _select_evenly_spaced(n_windows, sample_count)
        if not starts:
            continue

        x_arr = seg["x_m"].to_numpy(dtype=np.float64)
        y_arr = seg["y_m"].to_numpy(dtype=np.float64)
        dx_arr = seg["delta_x_m"].to_numpy(dtype=np.float64)
        dy_arr = seg["delta_y_m"].to_numpy(dtype=np.float64)
        sog_arr = seg["SOG_ms"].to_numpy(dtype=np.float64)
        sin_arr = seg["sin_COG"].to_numpy(dtype=np.float64)
        cos_arr = seg["cos_COG"].to_numpy(dtype=np.float64)

        lat_arr = seg["LAT"].to_numpy(dtype=np.float64) if "LAT" in seg.columns else None
        lon_arr = seg["LON"].to_numpy(dtype=np.float64) if "LON" in seg.columns else None
        mmsi_arr = seg["MMSI"].to_numpy() if "MMSI" in seg.columns else None
        ts_arr = seg["BaseDateTime"].to_numpy() if "BaseDateTime" in seg.columns else None

        for start_idx in starts:
            in_end = start_idx + L_in
            out_end = in_end + L_out

            prefix_xy = np.stack([x_arr[start_idx:in_end], y_arr[start_idx:in_end]], axis=-1)
            true_x = x_arr[in_end:out_end]
            true_y = y_arr[in_end:out_end]

            routed_model_key = "cv_fallback"
            routed_scaler_key = "cv_fallback"
            effective_model_key = "cv_fallback"
            effective_scaler_key = "cv_fallback"
            coarse_dist_m: Optional[float] = None
            fine_dist_m: Optional[float] = None
            used_cv = True

            try:
                routed_model_key, routed_scaler_key, coarse_dist_m, fine_dist_m = _route_window(
                    ch4_module=ch4,
                    prefix_xy=prefix_xy,
                    coarse_cluster_meta=coarse_cluster_meta,
                    fine_cluster_meta=fine_cluster_meta,
                    coarse_assignment_meta=coarse_assignment_meta,
                    model_dir=model_dir,
                    fine_min_size=int(CFG.FINE_CLUSTER_MIN_SIZE),
                )
            except Exception:
                routed_model_key, routed_scaler_key = "cv_fallback", "cv_fallback"
                coarse_dist_m, fine_dist_m = None, None

            if routed_model_key == "cv_fallback":
                pred_xy = ch4.predict_cv(
                    dx_arr[in_end - 1],
                    dy_arr[in_end - 1],
                    x_arr[in_end - 1],
                    y_arr[in_end - 1],
                    L_out,
                )
                pred_x = pred_xy[:, 0]
                pred_y = pred_xy[:, 1]
            else:
                model_obj = _load_model_if_available(
                    ch4_module=ch4,
                    model_cache=model_cache,
                    model_dir=model_dir,
                    device=device,
                    model_key=routed_model_key,
                )
                scaler_p = all_scalers.get(routed_scaler_key)

                if model_obj is None or scaler_p is None:
                    coarse_id, _ = _parse_model_key(routed_model_key)
                    global_key = f"C{coarse_id}_global" if coarse_id is not None else ""

                    if global_key and global_key != routed_model_key:
                        global_model = _load_model_if_available(
                            ch4_module=ch4,
                            model_cache=model_cache,
                            model_dir=model_dir,
                            device=device,
                            model_key=global_key,
                        )
                        global_scaler = all_scalers.get(global_key)
                    else:
                        global_model = None
                        global_scaler = None

                    if global_model is not None and global_scaler is not None:
                        used_cv = False
                        effective_model_key = global_key
                        effective_scaler_key = global_key

                        x_window = pd.DataFrame(
                            {
                                "delta_x_m": dx_arr[start_idx:in_end],
                                "delta_y_m": dy_arr[start_idx:in_end],
                                "SOG_ms": sog_arr[start_idx:in_end],
                                "sin_COG": sin_arr[start_idx:in_end],
                                "cos_COG": cos_arr[start_idx:in_end],
                            }
                        )
                        x_window = ch4.normalize_features(x_window, global_scaler)
                        x_window_np = x_window[
                            [
                                "delta_x_m_norm",
                                "delta_y_m_norm",
                                "SOG_ms_norm",
                                "sin_COG_norm",
                                "cos_COG_norm",
                            ]
                        ].to_numpy(dtype=np.float32)

                        last_utm_xy = np.array([x_arr[in_end - 1], y_arr[in_end - 1]], dtype=np.float64)
                        _, _, pred_x, pred_y = ch4.predict_single_window_gru(
                            model=global_model,
                            x_window=x_window_np,
                            scaler_params=global_scaler,
                            last_utm_xy=last_utm_xy,
                            device=device,
                            l_out=L_out,
                        )
                    else:
                        pred_xy = ch4.predict_cv(
                            dx_arr[in_end - 1],
                            dy_arr[in_end - 1],
                            x_arr[in_end - 1],
                            y_arr[in_end - 1],
                            L_out,
                        )
                        pred_x = pred_xy[:, 0]
                        pred_y = pred_xy[:, 1]
                else:
                    used_cv = False
                    effective_model_key = routed_model_key
                    effective_scaler_key = routed_scaler_key

                    x_window = pd.DataFrame(
                        {
                            "delta_x_m": dx_arr[start_idx:in_end],
                            "delta_y_m": dy_arr[start_idx:in_end],
                            "SOG_ms": sog_arr[start_idx:in_end],
                            "sin_COG": sin_arr[start_idx:in_end],
                            "cos_COG": cos_arr[start_idx:in_end],
                        }
                    )
                    x_window = ch4.normalize_features(x_window, scaler_p)
                    x_window_np = x_window[
                        [
                            "delta_x_m_norm",
                            "delta_y_m_norm",
                            "SOG_ms_norm",
                            "sin_COG_norm",
                            "cos_COG_norm",
                        ]
                    ].to_numpy(dtype=np.float32)

                    last_utm_xy = np.array([x_arr[in_end - 1], y_arr[in_end - 1]], dtype=np.float64)
                    _, _, pred_x, pred_y = ch4.predict_single_window_gru(
                        model=model_obj,
                        x_window=x_window_np,
                        scaler_params=scaler_p,
                        last_utm_xy=last_utm_xy,
                        device=device,
                        l_out=L_out,
                    )

            errors = ch4.compute_errors_from_utm(
                pred_x[np.newaxis, :],
                pred_y[np.newaxis, :],
                true_x[np.newaxis, :],
                true_y[np.newaxis, :],
            )[0]

            ade_window = float(np.nanmean(errors)) if errors.size else float("nan")
            fde_window = float(errors[-1]) if errors.size else float("nan")

            diverged = (
                (not np.all(np.isfinite(pred_x)))
                or (not np.all(np.isfinite(pred_y)))
                or (not np.isfinite(ade_window))
                or (not np.isfinite(fde_window))
            )
            if diverged:
                n_diverged += 1

            hist_lat = lat_arr[start_idx:in_end] if lat_arr is not None else None
            hist_lon = lon_arr[start_idx:in_end] if lon_arr is not None else None
            gt_lat = lat_arr[in_end:out_end] if lat_arr is not None else None
            gt_lon = lon_arr[in_end:out_end] if lon_arr is not None else None

            hist_coords = _coord_pairs_from_latlon_or_utm(
                ch4_module=ch4,
                lat_vals=hist_lat,
                lon_vals=hist_lon,
                x_vals=x_arr[start_idx:in_end],
                y_vals=y_arr[start_idx:in_end],
            )
            gt_coords = _coord_pairs_from_latlon_or_utm(
                ch4_module=ch4,
                lat_vals=gt_lat,
                lon_vals=gt_lon,
                x_vals=true_x,
                y_vals=true_y,
            )
            pred_coords = _coord_pairs_from_utm(ch4, pred_x, pred_y)

            coarse_id, fine_id = _parse_model_key(routed_model_key)
            route_label = _route_label_from_key(effective_model_key, used_cv=used_cv, diverged=diverged)

            row: Dict[str, Any] = {
                "run_id": run_id,
                "split": "test",
                "traj_id": tid,
                "mmsi": int(mmsi_arr[in_end - 1]) if mmsi_arr is not None else None,
                "window_index": int(start_idx),
                "hist_start_ts": _to_iso(ts_arr[start_idx]) if ts_arr is not None else None,
                "hist_end_ts": _to_iso(ts_arr[in_end - 1]) if ts_arr is not None else None,
                "pred_start_ts": _to_iso(ts_arr[in_end]) if ts_arr is not None else None,
                "pred_end_ts": _to_iso(ts_arr[out_end - 1]) if ts_arr is not None else None,
                "coarse_id": coarse_id,
                "fine_id": fine_id,
                "model_key": effective_model_key,
                "scaler_key": effective_scaler_key,
                "routed_model_key": routed_model_key,
                "route": route_label,
                "coarse_dist_m": coarse_dist_m,
                "fine_dist_m": fine_dist_m,
                "ade_window_nm": ade_window,
                "fde_window_nm": fde_window,
                "error_seq_nm": [float(x) for x in errors.tolist()],
                "hist_coords": hist_coords,
                "pred_coords": pred_coords,
                "gt_coords": gt_coords,
            }
            rows.append(row)

    windows_df = pd.DataFrame(rows)
    if windows_df.empty:
        elapsed = time.time() - started
        return ExportResult(
            ok=False,
            message="export produced no rows",
            output_path=str(windows_path),
            manifest_path=str(manifest_path),
            n_total_windows=n_total_windows,
            n_exported_windows=0,
            n_diverged=0,
            elapsed_seconds=elapsed,
        )

    windows_df = windows_df.sort_values(["traj_id", "window_index"]).reset_index(drop=True)
    windows_df.to_parquet(windows_path, index=False)

    manifest = _build_manifest(
        run_id=run_id,
        n_total_windows=n_total_windows,
        n_exported_windows=len(windows_df),
        n_diverged=n_diverged,
        max_windows=max_windows,
    )
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    elapsed = time.time() - started
    return ExportResult(
        ok=True,
        message="windows export completed",
        output_path=str(windows_path),
        manifest_path=str(manifest_path),
        n_total_windows=n_total_windows,
        n_exported_windows=len(windows_df),
        n_diverged=n_diverged,
        elapsed_seconds=elapsed,
    )
