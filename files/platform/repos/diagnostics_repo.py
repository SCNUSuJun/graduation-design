from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from core.settings import SETTINGS


CHECK_ITEMS = [
    ("preprocessing/train_df.parquet", "required"),
    ("preprocessing/val_df.parquet", "required"),
    ("preprocessing/test_df.parquet", "required"),
    ("clustering/cluster_pipeline_meta.json", "required"),
    ("clustering/coarse_cluster_meta.json", "required"),
    ("clustering/fine_cluster_meta.json", "required"),
    ("evaluation/evaluation_summary.json", "required_for_eval"),
    ("evaluation/evaluation_results.json", "required_for_eval"),
    ("models/training_summary.json", "optional"),
    ("visualization/windows.parquet", "optional_for_map"),
]


def _format_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""


def _status(exists: bool, level: str) -> str:
    if exists:
        return "ok"
    if level == "required":
        return "missing_required"
    if level == "required_for_eval":
        return "missing_eval"
    return "missing_optional"


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def build_run_diagnostics(run_root: str) -> pd.DataFrame:
    root = Path(run_root)
    rows: List[Dict[str, object]] = []

    for relative_path, level in CHECK_ITEMS:
        path = root / relative_path
        exists = path.exists()
        size_bytes = path.stat().st_size if exists and path.is_file() else None

        rows.append(
            {
                "path": relative_path,
                "level": level,
                "exists": exists,
                "status": _status(exists, level),
                "size_bytes": size_bytes,
                "modified": _format_mtime(path) if exists else "",
            }
        )

    models_dir = root / "models"
    rows.append(
        {
            "path": "models/model_cluster_*_best.pt",
            "level": "required",
            "exists": models_dir.exists() and any(models_dir.glob("model_cluster_*_best.pt")),
            "status": _status(models_dir.exists() and any(models_dir.glob("model_cluster_*_best.pt")), "required"),
            "size_bytes": None,
            "modified": "",
        }
    )
    rows.append(
        {
            "path": "models/scaler_*.json",
            "level": "required",
            "exists": models_dir.exists() and any(models_dir.glob("scaler_*.json")),
            "status": _status(models_dir.exists() and any(models_dir.glob("scaler_*.json")), "required"),
            "size_bytes": None,
            "modified": "",
        }
    )
    rows.append(
        {
            "path": "models/training_log_*.json",
            "level": "required",
            "exists": models_dir.exists() and any(models_dir.glob("training_log_*.json")),
            "status": _status(models_dir.exists() and any(models_dir.glob("training_log_*.json")), "required"),
            "size_bytes": None,
            "modified": "",
        }
    )

    frame = pd.DataFrame(rows)
    return frame.sort_values(["status", "path"]).reset_index(drop=True)


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def diagnostics_summary(run_root: str) -> Dict[str, int]:
    frame = build_run_diagnostics(run_root)
    counts = frame["status"].value_counts().to_dict()
    return {
        "ok": int(counts.get("ok", 0)),
        "missing_required": int(counts.get("missing_required", 0)),
        "missing_eval": int(counts.get("missing_eval", 0)),
        "missing_optional": int(counts.get("missing_optional", 0)),
    }
