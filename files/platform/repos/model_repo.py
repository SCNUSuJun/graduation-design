from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from core.settings import SETTINGS


def _safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            return payload
        return None
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_evaluation_summary(run_root: str) -> Optional[Dict[str, Any]]:
    return _safe_json_load(Path(run_root) / "evaluation" / "evaluation_summary.json")


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_evaluation_results(run_root: str) -> Optional[Dict[str, Any]]:
    return _safe_json_load(Path(run_root) / "evaluation" / "evaluation_results.json")


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_cluster_pipeline_meta(run_root: str) -> Optional[Dict[str, Any]]:
    return _safe_json_load(Path(run_root) / "clustering" / "cluster_pipeline_meta.json")


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_training_summary(run_root: str) -> Optional[Dict[str, Any]]:
    return _safe_json_load(Path(run_root) / "models" / "training_summary.json")


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_training_logs_table(run_root: str) -> pd.DataFrame:
    models_dir = Path(run_root) / "models"
    if not models_dir.exists() or not models_dir.is_dir():
        return pd.DataFrame()

    rows = []
    for path in sorted(models_dir.glob("training_log_*.json")):
        model_key = path.stem.replace("training_log_", "")
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(payload, list):
            continue

        for item in payload:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row["model_key"] = model_key
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    frame = pd.DataFrame(rows)
    if "epoch" in frame.columns:
        frame = frame.sort_values(["model_key", "epoch"]).reset_index(drop=True)
    return frame
