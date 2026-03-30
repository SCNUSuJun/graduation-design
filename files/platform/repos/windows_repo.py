from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd
import streamlit as st

from core.settings import SETTINGS


def windows_parquet_path(run_root: str) -> Path:
    return Path(run_root) / "visualization" / "windows.parquet"


@st.cache_data(ttl=SETTINGS.cache_ttl_seconds, show_spinner=False)
def load_windows(run_root: str, columns: Optional[Tuple[str, ...]] = None) -> pd.DataFrame:
    path = windows_parquet_path(run_root)
    if not path.exists() or not path.is_file():
        return pd.DataFrame()

    try:
        if columns:
            return pd.read_parquet(path, columns=list(columns))
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def query_windows(
    run_root: str,
    limit: int,
    model_keys: Optional[Iterable[str]] = None,
    route_types: Optional[Iterable[str]] = None,
    ade_range: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    frame = load_windows(run_root)
    if frame.empty:
        return frame

    out = frame.copy()

    if model_keys and "model_key" in out.columns:
        out = out[out["model_key"].isin(list(model_keys))]

    if route_types and "route" in out.columns:
        out = out[out["route"].isin(list(route_types))]

    if ade_range and "ade_window_nm" in out.columns:
        low, high = ade_range
        out = out[(out["ade_window_nm"] >= low) & (out["ade_window_nm"] <= high)]

    if limit > 0:
        out = out.head(limit)

    return out.reset_index(drop=True)


def parse_coords(value: object) -> List[List[float]]:
    # Support list objects and JSON strings for compatibility with different exporters.
    if isinstance(value, list):
        coords = value
    elif isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = json.loads(value)
            coords = parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    else:
        return []

    normalized: List[List[float]] = []
    for item in coords:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                lon = float(item[0])
                lat = float(item[1])
            except (TypeError, ValueError):
                continue
            normalized.append([lon, lat])

    return normalized
