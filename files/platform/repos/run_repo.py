from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import streamlit as st

from core.settings import SETTINGS
from core.types import RunHealth, RunRecord


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _contains_any(directory: Path, pattern: str) -> bool:
    if not directory.exists() or not directory.is_dir():
        return False
    return any(directory.glob(pattern))


def _compute_health(root: Path) -> RunHealth:
    preprocessing_dir = root / "preprocessing"
    clustering_dir = root / "clustering"
    models_dir = root / "models"
    evaluation_dir = root / "evaluation"
    logs_dir = root / "logs"
    visualization_dir = root / "visualization"

    has_preprocessing = all(
        (preprocessing_dir / file_name).exists()
        for file_name in ("train_df.parquet", "val_df.parquet", "test_df.parquet")
    )

    has_clustering = all(
        (clustering_dir / file_name).exists()
        for file_name in (
            "cluster_pipeline_meta.json",
            "coarse_cluster_meta.json",
            "fine_cluster_meta.json",
        )
    )

    has_models = (
        models_dir.exists()
        and _contains_any(models_dir, "model_cluster_*_best.pt")
        and _contains_any(models_dir, "scaler_*.json")
    )

    has_training_summary = (models_dir / "training_summary.json").exists()

    has_evaluation = all(
        (evaluation_dir / file_name).exists()
        for file_name in ("evaluation_summary.json", "evaluation_results.json")
    )

    has_windows = (visualization_dir / "windows.parquet").exists()

    has_logs = logs_dir.exists() and any(logs_dir.iterdir())

    return RunHealth(
        has_preprocessing=has_preprocessing,
        has_clustering=has_clustering,
        has_models=has_models,
        has_evaluation=has_evaluation,
        has_windows=has_windows,
        has_training_summary=has_training_summary,
        has_logs=has_logs,
    )


def _classify_run(health: RunHealth, source: str) -> tuple[str, str]:
    if source == "current":
        if health.has_clustering and health.has_models and health.has_evaluation:
            return "complete_run", "当前输出可用于完整展示与评估。"
        if health.has_clustering and health.has_models and not health.has_evaluation:
            return "train_only_run", "当前输出缺少评估文件，评估页将门控。"
        if health.has_preprocessing or health.has_clustering or health.has_models:
            return "broken_run", "当前输出存在中间产物，但结构不完整。"
        return "broken_run", "当前输出目录缺少关键产物。"

    # Archive runs are treated as historical by default.
    if health.has_evaluation:
        return "legacy_archive_run", "归档运行可展示，默认按历史口径处理。"
    return "broken_run", "归档运行缺少评估或关键产物。"


def _build_record(root: Path, source: str, run_id: str) -> RunRecord:
    health = _compute_health(root)
    status, note = _classify_run(health, source)
    return RunRecord(
        run_id=run_id,
        display_name=run_id,
        source=source,
        root_path=str(root),
        status=status,
        note=note,
        modified_ts=_safe_mtime(root),
        health=health,
    )


@st.cache_data(show_spinner=False)
def list_runs() -> List[RunRecord]:
    runs: List[RunRecord] = []
    outputs_root = SETTINGS.outputs_root

    if outputs_root.exists() and outputs_root.is_dir():
        runs.append(_build_record(outputs_root, source="current", run_id="current_outputs"))

        for child in outputs_root.iterdir():
            if child.is_dir() and child.name.startswith(SETTINGS.archive_prefix):
                runs.append(_build_record(child, source="archive", run_id=child.name))

    runs.sort(key=lambda item: (0 if item.source == "current" else 1, -item.modified_ts))
    return runs


def get_run_by_id(run_id: str, runs: Optional[Iterable[RunRecord]] = None) -> Optional[RunRecord]:
    source = list(runs) if runs is not None else list_runs()
    for run in source:
        if run.run_id == run_id:
            return run
    return None


def get_default_run_id(runs: Optional[Iterable[RunRecord]] = None) -> str:
    source = list(runs) if runs is not None else list_runs()
    if not source:
        return ""

    # Prefer current outputs, then complete-style runs, then anything else.
    for run in source:
        if run.source == "current":
            return run.run_id
    for run in source:
        if run.status in ("complete_run", "legacy_archive_run"):
            return run.run_id
    return source[0].run_id


def format_run_label(run: RunRecord) -> str:
    return f"{run.display_name} | {run.status}"


def runs_dataframe(runs: Optional[Iterable[RunRecord]] = None) -> pd.DataFrame:
    source = list(runs) if runs is not None else list_runs()
    if not source:
        return pd.DataFrame()
    return pd.DataFrame([run.to_dict() for run in source])
