from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class RunHealth:
    has_preprocessing: bool
    has_clustering: bool
    has_models: bool
    has_evaluation: bool
    has_windows: bool
    has_training_summary: bool
    has_logs: bool

    def score(self) -> int:
        flags = [
            self.has_preprocessing,
            self.has_clustering,
            self.has_models,
            self.has_evaluation,
            self.has_windows,
            self.has_training_summary,
            self.has_logs,
        ]
        return sum(1 for flag in flags if flag)


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    display_name: str
    source: str
    root_path: str
    status: str
    note: str
    modified_ts: float
    health: RunHealth

    @property
    def root(self) -> Path:
        return Path(self.root_path)

    def to_dict(self) -> Dict[str, Any]:
        row = asdict(self)
        row["root_path"] = self.root_path
        row["health_score"] = self.health.score()
        return row
