from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class PlatformSettings:
    files_root: Path
    outputs_root: Path
    archive_prefix: str
    cache_ttl_seconds: int
    default_window_limit: int


def load_settings() -> PlatformSettings:
    platform_dir = Path(__file__).resolve().parents[1]
    files_root = platform_dir.parent

    outputs_override = os.getenv("PLATFORM_OUTPUTS_ROOT", "").strip()
    outputs_root = Path(outputs_override) if outputs_override else files_root / "outputs"

    return PlatformSettings(
        files_root=files_root,
        outputs_root=outputs_root,
        archive_prefix=os.getenv("PLATFORM_ARCHIVE_PREFIX", "ARCHIVE_"),
        cache_ttl_seconds=_env_int("PLATFORM_CACHE_TTL_SECONDS", 30 * 60),
        default_window_limit=_env_int("PLATFORM_DEFAULT_WINDOW_LIMIT", 200),
    )


SETTINGS = load_settings()
