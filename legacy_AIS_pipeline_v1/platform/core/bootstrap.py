from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, MutableMapping


PLATFORM_DIR = Path(__file__).resolve().parents[1]
FILES_ROOT = PLATFORM_DIR.parent


def ensure_import_paths() -> None:
    # Keep files root importable so app code can read config/chapter modules if needed.
    for path in (str(FILES_ROOT), str(PLATFORM_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


def configure_logging(level: str = "INFO") -> None:
    logger = logging.getLogger("platform")
    if logger.handlers:
        return

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.propagate = False


def init_session_state(session_state: MutableMapping[Any, Any]) -> None:
    defaults = {
        "selected_run_id": "",
        "selected_model_keys": [],
        "selected_route_types": [],
        "window_limit": 200,
    }
    for key, value in defaults.items():
        if key not in session_state:
            session_state[key] = value


def bootstrap(session_state: MutableMapping[Any, Any], log_level: str = "INFO") -> None:
    ensure_import_paths()
    configure_logging(level=log_level)
    init_session_state(session_state)
