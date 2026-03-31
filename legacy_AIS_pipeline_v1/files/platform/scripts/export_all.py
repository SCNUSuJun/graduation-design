from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _bootstrap_paths() -> None:
    script_path = Path(__file__).resolve()
    platform_dir = script_path.parents[1]
    files_root = platform_dir.parent

    for path in (str(files_root), str(platform_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)


def main() -> int:
    _bootstrap_paths()

    from repos import export_repo

    parser = argparse.ArgumentParser(description="Export platform visualization artifacts.")
    parser.add_argument(
        "--run-root",
        type=str,
        default="legacy_AIS_pipeline_v1/files/outputs",
        help="Run root path (relative to repo root) with preprocessing/clustering/models/evaluation.",
    )
    parser.add_argument("--max-windows", type=int, default=5000, help="Maximum exported windows. Use <=0 to export all windows.")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing artifacts.")
    args = parser.parse_args()

    windows = export_repo.export_windows_parquet(
        run_root=args.run_root,
        max_windows=args.max_windows,
        overwrite=not args.no_overwrite,
    )

    payload = {
        "windows": {
            "ok": windows.ok,
            "message": windows.message,
            "output_path": windows.output_path,
            "manifest_path": windows.manifest_path,
            "n_total_windows": windows.n_total_windows,
            "n_exported_windows": windows.n_exported_windows,
            "n_diverged": windows.n_diverged,
            "elapsed_seconds": round(windows.elapsed_seconds, 3),
        }
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    return 0 if windows.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
