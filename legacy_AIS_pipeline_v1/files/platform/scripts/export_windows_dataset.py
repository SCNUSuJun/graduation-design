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

    parser = argparse.ArgumentParser(description="Export windows.parquet for platform map visualization.")
    parser.add_argument(
        "--run-root",
        type=str,
        default="legacy_AIS_pipeline_v1/files/outputs",
        help="Run root path (relative to repo root) with preprocessing/clustering/models/evaluation.",
    )
    parser.add_argument("--max-windows", type=int, default=5000, help="Maximum exported windows. Use <=0 to export all windows.")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing windows.parquet.")
    args = parser.parse_args()

    result = export_repo.export_windows_parquet(
        run_root=args.run_root,
        max_windows=args.max_windows,
        overwrite=not args.no_overwrite,
    )

    print(
        json.dumps(
            {
                "ok": result.ok,
                "message": result.message,
                "output_path": result.output_path,
                "manifest_path": result.manifest_path,
                "n_total_windows": result.n_total_windows,
                "n_exported_windows": result.n_exported_windows,
                "n_diverged": result.n_diverged,
                "elapsed_seconds": round(result.elapsed_seconds, 3),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
