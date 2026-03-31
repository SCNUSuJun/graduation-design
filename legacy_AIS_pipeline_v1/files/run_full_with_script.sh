#!/usr/bin/env bash
# 全量管线：用 script 录全终端回放（含 ANSI），python -u 无缓冲；与 run_pipeline --no-tee 配合避免重复写日志。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
# 虚拟环境在仓库根 .venv（本脚本在 legacy_AIS_pipeline_v1/files/）
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$ROOT/.venv/bin/activate"
fi

mkdir -p outputs/logs
LOG="outputs/logs/full_terminal_$(date +%Y%m%d_%H%M%S).log"
echo "[run_full_with_script] 日志文件: $(pwd)/$LOG"

script -q "$LOG" bash -c 'python -u run_pipeline.py --mode full --no-tee'
