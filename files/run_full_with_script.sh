#!/usr/bin/env bash
# 全量管线：用 script 录全终端回放（含 ANSI），python -u 无缓冲；与 run_pipeline --no-tee 配合避免重复写日志。
set -euo pipefail

cd "/Volumes/毕设实验/test3/files"
source "/Volumes/毕设实验/test3/.venv/bin/activate"

mkdir -p outputs/logs
LOG="outputs/logs/full_terminal_$(date +%Y%m%d_%H%M%S).log"
echo "[run_full_with_script] 日志文件: $(pwd)/$LOG"

script -q "$LOG" bash -c 'python -u run_pipeline.py --mode full --no-tee'
