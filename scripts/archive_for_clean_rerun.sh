#!/usr/bin/env bash
# 归档「可移走」的产物到 archive_YYYYMMDD/，并在包内分子目录标明：
#   - 哪些归档内容 = 重跑管线后会由 chapter2–4 重新生成
#   - 哪些归档内容 = 仅历史留档（审计、终端记录等），与是否重跑预处理无关
#
# 始终保留在项目内、一般不需要重做：
#   - datasets/                    原始 AIS 数据（zip/parquet 等）
#   - legacy_AIS_pipeline_v1/outputs/preprocessing/  已划分 train/val/test 的 parquet（可用 --skip-preprocess 跳过第一章）
#
# 用法：在项目根目录执行
#   bash scripts/archive_for_clean_rerun.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LEGACY="legacy_AIS_pipeline_v1"

ARCHIVE="archive_$(date +%Y%m%d)"
if [[ -e "$ARCHIVE" ]]; then
  ARCHIVE="archive_$(date +%Y%m%d_%H%M%S)"
fi

# 子目录命名（ASCII，避免部分环境乱码）
SUB_REGEN="regen_by_pipeline_ch2_to_ch4"
SUB_ARCHIVE="archive_docs_terminal_only"

echo "[archive] 目标目录: $ROOT/$ARCHIVE"
mkdir -p "$ARCHIVE/$SUB_REGEN" "$ARCHIVE/$SUB_ARCHIVE"

README="$ARCHIVE/README_ARCHIVE.txt"
cat > "$README" << 'EOF'
================================================================================
AIS 管线归档说明（本目录由 scripts/archive_for_clean_rerun.sh 生成）
================================================================================

一、留在项目里、通常不需要重新处理的数据
----------------------------------------
  datasets/
    原始数据；只要不改数据源，不必重下、不重跑第一章也可（若已有预处理结果）。

  legacy_AIS_pipeline_v1/outputs/preprocessing/
    预处理产物：train_df.parquet / val_df.parquet / test_df.parquet 等。
    若保留此目录，可用：
      cd legacy_AIS_pipeline_v1 && python -u run_pipeline.py --mode full --skip-preprocess
    跳过第一章，直接进入聚类。

  legacy_AIS_pipeline_v1/*.py、config、scripts/
    源码与配置，未移动。


二、本归档包内：regen_by_pipeline_ch2_to_ch4/
----------------------------------------
  以下内容由管线对应步骤重新生成，归档后需重跑第二章起才会再次出现：

  - clustering/     聚类元数据、medoid、SSPD、val_cluster_assignments 等（chapter2）
  - models/         权重 .pt、scaler、training_log、training_summary（chapter3）
  - evaluation/     evaluation_results.json、evaluation_summary.json（chapter4）
  - logs/           历史 full_terminal_*.log 等（新跑会在 legacy_AIS_pipeline_v1/outputs/logs 下再生成）

  若 files/outputs 根目录曾有散文件且被移入本侧其它子目录，见下方「杂项」。


三、本归档包内：archive_docs_terminal_only/
----------------------------------------
  仅作查阅，不是管线运行必需；不参与「是否重跑预处理」判断：

  - audit/                  审计报告与脚本快照
  - outputs/                项目根下旧 outputs/（若存在）
  - 终端运行情况1.txt       终端导出记录
  - legacy_outputs_other/   原 legacy_AIS_pipeline_v1/outputs 下除 preprocessing 与上列四类目录外的条目
                            （例如根目录的 pipeline.log、full_audit_report.json 等）


四、重跑建议
----------------------------------------
  1) 确认 legacy_AIS_pipeline_v1/outputs/preprocessing/ 仍完整后再归档。
  2) 归档后执行：
       cd legacy_AIS_pipeline_v1 && python -u run_pipeline.py --mode full --skip-preprocess
     将重做聚类、训练、评估；全终端日志默认写入 legacy_AIS_pipeline_v1/outputs/logs/full_terminal_*.log
================================================================================
EOF
echo "[archive] 已写入说明: $README"

if [[ -d "$ROOT/$LEGACY/outputs/preprocessing" ]]; then
  echo "[archive] 将保留（不重做预处理）: $LEGACY/outputs/preprocessing/"
else
  echo "[archive] 警告: 未找到 $LEGACY/outputs/preprocessing/，若计划 --skip-preprocess 请先确认 parquet 是否存在"
fi

move_into_misc() {
  local p="$1"
  if [[ -e "$p" ]]; then
    echo "[archive] mv -> $ARCHIVE/$SUB_ARCHIVE/  $(basename "$p")"
    mv "$p" "$ARCHIVE/$SUB_ARCHIVE/"
  fi
}

# 审计、根 outputs、终端记录 → 仅留档
move_into_misc "$ROOT/audit"
move_into_misc "$ROOT/outputs"
move_into_misc "$ROOT/终端运行情况1.txt"

MISC_OUT="$ARCHIVE/$SUB_ARCHIVE/legacy_outputs_other"
mkdir -p "$MISC_OUT"

if [[ -d "$ROOT/$LEGACY/outputs" ]]; then
  shopt -s nullglob
  for item in "$ROOT/$LEGACY/outputs"/*; do
    [[ -e "$item" ]] || continue
    base="$(basename "$item")"
    if [[ "$base" == "preprocessing" ]]; then
      echo "[archive] 保留在原位: $item"
      continue
    fi
    # 由 chapter2–4 再生成的标准子目录
    if [[ "$base" == "clustering" || "$base" == "models" || "$base" == "evaluation" || "$base" == "logs" ]]; then
      echo "[archive] mv -> $ARCHIVE/$SUB_REGEN/ $base"
      mv "$item" "$ARCHIVE/$SUB_REGEN/"
    else
      echo "[archive] mv -> $MISC_OUT/ $base"
      mv "$item" "$MISC_OUT/"
    fi
  done
  shopt -u nullglob
fi

echo ""
echo "[archive] 完成。"
echo "  - 需重跑 ch2–ch4 才会再现:  $ARCHIVE/$SUB_REGEN/"
echo "  - 仅留档（审计/终端等）:    $ARCHIVE/$SUB_ARCHIVE/"
echo "  - 重跑示例:  cd $LEGACY && python -u run_pipeline.py --mode full --skip-preprocess ..."
