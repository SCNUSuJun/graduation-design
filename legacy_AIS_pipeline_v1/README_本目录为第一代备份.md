# legacy_AIS_pipeline_v1 — 第一代资料与代码包

本目录集中存放：**可运行的第一代管线代码**（`files/`）、**Parquet 预处理缓存**、**方案/审查报告**、**audit**、**scripts**、历史 **ARCHIVE** 等，便于整体备份与回滚查阅。

## 内容一览

| 子项 | 说明 |
|------|------|
| **`files/`** | 管线 + Streamlit 平台（入口 `run_pipeline.py`） |
| **`【AIS】Parquet预处理缓存_*`** | ZIP/CSV 自动转换的 Parquet 缓存（可删重建） |
| `*.md` | 实现方案、技术说明、审查 1–5、最终审查报告等 |
| `audit/` | 审计材料 |
| `scripts/` | 辅助脚本（如 `archive_for_clean_rerun.sh`） |
| `archive_*` / `ARCHIVE_*` | 历史归档快照（大目录可能未入库） |

## 运行管线

在仓库根下执行：

```bash
cd legacy_AIS_pipeline_v1/files
python run_pipeline.py --mode trial
```

## 第二代新流程

见仓库根目录 **`AIS_pipeline_v2_新流程工作区/`**。
