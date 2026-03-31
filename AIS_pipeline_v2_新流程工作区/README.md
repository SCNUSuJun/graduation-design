# AIS 管线 v2 · 新流程工作区

本目录用于**与第一代脱钩**的第二次完整流程实现。

## 与仓库其它目录的关系

- **当前可运行的第一代代码**：上级目录的 **`files/`**（`run_pipeline.py` 等）。
- **第一代文档与历史归档备份**：**`legacy_AIS_pipeline_v1/`**（报告、审查、审计、旧脚本与 ARCHIVE）。
- 原始数据：仓库根的 **`datasets/`**；Parquet 缓存：根目录 **`【AIS】Parquet预处理缓存_*/`**。

## 约定

建议在本目录下自建 `src/`、`configs/`、`outputs/`（`outputs/` 已在根 `.gitignore` 中忽略）。

勿与 **`files/outputs/`** 混用。
