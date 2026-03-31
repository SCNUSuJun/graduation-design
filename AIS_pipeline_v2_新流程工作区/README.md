# AIS 管线 v2 · 新流程工作区

本目录用于**与第一代脱钩**的第二次完整流程实现。

## 与仓库其它目录的关系

- **第一代可运行代码**：**`legacy_AIS_pipeline_v1/files/`**（`run_pipeline.py`、`config.py`、`platform/` 等）。
- **第一代文档、Parquet 缓存与归档**：均在 **`legacy_AIS_pipeline_v1/`** 内（与 `files/` 同级）。
- 原始数据：仓库根的 **`datasets/`**。

## 约定

建议在本目录下自建 `src/`、`configs/`、`outputs/`（`outputs/` 已在根 `.gitignore` 中忽略）。

勿与 **`legacy_AIS_pipeline_v1/files/outputs/`** 混用。
