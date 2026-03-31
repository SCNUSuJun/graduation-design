# AIS 管线 v2 · 新流程工作区

本目录用于**与第一代脱钩**的第二次完整流程实现（思路、模块划分可与 `legacy_AIS_pipeline_v1/` 完全不同）。

## 约定

- 建议在本目录下自建 `src/`、`configs/`、`outputs/`（**`outputs/` 已在仓库根 `.gitignore` 中忽略**）。
- 原始数据仍使用仓库根目录的 `../datasets/`；Parquet 缓存使用根目录 `../【AIS】Parquet预处理缓存_*/`（与 v1 的 `config.py` 中 `PROJECT_ROOT` 一致）。
- 需要对照旧实现时，仅阅读或运行 `../legacy_AIS_pipeline_v1/`，勿混用两套 `outputs/`。

## 下一步

在此目录初始化你的包结构、依赖文件（如 `pyproject.toml` / `requirements.txt`）与入口脚本。
