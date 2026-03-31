# AIS 轨迹预测管线（第一代代码目录）

本目录位于 **`legacy_AIS_pipeline_v1/files/`**，与备份区内的 Parquet 缓存、文档同属一代资料包。

```bash
cd legacy_AIS_pipeline_v1/files
python run_pipeline.py --mode trial
```

- 配置：`config.py`（`DATA_DIR` 指向仓库根 `datasets/`；Parquet 缓存指向上一级 `legacy_AIS_pipeline_v1/【AIS】Parquet预处理缓存_*/`）。
- 方案与审查类 Markdown：见 **`../`**（`legacy_AIS_pipeline_v1/` 根下）。
