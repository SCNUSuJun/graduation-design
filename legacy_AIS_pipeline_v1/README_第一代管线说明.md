# 第一代 AIS 轨迹预测管线（legacy）

本目录由原仓库路径 **`files/`** 重命名而来，代码与数据路径约定不变：

- `config.py` 中 `ROOT_DIR` 指向本目录；`PROJECT_ROOT` 为上一级（仓库根），因此 `datasets/` 与 Parquet 缓存仍在仓库根。

## 运行

```bash
cd legacy_AIS_pipeline_v1
python run_pipeline.py --mode trial
```

## 说明

第二代开发请在仓库根目录的 **`AIS_pipeline_v2_新流程工作区/`** 进行，避免覆盖本目录产物。
