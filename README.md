# AIS 轨迹预测 · 毕业设计仓库

## 目录说明

| 路径 | 说明 |
|------|------|
| **`legacy_AIS_pipeline_v1/`** | **第一代备份与可运行代码包**：内含 `files/`（管线+平台）、Parquet 预处理缓存目录、方案/审查文档、`audit`、`scripts`、历史 ARCHIVE。运行管线：`cd legacy_AIS_pipeline_v1/files && python run_pipeline.py ...` |
| **`AIS_pipeline_v2_新流程工作区/`** | 第二代新流程工作区（待你重写）。 |
| **`datasets/`** | 原始 AIS 数据（不入库，见 `.gitignore`）。 |

## 不上传 Git 的常见内容

- `datasets/`  
- `legacy_AIS_pipeline_v1/【AIS】Parquet预处理缓存*/`  
- `legacy_AIS_pipeline_v1/files/outputs/`、v2 的 `outputs/`  
- `legacy_AIS_pipeline_v1/` 下大型 `ARCHIVE_*` / `archive_*` 快照  

## 远程与回滚

```bash
git push origin main
```
