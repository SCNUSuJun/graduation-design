# AIS 轨迹预测 · 毕业设计仓库

## 目录说明

| 路径 | 说明 |
|------|------|
| **`files/`** | **当前管线主代码**（预处理 → 聚类 → 训练 → 评估 + 平台）。在此目录运行 `python run_pipeline.py`。 |
| **`legacy_AIS_pipeline_v1/`** | **第一代备份区**：方案/审查报告、审计、`scripts`、历史 `ARCHIVE` 等，便于回滚查阅；**不是**运行入口。 |
| **`AIS_pipeline_v2_新流程工作区/`** | 第二代新流程工作区（待你重写）。 |
| **`datasets/`** | 原始 AIS 数据（不入库，见 `.gitignore`）。 |
| **`【AIS】Parquet预处理缓存_*`** | ZIP/CSV→Parquet 缓存（不入库）。 |

## 不上传 Git 的常见内容

- `datasets/`、Parquet 缓存目录  
- `files/outputs/`、v2 的 `outputs/`  
- `legacy_AIS_pipeline_v1/` 下大型 `ARCHIVE_*` / `archive_*` 快照（见 `.gitignore`）

## 远程与回滚

```bash
git push origin main
```

回滚代码可参考历史提交；文档备份以本仓库 `legacy_AIS_pipeline_v1/` 与 Git 历史为准。
