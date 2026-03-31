# AIS 轨迹预测 · 毕业设计仓库

## 目录说明（2025-03 起）

| 路径 | 说明 |
|------|------|
| `legacy_AIS_pipeline_v1/` | **第一代完整管线**（原 `files/`）：预处理 → 聚类 → 训练 → 评估。可回滚、对照实验均在此目录运行（`cd legacy_AIS_pipeline_v1 && python run_pipeline.py`）。 |
| `AIS_pipeline_v2_新流程工作区/` | **第二代新思路**工作区，空壳待你重写流程。 |
| `datasets/` | 原始 AIS 数据（**不入库**，见 `.gitignore`）。 |
| `【AIS】Parquet预处理缓存_*` | ZIP/CSV 转 Parquet 的缓存（**不入库**，可删重建）。 |

## 不上传 Git 的内容

- 原始数据集、`datasets/`  
- Parquet 预处理缓存目录  
- 各代管线下的 `outputs/`（模型权重、中间 parquet、日志等）

## 远程仓库

推送前请确认已配置 SSH 或 HTTPS：

```bash
git push origin main
```

回滚到某次提交：`git checkout <commit> -- legacy_AIS_pipeline_v1/` 或整库 `git reset --hard`（慎用）。
