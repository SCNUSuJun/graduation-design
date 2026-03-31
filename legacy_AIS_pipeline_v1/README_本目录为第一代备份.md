# legacy_AIS_pipeline_v1 — 第一代资料备份区

本目录**不是**运行管线的代码目录，而是把「旧版方案、审查报告、审计与归档脚本、历史 ARCHIVE」等集中存放，便于你本地对照与回滚查阅。

## 内容一览

| 子项 | 说明 |
|------|------|
| `*.md`（根下各报告） | 实现方案、技术说明、审查 1–5、最终审查报告等 |
| `audit/` | 审计材料 |
| `scripts/` | 原根目录辅助脚本（如 `archive_for_clean_rerun.sh`） |
| `archive_20260328/`、`ARCHIVE_20260330/` | 历史归档快照 |

## 当前活跃管线代码在哪里

请在仓库根目录进入 **`files/`**：

```bash
cd files
python run_pipeline.py --mode trial
```

配置仍通过 `files/config.py` 指向仓库根的 `datasets/` 与 Parquet 缓存目录。

## 第二代新流程

见仓库根目录 **`AIS_pipeline_v2_新流程工作区/`**。
