# AIS 轨迹预测可视化平台 — 实现方案（项目定稿）

> **文档定位**：本文件是面向本仓库（`test3/`）的**单一叙事**实现方案：说明在现有 AIS 轨迹预测管线之上，如何搭建 Streamlit 可视化平台、需要哪些**额外导出产物**、目录与阶段如何验收。  
> **权威顺序**：`files/` 下 Python 源码与 `files/outputs/` 运行产物 → [AI_轨迹展示平台_项目规格书.md](AI_轨迹展示平台_项目规格书.md) → 本文 → [AIS轨迹预测可视化平台实现方案报告.md](AIS轨迹预测可视化平台实现方案报告.md)（后者为「多方案研判过程」存档，含第一至五轮材料）。  
> **蓝图状态**：截至定稿撰写时，`files/platform/` 及展示数据导出脚本为**目标形态**；实现后以代码与产物为准。  
> **关联**：算法契约、§49 步骤、特征与 `inverse_chain` 细节以规格书 §1–§7、§9 为准；本文不重复证明算法，只对接平台工程。

---

## 1. 项目与数据契约摘要

| 项目 | 内容 |
|------|------|
| 领域 | 港口水域船舶短期轨迹预测（AIS） |
| 研究区 | LA/Long Beach 近岸；地理过滤见 `CFG.GEO_LAT_*`、`GEO_LON_*`（[files/config.py](files/config.py)） |
| 任务 | 输入连续 `L_IN` 步（默认 10，重采样 120s → 约 20 分钟）5 维特征，预测未来 `L_OUT` 步（默认 10）平面位移增量，再经 `inverse_chain` 得 WGS84 |
| 方法 | 粗聚类 HDBSCAN → 细聚类 DBSCAN+SSPD → 分簇 Seq2Seq GRU；推断时按前缀与 medoid 的 SSPD **动态路由**（规格书 §4、§7） |
| 坐标 | 训练/推断平面坐标 UTM Zone **11N**（EPSG:32611），展示地图为 WGS84；`pyproj` 须 `always_xy=True`（规格书 §5） |

---

## 2. 离线管线与产物

### 2.1 编排与 CLI

- 总控：[files/run_pipeline.py](files/run_pipeline.py)，步骤与文件头 **§49.1–§49.20** 一致（20 个编号段，含步骤 11.5）。
- 常用命令（在 `files/` 下执行，见规格书 §2.3）：

```bash
python -u run_pipeline.py --mode trial
python -u run_pipeline.py --mode full
python -u run_pipeline.py --mode eval
python -u run_pipeline.py --skip-nn-baseline
python -u run_pipeline.py --no-postprocessing
python -u run_pipeline.py --no-tee
```

### 2.2 `files/outputs/` 关键路径（平台相关性）

| 路径模式 | 用途 | 平台直接读取？ |
|----------|------|------------------|
| `preprocessing/*.parquet`, `preproc_meta.json` | 训练/验证/测试集 | 诊断、导出脚本 |
| `clustering/*`（meta、SSPD、medoid、traj_order 等） | 聚类与路由元数据 | 簇页、导出、路由解释 |
| `models/scaler_*.json`, `model_cluster_*_best.pt`, `training_log_*.json`, `training_summary.json`, `medoid_*.npy` | 训练产物 | 训练监控、在线推断、导出 |
| `evaluation/evaluation_results.json`, `evaluation_summary.json` | 指标与健全性 | 总览、评估页、诊断 |

完整清单见规格书 §12。

### 2.3 平台与管线的职责边界

- **平台不触发** `run_pipeline` 完整训练（耗时与 Streamlit 会话模型不匹配）；离线管线由开发者在终端执行。
- 平台读取**已有** `outputs/`（及可选归档下的副本）与**展示适配层**生成的 `visualization/` 数据。

---

## 3. 为何需要展示适配层（规格书 §9.5）

评估管线在内存中计算逐窗口预测与误差，但 **`evaluation_results.json` 的 `expert_gru` 不落盘逐窗口 WGS84 折线**（规格书 §9.5）。

**结论**：要在地图上绘制「历史 `L_IN` + 预测 `L_OUT` + 真值」三条折线，必须二选一：

1. **推荐（本定稿采用）**：离线增加导出脚本，对测试集滑动窗口调用 `predict_single_window_gru` + `inverse_chain`（与 chapter4 一致），写入 **`windows.parquet`**（及可选 GeoJSON）；或  
2. 修改 `chapter4` 在评估阶段写出 sidecar（平台首版一般不优先改算法落盘逻辑）。

展示层还可汇总 `training_log_*.json` → `training_curves.parquet`、聚类元数据 → `cluster_catalog.parquet`，降低 Streamlit 端重复解析成本。

---

## 4. 推断与路由（筛选 / 图例 / 导出字段）

**路由实现**：`chapter4_evaluation._route_trajectory(prefix_xy, ...)`，`prefix_xy` 为 UTM `(L_in, 2)`（规格书 §7）。

1. 与各粗簇 `medoid_prefix_C{coarse}.npy` 算 SSPD → 最近粗簇；若距离 **>** `coarse_assignment_meta[str(coarse)]["noise_threshold"]` → **`cv_fallback`**。  
2. 粗簇内与各细簇 `medoid_fine_C{coarse}_F{fine}_prefix.npy` 算 SSPD。  
3. 若细簇训练轨迹数 ≥ `CFG.FINE_CLUSTER_MIN_SIZE` → `model_key = C{coarse}_F{fine}`，否则 → **`C{coarse}_global`**。

**当前代码返回值**：`(model_key, scaler_key)` 字符串对；**不直接给出** coarse/fine 编号、距离、展示用 `expert/coarse_global` 枚举。

**平台与导出约定**：在 `windows.parquet` 中增加 **派生字段 `route`**（及可选 `coarse_id`/`fine_id`/距离）：由 `model_key` 与是否发散映射为 `expert` | `coarse_global` | `cv_fallback` | `diverged`；若需完整诊断，宜将 `_route_trajectory` **抽取为公共函数并扩展返回值**，或在导出脚本中包装并补算 SSPD。

---

## 5. 总体架构

采用四层：**离线算法层** → **展示适配导出层** → **Streamlit 应用层** → **部署与运维层**。

- 离线层：`config.py`、`run_pipeline.py`、`chapter1`–`chapter4`，输入 `datasets/`，输出 `files/outputs/`。  
- 适配层：`files/platform/scripts/` 下导出与归档，输出 `outputs_archive/{run_id}/visualization/`（`manifest.json`、`windows.parquet` 等）。  
- 应用层：`files/platform/`（`bootstrap` → `repos` → `services` → `pages`/`components`）。  
- 部署：venv、`requirements-platform.txt`、可选 Docker。

**原则**：首版**不从浏览器触发**长时间管线；与 [AIS轨迹预测可视化平台实现方案报告.md](AIS轨迹预测可视化平台实现方案报告.md) 第三轮裁决一致。

```mermaid
flowchart LR
  subgraph offline [OfflineLayer]
    datasets[datasets/]
    pipeline[run_pipeline.py]
    outputs[files/outputs/]
  end
  subgraph adapter [AdapterLayer]
    export[export_all]
    archive[outputs_archive/]
  end
  subgraph ui [StreamlitLayer]
    app[files/platform/app.py]
  end
  datasets --> pipeline --> outputs
  outputs --> export --> archive
  archive --> app
```

---

## 6. `files/platform/` 目标结构（模块职责简表）

| 区域 | 职责 | 依赖算法模块（只读 import） |
|------|------|-----------------------------|
| `core/bootstrap.py` | `sys.path` 注入 `files/`、日志、`session_state` 初值 | — |
| `core/settings.py` | `OUTPUTS_ROOT`、`ARCHIVE_ROOT`、地图默认中心（宜对齐 `CFG.GEO_*`）、缓存 TTL | `CFG` |
| `repos/run_repo.py` | 扫描归档 run、`manifest` | — |
| `repos/model_repo.py` | 读 `evaluation_*`、`training_summary`、`training_curves.parquet` | — |
| `repos/windows_repo.py` | 查询 `windows.parquet` | — |
| `repos/diagnostics_repo.py` | 产物完整性扫描 | — |
| `services/metrics_service.py` | 基线对比、分簇排名、分布 | chapter4 指标语义 |
| `services/routing_service.py` | 路由解释文案、medoid 地图叠加 | 聚类产物路径 |
| `services/export_service.py` / `scripts/` | 生成 Parquet、manifest | chapter3/4 |
| `services/inference_service.py`（可选） | 在线单窗推理 | chapter3/4 |
| `components/*` | KPI、地图、训练曲线、表格 | pydeck/plotly |
| `pages/01`–`08` | 各页 UI | 上述 repos/services |

详细文件级列表见实现方案报告第六轮「二、文件与目录完整组织结构」；实现时以本表为**边界**即可。

---

## 7. 页面与功能（对齐规格书 §10）

| 页面 | 主要输入 | 核心交互 | 易错点 |
|------|----------|----------|--------|
| 总览 | `evaluation_summary.json`、`windows` 汇总统计 | KPI、基线对比柱状图、路由分布 | **逐簇 ADE 不在摘要**，须读 `evaluation_results.json` → `expert_gru.per_cluster_ade` |
| 轨迹地图 | `windows.parquet` | 筛选 model_key/route/ADE、pydeck 三线 | 仅渲染选中窗口以避免 WebGL 压力；每页 pydeck 实例不宜过多 |
| 簇与路由 | `cluster_catalog`、聚类 JSON、medoid npy | 粗簇表、medoid 地图、细簇分解 | 粗簇数量由 HDBSCAN 决定，**非固定** C0–Cn |
| 训练监控 | `training_curves.parquet` 或 `training_log_*.json` | 多 `model_key` 曲线、`tf_ratio` | TF 曲线须与 `chapter3` 及 `training_log` 一致（`CFG.TF_*`） |
| 评估报告 | `evaluation_summary` + `evaluation_results` | 分布直方图、per-cluster 排名、健全性 expander | 健全性键名为 `preprocessing_sanity`、`clustering_sanity`、`training_sanity`（**无** `*_checks` 后缀） |
| 产物诊断 | 当前 run 的 `outputs/` 树 | 缺失/损坏表、ADE 一致性 | — |
| 导出与归档（可选） | 触发脚本 | 归档至 `outputs_archive` | — |
| 在线推断（可选） | 模型+scaler | 与离线 `windows` 一致校验 | `torch.no_grad()`、`model.eval()` |

地图默认视野：与 `GEO_LAT_MIN/MAX`、`GEO_LON_MIN/MAX` **略扩边**（规格书 §10.1），勿使用与 LA/LB 无关的默认经纬度。

---

## 8. 数据接口与 Schema 要点

### 8.1 `evaluation_summary.json` vs `evaluation_results.json`

- **摘要**：各基线及 `expert_gru` 的总体 `ade`/`fde`、`n_per_cluster_keys`、`training_performance_ok` 等（规格书 §9.3）。**通常不含** `per_cluster_ade` 字典。  
- **完整结果**：`preprocessing_sanity`、`clustering_sanity`、`training_sanity`、`expert_gru.per_cluster_ade`、各 `*_baseline`、`postprocessing_validation` 等（规格书 §9.2）。

### 8.2 `training_log_{model_key}.json`

每 epoch 常见字段：`epoch`、`train_loss`、`val_ade_tf0`、`tf_ratio` 等；训练监控以**实际 JSON** 为准。

### 8.3 新增：`windows.parquet`（展示层）

核心字段包括但不限于：`run_id`、`traj_id`、`window_index`、`model_key`、`scaler_key`、**派生 `route`**、`ade_window_nm`、`fde_window_nm`、`error_seq_nm`、`hist_coords`/`pred_coords`/`gt_coords`（内层 `[lon, lat]`）。可选：`training_curves.parquet`、`cluster_catalog.parquet`、`manifest.json`（路径索引与窗口数）。

GeoJSON 形态示例见规格书 §11；列设计可与报告第六轮 §6.2 对齐。

---

## 9. 导出脚本设计要点（`export_windows_dataset.py` 逻辑纲要）

1. 读 `test_df.parquet`、聚类 meta、scaler 字典、medoid、`CFG`。  
2. 初始化 `pyproj` Transformer（32611→4326，`always_xy=True`）。  
3. 按 `traj_id` 滑动窗口；每窗：UTM 前缀 → 路由（`_route_trajectory` 或包装）→ 加载模型与 scaler → `predict_single_window_gru` → `inverse_chain` / Haversine → 写入行。  
4. 异常窗口标记 `diverged` 或跳过并计数。  
5. 写出 Parquet；生成 `manifest.json`。

**前置工程**：将 `_route_trajectory` 抽为可复用模块级函数并扩展诊断字段，**或在导出脚本内**完成派生，与实现方案报告 Phase 0 一致。**无需**因 `D_H_TINY` 修改 `config.py`（已存在）。

---

## 10. 技术选型

| 类别 | 选型 | 说明 |
|------|------|------|
| UI | Streamlit（≥1.36，`st.navigation`/`st.Page`） | 版本以锁定文件 + 冒烟为准 |
| 地图 | pydeck（`st.pydeck_chart`） | PathLayer 三线着色 |
| 图表 | Plotly | 训练曲线、分布、雷达图等 |
| 表数据 | Pandas + pyarrow（Parquet） | 嵌套 list 列建议 pyarrow ≥15 |
| 投影 | pyproj | 与管线一致 |
| 推理 | PyTorch | **与训练环境 `torch` 版本一致**；首版不做 ONNX |

---

## 11. 部署与运行

1. Python 3.10/3.11，与训练环境一致。  
2. `cd files`，创建 venv，安装 `platform/requirements-platform.txt`（生成前用 `pip freeze` 锁定）。  
3. 确保 `outputs/evaluation/` 已存在完整 JSON（跑过 `run_pipeline`）。  
4. `python -m platform.scripts.export_all`（目标命令；脚本待实现）生成 `outputs_archive/.../visualization/`。  
5. `streamlit run platform/app.py`（工作目录 `files/`），默认 `http://localhost:8501`。

Docker：多阶段构建、`PYTHONPATH=/app/files`、`OMP_NUM_THREADS=1`、挂载 `outputs` 与 `outputs_archive`；详见实现方案报告第七节。

---

## 12. 分阶段路线图与验收

| 阶段 | 交付物（摘要） | 验收要点 |
|------|----------------|----------|
| Phase 0 | 导出脚本 + `manifest` + `windows.parquet`（及可选汇总表） | 聚合 ADE 与 `evaluation_summary` 中 Expert ADE 偏差 < 约定阈值；manifest 行数与 parquet 一致 |
| Phase 1 | `app.py`、`core`、`repos/model_repo`、总览/训练/评估页、`requirements-platform.txt` | **无需加载 PyTorch** 即可展示 KPI、训练曲线、健全性 |
| Phase 2 | `windows_repo`、地图与簇页、pydeck 三线 | 筛选联动；medoid 与粗簇数以实际 meta 为准 |
| Phase 3 | `diagnostics_*`、`validate_run_outputs` | 缺失文件标红；一致性告警 |
| Phase 4（可选） | 在线推断、归档页 | 在线结果与离线 `windows` 一致 |

---

## 13. 风险与降级（清单）

- **库版本**：`torch` 与训练不一致 → checkpoint 加载失败；锁定 `pip freeze`。  
- **内存**：大 `windows.parquet` → 列裁剪、`limit`、缓存 TTL。  
- **缺失文件**：某 `training_log` 缺失 → 页面 warning，不崩溃。  
- **Parquet 损坏**：提示重新导出。  
- **多会话**：`st.cache_resource` 模型须 `eval()` + `torch.no_grad()`（实现方案报告 §5.3）。

---

## 14. 附录 A：产物冒烟路径（供 `validate_run_outputs` 对齐）

- `preprocessing/train_df.parquet`, `val_df.parquet`, `test_df.parquet`  
- `clustering/coarse_cluster_meta.json`, `fine_cluster_meta.json`, `coarse_assignment_meta.json`  
- `models/model_cluster_*_best.pt`, `scaler_*.json`, `training_log_*.json`, `training_summary.json`  
- `evaluation/evaluation_summary.json`, `evaluation_results.json`  

（以单次完整 run 实际生成文件为准；聚类簇数与 `model_key` 集合因数据与参数而异。）

---

## 15. 附录 B：方案沿革

多方案对比、五文档 A–E 解构、分歧裁决与盲区补全见 [AIS轨迹预测可视化平台实现方案报告.md](AIS轨迹预测可视化平台实现方案报告.md)；本定稿不重复该过程，仅保留终局工程形态。

---

**文档版本**：与仓库 `files/` 及 [AI_轨迹展示平台_项目规格书.md](AI_轨迹展示平台_项目规格书.md) 同步维护；管线或落盘格式变更时，请同步更新本节与规格书对应小节。
