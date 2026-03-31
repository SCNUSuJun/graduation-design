# 面向 AI 的 AIS 轨迹预测项目规格书

> **文档用途**：供人类读者与后续对话中的大模型阅读，用于在**不反复翻代码**的前提下理解本毕设/实验项目的数据流、算法契约、落盘产物与评估口径，并据此设计**轨迹预测效果展示平台**（地图可视化、指标看板、对比实验等）。  
> **权威来源**：以仓库内 `files/` 下 Python 实现与运行后 `files/outputs/` 实际产物为准；若与论文/方案 Markdown 冲突，以代码为准并在文中说明。  
> **项目根路径**：`/Volumes/毕设实验/test3`（下文「仓库根」指此目录；**代码根**指 `files/`）。

---

## 1. 项目一句话与范围

- **领域**：基于 AIS（自动识别系统）数据的**港口水域船舶轨迹短期预测**。
- **研究区域**：洛杉矶/Long Beach（LA/LB）港区及近岸水域，地理过滤见 `config.py` 中 `GEO_LAT_*`、`GEO_LON_*`。
- **船型**：以货船为主，AIS `VesselType` 过滤为 **70–89**（`VESSEL_TYPE_MIN`/`VESSEL_TYPE_MAX`）。
- **坐标系**：原始为 WGS84（`LAT`/`LON`），预处理后增加 UTM Zone **11N**（EPSG:32611）平面坐标 `x_m`/`y_m`。
- **预测任务**：给定每条轨迹上连续 **`L_IN` 步**（默认 10 步，重采样间隔 120s → 约 **20 分钟**）的 5 维运动学特征序列，自回归预测未来 **`L_OUT` 步**（默认 10 步 → 约 **20 分钟**）的平面位移增量，再累加为绝对位置并与真值比较。
- **方法概览**：训练集轨迹经**粗聚类（HDBSCAN）→ 细聚类（DBSCAN + 预计算 SSPD）**划分模式；为各（粗/细）簇训练 **Seq2Seq GRU + 注意力**专家模型；推断时根据测试前缀与 medoid 的 SSPD **动态路由**到对应专家或退化为 CV 基线。

---

## 2. 仓库与运行拓扑

### 2.1 目录结构（逻辑视图）

| 路径（相对仓库根 `test3/`） | 说明 |
|-----------------------------|------|
| `datasets/` | 原始 AIS 数据目录（`config.DATA_DIR` = `files` 的上一级下的 `datasets`） |
| `files/` | **代码根**：所有管线 Python 模块 |
| `files/outputs/` | **运行产物根**：预处理、聚类、模型、评估、日志 |
| `files/outputs/preprocessing/` | 预处理检查点 Parquet、元数据 |
| `files/outputs/clustering/` | 聚类结果 JSON/NPKL/NPY 等 |
| `files/outputs/models/` | Scaler、模型权重、medoid 副本、训练日志 |
| `files/outputs/evaluation/` | `evaluation_results.json`、`evaluation_summary.json` |
| `files/outputs/logs/` | 全终端回放 `full_terminal_*.log`（可选） |
| `files/outputs/pipeline.log` | 根日志（非 tee 模式时 FileHandler） |

### 2.2 Python 模块职责表

| 文件 | 职责摘要 | 主要入口/要点 |
|------|----------|----------------|
| `config.py` | 全局常量、路径、超参数；`CFG` 单例 | `Config` 数据类、`CFG = Config()` |
| `run_pipeline.py` | §49 全流程编排、检查点加载、CLI | `run_full_pipeline()`、`main()` |
| `chapter1_preprocessing.py` | 步骤 1–9：读数、清洗、投影、切段、停泊剔除、重采样、5 维特征、划分 | `run_preprocessing_pipeline()` |
| `chapter2_clustering.py` | 步骤 10–15：PCA、HDBSCAN、SSPD、细聚类、medoid、质量分级、验证集分配 | `run_clustering_pipeline()` |
| `chapter3_model_training.py` | 步骤 16–17：逐簇 scaler、专家 GRU 训练、可选全局基线 | `run_chapter3_pipeline()`、`TrajectorySeq2Seq` |
| `chapter4_evaluation.py` | 步骤 18–19：反向链路、ADE/FDE、多基线、健全性、后处理验证 | `run_evaluation_pipeline()` |

### 2.3 运行命令（供平台 CI/复现）

在 `files/` 目录下（或保证 `PYTHONPATH` 含 `files`）：

```bash
python -u run_pipeline.py --mode trial    # 试运行：小数据、放宽 MIN_SEG_POINTS 等
python -u run_pipeline.py --mode full     # 完整跑预处理+聚类+训练+评估
python -u run_pipeline.py --mode eval     # 仅重跑第四章（自动 skip 预处理/聚类/训练）
python -u run_pipeline.py --skip-nn-baseline   # 跳过 NN History 基线（极慢）
python -u run_pipeline.py --no-postprocessing # 跳过步骤 19
python -u run_pipeline.py --no-tee       # 不写 full_terminal 回放，仅控制台+pipeline.log
```

`--mode trial` 与 `full` 在 `run_full_pipeline()` 中会**改写** `CFG`：`MIN_SEG_POINTS`、`FINE_MIN_TRAIN_TRAJS`、`COARSE_MIN_TRAIN_TRAJS`（与 `config.py` 末尾 `CFG.MODE == "trial"` 块类似逻辑）。

---

## 3. 原始数据契约（输入）

- **目录**：`datasets/`（见 `config.DATA_DIR`）。
- **格式**：优先 Parquet；兼容 CSV / ZIP（详见 `chapter1_preprocessing.load_all_data_parquet_first` 等实现）。
- **必需列**（`CFG.REQUIRED_COLS`）：`MMSI`, `BaseDateTime`, `LAT`, `LON`, `SOG`, `COG`, `Heading`, `Status`, `VesselType`, `TransceiverClass`。
- **类型**：`MMSI` 必须以字符串读入以保留前导零； dtypes 见 `CFG.READ_DTYPES`。

---

## 4. §49 全流程数据链（步骤级）

下列步骤编号与 `run_pipeline.py` 文件头注释 **§49.1–§49.20** 一致。

### 4.1 第一章：预处理（步骤 1–9）

**实现**：`chapter1_preprocessing.run_preprocessing_pipeline(data_dir, output_dir, use_vectorized_mooring)`。

| 步骤 | 内容摘要 | 关键列/结构变化 |
|------|----------|-----------------|
| 1 | 读数、MMSI 校验、船型过滤、AIS 特殊码、物理范围、去重 | 保留原始经纬度 |
| 2 | WGS84 → UTM 11N | `x_m`, `y_m` |
| 3 | MMSI 碰撞检测 | `mmsi_collision` 等 |
| 4 | 按 MMSI 时间排序、四层切段、`traj_id` | 稳定轨迹 ID |
| 5 | 停泊检测剔除、重算 `traj_id`、短段过滤 | 运动段 |
| 6 | COG 圆周编码 | `sin_COG`, `cos_COG`（原始 COG 后续阶段仍可能保留用于聚类特征） |
| 7 | 120s 重采样、`interp_flag`、单位圆重归一化、子段 `sub_seg` | 等间隔序列 |
| 8 | 5 维特征：`delta_x_m`, `delta_y_m`, `SOG_ms`, `sin_COG`, `cos_COG` | 与 `SOG` 节→m/s 换算 |
| 9 | 按 MMSI 划分 train/val/test（比例 70/15/15） | 三条 DataFrame |

**落盘（chapter1 内部）**：`output_dir/train_df.parquet`, `val_df.parquet`, `test_df.parquet`。

**`run_pipeline` 额外检查点**（`outputs/preprocessing/`）：

- `train_df.parquet`, `val_df.parquet`, `test_df.parquet`, `preprocessed_all.parquet`（三者纵向合并）
- `preproc_meta.json`：轨迹数、行数、`columns` 列表

### 4.2 第二章：聚类（步骤 10–15）

**实现**：`chapter2_clustering.run_clustering_pipeline(df_train, df_val, save_dir)`，`save_dir` 通常为 `outputs/clustering`。

**典型落盘文件**（`clustering/`，非穷举，以实际运行为准）：

- `coarse_minmax_scaler.pkl`, `coarse_pca.pkl`：粗聚类用特征缩放与 PCA
- `hdbscan_param_search.json`, `hdbscan_model.pkl`, `coarse_labels.npy`：粗聚类
- `coarse_cluster_meta.json`：粗簇元数据（键常为 `"C0"` 字符串形式）
- `sspd_matrix_C{c}.npy` 或 `.dat`（memmap）、`traj_order_C{c}.json`：SSPD 与轨迹顺序 **[N11]**
- `medoid_full_C{c}.npy`, `medoid_prefix_C{c}.npy`：粗簇 medoid
- `fine_labels_C{c}.npy`：各粗簇内细聚类标签
- `fine_cluster_meta.json`：细簇元数据（扁平键 `Cx_Fy` 或嵌套结构，见 `run_pipeline` 归一化逻辑）
- `sample_quality_map.json`（或遗留 `fine_quality_map.json`）：样本质量 tier
- `coarse_assignment_meta.json`：含 `noise_threshold_2sigma` 等，供推断噪声阈值
- `val_cluster_assignments.json`：验证集 Method B 簇分配（训练路由一致）

**`run_pipeline` 在聚类后**：将 `medoid_*.npy`、`traj_order_C*.json` 复制到 `outputs/models/`，并把 `medoid_prefix_C{c}_F{f}.npy` 复制为 `medoid_fine_C{c}_F{f}_prefix.npy` 供 `chapter4._route_trajectory` 使用。

### 4.3 第三章：训练（步骤 16–17）

**实现**：`chapter3_model_training.run_chapter3_pipeline(...)`。

| 步骤 | 内容 | 落盘 |
|------|------|------|
| 16 | 逐簇拟合 scaler | `scaler_C{c}_F{f}.json`, `scaler_C{c}_global.json` |
| 17 | 训练各专家模型 | `model_cluster_{model_key}_best.pt`, `training_log_{model_key}.json` |
| （可选） | 全局混合 GRU 基线 | `scaler_global_baseline.json`, `model_cluster_global_baseline_best.pt`, `training_log_global_baseline.json` |

**`training_summary.json`**：各 `model_key` 的训练摘要（含 `best_val_ade`、`skipped` 原因等）。

**模型键命名**：

- 细簇：`C{coarse}_F{fine}`（训练集轨迹数 ≥ `FINE_MIN_TRAIN_TRAJS` 才训练专属模型）
- 粗簇通用：`C{coarse}_global`
- 全局基线：`global_baseline`（checkpoint 文件名仍为 `model_cluster_global_baseline_best.pt`）

### 4.4 第四章：评估（步骤 18–19）

**实现**：`chapter4_evaluation.run_evaluation_pipeline(..., output_dir=outputs/evaluation)`。

- **步骤 18**：测试集上 CV / NN History（可选）/ 全局 GRU / **分簇专家 GRU** 的 ADE、FDE。
- **步骤 19**（可选）：`run_postprocessing_cluster_validation` — §48 固定半径与 medoid 几何一致性等。

**落盘**：

- `evaluation/evaluation_results.json`：完整嵌套结果
- `evaluation/evaluation_summary.json`：精简摘要供快速读取

---

## 5. 特征、归一化与反演（AI 实现推断/可视化必读）

### 5.1 模型输入（Encoder）

每个时间步 **5 维**（`CFG.INPUT_DIM = 5`），训练与推断时使用**归一化后**列：

1. `delta_x_m_norm`, `delta_y_m_norm`：UTM 平面位移增量的 Z-score（按簇 `scaler_params`）
2. `SOG_ms_norm`：速度 MinMax，`SOG_ms / SOG_ms_max`（下界 0）
3. `sin_COG_norm`, `cos_COG_norm`：Z-score

**拟合规则**（`fit_cluster_scaler`）：见 `chapter3_model_training.py` — 对 `interp_flag ∈ {0,1}` 的点统计（高质量点定义）。

### 5.2 模型输出（Decoder）

每步 **2 维**：下一时刻的 **归一化位移增量** `(Δx_norm, Δy_norm)`，与标签同为归一化空间。

### 5.3 单步推断与坐标还原

**函数**：`chapter4_evaluation.predict_single_window_gru`：

- 输入窗口：`x_window` shape `(L_IN, 5)`，已为归一化特征
- `s_0`：取窗口**最后一个时间步**的归一化增量（前两维），与训练时 `TrajectoryWindowDataset` 一致
- 前向：`tf_ratio=0`，完全自回归
- 输出：经 `inverse_chain` 得到 WGS84 的 `pred_lat`, `pred_lon` 及 UTM 的 `pred_x_utm`, `pred_y_utm`

**`inverse_chain`（§42）逻辑要点**：

1. `denormalize_increments`：增量还原到米制 UTM 增量
2. 从**历史最后一步 UTM** `last_utm` 开始 **cumsum** 得到预测绝对 UTM（禁止用真值累加）
3. `pyproj`：`EPSG:32611` → `EPSG:4326`，`always_xy=True` 下交换为 (lat, lon) 供 Haversine

### 5.4 Scaler JSON 字段

每个 `scaler_*.json` 至少包含：

`delta_x_m_mu`, `delta_x_m_sigma`, `delta_y_m_mu`, `delta_y_m_sigma`, `SOG_ms_max`, `sin_COG_mu`, `sin_COG_sigma`, `cos_COG_mu`, `cos_COG_sigma`, `n_points`

全局基线评估还要求 `scaler_global_baseline.json` 含上述完整字段（见 `chapter4_evaluation._GLOBAL_SCALER_REQUIRED_KEYS`）。

---

## 6. 模型结构摘要（便于平台侧做 Torch 加载说明）

**类**：`TrajectorySeq2Seq`（`chapter3_model_training.py`）

- **Encoder**：双层 GRU，输入维 5，隐藏维 `d_h`（由 `select_hidden_units(训练轨迹数)` 选 64 或 128）
- **Decoder**：双层 GRU + Bahdanau 注意力；每步输入为上下文向量与上一步增量拼接；输出 2 维
- **Teacher Forcing**：训练时按 epoch 衰减（`TF_INIT`, `TF_HOLD_EPOCHS`, `TF_DECAY_PER_EPOCH`, `TF_ZERO_FROM_EPOCH`）

**Checkpoint**（`model_cluster_{model_key}_best.pt`）常见字段：

- `model_state_dict`, `epoch`, `val_ade_tf0`, `d_h`, `model_key`
- 可能含 `fallback_no_finite_val`：加载逻辑可能**拒绝**该权重用于推断（见 `load_model`）

---

## 7. 推断路由（平台筛选 / 图例着色）

**函数**：`chapter4_evaluation._route_trajectory(prefix_xy, ...)`，`prefix_xy` shape `(L_in, 2)` UTM。

1. 与各粗簇 `medoid_prefix_C{coarse}.npy` 计算 SSPD，取最近粗簇；若距离 **>** `coarse_assignment_meta[str(coarse)]["noise_threshold"]` → **`cv_fallback`**
2. 在粗簇内与各细簇 `medoid_fine_C{coarse}_F{fine}_prefix.npy` 算 SSPD，取最近细簇
3. 若该细簇训练轨迹数 **≥ `CFG.FINE_CLUSTER_MIN_SIZE`**（即 `FINE_MIN_TRAIN_TRAJS` 别名）→ `model_key = C{coarse}_F{fine}`；否则 → **`C{coarse}_global`**

**与 scaler 一致性**：正常情况 `scaler_key` 与 `model_key` 相同字符串。

---

## 8. 损失、训练循环与配置摘要

- **组合损失**：主损失为预测增量 + 权重 `LAMBDA_POS` 的辅助位置损失（见 `chapter3` 训练循环）
- **优化**：Adam，`LR`，梯度裁剪 `GRAD_CLIP_NORM`
- **Batch**：小簇 `BATCH_SMALL`，大簇 `BATCH_LARGE`（轨迹数阈值 `FINE_SMALL_THRESH`）
- **Epoch**：`NUM_EPOCHS`（注释称固定轮次；代码中仍有基于 `val_ade_tf0` 的早停分支，依赖 `CFG.EARLY_STOP_PATIENCE`）

**实现注意（维护者）**：`chapter3_model_training.py` 中 `train_single_model` 使用 `CFG.EARLY_STOP_PATIENCE`。当前 `files/config.py` 的 `Config` **已定义** `EARLY_STOP_PATIENCE`（默认 `999`，与「固定 `NUM_EPOCHS`、整场不早停」的常见配置一致）。若需启用真正早停，在 `config.py` 中下调该值即可。

---

## 9. 评估指标与 JSON 语义

### 9.1 ADE / FDE

- **单位**：**海里（nm）**，`haversine_nm_vectorized`（地球半径 6371000 m，除以 1852）
- **ADE**：所有测试窗口、所有预测步误差的均值（`nanmean`）
- **FDE**：所有窗口**最后一步**误差的均值
- **窗口**：每条轨迹上步长 1 的滑动窗口，需 `T ≥ L_IN + L_OUT`

### 9.2 `evaluation_results.json` 顶层键

| 键 | 含义 |
|----|------|
| `preprocessing_sanity` | §45：插值比例、单位圆误差、碰撞比例、子段长度等 |
| `clustering_sanity` | §46：粗/细噪声比例、子簇数、`traj_order` 一致性等 |
| `cv_baseline` | `ade`, `fde` |
| `nn_history_baseline` | `ade`, `fde` 或 `skipped: true` |
| `global_gru_baseline` | 全局混合 GRU；可能 `skipped` |
| `expert_gru` | **分簇专家**总体 `ade`/`fde` + `per_cluster_ade` 字典 |
| `training_sanity` | §47：`gru_cv_ratio`, `performance_ok` 等 |
| `postprocessing_validation` | 步骤 19 输出（若启用） |

### 9.3 `evaluation_summary.json`

精简版：各基线与专家 ADE/FDE、`training_performance_ok`、`n_per_cluster_keys` 等，便于仪表盘单次加载。

### 9.4 可直接驱动看板的字段

- **无需几何**：`evaluation_summary.json`；**逐簇 ADE** 在 `evaluation_results.json` → `expert_gru.per_cluster_ade`（摘要文件通常不含该字典）；各 `*_baseline` 的 ADE/FDE；`training_sanity.performance_ok`（若存在）
- **训练曲线**：`outputs/models/training_log_{model_key}.json` — 每 epoch 含 `val_ade_tf0`, `train_loss`, `tf_ratio` 等

### 9.5 展示用几何数据的缺口（重要）

`evaluate_expert_models()` 在内存中计算每条窗口的 `pred_x_utm`/`pred_y_utm` 与真值，但**写入 `evaluation_results.json` 的 `expert_gru` 不包含**逐窗口坐标序列或 GeoJSON。

**结论**：若平台要在地图上绘制「历史轨迹 + 预测轨迹 + 真值」：

1. **推荐**：新增脚本调用 `predict_single_window_gru` + 测试集 DataFrame，导出 Parquet/GeoJSON（见 §12 建议 schema）；或  
2. **改评估模块**：在 `run_evaluation_pipeline` 落盘前采样 N 个窗口写入 sidecar 文件。

---

## 10. 面向展示平台的功能需求草案

### 10.1 地图层

- 底图：WGS84，范围默认 `GEO_LAT_MIN/MAX`, `GEO_LON_MIN/MAX` 可略扩边
- 图层：
  - 历史 `L_IN` 点折线（UTM→WGS84 与训练一致）
  - 预测 `L_OUT` 折线 vs 真值折线
  - 可选：粗/细 medoid 前缀（读取 `models/medoid_*_prefix.npy`）
- 交互：按 `traj_id`、按窗口索引、按 `model_key`、按窗口 ADE 分位数筛选

### 10.2 指标层

- 柱状/表格：CV、NN（若有）、Global GRU、Expert GRU 的 ADE/FDE
- 雷达或折线：各 `model_key` 的 `per_cluster_ade`
- 训练：从 `training_log_*.json` 绘制 `val_ade_tf0` vs epoch

### 10.3 后端/API 建议（静态即可起步）

- 静态托管：`evaluation_summary.json` + 自导出 `windows.geojson`
- 若需在线推断：需加载 `model_cluster_*_best.pt`、对应 scaler、复现 `_route_trajectory`（Python 服务或 ONNX 导出需额外工程）

---

## 11. 建议的窗口级导出 Schema（GeoJSON FeatureCollection 示例）

以下为**建议**，非仓库现存文件。用于补全 §9.5 缺口。

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "GeometryCollection",
        "geometries": [
          { "type": "LineString", "coordinates": [[lon, lat], [lon, lat]] },
          { "type": "LineString", "coordinates": [[lon, lat], [lon, lat]] },
          { "type": "LineString", "coordinates": [[lon, lat], [lon, lat]] }
        ]
      },
      "properties": {
        "traj_id": "…",
        "window_index": 0,
        "t_hist_end": "ISO8601",
        "model_key": "C0_F1",
        "route": "expert",
        "ade_nm": 0.12,
        "fde_nm": 0.08,
        "hist_index": 0,
        "pred_index": 1,
        "gt_index": 2
      }
    }
  ]
}
```

**最小 Parquet 列建议**：`traj_id`, `window_index`, `model_key`, `ade_window`, `hist_lon`, `hist_lat`, `pred_lon`, `pred_lat`, `gt_lon`, `gt_lat`（或存为固定长度 list 列）。

---

## 12. 关键文件清单（附录 A）

**代码**：`files/config.py`, `run_pipeline.py`, `chapter1_preprocessing.py`, `chapter2_clustering.py`, `chapter3_model_training.py`, `chapter4_evaluation.py`

**预处理检查点**：`outputs/preprocessing/*.parquet`, `preproc_meta.json`

**聚类**：`outputs/clustering/coarse_cluster_meta.json`, `fine_cluster_meta.json`, `coarse_assignment_meta.json`, `val_cluster_assignments.json`, `coarse_labels.npy`, `fine_labels_C*.npy`, `sample_quality_map.json`, SSPD/medoid/traj_order 系列

**模型**：`outputs/models/scaler_*.json`, `model_cluster_*_best.pt`, `training_log_*.json`, `training_summary.json`, `medoid_*.npy`, `traj_order_*.json`

**评估**：`outputs/evaluation/evaluation_results.json`, `evaluation_summary.json`

**人类文档（交叉引用）**：仓库根 `审查1.md`, `最终审查报告.md`；`archive_20260328/AIS 港口船舶轨迹预测全流程技术方案.md` — 章节号与代码注释 § 号对应时便于检索，**以实现为准**。

---

## 13. 附：给 AI 的提示词模板（开新对话搭建平台时用）

将方括号替换为实际路径或偏好技术栈即可。

```text
你是全栈/可视化助手。请阅读项目规格书：
  [绝对路径]/AI_轨迹展示平台_项目规格书.md

目标：搭建一个用于展示 AIS 轨迹预测效果的 Web 平台（或静态报告页），包括：
1）地图：历史 L_IN、预测 L_OUT、真值；可选按 model_key / ade 筛选；
2）指标：从 evaluation_summary.json 与 training_log_*.json 读取并可视化；
3）说明评估口径（ADE/FDE 单位海里、UTM 区带、路由规则）。

约束：推断与坐标反演须与 chapter4_evaluation.inverse_chain、predict_single_window_gru 一致；
当前 JSON 不含逐窗口折线，需按规格书 §9.5 / §11 增加导出或 mock 数据演示。

技术栈偏好：[React+MapLibre / Vue+Leaflet / Streamlit / …]
```

---

## 14. 流程示意图（供 AI 快速建立心智模型）

```mermaid
flowchart LR
  subgraph ch1 [chapter1_preprocessing]
    A1[原始AIS] --> A2[清洗切段重采样]
    A2 --> A3[5维特征与划分]
  end
  subgraph ch2 [chapter2_clustering]
    B1[粗聚类HDBSCAN] --> B2[细聚类DBSCAN_SSPD]
    B2 --> B3[Medoid与路由元数据]
  end
  subgraph ch3 [chapter3_model_training]
    C1[逐簇scaler] --> C2[专家GRU训练]
    C2 --> C3[checkpoint与training_log]
  end
  subgraph ch4 [chapter4_evaluation]
    D1[基线与专家评估] --> D2[JSON指标]
  end
  ch1 --> ch2 --> ch3 --> ch4
```

---

**文档版本**：与仓库 `files/` 代码同步撰写；若你修改了 `config`、评估落盘或路由逻辑，请同步更新本规格书对应小节。
