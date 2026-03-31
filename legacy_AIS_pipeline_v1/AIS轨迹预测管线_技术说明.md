# AIS 轨迹预测管线：预处理、聚类、训练与评估 — 技术说明

本文档基于当前仓库实现，对 **数据如何流动、每一步如何变换、步骤之间为何如此衔接** 做尽可能细化的说明。主入口为 [files/run_pipeline.py](files/run_pipeline.py)，全局常量与超参为 [files/config.py](files/config.py) 中的 `CFG`。文中 **§** 号与源码注释及技术方案章节对齐。

---

## 0. 阅读指引与文档结构

| 章节 | 内容侧重 |
|------|----------|
| §0 | 本导读、符号与粒度 |
| §1 | 端到端总览与多张数据流图 |
| §2 | **第一章** 预处理：从原始 AIS 行到 `train/val/test` 表 |
| §3 | **第二章** 聚类：仅训练集 → 粗/细簇、Medoid、阈值、验证集路由 |
| §4 | **第三章** 归一化、滑动窗口、GRU 训练与损失 |
| §5 | **第四章** 基线、测试路由、ADE/FDE、健全性 |
| §6–7 | 运行命令、产物目录、设计原则 |
| 附录 | 主流程调用树、配置索引、单窗口张量形状 |

**粒度说明**：预处理阶段主体是 **DataFrame 行级记录**（每行 ≈ 一条船在某一时刻的采样/插值点）；聚类阶段主体是 **轨迹级**（`traj_id` 一条完整轨迹一条特征向量）；训练与评估阶段在轨迹上再切 **滑动窗口**（每个窗口一条监督样本）。

---

## 1. 总览：端到端数据流

### 1.1 宏观流水线（四块）

```mermaid
flowchart LR
  subgraph prep [第一章 预处理]
    raw[原始 AIS] --> clean[清洗过滤投影切段]
    clean --> resample[120s 重采样与特征]
    resample --> split[MMSI 级 70/15/15 划分]
  end
  subgraph clust [第二章 聚类]
    split --> coarseFeat[12 维粗特征 PCA]
    coarseFeat --> hdbscan[HDBSCAN 粗簇]
    hdbscan --> sspd1[粗簇 SSPD 与 Medoid]
    sspd1 --> dbscan[各粗簇内 DBSCAN 细聚类]
    dbscan --> meta[Medoid 质量分级与噪声阈值]
    meta --> valRoute[验证集 Method B 预分配]
  end
  subgraph train [第三章 训练]
    valRoute --> scaler[逐簇归一化 JSON]
    scaler --> gru[Seq2Seq GRU 逐簇训练]
  end
  subgraph eval [第四章 评估]
    gru --> baselines[CV / 可选 NN / 全局 GRU]
    baselines --> expert[前缀 SSPD 路由 + 专家 GRU]
    expert --> metrics[ADE/FDE 海里 + 健全性检查]
  end
```

### 1.2 更细一层：对象类型与防泄露边界

```mermaid
flowchart TB
  subgraph tables [表级数据]
    A[全量点表 DataFrame] --> B[按 MMSI 切分]
    B --> T[train_df]
    B --> V[val_df]
    B --> E[test_df]
  end
  subgraph cluster_only [仅使用 train_df]
    T --> CF[轨迹级 12 维特征矩阵 N×12]
    CF --> HDB[HDBSCAN 标签]
    HDB --> SSPD[簇内 SSPD 矩阵]
    SSPD --> FINE[细簇标签与元数据 JSON]
  end
  subgraph val_aux [验证集仅用于路由表]
    V --> VB[val_cluster_assignments.json]
  end
  subgraph train_models [训练]
    T --> SC[逐簇 scaler]
    VB --> GRU[各 model_key 的 val 轨迹列表]
    SC --> GRU
  end
  subgraph test_eval [测试评估]
    E --> RT[前缀路由]
    SC --> RT
    GRU --> RT
    RT --> ADE[ADE/FDE]
  end
```

**核心思想**：

1. **预处理**把原始不规则时间序列变成 **120s 等间隔网格** 上的点列，并构造 **5 维运动学特征**（差分位移 + 速度 + 航向 sin/cos），供神经网络使用。
2. **聚类**只用 **训练集轨迹**：先在高维行为–空间特征上做 **HDBSCAN 粗分簇**，再在 **UTM 空间 SSPD 几何距离** 下对每个粗簇做 **DBSCAN 细分**，得到「航道/行为模式」上的 **专家划分**。
3. **训练**对每个足够大的细簇（及每个粗簇的 **global 兜底模型**）单独拟合 **归一化统计量** 与 **GRU**；验证集轨迹通过 **Method B** 预先指定应用哪套 scaler/模型，使验证 ADE 与推断路由一致。
4. **测试/推断**对每一 **预测窗口** 取过去 `L_in` 步的 **UTM 折线前缀**，与磁盘上的 **Medoid 前缀** 算 SSPD，选簇并加载对应 checkpoint；若像噪声或模型缺失则 **恒速恒向 CV** 回退。

---

## 2. 第一章：数据预处理

**入口**：`chapter1_preprocessing.run_preprocessing_pipeline`（[chapter1_preprocessing.py](files/chapter1_preprocessing.py)）。

**本章在数据链上的位置**：输入为原始 AIS（多文件 Parquet/CSV/ZIP），输出为三份 **结构相同** 的 DataFrame（`train_df` / `val_df` / `test_df`），列在划分前一致，划分后 **MMSI 互不重叠**。

### 2.0 全章步骤依赖链（顺序不可随意调换）

| 顺序 | 函数/步骤 | 依赖的前序结果 | 产生的关键列或结构 |
|------|-----------|----------------|-------------------|
| 1 | 读取与过滤 | 原始文件 | 统一列名与 dtype，地理范围内点 |
| 2 | `project_to_utm` | LAT/LON | `x_m`, `y_m` |
| 3 | `detect_mmsi_collisions` | 时间排序点 | `mmsi_collision` |
| 4 | `sort_by_mmsi_time` → `assign_trajectory_ids` | UTM、碰撞标记 | `traj_id`，碰撞段可删除 |
| 5 | 停泊剔除 → `reassign_trajectory_ids_after_mooring` | 停泊检测结果 | 新 `traj_id`，短段过滤 |
| 6 | `encode_cog_circular` | COG | `sin_COG`, `cos_COG`（保留 `COG`） |
| 7 | 重采样 → 单位圆 → `apply_dropna_and_subseg` | 规则时间网格 | `interp_flag`，含 `sub_seg` 的 `traj_id` |
| 8 | `construct_5d_features` | 最终 `traj_id` | `delta_x_m`, `delta_y_m`, `SOG_ms` |
| 9 | `split_dataset_by_mmsi` | 完整点表 | 三套子表 |

**逻辑要点**：UTM 投影要在 **几何距离、SSPD、切段速度阈值** 之前；`traj_id` 在停泊剔除后会 **重算**（否则停泊段与航行段混在同一 ID）；**5 维差分** 必须在 **sub_seg 最终确定** 之后按 `traj_id` 分组计算，否则子段边界会产生虚假大位移（代码注释 **N9 修复**）。

### 2.1 步骤 1：读取与基础过滤（§49.1）

- **目的**：得到字段齐全、类型稳定、空间上落在研究区域内的点记录。
- **数据流**：磁盘文件 → `DataFrame` 行（每行一条 AIS 报告）。
- **实现要点**：
  - **路径**：`CFG.DATA_DIR` 默认指向 `files` 上一级的 `datasets/`（见 [config.py](files/config.py) 模块常量）。
  - **类型**：`MMSI` 必须为 **字符串**，避免前导零丢失；经纬度 `float64`，`SOG`/`COG` 等用方案约定 dtype。
  - **过滤链**：MMSI 合法 → 船型 `VESSEL_TYPE` 在 \[70,89\]（货船相关）→ 剔除 AIS「不可用」经纬度行 → 合法 SOG/COG 范围 → **地理矩形** `GEO_LAT_MIN/MAX`, `GEO_LON_MIN/MAX`（LA/LB 港区及近岸）→ **去重**。
- **输出形态**：行数减少；列集合向标准列对齐，为投影做准备。

### 2.2 步骤 2：坐标系投影（§49.2）

- **目的**：把球面经纬度变为 **局部平面米坐标**，使速度阈值、SSPD、DBSCAN 的 ε（米）在同一度量下可解释。
- **数据流**：列 `LAT`,`LON` → `x_m`,`y_m`（EPSG **32611**，UTM Zone 11N）。
- **下游依赖**：所有 **距离、聚类、误差 Haversine** 前都会把 UTM 预测再转回 WGS84（第四章 `inverse_chain` / `compute_errors_from_utm`）。

### 2.3 步骤 3：MMSI 碰撞检测（§49.3）

- **目的**：识别 **同一 MMSI 标签下不可能航行的点间跳跃**（疑似标识冲突、数据错绑），便于整段剔除。
- **逻辑**：在相邻点时间差 ≤ `COLLISION_TIME_MAX_S`（默认 3600s）时，若位移隐含速度 &gt; `COLLISION_SPEED_THRESH_MS`（80 m/s），标记碰撞；切段时含碰撞的 **整个 `traj_id`** 丢弃（见 `assign_trajectory_ids` 末尾）。

### 2.4 步骤 4：排序、轨迹 ID 与四层切段（§49.4）

- **目的**：把连续时间上的点序列切成 **语义单一的轨迹段** `traj_id`。
- **格式**：`traj_id = "{MMSI}_{段序号}"`（后续 sub_seg 会加后缀，见步骤 7）。
- **四层切段**（[assign_trajectory_ids](files/chapter1_preprocessing.py) 实现，满足任一即新段）：

  | 层 | 条件（概念） | 配置常量 |
  |----|----------------|----------|
  | 1 | 相邻点时间间隔过大 | `SEG_TIME_BREAK_S`（3600s） |
  | 2 | 隐含速度超过上限（坐标跳点） | `SEG_SPEED_BREAK_MS`（25 m/s） |
  | 3 | MMSI 碰撞点 | 碰撞段整体删除 |
  | 4 | 软断口 | `soft_break` 标记，**不切段**（600s–3600s），供停泊等模块参考 |

- **数据流**：在 MMSI 组内排序 → 计算相邻点 `dt`、位移、隐含速度 → 布尔向量 `cut` → `cumsum` 得到段号 → 拼接 `traj_id`。

### 2.5 步骤 5：停泊检测与剔除（§49.5）

- **目的**：删除 **锚泊/系泊/低速徘徊** 段，避免把「几乎不动」的点混入航行预测。
- **停泊判定（窗口内）**（概念与代码 `_is_mooring_window_numpy` 一致）：
  - **条件 C（强）**：`Status ∈ {1,5,6}`（锚泊/系泊/搁浅）可直接判停泊。
  - **条件 A+B**：在 `MOORING_WINDOW_S` 内，连续至少 `MOORING_MIN_CONSEC_PTS` 个点 `SOG < MOORING_SOG_THRESH_KN`，且 UTM 位移极差 &lt; `MOORING_DISP_THRESH_M`。
- **实现模式**：`use_vectorized_mooring=True` 时向量化扫描（全量推荐）；否则逐段 while 精确模式。
- **数据流**：删除停泊点后 **`reassign_trajectory_ids_after_mooring`** 重算 `traj_id`（方案 §12.5）；再 **`filter_short_segments`**：点数 ≥ `MIN_SEG_POINTS`、持续时间 ≥ `MIN_SEG_DURATION_S`（`CFG.MODE=="trial"` 时在 [config.py](files/config.py) 末尾放宽 `MIN_SEG_POINTS` 等）。

### 2.6 步骤 6：COG 圆周编码（§49.6）

- **目的**：把 **0°–360°** 航向变为连续可微的 **sin/cos**，避免 359° 与 0° 不连续。
- **数据流**：`COG` → `sin_COG`, `cos_COG`。
- **重要**：**不得**在此过早删除原始 `COG`**；粗聚类 **转向签名**（`compute_turn_signature`）需用原始角度差分（§23）。

### 2.7 步骤 7：120s 重采样与子段（§49.7）

- **目的**：
  1. 将不规则采样对齐到 **固定 120s 时间轴**，便于构造固定长度 `L_in`/`L_out` 窗口；
  2. 限制连续插值长度，控制虚假点比例；
  3. 在长时间断点处切 **sub_seg**，保证差分仅在连续段内计算。

- **重采样参数**：`RESAMPLE_STEP_S=120`，在 ±`RESAMPLE_TOL_S` 内找最近观测；超过 `MAX_INTERP_GAP` 个连续网格无法可信填充则 **NaN**（后续 drop）。
- **`interp_flag`**：区分观测与插值，供 scaler 与质量分析使用（`interp_flag ∈ {0,1}` 高质量）。
- **单位圆**：对插值后的 `sin_COG`,`cos_COG` 做 **模长归一**（`UNIT_CIRCLE_EPS` 防止除零），满足 sin²+cos²≈1。
- **sub_seg**：检测时间跳跃（如 &gt; `SUBSEG_TIME_THRESH_S`）切子段，并更新 `traj_id` 后缀；过滤短于 `MIN_SUBSEG_POINTS` 的子段。

### 2.8 步骤 8：五维运动学特征（§49.8）

- **目的**：得到 GRU 的 **物理可解释输入**（位移增量 + 速度 + 航向）。
- **定义**（[construct_5d_features](files/chapter1_preprocessing.py)）：
  - `delta_x_m`, `delta_y_m`：在同一 `traj_id` 内对 `x_m`,`y_m` **按时间 `diff()`**；子段首点无上一时刻 → **删行**。
  - `SOG_ms`：`SOG`（节）× `SOG_MS_FACTOR`（0.514444）→ 米/秒。
  - `sin_COG`, `cos_COG`：步骤 6、7 已给出。

**与神经网络列的衔接**：训练时不会直接用上述列名进网络，而是经 **逐簇 `normalize_features`** 得到 `*_norm` 列（见第四章）。

### 2.9 步骤 9：数据集划分（§49.9）

- **目的**：**按船舶 MMSI 隔离** 训练 / 验证 / 测试，避免同一船出现在多个集合导致 **泄露**（轨迹高度相关）。
- **算法**（[split_dataset_by_mmsi](files/chapter1_preprocessing.py)）：
  1. 计算每个 MMSI 在数据中的 **`BaseDateTime` 最大值**（最后一次观测时刻），对所有 MMSI 按该时刻 **升序** 排序（最后一次观测越早的 MMSI 排在列表越前）。
  2. 将排序后的 MMSI 列表按 `TRAIN_RATIO` / `VAL_RATIO` / `TEST_RATIO`（默认 0.70 / 0.15 / 0.15）切为 **三段 MMSI 集合**（连续切片，而非随机抽样）。
  3. 用 MMSI 集合过滤行得到 `df_train`, `df_val`, `df_test`。
  4. **断言**三集合 MMSI 两两不交。
- **退化**：MMSI 数 &lt; 20 时改为 **轨迹段级**划分（`_split_by_trajectory`）。
- **持久化**：`outputs/preprocessing/train_df.parquet` 等；`run_preprocessing_pipeline` 末尾 **`validate_preprocessing_output`**（插值率、单位圆误差等，阈值见 `CFG.INTERP_*`, `UNIT_CIRCLE_ERR_MAX`）。

---

## 3. 第二章：两级聚类

**入口**：`chapter2_clustering.run_clustering_pipeline`（[chapter2_clustering.py](files/chapter2_clustering.py)）。

**边界**：**粗聚类、PCA、HDBSCAN、SSPD 矩阵、细聚类、质量分级、噪声阈值** 仅使用 **`df_train`**。  
**`df_val`** 仅用于 **`precompute_val_cluster_assignments`**，生成第三章训练所需的验证路由表。

### 3.0 聚类链在整体逻辑中的角色

- **为什么聚类**：港区多航道、多转向模式，单一全局模型难以兼顾；**分簇专家**可提高局部拟合。
- **为什么是两级**：粗聚类在 **压缩后的行为–空间特征** 上快速分大块；细聚类在 **几何 SSPD** 上区分形状相近但路径不同的子类。
- **为什么验证集也要「分配」**：推断时并不知道轨迹属于哪簇，只能用 **前缀** 与 **Medoid** 比对；若训练时用全验证集评所有模型会 **错配 scaler**，故用 Method B 预先固定每条验证轨迹对应的 `model_key`。

### 3.1 步骤 10：粗聚类特征与 PCA（§49.10）

**（1）12 维特征向量**（每轨迹一行，[compute_coarse_features](files/chapter2_clustering.py)）：

| 维 | 含义 |
|----|------|
| 0–1 | 净位移方向 `sin/cos(atan2(ΣΔx, ΣΔy))`（东向、北向与方案约定一致） |
| 2–3 | `SOG_ms` 均值、最大值 |
| 4–5 | 路径长度（步长之和）、点数 |
| 6–7 | 左/右转向签名（COG 差分加权，`TURN_THRESH_*`） |
| 8–11 | 起点、终点 UTM |

**（2）归一化与降维**：`fit_scaler_and_pca` — 剔除零方差列 → **MinMaxScaler**（仅在训练轨迹矩阵上 fit）→ **PCA**，取最小维度 K 使累积方差 ≥ `PCA_VAR_RATIO`（默认 0.9），且 K≥2。产出 `coarse_minmax_scaler.pkl`, `coarse_pca.pkl` 及 `degenerate_mask.npy`。

**数据流**：`df_train` → 按 `traj_id` 聚合 → `N×12` 矩阵 → `N×K` 的 `features_pca`。

### 3.2 步骤 11：HDBSCAN 粗聚类（§49.11）

- **输入**：`features_pca`，欧氏距离。
- **算法**：`hdbscan.HDBSCAN(..., metric="euclidean", cluster_selection_method="eom", cluster_selection_epsilon=eps_ref, prediction_data=True)`。
- **参数搜索**：`search_hdbscan_params` 在候选网格上搜索，使簇数落在 \[`HDBSCAN_N_COARSE_MIN`, `HDBSCAN_N_COARSE_MAX`\]，噪声比例在 \[`HDBSCAN_NOISE_MIN`, `HDBSCAN_NOISE_MAX`\] 附近。
- **小簇合并**：`merge_small_coarse_clusters` 将训练轨迹数 &lt; `COARSE_MIN_TRAIN_TRAJS` 的簇合并到邻近簇（实现里基于特征空间距离）。

### 3.3 步骤 11.5：粗簇 SSPD 矩阵与 Medoid（§49.12）

- **SSPD 定义**（[compute_sspd](files/chapter2_clustering.py)）：  
  \(\mathrm{SSPD}(T_1,T_2)=\frac{1}{2}[\mathrm{SPD}(T_1\rightarrow T_2)+\mathrm{SPD}(T_2\rightarrow T_1)]\)  
  其中 \(\mathrm{SPD}(A\rightarrow B)\) 为 **A 上每个采样点到折线 B 的最短距离** 的平均（单向）。对称、在 UTM 米制下与 DBSCAN 的 ε 同单位。
- **矩阵规模**：`N &lt; 500` 全内存；`500–2000` memmap；`N ≥ 2000` 用 **起点欧氏距离 Top-K** 近似填充（`SSPD_APPROX_TOPK`），再对称化。
- **Medoid**：簇内使 **与其他点 SSPD 之和最小** 的轨迹；保存 **`medoid_prefix_C{c}.npy`**（前缀长度与推断一致，受 `MEDOID_PREFIX_RATIO` 等约束）。

### 3.4 步骤 12：细聚类 DBSCAN（§49.13）

- **输入**：单个粗簇内轨迹的 **预计算 SSPD 矩阵**（对称、非负，对角为 0）。
- **算法**：`sklearn.cluster.DBSCAN(metric='precomputed', eps=ε, min_samples=MinPts)`。
- **参数选择**：在 \[`FINE_EPS_LB_M`, `FINE_EPS_UB_M`\] 与 `min_samples` 网格上搜索，约束细簇数 ∈ \[`FINE_N_SUBCLUSTERS_MIN`, `FINE_N_SUBCLUSTERS_MAX`\]、噪声比例 ∈ \[`FINE_NOISE_MIN`, `FINE_NOISE_MAX`\]，并以 **轮廓系数**（`metric='precomputed'`）择优。

### 3.5 步骤 13：细簇 Medoid 与样本质量（§49.14）

- **Medoid**：每细簇保存 **`medoid_fine_C{c}_F{f}_prefix.npy`** 等，供推断时 SSPD。
- **质量分级**（`grade_sample_quality`）：相对细簇 Medoid 的 SSPD 分布设 **Q75 / Q95**（`QUALITY_Q_HIGH`, `QUALITY_Q_MED`）：  
  - 高质量：权重 `QUALITY_W_HIGH`；  
  - 中等：权重 `QUALITY_W_MED`；  
  - 离群：可 **不参与** 常规训练（由 `TrajectoryWindowDataset` 权重与训练循环实现）。

### 3.6 步骤 14：推断噪声阈值（§49.15）

- **目的**：区分「与任一粗簇 Medoid 前缀都 **不像**」的轨迹，推断时 **直接 CV**，避免乱入某专家模型。
- **计算**（[compute_coarse_assignment_noise_threshold](files/chapter2_clustering.py)）：对 **每条训练轨迹** 取 **前 `L_in` 步** UTM（与推断一致，**不得用全长轨迹**——否则 SSPD 偏小、阈值过低，见函数注释 N10），计算到 **各粗簇 Medoid 前缀** 的 SSPD，取 **最小值**；在所有训练轨迹上得到分布，令  
  **`noise_threshold_2sigma = mean(min_sspd) + 2 * std(min_sspd)`**  
  写入 `coarse_assignment_meta.json`。第四章 `_route_trajectory` 将该阈值与 **最佳粗簇距离** 比较。

### 3.7 步骤 15：验证集 Method B（§49.16）

- **输入**：`df_val`，磁盘上的粗/细 Medoid 与阈值。
- **输出**：`val_cluster_assignments.json`：每条验证 `traj_id` → `coarse_id`, `fine_id`, `model_key`, `scaler_key` 或 `cv_fallback`。
- **逻辑概要**：与测试集 `_route_trajectory` 同族（前缀 SSPD → 粗簇 → 噪声阈值 → 细簇或 `C{c}_global`）。

---

## 4. 第三章：逐簇归一化与 GRU 训练

**入口**：`chapter3_model_training.run_chapter3_pipeline`（[chapter3_model_training.py](files/chapter3_model_training.py)）。

### 4.1 步骤 16：逐簇归一化（§49.17）

- **对象**：每个 **细簇**（轨迹数 ≥ `FINE_MIN_TRAIN_TRAJS`，默认 30；trial 模式 5）与每个 **粗簇全体**（`C{c}_global`）。
- **规则**（[fit_cluster_scaler](files/chapter3_model_training.py)）：
  - `delta_x_m`, `delta_y_m`, `sin_COG`, `cos_COG`：**Z-score**（μ, σ 写入 JSON）；
  - `SOG_ms`：**MinMax** 到 \[0,1\]，**上界为训练集该簇最大 SOG_ms**，下界固定 0。
- **输出列**（[normalize_features](files/chapter3_model_training.py)）：在原列之外新增  
  `delta_x_m_norm`, `delta_y_m_norm`, `SOG_ms_norm`, `sin_COG_norm`, `cos_COG_norm`。

### 4.2 步骤 17：模型与训练（§49.18）

**（1）模型结构**：[TrajectorySeq2Seq](files/chapter3_model_training.py) — 两层 GRU **Encoder** + **Decoder**；解码器逐步预测 **未来 `L_out` 步** 的 **归一化位移增量** `(Δx_norm, Δy_norm)`。隐藏维度由 `select_hidden_units` 根据 **该簇训练轨迹条数** 取 64 或 128（`D_H_SMALL`, `D_H_LARGE`, `FINE_SMALL_THRESH`）。

**（2）滑动窗口数据集**（[TrajectoryWindowDataset](files/chapter3_model_training.py)）：

- 对每条轨迹，在 **归一化后的表** 上取长度 `T`，若 `T &lt; L_in + L_out` 则跳过。
- 窗口数：`n_windows = (T - L_in - L_out) // stride + 1`（默认 `stride=1`）。
- **输入张量 X**：形状 **`(L_in, 5)`**，列为  
  `[delta_x_m_norm, delta_y_m_norm, SOG_ms_norm, sin_COG_norm, cos_COG_norm]`。
- **目标张量 Y**：形状 **`(L_out, 2)`**，为 **未来段** 的 `delta_x_m_norm`, `delta_y_m_norm`（与输入同一归一化空间）。
- **Decoder 初始状态依赖**（§P1-E）：`s_0` 取 **历史窗口最后一个时间步的归一化位移** `(delta_x_m_norm, delta_y_m_norm)`，与推断 `predict_single_window_gru` 一致。
- **UTM**：存储窗口在历史 **最后一时刻** 的 `(x_m,y_m)`，供验证/测试时 **反归一化并累加** 得到预测轨迹。

**（3）损失**（[compute_joint_loss](files/chapter3_model_training.py)）：

- **增量 MSE**：对所有 batch、所有预测步的 `(pred - target)²` 求平均。
- **位置辅助项**：对 **累积误差** `cumsum(pred - target)` 的范数加权（权重 `LAMBDA_POS`，默认 0.3），减轻「逐步误差抵消但整体跑偏」。

**（4）Teacher Forcing**：训练时 `tf_ratio` 随 epoch 衰减（`TF_INIT`, `TF_HOLD_EPOCHS`, `TF_DECAY_PER_EPOCH`, `TF_ZERO_FROM_EPOCH`）；**验证 ADE** 使用 **`_eval_ade_tf0`**（TF=0），与部署一致。

**（5）验证集路由**（[run_training_pipeline](files/chapter3_model_training.py)）：

- **细簇模型 `C{c}_F{f}`**：验证集中 **仅** `val_cluster_assignments[traj_id]["model_key"] == "C{c}_F{f}"` 的轨迹参与该模型的验证指标。
- **粗簇 `C{c}_global`**：该 **粗簇 id** 在验证集上分配到的 **全部轨迹**（避免细簇 key 占满而 global 无 val）。

**（6）可选全局基线**：全训练集拟合 `scaler_global_baseline.json` 并训练单 GRU，供第四章对比。

---

## 5. 第四章：评估与验证

**入口**：`chapter4_evaluation.run_evaluation_pipeline`（[chapter4_evaluation.py](files/chapter4_evaluation.py)）。

### 5.1 测试集专家评估（§49.19）

- **粒度**：对 **每条测试轨迹** 的 **每个滑动窗口**（与训练相同 `L_in`, `L_out`, `stride`）单独：**路由 → 选模型 → 预测 → 算误差**。
- **路由**（[_route_trajectory](files/chapter4_evaluation.py)）：
  1. 用 UTM 前缀与每个粗簇 `medoid_prefix_C*.npy` 算 SSPD，取 **距离最小的粗簇**；
  2. 若最小距离 &gt; `coarse_assignment_meta` 中的噪声阈值 → **`cv_fallback`**；
  3. 否则在该粗簇内与细 Medoid 比较；若最优细簇训练样本数 ≥ `FINE_CLUSTER_MIN_SIZE` → **`C{c}_F{f}`**，否则 **`C{c}_global`**。
- **预测**：加载 `model_{key}.pt`（命名以代码为准），`tf_ratio=0`；`inverse_chain`：反归一化 → UTM 累加 → WGS84。
- **误差**：UTM 真值与预测均转 WGS84 后 **Haversine**，单位 **海里**（1852 m/nm）。
- **指标**（[compute_ade_fde](files/chapter4_evaluation.py)）：
  - **ADE**：所有窗口、所有 `L_out` 步误差的 **整体均值**；
  - **FDE**：每个窗口 **最后一步** 误差，再对窗口平均。

### 5.2 基线（§44）

| 基线 | 行为 |
|------|------|
| **CV** | 用窗口历史 **最后一步 UTM 位移** 外推 `L_out` 步（[predict_cv](files/chapter3_model_training.py)） |
| **NN History** | 在训练集 **所有前缀** 上找 SSPD 最近邻再延续（极慢，`RUN_NN_HISTORY_BASELINE` / CLI） |
| **全局 GRU** | 单模型 + `scaler_global_baseline.json` |

### 5.3 健全性与后处理（§45–§48）

- **§45** `validate_preprocessing_sanity`：插值比例、单位圆误差等。
- **§46** `validate_clustering_sanity`：标签、元数据、磁盘文件一致性。
- **§47** 训练阶段健全性（如 checkpoint、ADE 合理性）。
- **§48** 可选 **后处理聚类验证**（`run_postprocessing=True`），使用 `R_VALID_HIGH`, `R_VALID_MED` 等。

---

## 6. 运行方式与产物路径

- **命令**（工作目录一般为 `files/`）：  
  `python run_pipeline.py --mode trial|full|eval`  
  可选 `--skip-preprocess`, `--skip-cluster`, `--skip-train`, `--skip-nn-baseline`, `--no-tee` 等（见 [run_pipeline.py](files/run_pipeline.py) 文档串与 `argparse`）。
- **典型产物**：
  - `outputs/preprocessing/*.parquet`
  - `outputs/clustering/`（`hdbscan_model.pkl`, `coarse_labels.npy`, `sspd_matrix_*`, `*_meta.json`, `val_cluster_assignments.json` 等）
  - `outputs/models/`（`scaler_*.json`, `*.pt`, `training_summary.json`）
  - `outputs/evaluation/`（评估 JSON/日志）
  - `outputs/logs/`, `outputs/pipeline.log`

---

## 7. 设计要点小结

1. **防泄露**：MMSI 级划分；聚类与 scaler **仅用 train**；验证路由来自聚类阶段 Method B。
2. **度量一致**：聚类/路由在 **UTM 米**；报告指标在 **WGS84 球面距离（海里）**。
3. **层次路由**：粗簇 → 细簇或粗簇 global → CV，与「先行为分块、再几何细分、再兜底」一致。
4. **可调性**：绝大多数阈值在 [config.py](files/config.py)，改一处即可全局生效。

---

## 附录 A：`run_full_pipeline` 函数级调用关系

```
run_full_pipeline (run_pipeline.py)
├── run_preprocessing_pipeline
│   ├── load_all_data_parquet_first → validate_and_convert_mmsi → filter_* → handle_ais_special_codes
│   ├── project_to_utm → detect_mmsi_collisions
│   ├── sort_by_mmsi_time → assign_trajectory_ids
│   ├── detect_and_remove_mooring_* → reassign_trajectory_ids_after_mooring → filter_short_segments
│   ├── encode_cog_circular → resample_all_trajectories → renormalize_sincos_to_unit_circle → apply_dropna_and_subseg
│   ├── construct_5d_features → split_dataset_by_mmsi → validate_preprocessing_output
│   └── Parquet 写出 train/val/test
├── run_clustering_pipeline
│   ├── compute_coarse_features → fit_scaler_and_pca
│   ├── search_hdbscan_params → run_coarse_clustering → merge_small_coarse_clusters
│   ├── compute_coarse_cluster_sspd_and_medoid
│   ├── run_fine_clustering
│   ├── extract_fine_medoids → grade_sample_quality
│   ├── compute_coarse_assignment_noise_threshold
│   └── precompute_val_cluster_assignments
├── run_chapter3_pipeline
│   ├── fit_and_save_all_scalers
│   ├── run_training_pipeline → train_single_model（按 model_key 循环）
│   └── （可选）全局基线
└── run_evaluation_pipeline
    ├── validate_preprocessing_sanity → validate_clustering_sanity
    ├── evaluate_cv_baseline
    ├── （可选）build_training_prefix_database → evaluate_nn_history_baseline
    ├── evaluate_global_gru_baseline
    ├── evaluate_expert_models（_route_trajectory → predict_single_window_gru / predict_cv）
    └── （可选）后处理验证
```

---

## 附录 B：单窗口张量与文件依赖（速查）

| 项目 | 形状或内容 |
|------|------------|
| Encoder 输入 | `(batch, L_in, 5)`，`L_in=CFG.L_IN`（默认 10） |
| Decoder 目标 | `(batch, L_out, 2)`，`L_out=CFG.L_OUT`（默认 10） |
| `s_0` | `(batch, 2)`，历史最后一步归一化位移 |
| 粗簇路由 | `medoid_prefix_C{id}.npy`, `coarse_assignment_meta.json` |
| 细簇路由 | `medoid_fine_C*_*_prefix.npy`, `fine_cluster_meta.json` |
| 归一化 | `scaler_{model_key}.json` |

---

## 附录 C：关键 `CFG` 索引（默认值见 config）

| 主题 | 代表字段 |
|------|----------|
| 地理与投影 | `GEO_LAT_*`, `GEO_LON_*`, `EPSG_UTM11N` |
| 切段 | `SEG_TIME_BREAK_S`, `SEG_SPEED_BREAK_MS`, `SEG_SOFT_*` |
| 停泊 | `MOORING_*`, `MIN_SEG_POINTS`, `MIN_SEG_DURATION_S` |
| 重采样 | `RESAMPLE_STEP_S`, `RESAMPLE_TOL_S`, `MAX_INTERP_GAP`, `MIN_SUBSEG_POINTS` |
| 划分 | `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO` |
| 窗口 | `L_IN`, `L_OUT`, `WINDOW_STRIDE` |
| 聚类 | `PCA_VAR_RATIO`, `HDBSCAN_*`, `FINE_*`, `COARSE_MIN_TRAIN_TRAJS`, `FINE_MIN_TRAIN_TRAJS`, `MEDOID_PREFIX_RATIO` |
| 训练 | `NUM_EPOCHS`, `TF_*`, `LR`, `LAMBDA_POS`, `BATCH_SMALL`, `BATCH_LARGE` |
| 评估 | `RUN_NN_HISTORY_BASELINE`, `R_VALID_*` |

---

