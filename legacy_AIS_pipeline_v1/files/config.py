"""
config.py — 全局配置参数模块
=============================
集中管理 AIS 港口船舶轨迹预测管线中所有常量、阈值和路径。
修改任何超参数只需在此文件中更改，其余模块通过 from config import CFG 引用。

设计原则：
  - 所有魔数（magic numbers）在此文件注释中给出物理含义和来源依据
  - 方案章节号以 [§X.X] 形式标注，便于与方案文档对照
  - 不同运行环境（本地试运行 / 全量生产）只需切换 CFG.MODE
"""

from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple


# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent          # 代码目录 legacy_AIS_pipeline_v1/files/
LEGACY_BUNDLE_ROOT = ROOT_DIR.parent                     # legacy_AIS_pipeline_v1/（文档+缓存+本代码包）
PROJECT_ROOT  = LEGACY_BUNDLE_ROOT.parent                # 仓库根（与 datasets 同级）
DATA_DIR      = PROJECT_ROOT / "datasets"                # 原始数据目录（支持 Parquet / CSV / ZIP）
# CSV/ZIP 首次转换的 Parquet 缓存：与代码同置于 legacy_AIS_pipeline_v1/ 下，长名称便于识别
PARQUET_CACHE_DIR = (
    LEGACY_BUNDLE_ROOT
    / "【AIS】Parquet预处理缓存_ZIP与CSV自动转换_可删但重跑耗时长"
)
OUTPUT_DIR    = ROOT_DIR / "outputs"                   # 中间产物与最终输出
CLUSTER_DIR   = OUTPUT_DIR / "clustering"               # 聚类结果（与 run_pipeline 一致）
MODEL_DIR     = OUTPUT_DIR / "models"                   # 模型权重存放目录
LOG_DIR       = OUTPUT_DIR / "logs"                     # 训练日志目录

# 自动创建所有必要目录
for _d in [DATA_DIR, PARQUET_CACHE_DIR, OUTPUT_DIR, CLUSTER_DIR, MODEL_DIR, LOG_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# 全局配置数据类
# ──────────────────────────────────────────────
@dataclass
class Config:
    """
    所有可调超参数的集中定义。
    修改时请同步更新注释中的物理含义，保持文档与代码一致。
    """

    # ── 运行模式 ──────────────────────────────
    MODE: str = "trial"          # "trial"（三天试运行）/ "full"（全量两年）
    SEED: int = 42               # 全局随机种子，保证可复现性

    # ── 数据读取 [§1.1–1.4] ──────────────────
    # 必须保留的最低字段集合，MMSI 以字符串方式读入
    REQUIRED_COLS: List[str] = field(default_factory=lambda: [
        "MMSI", "BaseDateTime", "LAT", "LON",
        "SOG", "COG", "Heading", "Status",
        "VesselType", "TransceiverClass",
    ])
    # pandas read_csv / Parquet 读取时的 dtype 约定，防止自动类型推断带来的精度损失
    READ_DTYPES: dict = field(default_factory=lambda: {
        "MMSI":            str,      # [§1.2] 字符串读入，保留前导零
        "LAT":             "float64",
        "LON":             "float64",
        "SOG":             "float32",
        "COG":             "float32",
        "Heading":         "float32",
        "VesselType":      "Int16",  # 可空整数，避免缺失值解析失败
        "Status":          "Int8",
        "TransceiverClass": str,
    })
    # 原始 CSV/ZIP → Parquet 缓存时的并行进程数；1 为串行。过大易占满内存（每进程处理一个整包）。
    # 环境变量 AIS_PREPROCESS_CACHE_WORKERS 可覆盖（正整数），便于临时调参而无需改代码。
    PREPROCESS_CACHE_MAX_WORKERS: int = field(
        default_factory=lambda: max(1, min(8, (os.cpu_count() or 4)))
    )
    # 仅 Python 3.11+：子进程每处理若干任务后重建，减轻长时间批量转换的内存占用；0 表示关闭。
    PREPROCESS_CACHE_MAX_TASKS_PER_CHILD: int = 24
    # ZIP→Parquet 遇 OSError EBADF (errno 9) 时的单任务重试次数（含首次尝试）。
    PREPROCESS_CACHE_EBADF_RETRIES: int = 5

    # ── MMSI 校验 [§1.2] ─────────────────────
    MMSI_LEN: int = 9            # 合法 MMSI 长度严格为 9 位
    MMSI_MIN: int = 200_000_000  # ITU MMSI 分配下界 [§5.5]
    MMSI_MAX: int = 776_000_000  # ITU MMSI 分配上界 [§5.5]

    # ── 船型过滤 [§3.1] ──────────────────────
    VESSEL_TYPE_MIN: int = 70    # 货船编码下界（含）
    VESSEL_TYPE_MAX: int = 89    # 油船编码上界（含），覆盖 70–89

    # ── AIS 协议特殊编码值 [§4] ──────────────
    AIS_LAT_UNAVAIL: float = 91.0    # 纬度不可用，删除整行
    AIS_LON_UNAVAIL: float = 181.0   # 经度不可用，删除整行
    AIS_SOG_UNAVAIL: float = 102.3   # 速度不可用，设为 NaN（不删行）
    AIS_COG_NORTH:   float = 360.0   # COG 正北等价值，归零为 0.0
    AIS_HEADING_UNAVAIL: int = 511   # 船首向不可用，设为 NaN
    AIS_STATUS_UNDEF:    int = 15    # 航行状态未定义，设为 NaN

    # ── 物理合法范围 [§5] ────────────────────
    LAT_MIN: float = -90.0
    LAT_MAX: float = 90.0
    LON_MIN: float = -180.0
    LON_MAX: float = 180.0
    COG_MIN: float = 0.0
    COG_MAX: float = 360.0   # 不含 360（已在 §4.3 归零为 0）
    SOG_MIN: float = 0.0
    SOG_MAX: float = 25.0    # LA/LB 港区货船实际运营速度上限（节）

    # ── 地理边界过滤 [§6] ────────────────────
    # 覆盖 Long Beach / 洛杉矶港口及外海近岸水域
    GEO_LAT_MIN: float = 33.50
    GEO_LAT_MAX: float = 33.90
    GEO_LON_MIN: float = -118.50
    GEO_LON_MAX: float = -117.80

    # ── 坐标系投影 [§8] ──────────────────────
    EPSG_WGS84: int = 4326    # 源坐标系：WGS84 地理坐标
    EPSG_UTM11N: int = 32611  # 目标坐标系：UTM Zone 11N（LA/LB 港区）

    # ── MMSI 碰撞检测 [§9] ───────────────────
    COLLISION_SPEED_THRESH_MS: float = 80.0   # 隐含速度超过 80 m/s 判为碰撞
    COLLISION_TIME_MAX_S: float = 3600.0       # 仅在时间差 ≤ 1 小时的相邻点对上检测

    # ── 四层切段条件 [§11] ───────────────────
    SEG_TIME_BREAK_S: float = 3600.0    # 第一层：绝对时间断裂（1 小时）
    SEG_SPEED_BREAK_MS: float = 25.0    # 第二层：坐标跳变速度上限（m/s，≈48.6 节）
    SEG_SOFT_BREAK_MIN_S: float = 600.0  # 第四层：软断口下界（10 分钟）
    SEG_SOFT_BREAK_MAX_S: float = 3600.0 # 第四层：软断口上界（1 小时）

    # ── 停泊检测 [§12] ───────────────────────
    MOORING_STATUS_SET: set = field(default_factory=lambda: {1, 5, 6})
    # AIS Status: 1=锚泊, 5=系泊, 6=搁浅
    MOORING_SOG_THRESH_KN: float = 1.0   # 低速阈值（节），大型商船静止时仍可能读 0.1–0.8 节
    MOORING_MIN_CONSEC_PTS: int = 5       # SOG < 阈值需连续至少 5 个点
    MOORING_WINDOW_S: float = 600.0       # 空间位移极差检验窗口（秒）
    MOORING_DISP_THRESH_M: float = 200.0  # 窗口内位移极差上限（米），对应锚链摆动最大幅度

    # ── 残段过滤 [§12.6] ─────────────────────
    MIN_SEG_POINTS: int = 30       # 最少点数（停泊剔除后）
    MIN_SEG_DURATION_S: float = 600.0  # 最短持续时长（秒）

    # ── COG 圆周编码 [§13] ───────────────────
    # 转换在重采样前执行，原始 COG 列保留至转向签名计算（§23）完成后再删除

    # ── 重采样 [§14–15] ──────────────────────
    RESAMPLE_STEP_S: int = 120       # 目标重采样步长（秒）
    RESAMPLE_TOL_S: int = 60         # 查找真实观测点的容忍范围（±60 秒）
    MAX_INTERP_GAP: int = 2          # 最多连续插值格数，超过则保留 NaN
    MIN_SUBSEG_POINTS: int = 20      # sub_seg 子段最小有效点数（对应 40 分钟连续轨迹）
    SUBSEG_TIME_THRESH_S: int = 180  # 内部时间跳跃检测阈值（正常 120s，异常 240s，取中值 180s）
    # 重采样并行：1=串行；>1 或 -1（joblib 用全部核）可显著加速全量预处理
    RESAMPLE_N_JOBS: int = 1

    # ── sin/cos 单位圆重归一化 [§16] ─────────
    UNIT_CIRCLE_EPS: float = 1e-6    # 防止模长接近零时除法溢出的下界

    # ── 5 维特征 [§17] ───────────────────────
    SOG_MS_FACTOR: float = 0.514444  # 节 → 米/秒换算系数（1 节 = 0.514444 m/s）

    # ── 数据集划分 [§18] ─────────────────────
    TRAIN_RATIO: float = 0.70
    VAL_RATIO:   float = 0.15
    TEST_RATIO:  float = 0.15

    # ── 滑动窗口 [§34] ───────────────────────
    L_IN:  int = 10   # 历史输入步长（对应 20 分钟观测）
    L_OUT: int = 10   # 预测步长（对应未来 20 分钟预测）
    WINDOW_STRIDE: int = 1  # 滑动步幅（相邻窗口差 1 步）

    # ── 聚类特征 [§22–24] ────────────────────
    # 转向签名权重分档 [§23.3]
    TURN_WEIGHT_MAJOR: float = 1.00   # 幅度 > 15°
    TURN_WEIGHT_MINOR: float = 0.25   # 5° < 幅度 ≤ 15°
    TURN_WEIGHT_ZERO:  float = 0.00   # 幅度 ≤ 5°（过滤微小方向抖动）
    TURN_THRESH_MAJOR: float = 15.0   # 显著转向幅度阈值（度）
    TURN_THRESH_MINOR: float = 5.0    # 小转向幅度阈值（度）

    # PCA 方差解释阈值 [§24.3]
    PCA_VAR_RATIO: float = 0.90       # 保留解释 90% 方差所需的最小主成分数
    # 粗聚类特征在 MinMax 前按列 Winsorize（单侧尾部百分比，0=关闭）[§24.2]
    COARSE_WINSORIZE_TAIL_PCT: float = 1.5
    # 粗聚类 12 维特征中 UTM 空间大数值维（start/end x,y）索引，先做标准化再 MinMax。
    COARSE_SPATIAL_FEATURE_IDXS: Tuple[int, int, int, int] = (8, 9, 10, 11)
    COARSE_SPATIAL_STD_EPS: float = 1e-6
    # PCA 使用 randomized SVD，减轻病态协方差下的 overflow 告警
    COARSE_PCA_SVD_SOLVER: str = "randomized"

    # ── 粗聚类 HDBSCAN [§25] ─────────────────
    HDBSCAN_NOISE_MIN: float = 0.05   # 噪声比例下限
    HDBSCAN_NOISE_MAX: float = 0.40   # 噪声比例上限
    HDBSCAN_N_COARSE_MIN: int = 5     # 期望最少粗簇数
    HDBSCAN_N_COARSE_MAX: int = 10    # 期望最多粗簇数
    HDBSCAN_KDIST_K: int = 5          # k-distance 图中的 k 值

    # ── SSPD 矩阵规模控制 [§21.6] ────────────
    SSPD_MEM_THRESH_SMALL: int = 500   # N < 500：numpy 内存存储
    SSPD_MEM_THRESH_MED: int = 2000    # 500 ≤ N < 2000：memmap 磁盘存储
    SSPD_APPROX_TOPK: int = 50         # N ≥ 2000：近似 Top-50 候选

    # ── SSPD 精确矩阵并行填充 [A-Plus / §21.6] ─
    # 仅影响 _fill_sspd_full（N < SSPD_MEM_THRESH_MED）；不改变 compute_sspd 定义。
    SSPD_N_JOBS: int = field(
        default_factory=lambda: max(1, min(8, (os.cpu_count() or 2) - 1))
    )
    SSPD_PAIR_CHUNK_SIZE: int = 10000  # 每块无序对 (i,j) 数量；可调以平衡调度与 IPC
    SSPD_PARALLEL_BACKEND: str = "loky"  # joblib: loky | threading | multiprocessing
    SSPD_ENABLE_PARALLEL: bool = True  # False 时始终串行，便于对照实验

    # ── 细聚类 DBSCAN [§27] ──────────────────
    FINE_EPS_LB_M: float = 200.0       # ε 下界（米），两艘大型货船中轴线间距
    FINE_EPS_UB_M: float = 2000.0      # ε 上界（米），同一主航路偏离最大幅度
    FINE_NOISE_MIN: float = 0.05
    FINE_NOISE_MAX: float = 0.30
    FINE_N_SUBCLUSTERS_MIN: int = 2
    FINE_N_SUBCLUSTERS_MAX: int = 4

    # ── 小簇退化阈值 [§28.4, §34.4] ─────────
    COARSE_MIN_TRAIN_TRAJS: int = 20   # 粗簇最小训练轨迹数（否则合并到最近邻粗簇）
    FINE_MIN_TRAIN_TRAJS:   int = 30   # 细簇最小训练轨迹数（否则退化到粗簇通用模型）

    # ── 推断簇分配 [§32] ─────────────────────
    MIN_PREFIX_STEPS: int = 10         # 执行 SSPD 分配的最小前缀步数（对应 20 分钟观测）

    # ── 样本质量分级 [§31] ───────────────────
    QUALITY_Q_HIGH: float = 0.75       # 高质量：SSPD ≤ Q75，权重 1.0
    QUALITY_Q_MED:  float = 0.95       # 次要：Q75 < SSPD ≤ Q95，权重 0.4
    QUALITY_W_HIGH: float = 1.0
    QUALITY_W_MED:  float = 0.4
    # SSPD > Q95 为离群样本，排除出常规训练集

    # ── GRU 模型架构 [§35–37] ────────────────
    INPUT_DIM:   int = 5     # Encoder 输入维度（5 维特征向量）
    OUTPUT_DIM:  int = 2     # Decoder 输出维度（Δx_m_norm, Δy_m_norm）
    # 隐藏单元数根据细簇训练轨迹数动态设置 [§35.2]
    D_H_TINY: int = 64       # < FINE_MIN_TRAIN_TRAJS 的兜底隐藏维（避免配置缺失崩溃）
    D_H_SMALL: int = 64      # 30–60 条轨迹的细粒度簇
    D_H_LARGE: int = 128     # > 60 条轨迹的簇（含粗簇通用模型）
    FINE_SMALL_THRESH: int = 60  # 区分小/大模型的轨迹数分界
    GRU_DROPOUT: float = 0.2     # 两层 GRU 之间的 Dropout [§35.2]
    GRU_NUM_LAYERS: int = 2      # GRU 堆叠层数

    # ── 损失函数 [§38] ───────────────────────
    LAMBDA_POS: float = 0.3   # 辅助位置损失权重 λ，初始值 0.3，上限建议 0.5

    # ── 训练超参数 [§39] ─────────────────────
    NUM_EPOCHS: int = 55              # 大簇默认训练轮次
    # 小簇（n_train < SMALL_CLUSTER_MAX_TRAJS_FOR_LONG_TRAIN）使用更长训练上限
    NUM_EPOCHS_SMALL: int = 90
    SMALL_CLUSTER_MAX_TRAJS_FOR_LONG_TRAIN: int = 500
    # 真实启用早停：大簇耐心值 10-15；小簇更长训练下给予更高耐心值
    EARLY_STOP_PATIENCE: int = 15
    EARLY_STOP_PATIENCE_SMALL: int = 20
    TF_INIT: float = 1.0             # Teacher Forcing 初始比例
    # 前若干 epoch 保持较高 TF（≥0.5），与 chapter3 train_single_model 中衰减公式配套
    TF_HOLD_EPOCHS: int = 10         # 应小于 TF_ZERO_FROM_EPOCH
    TF_DECAY_PER_EPOCH: float = 0.0125 # 每 epoch 线性衰减量（hold 后约在 epoch 50 降至 0）
    TF_ZERO_FROM_EPOCH: int = 50     # 从该 epoch 起强制 TF=0（此前线性段可能已提前降至 0）
    LR: float = 5e-4                 # Adam 学习率
    # 学习率调度（推荐在 TF 逐步衰减阶段启用，抑制后期过拟合）
    ENABLE_LR_SCHEDULER: bool = True
    LR_SCHED_FACTOR: float = 0.5
    LR_SCHED_PATIENCE: int = 4
    LR_SCHED_THRESHOLD: float = 1e-4
    LR_SCHED_MIN_LR: float = 1e-6
    BATCH_SMALL: int = 32            # 30–60 条轨迹的小模型 batch size
    BATCH_LARGE: int = 64            # > 60 条轨迹的大模型 batch size
    GRAD_CLIP_NORM: float = 1.0      # 梯度裁剪 L2 范数上限，防止梯度爆炸
    # 小簇迁移学习：优先复用全局 GRU 权重进行 fine-tune
    ENABLE_SMALL_CLUSTER_TRANSFER: bool = True
    TRANSFER_SMALL_CLUSTER_MAX_TRAJS: int = 500
    TRANSFER_REQUIRE_DH_MATCH: bool = True
    # DataLoader 预取进程数；0=主进程加载；mac 上若异常可改 0
    DATALOADER_NUM_WORKERS: int = field(
        default_factory=lambda: max(0, min(4, (os.cpu_count() or 8) - 1))
    )

    # ── 后处理聚类验证 [§48] ─────────────────
    R_VALID_HIGH: float = 0.80       # 高置信度阈值
    R_VALID_MED:  float = 0.50       # 中等置信度阈值

    # ── 第四章 §44.2 NN History 基线 ─────────
    # True：对每个测试窗口暴力扫描训练集全部前缀（SSPD），数据大时极慢；False：跳过该基线
    RUN_NN_HISTORY_BASELINE: bool = False  # 全量数据下极慢，需时改 True 或 CLI 关 skip

    # ── 健全性验证节点阈值 [§19, §45–47] ────
    INTERP_RATE_TARGET: float = 0.10  # 插值比例优良目标
    INTERP_RATE_MAX:    float = 0.30  # 插值比例宽松下限（超过则需增大步长）
    UNIT_CIRCLE_ERR_MAX: float = 1e-4 # sin²+cos²-1 均值上限
    MOORING_REMOVAL_MIN_RATE: float = 0.50  # 停泊剔除率最低要求
    COLLISION_RATE_MAX: float = 0.05  # MMSI 碰撞比例上限

    # ── 预处理验证节点 [§19.1] 插值策略 ────
    # 若插值率 > INTERP_RATE_MAX，需把 RESAMPLE_STEP_S 提升至以下候选值
    RESAMPLE_STEP_FALLBACK: List[int] = field(default_factory=lambda: [180, 240])

    # ── Medoid 前缀比例 [§30.2] ──────────────
    MEDOID_PREFIX_RATIO: float = 0.5  # medoid 前缀取前 50% 的时间步

    # ── 路径字段（模块级路径也挂载到 Config，方便 chapter3/4 统一通过 CFG 访问）──
    DATA_DIR:          object = None  # 由 __post_init__ 填充，类型为 Path
    PARQUET_CACHE_DIR: object = None  # CSV/ZIP→Parquet 缓存根目录（仓库根下醒目文件夹）
    OUTPUT_DIR:        object = None
    CLUSTER_DIR:       object = None  # 与模块常量 CLUSTER_DIR 同步

    # ── 专家训练验证与评估回退 ─────────────────────────────────────────────
    USE_WINDOW_ALIGNED_EXPERT_VAL: bool = True
    # 分簇评估：global_gru=噪声拒识(cv_fallback)、缺模型/缺 scaler 时主链路优先全局混合 GRU；cv=上述情况仍用 CV
    EXPERT_MISSING_FALLBACK: str = "global_gru"

    # ── 运行模式标志（run_pipeline.py 动态切换）────────────────────────────
    TRIAL_MODE: bool = False   # True = 试运行，由 run_pipeline 设置

    def __post_init__(self):
        """将模块级路径同步到 Config 实例字段。"""
        if self.DATA_DIR is None:
            self.DATA_DIR = DATA_DIR
        if self.PARQUET_CACHE_DIR is None:
            self.PARQUET_CACHE_DIR = PARQUET_CACHE_DIR
        if self.OUTPUT_DIR is None:
            self.OUTPUT_DIR = OUTPUT_DIR
        if self.CLUSTER_DIR is None:
            self.CLUSTER_DIR = CLUSTER_DIR

    # ── 别名属性（兼容 chapter3/4 中使用的字段名）──────────────────────────
    @property
    def FINE_CLUSTER_MIN_SIZE(self) -> int:
        """别名：FINE_MIN_TRAIN_TRAJS（细簇最小训练轨迹数）。"""
        return self.FINE_MIN_TRAIN_TRAJS

    @property
    def N_EPOCHS(self) -> int:
        """别名：NUM_EPOCHS（固定训练轮次）。"""
        return self.NUM_EPOCHS


# ── 单例对象，供所有模块 import ────────────────
CFG = Config()

# ── 模式相关的动态调整 ────────────────────────
if CFG.MODE == "trial":
    # 试运行模式下放宽部分约束以适应小数据量
    CFG.MIN_SEG_POINTS = 10
    CFG.FINE_MIN_TRAIN_TRAJS = 5
    CFG.COARSE_MIN_TRAIN_TRAJS = 3
