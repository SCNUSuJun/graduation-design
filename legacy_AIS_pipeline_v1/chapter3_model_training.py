"""
chapter3_model_training.py
==========================
第三章：分簇专家 GRU 模型训练
对应技术方案 §33–41 + §49.16–49.18

执行顺序（方案 §49）：
  步骤 16：逐簇归一化参数拟合（§33）
  步骤 17：训练细粒度专属模型 + 粗簇通用模型（§34–41）

注意：验证集簇分配（Method B）由 chapter2_clustering 在步骤 15 中统一计算，
      结果通过 run_pipeline.py 作为参数传入本模块，不在此重复实现。

关键设计约束（审计修复）：
  [P1-E] s_0 = 历史序列最后一步的归一化位移增量，而非全零向量
  [P2-G] 注意力使用 Encoder 第二（顶）层的时间步隐藏状态
  [P2-H] Decoder 逐层接收 Encoder 对应层的最终隐藏状态
  [N10]  验证集推断时必须使用 L_in=10 步前缀进行簇分配
"""

import json
import logging
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import CFG
from routing_protocol import ROUTING_SEG_DROPNA_COLS

# 日志由入口（如 run_pipeline）统一 basicConfig
logger = logging.getLogger("ch3_training")


# ══════════════════════════════════════════════════════════════════════════════
#  §33  逐簇独立归一化参数拟合
# ══════════════════════════════════════════════════════════════════════════════

def fit_cluster_scaler(
    traj_df: pd.DataFrame,
    cluster_traj_ids: List[str],
    high_quality_only: bool = True,
) -> Dict[str, float]:
    """
    为单个簇（细粒度或粗簇）拟合 5 维 GRU 输入归一化参数。

    归一化方案（§33.3–§33.5）：
      - Δx_m, Δy_m : Z-score（减均值除标准差）
      - SOG_ms      : MinMax，下界固定为 0，上界为训练集最大值
      - sin_COG     : Z-score
      - cos_COG     : Z-score

    参数
    ----
    traj_df          : 已含 traj_id, Δx_m, Δy_m, SOG_ms, sin_COG, cos_COG
                       及 interp_flag 的完整数据帧（训练集子集）
    cluster_traj_ids : 该簇的训练轨迹 ID 列表
    high_quality_only: 若 True，只使用含 interp_flag ∈ {0,1} 的点；
                       方案 §33.2 要求包含 interp_flag=0 和 =1（仅排除缺失点）

    返回
    ----
    scaler_params : dict，包含各维度的均值/标准差/最大值
    """
    # 提取该簇的训练数据点
    mask = traj_df["traj_id"].isin(set(cluster_traj_ids))
    if high_quality_only:
        # §33.2：只使用高质量点，interp_flag 0 和 1 均包含；
        # 实际上是排除缺失值（interp_flag 仅含 0/1，不含 NaN）
        mask = mask & traj_df["interp_flag"].isin([0, 1])
    subset = traj_df[mask].dropna(
        subset=["delta_x_m", "delta_y_m", "SOG_ms", "sin_COG", "cos_COG"]
    )

    if len(subset) < 10:
        logger.warning("簇数据点不足 10 个，归一化参数可能不可靠")

    dx = subset["delta_x_m"].values.astype(np.float64)
    dy = subset["delta_y_m"].values.astype(np.float64)
    sog = subset["SOG_ms"].values.astype(np.float64)
    sin_c = subset["sin_COG"].values.astype(np.float64)
    cos_c = subset["cos_COG"].values.astype(np.float64)

    def _zscore_params(arr: np.ndarray) -> Tuple[float, float]:
        mu = float(np.mean(arr))
        sigma = float(np.std(arr, ddof=0))
        if sigma < 1e-8:
            sigma = 1.0  # 防止除零
        return mu, sigma

    dx_mu, dx_sigma = _zscore_params(dx)
    dy_mu, dy_sigma = _zscore_params(dy)
    sin_mu, sin_sigma = _zscore_params(sin_c)
    cos_mu, cos_sigma = _zscore_params(cos_c)

    # SOG MinMax：下界固定 0，上界为训练集最大值（§33.4）
    sog_max = float(np.max(sog)) if len(sog) > 0 else 1.0
    if sog_max < 1e-8:
        sog_max = 1.0  # 全零 SOG 防护

    scaler_params = {
        "delta_x_m_mu": dx_mu,
        "delta_x_m_sigma": dx_sigma,
        "delta_y_m_mu": dy_mu,
        "delta_y_m_sigma": dy_sigma,
        "SOG_ms_max": sog_max,
        "sin_COG_mu": sin_mu,
        "sin_COG_sigma": sin_sigma,
        "cos_COG_mu": cos_mu,
        "cos_COG_sigma": cos_sigma,
        "n_points": int(len(subset)),
    }
    return scaler_params


def normalize_features(
    df: pd.DataFrame, scaler_params: Dict[str, float]
) -> pd.DataFrame:
    """
    将 5 维特征列原地归一化，新增 *_norm 列。

    不修改原始列，保留原始值供调试或反归一化使用。
    """
    df = df.copy()
    df["delta_x_m_norm"] = (
        df["delta_x_m"] - scaler_params["delta_x_m_mu"]
    ) / scaler_params["delta_x_m_sigma"]
    df["delta_y_m_norm"] = (
        df["delta_y_m"] - scaler_params["delta_y_m_mu"]
    ) / scaler_params["delta_y_m_sigma"]

    sog_max = scaler_params["SOG_ms_max"]
    df["SOG_ms_norm"] = df["SOG_ms"] / sog_max  # 下界固定为 0

    df["sin_COG_norm"] = (
        df["sin_COG"] - scaler_params["sin_COG_mu"]
    ) / scaler_params["sin_COG_sigma"]
    df["cos_COG_norm"] = (
        df["cos_COG"] - scaler_params["cos_COG_mu"]
    ) / scaler_params["cos_COG_sigma"]
    return df


# 滑动窗口有效行：须与 TrajectoryWindowDataset、_build_true_abs_utm_from_dataset 完全一致
TRAJ_WINDOW_DROPNA_SUBSET: Tuple[str, ...] = (
    "delta_x_m_norm",
    "delta_y_m_norm",
    "SOG_ms_norm",
    "sin_COG_norm",
    "cos_COG_norm",
    "x_m",
    "y_m",
)


def count_sliding_windows_routing_seg(
    traj_df: pd.DataFrame,
    traj_ids: List[str],
    l_in: int,
    l_out: int,
) -> int:
    """与推断路由一致的段 dropna 下统计滑动窗口数（用于 val/train 窗口比日志）。"""
    n = 0
    for tid in traj_ids:
        seg = traj_df[traj_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=list(ROUTING_SEG_DROPNA_COLS)).reset_index(drop=True)
        t = len(seg)
        if t >= l_in + l_out:
            n += (t - l_in - l_out) + 1
    return n


def denormalize_increments(
    dx_norm: np.ndarray,
    dy_norm: np.ndarray,
    scaler_params: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将归一化位移增量反归一化为 UTM 米制增量（§42.1）。
    dx_norm, dy_norm: shape (...,)
    """
    dx = dx_norm * scaler_params["delta_x_m_sigma"] + scaler_params["delta_x_m_mu"]
    dy = dy_norm * scaler_params["delta_y_m_sigma"] + scaler_params["delta_y_m_mu"]
    return dx, dy


def fit_and_save_all_scalers(
    train_df: pd.DataFrame,
    fine_cluster_meta: Dict,   # {coarse_id: {fine_id: {"traj_ids": [...], ...}}}
    coarse_cluster_meta: Dict, # {coarse_id: {"traj_ids": [...]}}
    output_dir: Path,
) -> Dict[str, Dict]:
    """
    步骤 16：为所有细粒度子簇和粗簇通用模型拟合归一化参数（§49.17）。

    文件命名（§33.6）：
      细粒度簇：scaler_C{c}_F{f}.json
      粗簇通用：scaler_C{c}_global.json

    返回
    ----
    all_scalers: {key → scaler_params}，key 形如 "C0_F1" 或 "C0_global"
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_scalers: Dict[str, Dict] = {}

    # ── 细粒度子簇归一化 ──────────────────────────────────────────────────
    for coarse_id, fine_clusters in fine_cluster_meta.items():
        for fine_id, meta in fine_clusters.items():
            traj_ids = meta.get("traj_ids", [])
            n = len(traj_ids)
            key = f"C{coarse_id}_F{fine_id}"
            if meta.get("degenerate_fallback"):
                logger.info(f"[Scaler] {key} 为细聚类退化占位，跳过独立 scaler")
                continue
            if n < CFG.FINE_CLUSTER_MIN_SIZE:
                # 轨迹数不足，不训练专属模型，不单独拟合归一化参数
                logger.info(f"[Scaler] {key} 轨迹数 {n} < {CFG.FINE_CLUSTER_MIN_SIZE}，跳过独立归一化")
                continue
            logger.info(f"[Scaler] 拟合 {key}（{n} 条轨迹）...")
            params = fit_cluster_scaler(train_df, traj_ids)
            all_scalers[key] = params
            out_path = output_dir / f"scaler_{key}.json"
            with open(out_path, "w") as f:
                json.dump(params, f, indent=2)
            logger.info(f"  → 保存 {out_path}")

    # ── 粗簇通用模型归一化 ────────────────────────────────────────────────
    for coarse_id, meta in coarse_cluster_meta.items():
        traj_ids = meta.get("traj_ids", [])
        key = f"C{coarse_id}_global"
        logger.info(f"[Scaler] 拟合 {key}（{len(traj_ids)} 条轨迹）...")
        params = fit_cluster_scaler(train_df, traj_ids, high_quality_only=True)
        all_scalers[key] = params
        out_path = output_dir / f"scaler_{key}.json"
        with open(out_path, "w") as f:
            json.dump(params, f, indent=2)
        logger.info(f"  → 保存 {out_path}")

    logger.info(f"[步骤 16] 归一化参数拟合完成，共 {len(all_scalers)} 个 scaler")
    return all_scalers


# ══════════════════════════════════════════════════════════════════════════════
#  §34  滑动窗口监督样本构造
# ══════════════════════════════════════════════════════════════════════════════

class TrajectoryWindowDataset(Dataset):
    """
    从轨迹数据帧中构造滑动窗口样本（§34）。

    输入 X : (L_in, 5) 归一化特征 [dx_norm, dy_norm, SOG_norm, sin_norm, cos_norm]
    目标 Y : (L_out, 2) 归一化增量 [dx_norm, dy_norm]
    UTM 起始坐标用于评估时的反向链路（不参与损失计算）。

    数据集同时存储每个窗口的：
      - 所属轨迹 ID（用于子集归属核查 §34.3）
      - 质量权重（high/secondary, §34.4）
      - 最后一步的归一化增量（用于 Decoder s_0 初始化, §P1-E）
      - 历史序列最后一步的 UTM 绝对坐标（用于评估时递推累加, §42.2）
    """

    def __init__(
        self,
        traj_df: pd.DataFrame,
        traj_ids: List[str],
        scaler_params: Dict[str, float],
        quality_map: Optional[Dict[str, str]] = None,  # traj_id → 'high'/'secondary'
        l_in: int = None,
        l_out: int = None,
        stride: int = 1,
        exclude_outlier: bool = True,
        allowed_window_starts: Optional[Dict[str, Set[int]]] = None,
    ):
        self.l_in = l_in or CFG.L_IN
        self.l_out = l_out or CFG.L_OUT
        self.stride = stride
        self.scaler_params = scaler_params

        self.X: List[np.ndarray] = []    # (L_in, 5) float32
        self.Y: List[np.ndarray] = []    # (L_out, 2) float32
        self.weights: List[float] = []   # 样本权重
        self.traj_ids_list: List[str] = []
        self.last_utm: List[np.ndarray] = []  # (2,) float64 起始 UTM 坐标

        if allowed_window_starts is not None:
            if stride != 1:
                raise ValueError("allowed_window_starts 仅支持 stride=1（与线上一致窗口索引）")
            self._build_routing_aligned_windows(
                traj_df, traj_ids, scaler_params, quality_map,
                allowed_window_starts, exclude_outlier,
            )
            return

        # 归一化
        norm_df = normalize_features(traj_df, scaler_params)
        n_outlier_skipped = 0

        for tid in traj_ids:
            seg = norm_df[norm_df["traj_id"] == tid].sort_values("BaseDateTime")
            seg = seg.dropna(subset=list(TRAJ_WINDOW_DROPNA_SUBSET)).reset_index(drop=True)

            T = len(seg)
            if T < self.l_in + self.l_out:
                continue  # 轨迹太短，无法生成窗口

            # 质量权重（§34.4）
            tier = quality_map.get(tid, "high") if quality_map else "high"
            if exclude_outlier and tier == "outlier":
                n_outlier_skipped += 1
                continue
            if tier == "high":
                w = CFG.QUALITY_W_HIGH
            elif tier == "secondary":
                w = CFG.QUALITY_W_MED
            else:
                w = CFG.QUALITY_W_MED if quality_map else 1.0

            # 构造 5 维特征矩阵
            feat_cols = [
                "delta_x_m_norm", "delta_y_m_norm",
                "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm",
            ]
            feat_arr = seg[feat_cols].values.astype(np.float32)   # (T, 5)
            target_arr = seg[["delta_x_m_norm", "delta_y_m_norm"]].values.astype(np.float32)  # (T, 2)
            utm_x = seg["x_m"].values.astype(np.float64)
            utm_y = seg["y_m"].values.astype(np.float64)

            n_windows = (T - self.l_in - self.l_out) // self.stride + 1
            for i in range(n_windows):
                start = i * self.stride
                in_end = start + self.l_in
                out_end = in_end + self.l_out

                self.X.append(feat_arr[start:in_end])        # (L_in, 5)
                self.Y.append(target_arr[in_end:out_end])    # (L_out, 2)
                self.weights.append(w)
                self.traj_ids_list.append(tid)
                # UTM 起始坐标取历史序列最后一步（§42.2）
                self.last_utm.append(
                    np.array([utm_x[in_end - 1], utm_y[in_end - 1]], dtype=np.float64)
                )

        if n_outlier_skipped > 0:
            logger.info(
                f"[Dataset] 过滤离群轨迹 {n_outlier_skipped} 条（tier='outlier'）"
            )

    def _build_routing_aligned_windows(
        self,
        traj_df: pd.DataFrame,
        traj_ids: List[str],
        scaler_params: Dict[str, float],
        quality_map: Optional[Dict[str, str]],
        allowed_window_starts: Dict[str, Set[int]],
        exclude_outlier: bool,
    ) -> None:
        """与 evaluate_expert_models 相同的 ROUTING_SEG 段上，仅保留指定起点窗口。"""
        raw_feat_cols = [
            "delta_x_m", "delta_y_m", "SOG_ms", "sin_COG", "cos_COG",
        ]
        norm_feat_cols = [
            "delta_x_m_norm", "delta_y_m_norm",
            "SOG_ms_norm", "sin_COG_norm", "cos_COG_norm",
        ]
        for tid in traj_ids:
            starts = allowed_window_starts.get(tid)
            if not starts:
                continue
            tier = quality_map.get(tid, "high") if quality_map else "high"
            if exclude_outlier and tier == "outlier":
                continue
            if tier == "high":
                w = CFG.QUALITY_W_HIGH
            elif tier == "secondary":
                w = CFG.QUALITY_W_MED
            else:
                w = CFG.QUALITY_W_MED if quality_map else 1.0

            seg = traj_df[traj_df["traj_id"] == tid].sort_values("BaseDateTime")
            seg = seg.dropna(subset=list(ROUTING_SEG_DROPNA_COLS)).reset_index(drop=True)
            t = len(seg)
            if t < self.l_in + self.l_out:
                continue
            utm_x = seg["x_m"].values.astype(np.float64)
            utm_y = seg["y_m"].values.astype(np.float64)

            for i in sorted(starts):
                in_end = i + self.l_in
                out_end = in_end + self.l_out
                if out_end > t:
                    continue
                raw_in = seg.iloc[i:in_end][raw_feat_cols].copy()
                norm_in = normalize_features(raw_in, scaler_params)
                x_w = norm_in[norm_feat_cols].values.astype(np.float32)
                raw_out = seg.iloc[in_end:out_end][raw_feat_cols].copy()
                norm_out = normalize_features(raw_out, scaler_params)
                y_w = norm_out[["delta_x_m_norm", "delta_y_m_norm"]].values.astype(np.float32)
                self.X.append(x_w)
                self.Y.append(y_w)
                self.weights.append(w)
                self.traj_ids_list.append(tid)
                self.last_utm.append(
                    np.array([utm_x[in_end - 1], utm_y[in_end - 1]], dtype=np.float64)
                )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.X[idx]),        # (L_in, 5)
            torch.from_numpy(self.Y[idx]),         # (L_out, 2)
            torch.tensor(self.last_utm[idx], dtype=torch.float64),  # (2,)
        )

    def get_weights(self) -> List[float]:
        return self.weights

    def get_last_step_norm_increment(self) -> np.ndarray:
        """
        返回每个窗口历史序列最后一步的归一化增量 (N, 2)，
        用于 Decoder s_0 初始化（§P1-E）。
        """
        last_steps = [x[-1, :2] for x in self.X]  # (delta_x_norm, delta_y_norm)
        return np.stack(last_steps, axis=0)


# ══════════════════════════════════════════════════════════════════════════════
#  §35–37  GRU Encoder-Decoder + Bahdanau 注意力机制
# ══════════════════════════════════════════════════════════════════════════════

class BahdanauAttention(nn.Module):
    """
    Bahdanau（加性）注意力机制（§36）。

    对齐得分：e_{k,j} = v · tanh(W_a h_j^enc + U_a h_{k-1}^dec)
    上下文向量：c_k = Σ_j α_{k,j} h_j^enc

    [P2-G] 使用 Encoder 顶层（第二层）的时间步隐藏状态参与注意力计算。
    注意力内部维度取 d_h // 2（§36.4）。
    """

    def __init__(self, d_h: int):
        super().__init__()
        self.d_attn = max(d_h // 2, 16)  # 内部注意力维度（§36.4）
        self.W_a = nn.Linear(d_h, self.d_attn, bias=False)   # Encoder 隐藏状态投影
        self.U_a = nn.Linear(d_h, self.d_attn, bias=False)   # Decoder 隐藏状态投影
        self.v   = nn.Linear(self.d_attn, 1, bias=False)      # 得分向量

    def forward(
        self,
        encoder_outputs: torch.Tensor,  # (batch, L_in, d_h)  [P2-G] 顶层隐藏状态
        decoder_hidden: torch.Tensor,   # (batch, d_h)  上一步 Decoder 顶层隐藏状态
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回
        ----
        context   : (batch, d_h)  上下文向量 c_k
        attn_weights : (batch, L_in)  注意力权重 α_{k,j}
        """
        # encoder_outputs: (B, L_in, d_h)
        # decoder_hidden:  (B, d_h) → 扩展为 (B, 1, d_h) 以便广播
        enc_proj = self.W_a(encoder_outputs)         # (B, L_in, d_attn)
        dec_proj = self.U_a(decoder_hidden.unsqueeze(1))  # (B, 1, d_attn)
        scores = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)  # (B, L_in)
        attn_weights = torch.softmax(scores, dim=-1)                   # (B, L_in)
        # 加权求和
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, d_h)
        return context, attn_weights


class TrajectoryEncoder(nn.Module):
    """
    两层堆叠 GRU Encoder（§35）。

    输入：(batch, L_in, 5)
    输出：
      encoder_outputs : (batch, L_in, d_h)  [P2-G] 顶层时间步隐藏状态序列
      h_enc_l1        : (batch, d_h)        第一层最终隐藏状态
      h_enc_l2        : (batch, d_h)        第二层最终隐藏状态

    [P2-H] 解码器逐层接收 h_enc_l1 和 h_enc_l2 作为对应层初始状态。
    """

    def __init__(self, input_size: int = 5, d_h: int = 128, dropout: float = 0.2):
        super().__init__()
        self.d_h = d_h
        # 两层堆叠 GRU；dropout 施加在层与层之间（§35.2）
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=d_h,
            num_layers=2,
            batch_first=True,
            dropout=dropout,  # nn.GRU 的 dropout 只在非末层之后施加
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (batch, L_in, 5)
        """
        # nn.GRU 对 num_layers=2 返回 h_n: (2, batch, d_h)
        # output: (batch, L_in, d_h)  ← 顶层时间步隐藏状态（§P2-G）
        output, h_n = self.gru(x)
        h_enc_l1 = h_n[0]  # (batch, d_h) — 第一层最终隐藏状态
        h_enc_l2 = h_n[1]  # (batch, d_h) — 第二层最终隐藏状态
        return output, h_enc_l1, h_enc_l2


class TrajectoryDecoder(nn.Module):
    """
    带 Bahdanau 注意力的两层 GRU Decoder（§37）。

    [P1-E] s_0 = 历史序列最后一步的归一化增量（从外部传入，不使用零向量）
    [P2-G] 注意力计算使用 Encoder 顶层时间步隐藏状态
    [P2-H] 每层的初始隐藏状态分别来自 Encoder 对应层的最终隐藏状态

    Decoder 每步输入：cat(context_k, s_{k-1})
      context_k : (batch, d_h)
      s_{k-1}   : (batch, 2)
    → 合并后 (batch, d_h + 2)
    """

    def __init__(self, d_h: int = 128, dropout: float = 0.2):
        super().__init__()
        self.d_h = d_h
        self.attention = BahdanauAttention(d_h)

        # 输入维度 = 上下文向量 d_h + 上一步增量 2
        self.gru = nn.GRU(
            input_size=d_h + 2,
            hidden_size=d_h,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        # 输出层：d_h → 2（Δx_norm, Δy_norm）
        self.output_proj = nn.Linear(d_h, 2)

    def forward(
        self,
        encoder_outputs: torch.Tensor,      # (batch, L_in, d_h)  [P2-G] 顶层
        h_enc_l1: torch.Tensor,             # (batch, d_h)         [P2-H]
        h_enc_l2: torch.Tensor,             # (batch, d_h)         [P2-H]
        s_0: torch.Tensor,                  # (batch, 2)           [P1-E] 最后观测增量
        target_seq: Optional[torch.Tensor], # (batch, L_out, 2)    Teacher Forcing 目标
        tf_ratio: float = 0.0,              # Teacher Forcing 比例
        l_out: int = None,
    ) -> torch.Tensor:
        """
        自回归生成 L_out 步预测增量。

        Teacher Forcing (§39.2)：
          对每步以概率 tf_ratio 使用真实值，否则使用模型预测值。

        返回
        ----
        predictions: (batch, L_out, 2)
        """
        L_out = l_out or CFG.L_OUT
        batch = encoder_outputs.size(0)

        # [P2-H] 逐层初始化 Decoder 隐藏状态
        # h_n 形状需为 (num_layers, batch, d_h)
        h_dec = torch.stack([h_enc_l1, h_enc_l2], dim=0)  # (2, batch, d_h)

        # [P1-E] Decoder 第一步的"上一步增量"使用历史最后一步真实归一化增量
        s_prev = s_0  # (batch, 2)

        predictions = []
        for k in range(L_out):
            # 1) 注意力：使用 Decoder 顶层（第二层）当前隐藏状态（h_dec[1]）[P2-G]
            dec_hidden_top = h_dec[-1]  # (batch, d_h)
            context, _ = self.attention(encoder_outputs, dec_hidden_top)  # (batch, d_h)

            # 2) 拼接上下文与上一步增量
            gru_input = torch.cat([context, s_prev], dim=-1)  # (batch, d_h + 2)
            gru_input = gru_input.unsqueeze(1)                  # (batch, 1, d_h + 2)

            # 3) GRU 前向一步
            gru_out, h_dec = self.gru(gru_input, h_dec)  # (batch, 1, d_h), (2, batch, d_h)

            # 4) 输出映射
            s_pred = self.output_proj(gru_out.squeeze(1))  # (batch, 2)
            predictions.append(s_pred)

            # 5) Teacher Forcing：决定下一步输入
            if target_seq is not None and tf_ratio > 0.0 and random.random() < tf_ratio:
                s_prev = target_seq[:, k, :]  # 使用真实增量（TF 模式）
            else:
                s_prev = s_pred.detach()       # 使用预测值（自回归模式）

        return torch.stack(predictions, dim=1)  # (batch, L_out, 2)


class TrajectorySeq2Seq(nn.Module):
    """
    完整 Seq2Seq GRU 轨迹预测模型（§35–37）。

    隐藏单元数量规则（§35.2）：
      训练轨迹数 30–60  → d_h = 64
      训练轨迹数 > 60   → d_h = 128
      粗簇通用模型      → d_h = 128（通常 > 60 条）
    """

    def __init__(self, d_h: int = 128, input_size: int = 5, dropout: float = 0.2):
        super().__init__()
        self.d_h = d_h
        self.encoder = TrajectoryEncoder(input_size=input_size, d_h=d_h, dropout=dropout)
        self.decoder = TrajectoryDecoder(d_h=d_h, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,                        # (batch, L_in, 5)
        s_0: torch.Tensor,                      # (batch, 2)  [P1-E]
        target_seq: Optional[torch.Tensor],      # (batch, L_out, 2) 或 None
        tf_ratio: float = 0.0,
        l_out: int = None,
    ) -> torch.Tensor:
        enc_out, h_l1, h_l2 = self.encoder(x)
        predictions = self.decoder(
            encoder_outputs=enc_out,
            h_enc_l1=h_l1,
            h_enc_l2=h_l2,
            s_0=s_0,
            target_seq=target_seq,
            tf_ratio=tf_ratio,
            l_out=l_out,
        )
        return predictions  # (batch, L_out, 2)


def select_hidden_units(n_traj: int) -> int:
    """根据训练轨迹数量选择隐藏单元数（§35.2），与 CFG 一致。"""
    d_h_tiny = int(getattr(CFG, "D_H_TINY", CFG.D_H_SMALL))
    if n_traj < CFG.FINE_MIN_TRAIN_TRAJS:
        return d_h_tiny
    if n_traj <= CFG.FINE_SMALL_THRESH:
        return CFG.D_H_SMALL
    return CFG.D_H_LARGE


def _data_loader_kwargs() -> Dict[str, object]:
    """训练/验证 DataLoader 共用：多进程预取与 CUDA pin_memory。"""
    nw = int(CFG.DATALOADER_NUM_WORKERS)
    kw: Dict[str, object] = {"num_workers": nw}
    if nw > 0:
        kw["persistent_workers"] = True
    if torch.cuda.is_available():
        kw["pin_memory"] = True
    return kw


def _resolve_training_schedule(n_train: int, n_epochs: Optional[int]) -> Tuple[int, int]:
    """按簇规模决定训练轮次与早停耐心值。"""
    if n_epochs is not None:
        total_epochs = int(n_epochs)
    else:
        small_thresh = int(getattr(CFG, "SMALL_CLUSTER_MAX_TRAJS_FOR_LONG_TRAIN", 500))
        if n_train < small_thresh:
            total_epochs = int(getattr(CFG, "NUM_EPOCHS_SMALL", CFG.N_EPOCHS))
        else:
            total_epochs = int(CFG.N_EPOCHS)

    small_thresh = int(getattr(CFG, "SMALL_CLUSTER_MAX_TRAJS_FOR_LONG_TRAIN", 500))
    if n_train < small_thresh:
        patience = int(getattr(CFG, "EARLY_STOP_PATIENCE_SMALL", CFG.EARLY_STOP_PATIENCE))
    else:
        patience = int(CFG.EARLY_STOP_PATIENCE)

    patience = max(1, min(patience, total_epochs))
    return total_epochs, patience


def _load_compatible_pretrained_weights(
    model: nn.Module,
    pretrained_state_dict: Dict[str, torch.Tensor],
    source_tag: str,
    model_key: str,
) -> Dict[str, int]:
    """
    仅加载形状兼容参数，避免 d_h 不一致时直接报错。
    返回加载统计信息。
    """
    current = model.state_dict()
    compatible: Dict[str, torch.Tensor] = {}
    for k, v in pretrained_state_dict.items():
        if k in current and current[k].shape == v.shape:
            compatible[k] = v

    if not compatible:
        logger.warning(
            f"[Transfer] {model_key} 未找到与 {source_tag} 形状兼容的参数，跳过迁移初始化"
        )
        return {"loaded": 0, "total": len(pretrained_state_dict)}

    current.update(compatible)
    model.load_state_dict(current)
    logger.info(
        f"[Transfer] {model_key} 从 {source_tag} 加载兼容参数 "
        f"{len(compatible)}/{len(pretrained_state_dict)}"
    )
    return {"loaded": len(compatible), "total": len(pretrained_state_dict)}


# ══════════════════════════════════════════════════════════════════════════════
#  §38  联合损失函数
# ══════════════════════════════════════════════════════════════════════════════

def compute_joint_loss(
    predictions: torch.Tensor,   # (batch, L_out, 2) 归一化预测增量
    targets: torch.Tensor,        # (batch, L_out, 2) 归一化真实增量
    lambda_pos: float = 0.3,
    l_out: int = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    §38.1 增量 MSE + §38.2 归一化位置辅助损失。

    增量 MSE：
      loss_inc = Σ_{B,k} ||pred_k - tgt_k||² / (B × L_out)

    归一化位置辅助损失（§38.3）：
      累积误差 ε_k = Σ_{j=1}^{k} (pred_j - tgt_j)    (B, 2)
      loss_pos = Σ_{B,k} ||ε_k||² × 6 / (B × L_out² × (2×L_out+1))

    联合损失（§38.4）：
      loss_total = loss_inc + λ × loss_pos

    返回
    ----
    loss_total, loss_inc, loss_pos
    """
    L_out = l_out or CFG.L_OUT
    B = predictions.size(0)

    # 增量误差 (B, L_out, 2)
    delta_err = predictions - targets

    # 增量 MSE（§38.1）
    loss_inc = (delta_err ** 2).sum() / (B * L_out)

    # 归一化位置辅助损失（§38.3）
    # 累积误差前缀和：cumsum 在 L_out 维度
    cum_err = torch.cumsum(delta_err, dim=1)  # (B, L_out, 2)
    # 各步累积误差的平方范数
    cum_err_norm_sq = (cum_err ** 2).sum(dim=-1)  # (B, L_out)
    # 归一化因子：6 / (B × L_out² × (2L_out+1))
    norm_factor = 6.0 / (B * (L_out ** 2) * (2 * L_out + 1))
    loss_pos = cum_err_norm_sq.sum() * norm_factor

    loss_total = loss_inc + lambda_pos * loss_pos
    return loss_total, loss_inc, loss_pos


# ══════════════════════════════════════════════════════════════════════════════
#  §42  完整反向评估链路（训练阶段验证用）
# ══════════════════════════════════════════════════════════════════════════════

_CH3_UTM_TRANSFORMER = None

def _utm_to_wgs84_batch(x_m: np.ndarray, y_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """UTM Zone 11N → WGS84，返回 (LAT, LON)。使用缓存的 Transformer 避免重复创建。"""
    global _CH3_UTM_TRANSFORMER
    if _CH3_UTM_TRANSFORMER is None:
        from pyproj import Transformer
        _CH3_UTM_TRANSFORMER = Transformer.from_crs("EPSG:32611", "EPSG:4326", always_xy=True)
    lons, lats = _CH3_UTM_TRANSFORMER.transform(x_m, y_m)
    return lats, lons


def _haversine_nm(lat1: np.ndarray, lon1: np.ndarray,
                   lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Haversine 距离，输入度，返回海里。"""
    R = 6371000.0  # 地球半径（米）
    lat1r, lon1r = np.deg2rad(lat1), np.deg2rad(lon1)
    lat2r, lon2r = np.deg2rad(lat2), np.deg2rad(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    dist_m = 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return dist_m / 1852.0  # 转换为海里


def compute_ade_from_predictions(
    pred_norm: np.ndarray,   # (N_windows, L_out, 2) 归一化预测增量
    true_norm: np.ndarray,   # (N_windows, L_out, 2) 归一化真实增量
    last_utm: np.ndarray,    # (N_windows, 2) 历史序列最后一步 UTM 坐标
    true_abs_utm: np.ndarray,# (N_windows, L_out, 2) 真实 UTM 绝对坐标（用于比较）
    scaler_params: Dict[str, float],
) -> float:
    """
    完整反向链路：归一化增量 → 反归一化 → UTM 累加 → WGS84 → Haversine。
    返回 ADE（海里）。

    §42.1–§42.4
    """
    N, L_out, _ = pred_norm.shape

    # §42.1 反归一化
    dx_pred, dy_pred = denormalize_increments(
        pred_norm[:, :, 0], pred_norm[:, :, 1], scaler_params
    )  # (N, L_out)

    # §42.2 递推累加 UTM 绝对坐标
    start_x = last_utm[:, 0:1]  # (N, 1)
    start_y = last_utm[:, 1:2]
    cum_dx = np.cumsum(dx_pred, axis=1)  # (N, L_out)
    cum_dy = np.cumsum(dy_pred, axis=1)
    pred_x_utm = start_x + cum_dx  # (N, L_out)
    pred_y_utm = start_y + cum_dy

    # §42.3 UTM → WGS84
    pred_lat, pred_lon = _utm_to_wgs84_batch(
        pred_x_utm.ravel(), pred_y_utm.ravel()
    )
    pred_lat = pred_lat.reshape(N, L_out)
    pred_lon = pred_lon.reshape(N, L_out)

    # 真实 WGS84
    true_lat, true_lon = _utm_to_wgs84_batch(
        true_abs_utm[:, :, 0].ravel(), true_abs_utm[:, :, 1].ravel()
    )
    true_lat = true_lat.reshape(N, L_out)
    true_lon = true_lon.reshape(N, L_out)

    # §42.4 Haversine 误差
    errors = _haversine_nm(pred_lat, pred_lon, true_lat, true_lon)  # (N, L_out)

    # §43.1 ADE：以窗口为单位均值（§43.3 明确要求）
    return float(np.mean(errors))


# ══════════════════════════════════════════════════════════════════════════════
#  §41  CV 回退模型
# ══════════════════════════════════════════════════════════════════════════════

def predict_cv(
    last_dx_m: float, last_dy_m: float,
    start_x_m: float, start_y_m: float,
    l_out: int = None,
) -> np.ndarray:
    """
    恒速恒向（CV）预测（§41.2）。

    参数
    ----
    last_dx_m, last_dy_m : 历史序列最后一步 UTM 位移增量（米）
    start_x_m, start_y_m: 历史序列最后一步 UTM 绝对坐标
    l_out               : 预测步数

    返回
    ----
    pred_utm: (L_out, 2) UTM 绝对坐标预测
    """
    L_out = l_out or CFG.L_OUT
    pred_utm = np.zeros((L_out, 2), dtype=np.float64)
    for k in range(1, L_out + 1):
        pred_utm[k - 1, 0] = start_x_m + k * last_dx_m
        pred_utm[k - 1, 1] = start_y_m + k * last_dy_m
    return pred_utm


# ══════════════════════════════════════════════════════════════════════════════
#  §39  训练主循环（单个簇模型）
# ══════════════════════════════════════════════════════════════════════════════

def _build_true_abs_utm_from_dataset(
    traj_df: pd.DataFrame,
    traj_ids: List[str],
    scaler_params: Dict[str, float],
    l_in: int,
    l_out: int,
    stride: int = 1,
    allowed_window_starts: Optional[Dict[str, Set[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    为验证集构造真实 UTM 绝对坐标矩阵（用于评估时计算 Haversine 误差）。
    返回 (last_utm, true_abs_utm)，与 TrajectoryWindowDataset 窗口顺序对齐。
    """
    last_utm_list = []
    true_abs_list = []
    if allowed_window_starts is not None:
        for tid in traj_ids:
            starts = allowed_window_starts.get(tid)
            if not starts:
                continue
            seg = traj_df[traj_df["traj_id"] == tid].sort_values("BaseDateTime")
            seg = seg.dropna(subset=list(ROUTING_SEG_DROPNA_COLS)).reset_index(drop=True)
            t = len(seg)
            if t < l_in + l_out:
                continue
            x_arr = seg["x_m"].values.astype(np.float64)
            y_arr = seg["y_m"].values.astype(np.float64)
            for i in sorted(starts):
                in_end = i + l_in
                out_end = in_end + l_out
                if out_end > t:
                    continue
                last_utm_list.append([x_arr[in_end - 1], y_arr[in_end - 1]])
                true_abs_list.append(
                    np.stack([x_arr[in_end:out_end], y_arr[in_end:out_end]], axis=-1)
                )
        if not last_utm_list:
            return np.zeros((0, 2)), np.zeros((0, l_out, 2))
        return np.array(last_utm_list), np.stack(true_abs_list, axis=0)

    norm_df = normalize_features(traj_df, scaler_params)

    for tid in traj_ids:
        seg = norm_df[norm_df["traj_id"] == tid].sort_values("BaseDateTime")
        seg = seg.dropna(subset=list(TRAJ_WINDOW_DROPNA_SUBSET)).reset_index(drop=True)
        T = len(seg)
        if T < l_in + l_out:
            continue
        x_arr = seg["x_m"].values.astype(np.float64)
        y_arr = seg["y_m"].values.astype(np.float64)
        n_windows = (T - l_in - l_out) // stride + 1
        for i in range(n_windows):
            start = i * stride
            in_end = start + l_in
            out_end = in_end + l_out
            last_utm_list.append([x_arr[in_end - 1], y_arr[in_end - 1]])
            true_abs_list.append(
                np.stack([x_arr[in_end:out_end], y_arr[in_end:out_end]], axis=-1)
            )

    if not last_utm_list:
        return np.zeros((0, 2)), np.zeros((0, l_out, 2))
    return np.array(last_utm_list), np.stack(true_abs_list, axis=0)


def _eval_ade_tf0(
    model: TrajectorySeq2Seq,
    val_df: pd.DataFrame,
    val_traj_ids: List[str],
    scaler_params: Dict[str, float],
    device: torch.device,
    l_in: int,
    l_out: int,
    batch_size: int,
    val_eval_bundle: Optional[Tuple[DataLoader, np.ndarray, np.ndarray]] = None,
    val_allowed_window_starts: Optional[Dict[str, Set[int]]] = None,
) -> float:
    """
    以 TF=0（完全自回归）模式在验证集上计算 ADE（海里）。
    用于追踪最优 checkpoint（§39.3）。
    val_eval_bundle：可选 (DataLoader, last_utm_arr, true_abs_utm)，避免每 epoch 重建 Dataset。
    """
    model.eval()
    if val_eval_bundle is not None:
        loader, last_utm_arr, true_abs_utm = val_eval_bundle
        if len(loader.dataset) == 0:
            model.train()
            return float("inf")
    else:
        dataset = TrajectoryWindowDataset(
            traj_df=val_df,
            traj_ids=val_traj_ids,
            scaler_params=scaler_params,
            quality_map=None,  # 验证集不加权
            l_in=l_in, l_out=l_out, stride=1,
            allowed_window_starts=val_allowed_window_starts,
        )
        if len(dataset) == 0:
            model.train()
            return float("inf")

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **_data_loader_kwargs(),
        )
        last_utm_arr, true_abs_utm = _build_true_abs_utm_from_dataset(
            val_df, val_traj_ids, scaler_params, l_in, l_out,
            allowed_window_starts=val_allowed_window_starts,
        )

    all_pred_norm: List[np.ndarray] = []
    all_true_norm: List[np.ndarray] = []

    with torch.no_grad():
        for x_batch, y_batch, utm_batch in loader:
            x_batch = x_batch.to(device, dtype=torch.float32)
            y_batch = y_batch.to(device, dtype=torch.float32)

            # [P1-E] s_0 = 历史序列最后一步的归一化增量
            s0 = x_batch[:, -1, :2]  # (batch, 2) [delta_x_norm, delta_y_norm]

            pred = model(x_batch, s0, target_seq=None, tf_ratio=0.0, l_out=l_out)
            all_pred_norm.append(pred.cpu().numpy())
            all_true_norm.append(y_batch.cpu().numpy())

    pred_norm = np.concatenate(all_pred_norm, axis=0)  # (N, L_out, 2)
    true_norm = np.concatenate(all_true_norm, axis=0)

    if len(last_utm_arr) != len(pred_norm):
        # 窗口数不匹配（边界效应），截取对齐
        n = min(len(last_utm_arr), len(pred_norm))
        pred_norm = pred_norm[:n]
        true_norm = true_norm[:n]
        last_utm_arr = last_utm_arr[:n]
        true_abs_utm = true_abs_utm[:n]

    ade = compute_ade_from_predictions(pred_norm, true_norm, last_utm_arr, true_abs_utm, scaler_params)
    model.train()
    return ade


def train_single_model(
    model_key: str,
    train_traj_ids: List[str],
    val_traj_ids: List[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    scaler_params: Dict[str, float],
    quality_map: Optional[Dict[str, str]],
    output_dir: Path,
    device: torch.device,
    l_in: int = None,
    l_out: int = None,
    n_epochs: int = None,
    lambda_pos: float = 0.3,
    early_stop_patience: Optional[int] = None,
    pretrained_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    pretrained_source: Optional[str] = None,
    val_allowed_window_starts: Optional[Dict[str, Set[int]]] = None,
) -> Dict:
    """
    为单个簇（细粒度或粗簇通用）训练 GRU 模型（§39）。

    参数
    ----
    model_key       : 形如 "C0_F1" 或 "C0_global"
    quality_map     : 细粒度簇 {traj_id → 'high'/'secondary'}；粗簇通用传 None
    val_allowed_window_starts : 非 None 时验证集仅含 ROUTING_SEG 段上与线上一致的路由窗口
    """
    L_in = l_in or CFG.L_IN
    L_out = l_out or CFG.L_OUT

    n_train = len(train_traj_ids)
    N_EPOCHS, resolved_patience = _resolve_training_schedule(n_train, n_epochs)
    if early_stop_patience is not None:
        resolved_patience = max(1, min(int(early_stop_patience), N_EPOCHS))

    d_h = select_hidden_units(n_train)
    batch_size = (
        CFG.BATCH_SMALL if n_train <= CFG.FINE_SMALL_THRESH else CFG.BATCH_LARGE
    )

    logger.info(
        f"\n{'═'*60}\n[Train] {model_key} | n_train={n_train} | d_h={d_h} "
        f"| batch={batch_size} | epochs={N_EPOCHS} | early_stop={resolved_patience}\n{'═'*60}"
    )

    # ── 构造数据集 ────────────────────────────────────────────────────────
    train_dataset = TrajectoryWindowDataset(
        traj_df=train_df,
        traj_ids=train_traj_ids,
        scaler_params=scaler_params,
        quality_map=quality_map,
        l_in=L_in, l_out=L_out, stride=1,
    )
    if len(train_dataset) == 0:
        logger.warning(f"[Train] {model_key} 无有效训练窗口，跳过！")
        return {"skipped": True, "reason": "no_windows"}

    # 分层采样（§34.4）；粗簇通用模型权重全为 1.0
    weights = train_dataset.get_weights()
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    # 样本数 ≤ batch_size 时 drop_last=True 会导致整 epoch 无 batch（静默不更新）
    drop_last = len(train_dataset) > batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=drop_last,
        **_data_loader_kwargs(),
    )

    # ── 模型初始化 ────────────────────────────────────────────────────────
    model = TrajectorySeq2Seq(d_h=d_h).to(device)

    transfer_stats: Optional[Dict[str, int]] = None
    if pretrained_state_dict is not None and len(pretrained_state_dict) > 0:
        transfer_stats = _load_compatible_pretrained_weights(
            model=model,
            pretrained_state_dict=pretrained_state_dict,
            source_tag=pretrained_source or "pretrained",
            model_key=model_key,
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.LR)
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None
    if bool(getattr(CFG, "ENABLE_LR_SCHEDULER", False)):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(getattr(CFG, "LR_SCHED_FACTOR", 0.5)),
            patience=int(getattr(CFG, "LR_SCHED_PATIENCE", 4)),
            threshold=float(getattr(CFG, "LR_SCHED_THRESHOLD", 1e-4)),
            min_lr=float(getattr(CFG, "LR_SCHED_MIN_LR", 1e-6)),
        )

    best_val_ade = float("inf")
    best_epoch = -1
    training_log = []

    val_eval_bundle: Optional[Tuple[DataLoader, np.ndarray, np.ndarray]] = None
    if len(val_traj_ids) > 0:
        val_ds = TrajectoryWindowDataset(
            traj_df=val_df,
            traj_ids=val_traj_ids,
            scaler_params=scaler_params,
            quality_map=None,
            l_in=L_in, l_out=L_out, stride=1,
            allowed_window_starts=val_allowed_window_starts,
        )
        if len(val_ds) > 0:
            vloader = DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                **_data_loader_kwargs(),
            )
            lu, ta = _build_true_abs_utm_from_dataset(
                val_df, val_traj_ids, scaler_params, L_in, L_out,
                allowed_window_starts=val_allowed_window_starts,
            )
            val_eval_bundle = (vloader, lu, ta)

    # ── §47.2 单样本前向 ADE 验证（随机初始化模型）────────────────────────
    if len(val_traj_ids) > 0:
        init_ade = _eval_ade_tf0(
            model, val_df, val_traj_ids, scaler_params, device, L_in, L_out, batch_size,
            val_eval_bundle=val_eval_bundle,
            val_allowed_window_starts=val_allowed_window_starts,
        )
        logger.info(f"[Sanity] {model_key} 随机初始化模型 ADE = {init_ade:.4f} nm")
        if init_ade < 0.001:
            logger.error(
                "  !! ADE 远低于 0.001 nm，反向链路可能缺少反投影步骤！"
            )
        elif init_ade > 100:
            logger.error(
                "  !! ADE 远大于 100 nm，反归一化参数可能用错了！"
            )

    # 让 TF_DECAY 与 TF_ZERO_FROM_EPOCH 语义对齐，避免配置与实现出现“提前归零”。
    decay_span = max(int(CFG.TF_ZERO_FROM_EPOCH) - int(CFG.TF_HOLD_EPOCHS), 1)
    expected_tf_decay = 0.5 / float(decay_span)
    tf_decay_per_epoch = float(CFG.TF_DECAY_PER_EPOCH)
    if not np.isclose(tf_decay_per_epoch, expected_tf_decay, rtol=1e-6, atol=1e-9):
        logger.warning(
            "[TF 调度] TF_DECAY_PER_EPOCH 与 TF_ZERO_FROM_EPOCH 不一致："
            f"cfg={tf_decay_per_epoch:.6f}, expected={expected_tf_decay:.6f}。"
            "训练将按 expected 值执行以保证在 TF_ZERO_FROM_EPOCH 归零。"
        )
        tf_decay_per_epoch = expected_tf_decay

    # ── 训练循环（§39）+ 早停 + 新 TF 衰减策略 ──────────────────────────
    patience_counter = 0
    for epoch in range(N_EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_loss_inc = 0.0
        epoch_loss_pos = 0.0
        n_batches = 0

        # TF 衰减策略：前 TF_HOLD_EPOCHS 个 epoch 保持 TF >= 0.5，
        # 之后线性衰减，TF_ZERO_FROM_EPOCH 起完全自回归
        if epoch < CFG.TF_HOLD_EPOCHS:
            tf_ratio = max(0.5, CFG.TF_INIT - epoch * 0.5 / max(CFG.TF_HOLD_EPOCHS, 1))
        elif epoch >= CFG.TF_ZERO_FROM_EPOCH:
            tf_ratio = 0.0
        else:
            decay_epochs = epoch - CFG.TF_HOLD_EPOCHS
            tf_ratio = max(0.0, 0.5 - decay_epochs * tf_decay_per_epoch)

        for x_batch, y_batch, utm_batch in train_loader:
            x_batch = x_batch.to(device, dtype=torch.float32)
            y_batch = y_batch.to(device, dtype=torch.float32)

            optimizer.zero_grad()

            s0 = x_batch[:, -1, :2]
            pred = model(x_batch, s0, target_seq=y_batch, tf_ratio=tf_ratio, l_out=L_out)

            loss, loss_inc, loss_pos = compute_joint_loss(
                pred, y_batch, lambda_pos=lambda_pos, l_out=L_out
            )
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=CFG.GRAD_CLIP_NORM
            )
            optimizer.step()

            epoch_loss += loss.item()
            epoch_loss_inc += loss_inc.item()
            epoch_loss_pos += loss_pos.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_inc = epoch_loss_inc / max(n_batches, 1)
        avg_pos = epoch_loss_pos / max(n_batches, 1)

        # ── 验证集 ADE（TF=0）（§39.3）使用缓存的 Dataset ──────────────
        val_ade = float("inf")
        if len(val_traj_ids) > 0:
            val_ade = _eval_ade_tf0(
                model, val_df, val_traj_ids, scaler_params,
                device, L_in, L_out, batch_size,
                val_eval_bundle=val_eval_bundle,
                val_allowed_window_starts=val_allowed_window_starts,
            )

        logger.info(
            f"  Epoch {epoch+1:3d}/{N_EPOCHS} | TF={tf_ratio:.2f} | "
            f"loss={avg_loss:.4f} (inc={avg_inc:.4f}, pos={avg_pos:.4f}) | "
            f"val_ADE={val_ade:.4f} nm | lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if scheduler is not None:
            metric = float(val_ade) if math.isfinite(val_ade) else float(avg_loss)
            scheduler.step(metric)

        # ── Checkpoint 保存（§39.3）──────────────────────────────────────
        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_epoch = epoch + 1
            patience_counter = 0
            ckpt_path = output_dir / f"model_cluster_{model_key}_best.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_ade_tf0": val_ade,
                    "d_h": d_h,
                    "model_key": model_key,
                },
                ckpt_path,
            )
        elif math.isfinite(val_ade):
            patience_counter += 1

        training_log.append(
            {
                "epoch": epoch + 1,
                "tf_ratio": tf_ratio,
                "train_loss": avg_loss,
                "train_loss_inc": avg_inc,
                "train_loss_pos": avg_pos,
                "val_ade_tf0": val_ade,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        # ── 早停检查 ────────────────────────────────────────────────────
        if patience_counter >= resolved_patience and math.isfinite(best_val_ade):
            logger.info(
                f"[EarlyStop] {model_key} 连续 {patience_counter} 个 epoch "
                f"无改善，在 epoch {epoch+1} 停止（最优 epoch={best_epoch}）"
            )
            break

    # 全程无有限 val_ADE（如 val 为空或恒 inf）时仍落盘末轮权重，供评估加载
    if not math.isfinite(best_val_ade):
        ckpt_path = output_dir / f"model_cluster_{model_key}_best.pt"
        torch.save(
            {
                "epoch": N_EPOCHS,
                "model_state_dict": model.state_dict(),
                "val_ade_tf0": float("inf"),
                "d_h": d_h,
                "model_key": model_key,
                "fallback_no_finite_val": True,
            },
            ckpt_path,
        )
        logger.warning(
            f"[Train] {model_key} 未得到有限验证 ADE，已保存末轮 fallback checkpoint → {ckpt_path}"
        )
        if best_epoch < 0:
            best_epoch = N_EPOCHS

    # ── 保存训练日志（§40）──────────────────────────────────────────────
    log_path = output_dir / f"training_log_{model_key}.json"
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)

    logger.info(
        f"[Train] {model_key} 完成 | 最优 val_ADE={best_val_ade:.4f} nm @ epoch {best_epoch}"
    )

    return {
        "model_key": model_key,
        "best_val_ade": best_val_ade,
        "best_epoch": best_epoch,
        "n_epochs": N_EPOCHS,
        "early_stop_patience": resolved_patience,
        "d_h": d_h,
        "n_train_windows": len(train_dataset),
        "transfer": transfer_stats,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  步骤 17：完整模型训练主流程
# ══════════════════════════════════════════════════════════════════════════════

def run_training_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    all_scalers: Dict[str, Dict],
    fine_quality_map: Dict[str, Dict[str, str]],  # {coarse_id: {traj_id: tier}}
    val_cluster_assignments: Dict[str, Dict],
    coarse_assignment_meta: Dict,
    output_dir: Path,
    device: torch.device,
    transfer_pretrained_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    transfer_pretrained_d_h: Optional[int] = None,
    transfer_source_tag: str = "global_baseline",
) -> Dict:
    """
    步骤 17：训练所有细粒度专属模型和粗簇通用模型（§49.18）。

    训练顺序：
      1. 所有细粒度子簇专属模型（traj_ids ≥ 30 条）
      2. 所有粗簇通用模型

    参数
    ----
    val_cluster_assignments: Method B 预计算的验证集分配查找字典
    fine_quality_map       : {coarse_id → {traj_id → 'high'/'secondary'}}
                             来自 chapter2_clustering.grade_sample_quality()
    transfer_pretrained_state_dict
        可选迁移学习初始化权重（通常来自 global_baseline 最优 checkpoint）。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Dict] = {}

    use_wa = bool(getattr(CFG, "USE_WINDOW_ALIGNED_EXPERT_VAL", True))
    all_val_tids: List[str] = (
        list(val_df["traj_id"].unique()) if "traj_id" in val_df.columns else []
    )
    windows_by_model: Dict[str, Dict[str, Set[int]]] = {}
    if use_wa and all_val_tids and coarse_assignment_meta:
        from routing_protocol import group_windows_by_routed_model_key

        windows_by_model = group_windows_by_routed_model_key(
            val_df,
            all_val_tids,
            coarse_cluster_meta,
            fine_cluster_meta,
            coarse_assignment_meta,
            output_dir,
            CFG.L_IN,
            CFG.L_OUT,
        )

    def _safe_coarse_id(x: object) -> int:
        if isinstance(x, str):
            s = x.strip()
            if s.lower().startswith("c"):
                s = s[1:]
            if s == "":
                return -999
            try:
                return int(s)
            except ValueError:
                return -999
        try:
            return int(x)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return -999

    # ── 1) 细粒度专属模型 ─────────────────────────────────────────────────
    for coarse_id, fine_clusters in fine_cluster_meta.items():
        coarse_quality = fine_quality_map.get(str(coarse_id), {})
        for fine_id, fmeta in fine_clusters.items():
            traj_ids_all = fmeta.get("traj_ids", [])
            # 只使用 train 集的 traj_ids（fmeta 应存储的是训练集 ID）
            n = len(traj_ids_all)
            if n < CFG.FINE_CLUSTER_MIN_SIZE:
                logger.info(
                    f"[Train] C{coarse_id}_F{fine_id} 轨迹数 {n} < "
                    f"{CFG.FINE_CLUSTER_MIN_SIZE}，退化到粗簇通用模型，跳过专属训练"
                )
                continue
            if fmeta.get("degenerate_fallback"):
                logger.info(
                    f"[Train] C{coarse_id}_F{fine_id} 为细聚类退化占位，跳过专属训练"
                )
                continue

            model_key = f"C{coarse_id}_F{fine_id}"
            scaler_params = all_scalers.get(model_key)
            if scaler_params is None:
                logger.warning(f"[Train] 未找到 scaler {model_key}，跳过")
                continue

            if use_wa and windows_by_model:
                val_allowed = windows_by_model.get(model_key, {})
                val_tids_for_model = sorted(
                    t for t, st in val_allowed.items() if len(st) > 0
                )
                val_kw: Optional[Dict[str, Set[int]]] = val_allowed
            else:
                val_tids_for_model = [
                    tid for tid, info in val_cluster_assignments.items()
                    if info.get("model_key") == model_key
                ]
                val_kw = None

            if len(val_tids_for_model) == 0:
                logger.warning(
                    f"[Train] {model_key} 验证集为空，跳过专属训练"
                    f"（推断时将回退到粗簇通用模型或 CV）"
                )
                all_results[model_key] = {
                    "model_key": model_key, "skipped": True,
                    "reason": "no_val_trajectories",
                }
                continue

            transfer_state_for_model: Optional[Dict[str, torch.Tensor]] = None
            transfer_source_for_model: Optional[str] = None
            transfer_enabled = bool(getattr(CFG, "ENABLE_SMALL_CLUSTER_TRANSFER", False))
            transfer_max_traj = int(getattr(CFG, "TRANSFER_SMALL_CLUSTER_MAX_TRAJS", 500))
            require_dh_match = bool(getattr(CFG, "TRANSFER_REQUIRE_DH_MATCH", True))
            if (
                transfer_enabled
                and transfer_pretrained_state_dict is not None
                and n <= transfer_max_traj
            ):
                if require_dh_match and transfer_pretrained_d_h is not None:
                    model_d_h = select_hidden_units(n)
                    if int(transfer_pretrained_d_h) != int(model_d_h):
                        logger.info(
                            f"[Transfer] {model_key} d_h={model_d_h} 与预训练 "
                            f"d_h={transfer_pretrained_d_h} 不一致，跳过迁移"
                        )
                    else:
                        transfer_state_for_model = transfer_pretrained_state_dict
                        transfer_source_for_model = transfer_source_tag
                else:
                    transfer_state_for_model = transfer_pretrained_state_dict
                    transfer_source_for_model = transfer_source_tag

            result = train_single_model(
                model_key=model_key,
                train_traj_ids=traj_ids_all,
                val_traj_ids=val_tids_for_model,
                train_df=train_df,
                val_df=val_df,
                scaler_params=scaler_params,
                quality_map=coarse_quality,
                output_dir=output_dir,
                device=device,
                pretrained_state_dict=transfer_state_for_model,
                pretrained_source=transfer_source_for_model,
                val_allowed_window_starts=val_kw,
            )
            all_results[model_key] = result

    # ── 2) 粗簇通用模型 ───────────────────────────────────────────────────
    for coarse_id, meta in coarse_cluster_meta.items():
        traj_ids_all = meta.get("traj_ids", [])
        model_key = f"C{coarse_id}_global"
        scaler_params = all_scalers.get(model_key)
        if scaler_params is None:
            logger.warning(f"[Train] 未找到 scaler {model_key}，跳过")
            continue

        if use_wa and windows_by_model:
            val_allowed = windows_by_model.get(model_key, {})
            val_tids_for_model = sorted(
                t for t, st in val_allowed.items() if len(st) > 0
            )
            val_kw_global: Optional[Dict[str, Set[int]]] = val_allowed
        else:
            val_tids_for_model = [
                tid for tid, info in val_cluster_assignments.items()
                if _safe_coarse_id(info.get("coarse_id", -999)) == _safe_coarse_id(coarse_id)
            ]
            val_kw_global = None

        result = train_single_model(
            model_key=model_key,
            train_traj_ids=traj_ids_all,
            val_traj_ids=val_tids_for_model,
            train_df=train_df,
            val_df=val_df,
            scaler_params=scaler_params,
            quality_map=None,   # 粗簇通用模型不进行质量分级（§34.4）
            output_dir=output_dir,
            device=device,
            val_allowed_window_starts=val_kw_global,
        )
        all_results[model_key] = result

    # ── 保存汇总 ──────────────────────────────────────────────────────────
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"[步骤 17] 训练完成，汇总保存至 {summary_path}")

    return all_results


# ══════════════════════════════════════════════════════════════════════════════
#  §44.3  全局混合 GRU 基线（§44.3）
# ══════════════════════════════════════════════════════════════════════════════

def train_global_baseline_gru(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_traj_ids: List[str],
    val_traj_ids: List[str],
    output_dir: Path,
    device: torch.device,
) -> Dict:
    """
    训练全局混合 GRU 基线（§44.3）。
    使用全量训练轨迹，归一化参数在全量数据上拟合。
    架构与专家模型相同（2层 GRU + Bahdanau 注意力），d_h=128。
    """
    logger.info("\n[Global Baseline] 训练全局混合 GRU 基线...")

    # 全量归一化参数
    global_scaler = fit_cluster_scaler(train_df, train_traj_ids, high_quality_only=False)
    global_scaler_path = output_dir / "scaler_global_baseline.json"
    with open(global_scaler_path, "w") as f:
        json.dump(global_scaler, f, indent=2)

    result = train_single_model(
        model_key="global_baseline",
        train_traj_ids=train_traj_ids,
        val_traj_ids=val_traj_ids,
        train_df=train_df,
        val_df=val_df,
        scaler_params=global_scaler,
        quality_map=None,
        output_dir=output_dir,
        device=device,
    )
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  §46  聚类阶段健全性验证（训练前核查）
# ══════════════════════════════════════════════════════════════════════════════

def validate_training_prerequisites(
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    val_cluster_assignments: Dict,
    model_dir: Path,
    train_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    coarse_assignment_meta: Optional[Dict] = None,
) -> bool:
    """
    §46.3 粗簇通用模型训练数据量核查
    §46.4 验证集预分配完整性核查
    §46.4 [N11] traj_order 文件完整性核查
    """
    all_ok = True

    use_wa = bool(getattr(CFG, "USE_WINDOW_ALIGNED_EXPERT_VAL", True))
    windows_by_model: Dict[str, Dict[str, Set[int]]] = {}
    if (
        use_wa
        and val_df is not None
        and train_df is not None
        and coarse_assignment_meta
        and "traj_id" in val_df.columns
    ):
        from routing_protocol import group_windows_by_routed_model_key

        all_val_tids = list(val_df["traj_id"].unique())
        windows_by_model = group_windows_by_routed_model_key(
            val_df,
            all_val_tids,
            coarse_cluster_meta,
            fine_cluster_meta,
            coarse_assignment_meta,
            model_dir,
            CFG.L_IN,
            CFG.L_OUT,
        )

    # §46.4 验证集预分配 / 窗口对齐验证
    for coarse_id, fine_clusters in fine_cluster_meta.items():
        for fine_id, fmeta in fine_clusters.items():
            if len(fmeta.get("traj_ids", [])) < CFG.FINE_CLUSTER_MIN_SIZE:
                continue
            if fmeta.get("degenerate_fallback"):
                continue
            model_key = f"C{coarse_id}_F{fine_id}"
            traj_ids_train = fmeta.get("traj_ids", [])
            n_train = len(traj_ids_train)
            if use_wa and windows_by_model and train_df is not None:
                n_train_w = count_sliding_windows_routing_seg(
                    train_df, traj_ids_train, CFG.L_IN, CFG.L_OUT
                )
                val_allowed = windows_by_model.get(model_key, {})
                n_val_w = sum(len(s) for s in val_allowed.values())
                ratio = float(n_val_w) / max(float(n_train_w), 1.0)
                logger.info(
                    f"  {model_key}: 训练窗口≈{n_train_w}（ROUTING_SEG）, "
                    f"验证路由窗口={n_val_w}, val/train_win={ratio:.2f}"
                )
            else:
                assigned = sum(
                    1 for info in val_cluster_assignments.values()
                    if info.get("model_key") == model_key
                )
                ratio = float(assigned) / max(float(n_train), 1.0)
                logger.info(
                    f"  {model_key}: 训练轨迹={n_train}, 验证分配轨迹={assigned}, "
                    f"val/train={ratio:.2f}"
                )
            if ratio > 3.0 or ratio < 0.05:
                logger.warning(
                    f"  [路由异常提示] {model_key} 的 val/train 比例异常（{ratio:.2f}），"
                    "请核查 Method B / 窗口路由一致性"
                )

    # [N11] traj_order 文件核查
    for coarse_id, meta in coarse_cluster_meta.items():
        traj_order_path = model_dir / f"traj_order_C{coarse_id}.json"
        if not traj_order_path.exists():
            logger.error(f"  !! traj_order_C{coarse_id}.json 缺失！")
            all_ok = False
            continue
        with open(traj_order_path) as f:
            traj_order_ids = set(json.load(f))
        coarse_traj_ids = set(meta.get("traj_ids", []))
        if traj_order_ids != coarse_traj_ids:
            diff = traj_order_ids.symmetric_difference(coarse_traj_ids)
            logger.error(
                f"  !! C{coarse_id} traj_order 与 coarse_meta 不一致，差异={diff}"
            )
            all_ok = False

    # §46.3 粗簇训练数据量核查
    for coarse_id, meta in coarse_cluster_meta.items():
        n_total = len(meta.get("traj_ids", []))
        logger.info(f"  C{coarse_id} 粗簇通用模型训练数据量: {n_total}")
        if n_total == 0:
            logger.error(f"  !! C{coarse_id} 粗簇无训练轨迹！")
            all_ok = False

    return all_ok


# ══════════════════════════════════════════════════════════════════════════════
#  顶层入口
# ══════════════════════════════════════════════════════════════════════════════

def run_chapter3_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fine_cluster_meta: Dict,
    coarse_cluster_meta: Dict,
    coarse_assignment_meta: Dict,
    fine_quality_map: Dict,
    model_dir: Path,
    val_cluster_assignments: Dict[str, Dict],
    train_global_baseline: bool = True,
) -> Dict:
    """
    第三章完整流程入口。

    执行步骤：
      步骤 16：逐簇归一化参数拟合
      步骤 17：所有模型训练
      （可选）全局混合 GRU 基线训练

    参数
    ----
    val_cluster_assignments : chapter2 步骤 15（Method B）产出的验证集簇分配字典，
                             由 run_pipeline.py 统一传入，保证训练与聚类使用同一份路由。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[第三章] 使用设备: {device}")

    # ── 步骤 16：逐簇归一化参数拟合 ─────────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("[步骤 16] 逐簇归一化参数拟合")
    all_scalers = fit_and_save_all_scalers(
        train_df=train_df,
        fine_cluster_meta=fine_cluster_meta,
        coarse_cluster_meta=coarse_cluster_meta,
        output_dir=model_dir,
    )

    # ── 收集所有训练轨迹 ID（用于全局基线）────────────────────────────────
    all_train_ids: List[str] = []
    for meta in coarse_cluster_meta.values():
        all_train_ids.extend(meta.get("traj_ids", []))
    all_train_ids = list(set(all_train_ids))

    all_val_ids: List[str] = list(
        val_df["traj_id"].unique() if "traj_id" in val_df.columns else []
    )

    logger.info(
        f"[步骤 15] 使用 chapter2 产出的验证集簇分配（{len(val_cluster_assignments)} 条轨迹）"
    )

    # ── 训练前健全性核查 ─────────────────────────────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("[核查] 训练前健全性验证...")
    ok = validate_training_prerequisites(
        fine_cluster_meta,
        coarse_cluster_meta,
        val_cluster_assignments,
        model_dir,
        train_df=train_df,
        val_df=val_df,
        coarse_assignment_meta=coarse_assignment_meta,
    )
    if not ok:
        logger.warning("[核查] 存在健全性问题，请先修复再继续训练！")

    training_results: Dict[str, Dict[str, Any]] = {}
    transfer_state_dict: Optional[Dict[str, torch.Tensor]] = None
    transfer_d_h: Optional[int] = None

    # ── 迁移学习预训练源：优先训练（或复用）全局混合 GRU ─────────────────
    global_ckpt_path = model_dir / "model_cluster_global_baseline_best.pt"
    if train_global_baseline:
        logger.info("\n" + "─"*60)
        logger.info("[基线] 全局混合 GRU 基线训练（供评估与小簇迁移初始化）")
        baseline_result = train_global_baseline_gru(
            train_df=train_df,
            val_df=val_df,
            train_traj_ids=all_train_ids,
            val_traj_ids=all_val_ids,
            output_dir=model_dir,
            device=device,
        )
        training_results["global_baseline"] = baseline_result

    if bool(getattr(CFG, "ENABLE_SMALL_CLUSTER_TRANSFER", False)) and global_ckpt_path.exists():
        ckpt = torch.load(global_ckpt_path, map_location="cpu")
        if not ckpt.get("fallback_no_finite_val", False):
            sd = ckpt.get("model_state_dict")
            if isinstance(sd, dict) and len(sd) > 0:
                transfer_state_dict = sd
                transfer_d_h = int(ckpt.get("d_h", CFG.D_H_LARGE))
                logger.info(
                    f"[Transfer] 使用 global_baseline checkpoint 初始化小簇（d_h={transfer_d_h}）"
                )
        else:
            logger.warning("[Transfer] global_baseline 为 fallback checkpoint，跳过迁移初始化")

    # ── 步骤 17：分簇模型训练（含可选迁移初始化）───────────────────────────
    logger.info("\n" + "─"*60)
    logger.info("[步骤 17] 分簇专家模型训练开始")
    cluster_results = run_training_pipeline(
        train_df=train_df,
        val_df=val_df,
        fine_cluster_meta=fine_cluster_meta,
        coarse_cluster_meta=coarse_cluster_meta,
        all_scalers=all_scalers,
        fine_quality_map=fine_quality_map,
        val_cluster_assignments=val_cluster_assignments,
        coarse_assignment_meta=coarse_assignment_meta,
        output_dir=model_dir,
        device=device,
        transfer_pretrained_state_dict=transfer_state_dict,
        transfer_pretrained_d_h=transfer_d_h,
        transfer_source_tag="global_baseline",
    )
    training_results.update(cluster_results)

    logger.info("\n[第三章] 所有模型训练完成。")
    return {
        "all_scalers": all_scalers,
        "val_cluster_assignments": val_cluster_assignments,
        "training_results": training_results,
    }
