"""
run_pipeline.py
===============
主流程运行器：按 §49 规定的顺序串联执行全部步骤。

执行顺序（方案 §49.1–§49.20）：
  §49.1  步骤 1  : 基础数据读取与过滤
  §49.2  步骤 2  : 坐标系投影
  §49.3  步骤 3  : MMSI 碰撞检测
  §49.4  步骤 4  : 分组排序与初始切段
  §49.5  步骤 5  : 停泊检测与剔除
  §49.6  步骤 6  : COG 圆周编码
  §49.7  步骤 7  : 重采样与子段检验
  §49.8  步骤 8  : 5 维特征构造
  §49.9  步骤 9  : 数据集划分
  ──────── 以上由 chapter1_preprocessing.run_preprocessing_pipeline() 完成 ────────
  §49.10 步骤 10 : 粗聚类特征构造与 PCA
  §49.11 步骤 11 : HDBSCAN 粗聚类
  §49.12 步骤 11.5: 粗簇 SSPD 矩阵计算与 Medoid 提取（含 traj_order 保存）
  §49.13 步骤 12 : 细聚类（DBSCAN, metric='precomputed'）
  §49.14 步骤 13 : 细簇 Medoid 提取与样本质量分级
  §49.15 步骤 14 : 计算推断噪声阈值
  §49.16 步骤 15 : 验证集簇分配预计算（Method B）
  ──────── 以上由 chapter2_clustering.run_clustering_pipeline() 完成 ─────────────
  §49.17 步骤 16 : 逐簇归一化参数拟合
  §49.18 步骤 17 : 模型训练（含 Method B 预计算）
  ──────── 以上由 chapter3_model_training.run_chapter3_pipeline() 完成 ────────────
  §49.19 步骤 18 : 测试集评估
  §49.20 步骤 19 : 后处理聚类验证（可选）
  ──────── 以上由 chapter4_evaluation.run_evaluation_pipeline() 完成 ─────────────

运行模式：
  python run_pipeline.py --mode trial   # 试运行（小数据量快速验证）
  python run_pipeline.py --mode full    # 完整运行
  python run_pipeline.py --mode eval    # 仅重新运行评估（模型已训练）
  python run_pipeline.py --skip-nn-baseline  # 跳过 §44.2 NN History（极慢时可加）

全终端回放（含 print）：
  默认将 stdout/stderr 写入 outputs/logs/full_terminal_<时间戳>.log；
  建议无缓冲：python -u run_pipeline.py ...
  --tee-log PATH   指定回放日志路径
  --no-tee         关闭回放文件，仅控制台 + pipeline.log
"""

import argparse
import json
import logging
import os
import warnings
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO

import numpy as np
import pandas as pd
import torch

# ── 配置 ──────────────────────────────────────────────────────────────────────
from config import CFG

# ── 各章节模块 ────────────────────────────────────────────────────────────────
from chapter1_preprocessing import run_preprocessing_pipeline
from chapter2_clustering import run_clustering_pipeline
from chapter3_model_training import run_chapter3_pipeline
from chapter4_evaluation import run_evaluation_pipeline

logger = logging.getLogger("run_pipeline")

# 全终端 tee：在 main() 中安装后再 configure_root_logging
_tee_file_handle: Optional[TextIO] = None


class _TeeTextIO:
    """同时写入主流（一般为控制台）与日志文件，便于捕获 print 与 logging。"""

    def __init__(self, primary, secondary: TextIO):
        self._primary = primary
        self._secondary = secondary

    def write(self, s):
        self._primary.write(s)
        self._primary.flush()
        self._secondary.write(s)
        self._secondary.flush()
        return len(s)

    def flush(self):
        self._primary.flush()
        self._secondary.flush()

    def __getattr__(self, name):
        return getattr(self._primary, name)


def configure_root_logging(*, tee_active: bool) -> None:
    """tee 开启时仅 StreamHandler(当前 stdout，已为 Tee)，避免与回放文件重复写入。"""
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    # 部分 PTY（尤其外层包 script 时）对仅 LF 的换行不回到行首，下一行会接在上一行末尾列之后，
    # 在 Cursor 等终端里表现为「阶梯 / 整行空格」。TTY 上用 CRLF；管道/重定向仍用 LF。
    _want_crlf = os.environ.get("AIS_LOG_STREAM_CRLF", "").strip() in ("1", "true", "yes")
    if not _want_crlf:
        try:
            _want_crlf = bool(sys.stdout.isatty())
        except Exception:
            _want_crlf = False
    sh.terminator = "\r\n" if _want_crlf else "\n"
    root.addHandler(sh)
    # 将 warnings 与 sklearn/joblib 的 stderr 告警纳入 logging，减少与 stdout 日志交错
    logging.captureWarnings(True)
    warnings.filterwarnings(
        "once",
        category=RuntimeWarning,
        module=r"^sklearn\.",
    )
    warnings.filterwarnings(
        "once",
        category=FutureWarning,
        message=".*DataFrame concatenation with empty or all-NA entries is deprecated.*",
    )
    if not tee_active:
        CFG.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(
            CFG.OUTPUT_DIR / "pipeline.log", mode="a", encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.terminator = "\n"
        root.addHandler(fh)


# ══════════════════════════════════════════════════════════════════════════════
#  目录结构初始化
# ══════════════════════════════════════════════════════════════════════════════

def init_directories() -> None:
    """创建所需输出目录。"""
    dirs = [
        CFG.OUTPUT_DIR,
        CFG.OUTPUT_DIR / "preprocessing",
        CFG.OUTPUT_DIR / "logs",
        CFG.CLUSTER_DIR,
        CFG.OUTPUT_DIR / "models",
        CFG.OUTPUT_DIR / "evaluation",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    logger.info(f"[目录] 输出根目录: {CFG.OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════════════
#  检查点保存/加载工具（避免重复计算）
# ══════════════════════════════════════════════════════════════════════════════

def _save_checkpoint(obj, path: Path, desc: str = "") -> None:
    """序列化保存中间产物（JSON 优先，失败则用 pickle）。"""
    try:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=lambda x: float(x) if hasattr(x, "__float__") else str(x))
        logger.info(f"  [Checkpoint] {desc} → {path} (JSON)")
    except (TypeError, ValueError):
        pkl_path = path.with_suffix(".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"  [Checkpoint] {desc} → {pkl_path} (pickle)")


def _load_checkpoint(path: Path, desc: str = ""):
    """加载检查点。"""
    if path.exists():
        with open(path) as f:
            obj = json.load(f)
        logger.info(f"  [加载] {desc} ← {path}")
        return obj
    pkl_path = path.with_suffix(".pkl")
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"  [加载] {desc} ← {pkl_path}")
        return obj
    return None


def _df_checkpoint_path(name: str) -> Path:
    return CFG.OUTPUT_DIR / "preprocessing" / f"{name}.parquet"


def _save_df(df: pd.DataFrame, name: str) -> None:
    path = _df_checkpoint_path(name)
    df.to_parquet(path, index=False)
    logger.info(f"  [DataFrame] 保存 {name} ({len(df)} 行) → {path}")


def _load_df(name: str) -> pd.DataFrame:
    path = _df_checkpoint_path(name)
    if path.exists():
        df = pd.read_parquet(path)
        logger.info(f"  [DataFrame] 加载 {name} ({len(df)} 行) ← {path}")
        return df
    return None


def _normalize_coarse_cluster_meta(raw) -> dict:
    """磁盘 coarse_cluster_meta.json 键为 'C0'；chapter3/4 需要 int 键 0,1,…"""
    if not raw:
        return {}
    out = {}
    for k, v in raw.items():
        cid = int(str(k).replace("C", "").replace("c", ""))
        out[cid] = v
    return out


def _normalize_fine_cluster_meta_json(raw) -> dict:
    """
    fine_cluster_meta.json 通常为扁平键 Cx_Fy；chapter3 需要 {coarse_id: {fine_id: meta}}，
    coarse_id / fine_id 为数字字符串键。
    """
    if not raw:
        return {}
    if any("_F" in str(k) for k in raw.keys()):
        fine_cluster_meta: dict = {}
        for cluster_key, meta in raw.items():
            if not isinstance(meta, dict):
                continue
            if "coarse_id" in meta and "fine_id" in meta:
                cid = str(int(meta["coarse_id"]))
                fid = str(int(meta["fine_id"]))
            else:
                parts = str(cluster_key).replace("C", "").split("_F")
                cid = parts[0]
                fid = parts[1] if len(parts) > 1 else "0"
            fine_cluster_meta.setdefault(cid, {})[fid] = meta
        return fine_cluster_meta
    out = {}
    for ck, fv in raw.items():
        cid = str(int(str(ck).replace("C", "")))
        if not isinstance(fv, dict):
            continue
        out[cid] = {str(int(str(fk).replace("F", ""))): fm for fk, fm in fv.items() if isinstance(fm, dict)}
    return out


def _expand_coarse_assignment_meta(raw, coarse_cluster_meta: dict) -> dict:
    """与跑完聚类分支一致：全局噪声阈值广播到各粗簇。"""
    if not raw:
        return {}
    if "noise_threshold_2sigma" in raw:
        return {
            str(cid): {"noise_threshold": float(raw["noise_threshold_2sigma"])}
            for cid in coarse_cluster_meta.keys()
        }
    return raw


def _load_fine_quality_map_from_disk(cluster_output_dir: Path) -> dict:
    """兼容遗留 fine_quality_map.json 与 chapter2 写入的 sample_quality_map.json。"""
    legacy = cluster_output_dir / "fine_quality_map.json"
    sample = cluster_output_dir / "sample_quality_map.json"
    if legacy.exists():
        obj = _load_checkpoint(legacy, "fine_quality_map")
        return obj if obj is not None else {}
    if not sample.exists():
        return {}
    with open(sample, encoding="utf-8") as f:
        quality_map = json.load(f)
    fine_quality_map: dict = {}
    for cluster_key, qmap in quality_map.items():
        cid = str(cluster_key).split("_", 1)[0].replace("C", "")
        fine_quality_map.setdefault(cid, {})
        for tid, qinfo in qmap.items():
            tier = qinfo.get("tier", "high") if isinstance(qinfo, dict) else str(qinfo)
            fine_quality_map[cid][tid] = tier
    return fine_quality_map


# ══════════════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(
    mode: str = "full",
    skip_preprocess: bool = False,
    skip_cluster: bool = False,
    skip_train: bool = False,
    run_postprocessing: bool = True,
    run_nn_history_baseline: Optional[bool] = None,
) -> None:
    """
    按 §49 顺序执行完整管线。

    参数
    ----
    mode             : 'trial' | 'full' | 'eval'
    skip_preprocess  : 若 True 且存在预处理检查点，直接加载
    skip_cluster     : 若 True 且存在聚类检查点，直接加载
    skip_train       : 若 True，跳过训练直接评估
    run_postprocessing: 是否执行步骤 19（§48）
    run_nn_history_baseline
        None 时使用 CFG.RUN_NN_HISTORY_BASELINE；False 跳过 §44.2 NN History 基线
    """
    total_start = time.time()
    logger.info("\n" + "═" * 70)
    logger.info(f"  AIS 轨迹预测管线启动  [mode={mode}]")
    logger.info("═" * 70 + "\n")

    # 设置试运行模式
    if mode == "trial":
        CFG.TRIAL_MODE = True
        CFG.MIN_SEG_POINTS = 10
        CFG.FINE_MIN_TRAIN_TRAJS = 5
        CFG.COARSE_MIN_TRAIN_TRAJS = 3
        logger.info("[模式] 试运行（TRIAL），使用小数据量快速验证逻辑正确性")
    else:
        CFG.TRIAL_MODE = False
        CFG.MIN_SEG_POINTS = 30
        CFG.FINE_MIN_TRAIN_TRAJS = 30
        CFG.COARSE_MIN_TRAIN_TRAJS = 20

    init_directories()

    # ──────────────────────────────────────────────────────────────────────────
    # 第一章：数据预处理（步骤 1–9）
    # ──────────────────────────────────────────────────────────────────────────

    preproc_checkpoint_tag = "preproc_done"
    preproc_meta_path = CFG.OUTPUT_DIR / "preprocessing" / "preproc_meta.json"

    if skip_preprocess and mode != "full":
        # 尝试加载预处理检查点
        train_df = _load_df("train_df")
        val_df = _load_df("val_df")
        test_df = _load_df("test_df")
        preprocessed_all_df = _load_df("preprocessed_all")
        preproc_meta = _load_checkpoint(preproc_meta_path, "preproc_meta")

        if any(x is None for x in [train_df, val_df, test_df, preprocessed_all_df]):
            logger.warning("[跳过预处理] 检查点不完整，重新执行预处理...")
            skip_preprocess = False

    if not skip_preprocess or mode == "full":
        logger.info("\n" + "═" * 60)
        logger.info("  第一章：数据预处理（步骤 1–9）")
        logger.info("═" * 60)
        t0 = time.time()

        train_df, val_df, test_df = run_preprocessing_pipeline(
            data_dir=CFG.DATA_DIR,
            output_dir=CFG.OUTPUT_DIR / "preprocessing",
            use_vectorized_mooring=True,
        )
        preprocessed_all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

        # 持久化
        _save_df(train_df, "train_df")
        _save_df(val_df, "val_df")
        _save_df(test_df, "test_df")
        _save_df(preprocessed_all_df, "preprocessed_all")

        preproc_meta = {
            "n_train": len(train_df["traj_id"].unique()),
            "n_val": len(val_df["traj_id"].unique()),
            "n_test": len(test_df["traj_id"].unique()),
            "n_train_rows": len(train_df),
            "n_val_rows": len(val_df),
            "n_test_rows": len(test_df),
            "columns": list(train_df.columns),
        }
        _save_checkpoint(preproc_meta, preproc_meta_path, "preproc_meta")

        elapsed = time.time() - t0
        logger.info(
            f"\n[第一章完成] 耗时 {elapsed:.1f}s | "
            f"训练轨迹={preproc_meta['n_train']} | "
            f"验证轨迹={preproc_meta['n_val']} | "
            f"测试轨迹={preproc_meta['n_test']}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 第二章：两级聚类（步骤 10–15）
    # ──────────────────────────────────────────────────────────────────────────

    cluster_output_dir = CFG.CLUSTER_DIR
    cluster_meta_path = cluster_output_dir / "cluster_pipeline_meta.json"

    if skip_cluster and mode not in ("full",):
        cluster_meta = _load_checkpoint(cluster_meta_path, "cluster_pipeline_meta")
        fine_cluster_meta_raw = _load_checkpoint(
            cluster_output_dir / "fine_cluster_meta.json", "fine_cluster_meta"
        )
        coarse_cluster_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_cluster_meta.json", "coarse_cluster_meta"
        )
        coarse_assignment_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_assignment_meta.json", "coarse_assignment_meta"
        )
        coarse_cluster_meta = _normalize_coarse_cluster_meta(coarse_cluster_meta_raw)
        fine_cluster_meta = _normalize_fine_cluster_meta_json(fine_cluster_meta_raw)
        coarse_assignment_meta = _expand_coarse_assignment_meta(
            coarse_assignment_meta_raw, coarse_cluster_meta
        )
        fine_quality_map = _load_fine_quality_map_from_disk(cluster_output_dir)
        # 用于 §46 健全性验证的 numpy 数组
        coarse_labels_path = cluster_output_dir / "coarse_labels.npy"
        coarse_labels = np.load(coarse_labels_path) if coarse_labels_path.exists() else np.array([])
        fine_labels_per_cluster = {}
        for flp in cluster_output_dir.glob("fine_labels_C*.npy"):
            c_id_str = flp.stem.replace("fine_labels_C", "")
            try:
                fine_labels_per_cluster[int(c_id_str)] = np.load(str(flp))
            except (ValueError, OSError):
                pass
        val_assign_path = cluster_output_dir / "val_cluster_assignments.json"
        val_cluster_assignments = {}
        if val_assign_path.exists():
            with open(val_assign_path) as f:
                val_cluster_assignments = json.load(f)

        if any(x is None for x in [fine_cluster_meta_raw, coarse_cluster_meta_raw, coarse_assignment_meta_raw]):
            logger.warning("[跳过聚类] 检查点不完整，重新执行聚类...")
            skip_cluster = False

    if not skip_cluster or mode == "full":
        logger.info("\n" + "═" * 60)
        logger.info("  第二章：两级聚类（步骤 10–15）")
        logger.info("═" * 60)
        t0 = time.time()

        cluster_result = run_clustering_pipeline(
            df_train=train_df,
            df_val=val_df,
            save_dir=cluster_output_dir,
        )
        fine_cluster_meta_raw = cluster_result["fine_cluster_meta"]
        coarse_cluster_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_cluster_meta.json", "coarse_cluster_meta"
        ) or {}
        coarse_assignment_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_assignment_meta.json", "coarse_assignment_meta"
        ) or {}

        # chapter2 -> chapter3/4 兼容：粗簇键 C0/C1 转为 0/1
        coarse_cluster_meta = {}
        for k, v in coarse_cluster_meta_raw.items():
            cid = int(str(k).replace("C", ""))
            coarse_cluster_meta[cid] = v

        # chapter2 细簇元数据为扁平键 Cx_Fy；chapter3/4 期望 {coarse_id: {fine_id: meta}}
        fine_cluster_meta = {}
        for cluster_key, meta in fine_cluster_meta_raw.items():
            if not isinstance(meta, dict):
                continue
            if "coarse_id" in meta and "fine_id" in meta:
                cid = str(int(meta["coarse_id"]))
                fid = str(int(meta["fine_id"]))
            else:
                parts = str(cluster_key).replace("C", "").split("_F")
                cid = parts[0]
                fid = parts[1] if len(parts) > 1 else "0"
            fine_cluster_meta.setdefault(cid, {})[fid] = meta

        # chapter2 的样本质量映射为 {C1_F0: {tid: {tier, ...}}}，转为 {"1": {tid: tier}}
        fine_quality_map_raw = cluster_result.get("quality_map", {})
        fine_quality_map = {}
        for cluster_key, qmap in fine_quality_map_raw.items():
            cid = str(cluster_key).split("_", 1)[0].replace("C", "")
            fine_quality_map.setdefault(cid, {})
            for tid, qinfo in qmap.items():
                tier = qinfo.get("tier", "high") if isinstance(qinfo, dict) else str(qinfo)
                fine_quality_map[cid][tid] = tier

        # chapter2 仅输出全局噪声阈值，扩展为 chapter3 所需按 coarse_id 键控结构
        if "noise_threshold_2sigma" in coarse_assignment_meta_raw:
            coarse_assignment_meta = {
                str(cid): {"noise_threshold": float(coarse_assignment_meta_raw["noise_threshold_2sigma"])}
                for cid in coarse_cluster_meta.keys()
            }
        else:
            coarse_assignment_meta = coarse_assignment_meta_raw

        # 复制 chapter2 的 medoid 文件到 models 目录，并补齐 chapter3/4 期待的细簇命名
        model_dir_for_medoids = CFG.OUTPUT_DIR / "models"
        model_dir_for_medoids.mkdir(parents=True, exist_ok=True)
        for medoid_file in cluster_output_dir.glob("medoid_*.npy"):
            shutil.copy2(medoid_file, model_dir_for_medoids / medoid_file.name)
        for traj_order_file in cluster_output_dir.glob("traj_order_C*.json"):
            shutil.copy2(traj_order_file, model_dir_for_medoids / traj_order_file.name)
        for cid, fine_map in fine_cluster_meta.items():
            for fid in fine_map.keys():
                src = cluster_output_dir / f"medoid_prefix_C{cid}_F{fid}.npy"
                dst = model_dir_for_medoids / f"medoid_fine_C{cid}_F{fid}_prefix.npy"
                if src.exists():
                    shutil.copy2(src, dst)
        coarse_labels = cluster_result.get("coarse_labels", np.array([]))
        fine_labels_per_cluster = cluster_result.get("fine_labels_per_cluster", {})
        val_cluster_assignments = cluster_result.get("val_assignments", {})

        # 持久化（chapter2 内部已保存，此处保存汇总 meta）
        _save_checkpoint(
            {
                "n_coarse_clusters": len(coarse_cluster_meta),
                "n_fine_clusters_per_coarse": {
                    k: len(v) for k, v in fine_cluster_meta.items()
                },
            },
            cluster_meta_path,
            "cluster_pipeline_meta",
        )

        elapsed = time.time() - t0
        logger.info(
            f"\n[第二章完成] 耗时 {elapsed:.1f}s | "
            f"粗聚类簇数={len(coarse_cluster_meta)}"
        )

    if mode == "eval":
        # 仅评估模式：从持久化文件重新加载聚类结果
        logger.info("[仅评估模式] 加载已有聚类结果...")
        fine_cluster_meta_raw = _load_checkpoint(
            cluster_output_dir / "fine_cluster_meta.json", "fine_cluster_meta"
        ) or {}
        coarse_cluster_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_cluster_meta.json", "coarse_cluster_meta"
        ) or {}
        coarse_assignment_meta_raw = _load_checkpoint(
            cluster_output_dir / "coarse_assignment_meta.json", "coarse_assignment_meta"
        ) or {}
        coarse_cluster_meta = _normalize_coarse_cluster_meta(coarse_cluster_meta_raw)
        fine_cluster_meta = _normalize_fine_cluster_meta_json(fine_cluster_meta_raw)
        coarse_assignment_meta = _expand_coarse_assignment_meta(
            coarse_assignment_meta_raw, coarse_cluster_meta
        )
        fine_quality_map = _load_fine_quality_map_from_disk(cluster_output_dir)
        coarse_labels = np.array([])
        fine_labels_per_cluster = {}
        for flp in cluster_output_dir.glob("fine_labels_C*.npy"):
            c_id_str = flp.stem.replace("fine_labels_C", "")
            try:
                fine_labels_per_cluster[int(c_id_str)] = np.load(str(flp))
            except (ValueError, OSError):
                pass
        val_assign_path = cluster_output_dir / "val_cluster_assignments.json"
        val_cluster_assignments = {}
        if val_assign_path.exists():
            with open(val_assign_path) as f:
                val_cluster_assignments = json.load(f)

    # ──────────────────────────────────────────────────────────────────────────
    # 第三章：分簇专家模型训练（步骤 16–17）
    # ──────────────────────────────────────────────────────────────────────────

    model_dir = CFG.OUTPUT_DIR / "models"
    training_summary_path = model_dir / "training_summary.json"

    if not skip_train and mode != "eval":
        logger.info("\n" + "═" * 60)
        logger.info("  第三章：分簇专家模型训练（步骤 16–17）")
        logger.info("═" * 60)
        t0 = time.time()

        chapter3_result = run_chapter3_pipeline(
            train_df=train_df,
            val_df=val_df,
            fine_cluster_meta=fine_cluster_meta,
            coarse_cluster_meta=coarse_cluster_meta,
            coarse_assignment_meta=coarse_assignment_meta,
            fine_quality_map=fine_quality_map,
            model_dir=model_dir,
            val_cluster_assignments=val_cluster_assignments,
            train_global_baseline=True,
        )
        all_scalers = chapter3_result["all_scalers"]
        training_results = chapter3_result["training_results"]

        elapsed = time.time() - t0
        logger.info(
            f"\n[第三章完成] 耗时 {elapsed:.1f}s | "
            f"训练模型数={len(training_results)}"
        )
    else:
        # 加载已有 scaler 和训练结果
        logger.info("[跳过训练] 加载已有 scaler 和训练结果...")
        all_scalers: dict = {}
        for p in model_dir.glob("scaler_*.json"):
            key = p.stem.replace("scaler_", "")
            with open(p) as f:
                all_scalers[key] = json.load(f)
        logger.info(f"  加载 {len(all_scalers)} 个 scaler")

        training_results = _load_checkpoint(training_summary_path, "training_summary") or {}

    # ──────────────────────────────────────────────────────────────────────────
    # 第四章：评估与验证（步骤 18–19）
    # ──────────────────────────────────────────────────────────────────────────

    logger.info("\n" + "═" * 60)
    logger.info("  第四章：评估与验证（步骤 18–19）")
    logger.info("═" * 60)
    t0 = time.time()

    eval_results = run_evaluation_pipeline(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        preprocessed_full_df=preprocessed_all_df,
        coarse_labels=coarse_labels,
        fine_labels_per_cluster=fine_labels_per_cluster,
        fine_cluster_meta=fine_cluster_meta,
        coarse_cluster_meta=coarse_cluster_meta,
        coarse_assignment_meta=coarse_assignment_meta,
        all_scalers=all_scalers,
        training_results=training_results,
        model_dir=model_dir,
        output_dir=CFG.OUTPUT_DIR / "evaluation",
        run_postprocessing=run_postprocessing,
        run_nn_history_baseline=run_nn_history_baseline,
    )

    elapsed = time.time() - t0
    logger.info(f"\n[第四章完成] 耗时 {elapsed:.1f}s")

    # ──────────────────────────────────────────────────────────────────────────
    # 最终汇总
    # ──────────────────────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    logger.info("\n" + "═" * 70)
    logger.info("  管线执行完毕")
    logger.info(f"  总耗时: {total_elapsed/60:.1f} 分钟")
    cv_ade = eval_results.get("cv_baseline", {}).get("ade", float("inf"))
    gru_ade = eval_results.get("expert_gru", {}).get("ade", float("inf"))
    logger.info(f"  CV ADE    = {cv_ade:.4f} nm")
    logger.info(f"  GRU ADE   = {gru_ade:.4f} nm")
    logger.info(f"  GRU/CV 比 = {gru_ade/max(cv_ade,1e-9):.4f}")
    logger.info("═" * 70 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  命令行入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global _tee_file_handle

    parser = argparse.ArgumentParser(
        description="AIS 港口船舶轨迹预测全流程管线"
    )
    parser.add_argument(
        "--tee-log",
        type=str,
        default=None,
        metavar="PATH",
        help="全终端回放日志路径；默认 outputs/logs/full_terminal_<时间戳>.log",
    )
    parser.add_argument(
        "--no-tee",
        action="store_true",
        help="不写入全终端回放文件（仍写 pipeline.log）",
    )
    parser.add_argument(
        "--mode",
        choices=["trial", "full", "eval"],
        default="trial",
        help=(
            "trial: 试运行（快速验证逻辑正确性） | "
            "full: 完整运行 | "
            "eval: 仅重新运行评估（跳过训练）"
        ),
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="跳过预处理（若检查点存在）",
    )
    parser.add_argument(
        "--skip-cluster",
        action="store_true",
        help="跳过聚类（若检查点存在）",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="跳过模型训练（若模型文件存在）",
    )
    parser.add_argument(
        "--no-postprocessing",
        action="store_true",
        help="不执行步骤 19 后处理聚类验证",
    )
    parser.add_argument(
        "--skip-nn-baseline",
        action="store_true",
        help="跳过 §44.2 NN History 基线（对训练集全部前缀做最近邻，数据大时极慢）",
    )
    args = parser.parse_args()

    tee_active = not args.no_tee
    tee_path_display: Optional[str] = None
    if tee_active:
        logs_dir = CFG.OUTPUT_DIR / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        tee_path = (
            Path(args.tee_log).expanduser()
            if args.tee_log
            else logs_dir / f"full_terminal_{datetime.now():%Y%m%d_%H%M%S}.log"
        )
        tee_path.parent.mkdir(parents=True, exist_ok=True)
        tee_path_display = str(tee_path.resolve())
        _tee_file_handle = open(tee_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = _TeeTextIO(sys.__stdout__, _tee_file_handle)
        sys.stderr = _TeeTextIO(sys.__stderr__, _tee_file_handle)

    configure_root_logging(tee_active=tee_active)
    if tee_path_display:
        logger.info(f"[tee] 全终端回放日志: {tee_path_display}")

    # eval 模式：仅重跑第四章评估；默认复用磁盘上的预处理/聚类/模型（与 help 文案一致）
    if args.mode == "eval":
        args.skip_train = True
        args.skip_preprocess = True
        args.skip_cluster = True

    try:
        run_full_pipeline(
            mode=args.mode,
            skip_preprocess=args.skip_preprocess,
            skip_cluster=args.skip_cluster,
            skip_train=args.skip_train,
            run_postprocessing=not args.no_postprocessing,
            run_nn_history_baseline=False if args.skip_nn_baseline else None,
        )
    finally:
        if _tee_file_handle is not None:
            try:
                _tee_file_handle.flush()
                _tee_file_handle.close()
            except Exception:
                pass
            _tee_file_handle = None
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__


if __name__ == "__main__":
    main()
