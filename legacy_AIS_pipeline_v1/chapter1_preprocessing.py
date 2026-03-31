"""
chapter1_preprocessing.py — 第一章：数据预处理管线
====================================================
严格按照方案 §1 至 §19 的顺序实现，每节对应独立函数。
全局执行顺序见方案 §49.1 至 §49.9。

核心修复点（来自审计报告）：
  [N9]  §17 差分计算必须使用含 sub_seg 后缀的新 traj_id 作为分组键
  [N10] §32/§49.15 噪声阈值使用 L_in=10 步前缀计算
  [N11] traj_order_C{c}.json 在步骤 11.5 中同步保存

约定：
  - 所有距离计算均在 UTM Zone 11N（米制）空间进行
  - Haversine 仅在最终评估的 WGS84 坐标上使用
  - 函数签名中 df 始终指代当前正在操作的 pandas DataFrame
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import numpy as np
import pandas as pd
from pyproj import Transformer

from config import CFG, DATA_DIR, OUTPUT_DIR

# 日志由入口（如 run_pipeline）统一 basicConfig；此处仅绑定 logger
logger = logging.getLogger("PreprocessingPipeline")


def _parse_basetime_utc(values: Any) -> Any:
    """
    将 BaseDateTime 列转为 UTC。MarineCadastre 原始串可能存在 ISO8601 微秒/后缀等混合格式；
    pandas 2.x 在无法统一推断格式时会逐元素解析并产生 UserWarning，显式 format='mixed'
    与原先语义一致且不再刷屏。
    """
    try:
        return pd.to_datetime(values, format="mixed", utc=True, errors="coerce")
    except TypeError:
        # pandas < 2.0 无 format='mixed'
        return pd.to_datetime(values, utc=True, errors="coerce")


# ── 全局 pyproj Transformer（WGS84 → UTM Zone 11N）[§8.1] ────────────────────
# always_xy=True：强制经度在前、纬度在后的参数顺序，调用时 (LON, LAT)
_TRANSFORMER_FWD = Transformer.from_crs(
    CFG.EPSG_WGS84, CFG.EPSG_UTM11N, always_xy=True
)
# 反向投影：UTM → WGS84，用于评估阶段 [§42.3]
_TRANSFORMER_INV = Transformer.from_crs(
    CFG.EPSG_UTM11N, CFG.EPSG_WGS84, always_xy=True
)


# ══════════════════════════════════════════════════════════════════════════════
# §1 + §2 — 原始数据读取、Class A 专属过滤
# ══════════════════════════════════════════════════════════════════════════════

def _apply_early_geo_filter(
    df: pd.DataFrame,
    source_name: str,
    return_stats: bool = False,
    *,
    verbose: bool = True,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, int, int]]:
    """
    文件级提前地理过滤（加载阶段执行）。

    目的：在拼接前直接剔除港区外样本，避免把约 96% 无效数据带入后续合并与清洗流程。
    """
    if len(df) == 0:
        return df

    lat = np.asarray(pd.to_numeric(df["LAT"], errors="coerce"), dtype=np.float64)
    lon = np.asarray(pd.to_numeric(df["LON"], errors="coerce"), dtype=np.float64)

    mask = (
        (lat >= CFG.GEO_LAT_MIN)
        & (lat <= CFG.GEO_LAT_MAX)
        & (lon >= CFG.GEO_LON_MIN)
        & (lon <= CFG.GEO_LON_MAX)
    )

    before = len(df)
    df = cast(pd.DataFrame, df.loc[mask].copy())
    removed = before - len(df)
    if removed > 0 and verbose:
        logger.info(
            f"  提前地理过滤[{source_name}]: {before} → {len(df)} "
            f"(删除 {removed}, {removed/max(before,1)*100:.1f}%)"
        )
    if return_stats:
        return df, before, len(df)
    return df

def load_single_csv(filepath: Path, *, verbose: bool = True) -> pd.DataFrame:
    """
    读取单个 MarineCadastre AIS CSV 文件 [§1.1–1.3]。

    执行顺序：
      1. 以强制 dtype 读入（MMSI 为 str，防止前导零丢失 [§1.2]）
      2. 立即执行 Class A 专属过滤 [§2.1]（在追加到合并 DataFrame 之前）
      3. 返回过滤后的 DataFrame

    参数：
        filepath: CSV 文件路径

    返回：
        Class A 过滤后的 DataFrame（仅含 REQUIRED_COLS）

    verbose :
        False 时抑制逐文件 info（供多进程缓存转换 worker 使用，避免日志交错）。
    """
    if verbose:
        logger.info(f"读取文件: {filepath.name}")

    # 仅读取所需字段，避免加载无关列占用内存
    try:
        df = pd.read_csv(
            filepath,
            usecols=lambda c: c in CFG.REQUIRED_COLS,
            dtype=CFG.READ_DTYPES,
            # 时间戳列不在 dtype 中指定，后续单独解析以强制 UTC [§1.3]
            parse_dates=False,
            low_memory=False,
        )
    except Exception as e:
        logger.error(f"读取文件 {filepath.name} 失败: {e}")
        raise

    # 确保 BaseDateTime 列存在
    if "BaseDateTime" not in df.columns:
        raise KeyError(f"文件 {filepath.name} 缺少 BaseDateTime 列")

    # [§1.3] 时间戳强制转换为 UTC 时区
    # utc=True 会将无时区信息的时间戳当作 UTC 处理，并统一输出带 UTC 时区标记的 datetime
    df["BaseDateTime"] = _parse_basetime_utc(df["BaseDateTime"])

    # [§2.2] Class A 专属过滤：保留 TransceiverClass == 'A' 的记录
    # 在每个文件读入后立即执行，节省内存（避免在合并后再过滤）
    before_count = len(df)
    df = df[df["TransceiverClass"].str.strip() == "A"].copy()
    after_count = len(df)
    logger.debug(
        f"  Class A 过滤: {before_count} → {after_count} "
        f"（删除 {before_count - after_count} 条 Class B/其他记录）"
    )

    # 提前执行地理边界过滤（拼接前）
    df = cast(pd.DataFrame, df)
    df = cast(
        pd.DataFrame,
        _apply_early_geo_filter(df, filepath.name, verbose=verbose),
    )

    return df


def load_single_zip(
    zip_path: Path,
    chunksize: int = 500_000,
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    从 ZIP 包内 CSV 读取 AIS 数据，执行与 load_single_csv 一致的早期过滤。

    参考旧版 ais_step2_filtering.py 的 read_zip_csv_chunks 实现。
    ZIP 内允许包含一个或多个 CSV 文件，逐文件分块读取以控制内存占用。

    执行顺序（与 load_single_csv 对齐）：
      1. 分块读取 CSV（强制 dtype）
      2. Class A 过滤
      3. 提前地理过滤
      4. 合并全部 chunk 后返回

    参数：
        zip_path  : ZIP 文件路径
        chunksize : read_csv 分块大小（行），控制单次内存峰值
        verbose   : False 时抑制逐段 info（多进程缓存场景）
    """
    if verbose:
        logger.info(f"读取 ZIP 文件: {zip_path.name}")

    zf = zipfile.ZipFile(zip_path)
    try:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            logger.warning(f"  ZIP {zip_path.name} 内无 CSV，跳过")
            return pd.DataFrame(columns=CFG.REQUIRED_COLS)

        frames: List[pd.DataFrame] = []

        for csv_name in csv_names:
            if verbose:
                logger.info(f"  提取: {csv_name}")
            # 先解到本地临时文件再 read_csv：避免 ZipExtFile + pandas 分块迭代在
            # 多进程 / 外置卷上偶发 OSError: [Errno 9] Bad file descriptor。
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".csv", prefix="ais_ch1_", delete=False
                ) as tf:
                    tmp_path = Path(tf.name)
                    with zf.open(csv_name) as zfin:
                        shutil.copyfileobj(zfin, tf, length=8 * 1024 * 1024)
            except Exception as e:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                logger.warning(f"  从 ZIP 解出 {csv_name} 失败: {e}")
                continue

            try:
                try:
                    chunk_iter = pd.read_csv(
                        tmp_path,
                        usecols=lambda c: c in CFG.REQUIRED_COLS,
                        dtype=CFG.READ_DTYPES,
                        parse_dates=False,
                        low_memory=False,
                        chunksize=chunksize,
                    )
                except Exception as e:
                    logger.warning(f"  读取 {csv_name} 失败: {e}")
                    continue

                for chunk in chunk_iter:
                    if "BaseDateTime" not in chunk.columns:
                        continue

                    chunk["BaseDateTime"] = _parse_basetime_utc(chunk["BaseDateTime"])

                    chunk = chunk[
                        chunk["TransceiverClass"].astype(str).str.strip() == "A"
                    ].copy()

                    chunk = cast(
                        pd.DataFrame,
                        _apply_early_geo_filter(
                            chunk, f"{zip_path.name}/{csv_name}", verbose=verbose
                        ),
                    )

                    if len(chunk) > 0:
                        frames.append(chunk)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
    finally:
        # 与上面同理：关闭阶段异常可忽略，不影响已读取的数据有效性。
        try:
            zf.close()
        except Exception as e:
            logger.warning(
                f"关闭 ZIP 文件 {zip_path.name} 时出现可忽略异常: "
                f"{type(e).__name__}: {e}"
            )

    if not frames:
        return pd.DataFrame(columns=CFG.REQUIRED_COLS)

    df = pd.concat(frames, ignore_index=True)
    if verbose:
        logger.info(f"  ZIP 合并后: {len(df)} 行")
    return df


def _resolve_preprocess_cache_workers(num_tasks: int) -> int:
    """有效 worker 数：环境变量优先，否则 CFG；并夹在 [1, num_tasks]。"""
    raw = os.environ.get("AIS_PREPROCESS_CACHE_WORKERS", "").strip()
    if raw.isdigit():
        cfg_n = max(1, int(raw))
    else:
        cfg_n = max(1, int(CFG.PREPROCESS_CACHE_MAX_WORKERS))
    return max(1, min(cfg_n, max(1, num_tasks)))


def _limit_blas_threads_in_child() -> None:
    """避免每进程内 OpenMP/MKL 再开多线程导致 CPU 过订阅（须在子进程最早阶段执行）。"""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


# (kind, src_path, data_dir, cache_dir, verbose)；kind 为 "csv" | "zip"
_RawCachePayload = Tuple[str, str, str, str, bool]
# (basename, ok, err_msg, n_rows_or_skip_flag)
_RawCacheResult = Tuple[str, bool, str, int]


def _convert_raw_to_parquet_cache_impl(
    kind: str,
    src_fp: Path,
    data_dir: Path,
    parquet_cache_dir: Path,
    *,
    verbose: bool,
) -> Tuple[Path, int]:
    """
    单文件写入 Parquet 缓存。返回 (out_fp, n_rows)；若已存在缓存则返回 (out_fp, -1) 表示跳过。

    对外置卷 + 多进程下偶发的 OSError EBADF (errno 9) 做有限次重试，并删除不完整 Parquet。
    """
    rel = src_fp.relative_to(data_dir)
    out_fp = (parquet_cache_dir / rel).with_suffix(".parquet")
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    if out_fp.exists():
        return out_fp, -1

    max_attempts = int(getattr(CFG, "PREPROCESS_CACHE_EBADF_RETRIES", 5) or 5)
    last_exc: Optional[BaseException] = None

    for attempt in range(max_attempts):
        try:
            if kind == "csv":
                df_single = load_single_csv(src_fp, verbose=verbose)
            elif kind == "zip":
                df_single = load_single_zip(src_fp, verbose=verbose)
            else:
                raise ValueError(f"未知 kind: {kind}")
            n = len(df_single)
            if n > 0:
                df_single.to_parquet(out_fp, index=False)
            else:
                pd.DataFrame(columns=CFG.REQUIRED_COLS).to_parquet(
                    out_fp, index=False
                )
            return out_fp, n
        except OSError as e:
            last_exc = e
            if getattr(e, "errno", None) == 9 and attempt + 1 < max_attempts:
                if out_fp.exists():
                    try:
                        out_fp.unlink()
                    except OSError:
                        pass
                delay = 0.4 * (attempt + 1)
                if verbose:
                    logger.warning(
                        f"  {src_fp.name} 遇 Bad file descriptor，{delay:.1f}s 后重试 "
                        f"({attempt + 1}/{max_attempts - 1})…"
                    )
                time.sleep(delay)
                continue
            raise
    raise cast(BaseException, last_exc)


def _raw_to_parquet_cache_worker(payload: _RawCachePayload) -> _RawCacheResult:
    """
    子进程入口（须顶层可 pickle）。

    返回 (源文件名, 是否成功, 错误信息或空串, 写入行数；-1 表示跳过已有缓存)。
    """
    kind, src_s, data_dir_s, cache_dir_s, verbose = payload
    src_fp = Path(src_s)
    label = src_fp.name
    try:
        _out_fp, nrows = _convert_raw_to_parquet_cache_impl(
            kind,
            src_fp,
            Path(data_dir_s),
            Path(cache_dir_s),
            verbose=verbose,
        )
        return label, True, "", nrows
    except Exception as e:
        return label, False, f"{type(e).__name__}: {e}", 0


def _run_raw_to_parquet_batch(label: str, tasks: List[Tuple[str, str, str, str]]) -> None:
    """
    将若干 CSV/ZIP 转为 Parquet 缓存。tasks 元组为 (kind, src_abs, data_dir_abs, cache_dir_abs)。

    串行时 verbose=True（日志与旧版一致）；多进程时子进程 verbose=False，由主进程汇报进度。
    """
    if not tasks:
        return

    n_workers = _resolve_preprocess_cache_workers(len(tasks))
    verbose = n_workers <= 1
    payloads: List[_RawCachePayload] = [
        (k, s, d, c, verbose) for k, s, d, c in tasks
    ]

    if n_workers <= 1:
        errors: List[Tuple[str, str]] = []
        for p in payloads:
            name, ok, err, nrows = _raw_to_parquet_cache_worker(p)
            if not ok:
                errors.append((name, err))
                logger.error(f"[{label}] 失败: {name} — {err}")
        if errors:
            raise RuntimeError(
                f"{label} 共 {len(errors)} 个文件转换失败，详见日志"
            )
        return

    logger.info(
        f"{label}：使用 {n_workers} 个进程并行转换 {len(tasks)} 个文件 "
        f"(AIS_PREPROCESS_CACHE_WORKERS 可覆盖 worker 数)…"
    )

    exec_kw: Dict[str, Any] = {
        "max_workers": n_workers,
        "initializer": _limit_blas_threads_in_child,
    }
    mchild = int(getattr(CFG, "PREPROCESS_CACHE_MAX_TASKS_PER_CHILD", 0) or 0)
    if sys.version_info >= (3, 11) and mchild > 0:
        exec_kw["max_tasks_per_child"] = mchild

    errors = []
    total = len(payloads)
    log_every = max(1, min(50, total // 25 or 1))
    done = 0

    with ProcessPoolExecutor(**exec_kw) as ex:
        future_map = {
            ex.submit(_raw_to_parquet_cache_worker, p): p for p in payloads
        }
        for fut in as_completed(future_map):
            name, ok, err, nrows = fut.result()
            done += 1
            if not ok:
                errors.append((name, err))
                logger.error(f"[{label}] ({done}/{total}) 失败: {name} — {err}")
                continue
            if nrows >= 0 and (done % log_every == 0 or done == total):
                logger.info(
                    f"[{label}] 进度 {done}/{total}，最近: {name}（{nrows} 行）"
                )

    if errors:
        failed_names = {n for n, _ in errors}
        retry_tasks = [t for t in tasks if Path(t[1]).name in failed_names]
        if retry_tasks:
            logger.warning(
                f"[{label}] {len(retry_tasks)} 个文件并行阶段失败，"
                f"主进程串行重试（减轻外置卷并发）…"
            )
            time.sleep(1.0)
            still: List[Tuple[str, str]] = []
            for t in retry_tasks:
                k, s, d, c = t
                name, ok, err, nrows = _raw_to_parquet_cache_worker(
                    (k, s, d, c, True)
                )
                if ok:
                    logger.info(
                        f"[{label}] 串行重试成功: {name}"
                        + (f"（{nrows} 行）" if nrows >= 0 else "（已存在缓存）")
                    )
                else:
                    still.append((name, err))
            errors = still

    if errors:
        head = "\n".join(f"  {n}: {e}" for n, e in errors[:15])
        more = f"\n  ... 另有 {len(errors) - 15} 个" if len(errors) > 15 else ""
        raise RuntimeError(
            f"{label} 共 {len(errors)} 个文件转换失败:\n{head}{more}"
        )


def load_single_parquet(
    filepath: Path,
    collect_geo_stats: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, int, int]]:
    """
    读取单个 Parquet 文件并执行与 CSV 路径一致的早期过滤。
    """
    logger.info(f"读取文件: {filepath.name}")

    try:
        df = pd.read_parquet(filepath)
    except Exception as e:
        logger.error(f"读取文件 {filepath.name} 失败: {e}")
        raise

    # 对齐最小字段集合
    missing_cols = [c for c in CFG.REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise KeyError(f"文件 {filepath.name} 缺少字段: {missing_cols}")
    df = df[CFG.REQUIRED_COLS].copy()

    # 强制时间列为 UTC
    df["BaseDateTime"] = _parse_basetime_utc(df["BaseDateTime"])

    # Class A 过滤
    before_count = len(df)
    df = df[df["TransceiverClass"].astype(str).str.strip() == "A"].copy()
    after_count = len(df)
    logger.debug(
        f"  Class A 过滤: {before_count} → {after_count} "
        f"（删除 {before_count - after_count} 条 Class B/其他记录）"
    )

    # 提前执行地理边界过滤（拼接前）
    if collect_geo_stats:
        return _apply_early_geo_filter(df, filepath.name, return_stats=True)
    return _apply_early_geo_filter(df, filepath.name)


def _build_parquet_cache_from_csv(data_dir: Path, parquet_cache_dir: Path) -> List[Path]:
    """
    将原始 CSV / ZIP 文件首次转换为 Parquet 缓存并返回缓存文件列表。

    参考旧版 ais_step2_filtering.py 的数据摄入策略：
      - CSV: 逐文件读取 → Class A + 地理过滤 → 存为 Parquet
      - ZIP: 解包内部 CSV → 同上流程 → 存为 Parquet
    已存在的缓存文件跳过（增量转换）。
    多文件待转换时按 CFG 并行（见 _run_raw_to_parquet_batch；环境变量
    AIS_PREPROCESS_CACHE_WORKERS 可覆盖 worker 数）。

    返回：缓存 Parquet 文件路径列表（可能为空）
    """
    csv_files = sorted(data_dir.glob("**/*.csv"))
    zip_files = sorted(data_dir.glob("**/*.zip"))

    if not csv_files and not zip_files:
        return []

    parquet_cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_files: List[Path] = []

    data_dir_s = str(data_dir.resolve())
    cache_dir_s = str(parquet_cache_dir.resolve())

    # ── CSV → Parquet ────────────────────────────────────────────────────────
    if csv_files:
        logger.info(f"发现 {len(csv_files)} 个 CSV 文件，开始转换为 Parquet 缓存…")
        csv_tasks: List[Tuple[str, str, str, str]] = []
        for csv_fp in csv_files:
            rel = csv_fp.relative_to(data_dir)
            out_fp = (parquet_cache_dir / rel).with_suffix(".parquet")
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            parquet_files.append(out_fp)
            if not out_fp.exists():
                csv_tasks.append(
                    ("csv", str(csv_fp.resolve()), data_dir_s, cache_dir_s)
                )
        _run_raw_to_parquet_batch("CSV→Parquet", csv_tasks)

    # ── ZIP → Parquet ────────────────────────────────────────────────────────
    if zip_files:
        logger.info(f"发现 {len(zip_files)} 个 ZIP 文件，开始提取 CSV 并转换为 Parquet 缓存…")
        zip_tasks: List[Tuple[str, str, str, str]] = []
        for zip_fp in zip_files:
            rel = zip_fp.relative_to(data_dir)
            out_fp = (parquet_cache_dir / rel).with_suffix(".parquet")
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            parquet_files.append(out_fp)
            if not out_fp.exists():
                zip_tasks.append(
                    ("zip", str(zip_fp.resolve()), data_dir_s, cache_dir_s)
                )
        _run_raw_to_parquet_batch("ZIP→Parquet", zip_tasks)

    logger.info(
        f"原始数据 → Parquet 缓存完成: {len(parquet_files)} 个文件，"
        f"缓存目录: {parquet_cache_dir}"
    )
    return parquet_files


def load_all_data_parquet_first(data_dir: Path) -> pd.DataFrame:
    """
    统一数据加载入口（Parquet 优先，CSV/ZIP 自动转换）。

    策略：
      1. 优先查找 data_dir 下的原生 Parquet 文件
      2. 若无 Parquet，自动搜索 CSV / ZIP 文件，转换为 Parquet 缓存后再加载
         （参考旧版 ais_step2_filtering.py 的 ZIP→CSV→Parquet 流程）
      3. 若连 CSV / ZIP 都没有，报错

    所有文件在读取时均执行：Class A 过滤 + 提前地理过滤。
    合并后执行多批次去重：以 (MMSI_str, BaseDateTime) 为联合主键 [§10.2]。

    返回：
        合并去重后的 DataFrame
    """
    # ── 第一优先级：原生 Parquet 文件（排除 datasets 内旧版 _parquet_cache）──
    parquet_files = sorted(
        p for p in data_dir.glob("**/*.parquet")
        if "_parquet_cache" not in str(p)
    )

    # ── 第二优先级：CSV / ZIP → Parquet 自动转换 ─────────────────────────────
    if not parquet_files:
        logger.info(
            f"在 {data_dir} 下未找到原生 Parquet 文件，"
            "尝试从 CSV / ZIP 自动转换…"
        )
        cache_dir = Path(CFG.PARQUET_CACHE_DIR)
        cache_dir.mkdir(parents=True, exist_ok=True)
        parquet_files = _build_parquet_cache_from_csv(data_dir, cache_dir)

    if not parquet_files:
        raise FileNotFoundError(
            f"在 {data_dir} 下未找到任何可用的数据文件（Parquet / CSV / ZIP）。"
            "请将原始 AIS 数据放入该目录后重新运行。"
        )

    logger.info(f"发现 {len(parquet_files)} 个 Parquet 文件，开始逐文件读取…")
    frames: List[pd.DataFrame] = []
    geo_total_before = 0
    geo_total_after = 0

    for fp in parquet_files:
        try:
            result = load_single_parquet(fp, collect_geo_stats=True)
            df_single, before_geo, after_geo = cast(Tuple[pd.DataFrame, int, int], result)
            geo_total_before += before_geo
            geo_total_after += after_geo
            if len(df_single) > 0:
                frames.append(df_single)
        except Exception as e:
            logger.warning(f"跳过文件 {fp.name}（原因: {e}）")

    if geo_total_before > 0:
        geo_removed = geo_total_before - geo_total_after
        logger.info(
            f"提前地理过滤汇总: {geo_total_before} → {geo_total_after} "
            f"(删除 {geo_removed}, 总削减率 {geo_removed/geo_total_before*100:.1f}%)"
        )

    if not frames:
        raise RuntimeError("所有数据文件（Parquet / CSV / ZIP）均无有效 Class A 数据")

    logger.info("合并所有批次文件…")
    df_all = pd.concat(frames, ignore_index=True)
    logger.info(f"合并后总行数: {len(df_all)}")

    # [§10.2] 多批次去重：以 (MMSI_str, BaseDateTime) 为联合主键
    # 消除批次文件边界处（月末/月初）的重叠记录，防止零时间差分母
    dup_before = len(df_all)
    df_all = df_all.drop_duplicates(subset=["MMSI", "BaseDateTime"], keep="first")
    logger.info(
        f"批次边界去重: 删除 {dup_before - len(df_all)} 条跨批次重复记录"
    )

    return df_all


# ══════════════════════════════════════════════════════════════════════════════
# §1.2 — MMSI 字符串校验与转换
# ══════════════════════════════════════════════════════════════════════════════

def validate_and_convert_mmsi(df: pd.DataFrame) -> pd.DataFrame:
    """
    MMSI 字段两项硬性校验 [§1.2]：
      1. 字符串长度严格等于 9 位
      2. 全部字符均为数字字符

    通过校验后转换为 int64，失败的记录整行删除。

    注：MMSI 字符串校验必须在 dtype 强制读取（str）之后立即执行，
    不可等到后续 int 运算时才暴露前导零丢失问题。
    """
    initial_count = len(df)

    # 去除可能存在的空白字符
    df["MMSI"] = df["MMSI"].str.strip()

    # 校验：长度 == 9 且全为数字
    mask_valid = (df["MMSI"].str.len() == CFG.MMSI_LEN) & \
                 (df["MMSI"].str.isdigit())

    n_invalid = (~mask_valid).sum()
    if n_invalid > 0:
        logger.warning(f"MMSI 格式校验: 删除 {n_invalid} 条格式不合法记录")
    df = df[mask_valid].copy()

    # 校验通过后转换为 int64，便于后续数值比较
    df["MMSI"] = df["MMSI"].astype(np.int64)

    logger.info(
        f"MMSI 校验: {initial_count} → {len(df)} "
        f"（删除 {initial_count - len(df)} 条）"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §3 — 船型过滤（MMSI 级多数票策略）
# ══════════════════════════════════════════════════════════════════════════════

def filter_vessel_type_majority_vote(df: pd.DataFrame) -> pd.DataFrame:
    """
    船型过滤：在 MMSI 级别执行多数票策略 [§3.2–3.3]。

    步骤：
      1. 对每个 MMSI，统计合法船型值（70–89）中出现频率最高的值
      2. 将该多数票船型填回该 MMSI 的全部记录
      3. 按 VesselType 过滤，只保留值在 [70, 89] 的记录

    不可按行级别过滤，原因：同一艘船的部分报文因固件问题可能填写 0，
    按行过滤会在轨迹中间制造人为的时间断裂 [§3.2]。
    """
    logger.info("船型过滤（MMSI 级多数票策略）…")
    initial_count = len(df)
    initial_mmsi = df["MMSI"].nunique()

    # 将 VesselType 转换为 int（跳过 NaN），便于范围比较
    # Int16 是可空整数，需显式处理 pd.NA
    df["VesselType"] = pd.to_numeric(df["VesselType"], errors="coerce")

    def majority_vessel_type(group: pd.Series) -> Optional[int]:
        """
        返回该 MMSI 在 [70, 89] 范围内出现频率最高的合法船型值。
        若无任何合法记录，返回 None（该 MMSI 整体丢弃）。
        """
        valid = group[group.between(
            CFG.VESSEL_TYPE_MIN, CFG.VESSEL_TYPE_MAX
        )]
        if valid.empty:
            return None
        return int(valid.mode().iloc[0])

    # 对每个 MMSI 计算多数票船型
    majority_map: Dict[int, Optional[int]] = (
        df.groupby("MMSI")["VesselType"]
        .apply(majority_vessel_type)
        .to_dict()
    )

    # 将多数票船型回填到全量记录
    df["VesselType_majority"] = df["MMSI"].map(majority_map)

    # 删除无法填充（majority 为 None）的 MMSI 的全部记录 [§3.3]
    n_no_valid = df["VesselType_majority"].isna().sum()
    if n_no_valid > 0:
        logger.warning(
            f"  {df[df['VesselType_majority'].isna()]['MMSI'].nunique()} 个 MMSI "
            f"在 [{CFG.VESSEL_TYPE_MIN}, {CFG.VESSEL_TYPE_MAX}] 内无有效船型，整体丢弃"
        )

    # 用多数票船型替换原始列，然后过滤
    df["VesselType"] = df["VesselType_majority"].astype("Int16")
    df = df.drop(columns=["VesselType_majority"])
    df = df[
        df["VesselType"].notna() &
        df["VesselType"].between(CFG.VESSEL_TYPE_MIN, CFG.VESSEL_TYPE_MAX)
    ].copy()

    logger.info(
        f"船型过滤完成: {initial_mmsi} → {df['MMSI'].nunique()} 个 MMSI, "
        f"{initial_count} → {len(df)} 条记录"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §4 — AIS 协议特殊编码值处理
# ══════════════════════════════════════════════════════════════════════════════

def handle_ais_special_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    处理 AIS 协议规定的特殊编码值 [§4.1–4.5]。

    规则汇总：
      LAT == 91.0     → 删除整行（定位不可用，缺少核心空间信息）
      LON == 181.0    → 删除整行（定位不可用）
      SOG == 102.3    → 设为 NaN（速度不可用，位置信息仍可用）
      COG == 360.0    → 归零为 0.0（正北等价值，物理含义等同 0.0）
      Heading == 511  → 设为 NaN（传感器未安装/不可用）
      Status == 15    → 设为 NaN（状态未定义）
    """
    initial_count = len(df)

    # [§4.1] LAT=91：删除整行
    n_lat_unavail = (df["LAT"] == CFG.AIS_LAT_UNAVAIL).sum()
    df = df[df["LAT"] != CFG.AIS_LAT_UNAVAIL].copy()
    if n_lat_unavail:
        logger.info(f"  AIS 特殊值 LAT=91: 删除 {n_lat_unavail} 行")

    # [§4.1] LON=181：删除整行
    n_lon_unavail = (df["LON"] == CFG.AIS_LON_UNAVAIL).sum()
    df = df[df["LON"] != CFG.AIS_LON_UNAVAIL].copy()
    if n_lon_unavail:
        logger.info(f"  AIS 特殊值 LON=181: 删除 {n_lon_unavail} 行")

    # [§4.2] SOG=102.3：设为 NaN（不删行）
    n_sog_unavail = (df["SOG"] == CFG.AIS_SOG_UNAVAIL).sum()
    df.loc[df["SOG"] == CFG.AIS_SOG_UNAVAIL, "SOG"] = np.nan
    if n_sog_unavail:
        logger.info(f"  AIS 特殊值 SOG=102.3: 设为 NaN（{n_sog_unavail} 条）")

    # [§4.3] COG=360.0：归零为 0.0（正北等价值）
    n_cog_north = (df["COG"] == CFG.AIS_COG_NORTH).sum()
    df.loc[df["COG"] == CFG.AIS_COG_NORTH, "COG"] = 0.0
    if n_cog_north:
        logger.info(f"  AIS 特殊值 COG=360: 归零为 0.0（{n_cog_north} 条）")

    # [§4.4] Heading=511：设为 NaN（不删行）
    n_heading_unavail = (df["Heading"] == CFG.AIS_HEADING_UNAVAIL).sum()
    df.loc[df["Heading"] == CFG.AIS_HEADING_UNAVAIL, "Heading"] = np.nan
    if n_heading_unavail:
        logger.info(f"  AIS 特殊值 Heading=511: 设为 NaN（{n_heading_unavail} 条）")

    # [§4.5] Status=15：设为 NaN（不删行）
    n_status_undef = (df["Status"] == CFG.AIS_STATUS_UNDEF).sum()
    df.loc[df["Status"] == CFG.AIS_STATUS_UNDEF, "Status"] = pd.NA
    if n_status_undef:
        logger.info(f"  AIS 特殊值 Status=15: 设为 NaN（{n_status_undef} 条）")

    logger.info(
        f"AIS 特殊编码值处理: {initial_count} → {len(df)} 行"
        f"（净删除 {initial_count - len(df)} 行）"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §5 — 物理合法范围过滤
# ══════════════════════════════════════════════════════════════════════════════

def filter_physical_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """
    物理合法性检查，每步单独打印剔除行数 [§5]。

    注意：
      - SOG 范围过滤时，NaN 值（由 §4.2 产生）不参与比较，不被误删
      - COG 过滤时，360.0 已在 §4.3 归零，此处只删真正超范围的异常值
      - MMSI 范围过滤：去除以 9 开头的助航设备和以 00 开头的组呼码 [§5.5]
    """
    def _filter_and_log(mask: pd.Series, description: str) -> pd.Series:
        """应用过滤掩码并记录删除行数。"""
        n_before = mask.sum()
        n_total = len(mask)
        n_removed = n_total - n_before
        if n_removed:
            logger.info(f"  物理过滤 {description}: 删除 {n_removed} 行")
        return mask

    # [§5.2] LAT 合法范围 [-90, 90]
    mask_lat = df["LAT"].between(CFG.LAT_MIN, CFG.LAT_MAX)
    n_rm = (~mask_lat).sum()
    if n_rm: logger.info(f"  物理过滤 LAT: 删除 {n_rm} 行")
    df = df[mask_lat].copy()

    # [§5.2] LON 合法范围 [-180, 180]
    mask_lon = df["LON"].between(CFG.LON_MIN, CFG.LON_MAX)
    n_rm = (~mask_lon).sum()
    if n_rm: logger.info(f"  物理过滤 LON: 删除 {n_rm} 行")
    df = df[mask_lon].copy()

    # [§5.3] COG 合法范围 [0, 360)（360.0 已归零，此步只删真正超范围值）
    mask_cog = df["COG"].between(CFG.COG_MIN, CFG.COG_MAX, inclusive="left") | df["COG"].isna()
    n_rm = (~mask_cog).sum()
    if n_rm: logger.info(f"  物理过滤 COG: 删除 {n_rm} 行")
    df = df[mask_cog].copy()

    # [§5.4] SOG 合法范围 [0, 25]（NaN 由于无法与数字比较，保留不删）
    mask_sog = df["SOG"].between(CFG.SOG_MIN, CFG.SOG_MAX) | df["SOG"].isna()
    n_rm = (~mask_sog).sum()
    if n_rm: logger.info(f"  物理过滤 SOG: 删除 {n_rm} 行")
    df = df[mask_sog].copy()

    # [§5.5] MMSI 合法范围 [200000000, 776000000]
    # 还需排除以 9 开头（助航设备）和以 00 开头（组呼码）的 MMSI
    mask_mmsi = (
        df["MMSI"].between(CFG.MMSI_MIN, CFG.MMSI_MAX) &
        ~df["MMSI"].astype(str).str.startswith("9") &
        ~df["MMSI"].astype(str).str.startswith("00")
    )
    n_rm = (~mask_mmsi).sum()
    if n_rm: logger.info(f"  物理过滤 MMSI: 删除 {n_rm} 行")
    df = df[mask_mmsi].copy()

    return df


# ══════════════════════════════════════════════════════════════════════════════
# §6 — 地理边界过滤
# ══════════════════════════════════════════════════════════════════════════════

def filter_geographic_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """
    地理边界过滤：保留 Long Beach/洛杉矶港区及其外海近岸水域 [§6]。

    边界：LAT ∈ [33.50, 33.90]，LON ∈ [-118.50, -117.80]。
    此步是整个管线中数据量削减最显著的操作（约削减 96%）[§6.2]。
    """
    before_mmsi = df["MMSI"].nunique()
    before_count = len(df)

    mask = (
        df["LAT"].between(CFG.GEO_LAT_MIN, CFG.GEO_LAT_MAX) &
        df["LON"].between(CFG.GEO_LON_MIN, CFG.GEO_LON_MAX)
    )
    df = df[mask].copy()

    after_mmsi = df["MMSI"].nunique()
    logger.info(
        f"地理边界过滤: {before_count} → {len(df)} 行, "
        f"{before_mmsi} → {after_mmsi} 个 MMSI "
        f"（削减 {(1 - len(df)/before_count)*100:.1f}% 数据）"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §7 — 重复行处理
# ══════════════════════════════════════════════════════════════════════════════

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    以 (MMSI, BaseDateTime) 为联合主键处理重复记录 [§7]。

    优先级规则（同秒内多条记录时）[§7.2]：
      1. 优先保留 SOG 和 COG 均为非空的记录
      2. 若多条均非空，保留 Status 为非 NaN 的（更具信息量）
      3. 若仍无法区分，保留第一条（最早入库）

    完全相同内容的重复行直接删除。
    """
    initial_count = len(df)

    # 首先删除内容完全相同的重复行
    df = df.drop_duplicates()
    n_exact_dup = initial_count - len(df)
    if n_exact_dup:
        logger.info(f"  完全相同重复行: 删除 {n_exact_dup} 行")

    # 对同 (MMSI, BaseDateTime) 的多条记录排序，满足优先级规则
    # 优先级排序键：SOG 非空 → COG 非空 → Status 非空 → 原始顺序
    df["_sog_valid"] = df["SOG"].notna().astype(int)
    df["_cog_valid"] = df["COG"].notna().astype(int)
    df["_status_valid"] = df["Status"].notna().astype(int)

    # 降序排列（1 排在 0 之前），相同时保留第一条
    df = df.sort_values(
        ["MMSI", "BaseDateTime", "_sog_valid", "_cog_valid", "_status_valid"],
        ascending=[True, True, False, False, False]
    )
    df = df.drop_duplicates(subset=["MMSI", "BaseDateTime"], keep="first")
    df = df.drop(columns=["_sog_valid", "_cog_valid", "_status_valid"])

    n_removed = initial_count - len(df)
    logger.info(
        f"重复行处理完成: 共删除 {n_removed} 行重复记录"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §8 — 坐标系投影（WGS84 → UTM Zone 11N）
# ══════════════════════════════════════════════════════════════════════════════

def project_to_utm(df: pd.DataFrame) -> pd.DataFrame:
    """
    将 WGS84 经纬度坐标投影到 UTM Zone 11N（EPSG:32611）[§8]。

    生成 x_m（东向，米）和 y_m（北向，米）两列。
    此后管线中所有距离计算均在 UTM 米制空间进行。

    投影参数：always_xy=True（经度在前，纬度在后）[§8.1]。
    调用顺序：LON 列在前，LAT 列在后，不可颠倒。
    """
    logger.info("坐标系投影: WGS84 → UTM Zone 11N…")

    # 批量向量化投影（比逐行调用快约 100 倍）
    x_m_arr, y_m_arr = _TRANSFORMER_FWD.transform(
        df["LON"].to_numpy(),  # 经度在前（always_xy=True）
        df["LAT"].to_numpy()   # 纬度在后
    )

    df = df.copy()
    df["x_m"] = x_m_arr.astype(np.float64)
    df["y_m"] = y_m_arr.astype(np.float64)

    logger.info(
        f"投影完成: x_m ∈ [{df['x_m'].min():.0f}, {df['x_m'].max():.0f}] m, "
        f"y_m ∈ [{df['y_m'].min():.0f}, {df['y_m'].max():.0f}] m"
    )
    return df


def utm_to_wgs84_batch(x_m: np.ndarray, y_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量反投影：UTM Zone 11N → WGS84 [§42.3]。

    返回：(LAT 数组, LON 数组)
    注意：always_xy=True 时 transform 输出顺序为 (LON, LAT)，需交换。
    """
    lon_arr, lat_arr = _TRANSFORMER_INV.transform(x_m, y_m)
    return lat_arr, lon_arr  # 返回 (LAT, LON) 顺序


# ══════════════════════════════════════════════════════════════════════════════
# §9 — MMSI 碰撞检测
# ══════════════════════════════════════════════════════════════════════════════

def detect_mmsi_collisions(df: pd.DataFrame) -> pd.DataFrame:
    """
    MMSI 碰撞检测：识别同一 MMSI 在极短时间内出现在相距极远位置的记录 [§9]。

    必须在坐标投影后执行（依赖 x_m, y_m 列）[§9.1]。
    检测逻辑：
      - 按 MMSI 分组，按时间排序
      - 计算相邻记录的时间差（dt_s）和 UTM 空间位移（disp_m）
      - 隐含速度 = disp_m / dt_s（m/s）
      - 若隐含速度 > 80 m/s（≈155节）且 dt_s ≤ 3600 s，标记为碰撞点

    碰撞点处理：在后续四层切段中作为强制切段触发条件 [§9.4]。
    """
    logger.info("MMSI 碰撞检测…")

    # 按 MMSI 和时间排序
    df = df.sort_values(["MMSI", "BaseDateTime"]).copy()

    # 时间差（秒）
    df["_dt_s"] = (
        df.groupby("MMSI")["BaseDateTime"]
        .diff()
        .dt.total_seconds()
    )

    # UTM 位移（米）
    df["_dx_m"] = df.groupby("MMSI")["x_m"].diff()
    df["_dy_m"] = df.groupby("MMSI")["y_m"].diff()
    df["_disp_m"] = np.sqrt(df["_dx_m"] ** 2 + df["_dy_m"] ** 2)

    # 隐含速度（m/s），dt_s=0 时设为 NaN 防止除零
    df["_implied_speed_ms"] = np.where(
        df["_dt_s"].isna() | (df["_dt_s"] == 0),
        np.nan,
        df["_disp_m"] / df["_dt_s"]
    )

    # 碰撞标记：隐含速度超阈值 且 时间差在合理范围内
    df["mmsi_collision"] = (
        df["_implied_speed_ms"] > CFG.COLLISION_SPEED_THRESH_MS
    ) & (
        df["_dt_s"] <= CFG.COLLISION_TIME_MAX_S
    )

    n_collision_records = df["mmsi_collision"].sum()
    n_collision_mmsi = df[df["mmsi_collision"]]["MMSI"].nunique()
    collision_ratio = n_collision_mmsi / df["MMSI"].nunique()

    logger.info(
        f"碰撞检测: {n_collision_records} 个碰撞点, "
        f"涉及 {n_collision_mmsi} 个 MMSI "
        f"（{collision_ratio*100:.1f}%）"
    )

    # [§19.4] 健全性验证
    if collision_ratio > CFG.COLLISION_RATE_MAX:
        logger.warning(
            f"MMSI 碰撞比例 {collision_ratio*100:.1f}% > {CFG.COLLISION_RATE_MAX*100:.0f}%，"
            "建议检查地理边界过滤参数是否过宽"
        )

    # 清理临时列
    df = df.drop(columns=["_dt_s", "_dx_m", "_dy_m", "_disp_m", "_implied_speed_ms"])
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §10–11 — 分组排序与四层切段
# ══════════════════════════════════════════════════════════════════════════════

def sort_by_mmsi_time(df: pd.DataFrame) -> pd.DataFrame:
    """按 MMSI 分组，组内按 BaseDateTime 升序排列 [§10.1]。"""
    df = df.sort_values(["MMSI", "BaseDateTime"], ignore_index=True)
    return df


def _compute_segment_triggers(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算四层切段所需的辅助列：时间差、位移、隐含速度。
    内部函数，供 assign_trajectory_ids 调用。
    """
    df = df.sort_values(["MMSI", "BaseDateTime"]).copy()

    # 时间差（秒）：组内相邻点之间的时间差，组首为 NaN
    df["_dt_s"] = (
        df.groupby("MMSI")["BaseDateTime"].diff().dt.total_seconds()
    )

    # UTM 位移（米）
    df["_dx"] = df.groupby("MMSI")["x_m"].diff()
    df["_dy"] = df.groupby("MMSI")["y_m"].diff()
    df["_disp_m"] = np.sqrt(df["_dx"] ** 2 + df["_dy"] ** 2)

    # 隐含速度（m/s），防止除零
    df["_speed_ms"] = np.where(
        df["_dt_s"].isna() | (df["_dt_s"] <= 0),
        np.nan,
        df["_disp_m"] / df["_dt_s"]
    )
    return df


def assign_trajectory_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    四层切段条件，为每个连续段赋予唯一 traj_id [§11]。

    traj_id 格式："{MMSI}_{segment_counter}"（sub_seg 后缀在重采样后添加）

    四层切段（由强到弱，任意一层满足即切段）：
      第一层: dt_s > 3600 s（绝对时间断裂）[§11.2]
      第二层: implied_speed > 25 m/s（坐标跳变）[§11.3]
      第三层: mmsi_collision == True [§11.4]
      第四层: 600 s < dt_s ≤ 3600 s（软断口标记，不切段）[§11.5]

    第三层：包含碰撞点的段整体丢弃（见后续 dropna/碰撞段过滤）。
    """
    logger.info("四层切段条件 → 赋予 traj_id…")

    df = _compute_segment_triggers(df)

    # 切段触发条件（第一、二、三层）
    cut = (
        (df["_dt_s"] > CFG.SEG_TIME_BREAK_S) |            # 第一层
        (df["_speed_ms"] > CFG.SEG_SPEED_BREAK_MS) |       # 第二层
        (df["mmsi_collision"] == True) |                    # 第三层
        df["_dt_s"].isna()                                  # 每个 MMSI 的首点
    )

    # 第四层：软断口标记（不影响切段，仅供停泊检测参考）[§11.5]
    df["soft_break"] = (
        df["_dt_s"].between(
            CFG.SEG_SOFT_BREAK_MIN_S,
            CFG.SEG_SOFT_BREAK_MAX_S,
            inclusive="right"
        )
    ).fillna(False)

    # 在每个 MMSI 内累加切段计数
    df["_seg_counter"] = cut.groupby(df["MMSI"]).cumsum().astype(int)
    df["traj_id"] = df["MMSI"].astype(str) + "_" + df["_seg_counter"].astype(str)

    # 清理临时列
    df = df.drop(columns=["_dt_s", "_dx", "_dy", "_disp_m", "_speed_ms", "_seg_counter"])

    # 标记并丢弃包含碰撞点的轨迹段 [§9.4, §11.4]
    collision_traj_ids = set(df[df["mmsi_collision"] == True]["traj_id"].unique())
    n_collision_trajs = len(collision_traj_ids)
    if collision_traj_ids:
        df = df[~df["traj_id"].isin(collision_traj_ids)].copy()
        logger.info(
            f"碰撞段丢弃: {n_collision_trajs} 个轨迹段（包含碰撞点）整体删除"
        )

    n_trajs = df["traj_id"].nunique()
    logger.info(f"切段完成: 共生成 {n_trajs} 个轨迹段 (traj_id)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §12 — 停泊点与锚泊段识别
# ══════════════════════════════════════════════════════════════════════════════

def _is_mooring_window_numpy(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    sog_arr: np.ndarray,
    status_arr: np.ndarray,
    ts_arr: np.ndarray,
    start_idx: int,
    window_s: float,
    sog_thresh: float,
    disp_thresh: float,
    min_consec: int,
) -> bool:
    """
    对单点 start_idx 检查其向后 window_s 秒内的停泊条件 [§12.3–12.4]。

    条件 A（SOG 低速连续）：连续至少 min_consec 个点 SOG < sog_thresh 节
    条件 B（空间位移极差）：窗口内所有点 UTM 位移极差 < disp_thresh 米
    需 A 且 B 同时满足。

    条件 C（nav_status 直接判定）：Status ∈ {1, 5, 6}，直接判为停泊点。
    """
    # 条件 C：nav_status 直接标记 [§12.2]
    if not np.isnan(status_arr[start_idx]) and int(status_arr[start_idx]) in CFG.MOORING_STATUS_SET:
        return True

    # 收集窗口内的点（向后看 window_s 秒）
    t0 = ts_arr[start_idx]
    window_indices = []
    for j in range(start_idx, len(ts_arr)):
        if (ts_arr[j] - t0) > window_s:
            break
        window_indices.append(j)

    if len(window_indices) < min_consec:
        return False

    # 条件 A：窗口内所有点 SOG < sog_thresh（NaN 视为低速，保守处理）
    sog_vals = sog_arr[window_indices]
    sog_low = np.all((sog_vals < sog_thresh) | np.isnan(sog_vals))
    if not sog_low:
        return False

    # 额外检查：连续 min_consec 个点的 SOG 均低于阈值
    consec_low_count = 0
    for j in window_indices:
        if np.isnan(sog_arr[j]) or sog_arr[j] < sog_thresh:
            consec_low_count += 1
            if consec_low_count >= min_consec:
                break
        else:
            consec_low_count = 0
    if consec_low_count < min_consec:
        return False

    # 条件 B：UTM 位移极差 < disp_thresh [§12.4]
    x_window = x_arr[window_indices]
    y_window = y_arr[window_indices]
    x_range = x_window.max() - x_window.min()
    y_range = y_window.max() - y_window.min()
    disp_range = np.sqrt(x_range ** 2 + y_range ** 2)

    return disp_range < disp_thresh


def detect_and_remove_mooring(df: pd.DataFrame) -> pd.DataFrame:
    """
    停泊检测与剔除 [§12]。

    在原始高频数据（约每 70 秒一报）上执行，每个 traj_id 独立处理。
    使用 numpy 数组 + while 指针扫描，而非 pandas rolling [§12.1]。

    返回：剔除停泊点后的 DataFrame。
    """
    logger.info("停泊检测与剔除…")
    initial_count = len(df)

    all_mooring_flags: List[bool] = [False] * len(df)

    df = df.sort_values(["traj_id", "BaseDateTime"]).copy()
    df_indices = df.index.to_numpy()

    for traj_id, group in df.groupby("traj_id", sort=False):
        x_arr  = group["x_m"].to_numpy(dtype=np.float64)
        y_arr  = group["y_m"].to_numpy(dtype=np.float64)
        sog_arr = group["SOG"].to_numpy(dtype=np.float64)
        # Status 可能是 pd.NA，需转换为 float（NaN 表示未知）
        status_arr = pd.to_numeric(group["Status"], errors="coerce").to_numpy(dtype=np.float64)
        ts_arr = group["BaseDateTime"].astype(np.int64).to_numpy() / 1e9  # 转为 Unix 时间戳（秒）
        local_indices = np.where(df.index.isin(group.index))[0]

        i = 0
        while i < len(x_arr):
            if _is_mooring_window_numpy(
                x_arr, y_arr, sog_arr, status_arr, ts_arr,
                i,
                CFG.MOORING_WINDOW_S,
                CFG.MOORING_SOG_THRESH_KN,
                CFG.MOORING_DISP_THRESH_M,
                CFG.MOORING_MIN_CONSEC_PTS,
            ):
                all_mooring_flags[local_indices[i]] = True
            i += 1

    df["_is_mooring"] = all_mooring_flags
    n_mooring = df["_is_mooring"].sum()
    df = df[~df["_is_mooring"]].drop(columns=["_is_mooring"]).copy()

    mooring_removal_rate = n_mooring / initial_count
    logger.info(
        f"停泊检测完成: 删除 {n_mooring} 个停泊点 "
        f"（剔除率 {mooring_removal_rate*100:.1f}%）"
    )

    # [§19.3] 健全性验证
    if mooring_removal_rate < CFG.MOORING_REMOVAL_MIN_RATE:
        logger.warning(
            f"静止剔除率 {mooring_removal_rate*100:.1f}% < {CFG.MOORING_REMOVAL_MIN_RATE*100:.0f}%，"
            "请检查停泊检测参数（SOG阈值/位移阈值/最小点数/窗口时长）"
        )

    return df


def detect_and_remove_mooring_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    """
    向量化停泊检测（全量数据用，复杂度 O(n)）[§12.7]。

    使用 pandas rolling 在 traj_id 分组内执行：
      - 滚动最大 SOG < 1.0 节
      - 滚动 x_m、y_m 极差 < 200 米

    注意：groupby 的分组键为 traj_id（而非 MMSI），防止跨段累积 [§12.7]。
    向量化方案与逐步 while 扫描的停泊判定结果可能存在少量差异，
    但在全量数据下提速 50–100 倍，精度损失可接受。
    """
    logger.info("向量化停泊检测（全量数据模式）…")
    initial_count = len(df)

    df = df.sort_values(["traj_id", "BaseDateTime"]).copy()

    # rolling 窗口大小：5 个点（约覆盖 350 秒，保守满足 600 秒窗口的最少点数要求）
    WIN = 5

    def _rolling_max(series: pd.Series) -> pd.Series:
        return series.rolling(WIN, min_periods=WIN).max()

    def _rolling_range(series: pd.Series) -> pd.Series:
        return series.rolling(WIN, min_periods=WIN).apply(
            lambda x: x.max() - x.min(), raw=True
        )

    sog_roll_max = df.groupby("traj_id")["SOG"].transform(_rolling_max)
    x_roll_range = df.groupby("traj_id")["x_m"].transform(_rolling_range)
    y_roll_range = df.groupby("traj_id")["y_m"].transform(_rolling_range)

    disp_roll_range = np.sqrt(x_roll_range ** 2 + y_roll_range ** 2)

    # 条件 C：nav_status 直接标记
    status_numeric = pd.to_numeric(df["Status"], errors="coerce")
    mooring_c = status_numeric.isin(CFG.MOORING_STATUS_SET)

    # 条件 A + B：速度低 且 位移小
    mooring_ab = (
        (sog_roll_max < CFG.MOORING_SOG_THRESH_KN) &
        (disp_roll_range < CFG.MOORING_DISP_THRESH_M)
    )

    is_mooring = mooring_c | mooring_ab.fillna(False)

    n_mooring = is_mooring.sum()
    df = df[~is_mooring].copy()

    mooring_removal_rate = n_mooring / initial_count
    logger.info(
        f"向量化停泊检测: 删除 {n_mooring} 个停泊点 "
        f"（剔除率 {mooring_removal_rate*100:.1f}%）"
    )

    if mooring_removal_rate < CFG.MOORING_REMOVAL_MIN_RATE:
        logger.warning(
            f"静止剔除率 {mooring_removal_rate*100:.1f}% < {CFG.MOORING_REMOVAL_MIN_RATE*100:.0f}%"
        )

    return df


def filter_short_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    剔除极短残段 [§12.6]。

    停泊剔除后，删除点数 < MIN_SEG_POINTS 或持续时长 < 600 秒的残段。
    这类段通常是切分操作产生的边角料，不足以提供有效的滑动窗口样本。
    """
    logger.info("残段过滤（删除极短段）…")
    before = len(df)
    before_trajs = df["traj_id"].nunique()

    # 计算每个 traj_id 的点数
    seg_counts = df.groupby("traj_id").size()
    valid_by_count = seg_counts[seg_counts >= CFG.MIN_SEG_POINTS].index

    # 计算每个 traj_id 的持续时长
    seg_duration = (
        df.groupby("traj_id")["BaseDateTime"]
        .apply(lambda x: (x.max() - x.min()).total_seconds())
    )
    valid_by_duration = seg_duration[seg_duration >= CFG.MIN_SEG_DURATION_S].index

    # 取两个条件的交集
    valid_trajs = set(valid_by_count) & set(valid_by_duration)
    df = df[df["traj_id"].isin(valid_trajs)].copy()

    logger.info(
        f"残段过滤: {before_trajs} → {df['traj_id'].nunique()} 个轨迹段, "
        f"{before} → {len(df)} 条记录"
    )
    return df


def reassign_trajectory_ids_after_mooring(df: pd.DataFrame) -> pd.DataFrame:
    """
    停泊剔除后的完整 traj_id 重算 [§12.5]。

    停泊点的删除可能使原来连续的两段动态轨迹之间产生新的时间断裂，
    必须重新执行完整四层切段逻辑，重新生成 traj_id。

    注意：软断口标记 soft_break 也需要一并重算。
    """
    logger.info("停泊剔除后重算 traj_id（完整四层切段）…")
    # 丢弃旧的 traj_id 和 soft_break，重新计算
    if "traj_id" in df.columns:
        df = df.drop(columns=["traj_id"])
    if "soft_break" in df.columns:
        df = df.drop(columns=["soft_break"])
    if "mmsi_collision" in df.columns:
        # 已在之前处理碰撞段，重算时不再需要此列
        df["mmsi_collision"] = False  # 碰撞段已丢弃，此处重置为 False

    df = assign_trajectory_ids(df)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §13 — COG 圆周编码（必须在重采样之前执行）
# ══════════════════════════════════════════════════════════════════════════════

def encode_cog_circular(df: pd.DataFrame) -> pd.DataFrame:
    """
    COG 圆周编码：将 COG 角度转换为 (sin_COG, cos_COG) 双通道 [§13]。

    必须在重采样之前执行 [§13.1]，原因：
    角度在 [0°/360°] 边界处的线性插值会产生虚假方向（如 359° 和 1° 之间
    插值得到 180°），而在 (sin, cos) 空间插值后归一化可正确还原 0°。

    原始 COG 列保留（不删除），直至 §23 转向签名计算完成后再删除 [审计 P2-F]。
    COG 的 NaN 值传播到 sin/cos 列（保持 NaN）。
    """
    logger.info("COG 圆周编码（sin/cos 双通道）…")

    cog_rad = np.deg2rad(df["COG"].astype(float))
    df = df.copy()
    df["sin_COG"] = np.sin(cog_rad).astype(np.float32)
    df["cos_COG"] = np.cos(cog_rad).astype(np.float32)

    # 原始 COG 列保留供 §23 转向签名计算使用（见审计修复点 P2-F）
    logger.info(
        f"  sin_COG NaN 数: {df['sin_COG'].isna().sum()}, "
        f"  cos_COG NaN 数: {df['cos_COG'].isna().sum()}"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §14–15 — 120 秒降采样重采样
# ══════════════════════════════════════════════════════════════════════════════

def _resample_single_trajectory(
    group: pd.DataFrame,
    step_s: int = CFG.RESAMPLE_STEP_S,
    tol_s: int = CFG.RESAMPLE_TOL_S,
    max_interp_gap: int = CFG.MAX_INTERP_GAP,
) -> pd.DataFrame:
    """
    对单条轨迹（单个 traj_id）执行 120 秒重采样 [§15]。

    步骤：
      1. 构造目标时间索引（起始取整到 step_s 边界，步长 step_s）
      2. 每个目标格内，在 ±tol_s 范围内找最近真实观测点
      3. 连续缺失格 ≤ max_interp_gap 时线性插值，超过则保留 NaN
      4. 标记 interp_flag（0=真实观测, 1=插值）
      5. 返回重采样后的 DataFrame

    返回：
        重采样后的 DataFrame（含 interp_flag 列）
    """
    group = group.sort_values("BaseDateTime")

    # 将 BaseDateTime 转换为 Unix 时间戳（秒），便于数值计算
    ts = group["BaseDateTime"].astype(np.int64) // 10**9  # 纳秒 → 秒

    t_start = int(ts.iloc[0] // step_s * step_s)     # 向下取整到 step_s 边界 [§15.1]
    t_end   = int((ts.iloc[-1] + step_s - 1) // step_s * step_s)  # 向上取整
    target_ts = np.arange(t_start, t_end + 1, step_s)

    if len(target_ts) == 0:
        return pd.DataFrame()

    # 对每个目标格，在 ±tol_s 范围内找最近真实观测点 [§15.2]
    records = []
    ts_arr = ts.to_numpy()
    group_reset = group.reset_index(drop=True)

    for t_target in target_ts:
        t_lo = t_target - tol_s
        t_hi = t_target + tol_s

        lo_idx = int(np.searchsorted(ts_arr, t_lo, side="left"))
        hi_idx = int(np.searchsorted(ts_arr, t_hi, side="right"))
        candidates = np.arange(lo_idx, hi_idx, dtype=np.intp) if hi_idx > lo_idx else np.array([], dtype=np.intp)

        if len(candidates) > 0:
            # 取最近的真实观测点（绝对时间差最小）
            diffs = np.abs(ts_arr[candidates] - t_target)
            best_idx = candidates[np.argmin(diffs)]
            row_data = group_reset.iloc[best_idx].to_dict()
            row_data["_target_ts"] = t_target
            row_data["interp_flag"] = 0  # 真实观测
        else:
            # 无真实观测，标记缺失
            row_data = {col: np.nan for col in group.columns}
            row_data["_target_ts"] = t_target
            row_data["interp_flag"] = np.nan  # 待后续确定

        records.append(row_data)

    if not records:
        return pd.DataFrame()

    resampled = pd.DataFrame(records)

    # 重建 BaseDateTime（从 Unix 时间戳还原，保持 UTC）
    resampled["BaseDateTime"] = pd.to_datetime(
        resampled["_target_ts"], unit="s", utc=True
    )
    resampled = resampled.drop(columns=["_target_ts"])

    # 对缺失格（interp_flag=NaN）执行分段插值 [§15.3]
    # 将 interp_flag=NaN 的位置识别为"待插值"
    missing_mask = resampled["interp_flag"].isna()

    if missing_mask.any():
        # 对需要插值的列执行线性插值，limit 控制最多连续插值格数
        interp_cols = ["x_m", "y_m", "SOG", "sin_COG", "cos_COG"]
        for col in interp_cols:
            if col in resampled.columns:
                resampled[col] = resampled[col].interpolate(
                    method="linear", limit=max_interp_gap, limit_direction="forward"
                )

        # 填充 interp_flag：原本为 NaN 的位置，若插值成功则标记为 1
        # 注意：超过 max_interp_gap 的连续 NaN 保留为 NaN（dropna 会清理）
        was_missing_now_filled = missing_mask & resampled["x_m"].notna()
        resampled.loc[was_missing_now_filled, "interp_flag"] = 1

    # 确保 interp_flag 只有 0 和 1（或 NaN 等待 dropna 清理）
    resampled["MMSI"] = group["MMSI"].iloc[0]
    resampled["traj_id"] = group["traj_id"].iloc[0]

    return resampled


def _resample_one_group(group: pd.DataFrame) -> Optional[pd.DataFrame]:
    """单段重采样；失败返回 None 并打日志。"""
    traj_id = group["traj_id"].iloc[0]
    try:
        resampled = _resample_single_trajectory(group)
        return resampled if len(resampled) > 0 else None
    except Exception as e:
        logger.warning(f"  轨迹 {traj_id} 重采样失败: {e}")
        return None


def resample_all_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """
    对所有 traj_id 独立执行 120 秒重采样 [§14–15]。

    返回：重采样后的 DataFrame，含 interp_flag 列。
    CFG.RESAMPLE_N_JOBS>1 时使用 joblib 并行（结果顺序与 groupby 一致）。
    """
    logger.info(f"120 秒重采样（目标步长 {CFG.RESAMPLE_STEP_S} 秒）…")
    groups = [g for _, g in df.groupby("traj_id", sort=False)]
    n_trajs = len(groups)
    logger.info(f"  待重采样轨迹段数: {n_trajs}")

    n_jobs = int(CFG.RESAMPLE_N_JOBS)
    if n_jobs == 1:
        results = []
        for group in groups:
            r = _resample_one_group(group)
            if r is not None:
                results.append(r)
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError:
            logger.warning("joblib 未安装，重采样退回串行（RESAMPLE_N_JOBS>1 无效）")
            results = []
            for group in groups:
                r = _resample_one_group(group)
                if r is not None:
                    results.append(r)
        else:
            logger.info(f"  并行重采样 n_jobs={n_jobs}")
            out = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(_resample_one_group)(g) for g in groups
            )
            results = [x for x in out if x is not None]

    # 去掉空表，避免 pandas concat 对 empty/all-NA 的 FutureWarning
    results = [df for df in results if df is not None and not df.empty]
    if not results:
        raise RuntimeError("所有轨迹重采样均失败")

    df_resampled = pd.concat(results, ignore_index=True, sort=False)
    logger.info(f"重采样后总行数: {len(df_resampled)}")
    return df_resampled


# ══════════════════════════════════════════════════════════════════════════════
# §16 — sin/cos 单位圆重归一化
# ══════════════════════════════════════════════════════════════════════════════

def renormalize_sincos_to_unit_circle(df: pd.DataFrame) -> pd.DataFrame:
    """
    对插值点执行 sin/cos 单位圆重归一化 [§16]。

    线性插值的中间点位于两端点连线的弦上，不在单位圆上（模长 < 1）。
    极端情况（端点角度差接近 180°）下插值点模长接近 0，atan2 返回无意义方向。

    修复方法：对 interp_flag=1 的所有插值点，计算 sin/cos 合模长，
    将其重归一化到单位圆（除以模长，模长截断为不小于 eps 防溢出）。

    原始观测点（interp_flag=0）的 sin²+cos²=1 天然成立，不处理。
    此步骤必须在 dropna 之前执行（dropna 会删除超限 NaN 格）[§16.1]。
    """
    logger.info("sin/cos 单位圆重归一化（插值点）…")

    interp_mask = df["interp_flag"] == 1
    n_interp = interp_mask.sum()

    if n_interp == 0:
        logger.info("  无插值点，跳过重归一化")
        return df

    df = df.copy()

    sin_vals = df.loc[interp_mask, "sin_COG"].astype(np.float64)
    cos_vals = df.loc[interp_mask, "cos_COG"].astype(np.float64)

    # 计算合模长（sqrt(sin² + cos²)），截断防溢出
    norms = np.sqrt(sin_vals ** 2 + cos_vals ** 2)
    norms_clipped = np.clip(norms, CFG.UNIT_CIRCLE_EPS, None)

    df.loc[interp_mask, "sin_COG"] = (sin_vals / norms_clipped).astype(np.float32)
    df.loc[interp_mask, "cos_COG"] = (cos_vals / norms_clipped).astype(np.float32)

    # [§16.4] 验证断言：归一化误差应低于 1e-4
    sin_check = df.loc[interp_mask, "sin_COG"].astype(np.float64)
    cos_check = df.loc[interp_mask, "cos_COG"].astype(np.float64)
    unit_err = np.abs(sin_check ** 2 + cos_check ** 2 - 1).mean()

    if unit_err > CFG.UNIT_CIRCLE_ERR_MAX:
        logger.error(
            f"单位圆归一化误差 {unit_err:.6f} > {CFG.UNIT_CIRCLE_ERR_MAX}！"
            "请检查重归一化代码实现"
        )
    else:
        logger.info(
            f"  归一化完成，{n_interp} 个插值点，"
            f"单位圆误差均值 = {unit_err:.2e}"
        )

    return df


# ══════════════════════════════════════════════════════════════════════════════
# §15.4–15.6 — dropna 与 sub_seg 子段划分
# ══════════════════════════════════════════════════════════════════════════════

def apply_dropna_and_subseg(df: pd.DataFrame) -> pd.DataFrame:
    """
    dropna 截断 + sub_seg 子段划分 [§15.4–15.6]。

    步骤：
      1. dropna（删除超过 max_interp_gap 连续 NaN 格的位置）
      2. interp_flag 格式验证（仅 0 和 1，无 NaN）
      3. 对剩余序列检测内部时间跳跃（阈值 180 秒）
      4. 按跳跃位置划分 sub_seg，改写 traj_id 为含 sub_seg 后缀的新 traj_id
      5. 过滤点数不足 MIN_SUBSEG_POINTS 的子段

    [N9 修复]：此步骤生成的含 sub_seg 后缀的新 traj_id，
    是后续 §17 差分计算的强制分组键。
    """
    logger.info("dropna 截断 + sub_seg 子段划分…")

    # 1. 执行 dropna：删除 x_m 或 y_m 仍为 NaN 的行（超限插值位置）
    before_dropna = len(df)
    df = df.dropna(subset=["x_m", "y_m"]).copy()
    logger.info(f"  dropna 删除 {before_dropna - len(df)} 行超限 NaN 格")

    # [§19.5] interp_flag 格式验证：仅 0 和 1
    df["interp_flag"] = df["interp_flag"].fillna(0).astype(int)  # 安全转换
    flag_values = df["interp_flag"].unique()
    if not set(flag_values).issubset({0, 1}):
        raise ValueError(f"interp_flag 包含非法值: {flag_values}")

    # 2. 对每个 traj_id，检测内部时间跳跃（时间差 > 180 秒） [§15.5]
    df = df.sort_values(["traj_id", "BaseDateTime"]).copy()

    # 计算组内时间差（秒）
    df["_ts_s"] = df["BaseDateTime"].astype(np.int64) // 10**9
    df["_dt_s"] = df.groupby("traj_id")["_ts_s"].diff().fillna(0)

    # 内部时间跳跃：dt_s > SUBSEG_TIME_THRESH_S（180 秒）
    df["_sub_jump"] = (df["_dt_s"] > CFG.SUBSEG_TIME_THRESH_S).astype(int)

    # cumsum 生成子段编号（每个 traj_id 内从 0 开始）
    df["_sub_seg_id"] = df.groupby("traj_id")["_sub_jump"].cumsum()

    # 3. 改写 traj_id：原 traj_id + "_s" + 子段编号 [§15.6, §49.7]
    df["traj_id"] = df["traj_id"].astype(str) + "_s" + df["_sub_seg_id"].astype(str)

    # 4. 过滤点数不足的子段
    # +1 补偿后续 diff() 删除首点 NaN 导致的 off-by-one
    min_pts_threshold = CFG.MIN_SUBSEG_POINTS + 1
    seg_counts = df.groupby("traj_id").size()
    valid_trajs = seg_counts[seg_counts >= min_pts_threshold].index
    before_filter = df["traj_id"].nunique()
    df = df[df["traj_id"].isin(valid_trajs)].copy()

    remaining_counts = df.groupby("traj_id").size()
    if (remaining_counts < min_pts_threshold).any():
        bad_segs = remaining_counts[remaining_counts < min_pts_threshold]
        logger.error(f"仍存在点数不足的子段: {bad_segs.to_dict()}")

    df = df.drop(columns=["_ts_s", "_dt_s", "_sub_jump", "_sub_seg_id"])

    logger.info(
        f"sub_seg 划分: {before_filter} → {df['traj_id'].nunique()} 个子段, "
        f"共 {len(df)} 条记录"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §17 — 衍生运动学特征构造（5 维）
# ══════════════════════════════════════════════════════════════════════════════

def construct_5d_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构造 5 维 GRU 输入特征向量 [§17]。

    5 维特征定义：
      Δx_m    — UTM 东向位移差分（米），当前格 x_m - 前一格 x_m
      Δy_m    — UTM 北向位移差分（米），类似
      SOG_ms  — 航速（米/秒），由 AIS 上报 SOG（节）× 0.514444 换算
      sin_COG — COG 正弦分量（来自 §13，经 §16 单位圆重归一化）
      cos_COG — COG 余弦分量

    [N9 修复]：差分计算必须使用含 sub_seg 后缀的新 traj_id 作为分组键 [§17.3]。
    分组键错误（使用 MMSI 或旧 traj_id）会导致子段边界产生跨段的巨大虚假位移。
    """
    logger.info("构造 5 维运动学特征…")

    df = df.sort_values(["traj_id", "BaseDateTime"]).copy()

    # [N9 修复] 以含 sub_seg 后缀的新 traj_id 作为分组键执行差分
    df["delta_x_m"] = df.groupby("traj_id")["x_m"].diff()   # 各子段首点为 NaN
    df["delta_y_m"] = df.groupby("traj_id")["y_m"].diff()

    # SOG 单位换算：节 → 米/秒
    df["SOG_ms"] = df["SOG"].astype(float) * CFG.SOG_MS_FACTOR

    # 删除各子段首点的 NaN 差分值（无法计算差分的首点不参与训练）
    before = len(df)
    df = df.dropna(subset=["delta_x_m", "delta_y_m"])
    logger.info(f"  删除差分首点 NaN: {before - len(df)} 行")

    logger.info(
        f"5 维特征构造完成, 剩余 {len(df)} 条记录, "
        f"{df['traj_id'].nunique()} 个轨迹段"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# §18 — 数据集划分（MMSI 级时间滚动）
# ══════════════════════════════════════════════════════════════════════════════

def split_dataset_by_mmsi(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    数据集划分：以 MMSI 为原子单位，按时间滚动 70/15/15 [§18]。

    划分方法：
      1. 按每个 MMSI 在全量数据中最后一次出现的时间戳排序
      2. 前 70% MMSI → 训练集，中间 15% → 验证集，最后 15% → 测试集
      3. 同一 MMSI 的全部轨迹段整体归入同一子集，不拆分

    若 MMSI 总数过少（<20），退化为轨迹段级别划分 [§18.3]。

    返回：(df_train, df_val, df_test)
    """
    logger.info("数据集划分（MMSI 级时间滚动 70/15/15）…")

    # 计算每个 MMSI 最后一次出现的时间（用于排序）
    mmsi_last_time = df.groupby("MMSI")["BaseDateTime"].max().sort_values()
    all_mmsis = mmsi_last_time.index.tolist()
    n_mmsis = len(all_mmsis)

    if n_mmsis < 20:
        logger.warning(
            f"MMSI 总数 {n_mmsis} 过少，退化为轨迹段级时间滚动划分 [§18.3]"
        )
        return _split_by_trajectory(df)

    n_train = int(n_mmsis * CFG.TRAIN_RATIO)
    n_val   = int(n_mmsis * CFG.VAL_RATIO)

    train_mmsis = set(all_mmsis[:n_train])
    val_mmsis   = set(all_mmsis[n_train:n_train + n_val])
    test_mmsis  = set(all_mmsis[n_train + n_val:])

    df_train = df[df["MMSI"].isin(train_mmsis)].copy()
    df_val   = df[df["MMSI"].isin(val_mmsis)].copy()
    df_test  = df[df["MMSI"].isin(test_mmsis)].copy()

    logger.info(
        f"训练集: {df_train['MMSI'].nunique()} MMSI, {df_train['traj_id'].nunique()} 轨迹段\n"
        f"验证集: {df_val['MMSI'].nunique()} MMSI,   {df_val['traj_id'].nunique()} 轨迹段\n"
        f"测试集: {df_test['MMSI'].nunique()} MMSI,  {df_test['traj_id'].nunique()} 轨迹段"
    )

    # [§18.4] 防泄露断言：确认各子集 MMSI 无重叠
    assert train_mmsis.isdisjoint(val_mmsis),  "训练集与验证集 MMSI 存在重叠！"
    assert train_mmsis.isdisjoint(test_mmsis), "训练集与测试集 MMSI 存在重叠！"
    assert val_mmsis.isdisjoint(test_mmsis),   "验证集与测试集 MMSI 存在重叠！"
    logger.info("防泄露断言通过: 三个子集 MMSI 完全互不重叠")

    return df_train, df_val, df_test


def _split_by_trajectory(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    MMSI 数量过少时的退化策略：以轨迹段为单位按时间滚动划分 [§18.3]。

    仍强制执行同 MMSI 不跨子集的约束：若某 MMSI 的某条轨迹落在边界处，
    该 MMSI 的全部轨迹整体归入训练集。
    """
    # 计算每条轨迹段的起始时间（用于排序）
    traj_start_time = (
        df.groupby("traj_id")["BaseDateTime"].min().sort_values()
    )
    all_trajs = traj_start_time.index.tolist()
    n_trajs = len(all_trajs)

    n_train = int(n_trajs * CFG.TRAIN_RATIO)
    n_val   = int(n_trajs * CFG.VAL_RATIO)

    train_trajs_init = set(all_trajs[:n_train])
    val_trajs_init   = set(all_trajs[n_train:n_train + n_val])
    test_trajs_init  = set(all_trajs[n_train + n_val:])

    # 强制同 MMSI 不跨子集：找到跨集的 MMSI 并整体归入训练集
    traj_to_mmsi = df.set_index("traj_id")["MMSI"].to_dict()

    def _get_mmsis(traj_set: set) -> set:
        return {traj_to_mmsi.get(t) for t in traj_set if t in traj_to_mmsi}

    train_mmsis = _get_mmsis(train_trajs_init)
    val_mmsis   = _get_mmsis(val_trajs_init)
    test_mmsis  = _get_mmsis(test_trajs_init)

    # 将跨集 MMSI 的全部轨迹归入训练集
    overlap_val_train  = val_mmsis  & train_mmsis
    overlap_test_train = test_mmsis & train_mmsis
    overlap_test_val   = test_mmsis & val_mmsis

    for mmsi in overlap_val_train:
        val_mmsis.discard(mmsi)
        train_mmsis.add(mmsi)
    for mmsi in overlap_test_train:
        test_mmsis.discard(mmsi)
        train_mmsis.add(mmsi)
    for mmsi in overlap_test_val:
        test_mmsis.discard(mmsi)
        val_mmsis.add(mmsi)

    df_train = df[df["MMSI"].isin(train_mmsis)].copy()
    df_val   = df[df["MMSI"].isin(val_mmsis)].copy()
    df_test  = df[df["MMSI"].isin(test_mmsis)].copy()

    return df_train, df_val, df_test


# ══════════════════════════════════════════════════════════════════════════════
# §19 — 预处理验证节点
# ══════════════════════════════════════════════════════════════════════════════

def validate_preprocessing_output(df: pd.DataFrame) -> Dict[str, float]:
    """
    执行所有预处理健全性验证节点 [§19, §45]。

    返回：包含各指标值的字典，供调用方决定是否调整参数。
    """
    logger.info("=" * 60)
    logger.info("预处理健全性验证节点")
    logger.info("=" * 60)
    metrics = {}

    # [§19.1] 插值比例
    interp_rate = df["interp_flag"].mean()
    metrics["interp_rate"] = interp_rate
    status = "✓" if interp_rate < CFG.INTERP_RATE_TARGET else \
             ("⚠" if interp_rate < CFG.INTERP_RATE_MAX else "✗")
    logger.info(f"  插值比例: {interp_rate*100:.2f}% {status}")
    if interp_rate > CFG.INTERP_RATE_MAX:
        logger.warning(
            f"  插值比例超过 {CFG.INTERP_RATE_MAX*100:.0f}%！"
            f"建议将重采样步长从 {CFG.RESAMPLE_STEP_S}s 提升至 "
            f"{CFG.RESAMPLE_STEP_FALLBACK}"
        )

    # [§19.2] sin²+cos² 归一化误差
    interp_mask = df["interp_flag"] == 1
    if interp_mask.any():
        unit_err = np.abs(
            df.loc[interp_mask, "sin_COG"].astype(float) ** 2 +
            df.loc[interp_mask, "cos_COG"].astype(float) ** 2 - 1
        ).mean()
        metrics["unit_circle_err"] = unit_err
        status = "✓" if unit_err < CFG.UNIT_CIRCLE_ERR_MAX else "✗"
        logger.info(f"  sin²+cos²-1 均值: {unit_err:.2e} {status}")
    else:
        logger.info("  无插值点，跳过单位圆误差检验")

    # [§19.5] interp_flag 格式验证
    flag_vals = set(df["interp_flag"].unique())
    metrics["interp_flag_ok"] = flag_vals.issubset({0, 1})
    status = "✓" if metrics["interp_flag_ok"] else "✗"
    logger.info(f"  interp_flag 格式 {flag_vals}: {status}")

    # [§19.6] sub_seg 点数验证
    seg_counts = df.groupby("traj_id").size()
    min_seg_pts = seg_counts.min()
    metrics["min_seg_points"] = int(min_seg_pts)
    status = "✓" if min_seg_pts >= CFG.MIN_SUBSEG_POINTS else "✗"
    logger.info(f"  子段最小点数: {min_seg_pts} {status}")

    logger.info("=" * 60)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 主管线入口：按 §49.1–49.9 顺序执行
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing_pipeline(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    use_vectorized_mooring: bool = True,  # True=全量模式，False=试运行精确模式
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    完整预处理管线，严格按照方案 §49.1–49.9 的顺序执行。

    参数：
        data_dir               : 原始数据目录（优先 Parquet，自动兼容 CSV / ZIP）
        output_dir             : 输出目录
        use_vectorized_mooring : 是否使用向量化停泊检测（全量数据推荐 True）

    返回：
        (df_train, df_val, df_test) — 三份数据集，已完成所有预处理步骤
    """
    logger.info("=" * 70)
    logger.info("AIS 港口船舶轨迹预测 — 第一章：数据预处理管线")
    logger.info("=" * 70)

    # ── 步骤 1 [§49.1]：基础数据读取与过滤 ───────────────────────────────────
    logger.info("\n【步骤 1】基础数据读取与过滤")
    df = load_all_data_parquet_first(data_dir)             # Parquet 主加载 + 提前地理过滤
    df = validate_and_convert_mmsi(df)                     # MMSI 校验与转换 [§1.2]
    df = filter_vessel_type_majority_vote(df)              # 船型多数票过滤 [§3]
    df = handle_ais_special_codes(df)                      # AIS 特殊编码处理 [§4]
    df = filter_physical_ranges(df)                        # 物理范围过滤 [§5]
    df = remove_duplicates(df)                             # 重复行处理 [§7]

    # ── 步骤 2 [§49.2]：坐标系投影 ────────────────────────────────────────────
    logger.info("\n【步骤 2】坐标系投影 WGS84 → UTM Zone 11N")
    df = project_to_utm(df)

    # ── 步骤 3 [§49.3]：MMSI 碰撞检测（依赖 x_m, y_m）────────────────────────
    logger.info("\n【步骤 3】MMSI 碰撞检测")
    df = detect_mmsi_collisions(df)

    # ── 步骤 4 [§49.4]：分组排序与初始切段 ───────────────────────────────────
    logger.info("\n【步骤 4】分组排序与四层切段")
    df = sort_by_mmsi_time(df)
    df = assign_trajectory_ids(df)

    # ── 步骤 5 [§49.5]：停泊检测与剔除 + traj_id 重算 ────────────────────────
    logger.info("\n【步骤 5】停泊检测与剔除")
    if use_vectorized_mooring:
        df = detect_and_remove_mooring_vectorized(df)  # 全量数据：O(n) 向量化
    else:
        df = detect_and_remove_mooring(df)             # 试运行：精确 while 扫描

    # 停泊剔除后重算 traj_id（§12.5 要求不可省略）
    df = reassign_trajectory_ids_after_mooring(df)
    df = filter_short_segments(df)

    # ── 步骤 6 [§49.6]：COG 圆周编码（重采样前执行）────────────────────────────
    logger.info("\n【步骤 6】COG 圆周编码")
    df = encode_cog_circular(df)

    # ── 步骤 7 [§49.7]：120s 重采样 + 单位圆重归一化 + sub_seg 划分 ────────────
    logger.info("\n【步骤 7】120 秒重采样与子段划分")
    df = resample_all_trajectories(df)                    # 重采样，标记 interp_flag
    df = renormalize_sincos_to_unit_circle(df)            # 插值点单位圆重归一化 [§16]
    df = apply_dropna_and_subseg(df)                      # dropna + sub_seg + traj_id 改写

    # ── 步骤 8 [§49.8]：5 维特征构造（使用新 traj_id 作为分组键）────────────────
    logger.info("\n【步骤 8】5 维运动学特征构造")
    df = construct_5d_features(df)                        # [N9 修复] 使用含 sub_seg 的新 traj_id

    # ── 步骤 9 [§49.9]：数据集划分 ────────────────────────────────────────────
    logger.info("\n【步骤 9】数据集划分")
    df_train, df_val, df_test = split_dataset_by_mmsi(df)

    # 预处理验证节点
    logger.info("\n验证训练集预处理质量：")
    validate_preprocessing_output(df_train)

    # 持久化保存
    df_train.to_parquet(output_dir / "train_df.parquet", index=False)
    df_val.to_parquet(  output_dir / "val_df.parquet",   index=False)
    df_test.to_parquet( output_dir / "test_df.parquet",  index=False)
    logger.info(f"\n预处理完成，结果已保存至 {output_dir}")

    return df_train, df_val, df_test


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数：Haversine 地理误差（用于评估阶段）
# ══════════════════════════════════════════════════════════════════════════════

def haversine_distance_m(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """
    批量 Haversine 地理距离计算，单位为米 [§42.4]。

    输入：角度制经纬度（度），输出：距离（米）。
    地球平均半径取 6371008.8 米（WGS84 平均半径）。

    此函数仅在最终评估阶段使用（将 UTM 预测坐标反投影后计算地理误差）。
    管线内部所有距离计算均在 UTM 米制空间进行。
    """
    R = 6_371_008.8  # 地球平均半径（米）

    lat1_r = np.deg2rad(lat1)
    lat2_r = np.deg2rad(lat2)
    dlat   = np.deg2rad(lat2 - lat1)
    dlon   = np.deg2rad(lon2 - lon1)

    a = np.sin(dlat / 2) ** 2 + \
        np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def haversine_distance_nm(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """Haversine 地理距离，单位为海里（1 海里 = 1852 米）[§42.4]。"""
    return haversine_distance_m(lat1, lon1, lat2, lon2) / 1852.0


if __name__ == "__main__":
    # 独立运行预处理管线（用于测试）
    df_tr, df_vl, df_te = run_preprocessing_pipeline(
        data_dir=DATA_DIR,
        use_vectorized_mooring=(CFG.MODE == "full"),
    )
    print(f"\n训练集形状: {df_tr.shape}")
    print(f"验证集形状: {df_vl.shape}")
    print(f"测试集形状: {df_te.shape}")
