from __future__ import annotations

import pandas as pd
import streamlit as st

from repos import model_repo, run_repo


st.title("训练监控")

runs = run_repo.list_runs()
selected_run = run_repo.get_run_by_id(st.session_state.get("selected_run_id", ""), runs)

if selected_run is None:
    st.error("未找到已选择的运行目录。")
    st.stop()

assert selected_run is not None

st.caption(f"当前运行: {selected_run.run_id}")

logs_df = model_repo.load_training_logs_table(selected_run.root_path)
if logs_df.empty:
    st.warning("当前运行未发现 training_log_*.json，训练监控暂不可用。")
    st.stop()

if "model_key" not in logs_df.columns:
    st.warning("训练日志缺少 model_key 字段。")
    st.stop()

model_keys = sorted(logs_df["model_key"].dropna().unique().tolist())
default_keys = model_keys[: min(6, len(model_keys))]

selected_keys = st.multiselect("选择模型", model_keys, default=default_keys)
if not selected_keys:
    st.info("请先选择至少一个模型。")
    st.stop()

filtered = logs_df[logs_df["model_key"].isin(selected_keys)].copy()
if filtered.empty:
    st.info("筛选后无训练日志。")
    st.stop()

value_col = "val_ade_tf0" if "val_ade_tf0" in filtered.columns else "train_loss"
if value_col not in filtered.columns:
    st.warning("训练日志缺少可绘图字段（val_ade_tf0 或 train_loss）。")
    st.stop()

if "epoch" not in filtered.columns:
    filtered["epoch"] = range(1, len(filtered) + 1)

pivot_df = filtered.pivot_table(index="epoch", columns="model_key", values=value_col, aggfunc="mean")
st.subheader(f"曲线视图: {value_col}")
st.line_chart(pivot_df, use_container_width=True)

latest_idx = filtered.groupby("model_key")["epoch"].idxmax()
latest_df = filtered.loc[latest_idx].copy()
show_cols = [
    col for col in ["model_key", "epoch", "train_loss", "val_ade_tf0", "tf_ratio"] if col in latest_df.columns
]

st.subheader("最近一个 Epoch")
st.dataframe(latest_df[show_cols].sort_values("model_key"), use_container_width=True, hide_index=True)
