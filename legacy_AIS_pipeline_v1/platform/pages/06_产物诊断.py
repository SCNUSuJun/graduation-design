from __future__ import annotations

import streamlit as st

from repos import diagnostics_repo, run_repo


st.title("产物诊断")

runs = run_repo.list_runs()
selected_run = run_repo.get_run_by_id(st.session_state.get("selected_run_id", ""), runs)

if selected_run is None:
    st.error("未找到已选择的运行目录。")
    st.stop()

assert selected_run is not None

st.caption(f"当前运行: {selected_run.run_id}")

summary = diagnostics_repo.diagnostics_summary(selected_run.root_path)

col1, col2, col3, col4 = st.columns(4)
col1.metric("正常项", summary.get("ok", 0))
col2.metric("缺失必需项", summary.get("missing_required", 0))
col3.metric("缺失评估项", summary.get("missing_eval", 0))
col4.metric("缺失可选项", summary.get("missing_optional", 0))

frame = diagnostics_repo.build_run_diagnostics(selected_run.root_path)
st.dataframe(frame, use_container_width=True, hide_index=True)

missing = frame[frame["status"].isin(["missing_required", "missing_eval"])]
if missing.empty:
    st.success("未发现阻塞性缺失项。")
else:
    st.warning("存在阻塞性缺失项，请优先修复。")
    st.dataframe(missing, use_container_width=True, hide_index=True)
