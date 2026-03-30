from __future__ import annotations

from pathlib import Path

from core import bootstrap

bootstrap.ensure_import_paths()

import streamlit as st

st.set_page_config(
    page_title="AIS轨迹预测可视化平台",
    layout="wide",
    initial_sidebar_state="expanded",
)

bootstrap.bootstrap(st.session_state)

from repos import run_repo


def _select_run() -> None:
    runs = run_repo.list_runs()
    if not runs:
        st.error("未发现可用运行目录，请先检查 outputs 目录。")
        st.stop()

    default_run_id = st.session_state.get("selected_run_id") or run_repo.get_default_run_id(runs)
    available_ids = {run.run_id for run in runs}
    if default_run_id not in available_ids:
        default_run_id = run_repo.get_default_run_id(runs)

    labels = [run_repo.format_run_label(run) for run in runs]
    id_by_label = {run_repo.format_run_label(run): run.run_id for run in runs}
    label_by_id = {run.run_id: run_repo.format_run_label(run) for run in runs}

    selected_label = st.sidebar.selectbox(
        "选择运行目录",
        options=labels,
        index=labels.index(label_by_id[default_run_id]),
    )

    selected_run_id = id_by_label[selected_label]
    st.session_state["selected_run_id"] = selected_run_id

    selected_run = run_repo.get_run_by_id(selected_run_id, runs)
    if selected_run is None:
        return

    st.sidebar.caption(f"运行状态: {selected_run.status}")
    st.sidebar.caption(selected_run.note)

    if selected_run.source == "archive":
        st.sidebar.warning("当前选择的是归档运行，建议仅用于历史展示。")


def main() -> None:
    _select_run()

    base_dir = Path(__file__).resolve().parent

    pages = {
        "平台": [
            st.Page(str(base_dir / "pages/01_总览.py"), title="总览", default=True),
            st.Page(str(base_dir / "pages/02_轨迹地图.py"), title="轨迹地图"),
            st.Page(str(base_dir / "pages/04_训练监控.py"), title="训练监控"),
            st.Page(str(base_dir / "pages/05_评估报告.py"), title="评估报告"),
            st.Page(str(base_dir / "pages/06_产物诊断.py"), title="产物诊断"),
        ]
    }

    navigation = st.navigation(pages, position="sidebar")
    navigation.run()


if __name__ == "__main__":
    main()
