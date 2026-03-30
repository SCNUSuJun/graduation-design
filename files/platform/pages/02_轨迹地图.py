from __future__ import annotations

import importlib
from importlib.util import find_spec
from typing import Sequence

import altair as alt
import pandas as pd
import streamlit as st

from repos import export_repo, run_repo, windows_repo

pdk = importlib.import_module("pydeck") if find_spec("pydeck") else None


def _build_coord_frame(
    hist_coords: Sequence[Sequence[float]],
    pred_coords: Sequence[Sequence[float]],
    gt_coords: Sequence[Sequence[float]],
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []

    for name, coords in [("history", hist_coords), ("prediction", pred_coords), ("ground_truth", gt_coords)]:
        for seq, (lon, lat) in enumerate(coords):
            rows.append({"series": name, "seq": seq, "lon": lon, "lat": lat})

    return pd.DataFrame(rows)


st.title("轨迹地图")

runs = run_repo.list_runs()
selected_run = run_repo.get_run_by_id(st.session_state.get("selected_run_id", ""), runs)

if selected_run is None:
    st.error("未找到已选择的运行目录。")
    st.stop()

assert selected_run is not None

st.caption(f"当前运行: {selected_run.run_id}")

windows_path = windows_repo.windows_parquet_path(selected_run.root_path)

with st.expander("窗口级数据导出", expanded=not windows_path.exists()):
    st.caption("地图页依赖 visualization/windows.parquet。默认导出采样窗口，通常可在较短时间内完成。")

    export_all_windows = st.checkbox("导出全部窗口（耗时显著增加）", value=False)
    if export_all_windows:
        max_windows = 0
        st.info("已选择全量导出。测试集窗口较多时可能需要较长时间。")
    else:
        max_windows = st.slider(
            "采样窗口上限",
            min_value=500,
            max_value=20000,
            value=5000,
            step=500,
        )

    if windows_path.exists():
        overwrite = st.checkbox("覆盖已有 windows.parquet", value=False)
    else:
        overwrite = True

    trigger_label = "生成 windows.parquet" if not windows_path.exists() else "重建 windows.parquet"
    if st.button(trigger_label, type="primary", use_container_width=False):
        with st.spinner("正在导出窗口数据，请稍候..."):
            result = export_repo.export_windows_parquet(
                run_root=selected_run.root_path,
                max_windows=max_windows,
                overwrite=overwrite,
            )

        if result.ok:
            windows_repo.load_windows.clear()
            run_repo.list_runs.clear()
            st.success(
                "导出完成: "
                f"已导出 {result.n_exported_windows}/{result.n_total_windows} 个窗口，"
                f"diverged={result.n_diverged}，耗时 {result.elapsed_seconds:.1f}s"
            )
            st.rerun()
        else:
            st.error(f"导出失败: {result.message}")

if not windows_path.exists():
    st.warning("当前运行缺少 visualization/windows.parquet，轨迹地图已门控。")
    st.info("请在上方“窗口级数据导出”区域生成后再使用地图页。")
    st.stop()

base_df = windows_repo.load_windows(selected_run.root_path)
if base_df.empty:
    st.warning("windows.parquet 存在但未读取到有效数据。")
    st.stop()

model_options = sorted(base_df["model_key"].dropna().unique().tolist()) if "model_key" in base_df.columns else []
route_options = sorted(base_df["route"].dropna().unique().tolist()) if "route" in base_df.columns else []

if "ade_window_nm" in base_df.columns and not base_df["ade_window_nm"].dropna().empty:
    ade_min = float(base_df["ade_window_nm"].min())
    ade_max = float(base_df["ade_window_nm"].max())
else:
    ade_min, ade_max = 0.0, 10.0

left, right = st.columns([1, 2])

with left:
    selected_models = st.multiselect("model_key", model_options, default=model_options[: min(6, len(model_options))])
    selected_routes = st.multiselect("route", route_options, default=route_options)

    limit = st.slider("窗口数量上限", min_value=10, max_value=500, value=min(200, len(base_df)))
    ade_range = st.slider("ADE范围 (nm)", min_value=ade_min, max_value=ade_max, value=(ade_min, ade_max))

filtered = windows_repo.query_windows(
    run_root=selected_run.root_path,
    limit=limit,
    model_keys=selected_models or None,
    route_types=selected_routes or None,
    ade_range=ade_range,
)

if filtered.empty:
    st.warning("筛选后无窗口数据。")
    st.stop()

row_labels = []
for idx, row in filtered.iterrows():
    traj = row.get("traj_id", "unknown")
    widx = row.get("window_index", idx)
    mk = row.get("model_key", "unknown")
    row_labels.append(f"{idx}: {traj} | w={widx} | {mk}")

with left:
    selected_label = st.selectbox("选择窗口", row_labels, index=0)

selected_pos = row_labels.index(selected_label)
selected_row = filtered.iloc[selected_pos]

hist_coords = windows_repo.parse_coords(selected_row.get("hist_coords"))
pred_coords = windows_repo.parse_coords(selected_row.get("pred_coords"))
gt_coords = windows_repo.parse_coords(selected_row.get("gt_coords"))

if not hist_coords and not pred_coords and not gt_coords:
    st.warning("所选窗口缺少可绘制的坐标序列。")
    st.stop()

with right:
    if pdk is not None:
        layers_data = []
        if hist_coords:
            layers_data.append({"name": "history", "path": hist_coords, "color": [70, 130, 255]})
        if pred_coords:
            layers_data.append({"name": "prediction", "path": pred_coords, "color": [255, 140, 0]})
        if gt_coords:
            layers_data.append({"name": "ground_truth", "path": gt_coords, "color": [0, 180, 120]})

        center = hist_coords[0] if hist_coords else (pred_coords[0] if pred_coords else gt_coords[0])
        view_state = pdk.ViewState(longitude=center[0], latitude=center[1], zoom=11)

        layer = pdk.Layer(
            "PathLayer",
            data=layers_data,
            get_path="path",
            get_color="color",
            get_width=6,
            pickable=True,
        )

        deck = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{name}"},
        )
        st.pydeck_chart(deck, use_container_width=True)
    else:
        st.info("当前环境未安装 pydeck，已降级为经纬度平面轨迹图（无底图）。")
        coord_df = _build_coord_frame(hist_coords, pred_coords, gt_coords)
        chart = (
            alt.Chart(coord_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("lon:Q", title="Longitude"),
                y=alt.Y("lat:Q", title="Latitude"),
                color=alt.Color("series:N", title="Series"),
                tooltip=["series:N", "seq:Q", "lon:Q", "lat:Q"],
            )
        )
        st.altair_chart(chart, use_container_width=True)

st.subheader("窗口详情")
show_cols = [
    col
    for col in ["traj_id", "window_index", "model_key", "route", "ade_window_nm", "fde_window_nm"]
    if col in filtered.columns
]

if show_cols:
    st.dataframe(pd.DataFrame([selected_row[show_cols].to_dict()]), use_container_width=True, hide_index=True)
