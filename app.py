"""基于 Mesa 的自习室座位选择行为仿真与占座策略分析系统（Streamlit 应用）。

严格遵循项目 112 界面四区设计：
1. 输入区（侧边栏表单集中输入，点击按钮后统一校验并执行，避免编辑控件误触发）；
2. 错误提示区（对非法参数、缺失值、负数、超限与保存异常给出明确中文原因与修正建议）；
3. 结果区（区分实际利用率与占用率、主窗口与清场、支持单次仿真 / 多策略并排对比 / 敏感性分析）；
4. 历史区（读取本地 results/ 持久化实验记录、详情查看与 CSV/JSON 导出）。
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seat_sim.analysis.charts import (
    STRATEGY_LABELS,
    plot_run_timeseries,
    plot_seat_heatmap,
    plot_seat_snapshot,
    plot_sensitivity_curve,
    plot_strategy_boxplot,
    plot_strategy_comparison_bar,
)
from seat_sim.analysis.collector import RunData
from seat_sim.analysis.descriptive import MetricKey, summarize_runs
from seat_sim.analysis.paired import compare_paired
from seat_sim.analysis.statistics import ExperimentRecord
from seat_sim.config import (
    AbsenceSpec,
    DemandSpec,
    ExperimentConfig,
    Period,
    ReservationDemandSpec,
    ScenarioConfig,
    load_config,
    validate_config,
)
from seat_sim.experiments._json_codec import _decode, digest, unpack
from seat_sim.experiments.persistence import ExperimentStore, Manifest
from seat_sim.experiments.runner import BatchResult, run_batch
from seat_sim.simulation.reservation import ReservationRules
from seat_sim.simulation.seat import SeatState

DEFAULT_CONFIG_PATH = ROOT / "configs" / "main_experiment.json"
RESULTS_ROOT = ROOT / "results"
APP_HISTORY_ROOT = RESULTS_ROOT / "ui_runs"


def validate_ui_inputs(
    *,
    rows: int,
    columns: int,
    T: int,
    L: int,
    seed: int,
    strategies: list[str],
    holding_limit: int,
    max_locks: int,
    grace_minutes: int,
    absence_prob: float,
    reserve_prob: float,
    no_show_prob: float,
    delay_prob: float,
) -> list[str]:
    """统一校验用户表单输入，返回逐条可修正的中文错误清单。"""
    errors: list[str] = []
    if rows <= 0 or rows > 30:
        errors.append("行数 rows 必须在 1~30 之间（请检查是否为负数、0 或过大值）。")
    if columns <= 0 or columns > 30:
        errors.append("列数 columns 必须在 1~30 之间。")
    if T < 10 or T > 720:
        errors.append("主观察窗口 T 必须在 10~720 分钟之间。")
    if L < 0 or L > 720:
        errors.append("清场保护上限 L 必须在 0~720 分钟之间。")
    if seed < 0:
        errors.append("随机种子 seed 不能为负数。")
    if not strategies:
        errors.append("请至少选择 1 种管理策略（P0~P3）。")
    if holding_limit < 0 or holding_limit > T:
        errors.append(f"暂离保留期限 holding_limit_minutes 必须在 0~{max(T, 0)} 分钟之间。")
    capacity = max(rows, 0) * max(columns, 0)
    if max_locks <= 0 or (capacity > 0 and max_locks > capacity):
        errors.append(f"最大预约锁座数 max_locks 必须在 1~{capacity}（总座位数）之间。")
    if grace_minutes < 0 or grace_minutes > 120:
        errors.append("预约签到宽限期 grace_minutes 必须在 0~120 分钟之间。")
    if not (0.0 <= absence_prob <= 1.0):
        errors.append("每分钟暂离概率必须在 [0, 1] 范围内。")
    if not (0.0 <= reserve_prob <= 1.0):
        errors.append("预约意愿概率必须在 [0, 1] 范围内。")
    if not (0.0 <= no_show_prob <= 1.0) or not (0.0 <= delay_prob <= 1.0):
        errors.append("爽约概率与迟到概率必须在 [0, 1] 范围内。")
    if no_show_prob + delay_prob > 1.0 + 1e-9:
        errors.append("预约爽约概率与迟到概率之和不能超过 1.0，请调小其中一项。")
    return errors


def build_ui_experiment_config(
    *,
    scenario_preset: str,
    strategies: list[str],
    rows: int,
    columns: int,
    T: int,
    L: int,
    seeds: tuple[int, ...],
    holding_limit: int,
    max_locks: int,
    grace_minutes: int,
    absence_prob: float,
    reserve_prob: float,
    no_show_prob: float,
    delay_prob: float,
) -> ExperimentConfig:
    """根据用户表单参数构造严格校验的 ExperimentConfig。"""
    t1 = max(1, T // 3)
    t2 = max(t1 + 1, (2 * T) // 3)
    if scenario_preset == "S1":
        periods = (
            Period(0, t1, ((0, 70), (1, 25), (2, 5))),
            Period(t1, T, ((0, 80), (1, 18), (2, 2))),
        )
        study_dur = ((45, 2), (60, 4), (90, 3), (120, 1))
        patience = ((15, 3), (20, 5), (30, 2))
    elif scenario_preset == "S2":
        periods = (
            Period(0, t1, ((0, 35), (1, 45), (2, 20))),
            Period(t1, t2, ((0, 50), (1, 38), (2, 12))),
            Period(t2, T, ((0, 65), (1, 28), (2, 7))),
        )
        study_dur = ((60, 3), (90, 4), (120, 3))
        patience = ((10, 2), (15, 5), (25, 3))
    else:
        periods = (
            Period(0, t1, ((0, 15), (1, 40), (2, 35), (3, 10))),
            Period(t1, t2, ((0, 30), (1, 45), (2, 20), (3, 5))),
            Period(t2, T, ((0, 45), (1, 40), (2, 15))),
        )
        study_dur = ((60, 2), (90, 4), (120, 4))
        patience = ((10, 3), (15, 4), (20, 3))

    demand = DemandSpec(periods=periods, study_duration=study_dur, patience_minutes=patience)
    absence = AbsenceSpec(probability=absence_prob, duration=((15, 2), (25, 4), (40, 3), (60, 1)))
    res_demand = ReservationDemandSpec(
        probability=reserve_prob,
        lead_minutes=((10, 3), (20, 5), (30, 2)),
        no_show_probability=no_show_prob,
        delay_probability=delay_prob,
        delay_minutes=((5, 4), (10, 4), (18, 2)),
    )

    scenarios: list[ScenarioConfig] = []
    for sid in strategies:
        scenarios.append(
            ScenarioConfig(
                scenario_id=scenario_preset,
                strategy_id=sid,
                rows=rows,
                columns=columns,
                T=T,
                L=L,
                demand=demand,
                absence=absence,
                source=f"Streamlit 交互仿真 ({scenario_preset})",
                assumptions=f"{rows}x{columns}座, T={T}min, L={L}min, 暂离限期={holding_limit}min",
                generator_version="v1",
                holding_limit_minutes=holding_limit if sid in ("P1", "P3") else None,
                strategy_version="v1",
                behavior_version="learning-v1",
                reservation_demand=res_demand,
                reservation=ReservationRules(max_locks=max_locks, grace_minutes=grace_minutes)
                if sid in ("P2", "P3")
                else None,
            )
        )

    metrics = (
        MetricKey("utilization_rate", "main", "ratio", "V1.2"),
        MetricKey("occupancy_rate", "main", "ratio", "V1.2"),
        MetricKey("held_idle_rate", "main", "ratio", "V1.2"),
        MetricKey("reserved_idle_rate", "main", "ratio", "V1.2"),
        MetricKey("average_waiting_time", "main", "minutes", "V1.2"),
        MetricKey("mean_queue_length", "main", "students", "V1.2"),
        MetricKey("max_queue_length", "main", "students", "V1.2"),
        MetricKey("congestion_rate", "main", "ratio", "V1.2"),
        MetricKey("conflict_events", "main", "events", "V1.2"),
        MetricKey("student_abandonment_rate", "main", "student_ratio", "V1.2"),
        MetricKey("evacuation_minutes", "clearance", "minutes", "V1.2"),
    )
    ts_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return validate_config(
        ExperimentConfig(
            experiment_id=f"ui-{scenario_preset}-{ts_id}",
            comparison_id=f"ui-cmp-{ts_id}",
            purpose="interactive",
            scenarios=tuple(scenarios),
            seeds=seeds,
            metrics=metrics,
        )
    )


def _metric_val(metrics_obj, name: str, scope: str = "main") -> float | None:
    if metrics_obj is None:
        return None
    if scope == "main":
        phase = getattr(metrics_obj, "main", None)
        if phase is None:
            return None
        for item in getattr(phase, "metrics", ()):
            if item.name == name:
                return float(item.value) if item.value is not None else None
        return None
    if scope == "clearance":
        cl = getattr(metrics_obj, "clearance", None)
        if cl is None:
            return None
        if name == "evacuation_minutes":
            val = getattr(cl, "evacuation_minutes", None)
            return float(val) if val is not None else None
        pm = getattr(cl, "phase_metrics", None)
        if pm is not None:
            for item in getattr(pm, "metrics", ()):
                if item.name == name:
                    return float(item.value) if item.value is not None else None
        return None
    if scope == "run":
        for item in getattr(metrics_obj, "run", ()):
            if item.name == name:
                return float(item.value) if item.value is not None else None
    return None


def _show_fig(fig) -> None:
    """渲染 Matplotlib 图表并立即关闭 Figure 释放内存，防止长时演示句柄泄漏。"""
    try:
        st.pyplot(fig, clear_figure=True)
    finally:
        plt.close(fig)


def _record_status(rec: ExperimentRecord) -> str:
    st_obj = getattr(getattr(rec, "metrics", None), "status", None)
    if st_obj is None:
        return "UNKNOWN"
    return getattr(st_obj, "value", str(st_obj))


def _render_phase_cards(out_record: ExperimentRecord, run_data: RunData) -> None:
    """将主观察窗口 (0~T) 与清场疏散阶段 (T~T+L) 指标分开展示。"""
    m = out_record.metrics
    st.markdown("**主观察窗口核心指标（0 ~ T 分钟）**")
    c1, c2, c3, c4, c5 = st.columns(5)
    util = _metric_val(m, "utilization_rate")
    occ = _metric_val(m, "occupancy_rate")
    wait = _metric_val(m, "average_waiting_time")
    cong = _metric_val(m, "congestion_rate")
    aband = _metric_val(m, "student_abandonment_rate")
    c1.metric("实际座位利用率", f"{util * 100:.1f}%" if util is not None else "N/A")
    c2.metric("座位占用率(含占座)", f"{occ * 100:.1f}%" if occ is not None else "N/A")
    c3.metric("平均首次等待", f"{wait:.2f} min" if wait is not None else "N/A")
    c4.metric("拥堵比例", f"{cong * 100:.1f}%" if cong is not None else "N/A")
    c5.metric("学生放弃率", f"{aband * 100:.1f}%" if aband is not None else "N/A")

    # 清场阶段独立指标卡（基于观察截止快照与清场耗时）
    evac = _metric_val(m, "evacuation_minutes", scope="clearance")
    main_intervals = [iv for iv in run_data.intervals if iv.phase == "main"]
    boundary_snap = main_intervals[-1].snapshot if main_intervals else run_data.initial_snapshot
    b_occ = sum(1 for s in boundary_snap.seats if s.state == SeatState.OCCUPIED) if boundary_snap else 0
    b_held = sum(1 for s in boundary_snap.seats if s.state == SeatState.HELD) if boundary_snap else 0
    b_res = sum(1 for s in boundary_snap.seats if s.state == SeatState.RESERVED) if boundary_snap else 0
    b_q = len(boundary_snap.queue) if boundary_snap else 0
    status_text = _record_status(out_record)

    st.markdown("**清场疏散阶段指标（主窗口截止后 T ~ T+L 分钟）**")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("清场疏散总耗时", f"{evac:.0f} min" if evac is not None else "N/A")
    k2.metric("截止时在座人数", f"{b_occ} 人")
    k3.metric("截止时暂离占座", f"{b_held} 座")
    k4.metric("截止时预约/排队", f"{b_res} 约 / {b_q} 排")
    k5.metric("清场终止状态", status_text)


def _render_single_and_compare(batch: BatchResult, rows: int, columns: int) -> None:
    """渲染结果区：多策略并排对照表 + 主窗口/清场分期指标卡 + 时间序列/热力图 + 分钟级座位动态回放。"""
    st.subheader("结果区 · 策略指标并排对比")
    table_rows = []
    for out in batch.outcomes:
        ident = out.record.identity
        m = out.record.metrics
        util = _metric_val(m, "utilization_rate")
        occ = _metric_val(m, "occupancy_rate")
        held_idle = _metric_val(m, "held_idle_rate")
        res_idle = _metric_val(m, "reserved_idle_rate")
        wait = _metric_val(m, "average_waiting_time")
        max_q = _metric_val(m, "max_queue_length")
        cong = _metric_val(m, "congestion_rate")
        conf = _metric_val(m, "conflict_events")
        aband = _metric_val(m, "student_abandonment_rate")
        evac = _metric_val(m, "evacuation_minutes", scope="clearance")
        table_rows.append({
            "场景": ident.scenario_id,
            "策略": STRATEGY_LABELS.get(ident.strategy_id, ident.strategy_id),
            "种子": ident.seed,
            "实际利用率(%)": round(util * 100, 2) if util is not None else None,
            "座位占用率(%)": round(occ * 100, 2) if occ is not None else None,
            "暂离闲置(%)": round(held_idle * 100, 2) if held_idle is not None else None,
            "预约闲置(%)": round(res_idle * 100, 2) if res_idle is not None else None,
            "首次平均等待(min)": round(wait, 2) if wait is not None else None,
            "最大队长": int(max_q) if max_q is not None else None,
            "拥堵比例(%)": round(cong * 100, 2) if cong is not None else None,
            "竞争事件": int(conf) if conf is not None else None,
            "学生放弃率(%)": round(aband * 100, 2) if aband is not None else None,
            "清场耗时(min)": round(evac, 1) if evac is not None else None,
        })

    df = pd.DataFrame(table_rows)
    st.dataframe(df, width="stretch", hide_index=True)

    valid_outcomes = [o for o in batch.outcomes if o.data is not None]
    if not valid_outcomes:
        st.warning("当前批次暂无可展示的明细运行数据。")
        return

    options = [
        f"{o.record.identity.scenario_id} | {STRATEGY_LABELS.get(o.record.identity.strategy_id, o.record.identity.strategy_id)} | seed={o.record.identity.seed}"
        for o in valid_outcomes
    ]
    chosen_idx = st.selectbox("选择查看单次仿真详情与热力图", range(len(options)), format_func=lambda i: options[i])
    out = valid_outcomes[chosen_idx]
    assert out.data is not None

    _render_phase_cards(out.record, out.data)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_ts = plot_run_timeseries(out.data)
        _show_fig(fig_ts)
    with col_right:
        hm_mode = st.radio(
            "热力图模式",
            ("utilization", "idle"),
            format_func=lambda x: "实际使用率" if x == "utilization" else "占座/预约闲置率",
            horizontal=True,
        )
        fig_hm = plot_seat_heatmap(out.data, rows=rows, columns=columns, mode=hm_mode)
        _show_fig(fig_hm)

    # 分钟级座位四态时间轴动态回放（支持同分钟双策略并排对比）
    st.markdown("---")
    st.subheader("自习室座位实时四态 · 分钟级时间轴回放")
    max_step = max(len(o.data.intervals) - 1 for o in valid_outcomes if o.data is not None)
    slider_max = max(max_step, 1)
    if "live_playback_slider" not in st.session_state:
        st.session_state["live_playback_slider"] = min(60, slider_max)
    elif st.session_state["live_playback_slider"] > slider_max:
        st.session_state["live_playback_slider"] = slider_max
    minute_t = st.slider(
        "拖动时间轴查看第 t 分钟全教室座位状态（支持主窗口与清场期）",
        min_value=0,
        max_value=slider_max,
        key="live_playback_slider",
    )

    if len(valid_outcomes) >= 2:
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            left_idx = st.selectbox(
                "左侧对比策略",
                range(len(options)),
                index=0,
                format_func=lambda i: options[i],
                key="playback_left_sel",
            )
            left_out = valid_outcomes[left_idx]
            assert left_out.data is not None
            fig_l = plot_seat_snapshot(left_out.data, rows=rows, columns=columns, minute=minute_t)
            _show_fig(fig_l)
        with pcol2:
            right_idx = st.selectbox(
                "右侧对比策略",
                range(len(options)),
                index=min(len(options) - 1, 1),
                format_func=lambda i: options[i],
                key="playback_right_sel",
            )
            right_out = valid_outcomes[right_idx]
            assert right_out.data is not None
            fig_r = plot_seat_snapshot(right_out.data, rows=rows, columns=columns, minute=minute_t)
            _show_fig(fig_r)
    else:
        fig_snap = plot_seat_snapshot(out.data, rows=rows, columns=columns, minute=minute_t)
        _show_fig(fig_snap)

    st.download_button(
        "下载本次对比结果 CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{batch.config.experiment_id}_comparison.csv",
        mime="text/csv",
    )


@st.cache_data(show_spinner=False)
def _build_results_zip_bytes() -> bytes:
    """将 results/ 下的所有 CSV 汇总表、evaluation_report.json 与 charts/*.png 打包为内存 ZIP。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in (
            "summary_descriptive.csv",
            "summary_paired.csv",
            "summary_sensitivity.csv",
            "summary_p3_tuning.csv",
            "summary_stress.csv",
            "evaluation_report.json",
        ):
            fpath = RESULTS_ROOT / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
        charts_dir = RESULTS_ROOT / "charts"
        if charts_dir.exists():
            for png in sorted(charts_dir.glob("*.png")):
                zf.write(png, arcname=f"charts/{png.name}")
    return buf.getvalue()


def _render_batch_evaluation_tab() -> None:
    """展示已落盘的 790 次主实验、敏感性分析、P3 二维调优与极端压力测试仪表盘。"""
    st.subheader("正式 790 次批量实验、参数调优与极端压力测试仪表盘")
    desc_csv = RESULTS_ROOT / "summary_descriptive.csv"
    paired_csv = RESULTS_ROOT / "summary_paired.csv"
    sens_csv = RESULTS_ROOT / "summary_sensitivity.csv"
    p3_csv = RESULTS_ROOT / "summary_p3_tuning.csv"
    stress_csv = RESULTS_ROOT / "summary_stress.csv"

    if not desc_csv.exists():
        st.info("尚未检测到正式批量实验汇总文件。请在终端运行 `python train.py` 和 `python evaluate.py` 生成完整 240 次实验结果。")
        return

    desc_df = pd.read_csv(desc_csv)
    paired_df = pd.read_csv(paired_csv) if paired_csv.exists() else pd.DataFrame()

    # 顶部核心结论 KPI 卡
    if not paired_df.empty:
        st.markdown("**核心实验结论速览（配对检验 vs P0 基准，n = 20 种子）**")
        kc1, kc2, kc3, kc4 = st.columns(4)

        def _get_pp(sc: str, cand: str, metric: str) -> tuple[float | None, float | None]:
            sub = paired_df[
                (paired_df["scenario_id"] == sc)
                & (paired_df["candidate"] == cand)
                & (paired_df["metric"] == metric)
            ]
            if sub.empty:
                return None, None
            row = sub.iloc[0]
            pp = float(row["mean_pp"]) if pd.notna(row["mean_pp"]) else None
            pv = float(row["p_value"]) if pd.notna(row["p_value"]) else None
            return pp, pv

        s2_p1_pp, s2_p1_p = _get_pp("S2", "P1", "utilization_rate")
        s3_p1_pp, s3_p1_p = _get_pp("S3", "P1", "utilization_rate")
        s3_p3_pp, s3_p3_p = _get_pp("S3", "P3", "utilization_rate")
        s3_p3_ab, _ = _get_pp("S3", "P3", "student_abandonment_rate")

        kc1.metric(
            "S2 常规高峰 · P1 利用率增益",
            f"+{s2_p1_pp:.2f} pp" if s2_p1_pp is not None else "N/A",
            delta="p < 0.001 ***" if s2_p1_p is not None and s2_p1_p < 0.001 else None,
        )
        kc2.metric(
            "S3 考前高压 · P1 利用率增益",
            f"+{s3_p1_pp:.2f} pp" if s3_p1_pp is not None else "N/A",
            delta="p < 0.001 ***" if s3_p1_p is not None and s3_p1_p < 0.001 else None,
        )
        kc3.metric(
            "S3 考前高压 · P3 利用率增益",
            f"+{s3_p3_pp:.2f} pp" if s3_p3_pp is not None else "N/A",
            delta="p < 0.001 ***" if s3_p3_p is not None and s3_p3_p < 0.001 else None,
        )
        kc4.metric(
            "S3 考前高压 · P3 放弃率变化",
            f"{s3_p3_ab:+.2f} pp" if s3_p3_ab is not None else "N/A",
            delta="显著降低拥堵放弃" if s3_p3_ab is not None and s3_p3_ab < 0 else None,
            delta_color="inverse",
        )

    # 一键打包导出全部 CSV + 图表 ZIP
    st.download_button(
        "一键打包下载全部汇总表与高清图表 (.zip)",
        data=_build_results_zip_bytes(),
        file_name="mesa_seat_simulation_results.zip",
        mime="application/zip",
    )

    # 交互式筛选器
    st.markdown("**交互式数据表筛选**")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        sc_filter = st.multiselect(
            "筛选场景",
            options=sorted(desc_df["scenario_id"].unique().tolist()),
            default=sorted(desc_df["scenario_id"].unique().tolist()),
            key="batch_sc_filter",
        )
    with fc2:
        st_filter = st.multiselect(
            "筛选策略",
            options=sorted(desc_df["strategy_id"].unique().tolist()),
            default=sorted(desc_df["strategy_id"].unique().tolist()),
            key="batch_st_filter",
        )
    with fc3:
        metric_opts = desc_df["metric"].unique().tolist()
        default_metrics = [
            m
            for m in ("utilization_rate", "occupancy_rate", "held_idle_rate", "average_waiting_time", "student_abandonment_rate")
            if m in metric_opts
        ]
        m_filter = st.multiselect(
            "筛选指标",
            options=metric_opts,
            default=default_metrics or metric_opts[:5],
            key="batch_metric_filter",
        )

    filtered_desc = desc_df[
        desc_df["scenario_id"].isin(sc_filter)
        & desc_df["strategy_id"].isin(st_filter)
        & desc_df["metric"].isin(m_filter)
    ]
    st.markdown("**描述统计（均值、方差、标准差、95% CI）**")
    st.dataframe(filtered_desc, width="stretch", hide_index=True)

    if not paired_df.empty:
        cand_filter = [s for s in st_filter if s != "P0"]
        filtered_paired = paired_df[
            paired_df["scenario_id"].isin(sc_filter)
            & paired_df["candidate"].isin(cand_filter)
            & paired_df["metric"].isin(m_filter)
        ]
        st.markdown("**配对比较（P1 / P2 / P3 vs P0 Baseline）**")
        if filtered_paired.empty:
            st.info("当前筛选条件下无配对比较行（请至少勾选 P1 / P2 / P3 中的一个候选策略）。")
        else:
            st.dataframe(filtered_paired, width="stretch", hide_index=True)

    charts_dir = RESULTS_ROOT / "charts"
    if charts_dir.exists():
        st.markdown("**关键对比图表**")
        all_charts = (
            ("bar_utilization_rate.png", "多场景策略对比 — 实际座位利用率"),
            ("bar_average_waiting_time.png", "多场景策略对比 — 平均首次等待时间"),
            ("bar_congestion_rate.png", "多场景策略对比 — 拥堵比例"),
            ("bar_student_abandonment_rate.png", "多场景策略对比 — 学生放弃率"),
            ("box_S3_utilization_rate.png", "高需求场景 S3 — 20 种子实际利用率箱线图"),
            ("box_S3_average_waiting_time.png", "高需求场景 S3 — 20 种子平均等待箱线图"),
            ("timeseries_S3_P0.png", "高需求场景 S3 · P0 基线时间序列"),
            ("timeseries_S3_P1.png", "高需求场景 S3 · P1 暂离限时时间序列"),
            ("timeseries_S3_P3.png", "高需求场景 S3 · P3 综合策略时间序列"),
            ("heatmap_S3_P0.png", "高需求场景 S3 · P0 座位热力图"),
            ("heatmap_S3_P3.png", "高需求场景 S3 · P3 座位热力图"),
            ("sensitivity_utilization_rate.png", "暂离保留期限敏感性曲线 — 实际座位利用率"),
            ("sensitivity_held_idle_rate.png", "暂离保留期限敏感性曲线 — 暂离占座闲置占比"),
            ("sensitivity_average_waiting_time.png", "暂离保留期限敏感性曲线 — 平均首次等待时间"),
            ("sensitivity_hold_expired_students.png", "暂离保留期限敏感性曲线 — 暂离失座人数"),
            ("p3_tuning_utilization_rate.png", "P3 二维参数调优热力图 — 实际座位利用率（暂离期限 × 签到宽限）"),
            ("p3_tuning_student_abandonment_rate.png", "P3 二维参数调优热力图 — 学生放弃率（暂离期限 × 签到宽限）"),
            ("stress_utilization_rate.png", "极端到达率压力测试 — 实际座位利用率抗压曲线（0.5×~2.5×）"),
            ("stress_average_waiting_time.png", "极端到达率压力测试 — 平均首次等待时间拐点曲线"),
            ("stress_student_abandonment_rate.png", "极端到达率压力测试 — 学生放弃率崩溃曲线"),
        )
        available = [(f, c) for f, c in all_charts if (charts_dir / f).exists()]
        if available:
            cols = st.columns(2)
            for idx, (fname, caption) in enumerate(available):
                with cols[idx % 2]:
                    st.image(str(charts_dir / fname), caption=caption, width="stretch")

    if p3_csv.exists():
        p3_df = pd.read_csv(p3_csv)
        st.markdown("**P3 组合策略二维参数调优明细（暂离期限 × 预约签到宽限期，S3 场景）**")
        st.dataframe(p3_df, width="stretch", hide_index=True)

    if stress_csv.exists():
        stress_df = pd.read_csv(stress_csv)
        st.markdown("**极端到达率压力测试数据（0.5×～2.5×，P0 vs P1 vs P3）**")
        st.dataframe(stress_df, width="stretch", hide_index=True)

    if sens_csv.exists():
        sens_df = pd.read_csv(sens_csv)
        st.markdown("**暂离保留期限敏感性数据**")
        st.dataframe(sens_df, width="stretch", hide_index=True)


def _extract_record_dict_fast(fpath: Path) -> dict:
    """优先从规范化 attempt JSON 尾部 64KB 提取 payload.record，失败时回退全量解析。"""
    size = fpath.stat().st_size
    if size > 65536:
        with fpath.open("rb") as fp:
            fp.seek(size - 65536)
            tail = fp.read().decode("utf-8", errors="ignore")
        needle = '"record":'
        idx = tail.rfind(needle)
        if idx != -1:
            try:
                rec_obj, _ = json.JSONDecoder().raw_decode(tail[idx + len(needle):].lstrip())
                if isinstance(rec_obj, dict) and "identity" in rec_obj and "metrics" in rec_obj:
                    return rec_obj
            except json.JSONDecodeError:
                pass
    obj = json.loads(fpath.read_text(encoding="utf-8"))
    return obj["payload"]["record"]


@st.cache_resource(show_spinner=False)
def _fast_load_history_records(store_dir_str: str) -> tuple[ExperimentConfig, list[ExperimentRecord]]:
    """快速只读恢复本地持久化实验库中的配置与全部运行记录（不加载全量时间序列）。"""
    store_dir = Path(store_dir_str)
    cfg = unpack((store_dir / "config.json").read_bytes(), "config", ExperimentConfig)
    manifest = unpack((store_dir / "manifest.json").read_bytes(), "manifest", Manifest)
    attempts_dir = store_dir / "attempts"
    recs: list[ExperimentRecord] = []
    for att in manifest.attempts:
        if not att.sha256:
            continue
        fpath = attempts_dir / f"{digest(att.run_id.encode())}.json"
        if not fpath.exists():
            continue
        recs.append(_decode(_extract_record_dict_fast(fpath), ExperimentRecord))
    return cfg, recs


@st.cache_resource(show_spinner=False)
def _fast_load_single_run_data(store_dir_str: str, run_id: str) -> RunData | None:
    """按需解码单个历史运行的完整 RunData 用于时间序列、热力图与时间轴回放。"""
    fpath = Path(store_dir_str) / "attempts" / f"{digest(run_id.encode())}.json"
    if not fpath.exists():
        return None
    obj = json.loads(fpath.read_text(encoding="utf-8"))
    raw_data = obj.get("payload", {}).get("data")
    if raw_data is None:
        return None
    return _decode(raw_data, RunData)


def _render_history_tab() -> None:
    """历史区：浏览本地持久化实验库，支持按场景/策略筛选、一键恢复回放图表及下载 CSV/JSON。"""
    st.subheader("历史区 · 本地持久化实验记录与回放")
    stores: list[tuple[str, Path]] = []
    if (RESULTS_ROOT / "main" / "manifest.json").exists():
        stores.append(("主实验 / main", RESULTS_ROOT / "main"))
    if APP_HISTORY_ROOT.exists():
        for child in sorted(APP_HISTORY_ROOT.iterdir(), reverse=True):
            if child.is_dir() and (child / "manifest.json").exists():
                stores.append((f"交互运行 / {child.name}", child))
    sens_root = RESULTS_ROOT / "sensitivity"
    if sens_root.exists():
        for child in sorted(sens_root.iterdir()):
            if child.is_dir() and (child / "manifest.json").exists():
                stores.append((f"敏感性 / {child.name}", child))
    p3_root = RESULTS_ROOT / "p3_tuning"
    if p3_root.exists():
        for child in sorted(p3_root.iterdir()):
            if child.is_dir() and (child / "manifest.json").exists():
                stores.append((f"P3调优 / {child.name}", child))
    stress_root = RESULTS_ROOT / "stress"
    if stress_root.exists():
        for child in sorted(stress_root.iterdir()):
            if child.is_dir() and (child / "manifest.json").exists():
                stores.append((f"压力测试 / {child.name}", child))

    if not stores:
        st.info("本地暂无历史实验记录。请在左侧勾选「保存记录到本地历史」后运行仿真，或运行 `python train.py`。")
        return

    records = []
    for label, p in stores:
        try:
            cfg_raw = json.loads((p / "config.json").read_text(encoding="utf-8"))
            man_raw = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            cfg_data = cfg_raw.get("payload", cfg_raw)
            man_data = man_raw.get("payload", man_raw)
            attempts = man_data.get("attempts", [])
            records.append({
                "来源分类": label,
                "实验编号": cfg_data.get("experiment_id", p.name),
                "用途": cfg_data.get("purpose", "-"),
                "场景策略数": len(cfg_data.get("scenarios", [])),
                "种子数": len(cfg_data.get("seeds", [])),
                "已落盘运行数": sum(1 for a in attempts if a.get("sha256")),
                "路径": str(p),
            })
        except Exception as exc:
            records.append({
                "来源分类": label,
                "实验编号": f"读取失败: {exc}",
                "用途": "-",
                "场景策略数": 0,
                "种子数": 0,
                "已落盘运行数": 0,
                "路径": str(p),
            })

    hist_df = pd.DataFrame(records)
    st.dataframe(hist_df.drop(columns=["路径"]), width="stretch", hide_index=True)

    selected_label = st.selectbox("选择历史实验库进行查阅、回放或导出", [r["来源分类"] for r in records])
    chosen_path = Path(next(r["路径"] for r in records if r["来源分类"] == selected_label))

    dl_col1, dl_col2 = st.columns([1, 1])
    cfg_file = chosen_path / "config.json"
    if cfg_file.exists():
        with dl_col1:
            st.download_button(
                f"下载 config.json ({chosen_path.name})",
                data=cfg_file.read_bytes(),
                file_name=f"{chosen_path.name}_config.json",
                mime="application/json",
            )
    with dl_col2:
        load_clicked = st.button("从本地恢复并回放该实验库", key="load_history_store_btn")

    if load_clicked:
        with st.spinner("正在只读恢复历史运行记录..."):
            try:
                st.session_state["loaded_history_path"] = str(chosen_path)
                st.session_state["loaded_history_data"] = _fast_load_history_records(str(chosen_path))
            except Exception as exc:
                st.error(f"恢复历史实验库失败：{exc}")
                return

    if st.session_state.get("loaded_history_path") == str(chosen_path) and "loaded_history_data" in st.session_state:
        h_cfg, h_recs = st.session_state["loaded_history_data"]
        if not h_recs:
            st.warning("该实验库中暂无已完成的运行记录。")
            return

        # 按场景与策略筛选
        h_sc_all = sorted({r.identity.scenario_id for r in h_recs})
        h_st_all = sorted({r.identity.strategy_id for r in h_recs})
        f1, f2 = st.columns(2)
        with f1:
            sel_sc = st.multiselect("按场景筛选", h_sc_all, default=h_sc_all, key="hist_sc_sel")
        with f2:
            sel_st = st.multiselect("按策略筛选", h_st_all, default=h_st_all, key="hist_st_sel")

        filtered_recs = [
            r for r in h_recs if r.identity.scenario_id in sel_sc and r.identity.strategy_id in sel_st
        ]
        summary_rows = []
        for r in filtered_recs:
            m = r.metrics
            util = _metric_val(m, "utilization_rate")
            occ = _metric_val(m, "occupancy_rate")
            wait = _metric_val(m, "average_waiting_time")
            aband = _metric_val(m, "student_abandonment_rate")
            evac = _metric_val(m, "evacuation_minutes", scope="clearance")
            summary_rows.append({
                "场景": r.identity.scenario_id,
                "策略": r.identity.strategy_id,
                "种子": r.identity.seed,
                "状态": _record_status(r),
                "实际利用率(%)": round(util * 100, 2) if util is not None else None,
                "座位占用率(%)": round(occ * 100, 2) if occ is not None else None,
                "平均等待(min)": round(wait, 2) if wait is not None else None,
                "放弃率(%)": round(aband * 100, 2) if aband is not None else None,
                "清场耗时(min)": round(evac, 1) if evac is not None else None,
            })

        rec_df = pd.DataFrame(summary_rows)
        st.dataframe(rec_df, width="stretch", hide_index=True)
        st.download_button(
            f"下载 {chosen_path.name} 筛选明细 CSV",
            data=rec_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{chosen_path.name}_records.csv",
            mime="text/csv",
            key="dl_hist_csv",
        )

        if filtered_recs:
            run_labels = [
                f"{r.identity.scenario_id} | {r.identity.strategy_id} | seed={r.identity.seed} ({_record_status(r)})"
                for r in filtered_recs
            ]
            pick_idx = st.selectbox("选择单条历史运行回放图表与时间轴", range(len(run_labels)), format_func=lambda i: run_labels[i], key="hist_run_pick")
            picked_rec = filtered_recs[pick_idx]
            run_data = _fast_load_single_run_data(str(chosen_path), picked_rec.identity.run_id)
            if run_data is not None:
                scene_meta = next(
                    (
                        s
                        for s in h_cfg.scenarios
                        if s.scenario_id == picked_rec.identity.scenario_id
                        and s.strategy_id == picked_rec.identity.strategy_id
                    ),
                    h_cfg.scenarios[0],
                )
                _render_phase_cards(picked_rec, run_data)
                hc1, hc2 = st.columns(2)
                with hc1:
                    _show_fig(plot_run_timeseries(run_data))
                with hc2:
                    _show_fig(
                        plot_seat_heatmap(run_data, rows=scene_meta.rows, columns=scene_meta.columns, mode="utilization"),
                    )
                max_m = max(len(run_data.intervals) - 1, 1)
                if "hist_snap_slider" not in st.session_state:
                    st.session_state["hist_snap_slider"] = min(60, max_m)
                elif st.session_state["hist_snap_slider"] > max_m:
                    st.session_state["hist_snap_slider"] = max_m
                hm_t = st.slider("历史运行分钟级座位快照", 0, max_m, key="hist_snap_slider")
                _show_fig(
                    plot_seat_snapshot(run_data, rows=scene_meta.rows, columns=scene_meta.columns, minute=hm_t),
                )


def main() -> None:
    st.set_page_config(page_title="自习室座位仿真与占座策略分析系统", layout="wide")
    st.title("基于 Mesa 的自习室座位选择行为仿真与占座策略系统")
    st.caption("项目 112 · 支持 P0～P3 多策略并排对比、四态时间序列、座位热力图、敏感性分析与本地历史追溯")

    # ===================== 1. 输入区 =====================
    with st.sidebar:
        st.header("输入区 · 仿真参数配置")
        with st.form("sim_input_form"):
            scenario_preset = st.selectbox("需求场景预设", ("S1", "S2", "S3"), index=2, help="S1=低需求，S2=常规需求，S3=高需求(考前高峰)")
            strategies = st.multiselect("对比策略集合", ["P0", "P1", "P2", "P3"], default=["P0", "P1", "P3"])
            col_r, col_c = st.columns(2)
            rows = col_r.number_input("自习室行数", value=6, step=1)
            columns = col_c.number_input("自习室列数", value=10, step=1)
            col_t, col_l = st.columns(2)
            T = col_t.number_input("主窗口 T (分钟)", value=180, step=10)
            L = col_l.number_input("清场上限 L (分钟)", value=360, step=30)
            seed = st.number_input("随机种子 seed", value=1001, step=1)
            holding_limit = st.number_input("P1/P3 暂离限时 (分钟)", value=20, step=5)
            max_locks = st.number_input("P2/P3 最大预约锁座数", value=30, step=5)
            grace_minutes = st.number_input("P2/P3 签到宽限期 (分钟)", value=10, step=5)
            absence_prob = st.number_input("每分钟暂离概率", value=0.018, step=0.002, format="%.3f")
            reserve_prob = st.number_input("预约意愿概率", value=0.40, step=0.05, format="%.2f")
            no_show_prob = st.number_input("预约爽约概率", value=0.15, step=0.05, format="%.2f")
            delay_prob = st.number_input("预约迟到概率", value=0.15, step=0.05, format="%.2f")
            save_local = st.checkbox("保存实验记录到本地历史", value=True)
            submitted = st.form_submit_button("开始仿真并对比", type="primary", width="stretch")

        with st.expander("异常输入自检（答辩演示）", expanded=False):
            st.caption("一键注入 5 类非法参数，验证系统边界校验与友好错误提示（不崩溃）：")
            demo_presets = {
                "空策略集合": dict(rows=6, columns=10, T=180, L=360, seed=1001, strategies=[], holding_limit=20, max_locks=30, grace_minutes=10, absence_prob=0.018, reserve_prob=0.40, no_show_prob=0.15, delay_prob=0.15),
                "越界行数/列数 (0×10)": dict(rows=0, columns=10, T=180, L=360, seed=1001, strategies=["P0"], holding_limit=20, max_locks=30, grace_minutes=10, absence_prob=0.018, reserve_prob=0.40, no_show_prob=0.15, delay_prob=0.15),
                "非法概率 (1.5)": dict(rows=6, columns=10, T=180, L=360, seed=1001, strategies=["P0"], holding_limit=20, max_locks=30, grace_minutes=10, absence_prob=1.5, reserve_prob=0.40, no_show_prob=0.15, delay_prob=0.15),
                "负暂离限时 (-5)": dict(rows=6, columns=10, T=180, L=360, seed=1001, strategies=["P1"], holding_limit=-5, max_locks=30, grace_minutes=10, absence_prob=0.018, reserve_prob=0.40, no_show_prob=0.15, delay_prob=0.15),
                "越界锁座数 (999>60)": dict(rows=6, columns=10, T=180, L=360, seed=1001, strategies=["P3"], holding_limit=20, max_locks=999, grace_minutes=10, absence_prob=0.018, reserve_prob=0.40, no_show_prob=0.15, delay_prob=0.15),
            }
            for label, params in demo_presets.items():
                if st.button(f"触发：{label}", key=f"demo_err_{label}", width="stretch"):
                    st.session_state["demo_validation_errors"] = (label, validate_ui_inputs(**params))

    # ===================== 2. 错误提示区 =====================
    error_box = st.container()
    if "demo_validation_errors" in st.session_state and not submitted:
        demo_label, demo_errs = st.session_state.pop("demo_validation_errors")
        with error_box:
            st.error(f"【异常自检 · {demo_label}】参数校验已拦截：\n" + "\n".join(f"- {e}" for e in demo_errs))
    if submitted:
        errors = validate_ui_inputs(
            rows=int(rows),
            columns=int(columns),
            T=int(T),
            L=int(L),
            seed=int(seed),
            strategies=strategies,
            holding_limit=int(holding_limit),
            max_locks=int(max_locks),
            grace_minutes=int(grace_minutes),
            absence_prob=float(absence_prob),
            reserve_prob=float(reserve_prob),
            no_show_prob=float(no_show_prob),
            delay_prob=float(delay_prob),
        )
        if errors:
            with error_box:
                st.error("参数校验未通过，请按以下提示修正后重新提交：\n" + "\n".join(f"- {e}" for e in errors))
        else:
            try:
                cfg = build_ui_experiment_config(
                    scenario_preset=scenario_preset,
                    strategies=strategies,
                    rows=int(rows),
                    columns=int(columns),
                    T=int(T),
                    L=int(L),
                    seeds=(int(seed),),
                    holding_limit=int(holding_limit),
                    max_locks=int(max_locks),
                    grace_minutes=int(grace_minutes),
                    absence_prob=float(absence_prob),
                    reserve_prob=float(reserve_prob),
                    no_show_prob=float(no_show_prob),
                    delay_prob=float(delay_prob),
                )
                with st.spinner("正在执行 Mesa 多智能体仿真..."):
                    batch = run_batch(cfg)
                st.session_state["last_batch"] = batch
                st.session_state["last_dims"] = (int(rows), int(columns))
                if save_local:
                    try:
                        run_dir = APP_HISTORY_ROOT / cfg.experiment_id
                        store = ExperimentStore.create(run_dir, cfg)
                        store.save_batch(batch, expected_revision=0)
                        st.success(f"仿真完成，记录已保存到本地历史：`{run_dir.name}`")
                    except Exception as save_exc:
                        with error_box:
                            st.warning(f"仿真已完成并展示结果，但保存到本地历史失败：{save_exc}")
                else:
                    st.success("仿真完成（当前未写入本地历史）。")
            except Exception as run_exc:
                with error_box:
                    st.error(f"仿真执行异常：{run_exc}")

    # ===================== 3. 结果区 & 4. 历史区 =====================
    tab_sim, tab_eval, tab_hist = st.tabs(["交互仿真与策略对比", "790次批量实验与压力测试", "历史记录与导出"])

    with tab_sim:
        if "last_batch" in st.session_state:
            r, c = st.session_state["last_dims"]
            _render_single_and_compare(st.session_state["last_batch"], r, c)
        else:
            st.info("请在左侧「输入区」设置参数并点击 **开始仿真并对比**，即可实时查看四态时间序列、座位热力图与多策略并排指标。")

    with tab_eval:
        _render_batch_evaluation_tab()

    with tab_hist:
        _render_history_tab()


if __name__ == "__main__":
    main()
