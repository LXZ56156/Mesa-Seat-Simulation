"""基于 Mesa 的自习室座位选择行为仿真与占座策略分析系统（Streamlit 应用）。

严格遵循项目 112 界面四区设计：
1. 输入区（侧边栏表单集中输入，点击按钮后统一校验并执行，避免编辑控件误触发）；
2. 错误提示区（对非法参数、缺失值、负数、超限与保存异常给出明确中文原因与修正建议）；
3. 结果区（区分实际利用率与占用率、主窗口与清场、支持单次仿真 / 多策略并排对比 / 敏感性分析）；
4. 历史区（读取本地 results/ 持久化实验记录、详情查看与 CSV/JSON 导出）。
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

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
    plot_sensitivity_curve,
    plot_strategy_boxplot,
    plot_strategy_comparison_bar,
)
from seat_sim.analysis.descriptive import MetricKey, summarize_runs
from seat_sim.analysis.paired import compare_paired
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
from seat_sim.experiments.persistence import ExperimentStore
from seat_sim.experiments.runner import BatchResult, run_batch
from seat_sim.simulation.reservation import ReservationRules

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
        if name == "average_waiting_time":
            return metrics_obj.main.average_waiting_time.value
        item = metrics_obj.main.values.get(name)
        return item.value if item is not None else None
    if scope == "clearance" and metrics_obj.clearance is not None:
        if name == "evacuation_minutes":
            return metrics_obj.clearance.evacuation_minutes.value
        item = metrics_obj.clearance.values.get(name)
        return item.value if item is not None else None
    return None


def _render_single_and_compare(batch: BatchResult, rows: int, columns: int) -> None:
    """渲染结果区：单次运行核心指标/时间序列/热力图 + 多策略并排对照表。"""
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

    # 选取单次运行查看详细指标卡、时间序列和座位热力图
    options = [
        f"{o.record.identity.scenario_id} | {o.record.identity.strategy_id} | seed={o.record.identity.seed}"
        for o in batch.outcomes
        if o.data is not None
    ]
    if not options:
        st.warning("当前批次暂无可展示的明细运行数据。")
        return

    chosen_idx = st.selectbox("选择查看单次仿真详情与热力图", range(len(options)), format_func=lambda i: options[i])
    out = [o for o in batch.outcomes if o.data is not None][chosen_idx]
    m = out.record.metrics

    c1, c2, c3, c4, c5 = st.columns(5)
    util = _metric_val(m, "utilization_rate")
    occ = _metric_val(m, "occupancy_rate")
    wait = _metric_val(m, "average_waiting_time")
    cong = _metric_val(m, "congestion_rate")
    evac = _metric_val(m, "evacuation_minutes", scope="clearance")
    c1.metric("实际座位利用率", f"{util * 100:.1f}%" if util is not None else "N/A")
    c2.metric("座位占用率(含占座)", f"{occ * 100:.1f}%" if occ is not None else "N/A")
    c3.metric("平均首次等待", f"{wait:.2f} min" if wait is not None else "N/A")
    c4.metric("拥堵比例", f"{cong * 100:.1f}%" if cong is not None else "N/A")
    c5.metric("清场疏散耗时", f"{evac:.0f} min" if evac is not None else "N/A")

    col_left, col_right = st.columns(2)
    with col_left:
        fig_ts = plot_run_timeseries(out.data)
        st.pyplot(fig_ts, clear_figure=True)
    with col_right:
        hm_mode = st.radio("热力图模式", ("utilization", "idle"), format_func=lambda x: "实际使用率" if x == "utilization" else "占座/预约闲置率", horizontal=True)
        fig_hm = plot_seat_heatmap(out.data, rows=rows, columns=columns, mode=hm_mode)
        st.pyplot(fig_hm, clear_figure=True)

    st.download_button(
        "下载本次对比结果 CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{batch.config.experiment_id}_comparison.csv",
        mime="text/csv",
    )


def _render_batch_evaluation_tab() -> None:
    """展示已落盘的 240 次主实验与敏感性实验统计表及图表。"""
    st.subheader("正式 240 次主实验与敏感性分析结果")
    desc_csv = RESULTS_ROOT / "summary_descriptive.csv"
    paired_csv = RESULTS_ROOT / "summary_paired.csv"
    sens_csv = RESULTS_ROOT / "summary_sensitivity.csv"

    if not desc_csv.exists():
        st.info("尚未检测到正式批量实验汇总文件。请在终端运行 `python train.py` 和 `python evaluate.py` 生成完整 240 次实验结果。")
        return

    desc_df = pd.read_csv(desc_csv)
    st.markdown("**描述统计（均值、方差、标准差、95% CI）**")
    st.dataframe(desc_df, width="stretch", hide_index=True)

    if paired_csv.exists():
        paired_df = pd.read_csv(paired_csv)
        st.markdown("**配对比较（P1 / P2 / P3 vs P0 Baseline）**")
        st.dataframe(paired_df, width="stretch", hide_index=True)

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
        )
        available = [(f, c) for f, c in all_charts if (charts_dir / f).exists()]
        if available:
            cols = st.columns(2)
            for idx, (fname, caption) in enumerate(available):
                with cols[idx % 2]:
                    st.image(str(charts_dir / fname), caption=caption, width="stretch")

    if sens_csv.exists():
        sens_df = pd.read_csv(sens_csv)
        st.markdown("**暂离保留期限敏感性数据**")
        st.dataframe(sens_df, width="stretch", hide_index=True)


def _render_history_tab() -> None:
    """历史区：浏览本地落盘的交互运行与批量实验库，支持恢复查看与下载。"""
    st.subheader("历史区 · 本地持久化实验记录")
    stores: list[Path] = []
    if (RESULTS_ROOT / "main" / "manifest.json").exists():
        stores.append(RESULTS_ROOT / "main")
    if APP_HISTORY_ROOT.exists():
        for child in sorted(APP_HISTORY_ROOT.iterdir(), reverse=True):
            if child.is_dir() and (child / "manifest.json").exists():
                stores.append(child)

    if not stores:
        st.info("本地暂无历史实验记录。请在左侧勾选「保存记录到本地历史」后运行仿真，或运行 `python train.py`。")
        return

    records = []
    for p in stores:
        try:
            cfg_raw = json.loads((p / "config.json").read_text(encoding="utf-8"))
            man_raw = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            cfg_data = cfg_raw.get("payload", cfg_raw)
            man_data = man_raw.get("payload", man_raw)
            attempts = man_data.get("attempts", [])
            records.append({
                "实验目录": p.name,
                "实验编号": cfg_data.get("experiment_id", p.name),
                "用途": cfg_data.get("purpose", "-"),
                "场景策略数": len(cfg_data.get("scenarios", [])),
                "种子数": len(cfg_data.get("seeds", [])),
                "已落盘运行数": sum(1 for a in attempts if a.get("sha256")),
                "路径": str(p),
            })
        except Exception as exc:
            records.append({"实验目录": p.name, "实验编号": f"读取失败: {exc}", "用途": "-", "场景策略数": 0, "种子数": 0, "已落盘运行数": 0, "路径": str(p)})

    hist_df = pd.DataFrame(records)
    st.dataframe(hist_df.drop(columns=["路径"]), width="stretch", hide_index=True)

    selected_name = st.selectbox("选择历史实验导出配置", [r["实验目录"] for r in records])
    chosen_path = Path(next(r["路径"] for r in records if r["实验目录"] == selected_name))
    cfg_file = chosen_path / "config.json"
    if cfg_file.exists():
        st.download_button(
            f"下载 {selected_name} 的 config.json",
            data=cfg_file.read_bytes(),
            file_name=f"{selected_name}_config.json",
            mime="application/json",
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

    # ===================== 2. 错误提示区 =====================
    error_box = st.container()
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
    tab_sim, tab_eval, tab_hist = st.tabs(["交互仿真与策略对比", "240次主实验与敏感性分析", "历史记录与导出"])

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
