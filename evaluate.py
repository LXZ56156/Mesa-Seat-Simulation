"""项目 112 独立评估、配对检验与图表生成入口（evaluate.py）。

职责：
1. 从本地 ExperimentStore 只读恢复主实验与敏感性实验记录；
2. 计算描述统计（均值、样本方差、标准差、95% 置信区间）与配对比较（P1/P2/P3 vs P0）；
3. 导出 summary_descriptive.csv、summary_paired.csv、summary_sensitivity.csv 与 evaluation_report.json；
4. 生成时间序列、座位热力图、多策略箱线图、策略对比柱状图与敏感性折线图至 results/charts/。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seat_sim.analysis.charts import (
    plot_run_timeseries,
    plot_seat_heatmap,
    plot_sensitivity_curve,
    plot_strategy_boxplot,
    plot_strategy_comparison_bar,
    save_figure,
)
from seat_sim.analysis.descriptive import DescriptiveSummary, MetricKey, summarize_runs
from seat_sim.analysis.paired import PairedComparison, compare_paired
from seat_sim.experiments.persistence import ExperimentStore

METRIC_LABELS: dict[str, tuple[str, bool]] = {
    "utilization_rate": ("实际座位利用率", True),
    "occupancy_rate": ("座位占用率(含占座/预约)", True),
    "held_idle_rate": ("暂离占座闲置占比", True),
    "reserved_idle_rate": ("预约锁定闲置占比", True),
    "average_waiting_time": ("首次成功平均等待时间 (分钟)", False),
    "mean_queue_length": ("平均等待人数 (人)", False),
    "max_queue_length": ("最大等待人数 (人)", False),
    "congestion_rate": ("拥堵比例", True),
    "conflict_events": ("选座竞争事件数 (次)", False),
    "student_abandonment_rate": ("学生放弃率", True),
    "hold_expired_students": ("暂离失座人数 (人)", False),
    "evacuation_minutes": ("清场疏散总时间 (分钟)", False),
    "total_seconds": ("仿真运行耗时 (秒)", False),
}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_main(main_dir: Path, out_dir: Path) -> dict[str, object]:
    """评估主实验并导出描述统计、配对检验与全套图表。"""
    store = ExperimentStore.open(main_dir)
    batch = store.load_batch()
    cfg = store.config
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    desc_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    summaries_by_name: dict[str, tuple[DescriptiveSummary, ...]] = {}
    paired_by_name: dict[str, list[PairedComparison]] = {}

    for metric in cfg.metrics:
        summaries = summarize_runs(
            batch.records,
            metric,
            plan=batch.plan,
            confidence_level=cfg.confidence_level,
        )
        summaries_by_name[metric.name] = summaries
        for s in summaries:
            ci_low, ci_high = s.confidence_interval if s.confidence_interval is not None else (None, None)
            desc_rows.append({
                "scenario_id": s.group.scenario_id,
                "strategy_id": s.group.strategy_id,
                "metric": metric.name,
                "scope": metric.scope,
                "unit": metric.unit,
                "n": s.n,
                "mean": round(s.mean, 6) if s.mean is not None else "",
                "variance": round(s.variance, 6) if s.variance is not None else "",
                "std": round(s.std, 6) if s.std is not None else "",
                "median": round(s.median, 6) if s.median is not None else "",
                "ci_low": round(ci_low, 6) if ci_low is not None else "",
                "ci_high": round(ci_high, 6) if ci_high is not None else "",
                "excluded": len(s.exclusions),
            })

        paired_list: list[PairedComparison] = []
        for candidate in ("P1", "P2", "P3"):
            comps = compare_paired(
                batch.records,
                metric,
                baseline="P0",
                candidate=candidate,
                plan=batch.plan,
                confidence_level=cfg.confidence_level,
            )
            paired_list.extend(comps)
            for c in comps:
                p_ci_low, p_ci_high = c.confidence_interval if c.confidence_interval is not None else (None, None)
                paired_rows.append({
                    "scenario_id": c.group.scenario_id,
                    "baseline": c.group.baseline,
                    "candidate": c.group.candidate,
                    "metric": metric.name,
                    "paired_n": c.n,
                    "mean_diff": round(c.mean, 6) if c.mean is not None else "",
                    "std_diff": round(c.std, 6) if c.std is not None else "",
                    "mean_pp": round(c.mean_percentage_points, 4)
                    if c.mean_percentage_points is not None
                    else "",
                    "relative_change": round(c.relative_change, 6)
                    if c.relative_change is not None
                    else "",
                    "t_statistic": round(c.t_statistic, 4) if c.t_statistic is not None else "",
                    "p_value": round(c.p_value, 6) if c.p_value is not None else "",
                    "ci_low": round(p_ci_low, 6) if p_ci_low is not None else "",
                    "ci_high": round(p_ci_high, 6) if p_ci_high is not None else "",
                })
        paired_by_name[metric.name] = paired_list

    _write_csv(
        out_dir / "summary_descriptive.csv",
        ["scenario_id", "strategy_id", "metric", "scope", "unit", "n", "mean", "variance", "std", "median", "ci_low", "ci_high", "excluded"],
        desc_rows,
    )
    _write_csv(
        out_dir / "summary_paired.csv",
        ["scenario_id", "baseline", "candidate", "metric", "paired_n", "mean_diff", "std_diff", "mean_pp", "relative_change", "t_statistic", "p_value", "ci_low", "ci_high"],
        paired_rows,
    )

    generated_charts: list[str] = []
    # 1. 跨场景策略对比柱状图
    for key in ("utilization_rate", "average_waiting_time", "congestion_rate", "student_abandonment_rate"):
        if key in summaries_by_name:
            label, is_pct = METRIC_LABELS.get(key, (key, False))
            fig = plot_strategy_comparison_bar(summaries_by_name[key], metric_label=label, as_percent=is_pct)
            generated_charts.append(str(save_figure(fig, charts_dir / f"bar_{key}.png")))

    # 2. 高需求场景 S3 与常规场景 S2 箱线图
    for sc in ("S2", "S3"):
        for key in ("utilization_rate", "average_waiting_time"):
            if key in summaries_by_name:
                label, is_pct = METRIC_LABELS.get(key, (key, False))
                fig = plot_strategy_boxplot(
                    summaries_by_name[key], scenario_id=sc, metric_label=label, as_percent=is_pct
                )
                generated_charts.append(str(save_figure(fig, charts_dir / f"box_{sc}_{key}.png")))

    # 3. 典型单次运行时间序列与座位热力图（S3 场景 P0 vs P1 vs P3，首个种子）
    first_seed = cfg.seeds[0]
    scene_dims = {(s.scenario_id, s.strategy_id): (s.rows, s.columns) for s in cfg.scenarios}
    for sid in ("P0", "P1", "P3"):
        out = next(
            (
                o
                for o in batch.outcomes
                if o.record.identity.scenario_id == "S3"
                and o.record.identity.strategy_id == sid
                and o.record.identity.seed == first_seed
                and o.data is not None
            ),
            None,
        )
        if out is not None and out.data is not None:
            rows, cols = scene_dims[("S3", sid)]
            fig_ts = plot_run_timeseries(
                out.data, title=f"场景 S3 · 策略 {sid} (seed={first_seed}) 座位状态与排队时间序列"
            )
            generated_charts.append(str(save_figure(fig_ts, charts_dir / f"timeseries_S3_{sid}.png")))
            fig_hm = plot_seat_heatmap(
                out.data,
                rows=rows,
                columns=cols,
                mode="utilization",
                title=f"场景 S3 · 策略 {sid} (seed={first_seed}) 座位实际使用率热力图",
            )
            generated_charts.append(str(save_figure(fig_hm, charts_dir / f"heatmap_S3_{sid}.png")))

    # 4. 汇总最优策略结论（基于 S2/S3 实际利用率提升与等待/拥堵改善）
    util_comps = [c for c in paired_by_name.get("utilization_rate", []) if c.group.scenario_id in ("S2", "S3")]
    best_by_scenario: dict[str, dict[str, object]] = {}
    for sc in ("S1", "S2", "S3"):
        sc_comps = [c for c in paired_by_name.get("utilization_rate", []) if c.group.scenario_id == sc and c.mean is not None]
        if sc_comps:
            best = max(sc_comps, key=lambda c: c.mean or 0.0)
            best_by_scenario[sc] = {
                "best_candidate_by_utilization": best.group.candidate,
                "utilization_gain_pp": round(best.mean_percentage_points or 0.0, 3),
                "p_value": round(best.p_value, 6) if best.p_value is not None else None,
            }

    return {
        "experiment_id": cfg.experiment_id,
        "total_records": len(batch.records),
        "descriptive_rows": len(desc_rows),
        "paired_rows": len(paired_rows),
        "best_by_scenario": best_by_scenario,
        "charts": generated_charts,
        "has_s2_s3_gain": any((c.mean or 0.0) > 0 for c in util_comps),
    }


def evaluate_sensitivity(sens_dir: Path, out_dir: Path) -> dict[str, object] | None:
    """评估暂离保留期限敏感性实验并生成敏感性曲线。"""
    if not sens_dir.exists():
        return None

    level_dirs = sorted(
        (p for p in sens_dir.iterdir() if p.is_dir() and p.name.startswith("holding_") and (p / "manifest.json").exists()),
        key=lambda p: int(p.name.removeprefix("holding_").removesuffix("m")),
    )
    if not level_dirs:
        return None

    rows: list[dict[str, object]] = []
    levels: list[int] = []
    target_metrics = (
        MetricKey("utilization_rate", "main", "ratio", "V1.2"),
        MetricKey("average_waiting_time", "main", "minutes", "V1.2"),
        MetricKey("held_idle_rate", "main", "ratio", "V1.2"),
        MetricKey("hold_expired_students", "main", "students", "V1.2"),
    )
    curve_data: dict[str, dict[str, tuple[list[float], list[float]]]] = {m.name: {} for m in target_metrics}

    for ldir in level_dirs:
        limit = int(ldir.name.removeprefix("holding_").removesuffix("m"))
        levels.append(limit)
        store = ExperimentStore.open(ldir)
        batch = store.load_batch()
        for metric in target_metrics:
            sums = summarize_runs(batch.records, metric, plan=batch.plan, confidence_level=store.config.confidence_level)
            for s in sums:
                rows.append({
                    "holding_limit_minutes": limit,
                    "scenario_id": s.group.scenario_id,
                    "strategy_id": s.group.strategy_id,
                    "metric": metric.name,
                    "n": s.n,
                    "mean": round(s.mean, 6) if s.mean is not None else "",
                    "std": round(s.std, 6) if s.std is not None else "",
                })
                means, stds = curve_data[metric.name].setdefault(s.group.scenario_id, ([], []))
                means.append(s.mean if s.mean is not None else 0.0)
                stds.append(s.std if s.std is not None else 0.0)

    _write_csv(
        out_dir / "summary_sensitivity.csv",
        ["holding_limit_minutes", "scenario_id", "strategy_id", "metric", "n", "mean", "std"],
        rows,
    )

    charts_dir = out_dir / "charts"
    sens_charts: list[str] = []
    for metric in target_metrics:
        label, is_pct = METRIC_LABELS.get(metric.name, (metric.name, False))
        fig = plot_sensitivity_curve(
            levels,
            curve_data[metric.name],
            metric_label=label,
            as_percent=is_pct,
        )
        sens_charts.append(str(save_figure(fig, charts_dir / f"sensitivity_{metric.name}.png")))

    return {"levels": levels, "rows": len(rows), "charts": sens_charts}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自习室仿真实验独立评估与图表生成")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="结果根目录")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    main_dir = args.results / "main"
    if not (main_dir / "manifest.json").exists():
        print(f"错误：未找到主实验结果库 {main_dir}，请先运行 python train.py", file=sys.stderr)
        return 1

    report: dict[str, object] = {"main": evaluate_main(main_dir, args.results)}
    sens_report = evaluate_sensitivity(args.results / "sensitivity", args.results)
    if sens_report is not None:
        report["sensitivity"] = sens_report

    report_path = args.results / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评估完成！报告已写入：{report_path}")
    print(json.dumps(report["main"]["best_by_scenario"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
