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
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seat_sim.analysis.charts import (
    plot_p3_tuning_heatmap,
    plot_run_timeseries,
    plot_seat_heatmap,
    plot_sensitivity_curve,
    plot_strategy_boxplot,
    plot_strategy_comparison_bar,
    plot_stress_curve,
    save_figure,
)
from seat_sim.analysis.collector import RunData
from seat_sim.analysis.descriptive import DescriptiveSummary, MetricKey, summarize_runs
from seat_sim.analysis.paired import PairedComparison, compare_paired
from seat_sim.analysis.statistics import ExperimentPlan, ExperimentRecord
from seat_sim.config import ExperimentConfig
from seat_sim.experiments._json_codec import PersistenceError, _decode, digest, unpack
from seat_sim.experiments.persistence import ExperimentStore, Manifest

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


def _load_store_fast(
    store_dir: Path,
    *,
    load_data_predicate: Callable[[ExperimentRecord], bool] | None = None,
) -> tuple[ExperimentConfig, ExperimentPlan, tuple[ExperimentRecord, ...], dict[str, RunData]]:
    """快速只读加载 ExperimentStore：校验 config/manifest 与每个 attempt 的文件级 SHA-256，
    仅解码 ExperimentRecord，并按需仅对绘图目标运行解码完整 RunData（避免全量重序列化 JSON）。"""
    cfg = unpack((store_dir / "config.json").read_bytes(), "config", ExperimentConfig)
    manifest = unpack((store_dir / "manifest.json").read_bytes(), "manifest", Manifest)
    records: list[ExperimentRecord] = []
    selected_data: dict[str, RunData] = {}
    attempts_dir = store_dir / "attempts"

    decoder = json.JSONDecoder()
    needle = '"record":'
    for att in manifest.attempts:
        if not att.sha256:
            continue
        raw = (attempts_dir / f"{digest(att.run_id.encode())}.json").read_bytes()
        if len(raw) != att.size or digest(raw) != att.sha256:
            raise PersistenceError(f"Attempt SHA-256 不一致: {att.run_id}")
        rec_dict = None
        if len(raw) > 65536:
            tail = raw[-65536:].decode("utf-8", errors="ignore")
            idx = tail.rfind(needle)
            if idx != -1:
                try:
                    cand, _ = decoder.raw_decode(tail[idx + len(needle):].lstrip())
                    if isinstance(cand, dict) and "identity" in cand and "metrics" in cand:
                        rec_dict = cand
                except json.JSONDecodeError:
                    rec_dict = None
        payload = None
        if rec_dict is None:
            payload = json.loads(raw.decode("utf-8"))["payload"]
            rec_dict = payload["record"]
        rec = _decode(rec_dict, ExperimentRecord)
        records.append(rec)
        if load_data_predicate is not None and load_data_predicate(rec):
            if payload is None:
                payload = json.loads(raw.decode("utf-8"))["payload"]
            if payload.get("data") is not None:
                selected_data[rec.identity.run_id] = _decode(payload["data"], RunData)

    return cfg, manifest.plan, tuple(records), selected_data


def evaluate_main(main_dir: Path, out_dir: Path, *, verify_full: bool = False) -> dict[str, object]:
    """评估主实验并导出描述统计、配对检验与全套图表。"""
    if verify_full:
        store = ExperimentStore.open(main_dir)
        batch = store.load_batch()
        cfg = store.config
        plan = batch.plan
        records = batch.records
        first_seed = cfg.seeds[0]
        selected_data = {
            o.record.identity.run_id: o.data
            for o in batch.outcomes
            if o.record.identity.scenario_id == "S3"
            and o.record.identity.strategy_id in ("P0", "P1", "P3")
            and o.record.identity.seed == first_seed
            and o.data is not None
        }
    else:
        cfg_preview = unpack((main_dir / "config.json").read_bytes(), "config", ExperimentConfig)
        first_seed = cfg_preview.seeds[0]
        cfg, plan, records, selected_data = _load_store_fast(
            main_dir,
            load_data_predicate=lambda r: (
                r.identity.scenario_id == "S3"
                and r.identity.strategy_id in ("P0", "P1", "P3")
                and r.identity.seed == first_seed
            ),
        )
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    desc_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    summaries_by_name: dict[str, tuple[DescriptiveSummary, ...]] = {}
    paired_by_name: dict[str, list[PairedComparison]] = {}

    for metric in cfg.metrics:
        summaries = summarize_runs(
            records,
            metric,
            plan=plan,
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
                records,
                metric,
                baseline="P0",
                candidate=candidate,
                plan=plan,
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
    scene_dims = {(s.scenario_id, s.strategy_id): (s.rows, s.columns) for s in cfg.scenarios}
    for sid in ("P0", "P1", "P3"):
        rec = next(
            (
                r
                for r in records
                if r.identity.scenario_id == "S3"
                and r.identity.strategy_id == sid
                and r.identity.seed == first_seed
                and r.identity.run_id in selected_data
            ),
            None,
        )
        if rec is not None:
            run_data = selected_data[rec.identity.run_id]
            rows, cols = scene_dims[("S3", sid)]
            fig_ts = plot_run_timeseries(
                run_data, title=f"场景 S3 · 策略 {sid} (seed={first_seed}) 座位状态与排队时间序列"
            )
            generated_charts.append(str(save_figure(fig_ts, charts_dir / f"timeseries_S3_{sid}.png")))
            fig_hm = plot_seat_heatmap(
                run_data,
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
        "total_records": len(records),
        "descriptive_rows": len(desc_rows),
        "paired_rows": len(paired_rows),
        "best_by_scenario": best_by_scenario,
        "charts": generated_charts,
        "has_s2_s3_gain": any((c.mean or 0.0) > 0 for c in util_comps),
    }


def evaluate_sensitivity(sens_dir: Path, out_dir: Path, *, verify_full: bool = False) -> dict[str, object] | None:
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
        if verify_full:
            store = ExperimentStore.open(ldir)
            batch = store.load_batch()
            lcfg, lplan, lrecords = store.config, batch.plan, batch.records
        else:
            lcfg, lplan, lrecords, _ = _load_store_fast(ldir)
        for metric in target_metrics:
            sums = summarize_runs(lrecords, metric, plan=lplan, confidence_level=lcfg.confidence_level)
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


def evaluate_p3_tuning(
    tuning_dir: Path,
    out_dir: Path,
    *,
    p1_s3_utilization: float | None = None,
    verify_full: bool = False,
) -> dict[str, object] | None:
    """评估 P3 组合策略二维参数调优（暂离期限 × 预约签到宽限期）并绘制热力图。"""
    if not tuning_dir.exists():
        return None

    import numpy as np

    cell_dirs = [
        p
        for p in tuning_dir.iterdir()
        if p.is_dir() and p.name.startswith("h") and "_g" in p.name and (p / "manifest.json").exists()
    ]
    if not cell_dirs:
        return None

    target_metrics = (
        MetricKey("utilization_rate", "main", "ratio", "V1.2"),
        MetricKey("reserved_idle_rate", "main", "ratio", "V1.2"),
        MetricKey("average_waiting_time", "main", "minutes", "V1.2"),
        MetricKey("student_abandonment_rate", "main", "student_ratio", "V1.2"),
    )
    rows: list[dict[str, object]] = []
    grid_vals: dict[str, dict[tuple[int, int], float]] = {m.name: {} for m in target_metrics}
    h_set: set[int] = set()
    g_set: set[int] = set()

    for cdir in cell_dirs:
        h_part, g_part = cdir.name.split("_g", 1)
        h_val = int(h_part.removeprefix("h"))
        g_val = int(g_part)
        h_set.add(h_val)
        g_set.add(g_val)
        if verify_full:
            store = ExperimentStore.open(cdir)
            batch = store.load_batch()
            ccfg, cplan, crecords = store.config, batch.plan, batch.records
        else:
            ccfg, cplan, crecords, _ = _load_store_fast(cdir)

        row: dict[str, object] = {
            "holding_limit_minutes": h_val,
            "grace_minutes": g_val,
            "n": len(crecords),
        }
        for metric in target_metrics:
            sums = summarize_runs(crecords, metric, plan=cplan, confidence_level=ccfg.confidence_level)
            mean_v = sums[0].mean if sums and sums[0].mean is not None else 0.0
            std_v = sums[0].std if sums and sums[0].std is not None else 0.0
            row[f"{metric.name}_mean"] = round(mean_v, 6)
            row[f"{metric.name}_std"] = round(std_v, 6)
            grid_vals[metric.name][(h_val, g_val)] = mean_v
        rows.append(row)

    rows.sort(key=lambda r: (int(r["holding_limit_minutes"]), int(r["grace_minutes"])))
    _write_csv(
        out_dir / "summary_p3_tuning.csv",
        [
            "holding_limit_minutes",
            "grace_minutes",
            "n",
            "utilization_rate_mean",
            "utilization_rate_std",
            "reserved_idle_rate_mean",
            "reserved_idle_rate_std",
            "average_waiting_time_mean",
            "average_waiting_time_std",
            "student_abandonment_rate_mean",
            "student_abandonment_rate_std",
        ],
        rows,
    )

    h_levels = sorted(h_set)
    g_levels = sorted(g_set)
    charts_dir = out_dir / "charts"
    charts: list[str] = []
    for metric_name, is_pct, label in (
        ("utilization_rate", True, "实际座位利用率"),
        ("student_abandonment_rate", True, "学生放弃率"),
    ):
        mat = np.zeros((len(h_levels), len(g_levels)), dtype=float)
        for ri, hv in enumerate(h_levels):
            for ci, gv in enumerate(g_levels):
                mat[ri, ci] = grid_vals[metric_name].get((hv, gv), 0.0)
        fig = plot_p3_tuning_heatmap(
            h_levels,
            g_levels,
            mat,
            metric_label=label,
            as_percent=is_pct,
            baseline_value=p1_s3_utilization if metric_name == "utilization_rate" else None,
            baseline_label="P1(20min) S3 均值",
        )
        charts.append(str(save_figure(fig, charts_dir / f"p3_tuning_{metric_name}.png")))

    best_cell = max(rows, key=lambda r: float(r["utilization_rate_mean"]))
    return {
        "holding_levels": h_levels,
        "grace_levels": g_levels,
        "cells": len(rows),
        "best_cell": {
            "holding_limit_minutes": best_cell["holding_limit_minutes"],
            "grace_minutes": best_cell["grace_minutes"],
            "utilization_rate": best_cell["utilization_rate_mean"],
            "student_abandonment_rate": best_cell["student_abandonment_rate_mean"],
        },
        "charts": charts,
    }


def evaluate_stress(stress_dir: Path, out_dir: Path, *, verify_full: bool = False) -> dict[str, object] | None:
    """评估极端到达率压力测试（0.5x~2.5x）并绘制 P0/P1/P3 抗压拐点曲线。"""
    if not stress_dir.exists():
        return None

    level_dirs = sorted(
        (p for p in stress_dir.iterdir() if p.is_dir() and p.name.startswith("load_") and (p / "manifest.json").exists()),
        key=lambda p: float(p.name.removeprefix("load_").removesuffix("x").replace("_", ".")),
    )
    if not level_dirs:
        return None

    target_metrics = (
        MetricKey("utilization_rate", "main", "ratio", "V1.2"),
        MetricKey("average_waiting_time", "main", "minutes", "V1.2"),
        MetricKey("student_abandonment_rate", "main", "student_ratio", "V1.2"),
    )
    multipliers: list[float] = []
    rows: list[dict[str, object]] = []
    curve_data: dict[str, dict[str, tuple[list[float], list[float]]]] = {m.name: {} for m in target_metrics}

    for ldir in level_dirs:
        mult = float(ldir.name.removeprefix("load_").removesuffix("x").replace("_", "."))
        multipliers.append(mult)
        if verify_full:
            store = ExperimentStore.open(ldir)
            batch = store.load_batch()
            lcfg, lplan, lrecords = store.config, batch.plan, batch.records
        else:
            lcfg, lplan, lrecords, _ = _load_store_fast(ldir)
        for metric in target_metrics:
            sums = summarize_runs(lrecords, metric, plan=lplan, confidence_level=lcfg.confidence_level)
            for s in sums:
                mean_v = s.mean if s.mean is not None else 0.0
                std_v = s.std if s.std is not None else 0.0
                rows.append({
                    "load_multiplier": mult,
                    "scenario_id": s.group.scenario_id,
                    "strategy_id": s.group.strategy_id,
                    "metric": metric.name,
                    "n": s.n,
                    "mean": round(mean_v, 6),
                    "std": round(std_v, 6),
                })
                means, stds = curve_data[metric.name].setdefault(s.group.strategy_id, ([], []))
                means.append(mean_v)
                stds.append(std_v)

    _write_csv(
        out_dir / "summary_stress.csv",
        ["load_multiplier", "scenario_id", "strategy_id", "metric", "n", "mean", "std"],
        rows,
    )

    charts_dir = out_dir / "charts"
    charts: list[str] = []
    for metric in target_metrics:
        label, is_pct = METRIC_LABELS.get(metric.name, (metric.name, False))
        fig = plot_stress_curve(
            multipliers,
            curve_data[metric.name],
            metric_label=label,
            as_percent=is_pct,
        )
        charts.append(str(save_figure(fig, charts_dir / f"stress_{metric.name}.png")))

    return {"multipliers": multipliers, "rows": len(rows), "charts": charts}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自习室仿真实验独立评估与图表生成")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="结果根目录")
    parser.add_argument("--verify-full", action="store_true", help="启用全量 RunOutcome 重算校验（较慢）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    main_dir = args.results / "main"
    if not (main_dir / "manifest.json").exists():
        print(f"错误：未找到主实验结果库 {main_dir}，请先运行 python train.py", file=sys.stderr)
        return 1

    report: dict[str, object] = {"main": evaluate_main(main_dir, args.results, verify_full=args.verify_full)}
    sens_report = evaluate_sensitivity(args.results / "sensitivity", args.results, verify_full=args.verify_full)
    if sens_report is not None:
        report["sensitivity"] = sens_report

    # 读取 S3 下 P1 主实验实际利用率作为 P3 调优热力图参考线
    p1_s3_util: float | None = None
    desc_path = args.results / "summary_descriptive.csv"
    if desc_path.exists():
        with desc_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["scenario_id"] == "S3" and row["strategy_id"] == "P1" and row["metric"] == "utilization_rate":
                    p1_s3_util = float(row["mean"])
                    break

    p3_report = evaluate_p3_tuning(
        args.results / "p3_tuning",
        args.results,
        p1_s3_utilization=p1_s3_util,
        verify_full=args.verify_full,
    )
    if p3_report is not None:
        report["p3_tuning"] = p3_report

    stress_report = evaluate_stress(args.results / "stress", args.results, verify_full=args.verify_full)
    if stress_report is not None:
        report["stress"] = stress_report

    report_path = args.results / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评估完成！报告已写入：{report_path}")
    print(json.dumps(report["main"]["best_by_scenario"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
