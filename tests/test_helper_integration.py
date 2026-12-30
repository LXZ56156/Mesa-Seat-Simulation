"""新增上层模块（配置、敏感性、图表、CLI、UI校验与12类异常边界输入）的独立测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as ui_app
import evaluate as eval_cli
import train as train_cli
from seat_sim.analysis.charts import (
    plot_run_timeseries,
    plot_seat_heatmap,
    plot_sensitivity_curve,
    plot_strategy_boxplot,
    plot_strategy_comparison_bar,
    save_figure,
)
from seat_sim.config import load_config
from seat_sim.experiments.runner import run_batch
from seat_sim.experiments.sensitivity import build_sensitivity_config, run_holding_sensitivity


def test_main_experiment_config_valid_240_slots():
    cfg = load_config(ROOT / "configs" / "main_experiment.json")
    assert len(cfg.scenarios) == 12
    assert len(cfg.seeds) == 20
    assert len(cfg.scenarios) * len(cfg.seeds) == 240
    assert {s.scenario_id for s in cfg.scenarios} == {"S1", "S2", "S3"}
    assert {s.strategy_id for s in cfg.scenarios} == {"P0", "P1", "P2", "P3"}


# ===================== ≥10 类异常与边界输入测试 =====================

@pytest.mark.parametrize(
    "case_name,overrides,expected_keyword",
    [
        ("01_负数行数", {"rows": -3}, "行数"),
        ("02_零列数", {"columns": 0}, "列数"),
        ("03_过大行数超限", {"rows": 50}, "行数"),
        ("04_主窗口T过小", {"T": 5}, "主观察窗口"),
        ("05_清场上限L为负", {"L": -10}, "清场保护上限"),
        ("06_负随机种子", {"seed": -1}, "随机种子"),
        ("07_策略集合为空", {"strategies": []}, "至少选择"),
        ("08_暂离期限为负", {"holding_limit": -5}, "暂离保留期限"),
        ("09_预约锁座超过总容量", {"rows": 4, "columns": 5, "max_locks": 25}, "最大预约锁座数"),
        ("10_暂离概率大于1", {"absence_prob": 1.2}, "暂离概率"),
        ("11_爽约与迟到概率之和超1", {"no_show_prob": 0.7, "delay_prob": 0.5}, "之和不能超过"),
        ("12_签到宽限期为负", {"grace_minutes": -2}, "宽限期"),
    ],
)
def test_ui_exception_and_boundary_inputs(case_name, overrides, expected_keyword):
    params = dict(
        rows=6,
        columns=10,
        T=180,
        L=120,
        seed=1001,
        strategies=["P0", "P1"],
        holding_limit=20,
        max_locks=30,
        grace_minutes=10,
        absence_prob=0.015,
        reserve_prob=0.35,
        no_show_prob=0.15,
        delay_prob=0.15,
    )
    params.update(overrides)
    errors = ui_app.validate_ui_inputs(**params)
    assert errors, f"{case_name} 应触发校验错误"
    assert any(expected_keyword in msg for msg in errors), f"{case_name} 报错信息不匹配: {errors}"


def test_sensitivity_config_validation():
    base = load_config(ROOT / "configs" / "main_experiment.json")
    with pytest.raises(ValueError, match="仅适用于 P1 或 P3"):
        build_sensitivity_config(base, strategy_id="P0", holding_limit_minutes=10)
    with pytest.raises(ValueError, match="非负整数"):
        build_sensitivity_config(base, strategy_id="P1", holding_limit_minutes=-1)


def test_end_to_end_mini_pipeline_and_charts(tmp_path: Path):
    """小规模真实链路：UI 构造 -> run_batch -> 图表渲染 -> train/evaluate CLI。"""
    cfg = ui_app.build_ui_experiment_config(
        scenario_preset="S2",
        strategies=["P0", "P1", "P3"],
        rows=3,
        columns=4,
        T=30,
        L=20,
        seeds=(101, 102),
        holding_limit=10,
        max_locks=6,
        grace_minutes=5,
        absence_prob=0.02,
        reserve_prob=0.35,
        no_show_prob=0.15,
        delay_prob=0.15,
    )
    batch = run_batch(cfg)
    assert len(batch.outcomes) == 6
    assert all(o.data is not None for o in batch.outcomes)

    first_data = batch.outcomes[0].data
    assert first_data is not None
    ts_png = save_figure(plot_run_timeseries(first_data), tmp_path / "ts.png")
    hm_png = save_figure(plot_seat_heatmap(first_data, rows=3, columns=4), tmp_path / "hm.png")
    assert ts_png.exists() and ts_png.stat().st_size > 1000
    assert hm_png.exists() and hm_png.stat().st_size > 1000

    sens_res = run_holding_sensitivity(
        cfg,
        tmp_path / "sens",
        holding_limits=(0, 15),
        scenario_ids=("S2",),
        strategy_id="P1",
        persist=True,
    )
    assert len(sens_res) == 2
    metric = cfg.metrics[0]
    summaries = sens_res[0].summaries[metric]
    box_png = save_figure(plot_strategy_boxplot(summaries, scenario_id="S2", metric_label="利用率", as_percent=True), tmp_path / "box.png")
    bar_png = save_figure(plot_strategy_comparison_bar(summaries, metric_label="利用率", as_percent=True), tmp_path / "bar.png")
    curve_png = save_figure(
        plot_sensitivity_curve([0, 15], {"S2": ([0.5, 0.45], [0.02, 0.03])}, metric_label="利用率", as_percent=True),
        tmp_path / "curve.png",
    )
    for p in (box_png, bar_png, curve_png):
        assert p.exists() and p.stat().st_size > 1000


def test_cli_train_and_evaluate_on_temp_config(tmp_path: Path):
    """验证 train.py 与 evaluate.py 对迷你配置可完整跑通并产出报告。"""
    base_data = json.loads((ROOT / "configs" / "main_experiment.json").read_text(encoding="utf-8"))
    base_data["experiment_id"] = "exp-cli-smoke"
    base_data["seeds"] = [2001, 2002]
    mini_scenarios = []
    for s in base_data["scenarios"]:
        if s["scenario_id"] == "S2":
            s_copy = dict(s)
            s_copy["rows"] = 3
            s_copy["columns"] = 4
            s_copy["T"] = 30
            s_copy["L"] = 20
            s_copy["demand"] = {
                "periods": [{"start": 0, "end": 30, "counts": [[0, 40], [1, 45], [2, 15]]}],
                "study_duration": [[15, 5], [25, 5]],
                "patience_minutes": [[10, 5], [15, 5]],
            }
            if s_copy["reservation"] is not None:
                s_copy["reservation"] = {"max_locks": 6, "grace_minutes": 5}
            mini_scenarios.append(s_copy)
    base_data["scenarios"] = mini_scenarios

    cfg_path = tmp_path / "mini.json"
    cfg_path.write_text(json.dumps(base_data, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "results"

    assert train_cli.main(["--config", str(cfg_path), "--out", str(out_dir), "--mode", "main"]) == 0
    assert eval_cli.main(["--results", str(out_dir)]) == 0
    assert (out_dir / "summary_descriptive.csv").exists()
    assert (out_dir / "summary_paired.csv").exists()
    assert (out_dir / "evaluation_report.json").exists()


def test_snapshot_playback_and_p3_tuning_helpers(tmp_path: Path):
    """验证分钟级座位四态快照绘图、P3 二维参数调优配置与热力图、历史快速回放接口。"""
    import numpy as np
    from seat_sim.analysis.charts import plot_p3_tuning_heatmap, plot_seat_snapshot
    from seat_sim.experiments.sensitivity import build_p3_tuning_config, run_p3_2d_tuning

    cfg = ui_app.build_ui_experiment_config(
        scenario_preset="S3",
        strategies=["P0", "P3"],
        rows=3,
        columns=4,
        T=20,
        L=40,
        seeds=(301,),
        holding_limit=15,
        max_locks=6,
        grace_minutes=5,
        absence_prob=0.02,
        reserve_prob=0.35,
        no_show_prob=0.15,
        delay_prob=0.15,
    )
    batch = run_batch(cfg)
    data = batch.outcomes[0].data
    assert data is not None
    snap_png = save_figure(plot_seat_snapshot(data, rows=3, columns=4, minute=10), tmp_path / "snap.png")
    assert snap_png.exists() and snap_png.stat().st_size > 1000

    p3_cfg = build_p3_tuning_config(cfg, scenario_id="S3", holding_limit_minutes=10, grace_minutes=0, max_seeds=1)
    assert p3_cfg.scenarios[0].holding_limit_minutes == 10
    assert p3_cfg.scenarios[0].reservation is not None
    assert p3_cfg.scenarios[0].reservation.grace_minutes == 0

    cells = run_p3_2d_tuning(
        cfg,
        tmp_path / "p3_tuning",
        holding_limits=(10,),
        grace_minutes_list=(0, 5),
        scenario_id="S3",
        max_seeds=1,
        persist=True,
    )
    assert len(cells) == 2
    hm_png = save_figure(
        plot_p3_tuning_heatmap([10], [0, 5], np.array([[0.65, 0.62]]), metric_label="实际座位利用率", as_percent=True),
        tmp_path / "p3_hm.png",
    )
    assert hm_png.exists() and hm_png.stat().st_size > 1000

    # 验证历史快速恢复接口
    h_cfg, h_recs = ui_app._fast_load_history_records(cells[0].store_dir)
    assert len(h_recs) == 1
    assert h_cfg.scenarios[0].holding_limit_minutes == 10
    reloaded_data = ui_app._fast_load_single_run_data(cells[0].store_dir, h_recs[0].identity.run_id)
    assert reloaded_data is not None and len(reloaded_data.intervals) > 0


def test_parallel_batch_equivalence_and_stress_test(tmp_path: Path):
    """验证多进程并行 run_batch/save_batch 与串行结果完全一致，并验证压力测试模块。"""
    from seat_sim.analysis.charts import plot_stress_curve
    from seat_sim.experiments.persistence import ExperimentStore
    from seat_sim.experiments.sensitivity import build_stress_config, run_stress_test

    cfg = ui_app.build_ui_experiment_config(
        scenario_preset="S2",
        strategies=["P0", "P1", "P3"],
        rows=3,
        columns=4,
        T=25,
        L=40,
        seeds=(401, 402, 403, 404),
        holding_limit=15,
        max_locks=6,
        grace_minutes=5,
        absence_prob=0.02,
        reserve_prob=0.35,
        no_show_prob=0.15,
        delay_prob=0.15,
    )
    seq_batch = run_batch(cfg, workers=1)
    par_batch = run_batch(cfg, workers=2)
    assert len(seq_batch.outcomes) == len(par_batch.outcomes) == 12
    for o_seq, o_par in zip(seq_batch.outcomes, par_batch.outcomes, strict=True):
        assert o_seq.record.identity.scenario_id == o_par.record.identity.scenario_id
        assert o_seq.record.identity.strategy_id == o_par.record.identity.strategy_id
        assert o_seq.record.identity.seed == o_par.record.identity.seed
        assert o_seq.demand_digest == o_par.demand_digest
        assert o_seq.record.metrics is not None and o_par.record.metrics is not None
        assert o_seq.record.metrics.main == o_par.record.metrics.main

    # 验证多进程并行 save_batch 后 ExperimentStore.open() 全量校验通过
    store = ExperimentStore.create(tmp_path / "par_store", cfg)
    manifest = store.save_batch(par_batch, expected_revision=0, workers=2)
    assert manifest.revision == 1
    reopened = ExperimentStore.open(tmp_path / "par_store", expected_config=cfg)
    assert len(reopened.load_batch().outcomes) == 12

    # 验证压力测试构建、执行与绘图
    s_cfg = build_stress_config(cfg, base_scenario_id="S2", strategies=("P0", "P1"), load_multiplier=1.5, max_seeds=2)
    assert len(s_cfg.scenarios) == 2
    stress_res = run_stress_test(
        cfg,
        tmp_path / "stress",
        multipliers=(0.5, 1.5),
        base_scenario_id="S2",
        strategies=("P0", "P1"),
        max_seeds=2,
        persist=True,
        workers=2,
    )
    assert len(stress_res) == 2
    fig = plot_stress_curve(
        [0.5, 1.5],
        {"P0": ([0.3, 0.55], [0.01, 0.02]), "P1": ([0.3, 0.65], [0.01, 0.02])},
        metric_label="实际座位利用率",
        as_percent=True,
    )
    png = save_figure(fig, tmp_path / "stress.png")
    assert png.exists() and png.stat().st_size > 1000


def test_streamlit_ui_end_to_end_interactions() -> None:
    """端到端模拟真实点击 Streamlit 界面：提交仿真、切热力图/滑块、触发全部 5 类异常自检。"""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # 关闭本地写入，点击“开始仿真并对比”验证 _metric_val / _render_phase_cards / 图表与时间轴无报错
    at.sidebar.checkbox[0].set_value(False)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 10

    # 切换热力图模式并拖动分钟级回放滑块
    at.radio[0].set_value("idle").run()
    assert not at.exception
    sliders = [s for s in at.slider if s.key == "live_playback_slider"]
    assert sliders
    sliders[0].set_value(90).run()
    assert not at.exception

    # 一键触发侧边栏全部 5 类异常输入自检按钮
    demo_btns = [b for b in at.sidebar.button if b.key and b.key.startswith("demo_err_")]
    assert len(demo_btns) == 5
    for btn in demo_btns:
        btn.click().run()
        assert not at.exception
        assert len(at.error) >= 1
