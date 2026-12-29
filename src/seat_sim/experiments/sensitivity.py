"""暂离保留期限（holding_limit_minutes）参数敏感性实验构建与执行模块。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import floor
from pathlib import Path

from ..analysis.descriptive import DescriptiveSummary, MetricKey, summarize_runs
from ..config import DemandSpec, ExperimentConfig, Period, ScenarioConfig, validate_config
from .persistence import ExperimentStore
from .runner import BatchResult, run_batch

DEFAULT_HOLDING_LIMITS: tuple[int, ...] = (0, 10, 20, 30, 45, 60)


@dataclass(frozen=True, slots=True)
class SensitivityLevelResult:
    """单个暂离保留期限水平下的实验结果。"""

    holding_limit_minutes: int
    store_dir: Path
    batch: BatchResult
    summaries: dict[MetricKey, tuple[DescriptiveSummary, ...]]


def build_sensitivity_config(
    base_config: ExperimentConfig,
    *,
    scenario_ids: tuple[str, ...] = ("S2", "S3"),
    strategy_id: str = "P1",
    holding_limit_minutes: int = 20,
    experiment_prefix: str = "exp-sensitivity-holding",
) -> ExperimentConfig:
    """从主实验配置中抽取指定场景与策略，构造单水平暂离期限敏感性配置。"""
    if strategy_id not in ("P1", "P3"):
        raise ValueError("暂离保留期限敏感性实验仅适用于 P1 或 P3 策略")
    if type(holding_limit_minutes) is not int or holding_limit_minutes < 0:
        raise ValueError("holding_limit_minutes 必须为非负整数")

    target_ids = set(scenario_ids)
    selected: list[ScenarioConfig] = []
    for scene in base_config.scenarios:
        if scene.scenario_id in target_ids and scene.strategy_id == strategy_id:
            selected.append(replace(scene, holding_limit_minutes=holding_limit_minutes))

    if not selected:
        raise ValueError(f"在基础配置中未找到场景 {scenario_ids} 与策略 {strategy_id} 的组合")

    return validate_config(
        ExperimentConfig(
            experiment_id=f"{experiment_prefix}-h{holding_limit_minutes}",
            comparison_id=f"cmp-holding-h{holding_limit_minutes}",
            purpose="sensitivity",
            scenarios=tuple(selected),
            seeds=base_config.seeds,
            metrics=base_config.metrics,
            confidence_level=base_config.confidence_level,
        )
    )


def run_holding_sensitivity(
    base_config: ExperimentConfig,
    output_root: str | Path,
    *,
    holding_limits: tuple[int, ...] = DEFAULT_HOLDING_LIMITS,
    scenario_ids: tuple[str, ...] = ("S2", "S3"),
    strategy_id: str = "P1",
    persist: bool = True,
    workers: int = 1,
) -> tuple[SensitivityLevelResult, ...]:
    """依次运行不同暂离保留期限水平的敏感性实验，并可选持久化到本地实验库。"""
    root = Path(output_root)
    results: list[SensitivityLevelResult] = []
    for limit in holding_limits:
        cfg = build_sensitivity_config(
            base_config,
            scenario_ids=scenario_ids,
            strategy_id=strategy_id,
            holding_limit_minutes=limit,
        )
        level_dir = root / f"holding_{limit}m"
        if persist:
            if (level_dir / "manifest.json").exists():
                store = ExperimentStore.open(level_dir, expected_config=cfg)
                store.resume()
                batch = store.load_batch()
            else:
                store = ExperimentStore.create(level_dir, cfg)
                batch = run_batch(cfg, workers=workers)
                store.save_batch(batch, expected_revision=0, workers=workers)
        else:
            batch = run_batch(cfg, workers=workers)

        summaries = {
            metric: summarize_runs(
                batch.records,
                metric,
                plan=batch.plan,
                confidence_level=cfg.confidence_level,
            )
            for metric in cfg.metrics
        }
        results.append(
            SensitivityLevelResult(
                holding_limit_minutes=limit,
                store_dir=level_dir,
                batch=batch,
                summaries=summaries,
            )
        )
    return tuple(results)


DEFAULT_P3_HOLDING_GRID: tuple[int, ...] = (10, 15, 20, 30)
DEFAULT_P3_GRACE_GRID: tuple[int, ...] = (0, 5, 10, 15)


@dataclass(frozen=True, slots=True)
class P3TuningCellResult:
    """P3 二维参数网格单格结果（暂离期限 × 预约签到宽限期）。"""

    holding_limit_minutes: int
    grace_minutes: int
    store_dir: Path
    batch: BatchResult
    summaries: dict[MetricKey, tuple[DescriptiveSummary, ...]]


def build_p3_tuning_config(
    base_config: ExperimentConfig,
    *,
    scenario_id: str = "S3",
    holding_limit_minutes: int = 20,
    grace_minutes: int = 10,
    max_seeds: int = 10,
) -> ExperimentConfig:
    """构造单格 P3 二维参数调优配置。"""
    scene = next(
        (s for s in base_config.scenarios if s.scenario_id == scenario_id and s.strategy_id == "P3"),
        None,
    )
    if scene is None or scene.reservation is None:
        raise ValueError(f"在基础配置中未找到场景 {scenario_id} 的 P3 策略配置")

    updated_scene = replace(
        scene,
        holding_limit_minutes=holding_limit_minutes,
        reservation=replace(scene.reservation, grace_minutes=grace_minutes),
    )
    seeds = base_config.seeds[:max_seeds] if max_seeds > 0 else base_config.seeds
    return validate_config(
        ExperimentConfig(
            experiment_id=f"exp-p3-tuning-{scenario_id}-h{holding_limit_minutes}-g{grace_minutes}",
            comparison_id=f"cmp-p3-tuning-h{holding_limit_minutes}-g{grace_minutes}",
            purpose="sensitivity",
            scenarios=(updated_scene,),
            seeds=seeds,
            metrics=base_config.metrics,
            confidence_level=base_config.confidence_level,
        )
    )


def run_p3_2d_tuning(
    base_config: ExperimentConfig,
    output_root: str | Path,
    *,
    holding_limits: tuple[int, ...] = DEFAULT_P3_HOLDING_GRID,
    grace_minutes_list: tuple[int, ...] = DEFAULT_P3_GRACE_GRID,
    scenario_id: str = "S3",
    max_seeds: int = 10,
    persist: bool = True,
    workers: int = 1,
) -> tuple[P3TuningCellResult, ...]:
    """执行 P3 策略（暂离保留期限 × 预约签到宽限期）二维网格调优实验。"""
    root = Path(output_root)
    results: list[P3TuningCellResult] = []
    for h_limit in holding_limits:
        for grace in grace_minutes_list:
            cfg = build_p3_tuning_config(
                base_config,
                scenario_id=scenario_id,
                holding_limit_minutes=h_limit,
                grace_minutes=grace,
                max_seeds=max_seeds,
            )
            cell_dir = root / f"h{h_limit}_g{grace}"
            if persist:
                if (cell_dir / "manifest.json").exists():
                    store = ExperimentStore.open(cell_dir, expected_config=cfg)
                    store.resume()
                    batch = store.load_batch()
                else:
                    store = ExperimentStore.create(cell_dir, cfg)
                    batch = run_batch(cfg, workers=workers)
                    store.save_batch(batch, expected_revision=0, workers=workers)
            else:
                batch = run_batch(cfg, workers=workers)

            summaries = {
                metric: summarize_runs(
                    batch.records,
                    metric,
                    plan=batch.plan,
                    confidence_level=cfg.confidence_level,
                )
                for metric in cfg.metrics
            }
            results.append(
                P3TuningCellResult(
                    holding_limit_minutes=h_limit,
                    grace_minutes=grace,
                    store_dir=cell_dir,
                    batch=batch,
                    summaries=summaries,
                )
            )
    return tuple(results)


DEFAULT_STRESS_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5)


@dataclass(frozen=True, slots=True)
class StressLevelResult:
    """单个到达率负荷倍率下的压力测试结果。"""

    load_multiplier: float
    store_dir: Path
    batch: BatchResult
    summaries: dict[MetricKey, tuple[DescriptiveSummary, ...]]


def _scale_arrival_counts(counts: tuple[tuple[int, int], ...], multiplier: float) -> tuple[tuple[int, int], ...]:
    """按精确线性插值缩放离散到达人数分布，保持期望到达率严格等于 multiplier × 原期望。"""
    if multiplier <= 0:
        raise ValueError("load_multiplier 必须为正数")
    if abs(multiplier - 1.0) < 1e-9:
        return counts
    scaled: dict[int, int] = {}
    for k, w in counts:
        if k == 0:
            scaled[0] = scaled.get(0, 0) + w * 10
        else:
            val = k * multiplier
            lo = floor(val)
            frac = val - lo
            w_hi = round(frac * 10)
            w_lo = 10 - w_hi
            if w_lo > 0:
                scaled[lo] = scaled.get(lo, 0) + w * w_lo
            if w_hi > 0:
                scaled[lo + 1] = scaled.get(lo + 1, 0) + w * w_hi
    return tuple((k, v) for k, v in sorted(scaled.items()) if v > 0)


def build_stress_config(
    base_config: ExperimentConfig,
    *,
    base_scenario_id: str = "S2",
    strategies: tuple[str, ...] = ("P0", "P1", "P3"),
    load_multiplier: float = 1.5,
    max_seeds: int = 10,
) -> ExperimentConfig:
    """构造单档极端到达率压力测试配置（以 S2 为基准按倍率缩放到达流）。"""
    if load_multiplier <= 0:
        raise ValueError("load_multiplier 必须为正数")
    tag = str(load_multiplier).replace(".", "_")
    selected: list[ScenarioConfig] = []
    for sid in strategies:
        scene = next(
            (s for s in base_config.scenarios if s.scenario_id == base_scenario_id and s.strategy_id == sid),
            None,
        )
        if scene is None:
            raise ValueError(f"未找到基准场景 {base_scenario_id} 策略 {sid}")
        new_periods = tuple(
            Period(start=p.start, end=p.end, counts=_scale_arrival_counts(p.counts, load_multiplier))
            for p in scene.demand.periods
        )
        new_demand = DemandSpec(
            periods=new_periods,
            study_duration=scene.demand.study_duration,
            patience_minutes=scene.demand.patience_minutes,
        )
        selected.append(
            replace(
                scene,
                scenario_id=f"STRESS_{tag}x",
                demand=new_demand,
                L=max(scene.L, 480),
                source=f"压力测试({base_scenario_id} 到达率 ×{load_multiplier:.1f})",
            )
        )

    seeds = base_config.seeds[:max_seeds] if max_seeds > 0 else base_config.seeds
    return validate_config(
        ExperimentConfig(
            experiment_id=f"exp-stress-load-{tag}x",
            comparison_id=f"cmp-stress-load-{tag}x",
            purpose="sensitivity",
            scenarios=tuple(selected),
            seeds=seeds,
            metrics=base_config.metrics,
            confidence_level=base_config.confidence_level,
        )
    )


def run_stress_test(
    base_config: ExperimentConfig,
    output_root: str | Path,
    *,
    multipliers: tuple[float, ...] = DEFAULT_STRESS_MULTIPLIERS,
    base_scenario_id: str = "S2",
    strategies: tuple[str, ...] = ("P0", "P1", "P3"),
    max_seeds: int = 10,
    persist: bool = True,
    workers: int = 1,
) -> tuple[StressLevelResult, ...]:
    """执行到达率压力测试（0.5x~2.5x），量化 P0/P1/P3 的抗压上限与拥堵崩溃拐点。"""
    root = Path(output_root)
    results: list[StressLevelResult] = []
    for mult in multipliers:
        cfg = build_stress_config(
            base_config,
            base_scenario_id=base_scenario_id,
            strategies=strategies,
            load_multiplier=mult,
            max_seeds=max_seeds,
        )
        tag = str(mult).replace(".", "_")
        level_dir = root / f"load_{tag}x"
        if persist:
            if (level_dir / "manifest.json").exists():
                store = ExperimentStore.open(level_dir, expected_config=cfg)
                store.resume()
                batch = store.load_batch()
            else:
                store = ExperimentStore.create(level_dir, cfg)
                batch = run_batch(cfg, workers=workers)
                store.save_batch(batch, expected_revision=0, workers=workers)
        else:
            batch = run_batch(cfg, workers=workers)

        summaries = {
            metric: summarize_runs(
                batch.records,
                metric,
                plan=batch.plan,
                confidence_level=cfg.confidence_level,
            )
            for metric in cfg.metrics
        }
        results.append(
            StressLevelResult(
                load_multiplier=mult,
                store_dir=level_dir,
                batch=batch,
                summaries=summaries,
            )
        )
    return tuple(results)
