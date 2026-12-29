"""暂离保留期限（holding_limit_minutes）参数敏感性实验构建与执行模块。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ..analysis.descriptive import DescriptiveSummary, MetricKey, summarize_runs
from ..config import ExperimentConfig, ScenarioConfig, validate_config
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
                batch = run_batch(cfg)
                store.save_batch(batch, expected_revision=0)
        else:
            batch = run_batch(cfg)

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
                    batch = run_batch(cfg)
                    store.save_batch(batch, expected_revision=0)
            else:
                batch = run_batch(cfg)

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
