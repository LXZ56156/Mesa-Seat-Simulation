"""串行多策略实验运行器。运行选择和统计口径沿用已验收的分析模块。"""

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns
from types import MappingProxyType
from uuid import uuid4

from ..analysis.collector import RunData, SimulationDataCollector
from ..analysis.descriptive import DescriptiveSummary, MetricKey, summarize_runs
from ..analysis.metrics import compute_metrics
from ..analysis.statistics import (
    ConfigurationApproval, ExecutionDiagnostic, ExpectedSlot, ExperimentPlan, ExperimentRecord, PairKey,
    RunIdentity, resolve_experiment,
)
from ..config import ExperimentConfig, ScenarioConfig, fingerprint, validate_config
from ..simulation.model import Arrival, StudyRoomModel
from ..simulation.reservation import ReservationIntent
from .scenarios import generate_intents, demand_digest, generate_demand, make_departure_policy
from .timing import DispatchTimer


@dataclass(frozen=True, slots=True)
class RunOutcome:
    record: ExperimentRecord
    data: RunData | None
    arrivals: tuple[Arrival, ...] | None
    demand_digest: str | None
    random_seeds: tuple[tuple[str, int], ...]
    diagnostics: tuple[ExecutionDiagnostic, ...]
    reservation_intents: tuple[ReservationIntent, ...] | None = None

    @property
    def willing_count(self):
        if self.reservation_intents is None:
            return None
        return sum(i.willing for i in self.reservation_intents)

    @property
    def willingness_rate(self):
        return self.willing_count / len(self.reservation_intents) if self.reservation_intents else None


def _slot_id(pair: PairKey, strategy_id: str) -> str:
    return fingerprint([asdict(pair), strategy_id])


def build_plan(config: ExperimentConfig) -> ExperimentPlan:
    """先登记全部预期槽位，首跑编号由执行层在调度前统一分配。"""
    config = validate_config(config)
    slots = []
    for scenario in config.scenarios:
        cid = scenario.config_id
        for seed in config.seeds:
            pair = PairKey(config.experiment_id, config.comparison_id, scenario.scenario_id,
                           seed, scenario.demand_id(seed))
            slots.append(ExpectedSlot(_slot_id(pair, scenario.strategy_id), pair,
                                      config.purpose, scenario.strategy_id, cid))
    # ExperimentConfig 已逐字段核对同场景的共同条件。仅授权启用的差异字段。
    approvals = ()
    if len({s.scenario_id for s in config.scenarios}) < len(config.scenarios):
        fields = ("strategy_id", "holding_limit_minutes")
        if any(s.reservation for s in config.scenarios):
            fields += ("reservation",)
        approvals = (ConfigurationApproval(config.experiment_id, config.comparison_id, fields),)
    plan = ExperimentPlan(tuple(slots), approvals)
    resolve_experiment(plan, ())
    return plan


def _check_slot(scenario: ScenarioConfig, slot: ExpectedSlot) -> None:
    pair = slot.pair_key
    if (scenario.scenario_id != pair.scenario_id or scenario.strategy_id != slot.strategy_id
            or scenario.config_id != slot.config_id or scenario.demand_id(pair.seed) != pair.demand_id
            or slot.slot_id != _slot_id(pair, slot.strategy_id)):
        raise ValueError("场景、配置或需求与计划槽位不匹配")


def run_one(scenario: ScenarioConfig, slot: ExpectedSlot, *, run_id: str | None = None,
            clock_ns: Callable[[], int] = perf_counter_ns,
            _replay: RunOutcome | None = None) -> RunOutcome:
    """独立运行一次。调用方可预先指定物理编号，默认分配新的 UUID。"""
    _check_slot(scenario, slot)
    pair = slot.pair_key
    rid = str(uuid4()) if run_id is None else run_id
    identity = RunIdentity(rid, pair.experiment_id, pair.comparison_id, slot.purpose,
                           pair.scenario_id, slot.strategy_id, pair.seed, pair.demand_id,
                           slot.config_id, strategy_version=scenario.strategy_version,
                           behavior_version=scenario.effective_behavior_version)
    return _execute(scenario, slot.slot_id, identity, clock_ns, _replay)


def _execute(scenario: ScenarioConfig, slot_id: str, identity: RunIdentity,
             clock_ns: Callable[[], int], replay: RunOutcome | None = None) -> RunOutcome:
    arrivals = intents = None
    digest = None
    seeds = ()
    data = metrics = None
    errors = []
    stage = "setup"

    def demand(rng):
        nonlocal arrivals, digest, stage, intents
        stage = "demand"
        if replay is not None:
            if replay.record.identity.pair_key != identity.pair_key or replay.arrivals is None:
                raise ValueError("重放需求身份不匹配")
            arrivals = replay.arrivals
            intents = replay.reservation_intents
        else:
            arrivals = generate_demand(scenario.demand, rng)
            if scenario.reservation_demand is not None:
                intents = generate_intents(scenario.reservation_demand, arrivals, scenario.scenario_id,
                                           identity.seed, scenario.generator_version)
        digest = demand_digest(arrivals, intents)
        if replay is not None and digest != replay.demand_digest:
            raise ValueError("重放需求内容摘要不匹配")
        stage = "model"
        return arrivals

    def diagnose(exc):
        errors.append(ExecutionDiagnostic(stage, type(exc).__name__, str(exc)))

    try:
        collector = SimulationDataCollector(identity.run_id)
        timer = DispatchTimer(clock_ns)
        stage = "model"
        model = StudyRoomModel(
            scenario_id=scenario.scenario_id, seed=identity.seed, rows=scenario.rows,
            columns=scenario.columns, T=scenario.T, L=scenario.L, arrivals=demand,
            policy=scenario.policy, reservation_intents=lambda: intents, demand_id=identity.demand_id,
            departure_policy=make_departure_policy(
                scenario.absence, behavior_version=identity.behavior_version,
                scenario_id=identity.scenario_id, demand_id=identity.demand_id, seed=identity.seed,
            ),
        )
        seeds = tuple(model.random_seeds.items())
        stage = "capture_initial"
        collector.capture_initial(model)
        try:
            stage = "initialize"
            timer.measure(model.initialize)
            while model.running:
                stage = "advance"
                timer.measure(model.advance_one_minute)
        except Exception as exc:
            # 仅模型已明确终止的失败可收尾，绝不重试失败分钟。
            if model.failure is None:
                raise
            diagnose(exc)
        stage = "finalize"
        # finalize 内部补采全部已发布提交，不读取失败分钟的暂存状态。
        data = collector.finalize(model)
        stage = "metrics"
        metrics = compute_metrics(data, timing=timer.result())
    except Exception as exc:
        diagnose(exc)

    record = ExperimentRecord(slot_id, identity, metrics, errors[0] if errors else None)
    return RunOutcome(record, data, arrivals, digest, seeds, tuple(errors), intents)


@dataclass(frozen=True, slots=True)
class BatchResult:
    config: ExperimentConfig
    plan: ExperimentPlan
    outcomes: tuple[RunOutcome, ...]

    def __post_init__(self):
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        resolve_experiment(self.plan, self.records)

    @property
    def records(self) -> tuple[ExperimentRecord, ...]:
        return tuple(outcome.record for outcome in self.outcomes)


def _run_pair_group(items: tuple[tuple[ScenarioConfig, ExpectedSlot], ...]) -> list[tuple[str, RunOutcome]]:
    """多进程工作函数：按同一 pair_key 顺序执行各策略槽位，严格复用同一份外生需求。"""
    shared_replay: RunOutcome | None = None
    group_results: list[tuple[str, RunOutcome]] = []
    for scenario, slot in items:
        outcome = run_one(scenario, slot, run_id=slot.selected_run_id, _replay=shared_replay)
        group_results.append((slot.slot_id, outcome))
        if shared_replay is None and outcome.arrivals is not None and outcome.demand_digest is not None:
            shared_replay = outcome
    return group_results


def run_batch(config: ExperimentConfig, *, slot_ids: Iterable[str] | None = None,
              clock_ns: Callable[[], int] = perf_counter_ns, workers: int = 1) -> BatchResult:
    """先指定全部首跑编号再执行（支持 workers > 1 按配对组多进程并行）。未请求的槽位仍保留在计划中。"""
    config = validate_config(config)
    plan = build_plan(config)
    available = {slot.slot_id for slot in plan.slots}
    targets = available if slot_ids is None else tuple(slot_ids)
    requested = set(targets)
    if len(requested) != len(targets) or not requested <= available:
        raise ValueError("请求了重复或计划外槽位")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers 必须为正整数")
    slots = tuple(replace(s, selected_run_id=str(uuid4())) if s.slot_id in requested else s
                  for s in plan.slots)
    selected_plan = replace(plan, slots=slots)
    scenarios = {(s.scenario_id, s.strategy_id): s for s in config.scenarios}

    active_slots = [slot for slot in slots if slot.selected_run_id is not None]
    if workers > 1 and clock_ns is perf_counter_ns and len(active_slots) > 1:
        groups: dict[PairKey, list[tuple[ScenarioConfig, ExpectedSlot]]] = {}
        for slot in active_slots:
            groups.setdefault(slot.pair_key, []).append(
                (scenarios[slot.pair_key.scenario_id, slot.strategy_id], slot)
            )
        if len(groups) > 1:
            by_slot: dict[str, RunOutcome] = {}
            max_w = min(workers, len(groups))
            with ProcessPoolExecutor(max_workers=max_w) as pool:
                for group_out in pool.map(_run_pair_group, (tuple(v) for v in groups.values())):
                    for sid, out in group_out:
                        by_slot[sid] = out
            return BatchResult(config, selected_plan, tuple(by_slot[s.slot_id] for s in active_slots))

    # 同一配对身份只生成一次成功的外生需求，后续策略重放不可变元组。
    shared = {}
    outcomes = []
    for slot in active_slots:
        scenario = scenarios[slot.pair_key.scenario_id, slot.strategy_id]
        outcome = run_one(scenario, slot, run_id=slot.selected_run_id, clock_ns=clock_ns,
                          _replay=shared.get(slot.pair_key))
        outcomes.append(outcome)
        if outcome.arrivals is not None and outcome.demand_digest is not None:
            shared.setdefault(slot.pair_key, outcome)
    return BatchResult(config, selected_plan, tuple(outcomes))


def _find_slot(batch: BatchResult, slot_id: str) -> ExpectedSlot:
    for slot in batch.plan.slots:
        if slot.slot_id == slot_id:
            return slot
    raise ValueError("计划中没有该槽位")


def rerun(batch: BatchResult, slot_id: str, *,
          clock_ns: Callable[[], int] = perf_counter_ns) -> BatchResult:
    """重跑只追加历史。即使旧正式运行失败，也不自动切换到本次结果。"""
    slot = _find_slot(batch, slot_id)
    if slot.selected_run_id is None:
        raise ValueError("未执行槽位没有可重跑的尝试")
    scenario = next(s for s in batch.config.scenarios
                    if s.scenario_id == slot.pair_key.scenario_id and s.strategy_id == slot.strategy_id)
    _check_slot(scenario, slot)
    replay = next((o for o in batch.outcomes if o.record.identity.pair_key == slot.pair_key
                   and o.arrivals is not None and o.demand_digest is not None), None)
    extra = run_one(scenario, slot, clock_ns=clock_ns, _replay=replay)
    return replace(batch, outcomes=(*batch.outcomes, extra))


def select_run(batch: BatchResult, slot_id: str, run_id: str) -> BatchResult:
    """返回新选择快照。BatchResult 交由第一阶段检查编号归属及跨槽位复用。"""
    slot = _find_slot(batch, slot_id)
    slots = tuple(replace(s, selected_run_id=run_id) if s == slot else s for s in batch.plan.slots)
    return replace(batch, plan=replace(batch.plan, slots=slots))


def summarize_batch(batch: BatchResult, metrics: Iterable[MetricKey] | None = None
                    ) -> Mapping[MetricKey, tuple[DescriptiveSummary, ...]]:
    """不缓存旧选择的摘要；每个指标仅汇总一次，保留 Statistics 原异常类型。"""
    targets = batch.config.metrics if metrics is None else tuple(metrics)
    if not targets or not all(isinstance(k, MetricKey) for k in targets):
        raise ValueError("必须指定有效的 MetricKey")
    records = batch.records
    summaries = {}
    for key in dict.fromkeys(targets):
        try:
            summaries[key] = summarize_runs(records, key, plan=batch.plan,
                                            confidence_level=batch.config.confidence_level)
        except Exception as exc:
            exc.add_note(f"experiment={batch.config.experiment_id}, "
                         f"comparison={batch.config.comparison_id}, metric={key!r}")
            raise
    return MappingProxyType(summaries)
