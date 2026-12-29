"""本地实验库。清单是已提交历史的唯一入口，每次尝试单独发布。"""

import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ..analysis.metrics import compute_metrics
from ..analysis.statistics import ExperimentPlan, resolve_experiment
from ..config import ExperimentConfig, fingerprint, validate_config
from . import runner
from ._json_codec import PersistenceError, digest, pack, unpack
from .scenarios import demand_digest


@dataclass(frozen=True, slots=True)
class Attempt:
    slot_id: str
    run_id: str
    status: Literal["PENDING", "RUNNING", "SUCCESS", "FAILED", "INCOMPLETE", "INTERRUPTED"]
    sha256: str | None = None
    size: int | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionChange:
    sequence: int
    slot_id: str
    old_run_id: str | None
    new_run_id: str
    timestamp: str
    action: Literal["initial", "imported", "selected"]
    reason: str


@dataclass(frozen=True, slots=True)
class Manifest:
    revision: int
    config_sha256: str
    config_size: int
    config_id: str
    environment: tuple[tuple[str, str], ...]
    plan: ExperimentPlan
    attempts: tuple[Attempt, ...] = ()
    selection_history: tuple[SelectionChange, ...] = ()

    @property
    def pending_slots(self):
        started = {a.slot_id for a in self.attempts if a.status != "PENDING"}
        return tuple(s.slot_id for s in self.plan.slots if s.slot_id not in started)


def _safe(path):
    if path.is_symlink() or path.is_junction():
        raise PersistenceError(f"拒绝链接路径 {path}")
    return path


@contextmanager
def _writer(root):
    # 锁随描述符释放。陈旧文件由下一位写者复用，绝不删除锁文件。
    with _safe(root / "writer.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PersistenceError("无法取得实验库写锁") from exc
        yield


def _atomic(path, raw, kind, cls):
    _safe(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".stage-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        check = tmp.read_bytes()
        if raw != check:
            raise PersistenceError(f"回读失败 {path}")
        unpack(check, kind, cls)
        if kind == "manifest":
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != raw:
                    raise PersistenceError(f"不可覆盖已有文件 {path}") from None
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _status(out):
    return out.record.metrics.status.value if out.record.metrics else "FAILED"


def _change(m, slot_id, rid, action, reason):
    slot = next(s for s in m.plan.slots if s.slot_id == slot_id)
    if slot.selected_run_id == rid:
        return m
    if not reason.strip():
        raise PersistenceError("必须提供选择原因")
    change = SelectionChange(len(m.selection_history) + 1, slot_id, slot.selected_run_id, rid,
                             datetime.now(timezone.utc).isoformat(), action, reason)
    slots = tuple(replace(s, selected_run_id=rid) if s == slot else s for s in m.plan.slots)
    return replace(m, plan=replace(m.plan, slots=slots), selection_history=m.selection_history + (change,))


def _check_manifest(m, base):
    if m.revision < 0 or replace(m.plan, slots=tuple(
        replace(s, selected_run_id=None) for s in m.plan.slots
    )) != base:
        raise PersistenceError("实验计划与配置冲突")
    slots = {s.slot_id for s in base.slots}
    ids, committed, active = set(), {}, set()
    for a in m.attempts:
        if not a.run_id.strip() or a.run_id in ids or a.slot_id not in slots:
            raise PersistenceError("重复运行编号或未知槽位")
        ids.add(a.run_id)
        if a.status in ("SUCCESS", "FAILED", "INCOMPLETE"):
            if not a.sha256 or not a.size or a.reason is not None:
                raise PersistenceError("缺少运行索引")
            committed[a.run_id] = a.slot_id
        elif a.sha256 is not None or a.size is not None:
            raise PersistenceError("未提交记录含有文件索引")
        elif a.status == "INTERRUPTED":
            if not a.reason or not a.reason.strip():
                raise PersistenceError("缺少中断原因")
        elif a.slot_id in active:
            raise PersistenceError("重复执行登记")
        else:
            active.add(a.slot_id)
    selected = {}
    for n, event in enumerate(m.selection_history, 1):
        if (event.sequence != n or selected.get(event.slot_id) != event.old_run_id
                or committed.get(event.new_run_id) != event.slot_id or not event.reason.strip()
                or datetime.fromisoformat(event.timestamp).tzinfo is None):
            raise PersistenceError("正式选择历史不一致")
        selected[event.slot_id] = event.new_run_id
    if set(selected) != set(committed.values()) or any(
        selected.get(s.slot_id) != s.selected_run_id for s in m.plan.slots
    ):
        raise PersistenceError("正式选择与运行历史不一致")


def _stage_one_worker(task: tuple[Path, Attempt, runner.RunOutcome]) -> Attempt:
    """多进程持久化工作函数：并行编码并原子写入单个 attempt JSON 文件。"""
    target_path, a, out = task
    raw = pack("attempt", out)
    _atomic(target_path, raw, "attempt", runner.RunOutcome)
    return replace(a, status=_status(out), sha256=digest(raw), size=len(raw))


class ExperimentStore:
    def __init__(self, root, config):
        self.root = Path(root)
        self.config = config
        self._base = runner.build_plan(config)
        self._slots = {s.slot_id: s for s in self._base.slots}
        self._scenes = {(s.scenario_id, s.strategy_id): s for s in config.scenarios}

    @classmethod
    def create(cls, root, config):
        config = validate_config(config)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        _safe(root)
        with _writer(root):
            if (root / "manifest.json").exists():
                return cls.open(root, config)
            for item in root.iterdir():
                if item.name in ("config.json", "writer.lock") or item.name.startswith(".stage-"):
                    continue
                if item.name != "attempts" or any(_safe(item).iterdir()):
                    raise PersistenceError("拒绝接管非空目录")
            _safe(root / "attempts").mkdir(exist_ok=True)
            raw = pack("config", config)
            _atomic(root / "config.json", raw, "config", ExperimentConfig)
            store = cls(root, config)
            env = (("python", platform.python_version()), ("mesa", version("mesa")))
            m = Manifest(0, digest(raw), len(raw), fingerprint(asdict(config)), env, store._base)
            store._publish(m)
            return store

    @classmethod
    def open(cls, root, expected_config=None):
        root = _safe(Path(root))
        config = unpack(_safe(root / "config.json").read_bytes(), "config", ExperimentConfig)
        if expected_config is not None and config != validate_config(expected_config):
            raise PersistenceError("配置冲突")
        store = cls(root, config)
        store.verify()
        return store

    def _path(self, rid):
        return _safe(_safe(self.root / "attempts") / (digest(rid.encode()) + ".json"))

    def inspect(self):
        raw = _safe(self.root / "manifest.json").read_bytes()
        m = unpack(raw, "manifest", Manifest)
        config = _safe(self.root / "config.json").read_bytes()
        if (digest(config) != m.config_sha256 or len(config) != m.config_size
                or config != pack("config", self.config) or fingerprint(asdict(self.config)) != m.config_id):
            raise PersistenceError("配置身份不一致")
        _check_manifest(m, self._base)
        return m

    def _publish(self, m):
        _check_manifest(m, self._base)
        path = self.root / "manifest.json"
        _atomic(path, pack("manifest", m), "manifest", Manifest)
        if self.inspect() != m:
            raise PersistenceError("清单回读失败")
        return m

    def _commit(self, m, **changes):
        return self._publish(replace(m, revision=m.revision + 1, **changes))

    def _validate(self, a, out, shared):
        rec = out.record
        i = rec.identity
        s = self._slots[a.slot_id]
        scene = self._scenes[s.pair_key.scenario_id, s.strategy_id]
        if (i.run_id != a.run_id or rec.slot_id != a.slot_id or i.pair_key != s.pair_key
                or (i.strategy_id, i.config_id, i.purpose) != (s.strategy_id, s.config_id, s.purpose)
                or (i.strategy_version, i.behavior_version) != (scene.strategy_version, scene.effective_behavior_version)
                or rec.diagnostic != next(iter(out.diagnostics), None)):
            raise PersistenceError(f"运行身份或诊断不一致 {a.run_id}")
        if out.demand_digest is not None:
            if (out.arrivals is None or (out.reservation_intents is None) != (scene.reservation_demand is None)
                    or demand_digest(out.arrivals, out.reservation_intents) != out.demand_digest
                    or shared.setdefault(i.pair_key, out.demand_digest) != out.demand_digest):
                raise PersistenceError(f"需求摘要不一致 {a.run_id}")
        elif out.data is not None or rec.metrics is not None:
            raise PersistenceError("缺少需求摘要")
        d = out.data
        if d is not None and (d.run_id != i.run_id or d.random_seeds != out.random_seeds
                or (d.main_minutes, d.clearance_limit, d.capacity) != (scene.T, scene.L, scene.rows * scene.columns)):
            raise PersistenceError("运行数据与配置不匹配")
        if rec.metrics is not None:
            if d is None or replace(compute_metrics(d), timing=rec.metrics.timing) != rec.metrics:
                raise PersistenceError(f"指标与运行数据不符 {a.run_id}")

    def _read(self, a, shared):
        path = self._path(a.run_id)
        raw = path.read_bytes()
        if a.sha256 and (len(raw) != a.size or digest(raw) != a.sha256):
            raise PersistenceError(f"Attempt SHA-256 不一致 {path}")
        out = unpack(raw, "attempt", runner.RunOutcome)
        self._validate(a, out, shared)
        if a.sha256 and a.status != _status(out):
            raise PersistenceError("Attempt 状态不符")
        return out

    def _scan(self, m, shared):
        for a in m.attempts:
            if a.sha256:
                yield self._read(a, shared)

    def verify(self):
        m = self.inspect()
        resolve_experiment(m.plan, tuple(o.record for o in self._scan(m, {})))
        return m

    def load_batch(self):
        m = self.inspect()
        return runner.BatchResult(self.config, m.plan, tuple(self._scan(m, {})))

    def load_outcome(self, run_id):
        for a in self.inspect().attempts:
            if a.run_id == run_id and a.sha256:
                return self._read(a, {})
        raise KeyError(run_id)

    def _stage(self, a, out, shared):
        self._validate(a, out, shared)
        raw = pack("attempt", out)
        _atomic(self._path(a.run_id), raw, "attempt", runner.RunOutcome)
        return replace(a, status=_status(out), sha256=digest(raw), size=len(raw))

    def save_batch(self, batch, expected_revision, *, workers: int = 1):
        with _writer(self.root):
            m = self.verify()
            if batch.config != self.config:
                raise PersistenceError("配置冲突")
            if replace(batch.plan, slots=tuple(
                replace(s, selected_run_id=None) for s in batch.plan.slots
            )) != self._base:
                raise PersistenceError("计划冲突")
            committed = [a for a in m.attempts if a.sha256]
            if len(batch.outcomes) < len(committed):
                raise PersistenceError("不能删除历史")
            shared = {}
            for a, out in zip(committed, batch.outcomes):
                if digest(pack("attempt", out)) != a.sha256:
                    raise PersistenceError("已有运行内容或顺序冲突")
                if out.demand_digest:
                    shared[out.record.identity.pair_key] = out.demand_digest
            updated = m
            for old, new in zip(m.plan.slots, batch.plan.slots, strict=True):
                if old.selected_run_id and old.selected_run_id != new.selected_run_id:
                    raise PersistenceError("请显式调用 select_run")
                if new.selected_run_id:
                    updated = _change(updated, new.slot_id, new.selected_run_id, "imported", "导入当前选择")
            if len(batch.outcomes) == len(committed):
                return m
            if m.revision != expected_revision:
                raise PersistenceError("清单修订冲突")
            reserved = {a.run_id for a in m.attempts}
            unresolved = {a.slot_id for a in m.attempts if not a.sha256}
            entries = list(m.attempts)
            pending_outcomes = batch.outcomes[len(committed):]
            if workers > 1 and len(pending_outcomes) >= 4:
                tasks: list[tuple[Path, Attempt, runner.RunOutcome]] = []
                for out in pending_outcomes:
                    if out.record.identity.run_id in reserved or out.record.slot_id in unresolved:
                        raise PersistenceError("导入与已有运行登记冲突，请使用恢复或重试入口")
                    a = Attempt(out.record.slot_id, out.record.identity.run_id, "RUNNING")
                    self._validate(a, out, shared)
                    tasks.append((self._path(a.run_id), a, out))
                max_w = min(workers, len(tasks))
                with ProcessPoolExecutor(max_workers=max_w) as pool:
                    entries.extend(pool.map(_stage_one_worker, tasks))
            else:
                for out in pending_outcomes:
                    if out.record.identity.run_id in reserved or out.record.slot_id in unresolved:
                        raise PersistenceError("导入与已有运行登记冲突，请使用恢复或重试入口")
                    a = Attempt(out.record.slot_id, out.record.identity.run_id, "RUNNING")
                    entries.append(self._stage(a, out, shared))
            return self._commit(updated, attempts=tuple(entries))

    def select_run(self, slot_id, run_id, reason):
        with _writer(self.root):
            m = self.verify()
            if not any(a.slot_id == slot_id and a.run_id == run_id and a.sha256 for a in m.attempts):
                raise PersistenceError("所选运行未提交或不属于该槽位")
            updated = _change(m, slot_id, run_id, "selected", reason)
            return m if updated is m else self._commit(updated)

    def _finish(self, m, a, out, shared):
        # 先发布不可变结果。若随后清单替换失败，RUNNING 登记仍可定位该文件。
        entry = self._stage(a, out, shared)
        entries = tuple(x for x in m.attempts if x != a) + (entry,)
        if not any(s.slot_id == a.slot_id and s.selected_run_id for s in m.plan.slots):
            m = _change(m, a.slot_id, a.run_id, "initial", "采用预分配的首跑编号")
        return self._commit(m, attempts=entries)

    def _recover(self):
        m = self.inspect()
        shared = {}
        resolve_experiment(m.plan, tuple(o.record for o in self._scan(m, shared)))
        for a in m.attempts:
            if a.status == "RUNNING" and self._path(a.run_id).exists():
                out = self._read(a, shared)
                m = self._finish(m, a, out, shared)
        return m, shared

    def recover(self):
        with _writer(self.root):
            return self._recover()[0]

    def acknowledge_interruption(self, run_id, reason):
        with _writer(self.root):
            m, _ = self._recover()
            a = next((x for x in m.attempts if x.run_id == run_id), None)
            if a is None or a.status != "RUNNING" or not reason.strip():
                raise PersistenceError("需要未完成的 RUNNING 登记和中断原因")
            interrupted = replace(a, status="INTERRUPTED", reason=reason)
            return self._commit(m, attempts=tuple(interrupted if x == a else x for x in m.attempts))

    def _execute(self, m, a, shared):
        slot = self._slots[a.slot_id]
        scene = self._scenes[slot.pair_key.scenario_id, slot.strategy_id]
        replay = None
        if slot.pair_key in shared:
            for item in m.attempts:
                if item.sha256 and self._slots[item.slot_id].pair_key == slot.pair_key:
                    previous = self._read(item, shared)
                    if previous.demand_digest:
                        replay = previous
                        break
        if self._path(a.run_id).exists():
            raise PersistenceError("预留编号已有结果")
        running = replace(a, status="RUNNING")
        m = self._commit(m, attempts=tuple(running if x == a else x for x in m.attempts))
        out = runner.run_one(scene, slot, run_id=a.run_id, _replay=replay)
        try:
            return self._finish(m, running, out, shared)
        except Exception as exc:
            exc.outcome = out
            raise

    def resume(self, slot_ids=None):
        with _writer(self.root):
            m, shared = self._recover()
            targets = set(self._slots if slot_ids is None else slot_ids)
            if not targets <= self._slots.keys():
                raise PersistenceError("未知槽位")
            # 已启动的槽位只允许人工处理，包括无完整文件的 RUNNING。
            todo = [s for s in m.pending_slots if s in targets]
            existing = {a.slot_id: a for a in m.attempts if a.status == "PENDING"}
            fresh = tuple(Attempt(s, str(uuid4()), "PENDING") for s in todo if s not in existing)
            if fresh:
                m = self._commit(m, attempts=m.attempts + fresh)
                existing.update((a.slot_id, a) for a in fresh)
            for sid in todo:
                m = self._execute(m, existing[sid], shared)
            return m

    def retry(self, slot_id):
        with _writer(self.root):
            m, shared = self._recover()
            history = [a for a in m.attempts if a.slot_id == slot_id]
            if not history or any(a.status in ("PENDING", "RUNNING") for a in history):
                raise PersistenceError("请先确认中断或完成首次运行")
            a = Attempt(slot_id, str(uuid4()), "PENDING")
            return self._execute(replace(m, attempts=m.attempts + (a,)), a, shared)
