"""Event-driven teaching simulator. All durations, costs and observations are synthetic."""

from __future__ import annotations

from copy import deepcopy
from contextlib import closing
from dataclasses import asdict, dataclass
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
import math
from pathlib import Path
import sqlite3


class Status(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    RETRYING = "retrying"
    WAITING = "waiting"
    SKIPPED = "skipped"
    INVALIDATED = "invalidated"
    CANCELLED = "cancelled"


COLORS = {"pending": "#788391", "ready": "#46b5ff", "running": "#b292ff",
          "succeeded": "#52da9a", "failed": "#ff6e79", "retrying": "#ffae57",
          "waiting": "#f6dc76", "skipped": "#9ba7b4", "invalidated": "#ffae57",
          "cancelled": "#ff6e79"}
KINDS = {"extract", "retrieve", "process", "draft", "validate", "effect"}
STRATEGIES = ("sequential", "parallel", "react", "plan_execute", "rewoo", "compiler")


def stable_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass
class Task:
    task_id: str
    name: str
    dependencies: tuple[str, ...] = ()
    duration: float = 1.0
    cost: float = 1.0
    failure_probability: float = 0.0
    max_retries: int = 0
    expected_output: str = "sufficient"
    kind: str = "process"
    permanent_probability: float = 0.0
    revision: int = 1
    plan_version: int = 1
    status: str = Status.PENDING
    attempts: int = 0
    output_valid: bool = False
    output: dict | None = None
    fingerprint: str | None = None
    finish_at: float | None = None
    retry_at: float = 0.0
    forced_failures: int = 0
    permanent_failure: bool = False

    def specification(self) -> dict:
        return {key: getattr(self, key) for key in (
            "task_id", "name", "dependencies", "duration", "cost", "failure_probability",
            "max_retries", "expected_output", "kind", "permanent_probability", "revision")}


@dataclass(frozen=True)
class Config:
    workers: int = 2
    strategy: str = "parallel"
    retry_policy: str = "fixed"
    retry_delay: float = 1.0
    max_replans: int = 0
    recovery: str = "partial"
    cost_budget: float = 1000.0
    max_time: float = 1000.0
    max_calls: int = 1000
    seed: int = 92
    model_duration: float = 0.4
    model_cost: float = 0.2
    checkpoint_every: int = 1

    def validate(self) -> None:
        integer(self.workers, "workers", 1)
        integer(self.max_replans, "max_replans")
        integer(self.max_calls, "max_calls")
        integer(self.seed, "seed")
        integer(self.checkpoint_every, "checkpoint_every", 1)
        for name in ("retry_delay", "cost_budget", "max_time", "model_duration", "model_cost"):
            nonnegative(getattr(self, name), name)
        if self.strategy not in STRATEGIES or self.retry_policy not in {"none", "fixed", "exponential", "jitter"}:
            raise ValueError("unsupported strategy or retry policy")
        if self.recovery not in {"none", "restart", "partial"}:
            raise ValueError("unsupported recovery policy")


def validate_dag(tasks: dict[str, Task]) -> tuple[str, ...]:
    if not tasks:
        raise ValueError("empty plan")
    for name, task in tasks.items():
        if not isinstance(task, Task) or not isinstance(name, str) or not name or task.task_id != name:
            raise ValueError("invalid task identifier")
        if task.kind not in KINDS:
            raise ValueError(f"unsupported task type: {task.kind}")
        if not isinstance(task.dependencies, tuple) or any(not isinstance(d, str) for d in task.dependencies):
            raise ValueError("dependencies must be a tuple of task IDs")
        if len(set(task.dependencies)) != len(task.dependencies) or set(task.dependencies) - tasks.keys():
            raise ValueError(f"unknown or duplicate dependency: {name}")
        for label in ("duration", "cost"):
            nonnegative(getattr(task, label), label)
        for label in ("failure_probability", "permanent_probability"):
            nonnegative(getattr(task, label), label)
            if getattr(task, label) > 1:
                raise ValueError(f"{label} must be <= 1")
        integer(task.max_retries, "max_retries")
        integer(task.revision, "revision", 1)
        integer(task.forced_failures, "forced_failures")
        if task.expected_output not in {"sufficient", "insufficient"}:
            raise ValueError("expected_output must be sufficient or insufficient")
    try:
        return tuple(TopologicalSorter({name: t.dependencies for name, t in tasks.items()}).static_order())
    except CycleError as exc:
        raise ValueError("cyclic task graph") from exc


def critical_path(tasks: dict[str, Task]) -> tuple[float, tuple[str, ...]]:
    order = validate_dag(tasks)
    length, paths = {}, {}
    for name in order:
        task = tasks[name]
        previous = max(task.dependencies, key=lambda d: length[d], default=None)
        length[name] = task.duration + (length[previous] if previous else 0)
        paths[name] = (paths[previous] if previous else ()) + (name,)
    final = max(order, key=length.__getitem__)
    return length[final], paths[final]


@dataclass
class Event:
    sequence: int
    time: float
    kind: str
    task_id: str | None
    plan_version: int
    detail: dict
    tasks: dict
    metrics: dict


class Simulator:
    """Single-job discrete-event scheduler, with deterministic per-task random draws."""

    def __init__(self, tasks: list[Task], config: Config = Config(), goal: str | None = None):
        config.validate()
        self.tasks = {task.task_id: deepcopy(task) for task in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("duplicate task ID")
        self.order = validate_dag(self.tasks)
        self.config = config
        self.goal = goal or self.order[-1]
        if self.goal not in self.tasks:
            raise ValueError("unknown goal task")
        self.time = 0.0
        self.cost = 0.0
        self.calls = 0
        self.model_calls = 0
        self.planner_calls = 0
        self.replans = 0
        self.reused = 0
        self.plan_version = 1
        self.status = "active"
        self.events: list[Event] = []
        self.attempt_log: list[dict] = []
        self.completed_count = 0
        self.emit("plan", detail={"strategy": config.strategy, "synthetic": True})
        if config.strategy in {"plan_execute", "rewoo", "compiler"}:
            self.model(planner=True)

    @property
    def workers(self) -> int:
        return 1 if self.config.strategy in {"sequential", "react", "plan_execute", "rewoo"} else self.config.workers

    def uniform(self, task: str, attempt: int, label: str) -> float:
        value = stable_hash([self.config.seed, task, attempt, label])
        return int(value[:13], 16) / 16 ** 13

    def metrics(self) -> dict:
        return {"time": self.time, "cost": self.cost, "tool_calls": self.calls,
                "model_calls": self.model_calls, "planner_calls": self.planner_calls,
                "replans": self.replans, "reused": self.reused, "status": self.status,
                "running": sum(t.status == Status.RUNNING for t in self.tasks.values()),
                "succeeded": sum(t.status == Status.SUCCEEDED for t in self.tasks.values()),
                "failed": sum(t.status == Status.FAILED for t in self.tasks.values()),
                "retries": sum(a["attempt"] > 1 for a in self.attempt_log)}

    def emit(self, kind: str, task: str | None = None, detail: dict | None = None) -> Event:
        event = Event(len(self.events), self.time, kind, task, self.plan_version,
                      detail or {}, {k: asdict(v) for k, v in self.tasks.items()}, self.metrics())
        self.events.append(event)
        return event

    def model(self, *, planner: bool = False) -> bool:
        if self.cost + self.config.model_cost > self.config.cost_budget + 1e-10 or self.time + self.config.model_duration > self.config.max_time:
            self.stop("budget_exhausted")
            return False
        self.model_calls += 1
        self.planner_calls += int(planner)
        self.cost += self.config.model_cost
        self.emit("model_start", detail={"planner": planner, "duration": self.config.model_duration})
        self.time += self.config.model_duration
        self.emit("model_end", detail={"planner": planner})
        return True

    def fingerprint(self, task: Task) -> str:
        return stable_hash({"specification": task.specification(), "inputs": {
            d: [self.tasks[d].fingerprint, self.tasks[d].output] for d in task.dependencies}})

    def reconcile(self) -> set[str]:
        """Invalidate transitive dependents before granting reuse, including zero-budget runs."""
        invalid = set()
        self.order = validate_dag(self.tasks)
        for name in self.order:
            task = self.tasks[name]
            if task.output_valid and (any(d in invalid or not self.tasks[d].output_valid for d in task.dependencies)
                                      or task.fingerprint != self.fingerprint(task)):
                invalid.add(name)
                task.status = Status.INVALIDATED
                task.output_valid = False
                task.output = None
                task.fingerprint = None
                task.attempts = 0
                task.finish_at = None
                if self.status == "succeeded":
                    self.status = "active"
                self.emit("invalidated", name, {"reason": "changed task or upstream provenance"})
        return invalid

    def stop(self, status: str) -> None:
        self.status = status
        for task in self.tasks.values():
            if task.status not in {Status.SUCCEEDED, Status.SKIPPED, Status.FAILED}:
                if task.status == Status.RUNNING:
                    for attempt in self.attempt_log:
                        if attempt["task"] == task.task_id and attempt["outcome"] == "running":
                            attempt["end"] = self.time
                            attempt["outcome"] = "cancelled"
                task.status = Status.CANCELLED
                task.finish_at = None
        self.emit(status)

    def delay(self, task: Task) -> float:
        base = self.config.retry_delay
        if self.config.retry_policy in {"exponential", "jitter"}:
            base *= 2 ** (task.attempts - 1)
        if self.config.retry_policy == "jitter":
            base *= self.uniform(task.task_id, task.attempts, "jitter")
        return base

    def refresh(self) -> None:
        for name in self.order:
            task = self.tasks[name]
            if task.status not in {Status.PENDING, Status.WAITING, Status.RETRYING, Status.INVALIDATED, Status.READY}:
                continue
            dependencies = [self.tasks[d] for d in task.dependencies]
            if any(d.status in {Status.FAILED, Status.CANCELLED} for d in dependencies):
                if task.status != Status.WAITING:
                    task.status = Status.WAITING
                    self.emit("blocked", name)
            elif all(d.output_valid and d.status == Status.SUCCEEDED for d in dependencies):
                target = Status.READY if self.time >= task.retry_at else Status.RETRYING
                if target != task.status:
                    task.status = target
                    self.emit("ready" if target == Status.READY else "retrying", name)
            elif task.status != Status.WAITING:
                task.status = Status.WAITING
                self.emit("waiting", name)

    def start(self, task: Task) -> None:
        if self.config.strategy in {"react", "plan_execute"}:
            if not self.model():
                return
        if (self.calls >= self.config.max_calls or self.cost + task.cost > self.config.cost_budget + 1e-10):
            self.stop("budget_exhausted")
            return
        if self.time >= self.config.max_time and task.duration > 0:
            self.stop("duration_exhausted")
            return
        task.attempts += 1
        self.calls += 1
        self.cost += task.cost
        task.status = Status.RUNNING
        task.finish_at = self.time + task.duration
        self.attempt_log.append({"task": task.task_id, "attempt": task.attempts,
                                 "start": self.time, "end": task.finish_at, "cost": task.cost,
                                 "plan_version": self.plan_version, "outcome": "running"})
        self.emit("start", task.task_id, {"finish_at": task.finish_at,
                  "evidence_refs": [f"#{d}" for d in task.dependencies]})

    def finish(self, task: Task) -> None:
        permanent = task.permanent_failure or self.uniform(task.task_id, 0, "permanent") < task.permanent_probability
        transient = task.attempts <= task.forced_failures or self.uniform(task.task_id, task.attempts, "transient") < task.failure_probability
        failed = permanent or transient
        task.finish_at = None
        attempt = next(a for a in reversed(self.attempt_log) if a["task"] == task.task_id)
        attempt["outcome"] = "permanent" if permanent else "transient" if transient else "succeeded"
        if failed:
            task.status = Status.FAILED
            self.emit("failure", task.task_id, {"permanent": permanent, "attempt": task.attempts})
            if not permanent and self.config.retry_policy != "none" and task.attempts <= task.max_retries:
                task.status = Status.RETRYING
                task.retry_at = self.time + self.delay(task)
                self.emit("retry_scheduled", task.task_id, {"retry_at": task.retry_at,
                                                           "delay": task.retry_at - self.time})
        else:
            task.output = {"task": task.task_id, "revision": task.revision,
                           "sufficient": task.expected_output == "sufficient" and all(
                               self.tasks[d].output["sufficient"] for d in task.dependencies),
                           "quote": "Synthetic case evidence; no legal conclusion."}
            task.output_valid = True
            task.fingerprint = self.fingerprint(task)
            task.status = Status.SUCCEEDED
            self.completed_count += 1
            self.emit("succeeded", task.task_id, {"sufficient": task.output["sufficient"]})

    def goal_valid(self) -> bool:
        task = self.tasks[self.goal]
        return task.status == Status.SUCCEEDED and task.output_valid and task.output is not None and task.output["sufficient"]

    def replan(self, force: bool = False) -> bool:
        if self.replans >= self.config.max_replans or self.config.recovery == "none":
            return False
        if not force and not any(t.status == Status.FAILED or (t.output_valid and not t.output["sufficient"])
                                 for t in self.tasks.values()):
            return False
        if any(t.status == Status.RUNNING for t in self.tasks.values()):
            return False
        candidates = [t for t in self.tasks.values() if t.kind == "retrieve" and
                      (t.status == Status.FAILED or (t.output_valid and not t.output["sufficient"]))]
        if not candidates:
            return False
        original = candidates[0]
        self.replans += 1
        self.plan_version += 1
        if self.config.strategy != "react":
            if self.config.strategy in {"plan_execute", "rewoo", "compiler"} and not self.model(planner=True):
                return False
        fallback_id = f"{original.task_id}_fallback_{self.replans}"
        fallback = deepcopy(original)
        fallback.task_id = fallback_id
        fallback.name = f"Fallback evidence {self.replans}"
        fallback.expected_output = "sufficient"
        fallback.failure_probability = fallback.permanent_probability = 0.0
        fallback.forced_failures = 0
        fallback.permanent_failure = False
        fallback.status = Status.PENDING
        fallback.attempts = 0
        fallback.output = fallback.fingerprint = fallback.finish_at = None
        fallback.output_valid = False
        fallback.plan_version = self.plan_version
        self.tasks[fallback_id] = fallback
        if self.goal == original.task_id:
            self.goal = fallback_id
        for task in self.tasks.values():
            if original.task_id in task.dependencies:
                task.dependencies = tuple(fallback_id if d == original.task_id else d for d in task.dependencies)
                task.revision += 1
            task.plan_version = self.plan_version
        self.reconcile()
        original.output_valid = False
        original.status = Status.INVALIDATED
        self.emit("invalidated", original.task_id, {"reason": "source replaced by explicit fallback"})
        original.status = Status.SKIPPED
        if self.config.recovery == "restart":
            for task in self.tasks.values():
                if task.task_id != original.task_id:
                    task.output_valid = False
                    task.output = task.fingerprint = task.finish_at = None
                    task.attempts = 0
                    task.status = Status.PENDING
        else:
            for task in self.tasks.values():
                if task.output_valid:
                    self.reused += 1
                    self.emit("reused", task.task_id)
        self.order = validate_dag(self.tasks)
        self.emit("replan", detail={"introduced": fallback_id, "replaced": original.task_id,
                                    "recovery": self.config.recovery})
        return True

    def step(self) -> list[Event]:
        """Advance to the next completion/retry boundary; never sleep in real time."""
        before = len(self.events)
        if self.status != "active":
            return []
        self.reconcile()
        self.refresh()
        for name in self.order:
            if sum(t.status == Status.RUNNING for t in self.tasks.values()) >= self.workers:
                break
            if self.tasks[name].status == Status.READY:
                self.start(self.tasks[name])
                if self.status != "active":
                    return self.events[before:]
        running = [t for t in self.tasks.values() if t.status == Status.RUNNING]
        future = [t.finish_at for t in running]
        future.extend(t.retry_at for t in self.tasks.values() if t.status == Status.RETRYING)
        if future:
            target = min(future)
            if target > self.config.max_time:
                self.time = self.config.max_time
                self.stop("duration_exhausted")
                return self.events[before:]
            self.time = target
            for task in running:
                if task.finish_at <= self.time + 1e-10:
                    self.finish(task)
        elif self.goal_valid():
            self.status = "succeeded"
            self.emit("goal_validated", self.goal, {"accepted": True})
        elif self.status == "active":
            self.emit("goal_rejected", self.goal, {"accepted": False})
            if not self.replan() and self.status == "active":
                self.status = "goal_unsatisfied"
                self.emit("goal_validated", self.goal, {"accepted": False})
        return self.events[before:]

    def run(self, *, interrupt_after: int | None = None, checkpoint: Path | None = None) -> Simulator:
        if interrupt_after is not None:
            integer(interrupt_after, "interrupt_after")
        last_saved = -1
        while self.status == "active":
            if checkpoint is not None and (last_saved < 0 or self.completed_count-last_saved >= self.config.checkpoint_every):
                self.save(checkpoint)
                last_saved = self.completed_count
            if interrupt_after is not None and self.calls >= interrupt_after:
                self.status = "interrupted"
                self.emit("interruption", detail={"running_outputs": "not yet committed"})
                break
            self.step()
        if checkpoint is not None and self.status != "interrupted":
            self.save(checkpoint)
        return self

    def inject_failure(self, name: str, *, permanent: bool = False) -> None:
        if name not in self.tasks:
            raise ValueError("unknown failure target")
        task = self.tasks[name]
        if task.output_valid:
            task.revision += 1
            self.reconcile()
        task.permanent_failure = permanent
        task.forced_failures = max(1, task.attempts) if task.status == Status.RUNNING else task.attempts + 1
        self.emit("failure_injected", name, {"permanent": permanent})

    def snapshot(self) -> dict:
        return {"schema": 1, "tasks": {k: asdict(v) for k, v in self.tasks.items()},
                "config": asdict(self.config), "goal": self.goal,
                "runtime": {key: getattr(self, key) for key in (
                    "time", "cost", "calls", "model_calls", "planner_calls", "replans", "reused",
                    "plan_version", "status", "attempt_log", "completed_count")},
                "events": [asdict(e) for e in self.events]}

    def save(self, path: Path) -> None:
        """SQLite transaction for this local ledger, not for any external effect."""
        self.emit("checkpoint", detail={"completed": self.completed_count})
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection:
            with connection:
                connection.execute("CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
                connection.execute("INSERT OR REPLACE INTO checkpoint VALUES (1, ?)",
                                   (json.dumps(self.snapshot(), allow_nan=False),))

    @classmethod
    def restore(cls, path: Path) -> Simulator:
        if not path.is_file():
            raise ValueError("checkpoint does not exist")
        with closing(sqlite3.connect(path)) as connection:
            row = connection.execute("SELECT payload FROM checkpoint WHERE id=1").fetchone()
        if row is None:
            raise ValueError("checkpoint is empty")
        data = json.loads(row[0])
        if data["schema"] != 1:
            raise ValueError("unsupported checkpoint schema")
        tasks = [Task(**{**value, "dependencies": tuple(value["dependencies"])}) for value in data["tasks"].values()]
        obj = cls(tasks, Config(**data["config"]), data["goal"])
        for key, value in data["runtime"].items():
            setattr(obj, key, value)
        obj.events = [Event(**value) for value in data["events"]]
        # In-flight outcomes are uncertain. Preserve charged calls and replay only within allowance.
        for task in obj.tasks.values():
            if task.status in {Status.RUNNING, Status.CANCELLED}:
                for attempt in obj.attempt_log:
                    if attempt["task"] == task.task_id and attempt["outcome"] == "running":
                        attempt["end"] = obj.time
                        attempt["outcome"] = "interrupted"
                task.finish_at = None
                task.status = Status.READY if task.attempts <= task.max_retries else Status.FAILED
        obj.status = "active"
        obj.reconcile()
        obj.reused = sum(t.output_valid for t in obj.tasks.values())
        obj.emit("restored", detail={"reused": obj.reused})
        return obj


def diamond(durations: tuple[float, ...] = (3, 5, 4, 2)) -> list[Task]:
    if len(durations) != 4:
        raise ValueError("diamond needs four durations")
    return [Task(name, f"Task {name}", dependencies, duration) for name, dependencies, duration in zip(
        ("A", "B", "C", "D"), ((), ("A",), ("A",), ("B", "C")), durations)]


def case_plan(*, insufficient: bool = False) -> list[Task]:
    return [Task("extract", "Extract case data", duration=3, kind="extract"),
            Task("law", "Retrieve legislation", ("extract",), 5, kind="retrieve",
                 expected_output="insufficient" if insufficient else "sufficient"),
            Task("defense", "Extract defense", ("extract",), 4, kind="extract"),
            Task("penalty", "Calculate penalties", ("extract", "law"), 2),
            Task("evaluate", "Evaluate defense", ("defense", "law"), 3),
            Task("evidence", "Validate evidence", ("penalty", "evaluate"), 2, kind="validate"),
            Task("draft", "Final grounded draft", ("evidence",), 2, kind="draft")]


def recovery_plan() -> list[Task]:
    return [Task("extract", "Extract case", duration=2, kind="extract"),
            Task("source", "Primary evidence", ("extract",), 3, expected_output="insufficient", kind="retrieve"),
            Task("draft", "Generate draft", ("extract", "source"), 2, kind="draft"),
            Task("validate", "Validate goal", ("draft",), 1, kind="validate")]


def generated_plan(count: int, structure: str = "diamond", duration: float = 2.0,
                   failure: float = 0.0, permanent: float = 0.0, retries: int = 1) -> list[Task]:
    integer(count, "count", 1)
    if structure not in {"chain", "fanout", "diamond"}:
        raise ValueError("unknown graph structure")
    tasks = []
    for i in range(count):
        name = f"T{i+1}"
        if i == 0:
            deps = ()
        elif structure == "chain":
            deps = (f"T{i}",)
        elif i == count - 1:
            deps = tuple(t.task_id for t in tasks)
        elif structure == "fanout":
            deps = ("T1",)
        else:
            deps = (f"T{max(1, i-1)}",)
        tasks.append(Task(name, f"Task {i+1}", deps, duration, failure_probability=failure,
                          permanent_probability=permanent, max_retries=retries,
                          kind="retrieve" if i == 1 else "process"))
    validate_dag({t.task_id: t for t in tasks})
    return tasks


def effect_demo(path: Path, *, deduplicate: bool) -> dict:
    """A simulated receiver commits before the worker completion checkpoint exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    events = []
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS effects (key TEXT PRIMARY KEY, value INTEGER)")
        for attempt in (1, 2):
            key = "job-92:issue-report" if deduplicate else f"job-92:issue-report:{attempt}"
            cursor = connection.execute("INSERT OR IGNORE INTO effects VALUES (?, 1)", (key,))
            connection.commit()
            count = connection.execute("SELECT count(*) FROM effects").fetchone()[0]
            events.append({"attempt": attempt, "phase": "receiver committed", "effects": count,
                           "new_effect": cursor.rowcount == 1, "worker_completion_saved": attempt == 2})
            if attempt == 1:
                events.append({"attempt": 1, "phase": "worker interrupted before checkpoint", "effects": count,
                               "new_effect": False, "worker_completion_saved": False})
    return {"deduplicated": deduplicate, "effects": count, "events": events,
            "assumption": "simulated receiver enforces a unique stable business-operation key"}
