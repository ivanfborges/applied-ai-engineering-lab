"""Educational sequential DAG executor with reusable, dependency-bound results."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from pathlib import Path
from typing import Callable


def natural(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    task_id: str
    tool: str
    dependencies: tuple[str, ...] = ()
    arguments: dict = field(default_factory=dict)
    revision: str = "1"


@dataclass
class State:
    records: dict = field(default_factory=dict)
    attempts: dict = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    calls: int = 0
    replans: int = 0


class TransientError(Exception):
    """Only this explicit failure class is retried."""


class TaskError(Exception):
    """A tool reports a permanent application failure."""


def validate_plan(plan: tuple[Task, ...], tools: dict[str, Callable]) -> tuple[str, ...]:
    if not plan or any(not isinstance(task, Task) for task in plan):
        raise ValueError("plan must contain Task objects")
    ids = [task.task_id for task in plan]
    if any(not isinstance(name, str) or not name.strip() for name in ids):
        raise ValueError("task IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ID")
    for task in plan:
        if task.tool not in tools or not callable(tools[task.tool]):
            raise ValueError(f"unsupported tool: {task.tool}")
        if not isinstance(task.arguments, dict) or not isinstance(task.revision, str) or not task.revision:
            raise ValueError("arguments must be a dict and revision must be nonempty")
        if (not isinstance(task.dependencies, tuple)
                or any(not isinstance(dep, str) for dep in task.dependencies)
                or len(set(task.dependencies)) != len(task.dependencies)):
            raise ValueError("dependencies must be a tuple of unique IDs")
        if set(task.dependencies) - set(ids):
            raise ValueError(f"missing dependency for {task.task_id}")
        digest(asdict(task))
    try:
        return tuple(TopologicalSorter({t.task_id: t.dependencies for t in plan}).static_order())
    except CycleError as exc:
        raise ValueError("cyclic plan") from exc


def signature(task: Task, records: dict) -> str:
    return digest({"task": asdict(task), "inputs": {dep: records[dep] for dep in task.dependencies}})


def reconcile(plan: tuple[Task, ...], order: tuple[str, ...], state: State) -> None:
    """Keep a result only if its task and complete upstream provenance still match."""
    tasks = {t.task_id: t for t in plan}
    valid = {}
    for name in order:
        task = tasks[name]
        record = state.records.get(name)
        if (all(dep in valid for dep in task.dependencies) and record is not None
                and record["signature"] == signature(task, valid)):
            valid[name] = record
    state.records = valid


def execute_plan(plan: tuple[Task, ...], tools: dict[str, Callable], state: State,
                 *, max_calls: int = 12, max_retries: int = 1,
                 pause_after: int | None = None, checkpoint: Callable | None = None) -> str:
    """Mutate a single-job state; budgets include failed calls and survive resume."""
    natural(max_calls, "max_calls")
    natural(max_retries, "max_retries")
    if pause_after is not None:
        natural(pause_after, "pause_after")
    order = validate_plan(plan, tools)
    reconcile(plan, order, state)
    tasks = {t.task_id: t for t in plan}
    started = state.calls
    for name in order:
        if name in state.records:
            continue
        task = tasks[name]
        key = signature(task, state.records)
        if key in state.failed:
            return "task_failed"
        while state.attempts.get(key, 0) < max_retries + 1:
            if pause_after is not None and state.calls - started >= pause_after:
                return "paused"
            if state.calls >= max_calls:
                return "budget_exhausted"
            state.calls += 1
            state.attempts[key] = state.attempts.get(key, 0) + 1
            # Count before invocation: a restart cannot silently replenish attempts.
            if checkpoint:
                checkpoint(state)
            inputs = {dep: deepcopy(state.records[dep]["output"]) for dep in task.dependencies}
            try:
                output = tools[task.tool](inputs, deepcopy(task.arguments), state.attempts[key])
                digest(output)  # Checkpoint outputs must be finite JSON values.
            except TransientError:
                continue
            except TaskError:
                state.failed.append(key)
                if checkpoint:
                    checkpoint(state)
                return "task_failed"
            state.records[name] = {"signature": key, "output": output}
            if checkpoint:
                checkpoint(state)
            break
        if name not in state.records:
            return "task_failed"
    return "completed"


def save_checkpoint(path: Path, state: State) -> None:
    """Single-writer atomic replacement; no external-effect transaction is implied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"schema": 1, "state": asdict(state)}, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_checkpoint(path: Path) -> State:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"schema", "state"} or type(payload["schema"]) is not int or payload["schema"] != 1:
        raise ValueError("unsupported checkpoint schema")
    data = payload["state"]
    if not isinstance(data, dict) or set(data) != {"records", "attempts", "failed", "calls", "replans"}:
        raise ValueError("invalid checkpoint fields")
    natural(data["calls"], "calls")
    natural(data["replans"], "replans")
    if not isinstance(data["records"], dict) or not isinstance(data["attempts"], dict):
        raise ValueError("invalid checkpoint ledger")
    for key, value in data["attempts"].items():
        if not isinstance(key, str):
            raise ValueError("invalid attempt key")
        natural(value, "attempt count")
    if sum(data["attempts"].values()) != data["calls"]:
        raise ValueError("inconsistent checkpoint counters")
    if not isinstance(data["failed"], list) or any(not isinstance(key, str) or key not in data["attempts"] for key in data["failed"]):
        raise ValueError("invalid permanent failure ledger")
    for record in data["records"].values():
        if not isinstance(record, dict) or set(record) != {"signature", "output"} or not isinstance(record["signature"], str):
            raise ValueError("invalid checkpoint record")
    digest(data)
    return State(**data)


EVIDENCE = "Synthetic handbook: document summaries require a source quotation."


def extract(inputs: dict, args: dict, attempt: int) -> dict:
    return {"document_id": args["document_id"]}


def retrieve(inputs: dict, args: dict, attempt: int) -> dict:
    if attempt <= args["fail_first"]:
        raise TransientError("synthetic temporary source failure")
    return {"document_id": inputs["extract"]["document_id"], "source": args["source"], "text": args["text"]}


def draft(inputs: dict, args: dict, attempt: int) -> dict:
    return {"document_id": inputs["extract"]["document_id"], "evidence": inputs["source"]}


def check(inputs: dict, args: dict, attempt: int) -> bool:
    result = inputs["draft"]
    evidence = result["evidence"]
    return (result["document_id"] == args["document_id"] == evidence["document_id"]
            and evidence["text"] == EVIDENCE and evidence["source"] in {"primary", "backup"})


TOOLS = {"extract": extract, "retrieve": retrieve, "draft": draft, "check": check}


def make_plan(*, backup: bool = False, primary_available: bool = False,
              backup_available: bool = True, fail_first: int = 0,
              document_id: str = "DOC-001") -> tuple[Task, ...]:
    natural(fail_first, "fail_first")
    if any(type(v) is not bool for v in (backup, primary_available, backup_available)):
        raise ValueError("source flags must be booleans")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be nonempty")
    available = backup_available if backup else primary_available
    return (
        Task("extract", "extract", arguments={"document_id": document_id}),
        Task("source", "retrieve", ("extract",), {"source": "backup" if backup else "primary",
             "text": EVIDENCE if available else None, "fail_first": 0 if backup else fail_first}),
        Task("draft", "draft", ("extract", "source")),
        Task("check", "check", ("draft",), {"document_id": document_id}),
    )


def goal_achieved(state: State) -> bool:
    return state.records.get("check", {}).get("output") is True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-available", action="store_true")
    args = parser.parse_args()
    state = State()
    status = execute_plan(make_plan(primary_available=args.primary_available), TOOLS, state)
    print(json.dumps({"execution": status, "goal_achieved": goal_achieved(state),
                      "calls": state.calls, "state": asdict(state)}, indent=2))


if __name__ == "__main__":
    main()
