"""Deterministic role collaboration over a fictional policy, without LLMs."""

from dataclasses import asdict, dataclass
import json
import re
from typing import Callable


SOURCE = "synthetic-policy-v1"
RATE_BPS = 1000  # Fictional 10% rate; basis points avoid binary float money.


def nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Task:
    task_id: str
    query: str
    kind: str
    amount_cents: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be nonempty")
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be nonempty")
        if self.kind not in ("research", "calculation"):
            raise ValueError("kind must be research or calculation")
        nonnegative_int(self.amount_cents, "amount_cents")


@dataclass(frozen=True)
class Candidate:
    task_id: str
    role: str
    source_id: str
    rate_bps: int
    amount_cents: int | None = None
    penalty_cents: int | None = None

    def __post_init__(self) -> None:
        for name in ("task_id", "role", "source_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonempty text")
        nonnegative_int(self.rate_bps, "rate_bps")
        for name in ("amount_cents", "penalty_cents"):
            value = getattr(self, name)
            if value is not None:
                nonnegative_int(value, name)


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    feedback: tuple[str, ...]


@dataclass(frozen=True)
class Event:
    role: str
    attempt: int
    candidate: Candidate | None
    verdict: Verdict


@dataclass(frozen=True)
class Run:
    status: str
    calls: int
    history: tuple[Event, ...]
    output: Candidate | None


class WorkerUnavailable(RuntimeError):
    """An expected synthetic dependency failure; no real service is contacted."""


Worker = Callable[[Task, Candidate | None, tuple[str, ...]], Candidate]


def penalty_cents(amount_cents: int, rate_bps: int) -> int:
    """Round a nonnegative synthetic charge to cents, half up."""
    nonnegative_int(amount_cents, "amount_cents")
    nonnegative_int(rate_bps, "rate_bps")
    if rate_bps > 10_000:
        raise ValueError("rate_bps must be at most 10000")
    return (amount_cents * rate_bps + 5000) // 10_000


def route(task: Task) -> str | None:
    """Narrow lexical router; calculate takes precedence and unknown intent abstains."""
    words = set(re.findall(r"[a-z]+", task.query.lower()))
    research = bool(words & {"research", "policy"})
    calculation = "calculate" in words
    if calculation:
        return "calculation"
    return "research" if research else None


def research_worker(task: Task, evidence: Candidate | None,
                    feedback: tuple[str, ...]) -> Candidate:
    return Candidate(task.task_id, "research", SOURCE, RATE_BPS)


def calculation_worker(task: Task, evidence: Candidate | None,
                       feedback: tuple[str, ...]) -> Candidate:
    if evidence is None:
        raise ValueError("calculation requires approved policy evidence")
    # Fault injection is intentional: the first attempt uses 15%, then repairs.
    rate = evidence.rate_bps if feedback else 1500
    return Candidate(task.task_id, "calculation", evidence.source_id, rate,
                     task.amount_cents, penalty_cents(task.amount_cents, rate))


def critique(task: Task, role: str, candidate: Candidate,
             evidence: Candidate | None) -> Verdict:
    """Check against the application-owned fixture, never worker self-approval."""
    if not isinstance(candidate, Candidate):
        raise ValueError("worker must return Candidate")
    errors = []
    if candidate.task_id != task.task_id or candidate.role != role:
        errors.append("task or role mismatch")
    if candidate.source_id != SOURCE:
        errors.append("unknown policy source")
    if type(candidate.rate_bps) is not int or candidate.rate_bps != RATE_BPS:
        errors.append("rate must match the authoritative synthetic policy")
    if role == "research":
        if candidate.amount_cents is not None or candidate.penalty_cents is not None:
            errors.append("research must not supply a calculation")
    elif role == "calculation":
        if evidence is None or not critique(task, "research", evidence, None).accepted:
            errors.append("approved policy evidence is required")
        if type(candidate.amount_cents) is not int or candidate.amount_cents != task.amount_cents:
            errors.append("amount must match the task")
        if (type(candidate.penalty_cents) is not int
                or candidate.penalty_cents != penalty_cents(task.amount_cents, RATE_BPS)):
            errors.append("penalty must match independent recomputation")
    else:
        raise ValueError("unknown critic role")
    return Verdict(not errors, tuple(errors))


def supervise(task: Task, *, max_calls: int = 4, max_attempts: int = 2,
              router: Callable[[Task], str | None] = route,
              research: Worker = research_worker,
              calculation: Worker = calculation_worker) -> Run:
    """Execute serial dependencies; only accepted artifacts cross role boundaries."""
    nonnegative_int(max_calls, "max_calls")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    selected = router(task)
    if selected is None:
        return Run("unroutable", 0, (), None)
    if selected != task.kind:
        return Run("route_mismatch", 0, (), None)
    roles = ("research", "calculation") if selected == "calculation" else ("research",)
    workers = {"research": research, "calculation": calculation}
    evidence = None
    history: list[Event] = []
    calls = 0
    output = None
    for role in roles:
        feedback: tuple[str, ...] = ()
        seen: set[Candidate] = set()
        for attempt in range(1, max_attempts + 1):
            if calls >= max_calls:
                return Run("call_budget_exhausted", calls, tuple(history), None)
            calls += 1
            try:
                candidate = workers[role](task, evidence, feedback)
            except WorkerUnavailable:
                feedback = ("worker unavailable",)
                history.append(Event(role, attempt, None, Verdict(False, feedback)))
                continue
            verdict = critique(task, role, candidate, evidence)
            history.append(Event(role, attempt, candidate, verdict))
            if verdict.accepted:
                output = candidate
                if role == "research":
                    evidence = candidate
                break
            if candidate in seen:
                return Run("repeated_candidate", calls, tuple(history), None)
            seen.add(candidate)
            feedback = verdict.feedback
        else:
            return Run("attempt_budget_exhausted", calls, tuple(history), None)
    return Run("accepted", calls, tuple(history), output)


def main() -> None:
    cases = {
        "research": (Task("research-1", "Research policy", "research"), {}),
        "repair": (Task("calc-1", "Calculate charge", "calculation", 100_000), {}),
        "unknown_word": (Task("calc-2", "Compute charge", "calculation", 100_000), {}),
        "wrong_route": (Task("calc-3", "Research policy", "calculation", 100_000), {}),
        "one_attempt": (Task("calc-4", "Calculate charge", "calculation", 100_000),
                        {"max_attempts": 1}),
        "two_calls": (Task("calc-5", "Calculate charge", "calculation", 100_000),
                      {"max_calls": 2}),
    }
    for name, (task, settings) in cases.items():
        print(json.dumps({"case": name, **asdict(supervise(task, **settings))}, sort_keys=True))


if __name__ == "__main__":
    main()
