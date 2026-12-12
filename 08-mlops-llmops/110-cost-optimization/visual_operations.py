"""Simplified scheduling and bounded agent execution for the visual lab."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from visual_engine import inference_charge

SCHEDULERS = ("Sequential", "Static batch", "Continuous", "Managed async")


@dataclass(frozen=True)
class Schedule:
    arrival: np.ndarray
    start: np.ndarray
    end: np.ndarray
    work: np.ndarray
    slots: int
    setups: int
    task_costs: np.ndarray
    setup_times: tuple[float, ...]
    setup_cost: float

    def metrics(self, cutoff=None):
        latency = self.end - self.arrival
        done = self.end <= cutoff if cutoff is not None else np.ones(len(self.end), dtype=bool)
        horizon = self.end.max() if cutoff is None else cutoff
        wait = self.start[done] - self.arrival[done]
        active = np.minimum((horizon - self.start).clip(0), self.work)
        return {
            "throughput": float(done.sum() / horizon) if horizon > 0 else 0.0,
            "wait": float(wait.mean()) if wait.size else 0.0,
            "mean": float(latency[done].mean()) if done.any() else 0.0,
            "p95": float(np.quantile(latency[done], 0.95)) if done.any() else 0.0,
            "completion": float(horizon),
            "utilization": float(active.sum() / (horizon * self.slots)) if horizon > 0 else 0.0,
            "cost": float(self.task_costs[self.start <= horizon].sum()
                          + self.setup_cost * sum(t <= horizon for t in self.setup_times)),
            "completed": int(done.sum()),
        }


def scheduling_workload(count, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(1, count)), rng.integers(3, 22, count)


def schedule(arrivals, lengths, slots, mode, cfg):
    arrivals = np.asarray(arrivals, dtype=float)
    lengths = np.asarray(lengths)
    if (arrivals.ndim != 1 or not arrivals.size or arrivals.shape != lengths.shape
            or np.any(~np.isfinite(arrivals)) or np.any(arrivals < 0) or np.any(np.diff(arrivals) < 0)
            or lengths.dtype.kind not in "iu" or np.any(lengths <= 0) or type(slots) is not int or slots < 1):
        raise ValueError("provide sorted nonnegative arrivals, positive decode lengths and positive slots")
    if mode not in SCHEDULERS:
        raise ValueError(f"unknown scheduler {mode}")
    if mode == "Sequential":
        slots = 1
    ready = arrivals.copy()
    if mode == "Managed async":
        ready += cfg.batch_delay
    work = lengths * cfg.decode_step
    start = np.empty_like(arrivals)
    end = np.empty_like(arrivals)
    next_task = 0
    clock = 0.0
    setup_times = []
    n = len(arrivals)
    if mode == "Continuous":
        free = np.zeros(slots)
        while next_task < n:
            slot = int(np.argmin(free))
            clock = max(float(free[slot]), float(ready[next_task]))
            if np.all(free <= clock + 1e-12):
                setup_times.append(clock)
                clock += cfg.setup_seconds
                free[:] = clock
            clock = ceil((clock - 1e-12) / cfg.decode_step) * cfg.decode_step
            start[next_task] = clock
            free[slot] = end[next_task] = clock + work[next_task]
            next_task += 1
    else:
        while next_task < n:
            last = min(next_task + slots, n) - 1
            first_ready = max(clock, ready[next_task])
            launch = max(first_ready, min(ready[last], first_ready + cfg.batch_timeout))
            stop = min(next_task + slots, int(np.searchsorted(ready, launch, side="right")))
            segment = slice(next_task, stop)
            start[segment] = launch + cfg.setup_seconds
            end[segment] = start[segment] + work[segment].max()
            clock = end[stop - 1]
            setup_times.append(launch)
            next_task = stop
    token_bill = inference_charge(
        cfg.models[0], 300, lengths * 16, batch=mode == "Managed async", config=cfg,
    )
    # Setup overhead belongs to the scheduler; async rates are a separate tariff.
    return Schedule(arrivals, start, end, work, slots, len(setup_times), token_bill, tuple(setup_times), cfg.setup_cost)


@dataclass(frozen=True)
class AgentEvent:
    name: str
    cost: float
    seconds: float
    inp: int = 0
    out: int = 0
    reason: int = 0
    model: bool = False


def agent_trace(cfg, seed, bounded, *, iterations=None, retries=None):
    iterations = cfg.iterations if iterations is None else iterations
    retries = cfg.retry_limit if retries is None else retries
    if type(iterations) is not int or iterations <= 0 or type(retries) is not int or retries < 0:
        raise ValueError("agent iterations must be positive and retries must be nonnegative integers")
    events = []
    spent = 0.0

    def add(event):
        nonlocal spent
        if bounded and spent + event.cost > cfg.cap + 1e-12:
            events.append(AgentEvent(f"Budget stop before {event.name}", 0, 0))
            return False
        events.append(event)
        spent += event.cost
        return True

    def call(name, tier, inp, out):
        model = cfg.models[tier]
        cost = float(inference_charge(model, inp, out, reasoning=model.reason_tokens))
        return add(AgentEvent(name, cost, model.seconds, inp, out, model.reason_tokens, True))

    if not call("Plan", 0, 900, 140) or not add(AgentEvent("Retrieval", cfg.retrieval_cost, 0.12)):
        return events
    for step in range(iterations):
        rng = np.random.default_rng([seed, step, 0])
        answer_draw = rng.random()
        for attempt, draw in enumerate(rng.random(retries + 1)):
            failed = draw < cfg.tool_failure
            label = "Tool failure" if failed else "Tool success"
            if attempt:
                label += f" (retry {attempt})"
            if not add(AgentEvent(label, cfg.tool_cost, 0.25)):
                return events
            if not failed:
                break
        if not call("Reason over tool result", 1, 2_100, 170):
            return events
        accepted = not failed and answer_draw < cfg.agent_acceptance
        if not add(AgentEvent("Validation accepted" if accepted else "Validation rejected", cfg.validation_cost, 0.04)):
            return events
        if accepted:
            call("Final generation", 0, 850, 180)
            return events
    if cfg.fallback_limit and not call("Premium fallback", 2, 3_200, 310):
        return events
    if cfg.fallback_limit:
        repaired = np.random.default_rng([seed, 0, 1]).random() < cfg.models[2].quality[2]
        if not add(AgentEvent("Fallback accepted" if repaired else "Fallback rejected",
                              cfg.validation_cost, 0.06)):
            return events
        if repaired:
            call("Final generation", 0, 850, 180)
            return events
    events.append(AgentEvent("Controlled stop", 0, 0))
    return events
