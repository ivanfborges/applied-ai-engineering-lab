"""Deterministic discrete-event inference and synthetic traffic."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from random import Random
from statistics import fmean, quantiles


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival: float
    input_size: int
    service: float
    model_version: str = "synthetic-v1"


def workload(rate: float, horizon: float, service_rate: float, pattern: str, seed: int) -> list[Request]:
    """Generate work in seconds with separate arrival, size and service streams."""
    if any(not isfinite(x) or x <= 0 for x in (rate, horizon, service_rate)):
        raise ValueError("rates and horizon must be finite and positive")
    arrivals_rng, sizes_rng, service_rng = Random(seed), Random(seed + 1), Random(seed + 2)
    if pattern == "constant":
        arrivals = [i / rate for i in range(min(50_001, int(horizon * rate) + 1)) if i / rate < horizon]
    else:
        profiles = {
            "poisson": (1, 1, 1, 1, 1, 1),
            "bursty": (0.25, 0.25, 3, 0.25, 2, 0.25),
            "time-varying": (0, 0.6, 1.3, 3.6, 0.5, 0),
        }
        if pattern not in profiles:
            raise ValueError(f"unknown traffic distribution: {pattern}")
        arrivals = []
        for index, factor in enumerate(profiles[pattern]):
            if factor == 0:
                continue
            now = index * horizon / 6
            end = (index + 1) * horizon / 6
            while (now := now + arrivals_rng.expovariate(rate * factor)) < end:
                arrivals.append(now)
                if len(arrivals) > 50_000:
                    raise ValueError("visual workload exceeds 50,000 requests")
    if len(arrivals) > 50_000:
        raise ValueError("visual workload exceeds 50,000 requests")
    return [
        Request(i, arrival, sizes_rng.randint(128, 1024), service_rng.expovariate(service_rate))
        for i, arrival in enumerate(arrivals)
    ]


@dataclass(frozen=True)
class Policy:
    horizon: float
    workers: int = 1
    concurrency: int = 1
    queue_capacity: int | None = None
    defer_delay: float = 0
    batch_size: int = 1
    batch_delay: float = 0
    batch_overhead: float | None = None
    per_item: float = 0
    release_time: float = 0
    deadline: float | None = None
    failure: float = 0
    permanent_failure: float = 0
    retries: int = 0
    backoff: float = 0.5
    startup: float = 0
    model_load: float = 0
    max_workers: int | None = None
    scale_interval: float = 0.5
    scale_threshold: int = 1
    idle_timeout: float = 3

    def __post_init__(self) -> None:
        integers = (self.workers, self.concurrency, self.batch_size, self.retries, self.scale_threshold)
        if any(type(x) is not int for x in integers):
            raise ValueError("workers, concurrency, batch size, retries and threshold must be integers")
        if self.workers < 0 or min(self.concurrency, self.batch_size, self.scale_threshold) < 1 or self.retries < 0:
            raise ValueError("invalid worker, batch or retry configuration")
        if self.queue_capacity is not None and (type(self.queue_capacity) is not int or self.queue_capacity < 0):
            raise ValueError("queue capacity must be a nonnegative integer")
        if self.max_workers is not None and (
            type(self.max_workers) is not int or self.max_workers < max(1, self.workers)
        ):
            raise ValueError("max_workers must support the minimum worker count")
        if self.workers == 0 and self.max_workers is None:
            raise ValueError("zero initial workers requires autoscaling")
        times = (self.horizon, self.defer_delay, self.batch_delay, self.per_item, self.release_time,
                 self.backoff, self.startup, self.model_load, self.scale_interval, self.idle_timeout)
        if any(not isfinite(x) or x < 0 for x in times) or min(self.horizon, self.scale_interval) <= 0:
            raise ValueError("invalid event timing")
        if self.deadline is not None and (not isfinite(self.deadline) or self.deadline <= 0):
            raise ValueError("deadline must be finite and positive")
        if self.batch_overhead is not None and (
            not isfinite(self.batch_overhead) or self.batch_overhead < 0
            or self.batch_overhead + self.per_item <= 0
        ):
            raise ValueError("batch service must take positive time")
        if not (0 <= self.failure <= 1 and 0 <= self.permanent_failure <= 1):
            raise ValueError("failure probabilities must be in [0, 1]")


TERMINAL = {"completed", "rejected", "failed", "dead-lettered", "expired"}
EVENT_ORDER = {"finish": 0, "ready": 1, "expire": 2, "arrive": 3, "admit": 3, "wake": 4, "scale": 5}


@dataclass(frozen=True)
class Attempt:
    worker: int
    batch: int
    queued: float
    start: float
    finish: float
    cold: bool


@dataclass
class Trace:
    request: Request
    events: list[tuple[float, str]] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def status(self) -> str:
        return self.events[-1][1] if self.events else "new"

    @property
    def completion(self) -> float | None:
        return self.events[-1][0] if self.status == "completed" else None

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)


@dataclass
class Instance:
    since: float
    ready_at: float
    idle_since: float
    busy: int = 0
    used: bool = False
    stopped: float | None = None


@dataclass(frozen=True)
class Snapshot:
    time: float
    depth: int
    busy: int
    warm: int
    live: int
    completed: int
    rejected: int


@dataclass
class Run:
    traces: list[Trace]
    snapshots: list[Snapshot]
    instances: list[Instance]
    policy: Policy
    instance_events: list[tuple[float, int, str]]

    def metrics(self) -> dict:
        counts = Counter(row.status if row.status in TERMINAL else "unfinished" for row in self.traces)
        latencies = [row.completion - row.request.arrival for row in self.traces if row.completion is not None]
        horizon = self.policy.horizon
        provisioned = sum((w.stopped if w.stopped is not None else horizon) - w.since for w in self.instances)
        warm_seconds = sum(max(0, (w.stopped if w.stopped is not None else horizon) - w.ready_at)
                           for w in self.instances)
        busy_seconds = sum(
            (right.time - left.time) * left.busy
            for left, right in zip(self.snapshots, self.snapshots[1:])
        )
        starts_cold = sum(any(a.cold for a in row.attempts) for row in self.traces)
        waits = [row.attempts[0].start - row.request.arrival for row in self.traces if row.attempts]
        submitted = len(self.traces)
        return {
            "submitted": submitted, **{key: counts[key] for key in sorted(TERMINAL | {"unfinished"})},
            "throughput_per_s": len(latencies) / horizon,
            "mean_ms": fmean(latencies) * 1000 if latencies else None,
            "p95_ms": quantiles(latencies, n=100, method="inclusive")[94] * 1000
            if len(latencies) > 1 else latencies[0] * 1000 if latencies else None,
            "mean_first_start_ms": fmean(waits) * 1000 if waits else None,
            "peak_queue": max(sample.depth for sample in self.snapshots),
            "rejection_fraction": counts["rejected"] / submitted if submitted else 0,
            "completion_fraction": counts["completed"] / submitted if submitted else 0,
            "cold_requests": starts_cold,
            "retry_attempts": sum(row.retries for row in self.traces),
            "provisioned_s": provisioned,
            "busy_slot_s": busy_seconds,
            "idle_slot_s": max(0, warm_seconds * self.policy.concurrency - busy_seconds),
            "warm_slot_utilization": busy_seconds / (warm_seconds * self.policy.concurrency) if warm_seconds else 0,
        }


class Simulator:
    """FIFO with bounded admission, one deferral, batch slots and optional scaling."""

    def __init__(self, requests: list[Request], policy: Policy, seed: int):
        self.p = policy
        self.seed = seed
        self.traces = {row.request_id: Trace(row) for row in requests}
        if len(self.traces) != len(requests) or any(
            not (0 <= row.arrival < policy.horizon and isfinite(row.service) and row.service > 0)
            for row in requests
        ):
            raise ValueError("requests need unique IDs, in-window arrivals and positive service")
        self.events = []
        self.order = count()
        self.batch_ids = count()
        self.queue = deque()
        self.instances = []
        self.live = set()
        self.instance_events = []
        self.snapshots = []
        self.completed = self.rejected = 0
        self.now = 0.0
        for row in requests:
            self._push(row.arrival, "arrive", row.request_id)
        for _ in range(policy.workers):
            self._create_instance(warm=True)
        if policy.max_workers is not None:
            self._push(policy.scale_interval, "scale")
        self._push(policy.horizon, "wake")

    def _push(self, when, event, payload=None):
        if when <= self.p.horizon:
            heappush(self.events, (when, EVENT_ORDER[event], next(self.order), event, payload))

    def _set(self, request_id, status):
        self.traces[request_id].events.append((self.now, status))
        self.completed += status == "completed"
        self.rejected += status == "rejected"

    def _create_instance(self, *, warm=False):
        ready = self.now if warm else self.now + self.p.startup + self.p.model_load
        worker = len(self.instances)
        self.instances.append(Instance(self.now, ready, ready, used=warm))
        self.live.add(worker)
        self.instance_events.append((self.now, worker, "warm" if warm else "starting"))
        if not warm:
            self._push(self.now + self.p.startup, "ready", (worker, "loading"))
            self._push(ready, "ready", (worker, "warm"))

    def _free_worker(self):
        return min(
            (i for i in self.live if self.instances[i].ready_at <= self.now
             and self.instances[i].busy < self.p.concurrency),
            key=lambda i: (self.instances[i].busy, i),
            default=None,
        )

    def _admit(self, request_id, *, can_defer):
        trace = self.traces[request_id]
        if trace.status in TERMINAL:
            return
        room = self.p.queue_capacity is None or len(self.queue) < self.p.queue_capacity
        direct = not self.queue and self.p.batch_size == 1 and self._free_worker() is not None
        if room or direct:
            self.queue.append((request_id, self.now))
            self._set(request_id, "pending")
            self._push(self.now + self.p.batch_delay, "wake")
            self._dispatch()
        elif can_defer and self.p.defer_delay:
            self._set(request_id, "deferred")
            self._push(self.now + self.p.defer_delay, "admit", request_id)
        else:
            self._set(request_id, "rejected")

    def _dispatch(self):
        while self.queue:
            worker = self._free_worker()
            if worker is None:
                return
            if len(self.queue) < self.p.batch_size and self.now < self.queue[0][1] + self.p.batch_delay:
                return
            batch = [self.queue.popleft() for _ in range(min(self.p.batch_size, len(self.queue)))]
            if self.p.batch_overhead is None:
                duration = max(self.traces[i].request.service for i, _ in batch)
            else:
                duration = self.p.batch_overhead + self.p.per_item * len(batch)
            finish = self.now + duration
            instance = self.instances[worker]
            batch_id = next(self.batch_ids)
            for request_id, queued in batch:
                trace = self.traces[request_id]
                cold = not instance.used and trace.request.arrival < instance.ready_at
                trace.attempts.append(Attempt(worker, batch_id, queued, self.now, finish, cold))
                self._set(request_id, "running")
            instance.used = True
            instance.busy += 1
            self._push(finish, "finish", (worker, batch))

    def _finish(self, worker, batch):
        instance = self.instances[worker]
        instance.busy -= 1
        if instance.busy == 0:
            instance.idle_since = self.now
        for request_id, _ in batch:
            trace = self.traces[request_id]
            if trace.status in TERMINAL:
                continue
            attempt = len(trace.attempts)
            key = self.seed * 1_000_003 + request_id * 2_125_189
            permanent = Random(key).random() < self.p.permanent_failure
            random = Random(key + attempt)
            if permanent:
                self._set(request_id, "failed")
            elif random.random() >= self.p.failure:
                self._set(request_id, "completed")
            elif attempt > self.p.retries:
                self._set(request_id, "dead-lettered")
            else:
                self._set(request_id, "retrying")
                delay = self.p.backoff * 2 ** (attempt - 1) * random.uniform(0.75, 1.25)
                self._push(self.now + delay, "admit", request_id)

    def _scale(self):
        if len(self.queue) >= self.p.scale_threshold and self._free_worker() is None:
            if len(self.live) < self.p.max_workers:
                self._create_instance()
        elif not self.queue and len(self.live) > self.p.workers:
            idle = [
                i for i in self.live if self.instances[i].busy == 0
                and self.now - self.instances[i].idle_since >= self.p.idle_timeout
            ]
            if idle:
                worker = min(idle)
                self.live.remove(worker)
                self.instances[worker].stopped = self.now
                self.instance_events.append((self.now, worker, "stopped"))
        self._push(self.now + self.p.scale_interval, "scale")

    def _event(self, event, payload):
        if event == "arrive":
            if self.p.deadline is not None:
                self._push(self.now + self.p.deadline, "expire", payload)
            if self.now < self.p.release_time:
                self._set(payload, "collected")
                self._push(self.p.release_time, "admit", payload)
            else:
                self._admit(payload, can_defer=True)
        elif event == "admit":
            self._admit(payload, can_defer=False)
        elif event == "finish":
            self._finish(*payload)
        elif event == "expire" and self.traces[payload].status not in TERMINAL:
            self._set(payload, "expired")
            self.queue = deque((i, queued) for i, queued in self.queue if i != payload)
        elif event == "ready":
            worker, state = payload
            self.instance_events.append((self.now, worker, state))
        elif event == "scale":
            self._scale()

    def run(self) -> Run:
        while self.events:
            self.now = self.events[0][0]
            while self.events and self.events[0][0] == self.now:
                _, _, _, event, payload = heappop(self.events)
                self._event(event, payload)
            self._dispatch()
            self.snapshots.append(Snapshot(
                self.now, len(self.queue), sum(self.instances[i].busy for i in self.live),
                sum(self.instances[i].ready_at <= self.now for i in self.live), len(self.live),
                self.completed, self.rejected,
            ))
        if self.snapshots[0].time > 0:
            self.snapshots.insert(0, Snapshot(0, 0, 0, self.p.workers, self.p.workers, 0, 0))
        return Run(list(self.traces.values()), self.snapshots, self.instances, self.p, self.instance_events)


def simulate(requests: list[Request], policy: Policy, seed: int) -> Run:
    return Simulator(requests, policy, seed).run()


def cost_per_success(total: float, completed: int) -> float | None:
    if not isfinite(total) or total < 0 or type(completed) is not int or completed < 0:
        raise ValueError("cost and count must be nonnegative")
    return total / completed if completed else None
