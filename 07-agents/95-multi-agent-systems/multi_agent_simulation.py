"""Synthetic execution engines: state, routing, DAG scheduling and cost replay."""

from dataclasses import asdict, dataclass
from math import isfinite

import networkx as nx
import numpy as np
import pandas as pd

from from_scratch import majority_probability, probability
from multi_agent_math import (TASK_NAMES, TASK_WEIGHTS, WORKER_SUCCESS,
                              critic_probabilities, pareto_mask, positive_int,
                              pipeline_probability, routing_matrix, routing_success, wilson_interval)


STATE_COLORS = {"idle": "#CBD5E1", "running": "#0072B2", "completed": "#009E73",
                "rejected": "#D55E00", "revised": "#CC79A7", "escalated": "#E69F00"}
NODES = ("User", "Supervisor", "Router", "Research", "Analysis", "Calculation",
         "Critic", "Final response", "Human review")


@dataclass(frozen=True)
class Snapshot:
    step: int
    state: str
    sender: str
    receiver: str
    explanation: str
    calls: int
    revisions_left: int
    tokens: int
    completed: tuple[str, ...]
    artifacts: tuple[tuple[str, str], ...]
    states: tuple[tuple[str, str], ...]
    reason: str = ""


def supervisor_story(mode: str = "success", revision_budget: int = 1) -> list[Snapshot]:
    """Run actual mock work; snapshots are emitted from decisions and stored artifacts.

    A revision budget counts additional calculation attempts, not the initial one.
    The critic reads the authoritative fixture. Escalation is a local terminal state.
    """
    if mode not in ("success", "recoverable", "repeated", "exhausted"):
        raise ValueError("unknown story mode")
    if type(revision_budget) is not int or not 0 <= revision_budget <= 20:
        raise ValueError("revision_budget must be an integer from 0 to 20")
    states = {node: "idle" for node in NODES}
    artifacts: dict[str, str] = {}
    completed: list[str] = []
    history = []
    calls = tokens = revisions = 0

    def emit(state, sender, receiver, explanation, status="running", reason=""):
        states[receiver] = status
        history.append(Snapshot(len(history), state, sender, receiver, explanation,
                                calls, revision_budget - revisions, tokens,
                                tuple(completed), tuple(artifacts.items()),
                                tuple(states.items()), reason))

    emit("RECEIVED", "User", "Supervisor", "Task T95: assess 100,000 synthetic cents at the policy rate")
    emit("PLANNING", "Supervisor", "Supervisor", "Plan dependencies: research -> analysis -> calculation -> validation")
    emit("ROUTING", "Supervisor", "Router", "Select research, analysis and calculation roles")
    states["Router"] = "completed"
    emit("EXECUTING", "Supervisor", "Research", "Retrieve the fictional 10% policy")
    calls += 1
    tokens += 450
    artifacts["policy"] = "synthetic-policy-v1; rate_bps=1000"
    completed.append("research")
    states["Research"] = "completed"
    emit("EXECUTING", "Research", "Supervisor", "Return structured policy evidence")
    emit("EXECUTING", "Supervisor", "Analysis", "Extract the synthetic amount; bind task and source")
    calls += 1
    tokens += 550
    artifacts["analysis"] = "amount_cents=100000; source=synthetic-policy-v1"
    completed.append("analysis")
    states["Analysis"] = "completed"
    emit("EXECUTING", "Analysis", "Supervisor", "Return structured amount and provenance")
    seen = set()
    for attempt in range(revision_budget + 1):
        emit("EXECUTING", "Supervisor", "Calculation", f"Calculation attempt {attempt + 1}")
        calls += 1
        tokens += 600
        # Only the targeted worker changes; the accepted research/analysis persist.
        wrong = mode in ("repeated", "exhausted") or (mode == "recoverable" and attempt == 0)
        rate = (1500 + attempt * 100 if mode == "exhausted" else 1500) if wrong else 1000
        value = (100_000 * rate + 5000) // 10_000
        artifacts["calculation"] = f"rate_bps={rate}; penalty_cents={value}"
        states["Calculation"] = "completed" if not wrong else "rejected"
        emit("AGGREGATING", "Calculation", "Supervisor", f"Aggregate policy, amount and proposed charge={value} cents")
        calls += 1
        tokens += 500
        emit("VALIDATING", "Supervisor", "Critic", "Critic recomputes 100000 * 1000 / 10000 = 10000 cents")
        if rate == 1000 and value == 10_000:
            states["Critic"] = "completed"
            completed.append("calculation")
            emit("VALIDATING", "Critic", "Supervisor", "All mandatory fixture checks passed", "completed")
            emit("COMPLETED", "Supervisor", "Final response", "Return validated 10000 cents; stop", "completed", "accepted")
            return history
        states["Critic"] = "rejected"
        emit("VALIDATING", "Critic", "Supervisor", f"Reject {value} cents: policy requires 10000", "rejected")
        fingerprint = artifacts["calculation"]
        reason = "repeated_state" if fingerprint in seen else "revision_budget_exhausted"
        if fingerprint in seen or attempt == revision_budget:
            emit("FAILED", "Supervisor", "Supervisor", "No approved final result is available", "rejected", reason)
            emit("HUMAN_REVIEW", "Supervisor", "Human review", f"Local escalation state: {reason}", "escalated", reason)
            return history
        seen.add(fingerprint)
        revisions += 1
        states["Calculation"] = "revised"
        emit("REVISING", "Supervisor", "Calculation", "Targeted correction: use approved rate 1000 bps", "revised")
    raise AssertionError("bounded loop must terminate")


def routing_simulation(error: float = 0.25, n_tasks: int = 100_000, seed: int = 42,
                       reroute: bool = True, detection: float = 0.8) -> tuple[pd.DataFrame, dict]:
    positive_int(n_tasks, "n_tasks")
    probability(detection, "detection")
    expected = routing_success(error, reroute, detection)
    rng = np.random.default_rng(seed)
    truth = rng.choice(3, size=n_tasks, p=TASK_WEIGHTS)
    probabilities = routing_matrix(error)[truth]
    selected = (rng.random(n_tasks)[:, None] > probabilities.cumsum(axis=1)).sum(axis=1)
    initial = selected.copy()
    corrected = (selected != truth) & (rng.random(n_tasks) < detection) & reroute
    selected[corrected] = truth[corrected]
    success = rng.random(n_tasks) < WORKER_SUCCESS[truth, selected]
    data = pd.DataFrame({"task_type": truth, "initial_worker": initial, "final_worker": selected,
                         "rerouted": corrected, "success": success, "human_review": ~success})
    low, high = wilson_interval(int(success.sum()), n_tasks)
    return data, {"expected": expected, "observed": float(success.mean()),
                  "ci_low": low, "ci_high": high, "reroute_rate": float(corrected.mean()),
                  "escalation_rate": float((~success).mean()), "n_tasks": n_tasks}


def critic_simulation(q: float = 0.7, alpha: float = 0.2, beta: float = 0.1,
                      n_tasks: int = 100_000, seed: int = 42) -> pd.DataFrame:
    critic_probabilities(q, alpha, beta)
    positive_int(n_tasks, "n_tasks")
    rng = np.random.default_rng(seed)
    correct = rng.random(n_tasks) < q
    accepted = rng.random(n_tasks) < np.where(correct, 1 - beta, alpha)
    return pd.DataFrame({"correct": correct, "accepted": accepted})


def pipeline_simulation(p: float, stages: int, attempts: int, n_tasks: int = 100_000,
                         seed: int = 42) -> dict:
    expected = pipeline_probability(p, stages, attempts)
    positive_int(n_tasks, "n_tasks")
    rng = np.random.default_rng(seed)
    active = np.ones(n_tasks, dtype=bool)
    issued = np.zeros(n_tasks, dtype=np.int64)
    for _ in range(stages):
        waiting = active.copy()
        completed = np.zeros(n_tasks, dtype=bool)
        for _ in range(attempts):
            issued[waiting] += 1
            success = waiting & (rng.random(n_tasks) < p)
            completed |= success
            waiting &= ~success
        active &= completed
    count = int(active.sum())
    low, high = wilson_interval(count, n_tasks)
    return {"reliability": p, "stages": stages, "attempts": attempts, "n_tasks": n_tasks,
            "observed": count/n_tasks, "expected": expected, "ci_low": low, "ci_high": high,
            "mean_issued_attempts": float(issued.mean())}


@dataclass(frozen=True)
class Job:
    name: str
    duration: float
    dependencies: tuple[str, ...] = ()
    overhead: bool = False


def job_graph(jobs: tuple[Job, ...]) -> nx.DiGraph:
    if not jobs or len({j.name for j in jobs}) != len(jobs):
        raise ValueError("jobs must have unique names and be nonempty")
    names = {j.name for j in jobs}
    graph = nx.DiGraph()
    for job in jobs:
        if not job.name or not isfinite(job.duration) or job.duration <= 0:
            raise ValueError("job names and positive finite durations are required")
        if not set(job.dependencies) <= names:
            raise ValueError("every dependency must name an existing job")
        graph.add_node(job.name, duration=job.duration)
        graph.add_edges_from((dep, job.name) for dep in job.dependencies)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("dependencies must form a DAG")
    return graph


def critical_path(jobs: tuple[Job, ...]) -> tuple[float, tuple[str, ...]]:
    graph = job_graph(jobs)
    lengths = {}
    paths = {}
    for node in nx.topological_sort(graph):
        parent = max(graph.predecessors(node), key=lambda p: lengths[p], default=None)
        lengths[node] = graph.nodes[node]["duration"] + (lengths[parent] if parent else 0)
        paths[node] = (*paths[parent], node) if parent else (node,)
    end = max(lengths, key=lengths.get)
    return lengths[end], paths[end]


def schedule(jobs: tuple[Job, ...], concurrency: int = 2) -> tuple[pd.DataFrame, dict]:
    """Nonpreemptive list scheduling; input-order ties and lowest free slot win."""
    positive_int(concurrency, "concurrency")
    job_graph(jobs)
    pending = list(jobs)
    running: dict[int, tuple[Job, float]] = {}
    finished = {}
    rows = []
    time = 0.0
    while pending or running:
        for slot, (job, end) in list(running.items()):
            if end <= time + 1e-10:
                finished[job.name] = end
                del running[slot]
        for job in pending[:]:
            if len(running) == concurrency:
                break
            if all(dep in finished for dep in job.dependencies):
                slot = next(s for s in range(concurrency) if s not in running)
                ready_at = max((finished[d] for d in job.dependencies), default=0.0)
                end = time + job.duration
                running[slot] = (job, end)
                pending.remove(job)
                rows.append({"task": job.name, "slot": slot, "start": time, "end": end,
                             "duration": job.duration, "ready_at": ready_at,
                             "resource_wait": time - ready_at, "overhead": job.overhead})
        if running:
            time = min(end for _, end in running.values())
        elif pending:
            raise AssertionError("validated DAG must have a ready job")
    work = sum(j.duration for j in jobs)
    makespan = max(finished.values())
    path_length, path = critical_path(jobs)
    return pd.DataFrame(rows), {"makespan": makespan, "total_work": work,
                                "idle_slot_seconds": concurrency * makespan - work,
                                "speedup": work / makespan, "critical_path": path_length,
                                "critical_tasks": path, "concurrency": concurrency,
                                "overhead_work": sum(j.duration for j in jobs if j.overhead)}


def workflow_jobs(dependencies: bool = True, overhead: bool = True) -> tuple[Job, ...]:
    prefix = (Job("Supervisor", 0.6, (), True),) if overhead else ()
    root = ("Supervisor",) if overhead else ()
    if dependencies:
        work = (Job("Research", 3.0, root), Job("Calculation", 2.0, root),
                Job("Analysis", 4.0, ("Research", "Calculation")),
                Job("Draft", 2.0, ("Analysis",)))
        leaves = ("Draft",)
    else:
        work = (Job("Research", 3.0, root), Job("Calculation", 2.0, root),
                Job("Analysis", 5.0, root))
        leaves = tuple(j.name for j in work)
    return prefix + work + ((Job("Aggregate", 0.4, leaves, True),) if overhead else ())


@dataclass(frozen=True)
class TradeConfig:
    input_tokens: int = 800
    output_tokens: int = 200
    input_price: float = 0.000002
    output_price: float = 0.000006
    tool_cost: float = 0.0005
    worker_seconds: float = 2.0
    routing_seconds: float = 0.3
    overhead_seconds: float = 0.2
    generator_accuracy: float = 0.8
    alpha: float = 0.2
    beta: float = 0.1
    shared_probability: float = 0.5
    attempts: int = 3
    voters: int = 5
    concurrency: int = 5
    routing_error: float = 0.2
    lognormal_sigma: float = 0.25

    def __post_init__(self):
        for name in ("input_tokens", "output_tokens", "attempts", "voters", "concurrency"):
            positive_int(getattr(self, name), name)
        if self.attempts > 20 or self.voters > 31 or self.voters % 2 == 0:
            raise ValueError("attempts <=20 and odd voters <=31 are required")
        for name in ("input_price", "output_price", "tool_cost", "worker_seconds",
                     "routing_seconds", "overhead_seconds", "lognormal_sigma"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("generator_accuracy", "alpha", "beta", "shared_probability", "routing_error"):
            probability(getattr(self, name), name)


def tradeoffs(config: TradeConfig = TradeConfig(), n_tasks: int = 100_000,
              seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Replay explicit Bernoulli quality and lognormal call-duration assumptions.

    All issued calls, including failed attempts, are charged. A tool cost is
    charged per generator/worker call; control and critic calls have token cost only.
    Model-call tokens are identical for every role as a disclosed simplification.
    """
    positive_int(n_tasks, "n_tasks")
    rng = np.random.default_rng(seed)
    p = config.generator_accuracy
    unit = config.input_tokens * config.input_price + config.output_tokens * config.output_price
    rows = []
    acceptance = critic_probabilities(p, config.alpha, config.beta)

    def durations(shape):
        sigma = config.lognormal_sigma
        return rng.lognormal(-sigma * sigma / 2, sigma, size=shape) * config.worker_seconds

    for family in ("Single agent", "Router", "Supervisor-worker", "Generator-critic",
                   "Parallel voting", "Bounded refinement"):
        calls = np.ones(n_tasks)
        workers = np.ones(n_tasks)
        escalated = np.zeros(n_tasks, dtype=bool)
        if family == "Single agent":
            success = rng.random(n_tasks) < p
            latency = durations(n_tasks)
            expected = p
        elif family == "Router":
            routing, result = routing_simulation(config.routing_error, n_tasks, seed, reroute=False)
            expected = result["expected"]
            success = routing.success.to_numpy()
            calls += 1
            latency = durations(n_tasks) + config.routing_seconds + config.overhead_seconds
        elif family == "Supervisor-worker":
            # All three independent mandatory subtask results must be correct.
            outcomes = rng.random((n_tasks, 3)) < p
            success = outcomes.all(axis=1)
            expected = p**3
            calls += 4  # 3 workers + supervisor + aggregation = 5 total calls.
            workers *= 3
            worker_times = durations((n_tasks, 3))
            slot_times = np.zeros((n_tasks, min(config.concurrency, 3)))
            for i in range(3):
                slots = np.argmin(slot_times, axis=1)
                slot_times[np.arange(n_tasks), slots] += worker_times[:, i]
            latency = slot_times.max(axis=1) + 2 * config.overhead_seconds
        elif family == "Parallel voting":
            outcomes = rng.random((n_tasks, config.voters)) < p
            shared = rng.random(n_tasks) < config.shared_probability
            outcome = rng.random(n_tasks) < p
            outcomes[shared] = outcome[shared, None]
            success = outcomes.sum(axis=1) > config.voters // 2
            expected = majority_probability(p, config.voters, config.shared_probability)
            calls *= config.voters + 1  # Voters plus aggregator.
            workers *= config.voters
            times = durations((n_tasks, config.voters))
            slot_times = np.zeros((n_tasks, min(config.concurrency, config.voters)))
            for i in range(config.voters):
                slots = np.argmin(slot_times, axis=1)
                slot_times[np.arange(n_tasks), slots] += times[:, i]
            latency = slot_times.max(axis=1) + config.overhead_seconds
        else:
            budget = config.attempts if family == "Bounded refinement" else 1
            calls[:] = 0
            workers[:] = 0
            latency = np.zeros(n_tasks)
            success = np.zeros(n_tasks, dtype=bool)
            active = np.ones(n_tasks, dtype=bool)
            for _ in range(budget):
                correct = rng.random(n_tasks) < p
                accepted = rng.random(n_tasks) < np.where(correct, 1 - config.beta, config.alpha)
                calls[active] += 2
                workers[active] += 1
                latency[active] += durations(n_tasks)[active] + config.overhead_seconds
                success[active & accepted] = correct[active & accepted]
                active &= ~accepted
            escalated = active
            coverage = acceptance["coverage"]
            expected = (acceptance["cells"][0, 0] * sum((1 - coverage)**i for i in range(budget)))
        cost = calls * unit + workers * config.tool_cost
        lower, upper = wilson_interval(int(success.sum()), n_tasks)
        rows.append({"family": family, "expected_cost": float(cost.mean()),
                     "cost_per_success": float(cost.sum() / success.sum()) if success.any() else None,
                     "success_rate": float(success.mean()), "expected_success": float(expected),
                     "ci_low": lower, "ci_high": upper, "mean_latency": float(latency.mean()),
                     "p95_latency": float(np.quantile(latency, 0.95)), "mean_calls": float(calls.mean()),
                     "escalation_rate": float(escalated.mean()), "n_tasks": n_tasks})
    data = pd.DataFrame(rows)
    data["pareto"] = pareto_mask(data.expected_cost.to_numpy(), data.mean_latency.to_numpy(),
                                 data.success_rate.to_numpy())
    return data, asdict(config)
