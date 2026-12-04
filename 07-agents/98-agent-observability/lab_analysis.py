"""Population accounting, sampling estimators and three-objective Pareto checks."""

from collections import Counter
from dataclasses import replace
import math
from typing import Iterable

import numpy as np
import pandas as pd

from simulator import AgentConfig, TaskScenario, TaskTrace, TelemetrySpan, scenarios, simulate


def task_record(trace: TaskTrace) -> dict:
    leaves = [s for s in trace.spans if not s.container]
    tools = [s for s in leaves if s.operation_type == "tool"]
    costs = Counter()
    durations = Counter()
    for span in leaves:
        costs[span.operation_type] += span.estimated_cost_usd
        durations[span.operation_type] += span.duration_ms
    return {
        "task_id": trace.task_id, "configuration": trace.agent_configuration["name"],
        "complexity": trace.complexity, "latency_ms": trace.root.duration_ms,
        "operational_success": trace.operational_success,
        "semantic_success": trace.semantic_success, "task_success": trace.task_success,
        "human_assisted": trace.human_assisted, "termination_reason": trace.termination_reason,
        "iterations": trace.iterations, "tool_attempts": len(tools),
        "tool_errors": sum(s.operational_status == "ERROR" for s in tools),
        "retried": any(s.attempt_number > 1 for s in tools),
        "input_tokens": sum(s.input_tokens for s in leaves),
        "output_tokens": sum(s.output_tokens for s in leaves),
        "cost_usd": math.fsum(s.estimated_cost_usd for s in leaves),
        **{f"cost_{kind}": costs[kind] for kind in
           ("model", "retrieval", "tool", "human", "orchestration")},
        **{f"work_ms_{kind}": durations[kind] for kind in
           ("model", "retrieval", "tool", "retry", "queue", "validation", "human")},
    }


def population(config: AgentConfig, matched: Iterable[TaskScenario]) -> pd.DataFrame:
    return pd.DataFrame([task_record(simulate(config, task)) for task in matched])


def aggregate(frame: pd.DataFrame) -> dict:
    if frame.empty:
        raise ValueError("population must not be empty")
    n = len(frame)
    successes = int(frame.task_success.sum())
    attempts = int(frame.tool_attempts.sum())
    cost = float(frame.cost_usd.sum())
    return {
        "tasks": n, "operational_success_rate": float(frame.operational_success.mean()),
        "semantic_success_rate": float(frame.semantic_success.mean()),
        "task_success_rate": successes / n,
        "automated_successes": int((frame.task_success & ~frame.human_assisted).sum()),
        "human_assisted_successes": int((frame.task_success & frame.human_assisted).sum()),
        "mean_latency_ms": float(frame.latency_ms.mean()),
        **{f"p{p}_ms": float(np.percentile(frame.latency_ms, p, method="inverted_cdf")) for p in (50, 95, 99)},
        "input_tokens": int(frame.input_tokens.sum()), "output_tokens": int(frame.output_tokens.sum()),
        "mean_tokens": float((frame.input_tokens + frame.output_tokens).mean()),
        "cost_usd": cost, "mean_cost_usd": cost / n,
        "cost_per_success_usd": cost / successes if successes else None,
        "tool_error_rate": float(frame.tool_errors.sum()) / attempts if attempts else None,
        "retry_rate": float(frame.retried.mean()),
        "termination_reasons": {str(k): int(v) for k, v in frame.termination_reason.value_counts().items()},
    }


def pareto_mask(cost: Iterable[float], latency: Iterable[float], success: Iterable[float]) -> np.ndarray:
    """Minimize cost/latency and maximize success; equal points do not dominate."""
    points = np.column_stack([list(cost), list(latency), -np.asarray(list(success))]).astype(float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Pareto inputs must be equal-length finite vectors")
    if (points[:, :2] < 0).any() or (points[:, 2] > 0).any() or (points[:, 2] < -1).any():
        raise ValueError("invalid objective values")
    return np.array([not np.any(np.all(points <= point, axis=1) & np.any(points < point, axis=1))
                     for point in points], dtype=bool)


def configuration_landscape(seed: int, count: int, tasks: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    matched = scenarios(tasks, seed + 11)
    records = []
    for i in range(count):
        config = AgentConfig(
            name=f"config-{i:03d}", input_price=float(rng.choice([0.5, 2, 6])),
            output_price=float(rng.choice([2, 8, 15])),
            semantic_quality=float(rng.uniform(0.72, 0.98)), retries=int(rng.integers(0, 4)),
            tool_failure=float(rng.choice([0.05, 0.15, 0.3])),
            max_iterations=int(rng.integers(1, 5)),
            context_strategy=str(rng.choice(["full", "window", "summary", "selective"])),
            parallel=bool(rng.integers(0, 2)), retrieval_budget=int(rng.integers(1, 6)),
            validation=bool(rng.integers(0, 2)),
        )
        metrics = aggregate(population(config, matched))
        records.append({**config.__dict__, **metrics})
    result = pd.DataFrame(records)
    valid = result.cost_per_success_usd.notna()
    result["pareto"] = False
    result.loc[valid, "pareto"] = pareto_mask(result.loc[valid, "cost_per_success_usd"],
                                             result.loc[valid, "p95_ms"], result.loc[valid, "task_success_rate"])
    result["pareto_eligible"] = valid
    return result


def weighted_failure(failed: Iterable[bool], inclusion: Iterable[float]) -> float | None:
    labels, probabilities = np.asarray(list(failed)), np.asarray(list(inclusion), dtype=float)
    if labels.ndim != 1 or probabilities.shape != labels.shape:
        raise ValueError("labels and probabilities must have matching one-dimensional shapes")
    if not len(labels):
        return None
    if labels.dtype != bool or not np.isfinite(probabilities).all() or ((probabilities <= 0) | (probabilities > 1)).any():
        raise ValueError("boolean labels and positive probabilities <= 1 required")
    return float(np.sum(labels / probabilities) / np.sum(1 / probabilities))


def sampling_comparison(frame: pd.DataFrame, seed: int = 98, base_probability: float = 0.1) -> tuple[pd.DataFrame, dict]:
    if not math.isfinite(base_probability) or not 0 < base_probability <= 1:
        raise ValueError("base inclusion probability must be in (0, 1]")
    failed = ~frame.task_success.to_numpy(dtype=bool)
    policies = {
        "uniform head": np.full(len(frame), base_probability),
        "error enriched": np.where(failed, 1.0, base_probability),
        "slow enriched": np.where(frame.latency_ms >= frame.latency_ms.quantile(.9), 1.0, base_probability),
        "cost enriched": np.where(frame.cost_usd >= frame.cost_usd.quantile(.9), 1.0, base_probability),
    }
    draws = np.random.default_rng(seed).random(len(frame))
    records, retained = [], {}
    for name, pi in policies.items():
        selected = draws < pi
        sample = frame.loc[selected].copy()
        sample["inclusion_probability"] = pi[selected]
        retained[name] = sample
        records.append({"policy": name, "population": len(frame), "retained": len(sample),
                        "true_failure_rate": float(failed.mean()),
                        "naive_failure_rate": float(failed[selected].mean()) if selected.any() else None,
                        "weighted_failure_rate": weighted_failure(failed[selected], pi[selected]),
                        "mean_cost_usd": float(sample.cost_usd.mean()),
                        "mean_latency_ms": float(sample.latency_ms.mean())})
    return pd.DataFrame(records), retained


def retry_expectations(q: float, retries: int) -> tuple[float, float]:
    if not math.isfinite(q) or not 0 <= q <= 1 or type(retries) is not int or retries < 0:
        raise ValueError("invalid failure probability or retry limit")
    return 1 - q ** (retries + 1), sum(q ** k for k in range(retries + 1))


def retry_monte_carlo(seed: int, count: int = 20000) -> pd.DataFrame:
    if type(count) is not int or count < 1:
        raise ValueError("positive Monte Carlo sample size required")
    rng = np.random.default_rng(seed)
    records = []
    for q in (0.05, 0.2, 0.4, 0.6, 0.9, 1.0):
        for retries in range(4):
            failures = rng.random((count, retries + 1)) < q
            first_success = np.argmax(~failures, axis=1) + 1
            success = (~failures).any(axis=1)
            attempts = np.where(success, first_success, retries + 1)
            expected_success, expected_attempts = retry_expectations(q, retries)
            # A persistent outage has one shared failure draw per task.
            persistent_failed = rng.random(count) < q
            records.append({"failure_probability": q, "retries": retries, "n": count,
                            "expected_success": expected_success, "observed_success": float(success.mean()),
                            "success_mc_se": float(np.sqrt(expected_success * (1 - expected_success) / count)),
                            "expected_attempts": expected_attempts, "observed_attempts": float(attempts.mean()),
                            "attempts_mc_se": float(attempts.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.0,
                            "persistent_success": float((~persistent_failed).mean()),
                            "persistent_attempts": float(np.where(persistent_failed, retries + 1, 1).mean()),
                            "expected_tool_cost_usd": expected_attempts * .002,
                            "expected_retry_work_ms": expected_attempts * 120 +
                            sum(q ** (k + 1) * 40 * 2 ** k for k in range(retries))})
    return pd.DataFrame(records)


def reliability_monte_carlo(seed: int, count: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in (.9, .95, .99):
        successes = rng.random((count, 40)) < p
        cumulative = np.logical_and.accumulate(successes, axis=1)
        for steps in (1, 5, 10, 20, 40):
            expected = p ** steps
            rows.append({"p": p, "steps": steps, "n": count, "expected": expected,
                         "observed": float(cumulative[:, steps - 1].mean()),
                         "mc_se": float(np.sqrt(expected * (1 - expected) / count))})
    return pd.DataFrame(rows)


def execution_variants() -> list[TaskTrace]:
    """Explicit dependency schedules for independent tools and contention controls."""
    result = []
    for index, mode in enumerate(("sequential", "parallel", "slow dependency", "parallel retries", "contention")):
        root = TelemetrySpan(str(index), str(index), "root", None, "orchestration", mode,
                             "Agent API", 0, 0, container=True)
        spans = [root]

        def add(name, kind, duration, deps):
            starts = [s.end_time for s in spans if s.span_id in deps]
            start = max(starts, default=0)
            sid = f"s{len(spans)}"
            spans.append(TelemetrySpan(str(index), str(index), sid, "root", kind, name,
                                       "External tool API", start, start + duration, tuple(deps)))
            return sid

        queue = add("dispatch", "queue", 20, [])
        ends = []
        for j, duration in enumerate((120, 240, 900 if mode == "slow dependency" else 360)):
            dep = ends[-1] if ends and mode in {"sequential", "contention"} else queue
            if mode == "contention":
                dep = add(f"queue.tool{j}", "queue", 40, [dep])
            if mode == "parallel retries" and j == 2:
                dep = add("tool.failed", "tool", 100, [dep])
                spans[-1].operational_status = "ERROR"
                dep = add("retry.backoff", "retry", 60, [dep])
            ends.append(add(f"tool.{j}", "tool", duration, [dep]))
        add("join", "orchestration", 10, ends)
        root.end_time = max(s.end_time for s in spans)
        result.append(TaskTrace(str(index), {"name": mode}, spans, "completed", True, True, True, False, 1, 1))
    return result
