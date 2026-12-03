"""Seeded synthetic studies consumed by plots, dashboard and tests."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from simulation import (Config, Simulator, Task, case_plan, critical_path, diamond,
                        effect_demo, recovery_plan)


def wilson(successes: np.ndarray | float, trials: int) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise 95% Wilson binomial intervals, not a simultaneous confidence band."""
    if type(trials) is not int or trials <= 0:
        raise ValueError("trials must be a positive integer")
    count = np.asarray(successes, dtype=float)
    if np.any(~np.isfinite(count)) or np.any(count < 0) or np.any(count > trials):
        raise ValueError("success counts must lie in [0, trials]")
    z = 1.959963984540054
    rate = count / trials
    center = (rate + z*z/(2*trials)) / (1 + z*z/trials)
    radius = z * np.sqrt(rate*(1-rate)/trials + z*z/(4*trials*trials)) / (1 + z*z/trials)
    return np.where(count == 0, 0.0, np.maximum(0, center-radius)), np.where(count == trials, 1.0, np.minimum(1, center+radius))


def reliability(p: np.ndarray | float, n: np.ndarray | int, attempts: int = 1) -> np.ndarray:
    probabilities, horizons = np.asarray(p, dtype=float), np.asarray(n)
    if (np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1)
            or np.any(~np.isfinite(horizons)) or np.any(horizons < 1) or np.any(horizons != np.floor(horizons))
            or type(attempts) is not int or attempts < 1):
        raise ValueError("invalid reliability parameters")
    return (1 - (1 - probabilities) ** attempts) ** horizons


def horizon_study(trials: int = 5000, seed: int = 92, outage: float = 0.08) -> dict:
    if not 0 <= outage < 1 or type(trials) is not int or trials < 1:
        raise ValueError("invalid horizon configuration")
    rng = np.random.default_rng(seed)
    n = np.arange(1, 101)
    probabilities = np.array([0.8, 0.9, 0.95, 0.99, 0.999])
    theoretical = probabilities[:, None] ** n
    counts = []
    for p in probabilities:
        # A trial is an actual sequence of 100 Bernoulli task outcomes.
        paths = np.logical_and.accumulate(rng.random((trials, 100)) < p, axis=1)
        counts.append(paths.sum(axis=0))
    counts = np.array(counts)
    lower, upper = wilson(counts, trials)
    conditional_p = 0.98
    environment_ok = rng.random((trials, 1)) >= outage
    correlated = np.logical_and.accumulate((rng.random((trials, 100)) < conditional_p) & environment_ok, axis=1)
    corr_counts = correlated.sum(axis=0)
    corr_low, corr_high = wilson(corr_counts, trials)
    marginal = (1-outage)*conditional_p
    return {"n": n.tolist(), "p": probabilities.tolist(), "trials": trials,
            "theoretical": theoretical.tolist(), "empirical": (counts/trials).tolist(),
            "lower": lower.tolist(), "upper": upper.tolist(), "seed": seed,
            "correlated": {"outage": outage, "conditional_p": conditional_p,
                           "marginal_p": marginal, "empirical": (corr_counts/trials).tolist(),
                           "theoretical": ((1-outage)*conditional_p**n).tolist(),
                           "naive_independent": (marginal**n).tolist(),
                           "lower": corr_low.tolist(), "upper": corr_high.tolist()}}


def summarize(sim: Simulator, label: str) -> dict:
    counts = {}
    for attempt in sim.attempt_log:
        counts[attempt["task"]] = counts.get(attempt["task"], 0) + 1
    busy = sum(a["end"] - a["start"] for a in sim.attempt_log)
    return {"label": label, **sim.metrics(), "success": sim.goal_valid(),
            "repeated_calls": sum(max(0, count-1) for count in counts.values()),
            "busy_worker_time": busy, "idle_worker_time": max(0, sim.workers*sim.time-busy),
            "utilization": busy/(sim.workers*sim.time) if sim.time else 0.0}


def scheduling_study() -> tuple[list[Simulator], list[dict]]:
    simulations, rows = [], []
    for durations in ((3, 5, 4, 2), (1, 8, 2, 1), (2, 2, 7, 3)):
        for workers in (1, 2, 3):
            tasks = diamond(durations)
            sim = Simulator(tasks, Config(workers=workers)).run()
            simulations.append(sim)
            rows.append({**summarize(sim, f"{durations} / {workers} workers"),
                         "durations": durations, "workers": workers,
                         "critical_path": critical_path(sim.tasks)[0]})
    return simulations, rows


def replanning_study() -> tuple[list[Simulator], list[dict]]:
    runs = [Simulator(recovery_plan(), Config(workers=2, recovery=strategy,
                      max_replans=0 if strategy == "none" else 1)).run()
            for strategy in ("none", "restart", "partial")]
    return runs, [summarize(run, label) for run, label in zip(runs, ("No replan", "Full restart", "Partial reuse"))]


def architecture_study(*, insufficient: bool = False) -> tuple[list[Simulator], list[dict]]:
    strategies = ("react", "plan_execute", "rewoo", "compiler")
    runs = [Simulator(case_plan(insufficient=insufficient), Config(strategy=strategy, workers=3,
                      max_replans=1, model_duration=0.4, model_cost=0.2)).run()
            for strategy in strategies]
    return runs, [summarize(run, strategy) for run, strategy in zip(runs, strategies)]


def retry_study(trials: int = 200, seed: int = 92) -> dict:
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be positive")
    policies = ("none", "fixed", "exponential", "jitter", "replan")
    rows, demos = [], []
    for policy in policies:
        for scenario in ("transient", "permission", "invalid_arguments"):
            for i in range(trials):
                task = Task("source", "Synthetic source", duration=1, cost=1,
                            kind="retrieve" if scenario == "transient" else "process", failure_probability=0.4, max_retries=2,
                            permanent_failure=scenario != "transient")
                sim = Simulator([task], Config(seed=seed+i, workers=1,
                    retry_policy="exponential" if policy == "replan" else policy,
                    max_replans=int(policy == "replan"))).run()
                rows.append({**summarize(sim, policy), "policy": policy, "scenario": scenario})
        demo = Simulator([Task("source", "Retrieve evidence", kind="retrieve", forced_failures=3 if policy == "replan" else 2,
                              max_retries=2)], Config(seed=seed, retry_policy="jitter" if policy == "jitter" else
                              "exponential" if policy == "replan" else policy,
                              max_replans=int(policy == "replan"))).run()
        demos.append(demo)
    # An actual bounded-attempt simulation, shared draws for all retry allowances.
    rng = np.random.default_rng(seed)
    probabilities = np.linspace(0, 0.9, 10)
    retry_budgets = np.arange(5)
    success, cost = [], []
    for failure in probabilities:
        successes = rng.random((trials, 5)) >= failure
        success_row, cost_row = [], []
        for retries in retry_budgets:
            outcomes = successes[:, :retries+1]
            any_success = outcomes.any(axis=1)
            used = np.where(any_success, outcomes.argmax(axis=1)+1, retries+1)
            success_row.append(float(any_success.mean()))
            cost_row.append(float(used.mean()))  # cost=1 per attempt, one required task
        success.append(success_row)
        cost.append(cost_row)
    return {"rows": rows, "demos": demos, "failure_probabilities": probabilities.tolist(),
            "retry_budgets": retry_budgets.tolist(), "success_heatmap": success,
            "cost_heatmap": cost, "trials": trials, "seed": seed}


def checkpoint_study(directory: Path) -> tuple[list[Simulator], list[dict], list[dict]]:
    tasks = diamond()
    config = Config(workers=1)
    before = Simulator(tasks, config).run(interrupt_after=2, checkpoint=directory / "job.sqlite")
    resumed = Simulator.restore(directory / "job.sqlite").run()
    restarted = Simulator(tasks, config).run()
    interruption_cost = before.cost
    interruption_time = before.time
    rows = [{**summarize(restarted, "Restart from beginning"),
             "total_calls": before.calls+restarted.calls, "total_cost": interruption_cost+restarted.cost,
             "total_time": interruption_time+restarted.time},
            {**summarize(resumed, "Resume checkpoint"), "total_calls": resumed.calls,
             "total_cost": resumed.cost, "total_time": resumed.time}]
    effects = [effect_demo(directory / f"receiver-{dedup}.sqlite", deduplicate=dedup) for dedup in (False, True)]
    return [before, resumed, restarted], rows, effects


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Minimize all columns. Equal rows remain equally efficient."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or np.any(~np.isfinite(values)):
        raise ValueError("Pareto values must be a finite matrix")
    return np.array([not np.any(np.all(values <= row, axis=1) & np.any(values < row, axis=1)) for row in values])


def tradeoff_study(trials: int = 100, seed: int = 92) -> dict:
    """Metrics come from paired engine runs; normalization scales are explicitly declared."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be positive")
    rows = []
    for workers in (1, 2, 3):
        for retries in (0, 1, 2):
            for replans in (0, 1):
                records = []
                for i in range(trials):
                    tasks = case_plan()
                    for task in tasks:
                        task.failure_probability = 0.12
                        task.max_retries = retries
                    sim = Simulator(tasks, Config(workers=workers, max_replans=replans, seed=seed+i)).run()
                    active = [t for t in sim.tasks.values() if t.status != "skipped"]
                    # Coverage credits partial evidence even if final acceptance fails.
                    quality = sum(t.output_valid and t.output["sufficient"] for t in active) / len(active)
                    risk = any(a["outcome"] in {"transient", "permanent"} for a in sim.attempt_log)
                    records.append((sim.cost, sim.time, sim.goal_valid(), quality, risk))
                means = np.mean(records, axis=0)
                success_count = sum(row[2] for row in records)
                low, high = wilson(success_count, trials)
                rows.append({"workers": workers, "max_retries": retries, "max_replans": replans,
                             "cost": means[0], "latency": means[1], "reliability": means[2],
                             "quality": means[3], "risk": means[4], "reliability_low": float(low),
                             "reliability_high": float(high), "trials": trials})
    values = np.array([[row["cost"], row["latency"], -row["reliability"]] for row in rows])
    for row, efficient in zip(rows, pareto_mask(values)):
        row["pareto"] = bool(efficient)
    return {"rows": rows, "seed": seed, "trials": trials,
            "normalization": {"cost": 20.0, "latency": 40.0, "quality": 1.0, "risk": 1.0},
            "pareto_objectives": ["min cost", "min latency", "max empirical reliability"]}


def utility(row: dict, *, cost_weight: float = 0.3, latency_weight: float = 0.2,
            risk_weight: float = 0.1, max_cost: float = 20, max_time: float = 40) -> tuple[bool, float]:
    weights = (cost_weight, latency_weight, risk_weight, max_cost, max_time)
    if any(not np.isfinite(v) or v < 0 for v in weights):
        raise ValueError("weights and constraints must be finite and nonnegative")
    return (row["cost"] <= max_cost and row["latency"] <= max_time,
            row["quality"] - cost_weight*row["cost"]/20 - latency_weight*row["latency"]/40 - risk_weight*row["risk"])


def write_record(path: Path, results: dict) -> None:
    sources = ("simulation.py", "visual_experiments.py", "visualizations.py", "dashboard.py")
    record = {"run_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "numpy": np.__version__, "synthetic": True, "author_review_required": True,
              "packages": {name: version(name) for name in ("numpy", "matplotlib", "networkx", "plotly", "Pillow", "streamlit")},
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in sources if Path(__file__).with_name(name).exists()},
              "hypothesis": "Dependencies constrain concurrency; valid state reuse reduces repeated work; retry and recovery budgets change success and resource use.",
              "results": results,
              "interpretation_candidate": "Inspect paired controls and failed trajectories; do not infer a real-agent advantage.",
              "limitations": "Synthetic tools, modeled durations/costs, authored policies and proxy quality/risk; local SQLite; no LLM or production benchmark."}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
