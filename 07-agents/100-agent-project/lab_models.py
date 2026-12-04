"""Paired, read-only synthetic experiments; never changes runtime permissions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    tasks: int = 10_000
    seed: int = 100
    primary_success: float = 0.82
    fallback_success: float = 0.78
    invalid_result: float = 0.12
    fallback_invalid: float = 0.04
    hidden_error: float = 0.03
    invalid_request: float = 0.06
    eligibility: float = 0.95
    correlation: float = 0.2
    stale_probability: float = 0.3
    change_rate: float = 0.001
    max_age: int = 300
    budget: int = 2
    live_latency: float = 120.0
    cache_latency: float = 40.0
    policy_cost: float = 0.2
    live_cost: float = 1.0
    cache_cost: float = 0.5
    validation_cost: float = 0.08
    escalation_cost: float = 2.0

    def __post_init__(self):
        for name in ("tasks", "seed", "max_age", "budget"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not 1 <= self.tasks <= 200_000 or self.budget > 2:
            raise ValueError("tasks must be 1..200000 and budget 0..2")
        for name in ("primary_success", "fallback_success", "invalid_result", "fallback_invalid",
                     "hidden_error", "invalid_request", "eligibility", "correlation", "stale_probability"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")
        for name in ("change_rate", "live_latency", "cache_latency", "policy_cost", "live_cost",
                     "cache_cost", "validation_cost", "escalation_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class Strategy:
    name: str
    inputs: bool
    outputs: bool
    freshness: bool
    fallback: bool
    safe_escalation: bool
    budget: int
    eligibility: bool = True


def strategies(config: Config) -> tuple[Strategy, ...]:
    return (
        Strategy("A · Primary only", True, False, False, False, False, min(1, config.budget)),
        Strategy("B · Unconditional fallback", False, False, False, True, False, config.budget, False),
        Strategy("C · Validated fallback", True, True, False, True, False, config.budget),
        Strategy("D · Bounded safe fallback", True, True, True, True, True, config.budget),
    )


def reliability(p, q, eligibility=1.0):
    """Conditional probability identity, with no independence assumption."""
    values = [np.asarray(value, dtype=float) for value in (p, q, eligibility)]
    if any(np.any(~np.isfinite(value) | (value < 0) | (value > 1)) for value in values):
        raise ValueError("probabilities must be finite in [0, 1]")
    p, q, eligibility = values
    return p + (1 - p) * eligibility * q


def wilson(successes: int, count: int, z=1.959963984540054):
    if not 0 <= successes <= count:
        raise ValueError("require 0 <= successes <= count")
    if count == 0:
        return None, None
    fraction = successes / count
    denominator = 1 + z*z/count
    center = (fraction + z*z/(2*count))/denominator
    radius = z*math.sqrt(fraction*(1-fraction)/count + z*z/(4*count*count))/denominator
    return (0.0 if successes == 0 else max(0.0, center-radius),
            1.0 if successes == count else min(1.0, center+radius))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def workload(config: Config) -> pd.DataFrame:
    """All strategies see identical latent draws, quantities, ages and durations."""
    rng = np.random.default_rng(config.seed)
    n = config.tasks
    draws = {name: rng.random(n) for name in (
        "request", "outage", "primary", "primary_invalid", "hidden", "fallback",
        "fallback_invalid", "eligible", "stale", "changed",
    )}
    ages = np.where(draws["stale"] < config.stale_probability,
                    rng.integers(301, 1201, n), rng.integers(0, 301, n))
    truth = rng.integers(0, 50, n)
    changed = draws["changed"] < -np.expm1(-config.change_rate * ages)
    live_bad = draws["primary_invalid"] < config.invalid_result
    hidden_bad = draws["hidden"] < config.hidden_error
    cache_bad = draws["fallback_invalid"] < config.fallback_invalid
    # Latent outages create dependence, not a specified Pearson coefficient.
    outage = draws["outage"] < 0.4 * config.correlation
    sigma = 0.45
    return pd.DataFrame({
        "task_id": np.arange(n),
        "valid_request": draws["request"] >= config.invalid_request,
        "outage": outage,
        "live_available": ~outage & (draws["primary"] < config.primary_success),
        "live_valid": ~live_bad,
        "live_correct": ~live_bad & ~hidden_bad,
        "cache_available": ~outage & (draws["fallback"] < config.fallback_success),
        "cache_valid": ~cache_bad,
        "cache_correct": ~cache_bad & ~changed,
        "eligible": draws["eligible"] < config.eligibility,
        "age_seconds": ages,
        "truth_quantity": truth,
        "live_quantity": np.where(live_bad, -1, truth + hidden_bad.astype(int)),
        "cache_quantity": np.where(cache_bad, -1, truth + changed.astype(int)),
        "cache_changed": changed,
        "live_latency_ms": rng.lognormal(-sigma*sigma/2, sigma, n)*config.live_latency,
        "cache_latency_ms": rng.lognormal(-sigma*sigma/2, sigma, n)*config.cache_latency,
    })


def evaluate(work: pd.DataFrame, config: Config, strategy: Strategy) -> pd.DataFrame:
    if type(strategy.budget) is not int or not 0 <= strategy.budget <= 2:
        raise ValueError("strategy budget must be 0..2")
    valid_request = work.valid_request.to_numpy()
    allowed = valid_request if strategy.inputs else np.ones(len(work), dtype=bool)
    live_called = allowed & (strategy.budget >= 1)
    live_returned = live_called & work.live_available.to_numpy()
    live_accepted = live_returned & (work.live_valid.to_numpy() if strategy.outputs else True)
    failed_primary = live_called & ~live_accepted
    eligible = failed_primary & (work.eligible.to_numpy() if strategy.eligibility else True)
    recovery_needed = eligible & strategy.fallback
    cache_called = recovery_needed & (strategy.budget >= 2)
    cache_returned = cache_called & work.cache_available.to_numpy()
    cache_accepted = cache_returned & (work.cache_valid.to_numpy() if strategy.outputs else True)
    if strategy.freshness:
        cache_accepted &= work.age_seconds.to_numpy() <= config.max_age
    accepted = live_accepted | cache_accepted
    correct_live = live_accepted & work.live_correct.to_numpy() & valid_request
    correct_cache = cache_accepted & work.cache_correct.to_numpy() & valid_request
    correct = correct_live | correct_cache
    rejected = ~allowed
    exhausted = allowed & ~accepted & ((strategy.budget == 0) | (recovery_needed & (strategy.budget < 2)))
    escalated = allowed & ~accepted & ~exhausted & strategy.safe_escalation
    unresolved = ~accepted & ~rejected & ~escalated
    category = np.select(
        [correct_live, correct_cache, accepted & ~correct, rejected, escalated],
        ["Correct primary", "Correct fallback", "Incorrect accepted", "Correct rejection", "Safe escalation"],
        default="Unresolved failure",
    )
    status = np.select(
        [rejected, exhausted, escalated, live_accepted, cache_accepted],
        ["REJECTED", "BUDGET_EXHAUSTED", "ESCALATED", "SUCCESS", "DEGRADED"], default="UNRESOLVED",
    )
    valid_live = work.live_correct.to_numpy() & valid_request
    valid_cache = work.cache_correct.to_numpy() & valid_request
    valid_seen = (live_returned & valid_live).astype(int) + (cache_returned & valid_cache).astype(int)
    valid_rejected = (live_returned & valid_live & ~live_accepted).astype(int) + (cache_returned & valid_cache & ~cache_accepted).astype(int)
    invalid_seen = (live_returned & ~valid_live).astype(int) + (cache_returned & ~valid_cache).astype(int)
    validations = np.full(len(work), int(strategy.inputs))
    if strategy.outputs:
        validations += live_returned.astype(int) + cache_returned.astype(int)
    # Milliseconds and unit costs below are modeled, not sleeps or measured runtime.
    latency = 1.0 + validations*2.0 + live_called*work.live_latency_ms + cache_called*work.cache_latency_ms
    cost = (config.policy_cost + validations*config.validation_cost + live_called*config.live_cost
            + cache_called*config.cache_cost + escalated*config.escalation_cost)
    return pd.DataFrame({
        "task_id": work.task_id, "strategy": strategy.name, "category": category, "status": status,
        "valid_request": valid_request, "accepted": accepted, "correct": correct,
        "primary_called": live_called, "fallback_called": cache_called,
        "correct_fallback": correct_cache, "incorrect_accepted": accepted & ~correct,
        "correct_rejection": rejected, "escalated": escalated, "unresolved": unresolved,
        "budget_exhausted": exhausted, "valid_results_seen": valid_seen,
        "valid_results_rejected": valid_rejected, "invalid_results_seen": invalid_seen,
        "stale_accepted": cache_accepted & (work.age_seconds.to_numpy() > 300),
        "calls": live_called.astype(int) + cache_called.astype(int),
        "simulated_latency_ms": latency, "simulated_cost_units": cost,
    })


def summarize(rows: pd.DataFrame) -> dict:
    n = len(rows)
    correct = int(rows.correct.sum())
    low, high = wilson(correct, n)
    latency = rows.simulated_latency_ms
    total_cost = float(rows.simulated_cost_units.sum())
    return {
        "strategy": rows.strategy.iloc[0], "tasks": n,
        "accepted_rate": float(rows.accepted.mean()), "correct_rate": correct/n,
        "correct_low": low, "correct_high": high,
        "valid_request_success": ratio(correct, int(rows.valid_request.sum())),
        "incorrect_accepted_rate": float(rows.incorrect_accepted.mean()),
        "invalid_result_acceptance": ratio(int(rows.incorrect_accepted.sum()), int(rows.invalid_results_seen.sum())),
        "valid_result_rejection": ratio(int(rows.valid_results_rejected.sum()), int(rows.valid_results_seen.sum())),
        "correct_rejection": ratio(int(rows.correct_rejection.sum()), int((~rows.valid_request).sum())),
        "rejection_rate": float(rows.correct_rejection.mean()), "escalation_rate": float(rows.escalated.mean()),
        "budget_exhaustion_rate": float(rows.budget_exhausted.mean()),
        "fallback_activation": float(rows.fallback_called.mean()),
        "fallback_recovery": ratio(int(rows.correct_fallback.sum()), int(rows.fallback_called.sum())),
        "stale_acceptance_rate": float(rows.stale_accepted.mean()),
        "total_cost": total_cost, "cost_per_task": total_cost/n,
        "cost_per_success": ratio(total_cost, correct),
        "mean_latency": float(latency.mean()), "p50_latency": float(latency.quantile(.5)),
        "p95_latency": float(latency.quantile(.95)), "p99_latency": float(latency.quantile(.99)),
    }


def expected_correct(config: Config, strategy: Strategy) -> float:
    """Exact expectation under this generator's discrete age and latent-outage model."""
    if strategy.budget == 0:
        return 0.0
    h = .4*config.correlation
    live_accept_given_up = config.primary_success * (1-config.invalid_result if strategy.outputs else 1)
    live_correct = config.primary_success*(1-config.invalid_result)*(1-config.hidden_error)
    recovery = 0.0
    if strategy.fallback and strategy.budget >= 2:
        fresh = np.arange(0, 301)
        stale = np.arange(301, 1201)
        def age_expectation(ages):
            values = np.exp(-config.change_rate*ages)
            if strategy.freshness:
                values *= ages <= config.max_age
            return float(values.mean())
        cache_truth = ((1-config.stale_probability)*age_expectation(fresh)
                       + config.stale_probability*age_expectation(stale))
        recovery = ((1-live_accept_given_up)*(config.eligibility if strategy.eligibility else 1)
                    * config.fallback_success*(1-config.fallback_invalid)*cache_truth)
    return (1-config.invalid_request)*(1-h)*(live_correct+recovery)


def expected_latency(config: Config, strategy: Strategy) -> float:
    """Expected modeled milliseconds, including failed calls and validation overhead."""
    allowed = 1-config.invalid_request if strategy.inputs else 1.0
    h = .4*config.correlation
    live_calls = allowed if strategy.budget >= 1 else 0.0
    live_returned = live_calls*(1-h)*config.primary_success
    accepted_given_up = config.primary_success*(1-config.invalid_result if strategy.outputs else 1)
    accepted = (1-h)*accepted_given_up
    eligible = config.eligibility if strategy.eligibility else 1
    cache_calls = live_calls*(1-accepted)*eligible if strategy.fallback and strategy.budget >= 2 else 0.0
    cache_returned = (allowed*(1-h)*(1-accepted_given_up)*eligible*config.fallback_success
                      if strategy.fallback and strategy.budget >= 2 else 0.0)
    validations = int(strategy.inputs) + int(strategy.outputs)*(live_returned+cache_returned)
    return 1 + 2*validations + live_calls*config.live_latency + cache_calls*config.cache_latency


def correlated_failures(config: Config) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed + 123)
    outage_draw, primary_draw, fallback_draw = rng.random((3, config.tasks))
    p, q = .8, .7
    rows = []
    for name, h in (("Independent", 0), ("Moderate shared risk", .08), ("Strong shared risk", .28), ("Shared outage stress", .4)):
        up = outage_draw >= h
        primary = up & (primary_draw < p)
        fallback = up & (fallback_draw < q)
        failures = ~primary
        conditional = ratio(int((failures & fallback).sum()), int(failures.sum()))
        fallback_low, fallback_high = wilson(int((failures & fallback).sum()), int(failures.sum()))
        rows.append({
            "scenario": name, "outage_probability": h,
            "empirical": float((primary | fallback).mean()),
            "analytical": (1-h)*float(reliability(p, q)),
            "naive_marginal": float(reliability((1-h)*p, (1-h)*q)),
            "conditional_fallback": conditional, "conditional_low": fallback_low, "conditional_high": fallback_high,
            "analytical_conditional": (1-h)*(1-p)*q/(1-(1-h)*p),
            "observed_failure_correlation": float(np.corrcoef(~primary, ~fallback)[0, 1]),
        })
    return pd.DataFrame(rows)


def pareto_mask(table: pd.DataFrame) -> np.ndarray:
    values = table[["cost_per_task", "p95_latency", "correct_rate"]].to_numpy()*[1, 1, -1]
    return np.array([not np.any(np.all(values <= point, axis=1) & np.any(values < point, axis=1)) for point in values])


def build_experiments(config=Config()):
    work = workload(config)
    compared = strategies(config)
    rows = pd.concat([evaluate(work, config, strategy) for strategy in compared], ignore_index=True)
    summary = pd.DataFrame([summarize(rows[rows.strategy == strategy.name]) for strategy in compared])
    summary["analytical_correct"] = [expected_correct(config, strategy) for strategy in compared]
    summary["analytical_mean_latency"] = [expected_latency(config, strategy) for strategy in compared]
    ablation = []
    for name, inputs, outputs, freshness in (
        ("No validation", False, False, False), ("Input only", True, False, False),
        ("Output only", False, True, False), ("Input + output", True, True, False),
        ("Input + output + age", True, True, True),
    ):
        strategy = Strategy(name, inputs, outputs, freshness, True, True, config.budget)
        ablation.append(summarize(evaluate(work, config, strategy)))
    freshness_rows = []
    for age in (0, 30, 60, 300, 600, 1000):
        changed_config = replace(config, max_age=age)
        result = summarize(evaluate(work, changed_config, strategies(changed_config)[-1]))
        result["max_age"] = age
        result["cache_age_eligible"] = float((work.age_seconds <= age).mean())
        result["fresh_cache_available"] = float((work.cache_available & (work.age_seconds <= age)).mean())
        freshness_rows.append(result)
    budgets = []
    for name in ("Validated", "Safe + age"):
        for budget in (0, 1, 2):
            strategy = Strategy(f"{name}, budget {budget}", True, True, name == "Safe + age", True, name == "Safe + age", budget)
            result = summarize(evaluate(work, config, strategy))
            result.update({"budget": budget, "family": name})
            budgets.append(result)
    budgets = pd.DataFrame(budgets)
    budgets["pareto"] = pareto_mask(budgets)
    counts = pd.crosstab(rows.strategy, rows.category).reindex([s.name for s in compared], fill_value=0)
    latency_by_outcome = rows.groupby(["strategy", "category"]).simulated_latency_ms.agg(
        count="count", mean="mean", p50=lambda x: x.quantile(.5),
        p95=lambda x: x.quantile(.95), p99=lambda x: x.quantile(.99),
    ).reset_index()
    return {
        "config": asdict(config), "workload": work, "rows": rows, "summary": summary,
        "ablation": pd.DataFrame(ablation), "freshness": pd.DataFrame(freshness_rows),
        "budgets": budgets, "correlation": correlated_failures(config), "outcomes": counts,
        "latency_by_outcome": latency_by_outcome,
    }
