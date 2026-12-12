"""Discrete-time canary simulation with stage-local, delayed evidence."""

from dataclasses import asdict, dataclass

import numpy as np

from visual_data import COST_LIMIT, LATENCY_LIMIT, ROLLOUT_LEVELS, expected_failures, rng_for


@dataclass(frozen=True)
class RolloutPolicy:
    window: int = 6
    delay: int = 2
    min_requests: int = 22
    min_labels: int = 12
    max_error_rate: float = 0.075
    min_quality: float = 0.80
    max_p95_seconds: float = LATENCY_LIMIT
    max_mean_cost_usd: float = COST_LIMIT
    max_minutes: int = 45


PROFILES = {
    "stable": (0.012, 1.05, 0.93, 640),
    "healthy": (0.008, 0.95, 0.97, 560),
    "regressed": (0.17, 2.65, 0.68, 1_260),
}


def batch(rng, profile, size):
    error_rate, median, quality, tokens = profile
    return {
        "errors": int(rng.binomial(size, error_rate)),
        "latency": rng.lognormal(np.log(median), 0.32, size),
        "tokens": np.maximum(1, np.rint(rng.normal(tokens, 65, size))).astype(int),
        "reviewed": rng.random(size) < 0.55,
        "successful": rng.random(size) < quality,
    }


def simulate_canary(version, seed, requests, policy=RolloutPolicy()):
    """Rows describe the current traffic and the decision for the next minute."""
    if version not in ("healthy", "regressed") or requests < 80:
        raise ValueError("expected a candidate and at least 80 mean requests per minute")
    if not 0 <= policy.delay < policy.window or min(policy.min_labels, policy.min_requests) < 1:
        raise ValueError("invalid canary window or evidence requirements")
    generator = rng_for(seed, 5)
    profile = PROFILES[version]
    stage, stage_start = 0, 1
    state = "Pending"
    rows, history = [], []
    cumulative_errors = 0
    cumulative_expected = 0.0

    for minute in range(policy.max_minutes):
        fraction = 0.0 if state in {"Pending", "Rolling back"} else ROLLOUT_LEVELS[stage]
        incoming = int(generator.poisson(requests))
        sent = int(round(incoming * fraction))
        stable = batch(generator, PROFILES["stable"], incoming - sent)
        candidate = batch(generator, profile, sent)
        history.append(candidate)
        window_start = max(stage_start, minute - policy.window + 1)
        active = history[window_start:minute + 1]
        mature = history[window_start:minute - policy.delay + 1] if minute >= window_start + policy.delay else []
        latency = np.concatenate([part["latency"] for part in active]) if active else np.array([])
        tokens = np.concatenate([part["tokens"] for part in active]) if active else np.array([])
        review_count = sum(int(part["reviewed"].sum()) for part in mature)
        review_passes = sum(int((part["reviewed"] & part["successful"]).sum()) for part in mature)
        n = len(latency)
        error_rate = sum(part["errors"] for part in active) / n if n else None
        p95 = float(np.quantile(latency, .95)) if n else None
        cost = float(np.mean(tokens) * 0.00002) if n else None
        quality = review_passes / review_count if review_count else None
        breaches = [
            name for name, value, limit in (
                ("error rate", error_rate, policy.max_error_rate),
                ("p95 latency", p95, policy.max_p95_seconds),
                ("mean cost", cost, policy.max_mean_cost_usd),
            ) if value is not None and value > limit
        ]
        cumulative_errors += candidate["errors"]
        cumulative_expected += expected_failures(sent, 1.0, 1, profile[0])

        if state == "Pending":
            decision, trigger = "Canary", "Begin limited exposure at 5%"
        elif state == "Rolling back":
            decision, trigger = "Rolled back", "Stable route restored"
        elif fraction == 1:
            decision, trigger = "Promoted", "Full simulated traffic after prior gates cleared"
        elif n < policy.min_requests:
            decision, trigger = "Holding", "Collecting candidate requests"
        elif breaches:
            decision, trigger = "Rolling back", "Budget breached: " + ", ".join(breaches)
        elif review_count < policy.min_labels:
            decision, trigger = "Holding", "Waiting for sampled quality labels"
        elif quality < policy.min_quality:
            decision, trigger = "Rolling back", "Delayed quality below policy floor"
        else:
            decision, trigger = "Promoting", "Request, delayed-label and metric gates passed"

        rows.append({
            "minute": minute, "state": state,
            "decision": decision, "trigger": trigger,
            "target_fraction": fraction, "incoming": incoming, "candidate_requests": sent,
            "stable_requests": incoming - sent, "candidate_errors": candidate["errors"],
            "stable_errors": stable["errors"], "cumulative_errors": cumulative_errors,
            "cumulative_expected": cumulative_expected,
            "candidate_tick_error_rate": candidate["errors"] / sent if sent else None,
            "stable_error_rate": stable["errors"] / (incoming - sent) if incoming > sent else None,
            "candidate_tick_p95": float(np.quantile(candidate["latency"], .95)) if sent else None,
            "stable_p95": float(np.quantile(stable["latency"], .95)) if incoming > sent else None,
            "window_candidate_requests": n, "window_error_rate": error_rate, "window_p95": p95,
            "delayed_labels": review_count, "quality": quality, "mean_cost_usd": cost,
            "budget_breaches": breaches,
            "candidate_tokens": int(candidate["tokens"].sum()), "stable_tokens": int(stable["tokens"].sum()),
            "stable_mean_cost_usd": float(stable["tokens"].mean() * .00002) if incoming > sent else None,
        })
        if decision in {"Promoted", "Rolled back"}:
            break
        if decision == "Promoting":
            stage += 1
            stage_start = minute + 1
        state = decision
    return {"version": version, "policy": asdict(policy), "profile": profile, "rows": rows}
