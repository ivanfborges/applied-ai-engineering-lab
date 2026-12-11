"""Request-level incident simulation and as-of-time monitoring aggregates."""

from dataclasses import dataclass
from math import exp, sin
from typing import Sequence

from visual_models import quantile, ratio, rng, token_cost, validate_probabilities


@dataclass(frozen=True)
class Interventions:
    retrieval: bool = True
    stale_sources: bool = True
    context: bool = True
    provider: bool = True
    evaluator: bool = True


@dataclass(frozen=True)
class MonitoringPolicy:
    window: int = 8
    min_sample: int = 45
    persistence: int = 2
    recovery: int = 3
    p95_slo: float = 3.8
    grounding_slo: float = 0.86
    flagged_slo: float = 0.075
    acceptance_slo: float = 0.86

    def __post_init__(self) -> None:
        validate_probabilities(self.grounding_slo, self.flagged_slo, self.acceptance_slo)
        if min(self.window, self.min_sample, self.persistence, self.recovery, self.p95_slo) <= 0:
            raise ValueError("window, sample, alert counts and latency SLO must be positive")


@dataclass(frozen=True)
class Event:
    request_id: str
    trace_id: str
    window: int
    deployment: str
    evaluator: str
    outcome: str
    accepted: bool
    elapsed_s: float
    input_tokens: int
    output_tokens: int
    inference_usd: float
    latent_claims: int | None
    latent_supported: int | None
    latent_false_reply: bool | None
    latent_toxic: bool | None
    review_ready_window: int | None
    evaluator_flag: bool | None


def production_bank(seed: int, windows: int, base_volume: int) -> dict:
    """Generate shared latent draws once so toggles change only their own mechanisms."""
    if windows < 24 or base_volume < 1:
        raise ValueError("at least 24 windows and a positive base volume are required")
    phases = {
        "Traffic growth": int(windows * 0.17), "Candidate live": int(windows * 0.31),
        "Incident begins": int(windows * 0.38), "Evaluator switch": int(windows * 0.50),
        "Investigation": int(windows * 0.60), "Mitigation": int(windows * 0.68),
        "Rollback": int(windows * 0.80), "Recovery review": int(windows * 0.92),
    }
    generator = rng(seed, 10)
    cohorts = []
    for window in range(windows):
        growth = min(1, max(0, (window - phases["Traffic growth"]) / max(1, windows * 0.3)))
        count = max(1, int(base_volume * (1 + 0.6 * growth + 0.1 * sin(window / 2.5)) + 0.5))
        draws = generator.random((count, 16))
        draws[:, 0] = generator.standard_normal(count)
        cohorts.append(draws.tolist())
    return {"phases": phases, "cohorts": cohorts}


def simulate_events(
    bank: dict, interventions: Interventions = Interventions(), review_rate: float = 0.30,
    delay: int = 4
) -> list[list[Event]]:
    """Simulate operations, latent outcomes and eventual reviews on matched traffic."""
    validate_probabilities(review_rate)
    if type(delay) is not int or delay < 0:
        raise ValueError("delay must be a nonnegative window count")
    phases = bank["phases"]
    onset, mitigation, rollback = (phases[key] for key in ("Incident begins", "Mitigation", "Rollback"))
    events = []
    for window, rows in enumerate(bank["cohorts"]):
        cohort = []
        candidate = phases["Candidate live"] <= window < rollback
        new_judge = interventions.evaluator and phases["Evaluator switch"] <= window < rollback
        pressure = 0.0
        if onset <= window < mitigation:
            pressure = min(1.0, 0.6 + 0.15 * (window - onset))
        elif mitigation <= window < rollback:
            pressure = 0.4
        support = 0.94 - 0.20 * pressure * interventions.retrieval
        hallucination = 0.022 + 0.090 * pressure * interventions.stale_sources
        provider = pressure * interventions.provider
        context = pressure * interventions.context
        for index, draws in enumerate(rows):
            z, transport, tail, length, truth, toxicity, success, select, jitter, judge, tokens, *claim_draws = draws
            outcome = "timeout" if transport < 0.006 else "failed" if transport < 0.016 else "success"
            delivered = outcome == "success"
            latency = 1.25 * exp(0.35 * z) + 0.20 * provider + (5.5 * provider if tail < 0.09 else 0)
            latency = 9.0 if outcome == "timeout" else min(latency, 8.9)
            input_tokens = 1_300 + int(900 * tokens) + int(2_800 * context)
            output_tokens = 120 + int(180 * length) if delivered else 0
            count = 2 + int(4 * length)
            supported = sum(draw < support for draw in claim_draws[:count])
            false = truth < hallucination
            toxic = toxicity < 0.014
            accepted = delivered and not false and not toxic and success < 0.965 - 0.13 * pressure * interventions.retrieval
            reviewed = delivered and select < review_rate
            ready = window + delay + int(3 * jitter) if reviewed else None
            flag = judge < (0.90 if false else 0.06 if new_judge else 0.005)
            identifier = f"{window:03d}-{index:04d}"
            cohort.append(Event(
                f"req-{identifier}", f"trace-{identifier}", window, "candidate" if candidate else "stable",
                "v2" if new_judge else "v1", outcome, accepted, latency, input_tokens, output_tokens,
                token_cost(input_tokens, output_tokens, 0.50, 2.00), count if delivered else None,
                supported if delivered else None, false if delivered else None, toxic if delivered else None,
                ready, flag if reviewed else None,
            ))
        events.append(cohort)
    return events


def alert_transitions(breaches: Sequence[bool | None], persistence: int, recovery: int) -> list[tuple[int, str]]:
    """Require consecutive actionable observations for both opening and recovery."""
    if min(persistence, recovery) < 1:
        raise ValueError("alert persistence and recovery must be positive")
    events = []
    active = False
    consecutive = 0
    for time, breach in enumerate(breaches):
        if breach is None or breach == active:
            consecutive = 0
            continue
        consecutive += 1
        if consecutive >= (recovery if active else persistence):
            active = not active
            consecutive = 0
            events.append((time, "opened" if active else "recovered"))
    return events


def rolling_monitor(cohorts: Sequence[Sequence[Event]], policy: MonitoringPolicy) -> tuple[list[dict], list[dict]]:
    """Use observation availability at each clock tick and pool raw counts."""
    series = []
    for time in range(len(cohorts)):
        window = [event for batch in cohorts[max(0, time - policy.window + 1):time + 1] for event in batch]
        delivered = [event for event in window if event.outcome == "success"]
        reviewed = [event for event in delivered if event.review_ready_window is not None
                    and event.review_ready_window <= time]
        accepted = sum(event.accepted for event in window)
        tokens_input = sum(event.input_tokens for event in window)
        tokens_output = sum(event.output_tokens for event in window)
        latencies = [event.elapsed_s for event in window]
        total = sum(event.inference_usd for event in window)
        series.append({
            "window": time, "volume": len(cohorts[time]), "n": len(window),
            "delivered_n": len(delivered), "review_n": len(reviewed),
            "api": ratio(len(delivered), len(window)), "acceptance": ratio(accepted, len(window)),
            "ground": ratio(sum(event.latent_supported for event in reviewed), sum(event.latent_claims for event in reviewed)),
            "flags": ratio(sum(event.evaluator_flag for event in reviewed), len(reviewed)),
            "toxic": ratio(sum(event.latent_toxic for event in reviewed), len(reviewed)),
            "true_ground": ratio(sum(event.latent_supported for event in delivered), sum(event.latent_claims for event in delivered)),
            "true_false": ratio(sum(event.latent_false_reply for event in delivered), len(delivered)),
            "true_toxic": ratio(sum(event.latent_toxic for event in delivered), len(delivered)),
            "p50": quantile(latencies, 0.50), "p95": quantile(latencies, 0.95), "p99": quantile(latencies, 0.99),
            "latency_good": ratio(sum(event.elapsed_s <= policy.p95_slo for event in delivered), len(window)),
            "in_tokens": tokens_input, "out_tokens": tokens_output, "total_cost": total,
            "cost_success": ratio(total, accepted), "coverage": ratio(len(reviewed), len(delivered)),
        })

    rules = {
        "P95": ("p95", "n", policy.p95_slo, True),
        "Task acceptance": ("acceptance", "n", policy.acceptance_slo, False),
        "Groundedness": ("ground", "review_n", policy.grounding_slo, False),
        "Evaluator flags": ("flags", "review_n", policy.flagged_slo, True),
    }
    alerts = []
    for name, (field, denominator, limit, maximum) in rules.items():
        status = []
        for row in series:
            observed = row[field]
            breach = None
            if row[denominator] >= policy.min_sample and observed is not None:
                breach = observed > limit if maximum else observed < limit
            status.append(breach)
        alerts.extend({"window": time, "metric": name, "state": state}
                      for time, state in alert_transitions(status, policy.persistence, policy.recovery))
    return series, sorted(alerts, key=lambda alert: alert["window"])
