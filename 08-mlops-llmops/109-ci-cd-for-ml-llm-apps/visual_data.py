"""Shared synthetic release evidence and calculations for the visual lab."""

from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from statistics import NormalDist

import numpy as np

from example import (
    CANDIDATES, GOLDEN_CASES, MIN_QUALITY, REGRESSION_TOLERANCE, answer_question,
    evaluate, functional_checks, normalize, release_gates, valid_schema,
)

VERSIONS = ("stable", *CANDIDATES)
QUALITY_FLOOR = float(MIN_QUALITY)
REGRESSION_MARGIN = float(REGRESSION_TOLERANCE)
LATENCY_LIMIT = 3.0
COST_LIMIT = 0.02
SAMPLE_SIZES = (30, 100, 500, 1_000, 5_000, 10_000)
ROLLOUT_LEVELS = (0.05, 0.10, 0.25, 0.50, 1.0)
RISK_LEVELS = (0.01, *ROLLOUT_LEVELS)


def rng_for(seed, stream):
    return np.random.default_rng([seed, stream])


def application_evidence(seed, sample_size):
    """Run the analytical fixture and simulate a separate operational workload."""
    evaluations = {version: evaluate(version) for version in VERSIONS}
    rng = rng_for(seed, 1)
    latency_shocks = rng.standard_normal(sample_size)
    token_shocks = rng.standard_normal(sample_size)
    unit_checks = {
        "normalization": normalize("  TEN\tDays ") == "ten days",
        "accept_valid_shape": valid_schema({"answer": "10 days", "source": "doc-01"}),
        "reject_invalid_shape": not valid_schema({"answer": 10, "source": "doc-01"}),
    }
    evidence = {}
    for version, median, token_mean in zip(VERSIONS, (1.1, 0.9, 2.7), (630, 570, 1_300), strict=True):
        result = evaluations[version]
        checks = functional_checks(version)
        cases = []
        for case_id, (expected_answer, expected_source) in GOLDEN_CASES.items():
            response = answer_question(case_id, version)
            cases.append({
                "case_id": case_id, "response": response,
                "expected_answer": expected_answer, "expected_source": expected_source,
                "correct": case_id not in result.failed_cases,
                "citation_valid": (
                    response["source"] == expected_source if response["source"] is not None else None
                ),
                "critical_failure": case_id in result.critical_failures,
            })
        citations = [case["citation_valid"] for case in cases if case["citation_valid"] is not None]
        abstentions = [case["correct"] for case in cases if case["expected_source"] is None]
        latency = median * np.exp(0.35 * latency_shocks)
        tokens = np.maximum(1, np.rint(token_mean + 65 * token_shocks)).astype(int)
        gates = release_gates(evaluations["stable"], result)
        eligible = all((*unit_checks.values(), *checks.values(), *gates.values()))
        evidence[version] = {
            **result.report(), "case_results": cases, "unit_checks": unit_checks,
            "integration_checks": {key: value for key, value in checks.items() if key != "in_process_smoke"},
            "smoke_checks": {"in_process_smoke": checks["in_process_smoke"]},
            "citation_count": len(citations), "valid_citations": sum(citations),
            "abstention_count": len(abstentions), "correct_abstentions": sum(abstentions),
            "gates": gates, "eligible": eligible, "local_exit_code": int(not eligible),
            "p95_seconds": float(np.quantile(latency, 0.95)),
            "mean_cost_usd": float(np.mean(tokens) * 0.00002),
            "latency_seconds": latency.tolist(), "tokens": tokens.tolist(),
            "operational_profile": {"median_latency_seconds": median, "latency_log_sigma": .35,
                                    "mean_tokens_before_rounding": token_mean, "token_stddev": 65,
                                    "usd_per_token": .00002},
        }
    return evidence


def quality_decision(baseline, minimum, margin, candidate):
    """Return separate gate outcomes in proportions."""
    if not all(0 <= value <= 1 for value in (baseline, minimum, margin, candidate)):
        raise ValueError("quality and margin must be in [0, 1]")
    baseline, minimum, margin, candidate = (Decimal(str(value)) for value in (baseline, minimum, margin, candidate))
    effective = max(minimum, baseline - margin)
    return {
        "effective_minimum": float(effective), "absolute": candidate >= minimum,
        "relative": candidate >= baseline - margin, "approved": candidate >= effective,
    }


def paired_bootstrap(baseline, candidate, draws, seed, margin=REGRESSION_MARGIN):
    """Return the actual resampling means and the indices used in the first draw."""
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if baseline.ndim != 1 or baseline.shape != candidate.shape or baseline.size < 2:
        raise ValueError("expected at least two aligned score pairs")
    if not all(np.all((values >= 0) & (values <= 1)) for values in (baseline, candidate)):
        raise ValueError("scores must be finite and in [0, 1]")
    if not 2 <= draws <= 20_000 or not 0 <= margin <= 1:
        raise ValueError("invalid resampling configuration")
    differences = candidate - baseline
    generator = rng_for(seed, 2)
    n = differences.size
    means = np.empty(draws)
    first_indices = generator.integers(n, size=n)
    means[0] = differences[first_indices].mean()
    for start in range(1, draws, 256):
        end = min(start + 256, draws)
        indices = generator.integers(n, size=(end - start, n))
        means[start:end] = differences[indices].mean(axis=1)
    rank = int((draws - 1) * (1 - 0.95))
    lower = float(np.partition(means, rank)[rank])
    return {
        "baseline": baseline.tolist(), "candidate": candidate.tolist(),
        "differences": differences.tolist(), "first_indices": first_indices.tolist(),
        "means": means.tolist(), "n": int(n), "delta": float(differences.mean()),
        "lower_bound": lower, "margin": margin, "confidence": 0.95,
        "passes": lower >= -margin,
    }


def bootstrap_scenarios(seed, draws, sample_size):
    generator = rng_for(seed, 3)
    transitions = generator.choice(4, size=max(200, sample_size), p=(0.74, 0.18, 0.04, 0.04))
    return {
        "Small fixture": paired_bootstrap([1] * 17 + [0, 0, 1], [1] * 17 + [1, 1, 0], draws, seed),
        "Simulated independent pairs": paired_bootstrap(
            (transitions == 0) | (transitions == 2), (transitions == 0) | (transitions == 1),
            draws, seed,
        ),
    }


def acceptance_reasons(quality, latency, cost, critical):
    return [
        name for name, passes in {
            "Quality below floor": quality >= QUALITY_FLOOR,
            "Latency above ceiling": latency <= LATENCY_LIMIT,
            "Cost above ceiling": cost <= COST_LIMIT,
            "Critical safety veto": critical == 0,
        }.items() if not passes
    ]


def acceptance_population(evidence, seed):
    generator = rng_for(seed, 4)
    points = [
        (f"Release {number:02}", *metrics, int(critical))
        for number, (metrics, critical) in enumerate(zip(
            generator.uniform((0.78, 0.8, 0.006), (0.995, 4.8, 0.032), (55, 3)),
            generator.random(55) < 0.14, strict=True,
        ), 1)
    ]
    points += [
        (name.capitalize(), row["quality"], row["p95_seconds"], row["mean_cost_usd"], len(row["critical_failures"]))
        for name, row in evidence.items()
    ]
    points += [
        ("Inclusive boundary", QUALITY_FLOOR, LATENCY_LIMIT, COST_LIMIT, 0),
        ("Inside volume, unsafe", 0.96, 1.7, 0.012, 1),
    ]
    return [
        {"name": name, "quality": float(quality), "p95_seconds": float(latency),
         "mean_cost_usd": float(cost), "critical": critical,
         "reasons": acceptance_reasons(quality, latency, cost, critical)}
        for name, quality, latency, cost, critical in points
    ]


def expected_failures(rate, fraction, duration, probability):
    if not np.isfinite(rate) or not np.isfinite(duration) or rate < 0 or duration < 0:
        raise ValueError("request rate and exposure duration must be finite and non-negative")
    if not np.all((np.asarray(fraction) >= 0) & (np.asarray(fraction) <= 1)):
        raise ValueError("traffic fractions must be in [0, 1]")
    if not np.all((np.asarray(probability) >= 0) & (np.asarray(probability) <= 1)):
        raise ValueError("failure probabilities must be in [0, 1]")
    return rate * fraction * duration * probability


def confidence_intervals(successes, n):
    if not isinstance(n, int) or not isinstance(successes, int) or n < 1 or not 0 <= successes <= n:
        raise ValueError("expected integer counts satisfying 0 <= successes <= n")
    p = successes / n
    z = NormalDist().inv_cdf(0.975)
    se = np.sqrt(p * (1 - p) / n)
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    radius = z * np.sqrt(se**2 + z**2 / (4 * n**2)) / denominator
    return {"p": p, "se": float(se), "wald": [float(p - z * se), float(p + z * se)],
            "wilson": [max(0.0, float(center - radius)), min(1.0, float(center + radius))]}


def zero_failure_upper(n, alpha=0.05):
    if n < 1 or not 0 < alpha < 1:
        raise ValueError("expected n >= 1 and 0 < alpha < 1")
    return float(-np.expm1(np.log(alpha) / n))


@dataclass(frozen=True)
class ReleaseManifest:
    code: str
    model: str
    prompt: str
    embedding: str
    index: str
    index_embedding: str
    knowledge: str
    index_knowledge: str
    tools: str
    tool_contract: str
    runtime: str
    runtime_tool_contract: str
    evaluation: str
    dependencies: str


def compatibility_issues(release):
    return [
        message for compatible, message in (
            (release.embedding == release.index_embedding, "Embedding model differs from index build"),
            (release.knowledge == release.index_knowledge, "Knowledge snapshot differs from index build"),
            (release.tool_contract == release.runtime_tool_contract, "Tool contract differs from runtime"),
        ) if not compatible
    ]


def manifest_scenarios():
    stable = ReleaseManifest(
        "app@a1", "model-1", "prompt-1", "embed-1", "index-1", "embed-1", "kb-1", "kb-1",
        "tools-1", "schema-1", "runtime-1", "schema-1", "eval-1", "lock@d1",
    )
    mismatched = replace(stable, code="app@a2", embedding="embed-2")
    rebuilt = replace(mismatched, index="index-2", index_embedding="embed-2")
    records = (
        ("Stable release", stable), ("Candidate requests new embedding", mismatched),
        ("Validation detects stale index", mismatched), ("Candidate rebuilds index", rebuilt),
        ("Code rollback keeps rebuilt index", replace(rebuilt, code=stable.code, embedding=stable.embedding)),
        ("Full rollback restores stable manifest", stable),
    )
    return [
        {"step": label, "manifest": asdict(release), "issues": compatibility_issues(release)}
        for label, release in records
    ]


# Serving allocation, deployment inventory and mirrored load describe different quantities.
STRATEGIES = {
    "All-at-once": ((0, 1), (0, 1), (0, 0), "Replace the active release at cutover."),
    "Rolling": ((0, .25, .50, .75, 1), (0, .25, .50, .75, 1), (0,) * 5,
                "Replace batches of instances. Equal capacity per instance in this example."),
    "Blue-green": ((0, 0, 1), (0, .50, .50), (0, 0, 0),
                   "Prepare two environments, then switch the serving route."),
    "Canary": ((0, *ROLLOUT_LEVELS), (0, .50, .50, .50, .50, .50), (0,) * 6,
               "Increase candidate traffic only after each stage meets its gate."),
    "Shadow": ((0, 0), (0, .50), (0, 1),
               "Mirror requests and discard candidate responses. Disable production side effects."),
    "A/B test": ((0, .50, .50), (0, .50, .50), (0, 0, 0),
                 "Keep the assigned cohorts stable while comparing user outcomes."),
}

LAYERS = {
    "Unit": (1, 1, 1, 1, 5, 5), "Integration": (2, 2, 3, 2, 4, 4),
    "Behavioral eval": (4, 4, 3, 4, 3, 3), "End-to-end": (5, 5, 4, 4, 2, 2),
    "Deployment smoke": (2, 2, 5, 1, 3, 2), "Monitoring": (5, 4, 5, 5, 1, 5),
}
TRADEOFFS = ("Time", "Cost", "Realism", "Coverage", "Failure localization", "Frequency")
TRIGGERS = ("Commit", "Pull request", "Merge to main", "Release candidate", "Deployment", "Scheduled")
VALIDATION_SCHEDULE = {
    "Application code": ((0,), (0, 1), (0, 1, 2), (1, 2, 3), (4, 5), (2, 5)),
    "System prompt": ((0,), (0, 2), (1, 2), (1, 2, 3), (4, 5), (2, 5)),
    "Model version": ((0,), (1, 2), (1, 2), (1, 2, 3), (4, 5), (2, 5)),
    "Embedding model": ((0,), (0, 1, 2), (1, 2, 3), (1, 2, 3), (4, 5), (2, 5)),
    "Knowledge snapshot": ((0,), (1, 2), (1, 2), (1, 2, 3), (4, 5), (2, 5)),
}
