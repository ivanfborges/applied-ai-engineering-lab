"""Numerical models for the Day 107 visual experiments."""

from dataclasses import dataclass
from itertools import product
from math import ceil, isfinite, sqrt
from statistics import NormalDist
from typing import Sequence

import numpy as np

from from_scratch import Claim, summarize_claims


EVIDENCE = ("supported", "contradicted", "insufficient")
FACTS = ("correct", "false", "unresolved")
CLAIM_EXAMPLE = (
    ("Workspace export available", Claim("supported", "correct")),
    ("Audit logs retained 90 days", Claim("supported", "false")),
    ("Exports arrive as CSV", Claim("insufficient", "correct")),
    ("Guest access is unrestricted", Claim("contradicted", "false")),
    ("Backup retention is 30 days", Claim("insufficient", "unresolved")),
)
COMPONENTS = ("System", "User query", "Tool definitions", "Tool results", "Retrieved texts", "History")
STRATEGIES = ("Unlimited history", "Sliding window", "Summary", "Selective retrieval", "Compression")
SAMPLE_SIZES = (20, 50, 100, 500, 1_000, 10_000)
STRATA_WEIGHTS = (0.9, 0.1)
STRATA_RATES = (0.01, 0.16)
WILSON_Z = 1.959963984540054
NORMAL = NormalDist()


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def validate_probabilities(*values: float) -> None:
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError("probabilities must lie in [0, 1]")


def rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def claim_replies(
    draws: np.ndarray, count: int, reliability: float, support: float, error: float
) -> list[tuple[Claim, ...]]:
    """Make supplied labels from a conditional source model and fixed draws."""
    validate_probabilities(reliability, support, error)
    if draws.ndim != 3 or draws.shape[2] != 5 or not 0 <= count <= draws.shape[1]:
        raise ValueError("expected a bank of five uniforms per claim and a valid claim count")
    replies = []
    for index, reply in enumerate(draws):
        claims = []
        length = 1 + index % count if count else 0
        for support_draw, source_draw, error_draw, contradiction_draw, resolution_draw in reply[:length]:
            supported = support_draw < support
            false = error_draw < error or (supported and source_draw >= reliability)
            contradiction_probability = 0.55 if false else 0.18
            if supported:
                evidence = "supported"
            else:
                evidence = "contradicted" if contradiction_draw < contradiction_probability else "insufficient"
            fact = "false" if false else "correct"
            claims.append(Claim(evidence, "unresolved" if resolution_draw < 0.10 else fact))
        replies.append(tuple(claims))
    return replies


def claim_metrics(reviews: Sequence[tuple[Claim, ...] | None]) -> dict[str, float | int | None]:
    result = summarize_claims(reviews)
    return {
        "micro": result.groundedness_micro.value, "macro": result.groundedness_macro,
        "contradicted": result.contradiction.value, "insufficient": result.insufficient_evidence.value,
        "false_claim": result.hallucination_claim.value, "false_reply": result.hallucination_response.value,
        "factual_coverage": result.factual_claim_coverage.value,
        "reply_coverage": result.factual_response_coverage.value,
        "claims": result.groundedness_micro.denominator,
    }


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    def metrics(self) -> dict[str, float | None]:
        total = self.tp + self.fp + self.tn + self.fn
        return {
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "specificity": ratio(self.tn, self.tn + self.fp),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fn + self.fp),
            "flag_rate": ratio(self.tp + self.fp, total),
            "prevalence": ratio(self.tp + self.fn, total),
            "accuracy": ratio(self.tp + self.tn, total),
        }


def confusion(positive: Sequence[float], negative: Sequence[float], threshold: float) -> Confusion:
    validate_probabilities(threshold)
    pos = np.asarray(positive)
    neg = np.asarray(negative)
    for scores in (pos, neg):
        if scores.ndim != 1 or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            raise ValueError("scores must be one-dimensional and lie in [0, 1]")
    tp, fp = int(np.sum(pos >= threshold)), int(np.sum(neg >= threshold))
    return Confusion(tp, fp, len(neg) - fp, len(pos) - tp)


def threshold_curve(positive: np.ndarray, negative: np.ndarray) -> dict[str, np.ndarray]:
    """Exact ROC and PR operating points. Equal scores enter together."""
    scores = np.r_[positive, negative]
    if not scores.size:
        raise ValueError("provide at least one score")
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    boundary = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), scores.size - 1]
    tp = np.r_[0, np.cumsum(order < len(positive))[boundary]]
    fp = np.r_[0, boundary + 1 - tp[1:]]
    return {
        "recall": tp / len(positive) if len(positive) else np.full(tp.shape, np.nan),
        "fpr": fp / len(negative) if len(negative) else np.full(fp.shape, np.nan),
        "precision": np.divide(tp, tp + fp, where=(tp + fp) > 0, out=np.full(tp.shape, np.nan)),
    }


def quantile(values: Sequence[float] | np.ndarray, p: float) -> float | None:
    if not 0 < p <= 1:
        raise ValueError("quantile fraction must lie in (0, 1]")
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or not np.isfinite(sample).all():
        raise ValueError("quantile sample must be one-dimensional and finite")
    if not sample.size:
        return None
    index = ceil(p * sample.size) - 1
    return float(np.partition(sample, index)[index])


def latency_sample(
    draws: np.ndarray, median: float, sigma: float, outliers: float, severity: float,
    slo: float, deadline: float
) -> dict:
    validate_probabilities(outliers)
    if median <= 0 or sigma < 0 or severity < 1 or min(slo, deadline) <= 0:
        raise ValueError("latency scale and deadlines must be positive and outlier multiplier at least one")
    base = median * np.exp(sigma * draws[:, 0])
    raw = base * np.where(draws[:, 1] < outliers, severity, 1)
    timeout = raw > deadline
    failed = (draws[:, 2] < 0.015) & ~timeout
    ok = ~(timeout | failed)
    success = raw[ok]
    probs = (0.50, 0.90, 0.95, 0.99)
    return {
        "success": success, "elapsed": np.minimum(raw, deadline), "failed": int(failed.sum()),
        "timeouts": int(timeout.sum()), "n": len(raw), "miss": float(np.mean(~ok | (raw > slo))),
        "mean": float(np.mean(success)) if len(success) else None,
        "quantiles": [quantile(success, p) for p in probs],
        "theory": [median * np.exp(sigma * NORMAL.inv_cdf(p)) for p in probs],
    }


def inference_timeline(
    input_tokens: int, output_tokens: int, queue: float, retrieval: float,
    prefill_speed: float, generation_speed: float, buffered: bool
) -> dict:
    """Model durations in seconds at one application-clock boundary."""
    if min(input_tokens, output_tokens, queue, retrieval) < 0 or min(prefill_speed, generation_speed) <= 0:
        raise ValueError("counts and delays must be nonnegative and speeds positive")
    stages = [
        ("Queue", queue), ("Retrieval", retrieval), ("Assembly", 0.12),
        ("Prefill", input_tokens / prefill_speed), ("Decode", output_tokens / generation_speed),
        ("Validation", 0.14),
    ]
    decode_start = sum(duration for _, duration in stages[:4])
    tokens = [decode_start + index / generation_speed for index in range(1, output_tokens + 1)]
    end = sum(duration for _, duration in stages)
    first = tokens[0] if tokens else None
    return {
        "stages": stages, "tokens": tokens, "model_ttft": first,
        "client_ttft": (end if buffered else first) if tokens else None,
        "tpot": 1 / generation_speed if len(tokens) > 1 else None,
        "throughput": generation_speed if len(tokens) > 1 else None,
        "retrieval": retrieval, "end": end, "buffered": buffered,
    }


def token_cost(input_tokens: int, output_tokens: int, input_price: float, output_price: float) -> float:
    if any(not isfinite(value) or value < 0 for value in (input_tokens, output_tokens, input_price, output_price)):
        raise ValueError("tokens and hypothetical prices must be finite and nonnegative")
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def context_series(turns: int, documents: int, chunk: int, limit: int) -> dict[str, list[dict]]:
    """Use a common conversation and budget across five hypothetical strategies."""
    if min(turns, chunk, limit) < 1 or documents < 0:
        raise ValueError("turns, chunk size and budget must be positive and documents nonnegative")
    series = {}
    for strategy in STRATEGIES:
        cumulative_tokens = 0
        cumulative_cost = 0.0
        rows = []
        for turn in range(1, turns + 1):
            history = (turn - 1) * 280
            retrieved = documents * chunk
            history_tokens, retrieval_tokens = history, retrieved
            history_retained, retrieval_retained = 1.0, 1.0
            if strategy == "Sliding window":
                history_tokens = min(history, 4 * 280)
                history_retained = history_tokens / history if history else 1.0
            elif strategy == "Summary" and history > 560:
                history_tokens, history_retained = 560 + 220, 0.78
            elif strategy == "Selective retrieval" and documents > 1:
                retrieval_tokens, retrieval_retained = ceil(documents / 2) * chunk, 0.85
            elif strategy == "Compression" and (history or retrieved):
                history_tokens, retrieval_tokens = ceil(0.55 * history), ceil(0.55 * retrieved)
                history_retained, retrieval_retained = 0.86, 0.86
            requested = [320, 80, 180, 75 + 15 * (turn % 3), retrieval_tokens, history_tokens]
            available = limit
            actual = []
            for component in requested:
                used = min(available, component)
                actual.append(used)
                available -= used
            history_mass = history * history_retained * (actual[-1] / history_tokens if history_tokens else 0)
            evidence_mass = retrieved * retrieval_retained * (actual[-2] / retrieval_tokens if retrieval_tokens else 0)
            retained = (history_mass + evidence_mass) / (history + retrieved) if history + retrieved else 1.0
            output = 150 + 10 * (turn % 5)
            cumulative_tokens += sum(actual) + output
            cumulative_cost += token_cost(sum(actual), output, 0.50, 2.00)
            rows.append({
                "components": actual, "requested": sum(requested), "input": sum(actual), "output": output,
                "retained": retained, "cumulative_tokens": cumulative_tokens, "cumulative_cost": cumulative_cost,
            })
        series[strategy] = rows
    return series


@dataclass(frozen=True)
class CostPolicy:
    input_tokens: int
    output_tokens: int
    input_price: float
    output_price: float
    probability: float
    retry: float
    evaluation: float
    retrieval: float = 0.0001

    def __post_init__(self) -> None:
        validate_probabilities(self.probability, self.retry)
        if not all(isfinite(value) and value >= 0 for value in (self.evaluation, self.retrieval)):
            raise ValueError("extra costs must be finite and nonnegative")
        token_cost(self.input_tokens, self.output_tokens, self.input_price, self.output_price)

    @property
    def inference(self) -> float:
        return token_cost(self.input_tokens, self.output_tokens, self.input_price, self.output_price)


ECONOMY = CostPolicy(1_600, 200, 0.35, 1.00, 0.45, 0.30, 0.00010)
RELIABLE = CostPolicy(2_000, 230, 0.55, 1.40, 0.92, 0.10, 0.00015)


def cost_expectation(policy: CostPolicy) -> tuple[float, float, float | None]:
    retry_probability = (1 - policy.probability) * policy.retry
    accepted = policy.probability * (1 + retry_probability)
    per_task = (1 + retry_probability) * (policy.inference + policy.retrieval) + policy.evaluation
    return accepted, per_task, ratio(per_task, accepted)


def task_costs(policy: CostPolicy, draws: np.ndarray) -> dict:
    if draws.ndim != 2 or draws.shape[1] != 3:
        raise ValueError("three uniforms per logical task are required")
    first = draws[:, 0] < policy.probability
    retry = ~first & (draws[:, 1] < policy.retry)
    accepted = int(np.sum(first | (retry & (draws[:, 2] < policy.probability))))
    attempts = int(len(draws) + retry.sum())
    total = attempts * (policy.inference + policy.retrieval) + len(draws) * policy.evaluation
    return {
        "tasks": len(draws), "attempts": attempts, "accepted": accepted, "total": total,
        "inference": attempts * policy.inference, "evaluation": len(draws) * policy.evaluation,
        "retrieval": attempts * policy.retrieval, "per_request": ratio(total, attempts),
        "per_task": ratio(total, len(draws)), "per_success": ratio(total, accepted),
    }


@dataclass(frozen=True)
class Objectives:
    latency: float
    cost: float
    success: float

    def minimization_vector(self) -> tuple[float, float, float]:
        return self.latency, self.cost, -self.success


def dominates(a: Objectives, b: Objectives) -> bool:
    pairs = tuple(zip(a.minimization_vector(), b.minimization_vector(), strict=True))
    return all(left <= right for left, right in pairs) and any(left < right for left, right in pairs)


def pareto_mask(points: Sequence[Objectives]) -> list[bool]:
    return [not any(dominates(other, point) for other in points) for point in points]


@dataclass(frozen=True)
class Limits:
    latency: float = 4.2
    cost: float = 0.006
    success: float = 0.80
    groundedness: float = 0.83
    hallucination: float = 0.095


def slo_compliance(configuration: dict, limits: Limits) -> bool:
    return (
        configuration["latency"] <= limits.latency and configuration["cost"] <= limits.cost
        and configuration["success"] >= limits.success
        and configuration["groundedness"] >= limits.groundedness
        and configuration["hallucination"] <= limits.hallucination
    )


def configuration_cloud(draws: np.ndarray) -> list[dict]:
    """Discrete configurations with explicit models for all three objectives."""
    configurations = []
    combinations = product(range(3), (1, 3, 6), (120, 320), (False, True), (False, True), (False, True))
    for tier, depth, output, compressed, verified, retry in combinations:
        context = 600 + depth * 520
        input_tokens = int(context * 0.63) if compressed else context
        ground = 0.64 + 0.065 * tier + 0.17 * (1 - np.exp(-depth / 2)) - 0.05 * compressed + 0.045 * verified
        hallucination = 0.17 - 0.03 * tier - 0.09 * (1 - np.exp(-depth / 3)) + 0.03 * compressed - 0.035 * verified
        first_pass = 0.47 + 0.07 * tier + 0.25 * ground - 0.30 * hallucination + 0.05 * (output == 320)
        policy = CostPolicy(input_tokens, output, (0.35, 0.85, 1.6)[tier], (1.1, 2.3, 4.0)[tier],
                            float(first_pass), 0.38 if retry else 0, 0.00022 if verified else 0)
        success, per_task, per_success = cost_expectation(policy)
        base = 0.24 + depth * 0.045 + input_tokens / (5_000 - tier * 700) + output / (110 - tier * 17)
        base += 0.37 * verified + 0.22 * compressed
        latency = base * np.exp(0.27 * draws[:, 0])
        latency += (draws[:, 1] < (1 - first_pass) * policy.retry) * base
        configurations.append({
            "tier": ("Small", "Medium", "Large")[tier], "depth": depth, "input": input_tokens,
            "context": context, "output": output, "compressed": compressed, "verified": verified,
            "retry": retry, "latency": quantile(latency, 0.95), "cost": per_success, "success": success,
            "groundedness": float(ground), "hallucination": float(hallucination), "per_task": per_task,
            "input_price": policy.input_price, "output_price": policy.output_price,
            "retry_probability": policy.retry, "first_pass": float(first_pass),
        })
    vectors = [Objectives(row["latency"], row["cost"], row["success"]) for row in configurations]
    for row, efficient in zip(configurations, pareto_mask(vectors), strict=True):
        row["pareto"] = efficient
    return configurations


def wilson_interval(failures: int | np.ndarray, sample_size: int) -> tuple:
    """Return the nominal 95% Wilson interval for binomial counts."""
    k = np.asarray(failures)
    if (sample_size <= 0 or not np.isfinite(k).all()
            or np.any((k < 0) | (k > sample_size) | (k != np.floor(k)))):
        raise ValueError("Wilson requires integer counts from zero through the positive sample size")
    p = k / sample_size
    z2 = WILSON_Z**2
    divisor = 1 + z2 / sample_size
    center = (p + z2 / (2 * sample_size)) / divisor
    width = WILSON_Z * np.sqrt(p * (1 - p) / sample_size + z2 / (4 * sample_size**2)) / divisor
    return np.where(k == 0, 0.0, center - width), np.where(k == sample_size, 1.0, center + width)


def weighted_strata(failures: Sequence, sizes: Sequence[int], population_weights: Sequence[float]):
    weights = np.asarray(population_weights)
    if len(weights) != len(failures) or len(weights) != len(sizes) or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("supply one population weight per stratum, summing to one")
    counts = np.asarray(failures)
    n = np.asarray(sizes)
    shape = (len(n),) + (1,) * (counts.ndim - 1)
    if np.any(n <= 0) or np.any((counts < 0) | (counts > n.reshape(shape))):
        raise ValueError("all strata require valid counts and positive sample sizes")
    return np.sum(weights.reshape(shape) * counts / n.reshape(shape), axis=0)


def sampling_experiment(seed: int, repetitions: int) -> dict:
    generator = rng(seed, 8)
    p = sum(weight * rate for weight, rate in zip(STRATA_WEIGHTS, STRATA_RATES, strict=True))
    samples = []
    for size in SAMPLE_SIZES:
        counts = generator.binomial(size, p, repetitions)
        low, high = wilson_interval(counts, size)
        estimate = counts / size
        low_risk = generator.binomial(size // 2, STRATA_RATES[0], repetitions)
        high_risk = generator.binomial(size - size // 2, STRATA_RATES[1], repetitions)
        samples.append({
            "n": size, "counts": counts.tolist(), "uniform": estimate.tolist(),
            "unweighted": ((low_risk + high_risk) / size).tolist(),
            "weighted": weighted_strata((low_risk, high_risk), (size // 2, size - size // 2), STRATA_WEIGHTS).tolist(),
            "coverage": float(np.mean((low <= p) & (p <= high))), "mean": float(estimate.mean()),
            "mae": float(np.mean(np.abs(estimate - p))), "se": sqrt(p * (1 - p) / size),
            "zero_upper": float(wilson_interval(0, size)[1]), "zeros": int(np.sum(counts == 0)),
        })
    return {"prevalence": p, "samples": samples}


def detected_prevalence(prevalence: float, sensitivity: float, specificity: float) -> float:
    validate_probabilities(prevalence, sensitivity, specificity)
    return sensitivity * prevalence + (1 - specificity) * (1 - prevalence)


def evaluator_sample(seed: int, prevalence: float, sensitivity: float, specificity: float,
                     size: int, repetitions: int) -> dict:
    p = detected_prevalence(prevalence, sensitivity, specificity)
    if min(size, repetitions) < 1:
        raise ValueError("evaluation requires positive sample size and repetitions")
    generator = rng(seed, 9)
    positives = generator.binomial(size, prevalence, repetitions)
    true_positive = generator.binomial(positives, sensitivity)
    false_positive = generator.binomial(size - positives, 1 - specificity)
    return {
        "expected": p, "truth": prevalence, "bias": p - prevalence,
        "samples": (true_positive + false_positive) / size,
        "se": sqrt(p * (1 - p) / size), "false_positive_mass": (1 - specificity) * (1 - prevalence),
    }
