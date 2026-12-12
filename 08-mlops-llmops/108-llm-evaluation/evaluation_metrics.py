"""Educational metrics for binary application and evaluator outcomes."""

from collections import Counter
from math import isclose, isfinite, sqrt
from statistics import NormalDist

import numpy as np


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _binary(values):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or not np.isin(values, [0, 1]).all():
        raise ValueError("Expected a nonempty one-dimensional binary sample")
    return values.astype(np.int8)


def _paired(left, right):
    left, right = _binary(left), _binary(right)
    if left.size != right.size:
        raise ValueError("Paired samples must have the same number of cases")
    return left, right


def pass_rates(outcomes, categories):
    outcomes = _binary(outcomes)
    categories = list(categories)
    if len(categories) != outcomes.size:
        raise ValueError("Each outcome needs a category")
    totals = Counter(categories)
    successes = Counter(category for category, outcome in zip(categories, outcomes) if outcome)
    slices = {category: successes[category] / count for category, count in totals.items()}
    return {"micro": float(outcomes.mean()), "macro": sum(slices.values()) / len(slices),
            "slices": slices, "counts": dict(totals)}


def transitions(baseline, candidate):
    baseline, candidate = _paired(baseline, candidate)
    return {
        "pass_to_pass": int(np.count_nonzero(baseline & candidate)),
        "fail_to_pass": int(np.count_nonzero((1 - baseline) & candidate)),
        "pass_to_fail": int(np.count_nonzero(baseline & (1 - candidate))),
        "fail_to_fail": int(np.count_nonzero((1 - baseline) & (1 - candidate))),
        "delta": float((candidate - baseline).mean()),
    }


def agreement(left, right):
    left, right = _paired(left, right)
    positive_left, positive_right = float(left.mean()), float(right.mean())
    observed = float((left == right).mean())
    expected = positive_left * positive_right + (1 - positive_left) * (1 - positive_right)
    return {"observed": observed, "expected": expected,
            "kappa": ratio(observed - expected, 1 - expected)}


def confusion(reference_failure, predicted_failure):
    reference, predicted = _paired(reference_failure, predicted_failure)
    tp = int(np.count_nonzero(reference & predicted))
    fp = int(np.count_nonzero((1 - reference) & predicted))
    fn = int(np.count_nonzero(reference & (1 - predicted)))
    tn = int(np.count_nonzero((1 - reference) & (1 - predicted)))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(reference),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "kappa": agreement(reference, predicted)["kappa"],
    }


def faithfulness(statuses):
    statuses = list(statuses)
    if any(status not in {"supported", "contradicted", "insufficient"} for status in statuses):
        raise ValueError("Unrecognized claim annotation")
    return ratio(statuses.count("supported"), len(statuses))


def _unit(value):
    return isfinite(value) and 0 <= value <= 1


def weighted_score(scores, weights):
    if not scores or scores.keys() != weights.keys():
        raise ValueError("Scores and weights must use the same nonempty dimensions")
    if not all(_unit(value) for value in (*scores.values(), *weights.values())):
        raise ValueError("Scores and weights must lie in [0, 1]")
    if not isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Weights must sum to one")
    return sum(scores[key] * weight for key, weight in weights.items())


def quality_gate(scores, minima):
    if not minima or not minima.keys() <= scores.keys():
        raise ValueError("Every gate must name an available score")
    if not all(_unit(value) for value in (*scores.values(), *minima.values())):
        raise ValueError("Scores and gate minima must lie in [0, 1]")
    blocked = [key for key, threshold in minima.items() if scores[key] < threshold]
    return {"accepted": not blocked, "blocked": blocked}


def proportion_intervals(successes, size, confidence=0.95):
    if (type(successes) is not int or type(size) is not int or size < 1
            or not 0 <= successes <= size or not 0 < confidence < 1):
        raise ValueError("Use integer counts with 0 <= successes <= size and confidence in (0, 1)")
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    p = successes / size
    se = sqrt(p * (1 - p) / size)
    correction = z**2 / size
    center = (p + correction / 2) / (1 + correction)
    half = z * sqrt(se**2 + z**2 / (4 * size**2)) / (1 + correction)
    lower = 0.0 if successes == 0 else max(0.0, center - half)
    upper = 1.0 if successes == size else min(1.0, center + half)
    return {"rate": p, "se": se, "wilson": [lower, upper],
            "normal": [p - z * se, p + z * se]}


def bootstrap_deltas(baseline, candidate, *, draws=2000, seed=42, paired=True):
    baseline, candidate = _paired(baseline, candidate)
    if type(draws) is not int or draws < 2:
        raise ValueError("Bootstrap needs at least two draws")
    rng = np.random.default_rng(seed)
    distribution = np.empty(draws)
    for start in range(0, draws, 256):
        end = min(start + 256, draws)
        indices = rng.integers(len(baseline), size=(end - start, len(baseline)))
        other = indices if paired else rng.integers(len(baseline), size=indices.shape)
        distribution[start:end] = (candidate[indices] - baseline[other]).mean(axis=1)
    return distribution


def percentile_interval(distribution, confidence=0.95):
    distribution = np.asarray(distribution)
    if (distribution.ndim != 1 or distribution.size < 2
            or not np.isfinite(distribution).all() or not 0 < confidence < 1):
        raise ValueError("Expected finite one-dimensional draws and confidence in (0, 1)")
    tail = (1 - confidence) / 2
    return np.quantile(distribution, [tail, 1 - tail]).tolist()


def win_rate(wins, losses, ties):
    if any(type(value) is not int or value < 0 for value in (wins, losses, ties)):
        raise ValueError("Pairwise counts must be nonnegative integers")
    return ratio(wins + 0.5 * ties, wins + losses + ties)


def pareto_front(cost, coverage, recall):
    points = np.column_stack((cost, coverage, recall)).astype(float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Pareto analysis needs nonempty, finite objectives")
    points[:, 0] *= -1
    return [
        i for i, point in enumerate(points)
        if not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))
    ]
