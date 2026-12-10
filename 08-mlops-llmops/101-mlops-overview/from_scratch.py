"""Educational eligibility rules and a feature-mean monitoring statistic."""

import json
import math

import numpy as np


def finite_number(value, name, *, lower=0.0, upper=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number")
    if not np.isrealobj(value):
        raise ValueError(f"{name} must be real")
    value = float(value)
    if not math.isfinite(value) or value < lower or (upper is not None and value > upper):
        raise ValueError(f"{name} is outside its valid finite range")
    return value


def auc_gate(auc, minimum=0.8):
    """Equality passes; invalid evidence raises instead of silently passing."""
    auc = finite_number(auc, "auc", upper=1.0)
    minimum = finite_number(minimum, "minimum", upper=1.0)
    return {"eligible": auc >= minimum, "auc": auc, "minimum": minimum}


def evaluate_candidate(candidate, incumbent_auc, *, min_auc=0.85,
                       min_improvement=0.005, max_latency_ms=100.0, max_cost=0.4):
    """Four illustrative gates. Cost is currency units per 1,000 predictions."""
    incumbent_auc = finite_number(incumbent_auc, "incumbent_auc", upper=1.0)
    min_improvement = finite_number(min_improvement, "min_improvement", upper=1.0)
    max_latency_ms = finite_number(max_latency_ms, "max_latency_ms")
    max_cost = finite_number(max_cost, "max_cost")
    if not isinstance(candidate, dict) or not {"auc", "latency_ms", "cost"} <= candidate.keys():
        raise ValueError("candidate requires auc, latency_ms and cost")
    quality = auc_gate(candidate["auc"], min_auc)
    latency = finite_number(candidate["latency_ms"], "latency_ms")
    cost = finite_number(candidate["cost"], "cost")
    checks = {
        "absolute_quality": quality["eligible"],
        "relative_quality": quality["auc"] - incumbent_auc >= min_improvement,
        "latency": latency <= max_latency_ms,
        "cost": cost <= max_cost,
    }
    return {"eligible": all(checks.values()), "checks": checks}


def mean_shift(reference, current, threshold=0.5):
    """Absolute mean difference / reference population SD; alert uses strict >."""
    threshold = finite_number(threshold, "threshold")
    matrices = []
    for name, values in (("reference", reference), ("current", current)):
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError(f"{name} must be real")
        matrix = np.asarray(values, dtype=float)
        minimum_rows = 2 if name == "reference" else 1
        if (matrix.ndim != 2 or matrix.shape[0] < minimum_rows or matrix.shape[1] == 0
                or not np.isfinite(matrix).all()):
            raise ValueError(f"{name} requires a finite, nonempty 2D feature matrix")
        matrices.append(matrix)
    reference, current = matrices
    if reference.shape[1] != current.shape[1]:
        raise ValueError("reference and current must have the same feature count and order")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = reference.std(axis=0, ddof=0)
            if np.any(scale == 0):
                raise ValueError("constant reference features need a separate monitoring rule")
            scores = np.abs(current.mean(axis=0) - reference.mean(axis=0)) / scale
    except FloatingPointError as exc:
        raise ValueError("feature moments exceed floating-point range") from exc
    return {"scores": scores.tolist(),
            "drifted_features": np.flatnonzero(scores > threshold).tolist(),
            "threshold": threshold}


def main():
    rng = np.random.default_rng(42)
    reference = rng.normal(size=(1000, 3))
    current = rng.normal(size=(1000, 3))
    shifted = current.copy()
    shifted[:, 0] += 1.5
    # These operational values are authored fixtures, not timings or bills.
    fixtures = {
        "feasible": {"auc": 0.91, "latency_ms": 65.0, "cost": 0.28},
        "too_slow": {"auc": 0.94, "latency_ms": 180.0, "cost": 0.28},
    }
    report = {
        "data": "synthetic Gaussian windows; hypothetical policy fixtures",
        "seed": 42,
        "policy": {k: evaluate_candidate(v, 0.88) for k, v in fixtures.items()},
        "unchanged_distribution": mean_shift(reference, current),
        "shifted_distribution": mean_shift(reference, shifted),
        "interpretation_status": "author_review_required",
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
