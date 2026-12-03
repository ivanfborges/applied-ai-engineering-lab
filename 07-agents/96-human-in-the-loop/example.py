"""Paired synthetic review policies; validation selection and held-out evaluation."""

from dataclasses import dataclass
import json
import math

import numpy as np


def finite_nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")


def probability(value: float, name: str) -> None:
    finite_nonnegative(value, name)
    if value > 1:
        raise ValueError(f"{name} must be <= 1")


@dataclass(frozen=True)
class Costs:
    review: float = 10.0
    safe_rejection: float = 30.0
    detection: float = 0.9
    false_rejection: float = 0.05

    def __post_init__(self):
        finite_nonnegative(self.review, "review")
        finite_nonnegative(self.safe_rejection, "safe_rejection")
        probability(self.detection, "detection")
        probability(self.false_rejection, "false_rejection")


def expected_costs(p: float, impact: float, costs: Costs) -> tuple[float, float]:
    probability(p, "p")
    finite_nonnegative(impact, "impact")
    return (p * impact, costs.review + p * (1 - costs.detection) * impact
            + (1 - p) * costs.false_rejection * costs.safe_rejection)


@dataclass(frozen=True)
class Batch:
    p: np.ndarray
    impact: np.ndarray
    estimated_p: np.ndarray
    harmful: np.ndarray
    reviewer_rejects: np.ndarray

    def __post_init__(self):
        arrays = [np.asarray(getattr(self, name)) for name in self.__dataclass_fields__]
        if any(a.ndim != 1 or a.size == 0 or a.shape != arrays[0].shape for a in arrays):
            raise ValueError("batch arrays must be nonempty, one-dimensional and aligned")
        for name, array in zip(self.__dataclass_fields__, arrays):
            if name in {"harmful", "reviewer_rejects"}:
                if array.dtype != np.bool_:
                    raise ValueError(f"{name} must be boolean")
            else:
                if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                    raise ValueError(f"{name} must contain finite numbers")
                if (array < 0).any() or (name != "impact" and (array > 1).any()):
                    raise ValueError(f"invalid {name} range")
            owned = array.copy()
            owned.flags.writeable = False
            object.__setattr__(self, name, owned)


def generate(n: int, seed: int, costs: Costs = Costs()) -> Batch:
    if type(n) is not int or n < 1 or type(seed) is not int or seed < 0:
        raise ValueError("n must be positive and seed nonnegative integers")
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.30, n)
    impact = rng.choice([100.0, 500.0, 2000.0], n)
    estimated_p = np.clip(p + rng.normal(0, 0.05, n), 0, 1)
    harmful = rng.random(n) < p
    reviewer_rejects = rng.random(n) < np.where(
        harmful, costs.detection, costs.false_rejection)
    return Batch(p, impact, estimated_p, harmful, reviewer_rejects)


def review_mask(batch: Batch, threshold: float) -> np.ndarray:
    finite_nonnegative(threshold, "threshold")
    return batch.estimated_p * batch.impact >= threshold


def evaluate(batch: Batch, review: np.ndarray, costs: Costs = Costs()) -> dict:
    review = np.asarray(review)
    if review.dtype != np.bool_ or review.shape != batch.p.shape:
        raise ValueError("review mask must be an aligned boolean array")
    rejected = review & batch.reviewer_rejects
    harmful_executions = batch.harmful & ~rejected
    safe_rejections = ~batch.harmful & rejected
    losses = (batch.impact * harmful_executions + costs.review * review
              + costs.safe_rejection * safe_rejections)
    autonomous = ~review
    n_auto = int(autonomous.sum())
    return {
        "review_rate": float(review.mean()),
        "autonomous_coverage": float(autonomous.mean()),
        "harmful_executions": int(harmful_executions.sum()),
        "safe_rejections": int(safe_rejections.sum()),
        "selective_loss": (float((batch.impact * batch.harmful)[autonomous].mean())
                           if n_auto else None),
        "cost_per_action": float(losses.mean()),
    }


def select_threshold(batch: Batch, thresholds: tuple[float, ...],
                     costs: Costs = Costs()) -> float:
    if not thresholds:
        raise ValueError("at least one threshold is required")
    # Stable tie rule: the first candidate wins; callers document candidate order.
    return min(thresholds, key=lambda t: evaluate(batch, review_mask(batch, t), costs)["cost_per_action"])


def main() -> None:
    costs = Costs()
    thresholds = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 1000.0)
    for seed in (42, 43, 44):
        validation = generate(10_000, seed, costs)
        test = generate(10_000, seed + 1000, costs)
        selected = select_threshold(validation, thresholds, costs)
        for name, mask in (
            ("autonomous", np.zeros(test.p.size, dtype=bool)),
            ("full_review", np.ones(test.p.size, dtype=bool)),
            ("selected_review", review_mask(test, selected)),
        ):
            print(json.dumps({"seed": seed, "test_seed": seed + 1000,
                              "policy": name, "selected_threshold": selected,
                              **evaluate(test, mask, costs)}, allow_nan=False))


if __name__ == "__main__":
    main()
