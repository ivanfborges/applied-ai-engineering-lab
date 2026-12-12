"""Educational one-sided paired percentile bootstrap for bounded scores."""

import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean


@dataclass(frozen=True)
class BootstrapResult:
    delta: float
    lower_bound: float
    passes: bool


def paired_bootstrap_gate(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    tolerance: float = 0.02,
    confidence: float = 0.95,
    n_resamples: int = 5_000,
    seed: int = 42,
) -> BootstrapResult:
    """Compare aligned scores for the same cases in the same order."""
    size = len(baseline)
    if size < 2 or size != len(candidate):
        raise ValueError("at least two aligned baseline and candidate scores are required")
    if not all(0 <= score <= 1 for scores in (baseline, candidate) for score in scores):
        raise ValueError("scores must be finite and in [0, 1]")
    if not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be in [0, 1]")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if type(n_resamples) is not int or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least two")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    differences = [new - old for old, new in zip(baseline, candidate, strict=True)]
    rng = random.Random(seed)
    draws = sorted(fmean(rng.choices(differences, k=size)) for _ in range(n_resamples))
    lower_index = math.floor((n_resamples - 1) * (1 - confidence))
    lower_bound = draws[lower_index]
    return BootstrapResult(fmean(differences), lower_bound, lower_bound >= -tolerance)


def main() -> None:
    baseline = [1] * 17 + [0, 0, 1]
    candidate = [1] * 17 + [1, 1, 0]
    config = {"tolerance": 0.02, "confidence": 0.95, "n_resamples": 5_000, "seed": 42}
    result = paired_bootstrap_gate(baseline, candidate, **config)
    report = {
        "synthetic": True,
        "pairs": len(baseline),
        "baseline_correct": sum(baseline),
        "candidate_correct": sum(candidate),
        **config,
        **asdict(result),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
