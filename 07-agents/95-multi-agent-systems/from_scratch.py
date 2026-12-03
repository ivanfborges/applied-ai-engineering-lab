"""Synthetic binary correctness voting; no agents, messages or models are run."""

from dataclasses import asdict, dataclass
import json
from math import comb, fsum, isfinite, sqrt
from numbers import Real

import numpy as np


def probability(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite probability")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return float(value)


def agent_count(n_agents: int) -> None:
    if type(n_agents) is not int or not 1 <= n_agents <= 101 or n_agents % 2 == 0:
        raise ValueError("n_agents must be odd and between 1 and 101")


def majority_probability(accuracy: float, n_agents: int,
                         shared_probability: float = 0.0) -> float:
    """Exact binomial tail mixed with a single shared Bernoulli outcome."""
    p = probability(accuracy, "accuracy")
    rho = probability(shared_probability, "shared_probability")
    agent_count(n_agents)
    independent = fsum(comb(n_agents, k) * p**k * (1 - p)**(n_agents - k)
                       for k in range(n_agents // 2 + 1, n_agents + 1))
    return rho * p + (1 - rho) * independent


@dataclass(frozen=True)
class VotingResult:
    accuracy: float
    n_agents: int
    shared_probability: float
    n_tasks: int
    seed: int
    single: float
    majority: float
    expected_majority: float
    majority_se: float
    paired_gain: float
    paired_gain_se: float


def simulate_agents(accuracy: float = 0.8, n_agents: int = 3,
                    shared_probability: float = 0.0, n_tasks: int = 100_000,
                    seed: int = 42) -> VotingResult:
    """Sample correctness indicators in bounded batches, preserving paired gain."""
    expected = majority_probability(accuracy, n_agents, shared_probability)
    p = float(accuracy)
    rho = float(shared_probability)
    if type(n_tasks) is not int or n_tasks < 2:
        raise ValueError("n_tasks must be an integer of at least 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    single_count = majority_count = gain_sum = gain_square_sum = 0
    for start in range(0, n_tasks, 10_000):
        size = min(10_000, n_tasks - start)
        correct = rng.random((size, n_agents)) < p
        shared = rng.random(size) < rho
        shared_outcome = rng.random(size) < p
        correct[shared] = shared_outcome[shared, None]
        majority = correct.sum(axis=1) > n_agents // 2
        single = correct[:, 0]
        delta = majority.astype(np.int64) - single.astype(np.int64)
        single_count += int(single.sum())
        majority_count += int(majority.sum())
        gain_sum += int(delta.sum())
        gain_square_sum += int((delta * delta).sum())
    observed = majority_count / n_tasks
    gain = gain_sum / n_tasks
    variance = max(0.0, (gain_square_sum - gain_sum**2 / n_tasks) / (n_tasks - 1))
    return VotingResult(p, n_agents, rho, n_tasks, seed, single_count / n_tasks,
                        observed, expected, sqrt(observed * (1 - observed) / n_tasks),
                        gain, sqrt(variance / n_tasks))


def main() -> None:
    for n_agents in (3, 5, 9):
        for rho in (0.0, 0.5, 1.0):
            print(json.dumps(asdict(simulate_agents(n_agents=n_agents,
                                                   shared_probability=rho)), sort_keys=True))


if __name__ == "__main__":
    main()
