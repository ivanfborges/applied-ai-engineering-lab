"""Exact combinatorics, degenerate cases and reproducible Monte Carlo checks."""

from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from from_scratch import majority_probability, simulate_agents


@pytest.mark.parametrize("p", [0, 0.2, 0.5, 0.8, 1])
def test_three_agent_polynomial(p):
    assert majority_probability(p, 3) == pytest.approx(3 * p**2 - 2 * p**3)


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_exact_tail_matches_exhaustive_binary_states(n):
    p = 0.7
    expected = sum(p**sum(bits) * (1 - p)**(n - sum(bits))
                   for bits in product((0, 1), repeat=n) if sum(bits) > n // 2)
    assert majority_probability(p, n) == pytest.approx(expected)


@pytest.mark.parametrize("n", [1, 3, 9, 101])
def test_endpoints_and_shared_limit(n):
    assert majority_probability(0, n) == 0
    assert majority_probability(1, n) == 1
    assert majority_probability(0.5, n) == pytest.approx(0.5)
    assert majority_probability(0.8, n, 1) == pytest.approx(0.8)


@pytest.mark.parametrize("rho", [0, 0.5, 1])
def test_linear_mixture_identity(rho):
    assert majority_probability(0.8, 3, rho) == pytest.approx(rho * 0.8 + (1 - rho) * 0.896)


def test_below_chance_voting_can_worsen_accuracy():
    assert majority_probability(0.2, 9) < 0.2


@pytest.mark.parametrize("n,rho", [(3, 0), (5, 0.5), (9, 1)])
def test_simulation_matches_theory_with_sampling_tolerance(n, rho):
    result = simulate_agents(n_agents=n, shared_probability=rho)
    assert abs(result.majority - result.expected_majority) < 6 * result.majority_se
    assert abs(result.paired_gain - (result.expected_majority - 0.8)) < 6 * result.paired_gain_se + 1e-12


@pytest.mark.parametrize("settings", [{"n_agents": 1}, {"shared_probability": 1}])
def test_identical_votes_have_zero_paired_gain(settings):
    result = simulate_agents(n_tasks=23_001, **settings)
    assert result.single == result.majority
    assert result.paired_gain == result.paired_gain_se == 0


@pytest.mark.parametrize("p", [0, 1])
def test_deterministic_correctness_endpoints(p):
    result = simulate_agents(accuracy=p, n_tasks=100)
    assert result.single == result.majority == p
    assert result.majority_se == result.paired_gain_se == 0


def test_reproducible_across_batch_boundary():
    assert simulate_agents(n_tasks=10_001) == simulate_agents(n_tasks=10_001)


@pytest.mark.parametrize("settings", [
    {"accuracy": -0.1}, {"accuracy": float("nan")}, {"accuracy": True},
    {"accuracy": "0.8"}, {"shared_probability": float("inf")},
    {"shared_probability": 1.1}, {"n_agents": 0}, {"n_agents": 2},
    {"n_agents": True}, {"n_agents": 103}, {"n_tasks": 1}, {"n_tasks": 2.5},
    {"seed": -1}, {"seed": True},
])
def test_invalid_simulation_arguments(settings):
    with pytest.raises(ValueError):
        simulate_agents(**settings)
