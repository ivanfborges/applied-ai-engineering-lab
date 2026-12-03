"""Numerical identities, controller contracts, information boundaries and resources."""

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from example import INITIAL, SOURCE, evaluate, make_reviser
from from_scratch import Feedback
from lab_simulation import (
    POLICIES, CostModel, analytical_correctness, correctness_surface, cost_study,
    deterministic_runs, episode_rows, evaluator_study, metrics, observed_gain,
    pareto_mask, policy_episode, proxy_study, run_reflection, safe_ratio,
    simulate_correctness, simulate_noisy_evaluator, summarize_policies, validation_dimensions,
)


@pytest.mark.parametrize("p0", [0., .7, 1.])
@pytest.mark.parametrize("a,b", [(0, 0), (1, 1), (0, .5), (.5, 0), (.2, .3), (.8, .8), (1, 0), (0, 1)])
def test_closed_form_and_probability_bounds(p0, a, b):
    iterative = analytical_correctness(p0, a, b, 20)
    closed = analytical_correctness(p0, a, b, 20, closed_form=True)
    np.testing.assert_allclose(iterative, closed, atol=1e-14)
    assert ((iterative >= 0) & (iterative <= 1)).all()


def test_nonconvergent_boundary_and_undefined_fixed_point():
    np.testing.assert_array_equal(analytical_correctness(1, 1, 1, 4), [1, 0, 1, 0, 1])
    np.testing.assert_array_equal(analytical_correctness(.7, 0, 0, 3, closed_form=True), [.7]*4)


def test_surface_agrees_with_pointwise_recurrence():
    a, b, z = correctness_surface(.7, 7, 11)
    for j, i in ((0, 0), (10, 10), (3, 7), (10, 0)):
        assert z[j, i] == pytest.approx(analytical_correctness(.7, float(a[j, i]), float(b[j, i]), 7)[-1])


@pytest.mark.parametrize("args", [(1.1, .2, .1, 2), (.5, -.1, .1, 2), (.5, .2, float("nan"), 2), (.5, .2, .1, -1)])
def test_invalid_probability_inputs(args):
    with pytest.raises(ValueError):
        analytical_correctness(*args)


def test_monte_carlo_reproducibility_and_previous_state_update():
    first = simulate_correctness(.7, .3, .1, 10, 1000, 42)
    np.testing.assert_array_equal(first, simulate_correctness(.7, .3, .1, 10, 1000, 42))
    flipped = simulate_correctness(1, 1, 1, 3, 100, 42)
    assert flipped[0].all() and not flipped[1].any() and flipped[2].all() and not flipped[3].any()
    assert abs(first.mean(axis=1)[-1] - analytical_correctness(.7, .3, .1, 10)[-1]) < .07


def test_initial_acceptance_and_two_targeted_repairs():
    def forbidden(*args):
        pytest.fail("already valid candidate must not be revised")
    valid = run_reflection(SOURCE.expected(), evaluate, forbidden)
    assert valid["accepted"] and valid["revisions"] == 0 and valid["evaluator_calls"] == 1
    fixed = run_reflection(INITIAL, evaluate, make_reviser("guided"))
    assert fixed["accepted_candidate"] == SOURCE.expected() and fixed["revisions"] == 2


@pytest.mark.parametrize("cap", [0, 1, 2, 5])
@pytest.mark.parametrize("strategy", ["blind", "oscillating", "guided"])
def test_budget_and_acceptance_separation(cap, strategy):
    r = run_reflection(INITIAL, evaluate, make_reviser(strategy), max_revisions=cap)
    assert r["revisions"] <= cap and r["evaluator_calls"] == r["revisions"] + 1
    assert (r["accepted_candidate"] is not None) == r["accepted"]
    assert r["disposition"] == ("accepted" if r["accepted"] else "escalated")


def test_cycle_errors_and_stagnation_are_distinct():
    blind = run_reflection(INITIAL, evaluate, make_reviser("blind"))
    assert blind["status"] == "cycle_detected" and blind["revisions"] == 1
    initial = {**INITIAL, "total_cents": 36000}
    cycle = run_reflection(initial, evaluate, make_reviser("oscillating"), patience=5)
    assert cycle["status"] == "cycle_detected" and cycle["revisions"] == 2
    assert cycle["history"][-1]["repeated"] and cycle["history"][-1]["repeated_errors"]
    plateau = deterministic_runs()["Bounded reflection"]
    assert plateau["status"] == "stagnated" and not plateau["history"][-1]["repeated"]
    assert plateau["history"][-1]["repeated_errors"]


def test_regression_preserves_best_and_initial():
    r = deterministic_runs()["Regression"]
    assert r["best_candidate"] == INITIAL
    assert r["best_score"] == .5 and r["history"][-1]["score"] == 0
    assert r["accepted_candidate"] is None
    assert INITIAL["quantity"] == 3


def test_utility_stops_without_peeking_at_future():
    r = run_reflection(INITIAL, evaluate, make_reviser("blind"), enhanced=False,
                       value=12, expected_gain=observed_gain)
    assert r["status"] == "utility_stop" and r["revisions"] == 1
    assert r["history"][0]["expected_gain"] == .25
    assert r["history"][1]["expected_gain"] == 0
    assert all(row["iteration"] <= 1 for row in r["history"])


def test_synthetic_cost_latency_and_tokens_accumulate():
    model = CostModel()
    r = run_reflection(INITIAL, evaluate, make_reviser("guided"), costs=model)
    assert r["cost"] == 2 + 3*.5 + 2*1.5
    assert r["latency"] == 2 + 3*.4 + 2*1.3
    assert r["tokens"] == 120 + 3*40 + 2*90
    assert [row["cost"] for row in r["history"]] == [2.5, 4.5, 6.5]
    with pytest.raises(ValueError):
        CostModel(evaluation_cost=-1)


def test_noise_channel_delivers_no_ground_truth_fields():
    rng = np.random.default_rng(42)
    accepts_all = simulate_noisy_evaluator(1, 0, rng)
    rejects_all = simulate_noisy_evaluator(0, 1, rng)
    assert accepts_all(INITIAL) == Feedback(1, (), True)
    assert rejects_all(SOURCE.expected()) == Feedback(0, ("unverified",), False)
    assert set(asdict(rejects_all(INITIAL))) == {"score", "defects", "mandatory_ok"}


def test_gate_only_control_has_no_privileged_repair():
    # Identical zero-noise bits must give identical traces with the same proposals.
    for seed in range(6):
        noisy = policy_episode("noisy", INITIAL, seed, fpr=0, fnr=0)
        exact = policy_episode("independent", INITIAL, seed, gate_only_control=True)
        assert noisy["history"] == exact["history"]


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_budget_initial_pairing_and_reproducibility(policy):
    first = policy_episode(policy, INITIAL, 42)
    assert first == policy_episode(policy, INITIAL, 42)
    assert first["generation_calls"] + first["evaluator_calls"] + first["revision_calls"] <= 12
    assert not first["initial_correct"]


def test_metrics_empty_denominators_and_paired_tasks():
    assert np.isnan(safe_ratio(0, 0))
    data = episode_rows(42, 12, 2)
    for _, task in data.groupby(["seed", "task"]):
        assert task.initial_correct.nunique() == 1
    empty = metrics(data.head(0))
    assert np.isnan(empty["success"]) and np.isnan(empty["cost_per_success"])
    summary = summarize_policies(data)
    assert len(summary) == 7 and summary.success.between(0, 1).all()
    exact = summary[summary.policy == "independent"].iloc[0]
    assert exact.success == 1 and exact.false_accept_all == 0


def test_noise_grid_zero_error_matches_control():
    data = evaluator_study(42, 12, 2, (0.,))
    noisy = data[data.policy == "noisy"].iloc[0]
    exact = data[data.policy == "independent"].iloc[0]
    for key in ("success", "revisions", "regression", "false_accept_all"):
        assert noisy[key] == exact[key]


def test_zero_success_cost_is_undefined_and_pareto_is_directional():
    runs, data = cost_study()
    assert not runs["blind | cap=5 | budget"]["accepted"]
    assert np.isnan(safe_ratio(runs["blind | cap=5 | budget"]["cost"], 0))
    np.testing.assert_array_equal(pareto_mask(np.array([1., 2., 3.]), np.array([.5, .5, 1.])), [True, False, True])


def test_proxy_divergence_is_derived_and_grounded_improves():
    data = proxy_study()
    biased = data[data.strategy == "Proxy optimization"]
    grounded = data[data.strategy == "Grounded correction"]
    assert biased.proxy.iloc[-1] > biased.proxy.iloc[0]
    assert biased.true_quality.iloc[-1] < biased.true_quality.iloc[0]
    assert biased.invalid_citations.iloc[-1] > biased.invalid_citations.iloc[0]
    assert grounded.true_quality.iloc[-1] == 1


def test_acceptance_space_matches_discrete_gate():
    assert validation_dimensions(SOURCE.expected()) == (1, 1, 1)
    assert validation_dimensions(INITIAL) == pytest.approx((2/3, .75, 0))
