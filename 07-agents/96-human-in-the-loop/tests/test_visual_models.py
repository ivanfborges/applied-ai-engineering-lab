"""Independent routing, denominator, expectation, calibration and queue checks."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import Costs, expected_costs
from hitl_simulation import (Population, QueueConfig, calibration, cost_surface, evaluate,
                             non_dominated, population, route, routed, shift_experiment,
                             simulate_queue, sweep)


@pytest.mark.parametrize("risk,expected", [(0., "auto"), (24.99, "auto"), (25., "review"),
                                         (2999., "review"), (3000., "escalate")])
def test_routing_boundaries(risk, expected):
    actual = route(np.array([.1]), np.array([risk*10]), np.array([False]), np.array([True]))
    assert actual[0] == expected


def test_zero_probability_mandatory_and_authorization_override():
    r = route(np.zeros(3), np.ones(3)*1000, np.array([False, True, True]), np.array([True, True, False]))
    assert r.tolist() == ["auto", "review", "blocked"]
    assert route(np.zeros(1), np.ones(1), np.array([False]), np.array([True]), 0, 0)[0] == "escalate"


def test_truth_never_changes_routing():
    d = population(100, 42)
    changed = replace(d, harmful=~d.harmful, p=1-d.p)
    np.testing.assert_array_equal(routed(d), routed(changed))


def test_cost_matches_independent_single_action_formula():
    d = Population(np.array([0]), np.array([.2]), np.array([.2]), np.array([100.]),
                   np.array([True]), np.array([False]), np.array([True]),
                   np.array([True]), np.array([.99]))
    costs = Costs()
    _, expected = expected_costs(.2, 100, costs)
    assert evaluate(d, np.array(["review"]), costs)["expected_cost_per_action"] == pytest.approx(expected)
    assert evaluate(d, np.array(["auto"]), costs)["expected_cost_per_action"] == 20
    assert evaluate(d, np.array(["blocked"]), costs)["expected_cost_per_action"] == 24


def test_zero_coverage_and_no_execution_denominators():
    d = population(100, 42)
    all_blocked = evaluate(d, np.full(100, "blocked"))
    assert all_blocked["selective_risk"] is None
    assert all_blocked["harmful_rate_executed"] is None
    assert all_blocked["harmful_rate_all"] == 0
    assert all_blocked["autonomous_coverage"] == 0
    assert evaluate(d, ["blocked"]*100) == all_blocked


def test_policy_constraints_and_paired_reviewer_outcomes():
    d = population(1000, 42)
    guarded = routed(d)
    assert not ((guarded == "auto") & d.mandatory).any()
    assert np.all(guarded[~d.eligible] == "blocked")
    assert evaluate(d, routed(d, policy="autonomous"))["mandatory_auto_violations"] > 0
    np.testing.assert_array_equal(routed(d), routed(population(1000, 42)))
    assert evaluate(d, guarded) == evaluate(d, guarded)


def test_calibration_exact_bins_include_one_and_ignore_empty():
    rows, metrics = calibration(np.array([0., 0., 1., 1.]), np.array([False, False, True, True]))
    assert [r["bin"] for r in rows] == [0, 9]
    assert metrics == {"brier": 0., "ece": 0.}
    _, bad = calibration(np.array([0., 1.]), np.array([True, False]))
    assert bad == {"brier": 1., "ece": 1.}


def test_surface_and_sweep_match_pointwise_and_no_shape_assumption():
    d = population(200, 42)
    z = cost_surface(d, [0, 25], [.5, 1])
    assert z.shape == (2, 2)
    assert z[1, 1] == evaluate(d, routed(d, 25), Costs(detection=1))["expected_cost_per_action"]
    rows = sweep(d)
    assert rows.autonomous_coverage.iloc[0] == 0
    assert rows.review_rate.between(0, 1).all()


def test_pareto_uses_all_three_objectives():
    rows = [{"cost_per_action": c, "harmful_rate_all": h, "review_workload": w}
            for c, h, w in [(1, .1, 10), (2, .2, 11), (3, 0, 1)]]
    assert non_dominated(rows) == [True, False, True]


@pytest.mark.parametrize("arrival", [8., 24., 40.])
def test_queue_accounting_deadlines_and_capacity(arrival):
    config = QueueConfig(arrival_rate=arrival)
    jobs, snapshots, summary = simulate_queue(config, 42)
    assert summary["review_arrivals"] == summary["completed"]+summary["expired"]+summary["backlog"]
    assert 0 <= summary["busy_fraction"] <= 1
    assert all(s["busy"] <= config.reviewers and s["queue"] >= 0 for s in snapshots)
    assert all(sum(i is not None for i in s["active_ids"]) == s["busy"] for s in snapshots)
    done = jobs[jobs.status == "completed"]
    assert (done.finish < done.deadline).all()
    assert (done.start >= done.arrival).all()
    assert summary == simulate_queue(config, 42)[2]


def test_no_review_queue_and_no_completions_are_explicit():
    jobs, snapshots, summary = simulate_queue(QueueConfig(review_fraction=0), 42)
    assert jobs.empty and summary["completed"] == summary["backlog"] == 0
    assert summary["mean_completed_latency"] is None


def test_shift_has_separate_splits_and_frozen_shift_threshold():
    rows, diagrams, meta = shift_experiment(200, 42)
    assert len(rows) == len(diagrams) == 6
    assert rows[-1]["threshold"] == rows[0]["threshold"]
    assert len({meta["calibration_seed"], meta["validation_seed"], meta["test_seed"]}) == 3


@pytest.mark.parametrize("kwargs", [dict(t1=-1), dict(t1=30, t2=20), dict(t2=float("nan")), dict(policy="unknown")])
def test_invalid_policy(kwargs):
    d = population(10, 42)
    with pytest.raises(ValueError):
        routed(d, **kwargs)


@pytest.mark.parametrize("kwargs", [dict(reviewers=0), dict(mean_service=0), dict(review_fraction=2),
                                   dict(arrival_rate=float("inf")), dict(ttl=-1)])
def test_invalid_queue(kwargs):
    with pytest.raises(ValueError):
        QueueConfig(**kwargs)
