"""Independent invariants, analytic agreement and synthetic evaluation semantics."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_models import (
    Config, Strategy, build_experiments, correlated_failures, evaluate,
    expected_correct, expected_latency, pareto_mask, reliability, strategies, summarize, wilson, workload,
)
from scenarios import SCENARIOS, run_scenario


@pytest.mark.parametrize("p,q,expected", [(0, 0, 0), (0, .7, .7), (1, .7, 1), (.8, 0, .8), (.8, 1, 1), (.8, .7, .94)])
def test_reliability_boundaries(p, q, expected):
    assert float(reliability(p, q)) == pytest.approx(expected)
    assert float(reliability(p, q, 0)) == p


@pytest.mark.parametrize("value", [-.1, 1.1, float("nan"), float("inf")])
def test_invalid_probabilities_rejected(value):
    with pytest.raises(ValueError):
        reliability(value, .5)


@pytest.mark.parametrize("kwargs", [{"tasks": 0}, {"tasks": 200001}, {"budget": 3}, {"seed": -1},
                                   {"primary_success": 2}, {"live_cost": -1}, {"change_rate": float("nan")}])
def test_config_limits(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
def test_actual_scenarios_and_span_tree(scenario):
    trace = run_scenario(scenario)
    assert trace["status"] == scenario.expected
    events, spans = trace["events"], trace["spans"]
    assert len({event["trace_id"] for event in events}) == 1
    assert len({span["trace_id"] for span in spans}) == 1
    roots = [span for span in spans if span["parent_span_id"] is None]
    assert len(roots) == 1
    root = roots[0]
    ids = {span["span_id"] for span in spans}
    assert len(ids) == len(spans)
    assert all(event["span_id"] in ids for event in events)
    by_id = {span["span_id"]: span for span in spans}
    for event in events:
        span = by_id[event["span_id"]]
        assert span["start_seconds"] <= event["elapsed_seconds"] <= span["end_seconds"]
        if event["event"] in ("tool_failed", "tool_returned", "tool_rejected"):
            assert span["operation"] in ("primary_tool", "fallback_tool")
        if event["event"] in ("result_accepted", "result_rejected"):
            assert span["operation"] in ("result_validation", "fallback_validation")
    assert all(root["start_seconds"] <= span["start_seconds"] <= span["end_seconds"] <= root["end_seconds"] for span in spans)
    assert all(span["parent_span_id"] == root["span_id"] for span in spans if span is not root)
    assert [event["elapsed_seconds"] for event in events] == sorted(event["elapsed_seconds"] for event in events)
    terminal = next(i for i, event in enumerate(events) if event["event"] == "task_finished")
    assert terminal == len(events)-1
    assert events[-1]["state"] == scenario.expected.upper()
    assert trace["calls"] <= scenario.budget
    assert all(event["budget_remaining"] >= 0 for event in events)


def test_common_workload_is_repeatable_and_ground_truth_is_separate():
    config = Config(tasks=1000)
    first, second = workload(config), workload(config)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, workload(replace(config, budget=0, max_age=0)))
    valid = first.cache_valid
    assert np.array_equal(first.loc[valid, "cache_correct"], (first.loc[valid, "cache_quantity"] == first.loc[valid, "truth_quantity"]))
    assert not first.equals(workload(replace(config, seed=101)))


def test_paired_results_partition_and_denominators():
    lab = build_experiments(Config(tasks=1000))
    for _, rows in lab["rows"].groupby("strategy"):
        summary = summarize(rows)
        assert rows.task_id.nunique() == 1000
        assert sum(rows.category.value_counts()) == 1000
        assert summary["correct_rate"] <= summary["accepted_rate"]
        assert summary["correct_rate"] == rows.correct.sum()/1000
        assert summary["cost_per_success"] == pytest.approx(rows.simulated_cost_units.sum()/rows.correct.sum())
        assert np.all(rows.correct <= rows.accepted)
        assert np.all(rows.calls <= 2)
    table = lab["summary"]
    assert table.iloc[1].accepted_rate > table.iloc[-1].accepted_rate
    assert table.iloc[-1].incorrect_accepted_rate < table.iloc[1].incorrect_accepted_rate
    assert (lab["outcomes"].sum(axis=1) == 1000).all()


def test_zero_success_and_budget_zero_are_explicit():
    config = Config(tasks=100, budget=0)
    rows = evaluate(workload(config), config, strategies(config)[-1])
    assert not rows.correct.any() and not rows.accepted.any() and rows.calls.sum() == 0
    summary = summarize(rows)
    assert summary["cost_per_success"] is None
    assert summary["fallback_recovery"] is None
    assert summary["invalid_result_acceptance"] is None
    assert np.array_equal(rows.budget_exhausted, rows.valid_request)
    assert wilson(0, 0) == (None, None)


def test_known_hand_constructed_denominators():
    config = Config(tasks=4, invalid_request=0)
    work = workload(config)
    work.loc[:, "valid_request"] = [True, True, True, False]
    work.loc[:, "live_available"] = True
    work.loc[:, "live_valid"] = [True, False, True, True]
    work.loc[:, "live_correct"] = [True, False, False, True]
    rows = evaluate(work, config, Strategy("isolated", True, False, False, False, False, 1))
    result = summarize(rows)
    assert result["accepted_rate"] == .75
    assert result["correct_rate"] == .25
    assert result["invalid_result_acceptance"] == 1.0
    assert result["correct_rejection"] == 1.0
    assert result["valid_result_rejection"] == 0


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_monte_carlo_matches_exact_generator_expectation(index):
    config = Config(tasks=50000, seed=719)
    strategy = strategies(config)[index]
    observed = evaluate(workload(config), config, strategy).correct.mean()
    expected = expected_correct(config, strategy)
    tolerance = 5*np.sqrt(expected*(1-expected)/config.tasks) + .001
    assert abs(observed-expected) < tolerance
    latencies = evaluate(workload(config), config, strategy).simulated_latency_ms
    assert abs(latencies.mean()-expected_latency(config, strategy)) < 5*latencies.std()/np.sqrt(config.tasks) + .1


def test_clean_conditional_model_matches_point94():
    config = Config(tasks=50000, primary_success=.8, fallback_success=.7, correlation=0,
                    invalid_result=0, fallback_invalid=0, hidden_error=0, invalid_request=0,
                    eligibility=1, stale_probability=0, change_rate=0, max_age=1200)
    strategy = strategies(config)[-1]
    assert expected_correct(config, strategy) == pytest.approx(.94)
    assert evaluate(workload(config), config, strategy).correct.mean() == pytest.approx(.94, abs=.006)


def test_shared_outage_reduces_conditional_recovery():
    table = correlated_failures(Config(tasks=50000))
    assert table.iloc[0].analytical == pytest.approx(.94)
    assert table.iloc[-1].naive_marginal > table.iloc[-1].analytical
    assert table.iloc[-1].conditional_fallback < table.iloc[0].conditional_fallback
    assert np.max(np.abs(table.empirical-table.analytical)) < .012


def test_wilson_bounds_and_pareto_ties():
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    assert wilson(5, 10) == pytest.approx((.236593, .763407), abs=1e-6)
    table = pd.DataFrame({"cost_per_task": [1, 2, 1], "p95_latency": [1, 2, 1], "correct_rate": [.8, .7, .8]})
    assert pareto_mask(table).tolist() == [True, False, True]
