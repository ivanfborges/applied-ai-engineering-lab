"""Boundary, accounting, scheduling and numerical invariants for the visual lab."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_analysis import (
    architecture_analysis, coverage_analysis, coverage_metrics, latency_analysis,
    pareto_flags, population, queue_simulation, reliability_analysis, retrieval_analysis,
    risk_threshold, routing_analysis, schedule, wilson,
)
from lab_simulation import demonstration_traces, validate_trace


@pytest.fixture(scope="module")
def traces():
    return demonstration_traces()


def test_all_scenarios_have_valid_traces_and_separate_labels(traces):
    assert len(traces) == 16
    for trace in traces:
        validate_trace(trace)
        assert trace["response_correct"]
        assert trace["tokens"] == sum(event["tokens"] for event in trace["events"])
        assert trace["cost_usd"] == pytest.approx(sum(event["cost_usd"] for event in trace["events"]))
    assert len({trace["trace_id"] for trace in traces}) == 16


@pytest.mark.parametrize("scenario", ["Unauthorized cancellation", "Confirmation required", "Invalid business state"])
def test_denied_and_unconfirmed_scenarios_cannot_cancel(traces, scenario):
    trace = next(trace for trace in traces if trace["scenario"] == scenario)
    assert trace["api_attempts"] == 0
    assert all(row["status"] != "cancelled" for row in trace["database"])


def test_timeout_exposes_actual_commit_before_reconciliation(traces):
    trace = next(t for t in traces if t["scenario"] == "Timeout after commit")
    timeout = next(e for e in trace["events"] if e["component"] == "Transactional API" and not e["success"])
    assert timeout["next_state"] == "Uncertain"
    assert next(row for row in timeout["database"] if row["tenant"] == "shop" and row["id"] == 101)["status"] == "cancelled"
    assert any(e["next_state"] == "Reconciling" for e in trace["events"])
    assert trace["api_attempts"] == 1 and trace["verified_resolved"]


def test_duplicate_and_unknown_outcomes_never_repeat_the_effect(traces):
    for name in ("Duplicate confirmation", "Unknown transaction outcome"):
        trace = next(t for t in traces if t["scenario"] == name)
        assert trace["api_attempts"] == 1
        order = next(row for row in trace["database"] if row["tenant"] == "shop" and row["id"] == 101)
        assert order["version"] == 1
    unknown = next(t for t in traces if t["scenario"] == "Unknown transaction outcome")
    assert not unknown["verified_resolved"] and unknown["response_correct"]


def test_low_evidence_falls_back_and_multi_source_reads_do_not_mutate(traces):
    low = next(t for t in traces if t["scenario"] == "Insufficient evidence")
    assert low["outcome"] == "queued" and not low["verified_resolved"]
    multi = next(t for t in traces if t["scenario"] == "Multi-source information")
    assert multi["verified_resolved"] and multi["api_attempts"] == 0
    assert {"Retrieval", "SQL database"} <= {e["component"] for e in multi["events"]}


def test_trace_validator_rejects_cross_trace_event(traces):
    broken = deepcopy(traces[0])
    broken["events"][0]["trace_id"] = "foreign"
    with pytest.raises(ValueError): validate_trace(broken)


def test_routing_matrix_contains_actual_predictions_and_unsafe_proposals():
    data = routing_analysis()
    assert np.asarray(data["confusion"]).sum() == 30
    assert any(row["unsafe_proposal"] for row in data["rows"])
    assert any(row["predicted"] != row["strict"] for row in data["rows"])
    assert all(len(row["projection"]) == 3 for row in data["rows"])


def test_retrieval_labels_are_independent_of_acceptance():
    rows = retrieval_analysis()["queries"]
    unsupported = next(row for row in rows if row["query"] == "What is the warranty policy?")
    assert unsupported["expected"] is None
    assert unsupported["top_score"] > 0 and not unsupported["correct"]
    assert all(0 <= score <= 1+1e-12 for row in rows for score in row["scores"])


@pytest.mark.parametrize("cost,human,boundary", [(10, 1, .9), (10, 0, 1), (10, 20, 0)])
def test_risk_boundary(cost, human, boundary):
    assert risk_threshold(cost, human) == pytest.approx(boundary)


@pytest.mark.parametrize("cost,human", [(0, 1), (-1, 1), (10, -1), (np.nan, 1), (10, np.inf)])
def test_invalid_risk_costs(cost, human):
    with pytest.raises(ValueError): risk_threshold(cost, human)


def test_seeded_reliability_matches_analytical_independence():
    data = reliability_analysis(42, 12000)
    for row in data["independent"]:
        assert row["analytic"] == pytest.approx(row["p"]**row["components"])
        # Five standard deviations plus finite-sample margin, not a flaky 95% coverage assertion.
        tolerance = 5*np.sqrt(row["analytic"]*(1-row["analytic"])/12000) + .002
        assert abs(row["empirical"]-row["analytic"]) <= tolerance
        assert 0 <= row["low"] <= row["empirical"] <= row["high"] <= 1
    independent, matched, hazard = data["correlated"]
    assert matched["marginal"] == pytest.approx(independent["marginal"])
    assert matched["analytic"] > independent["analytic"] > hazard["analytic"]
    assert data["recovery"]["base"] <= data["recovery"]["retry"] <= data["recovery"]["retry_and_human"]


def test_wilson_endpoints():
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1


def test_critical_path_respects_dependencies_and_read_only_parallelism():
    durations = {"route": 2, "read_a": 4, "read_b": 7, "response": 3}
    plan = schedule(durations, {"route": [], "read_a": ["route"], "read_b": ["route"], "response": ["read_a", "read_b"]})
    assert plan["latency_ms"] == 12
    assert plan["critical_path"] == ["route", "read_b", "response"]
    rows = {row["node"]: row for row in plan["intervals"]}
    assert rows["response"]["start_ms"] == max(rows["read_a"]["end_ms"], rows["read_b"]["end_ms"])
    paired = latency_analysis(42, 80)
    assert np.mean(paired["samples"]["parallel"]) < np.mean(paired["samples"]["sequential"])


@pytest.mark.parametrize("durations,deps", [
    ({"a": 1}, {"a": ["a"]}), ({"a": -1}, {"a": []}),
    ({"a": 1}, {"a": ["missing"]}), ({}, {}),
])
def test_invalid_execution_graphs(durations, deps):
    with pytest.raises(ValueError): schedule(durations, deps)


def test_coverage_denominators_and_hard_policy_gates():
    data = {"calibrated": [.9, .8, 1, 1], "correct": [True, False, True, True],
            "authorized": [True, True, False, True], "mandatory_review": [False, False, False, True]}
    metric = coverage_metrics(data, .85)
    assert (metric["eligible"], metric["automated"], metric["denied"], metric["escalated"]) == (2, 1, 1, 2)
    assert metric["coverage"] == .5 and metric["accuracy"] == 1 and metric["escalation_rate"] == .5
    no_auto = coverage_metrics(data, 1)
    assert no_auto["accuracy"] is None and no_auto["risk"] is None
    for row in coverage_analysis(population(42, 100)):
        assert all(value is None or 0 <= value <= 1 for value in (row["coverage"], row["accuracy"], row["risk"], row["escalation_rate"]))


def test_queue_censors_unfinished_cases_and_keeps_correct_counts():
    run = queue_simulation([0, 1, 2, 3], [10, 10, 10, 10], [True]*4, 1, 5)
    assert run["resolved"] == 0 and run["unresolved"] == 4
    assert [case["status"] for case in run["cases"]] == ["in_service", "waiting", "waiting", "waiting"]
    assert run["human_service_minutes"] == 5
    assert run["timeline"][-1]["waiting"] == 3 and run["timeline"][-1]["in_service"] == 1
    assert all(row["waiting"] >= 0 and row["in_service"] >= 0 for row in run["timeline"])
    empty = queue_simulation([], [], [], 2, 5)
    assert empty["mean_wait_assigned_minutes"] is None


@pytest.mark.parametrize("staff,horizon", [(0, 10), (1, 0), (True, 10), (1, np.inf)])
def test_queue_rejects_invalid_capacity_and_horizon(staff, horizon):
    with pytest.raises(ValueError): queue_simulation([0], [1], [True], staff, horizon)


def test_pareto_uses_three_directions_and_excludes_undefined_cost():
    rows = [dict(cost_per_resolution=c, p95_latency_ms=l, resolution_rate=q)
            for c, l, q in [(1, 2, .9), (2, 3, .8), (2, 1, .95), (None, 1, 0), (1, 2, .9)]]
    assert pareto_flags(rows) == [True, False, True, False, True]


def test_architecture_cost_includes_all_work_and_reproducibility():
    rows = architecture_analysis(42, 80)
    assert rows == architecture_analysis(42, 80)
    for row in rows:
        assert row["cost_per_resolution"] == pytest.approx(row["total_cost_usd"]/row["resolved"])
        assert 0 <= row["resolution_rate"] <= 1
    assert any(row["pending_human"] > 0 for row in rows)


def test_javascript_and_python_decisions_agree():
    data = population(42, 50)
    source = Path(__file__).resolve().parents[1]/"lab_interactions.js"
    script = "const u=require(process.argv[1]);const d=JSON.parse(process.argv[2]);process.stdout.write(JSON.stringify(['calibrated','miscalibrated'].flatMap(m=>[0,.7,1].map(t=>u.coverageMetrics(d,t,m)))));"
    result = subprocess.run(["node", "-e", script, str(source), json.dumps(data)], check=True, capture_output=True, text=True)
    expected = [coverage_metrics(data, t, mode) for mode in ("calibrated", "miscalibrated") for t in (0, .7, 1)]
    assert json.loads(result.stdout) == expected
