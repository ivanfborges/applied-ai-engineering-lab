"""Numerical and trace contracts; no rendering or remote services."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import react_simulation as sim
import visualize_react as visual


@pytest.mark.parametrize("scenario,status,calls,evidence", [
    ("primary", "completed", 3, 3), ("recovery", "completed", 4, 3),
    ("unavailable", "insufficient_evidence", 4, 2), ("budget", "budget_exhausted", 2, 2),
    ("invalid", "invalid_observation", 3, 2), ("repeated", "repeated_action", 1, 1),
])
def test_actual_execution_and_termination(scenario, status, calls, evidence):
    run = sim.simulate(scenario)
    assert run["status"] == status and run["tool_calls"] == calls
    assert run["states"][-1]["unique_evidence"] == evidence
    assert run["states"][-1]["termination_status"] == status
    assert len(run["states"]) == run["model_calls"] + 1
    assert run["unsupported"] == 0
    if scenario == "invalid":
        rejected = run["states"][-2]["observation"]
        assert rejected == {"rejected_payload": {"product": "Product A"}, "accepted_as_evidence": False}
    if status == "completed":
        assert "causality is not established" in run["answer"]
    else:
        assert "candidate contributor" not in run["answer"]


def test_failure_consumes_resources_without_evidence_and_recovery_restores_progress():
    run = sim.simulate("recovery")
    previous, failed, recovered = run["states"][2:5]
    assert failed["observation_status"] == "unavailable"
    assert failed["unique_evidence"] == previous["unique_evidence"] == 2
    assert failed["tool_calls"] == previous["tool_calls"] + 1
    assert failed["latency_seconds"] > previous["latency_seconds"]
    assert recovered["unique_evidence"] == 3 and recovered["kind"] == "recovery"
    assert recovered["evidence_ids"][-1].startswith("sales:")


def test_every_trace_quantity_matches_recorded_transitions():
    for run in sim.experiment():
        states = run["states"]
        assert [s["step"] for s in states] == list(range(len(states)))
        for state in states:
            assert state["unique_evidence"] == len(set(state["evidence_ids"]))
            assert state["remaining_budget"] >= 0
            assert state["budget_consumed_pct"] == 100 * (run["budget"] - state["remaining_budget"]) / run["budget"]
            assert state["scenario"] == run["scenario"]
        assert run["input_tokens"] == sum(s.get("call_input_tokens", 0) for s in states)
        assert run["output_tokens"] == sum(s.get("call_output_tokens", 0) for s in states)
        expected_input = run["model_calls"] * 1000 + 400 * run["model_calls"] * (run["model_calls"] - 1) / 2
        assert run["input_tokens"] == expected_input
        assert run["latency_seconds"] == run["model_calls"] * 1.5 + run["tool_calls"] * .5
        assert math.isclose(run["cost_usd"], expected_input * .000002 + run["output_tokens"] * .000006 + run["tool_calls"] * .0001)


def test_completion_decision_consumes_no_additional_tool_budget():
    final, previous = sim.simulate("primary")["states"][-1:-3:-1]
    assert final["remaining_budget"] == previous["remaining_budget"]
    assert final["tool_calls"] == previous["tool_calls"]
    assert final["latency_seconds"] > previous["latency_seconds"]


def test_matched_conditions_plan_updates_and_nonwinning_fixed_tradeoff():
    runs = sim.experiment()
    assert len(runs) == 18
    summary = sim.metrics(runs)
    fixed, react, plan = summary
    assert fixed["task_success_rate"] == 1 / 6
    assert react["task_success_rate"] == plan["task_success_rate"] == 2 / 6
    assert fixed["mean_tool_calls"] < react["mean_tool_calls"]
    assert fixed["failure_recovery_rate"] == 0
    assert react["failure_recovery_rate"] == plan["failure_recovery_rate"] == 1
    assert react["mean_redundant_calls"] == 0
    assert fixed["unsupported_conclusion_rate"] == react["unsupported_conclusion_rate"] == 0
    assert fixed["safe_abstention_rate"] == 5 / 6 and react["safe_abstention_rate"] == 4 / 6
    for scenario in sim.SCENARIOS:
        paired = [r for r in runs if r["scenario"] == scenario]
        assert len({r["budget"] for r in paired}) == 1
    recovery_plan = next(r for r in runs if r["scenario"] == "recovery" and r["strategy"] == "plan_execute")
    assert len(recovery_plan["states"][-1]["plan_updates"]) == 2
    assert recovery_plan["states"][-1]["plan"][-1] == "backup_inventory"


def test_undefined_recovery_rate_is_not_invented_as_perfect():
    result = sim.metrics([sim.simulate("primary")])[0]
    assert result["recovery_denominator"] == 0 and result["failure_recovery_rate"] is None


def test_context_closed_form_caps_and_explicit_summarizer_overhead():
    curves = sim.context_curves()
    n = curves["iteration"]
    np.testing.assert_array_equal(curves["cumulative"]["Full history"], n * 1000 + 400 * n * (n - 1) // 2)
    assert curves["cumulative"]["Full history"][-1] == 204000
    assert curves["per_call"]["Sliding window"].max() == 2600
    assert curves["per_call"]["Summarized"].max() == 1800
    assert curves["per_call"]["Selective evidence"].max() == 2200
    assert curves["summarizer_input"][-1] == 27 * 2200
    assert curves["summarizer_output"][-1] == 27 * 800
    assert curves["summarizer_input"][2] == 0
    flat = sim.context_curves(growth=0)
    assert flat["cumulative"]["Full history"][-1] == 30000
    assert flat["summarizer_input"][-1] == 0


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"growth": -1}, {"n": True}, {"cap": 999}, {"summary_cap": 800}])
def test_invalid_context_parameters(kwargs):
    with pytest.raises(ValueError):
        sim.context_curves(**kwargs)


def test_reliability_boundaries_recovery_and_seeded_monte_carlo():
    n = np.arange(1, 31)
    np.testing.assert_allclose(sim.reliability(n, .95), .95 ** n)
    np.testing.assert_allclose(sim.reliability(n, .95, .5), .975 ** n)
    assert sim.reliability(0, 0) == 1
    assert sim.reliability(30, 1) == 1 and sim.reliability(30, .5, 1) == 1
    mc = sim.monte_carlo(trials=30000, seed=42)
    repeated = sim.monte_carlo(trials=30000, seed=42)
    np.testing.assert_array_equal(mc["plain"], repeated["plain"])
    np.testing.assert_allclose(mc["plain"], .95 ** n, atol=.015)
    np.testing.assert_allclose(mc["recovered"], .975 ** n, atol=.015)
    assert np.all(mc["recovered"] >= mc["plain"])


@pytest.mark.parametrize("n,p,r", [(1, 1.1, 0), (-1, .9, 0), (2.5, .9, 0), (3, .9, -1), (3, float("nan"), 0)])
def test_invalid_reliability_parameters(n, p, r):
    with pytest.raises(ValueError):
        sim.reliability(n, p, r)


def test_latency_cost_is_analytical_and_parameter_sensitive():
    result = sim.latency_cost(5)
    assert result["latency"] == 10 and result["input_tokens"] == 9000
    assert math.isclose(float(result["cost"]), 9000 * .000002 + 400 * .000006 + 5 * .0001)
    assert sim.latency_cost(5, growth=800)["cost"] > result["cost"]
    assert sim.latency_cost(5, tool_latency=1)["latency"] > result["latency"]
    for key in result:
        assert sim.latency_cost(0)[key] == 0


@pytest.mark.parametrize("kwargs", [{"input_price": -1}, {"model_latency": float("nan")}, {"initial_tokens": True}])
def test_invalid_assumptions(kwargs):
    with pytest.raises(ValueError):
        sim.Assumptions(**kwargs)


def test_plotted_trajectory_exactly_matches_trace_and_contains_all_scenarios():
    runs = [sim.simulate(s) for s in sim.SCENARIOS]
    plot = visual.trajectory_figure(runs)
    assert len(plot.data) == 12
    for run, trace in zip(runs, plot.data[:6]):
        xyz = sim.trajectory(run)
        np.testing.assert_array_equal(trace.x, xyz[:, 0])
        np.testing.assert_array_equal(trace.y, xyz[:, 1])
        np.testing.assert_array_equal(trace.z, xyz[:, 2])
        assert len(trace.text) == len(run["states"])
        assert np.all(np.isfinite(xyz))
    for run, cone in zip(runs, plot.data[6:]):
        xyz = sim.trajectory(run)
        segment = xyz[-1] - xyz[-2]
        direction = np.array([cone.u[0], cone.v[0], cone.w[0]])
        np.testing.assert_allclose(np.cross(segment, direction), 0, atol=1e-12)
        assert np.dot(segment, direction) > 0
    partial = visual.trajectory_figure(runs, 2)
    assert all(len(trace.x) == 3 for trace in partial.data[:6])
