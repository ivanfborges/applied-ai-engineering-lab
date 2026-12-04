"""Numerical invariants for virtual schedules, policy limits and estimators."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from simulator import (AgentConfig, context_inputs, critical_path, demonstration_traces,
                       dependency_graph, propagation_view, scenarios, simulate)
from lab_analysis import (aggregate, configuration_landscape, execution_variants, pareto_mask,
                          population, reliability_monte_carlo, retry_expectations,
                          retry_monte_carlo, sampling_comparison, task_record, weighted_failure)
from otel_demo import run_otel_demo


def test_nine_constructed_trajectories():
    traces = demonstration_traces()
    assert [t.termination_reason for t in traces] == ["completed", "completed", "tool_failure",
        "iteration_budget", "token_budget", "cost_budget", "deadline", "semantic_failure", "human_assisted"]
    assert [t.task_success for t in traces] == [True, True, False, False, False, False, False, False, True]
    assert traces[-1].human_assisted and traces[-1].operational_success
    assert traces[7].operational_success and not traces[7].semantic_success


@pytest.mark.parametrize("trace", demonstration_traces(), ids=lambda t: t.agent_configuration["name"])
def test_trace_identity_hierarchy_and_dag_schedules(trace):
    root = trace.root
    by_id = {s.span_id: s for s in trace.spans}
    assert len(by_id) == len(trace.spans)
    for span in trace.spans:
        assert span.trace_id == root.trace_id and span.task_id == root.task_id
        assert root.start_time <= span.start_time <= span.end_time <= root.end_time
        if span.parent_span_id:
            parent = by_id[span.parent_span_id]
            assert parent.start_time <= span.start_time <= span.end_time <= parent.end_time
        if span.container:
            assert span.input_tokens == span.output_tokens == span.estimated_cost_usd == 0
    assert critical_path(trace)[0] == pytest.approx(root.duration_ms)
    assert len(dependency_graph(trace)) == sum(not s.container for s in trace.spans)


def test_propagation_fragmentation_is_detectable_and_preserves_the_schedule():
    trace = demonstration_traces()[1]
    good, bad = propagation_view(trace), propagation_view(trace, True)
    assert len({s["trace_id"] for s in good}) == 1
    assert len({s["trace_id"] for s in bad}) > 1
    assert sum(s["parent_span_id"] is None for s in bad) > 1
    assert [s["dependencies"] for s in good] == [s["dependencies"] for s in bad]


def test_parallel_work_is_not_latency_and_critical_paths_include_waits():
    seq, parallel, slow, retries, contention = execution_variants()
    assert seq.root.duration_ms == 750
    assert parallel.root.duration_ms == 390
    assert slow.root.duration_ms == 930
    assert retries.root.duration_ms == 550
    assert contention.root.duration_ms == 870
    for trace in execution_variants():
        assert critical_path(trace)[0] == pytest.approx(trace.root.duration_ms)
    assert sum(s.duration_ms for s in parallel.spans if s.operation_type == "tool") == 720


@pytest.mark.parametrize("field,value", [("token_budget", 800), ("cost_budget", .005), ("deadline_ms", 100)])
def test_admitted_operations_never_exceed_declared_budgets(field, value):
    config = replace(AgentConfig(), **{field: value})
    for latent in scenarios(80):
        trace = simulate(config, latent)
        record = task_record(trace)
        assert record["input_tokens"] + record["output_tokens"] <= config.token_budget
        assert record["cost_usd"] <= config.cost_budget + 1e-12
        assert trace.root.duration_ms <= config.deadline_ms + 1e-9
        assert not trace.task_success


@pytest.mark.parametrize("retries", [0, 1, 3])
def test_retry_limits_and_failed_attempt_spending(retries):
    config = AgentConfig(retries=retries, tool_failure=1, validation=False)
    trace = simulate(config, replace(scenarios(1)[0], required_iterations=1))
    tools = [s for s in trace.spans if s.operation_type == "tool"]
    assert len(tools) == 3 * (retries + 1)
    assert all(s.operational_status == "ERROR" for s in tools)
    assert sum(s.estimated_cost_usd for s in tools) == pytest.approx(len(tools) * .002)
    result = aggregate(pd.DataFrame([task_record(trace)]))
    assert result["cost_usd"] > 0 and result["cost_per_success_usd"] is None


def test_failed_task_costs_and_model_calls_are_included_once():
    traces = demonstration_traces()
    frame = pd.DataFrame([task_record(t) for t in traces])
    result = aggregate(frame)
    assert result["cost_per_success_usd"] == pytest.approx(frame.cost_usd.sum() / 3)
    assert result["input_tokens"] == sum(s.input_tokens for t in traces for s in t.spans)
    assert result["cost_usd"] == pytest.approx(sum(s.estimated_cost_usd for t in traces for s in t.spans))


@pytest.mark.parametrize("m,initial,growth", [(1, 100, 10), (10, 2000, 1000), (50, 700, 0)])
def test_full_history_closed_form(m, initial, growth):
    calls = context_inputs("full", m, initial, growth)
    assert sum(c["input_tokens"] for c in calls) == m * initial + growth * m * (m - 1) // 2


def test_summary_calls_are_extra_billable_calls_and_window_is_bounded():
    calls = context_inputs("summary", 7, 100, 100, frequency=3, compression=.5)
    summaries = [c for c in calls if c["role"] == "summary"]
    assert len(calls) == 9 and len(summaries) == 2
    assert summaries[0]["input_tokens"] == 400 and summaries[0]["output_tokens"] == 200
    assert all(c["input_tokens"] <= 250 for c in context_inputs("window", 20, 100, 100, window=250))


def test_three_objective_dominance_and_equal_points():
    mask = pareto_mask([1, 1, 2, 3, 1], [10, 20, 5, 30, 10], [.8, .8, .9, .7, .8])
    assert mask.tolist() == [True, False, True, False, True]
    # Cheaper and higher quality can still lose on latency, preserving both points.
    assert pareto_mask([1, 2], [30, 10], [.9, .8]).tolist() == [True, True]
    with pytest.raises(ValueError):
        pareto_mask([float("inf")], [1], [.5])


def test_sampling_ratio_calculation_and_complete_retention():
    assert weighted_failure([True, False], [1, .1]) == pytest.approx(1 / 11)
    assert weighted_failure([], []) is None
    frame = population(AgentConfig(), scenarios(120))
    comparison, _ = sampling_comparison(frame, base_probability=1)
    assert np.allclose(comparison.naive_failure_rate, comparison.true_failure_rate)
    assert np.allclose(comparison.weighted_failure_rate, comparison.true_failure_rate)
    assert (comparison.retained == len(frame)).all()


@pytest.mark.parametrize("labels,pi", [([True], [0]), ([True], [-1]), ([True], [1.1]), ([True], []), ([1], [.5])])
def test_sampling_rejects_unknown_or_invalid_inclusion(labels, pi):
    with pytest.raises(ValueError):
        weighted_failure(labels, pi)


def test_reproducible_stochastic_population_and_matched_draws():
    matched = scenarios(30, 98)
    a, b = population(AgentConfig(), matched), population(AgentConfig(), matched)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(population(AgentConfig(), scenarios(30, 99)))
    parallel = simulate(AgentConfig(parallel=True), matched[0])
    sequential = simulate(AgentConfig(parallel=False), matched[0])
    observed = lambda t: [(s.operation_name, s.duration_ms, s.operational_status) for s in t.spans if s.operation_type == "tool"]
    for first, second in zip(observed(parallel), observed(sequential)):
        assert first[0] == second[0] and first[2] == second[2]
        assert first[1] == pytest.approx(second[1])


def test_monte_carlo_agrees_with_fixed_theory_with_declared_tolerance():
    retry = retry_monte_carlo(98, 20000)
    assert np.all(abs(retry.observed_success - retry.expected_success) <= 6 * retry.success_mc_se + 1 / 20000)
    assert np.all(abs(retry.observed_attempts - retry.expected_attempts) <= 6 * retry.attempts_mc_se + 1 / 20000)
    reliable = reliability_monte_carlo(99, 20000)
    assert np.all(abs(reliable.observed - reliable.expected) <= 6 * reliable.mc_se + 1 / 20000)
    assert retry_expectations(1, 3) == (0, 4)
    assert retry_expectations(0, 3) == (1, 1)


@pytest.mark.parametrize("changes", [{"tool_failure": -1}, {"semantic_quality": float("nan")},
    {"retries": True}, {"max_iterations": 0}, {"workers": 0}, {"context_strategy": "unknown"},
    {"cost_budget": -1}, {"deadline_ms": float("inf")}, {"parallel": 1}])
def test_invalid_configuration_fails_explicitly(changes):
    with pytest.raises(ValueError):
        AgentConfig(**changes)


def test_small_landscape_records_genuine_three_dimensional_frontier():
    result = configuration_landscape(128, 8, 20)
    subset = result[result.pareto_eligible]
    assert subset.pareto.tolist() == pareto_mask(subset.cost_per_success_usd, subset.p95_ms, subset.task_success_rate).tolist()


def test_real_sdk_parentage_carrier_failure_and_fragment():
    result = run_otel_demo()
    spans = {s["name"]: s for s in result["spans"]}
    root = spans["agent.request"]
    remote, db = spans["retrieval.remote"], spans["database.search"]
    assert remote["trace_id"] == db["trace_id"] == root["trace_id"]
    assert remote["parent_span_id"] == root["span_id"]
    assert db["parent_span_id"] == remote["span_id"]
    assert spans["tool.missing_context"]["trace_id"] != root["trace_id"]
    assert spans["tool.missing_context"]["parent_span_id"] is None
    assert spans["tool.attempt"]["status"] == "ERROR" and root["status"] == "OK"
    assert result["propagated_carrier"]["traceparent"].split("-")[1] == root["trace_id"]
    assert all(s["duration_ms"] >= 0 for s in result["spans"])


def test_python_javascript_context_pareto_and_sampling_parity():
    module = json.dumps(str(TOPIC / "lab_interactions.js"))
    script = f"const m=require({module}); process.stdout.write(JSON.stringify({{calls:m.contextCalls('summary',7,100,100,250,3,.5),pareto:m.pareto([[1,10,.8],[1,20,.8],[2,5,.9]]),weighted:m.weighted([true,false],[1,.1]),endpoint:m.elapsed(783.36789432189,100)}}));"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    assert data["calls"] == context_inputs("summary", 7, 100, 100, 250, 3, .5)
    assert data["pareto"] == [True, False, True]
    assert data["weighted"] == pytest.approx(1 / 11)
    assert data["endpoint"] == 783.36789432189
