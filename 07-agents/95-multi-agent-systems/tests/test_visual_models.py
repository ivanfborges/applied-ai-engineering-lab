"""Analytical invariants, simulated uncertainty and dependency-aware execution."""

from dataclasses import replace
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from from_scratch import majority_probability, simulate_agents
from multi_agent_math import (critic_probabilities, pareto_mask, pipeline_probability,
                              routing_matrix, routing_success, topology, topology_metrics,
                              wilson_interval)
from multi_agent_simulation import (Job, TradeConfig, critical_path, critic_simulation,
                                    pipeline_simulation, routing_simulation, schedule,
                                    supervisor_story, tradeoffs, workflow_jobs)


@pytest.mark.parametrize("p", [0, 0.2, 0.5, 0.8, 1])
def test_one_voter_and_shared_limits(p):
    assert majority_probability(p, 1) == pytest.approx(p)
    assert majority_probability(p, 31, 1) == pytest.approx(p)


@pytest.mark.parametrize("n", [1, 3, 9, 21, 31])
def test_chance_voting(n):
    assert majority_probability(0.5, n) == pytest.approx(0.5)


def test_three_voter_known_value():
    assert majority_probability(0.8, 3) == pytest.approx(0.896)


@pytest.mark.parametrize("rho", [0, 0.5, 1])
def test_voting_monte_carlo_uncertainty(rho):
    result = simulate_agents(0.8, 9, rho, 100_000, seed=9)
    assert abs(result.majority - result.expected_majority) <= 6*result.majority_se
    if rho == 1:
        assert result.paired_gain == 0


def test_reliability_monotonicity_and_known_retry_value():
    values = [pipeline_probability(0.95, n) for n in range(1, 31)]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert pipeline_probability(0.8, 3, 2) == pytest.approx(0.96**3)


@pytest.mark.parametrize("p", [0, 0.8, 1])
@pytest.mark.parametrize("attempts", [1, 2, 3])
def test_retry_bounds(p, attempts):
    assert 0 <= pipeline_probability(p, 30, attempts) <= 1


def test_pipeline_monte_carlo_and_attempt_accounting():
    row = pipeline_simulation(0.8, 10, 2, seed=11)
    se = np.sqrt(row["expected"]*(1-row["expected"])/row["n_tasks"])
    assert abs(row["observed"] - row["expected"]) < 6*se
    assert 1 <= row["mean_issued_attempts"] <= 20
    assert pipeline_simulation(1, 4, 3, 20)["mean_issued_attempts"] == 4
    assert pipeline_simulation(0, 4, 3, 20)["mean_issued_attempts"] == 3


@pytest.mark.parametrize("q,a,b", [(0, 0, 0), (0.7, 0.2, 0.1), (1, 1, 1), (0.5, 0, 1)])
def test_critic_joint_probability_and_undefined_case(q, a, b):
    result = critic_probabilities(q, a, b)
    assert result["cells"].sum() == pytest.approx(1)
    assert result["coverage"] == pytest.approx(result["cells"][:, 0].sum())
    assert (result["accepted_accuracy"] is None) == (result["coverage"] == 0)


def test_critic_known_bayes_result_and_simulation():
    exact = critic_probabilities(0.7, 0.2, 0.1)
    assert exact["accepted_accuracy"] == pytest.approx(0.63/0.69)
    data = critic_simulation(seed=3)
    assert abs(data.accepted.mean()-exact["coverage"]) < 0.01
    assert abs(data[data.accepted].correct.mean()-exact["accepted_accuracy"]) < 0.01


@pytest.mark.parametrize("e", [0, 0.2, 1])
def test_normalized_routing(e):
    matrix = routing_matrix(e)
    np.testing.assert_allclose(matrix.sum(axis=1), 1)
    assert np.all(matrix >= 0)


@pytest.mark.parametrize("reroute", [False, True])
def test_expected_routing_success_matches_simulation(reroute):
    data, result = routing_simulation(reroute=reroute)
    expected = routing_success(0.25, reroute)
    se = np.sqrt(expected*(1-expected)/len(data))
    assert abs(result["observed"]-expected) < 6*se
    assert np.all(data.final_worker[data.rerouted] == data.task_type[data.rerouted])
    assert data.rerouted.sum() == 0 if not reroute else data.rerouted.sum() > 0


@pytest.mark.parametrize("kind", ["star", "tree", "ring", "mesh"])
@pytest.mark.parametrize("n", [3, 8, 30])
def test_topology_formulas_and_paths(kind, n):
    graph = topology(kind, n)
    metrics = topology_metrics(kind, n)
    expected = n*(n-1)//2 if kind == "mesh" else n if kind == "ring" else n-1
    assert graph.number_of_nodes() == n and nx.is_connected(graph)
    assert metrics["edges"] == expected
    assert metrics["mean_degree"] == pytest.approx(2*expected/n)
    assert metrics["density"] == pytest.approx(2*expected/(n*(n-1)))
    if kind == "star":
        assert metrics["diameter"] == 2 and metrics["max_degree"] == n-1


def test_critical_path_and_independent_known_makespan():
    independent = workflow_jobs(False, False)
    assert critical_path(independent)[0] == 5
    assert schedule(independent, 1)[1]["makespan"] == 10
    assert schedule(independent, 3)[1]["makespan"] == 5
    assert critical_path(workflow_jobs())[0] == pytest.approx(10)


@pytest.mark.parametrize("capacity", [1, 2, 3, 6])
def test_schedule_dependencies_capacity_and_accounting(capacity):
    jobs = workflow_jobs()
    data, stats = schedule(jobs, capacity)
    by_name = data.set_index("task")
    for job in jobs:
        for parent in job.dependencies:
            assert by_name.loc[job.name, "start"] >= by_name.loc[parent, "end"] - 1e-10
    for time in sorted(set(data.start) | set(data.end)):
        assert ((data.start <= time+1e-9) & (data.end > time+1e-9)).sum() <= capacity
    assert stats["makespan"] >= stats["critical_path"] - 1e-10
    assert stats["idle_slot_seconds"] == pytest.approx(capacity*stats["makespan"]-stats["total_work"])


@pytest.mark.parametrize("jobs", [(Job("a", 1, ("b",)),),
                                  (Job("a", 1, ("b",)), Job("b", 1, ("a",))),
                                  (Job("a", -1),), (Job("a", 1), Job("a", 2))])
def test_invalid_dags(jobs):
    with pytest.raises(ValueError):
        schedule(jobs)


@pytest.mark.parametrize("mode,reason", [("success", "accepted"), ("recoverable", "accepted"),
                                       ("repeated", "repeated_state"), ("exhausted", "revision_budget_exhausted")])
def test_supervisor_bounded_state_and_immutable_artifacts(mode, reason):
    story = supervisor_story(mode, 3 if mode == "repeated" else 1)
    assert story[-1].reason == reason
    assert story[-1].calls <= 2 + 2*(1 + (3 if mode == "repeated" else 1))
    assert all(e.revisions_left >= 0 for e in story)
    revisions = [e for e in story if e.state == "REVISING"]
    if revisions:
        assert dict(revisions[0].artifacts)["analysis"] == dict(story[-1].artifacts)["analysis"]
    assert story == supervisor_story(mode, 3 if mode == "repeated" else 1)


def test_no_revision_budget_cannot_repair():
    assert supervisor_story("recoverable", 0)[-1].reason == "revision_budget_exhausted"


def test_pareto_known_dominated_points_and_duplicates():
    mask = pareto_mask(np.array([1, 2, 1, 1]), np.array([2, 3, 2, 1]), np.array([.9, .8, .9, .8]))
    np.testing.assert_array_equal(mask, [True, False, True, True])


def test_tradeoff_cost_includes_failed_calls_and_consistent_success():
    config = TradeConfig(attempts=3, alpha=0, beta=1)
    data, assumptions = tradeoffs(config, 100_000, seed=15)
    refine = data[data.family == "Bounded refinement"].iloc[0]
    unit = config.input_tokens*config.input_price + config.output_tokens*config.output_price
    assert refine.mean_calls == 6 and refine.success_rate == 0 and refine.escalation_rate == 1
    assert refine.expected_cost == pytest.approx(6*unit+3*config.tool_cost)
    assert np.isnan(refine.cost_per_success)
    baseline = data[data.family == "Single agent"].iloc[0]
    assert baseline.expected_cost == pytest.approx(unit+config.tool_cost)
    assert assumptions["generator_accuracy"] == 0.8


def test_tradeoff_monte_carlo_formulas():
    data, _ = tradeoffs(n_tasks=100_000)
    for row in data.itertuples():
        se = np.sqrt(row.expected_success*(1-row.expected_success)/row.n_tasks)
        assert abs(row.success_rate-row.expected_success) < 6*se
        assert row.p95_latency >= row.mean_latency


@pytest.mark.parametrize("settings", [{"attempts": 0}, {"alpha": 1.1}, {"input_price": -1},
                                     {"voters": 4}, {"worker_seconds": float("nan")}])
def test_invalid_trade_assumptions(settings):
    with pytest.raises(ValueError):
        TradeConfig(**settings)


def test_wilson_endpoint_uncertainty():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0 and hi > 0
    lo, hi = wilson_interval(100, 100)
    assert lo < 1 and hi == 1
