"""Discrete-event invariants and independently derived mathematical controls."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation import (Config, Simulator, Status, Task, critical_path, diamond,
                        effect_demo, generated_plan, recovery_plan, validate_dag)
from visual_experiments import (architecture_study, checkpoint_study, horizon_study,
                                pareto_mask, reliability, replanning_study, retry_study,
                                utility, wilson)


@pytest.mark.parametrize("tasks", [
    [Task("a", "a", ("missing",))],
    [Task("a", "a", ("b",)), Task("b", "b", ("a",))],
    [Task("a", "a", kind="unknown")],
    [Task("a", "a"), Task("a", "duplicate")],
    [Task("a", "a", duration=-1)],
    [Task("a", "a", failure_probability=1.1)],
])
def test_invalid_plans(tasks):
    with pytest.raises(ValueError):
        Simulator(tasks)


@pytest.mark.parametrize("workers,expected", [(1, 14), (2, 10), (3, 10)])
def test_analytical_makespan_and_worker_limits(workers, expected):
    sim = Simulator(diamond(), Config(workers=workers)).run()
    assert sim.status == "succeeded" and sim.time == expected
    assert critical_path(sim.tasks) == (10, ("A", "B", "D"))
    for event in sim.events:
        assert event.metrics["running"] <= workers
        if event.kind == "start":
            task = event.tasks[event.task_id]
            assert all(event.tasks[d]["status"] == "succeeded" for d in task["dependencies"])
    b, c = [next(a for a in sim.attempt_log if a["task"] == name) for name in ("B", "C")]
    assert (b["start"] == c["start"]) == (workers > 1)


@pytest.mark.parametrize("durations", [(1, 8, 2, 1), (2, 2, 7, 3), (0, 0, 0, 0)])
def test_changed_durations_and_critical_path_lower_bound(durations):
    sim = Simulator(diamond(durations), Config(workers=2)).run()
    assert sim.time == durations[0] + max(durations[1:3]) + durations[3]
    assert sim.time >= critical_path(sim.tasks)[0]


@pytest.mark.parametrize("policy", ["none", "fixed", "exponential", "jitter"])
def test_retry_limits_and_reproducibility(policy):
    def run():
        return Simulator([Task("a", "a", forced_failures=9, max_retries=2)],
                         Config(retry_policy=policy)).run()
    first, second = run(), run()
    assert first.calls == (1 if policy == "none" else 3)
    assert first.status == "goal_unsatisfied"
    assert first.snapshot() == second.snapshot()


def test_permanent_errors_and_dependency_blocking():
    sim = Simulator([Task("a", "Denied", permanent_failure=True, max_retries=100),
                     Task("b", "Dependent", ("a",))]).run()
    assert sim.calls == 1 and sim.tasks["b"].status == Status.WAITING
    assert not sim.goal_valid()


def test_replan_preserves_valid_results_and_invalidates_descendants():
    runs, rows = replanning_study()
    assert [row["tool_calls"] for row in rows] == [4, 8, 7]
    assert [row["success"] for row in rows] == [False, True, True]
    partial = runs[-1]
    invalidated = {e.task_id for e in partial.events if e.kind == "invalidated"}
    assert {"source", "draft", "validate"} <= invalidated
    assert sum(a["task"] == "extract" for a in partial.attempt_log) == 1
    assert partial.reused == 1 and partial.replans == 1
    assert next(e for e in partial.events if e.kind == "replan").plan_version == 2


@pytest.mark.parametrize("limit", [0, 1])
def test_replanning_limit(limit):
    sim = Simulator(recovery_plan(), Config(max_replans=limit)).run()
    assert sim.replans <= limit
    assert sim.goal_valid() == (limit == 1)


def test_changed_upstream_input_invalidates_complete_outputs():
    sim = Simulator(diamond()).run()
    sim.tasks["A"].revision += 1
    assert sim.reconcile() == {"A", "B", "C", "D"}
    assert not any(t.output_valid for t in sim.tasks.values())
    assert not sim.goal_valid()


def test_injection_reopens_a_completed_job_without_stale_success():
    sim = Simulator(diamond()).run()
    sim.inject_failure("A")
    assert sim.status == "active" and not sim.goal_valid()
    sim.run()
    assert sim.status == "goal_unsatisfied" and not sim.goal_valid()


def test_failure_injected_into_a_running_attempt_is_not_two_failures():
    sim = Simulator([Task("a", "a", max_retries=1)])
    sim.refresh()
    sim.start(sim.tasks["a"])
    sim.inject_failure("a")
    sim.run()
    assert sim.goal_valid() and sim.calls == 2


@pytest.mark.parametrize("budget", [0, 1, 2.5])
def test_cost_constraint_accounts_for_full_attempts(budget):
    sim = Simulator(diamond(), Config(cost_budget=budget)).run()
    assert sim.cost <= budget
    assert sim.status == "budget_exhausted"
    assert not sim.goal_valid()


def test_duration_constraint_cancels_running_work_at_deadline():
    sim = Simulator(diamond(), Config(max_time=6)).run()
    assert sim.time == 6 and sim.status == "duration_exhausted"
    assert any(a["outcome"] == "cancelled" for a in sim.attempt_log)
    assert all(a["end"] <= 6 for a in sim.attempt_log)


def test_sqlite_resume_and_effect_deduplication(tmp_path):
    runs, rows, effects = checkpoint_study(tmp_path)
    assert runs[0].status == "interrupted"
    assert runs[1].goal_valid()
    assert rows[0]["total_calls"] == 6 and rows[1]["total_calls"] == 4
    assert rows[1]["total_time"] == 14 and rows[0]["total_time"] == 22
    assert [row["effects"] for row in effects] == [2, 1]
    assert runs[1].reused == 2


def test_sqlite_connections_release_files_for_windows_reset(tmp_path):
    sim = Simulator(diamond(), Config(workers=1)).run()
    checkpoint = tmp_path / "state.sqlite"
    sim.save(checkpoint)
    Simulator.restore(checkpoint)
    checkpoint.unlink()
    receiver = tmp_path / "receiver.sqlite"
    effect_demo(receiver, deduplicate=True)
    receiver.unlink()
    assert not checkpoint.exists() and not receiver.exists()


def test_inflight_checkpoint_does_not_refund_charged_attempt(tmp_path):
    sim = Simulator([Task("a", "a", max_retries=1)])
    sim.refresh()
    sim.start(sim.tasks["a"])
    path = tmp_path / "inflight.sqlite"
    sim.save(path)
    resumed = Simulator.restore(path).run()
    assert resumed.goal_valid() and resumed.calls == 2 and resumed.cost == 2
    assert resumed.attempt_log[0]["outcome"] == "interrupted"


def test_same_architecture_goal_and_shared_tool_capabilities():
    runs, rows = architecture_study(insufficient=True)
    assert all(run.goal_valid() for run in runs)
    assert len({row["tool_calls"] for row in rows}) == 1
    assert rows[0]["planner_calls"] == 0
    assert rows[-1]["time"] < rows[2]["time"]
    assert all(row["replans"] == 1 for row in rows)


def test_reliability_formula_and_bonferroni_scaled_simulation_tolerance():
    data = horizon_study(trials=10000)
    empirical, theoretical = np.array(data["empirical"]), np.array(data["theoretical"])
    # Hoeffding + union bound: <= 0.001 probability of any false rejection across 500 cells.
    tolerance = np.sqrt(np.log(2*theoretical.size/0.001) / (2*data["trials"]))
    assert np.max(np.abs(empirical-theoretical)) < tolerance
    assert reliability(0.95, 20) == pytest.approx(0.95**20)
    assert reliability(0.95, 20, 2) == pytest.approx((1-0.05**2)**20)
    correlated = data["correlated"]
    assert np.max(np.abs(np.array(correlated["empirical"])-correlated["theoretical"])) < tolerance
    assert correlated["theoretical"][19] > correlated["naive_independent"][19]


def test_wilson_boundaries_and_pareto_dominance():
    lo, hi = wilson(np.array([0, 50, 100]), 100)
    assert lo[0] == 0 and hi[-1] == 1
    assert lo[1] < 0.5 < hi[1]
    values = np.array([[1, 2, -0.9], [2, 3, -0.8], [3, 1, -1.0], [1, 2, -0.9]])
    assert pareto_mask(values).tolist() == [True, False, True, True]


def test_infeasible_plan_cannot_be_accepted_by_utility():
    feasible, score = utility({"cost": 100, "latency": 1, "quality": 1, "risk": 0},
                              cost_weight=0, latency_weight=0, risk_weight=0, max_cost=10)
    assert score == 1 and feasible is False


def test_permission_and_argument_errors_cannot_be_repaired_by_retries():
    data = retry_study(trials=5)
    for row in data["rows"]:
        if row["scenario"] != "transient":
            assert row["tool_calls"] == 1 and not row["success"]
    assert np.all(np.diff(data["success_heatmap"], axis=1) >= 0)
    assert np.all(np.diff(data["cost_heatmap"], axis=1) >= 0)


@pytest.mark.parametrize("structure", ["chain", "fanout", "diamond"])
def test_dashboard_generated_graphs(structure):
    sim = Simulator(generated_plan(8, structure), Config(workers=3)).run()
    assert sim.goal_valid() and len(sim.tasks) == 8
