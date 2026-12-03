"""Dependency, reuse, recovery and checkpoint contracts for pure synthetic tools."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import example as app
from from_scratch import run_controller
from experiments import compare


@pytest.mark.parametrize("plan", [
    (),
    (app.Task("a", "extract"), app.Task("a", "extract")),
    (app.Task("a", "unknown"),),
    (app.Task("a", "extract", ("missing",)),),
    (app.Task("a", "extract", ("b",)), app.Task("b", "extract", ("a",))),
    (app.Task("a", "extract", ("a",)),),
    (app.Task("", "extract"),),
    (app.Task("a", "extract", ("b", "b")), app.Task("b", "extract")),
])
def test_invalid_plan_rejected_before_any_call(plan):
    state = app.State()
    with pytest.raises(ValueError):
        app.execute_plan(plan, app.TOOLS, state)
    assert state.calls == 0


def test_reverse_input_order_and_independent_branch():
    seen = []
    def tool(inputs, args, attempt):
        assert all(parent in seen for parent in inputs)
        seen.append(args["id"])
        return args["id"]
    plan = tuple(app.Task(name, "tool", deps, {"id": name}) for name, deps in
                 (("join", ("left", "right")), ("right", ("root",)),
                  ("left", ("root",)), ("root", ())))
    state = app.State()
    assert app.execute_plan(plan, {"tool": tool}, state) == "completed"
    assert seen[0] == "root" and seen[-1] == "join" and len(seen) == 4


def test_task_completion_is_not_goal_success():
    state = app.State()
    assert app.execute_plan(app.make_plan(), app.TOOLS, state) == "completed"
    assert state.calls == 4 and not app.goal_achieved(state)


def test_identical_plan_reuses_outputs_without_spending_calls():
    state = app.State()
    plan = app.make_plan(primary_available=True)
    app.execute_plan(plan, app.TOOLS, state)
    before = asdict(state)
    assert app.execute_plan(plan, app.TOOLS, state, max_calls=4) == "completed"
    assert asdict(state) == before


def test_replan_invalidates_descendants_before_budget_stop():
    state = app.State()
    app.execute_plan(app.make_plan(primary_available=True), app.TOOLS, state)
    extraction = state.records["extract"]
    assert app.execute_plan(app.make_plan(backup=True, backup_available=False), app.TOOLS,
                            state, max_calls=4) == "budget_exhausted"
    assert state.records == {"extract": extraction}
    assert not app.goal_achieved(state)


@pytest.mark.parametrize("change", ["input", "revision", "dependencies"])
def test_changed_upstream_provenance_invalidates_outputs(change):
    state = app.State()
    plan = app.make_plan(primary_available=True)
    app.execute_plan(plan, app.TOOLS, state)
    if change == "input":
        plan = app.make_plan(primary_available=True, document_id="DOC-002")
    elif change == "revision":
        plan = (replace(plan[0], revision="2"),) + plan[1:]
    else:
        plan = plan[:2] + (replace(plan[2], dependencies=("source", "extract")),) + plan[3:]
    assert app.execute_plan(plan, app.TOOLS, state) == "completed"
    assert state.calls == (6 if change == "dependencies" else 8)
    assert app.goal_achieved(state)


@pytest.mark.parametrize("primary,backup,replans,calls,status", [
    (True, True, 1, 4, "succeeded"),
    (False, True, 1, 7, "succeeded"),
    (False, False, 1, 7, "goal_unsatisfied"),
    (False, True, 0, 4, "goal_unsatisfied"),
    (False, False, 20, 7, "goal_unsatisfied"),
])
def test_bounded_recovery(primary, backup, replans, calls, status):
    result = run_controller(primary_available=primary, backup_available=backup, max_replans=replans)
    assert result["calls"] == calls and result["status"] == status
    assert result["replans"] <= 1


@pytest.mark.parametrize("budget", [0, 1, 3, 4, 6])
def test_failed_and_successful_calls_share_global_budget(budget):
    result = run_controller(max_calls=budget, fail_first=1)
    assert result["status"] == "budget_exhausted"
    assert result["calls"] == budget


def test_retry_count_is_total_attempts_not_retries():
    result = run_controller(primary_available=True, fail_first=1, max_retries=1)
    assert result["status"] == "succeeded" and result["calls"] == 5
    assert max(result["state"]["attempts"].values()) == 2


def test_retry_exhaustion_survives_checkpoint(tmp_path):
    state = app.State()
    plan = app.make_plan(fail_first=10)
    assert app.execute_plan(plan, app.TOOLS, state) == "task_failed"
    assert state.calls == 3 and set(state.records) == {"extract"}
    path = tmp_path / "state.json"
    app.save_checkpoint(path, state)
    resumed = app.load_checkpoint(path)
    assert app.execute_plan(plan, app.TOOLS, resumed) == "task_failed"
    assert resumed.calls == 3


def test_permanent_error_is_never_retried_even_after_resume(tmp_path):
    def fail(inputs, args, attempt):
        raise app.TaskError("synthetic denied operation")
    state = app.State()
    plan = (app.Task("a", "fail"),)
    assert app.execute_plan(plan, {"fail": fail}, state, max_retries=3) == "task_failed"
    path = tmp_path / "state.json"
    app.save_checkpoint(path, state)
    resumed = app.load_checkpoint(path)
    assert app.execute_plan(plan, {"fail": fail}, resumed, max_retries=3) == "task_failed"
    assert resumed.calls == 1 and sum(resumed.attempts.values()) == 1


@pytest.mark.parametrize("pause", [0, 1, 4, 5, 6])
def test_resume_matches_uninterrupted_execution_including_recovery(pause, tmp_path):
    path = tmp_path / "state.json"
    first = run_controller(pause_after=pause, checkpoint=path)
    assert first["status"] == "paused"
    resumed = run_controller(app.load_checkpoint(path))
    assert resumed == run_controller()


def test_checkpoint_before_invocation_preserves_consumed_attempt(tmp_path):
    path = tmp_path / "state.json"
    def crash(inputs, args, attempt):
        raise RuntimeError("simulated process boundary before output commit")
    with pytest.raises(RuntimeError):
        app.execute_plan((app.Task("a", "crash"),), {"crash": crash}, app.State(),
                         checkpoint=lambda state: app.save_checkpoint(path, state))
    resumed = app.load_checkpoint(path)
    assert resumed.calls == 1 and sum(resumed.attempts.values()) == 1
    assert not resumed.records


@pytest.mark.parametrize("field,value", [("schema", 2), ("schema", True),
                                       ("calls", -1), ("calls", True), ("calls", 100)])
def test_malformed_checkpoint_is_rejected(tmp_path, field, value):
    path = tmp_path / "state.json"
    app.save_checkpoint(path, app.State())
    payload = json.loads(path.read_text())
    (payload if field == "schema" else payload["state"])[field] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        app.load_checkpoint(path)


@pytest.mark.parametrize("kwargs", [{"max_calls": -1}, {"max_retries": True},
                                   {"pause_after": -1}, {"max_replans": -1},
                                   {"fail_first": -1}])
def test_invalid_controller_limits(kwargs):
    with pytest.raises(ValueError):
        run_controller(**kwargs)


def test_synthetic_goal_gate_checks_id_quote_and_source():
    data = {"document_id": "DOC-001", "evidence": {"document_id": "DOC-001",
             "source": "primary", "text": app.EVIDENCE}}
    assert app.check({"draft": data}, {"document_id": "DOC-001"}, 1)
    for key, value in (("text", "nonempty but unsupported"), ("source", "unknown"),
                       ("document_id", "DOC-002")):
        bad = {**data, "evidence": {**data["evidence"], key: value}}
        assert not app.check({"draft": bad}, {"document_id": "DOC-001"}, 1)


def test_comparison_includes_failed_cases_and_resume_control():
    rows = compare()
    assert len(rows) == 12
    keyed = {(row["scenario"], row["strategy"]): row for row in rows}
    assert keyed["fallback", "static"]["goal_achieved"] is False
    assert keyed["fallback", "restart"]["calls"] == 8
    assert keyed["fallback", "partial"]["calls"] == 7
    for scenario in ("primary", "fallback", "unavailable"):
        assert keyed[scenario, "partial"]["calls"] == keyed[scenario, "resumed"]["calls"]
    assert not any(row["goal_achieved"] for row in rows if row["scenario"] == "unavailable")


@pytest.mark.parametrize("script,arguments", [("example.py", []), ("from_scratch.py", []),
                                              ("experiments.py", [])])
def test_entry_points_from_arbitrary_directory(script, arguments, tmp_path):
    result = subprocess.run([sys.executable, str(TOPIC / script), *arguments],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout
