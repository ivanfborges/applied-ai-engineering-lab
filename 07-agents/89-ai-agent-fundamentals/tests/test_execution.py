"""Evidence handling, policy feedback and runtime limits over synthetic tools."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import example as app


@pytest.mark.parametrize("mode", app.MODES)
@pytest.mark.parametrize("order_id,status,source", [
    ("A", "processing", "order"), ("B", "delivered", "carrier"),
    ("C", "in_transit", "support"), ("D", None, None), ("unknown", None, None),
])
def test_status_requires_fixture_evidence(mode, order_id, status, source):
    result = app.run(mode, order_id)
    assert (result.status, result.source) == (status, source)
    assert result.reason == ("objective_met" if status else "no_evidence")
    assert result.cost == sum(event.cost for event in result.trace)


@pytest.mark.parametrize("order_id,calls,cost", [("A", 1, 1), ("B", 2, 3),
                                                 ("C", 3, 7), ("D", 3, 7)])
def test_known_workflow_matches_default_policy(order_id, calls, cost):
    workflow = app.run("workflow", order_id)
    agent = app.run("agent", order_id)
    assert workflow == agent
    assert (len(agent.trace), agent.cost) == (calls, cost)
    chain = app.run("chain", order_id)
    assert len(chain.trace) == 3 and chain.cost == 7
    assert chain.status == agent.status


def test_policy_responds_to_observation_and_changed_cost():
    env = app.demo_environment()
    state = app.State("C")
    assert app.decide(state, env) == "order"
    app.execute("order", state, env, 7, 3)
    assert app.decide(state, env) == "carrier"
    app.execute("carrier", state, env, 7, 3)
    assert app.decide(state, env) == "support"
    env.costs["carrier"] = 8
    changed = app.run("agent", "C", env)
    assert [event.action for event in changed.trace] == ["order", "support"]
    assert changed.status == "in_transit"
    assert app.decide(changed, env) is None


@pytest.mark.parametrize("mode", app.MODES)
@pytest.mark.parametrize("budget,steps,reason,calls,cost", [
    (0, 3, "budget_limit", 0, 0), (1, 3, "budget_limit", 1, 1),
    (3, 3, "budget_limit", 2, 3), (7, 0, "step_limit", 0, 0),
    (7, 1, "step_limit", 1, 1), (7, 2, "step_limit", 2, 3),
])
def test_limits_apply_before_execution(mode, budget, steps, reason, calls, cost):
    result = app.run(mode, "C", budget=budget, max_steps=steps)
    assert (result.reason, len(result.trace), result.cost) == (reason, calls, cost)
    assert result.status is None


def test_exact_boundary_success_and_no_evidence_are_distinct():
    assert app.run("agent", "C", budget=7, max_steps=3).reason == "objective_met"
    assert app.run("agent", "D", budget=7, max_steps=3).reason == "no_evidence"
    # A naive chain can resolve the objective and still exhaust its sequence budget.
    partial = app.run("chain", "A", budget=1)
    assert partial.status == "processing" and partial.reason == "budget_limit"


def test_executor_rejects_disallowed_and_repeated_policy_actions():
    with pytest.raises(ValueError, match="disallowed"):
        app.run("agent", "C", policy=lambda *_: "delete_order")
    with pytest.raises(ValueError, match="precede"):
        app.run("agent", "C", policy=lambda *_: "support")
    repeated = app.run("agent", "C", policy=lambda *_: "order")
    assert repeated.reason == "repeated_action"
    assert repeated.cost == 1 and len(repeated.trace) == 1


def test_missing_evidence_never_becomes_delivery_claim():
    env = app.demo_environment()
    env.carrier.clear()
    assert app.run("agent", "B", env).status is None
    env.orders["C"] = app.Order("shipped")
    result = app.run("agent", "C", env)
    assert result.status == "in_transit"
    assert [event.action for event in result.trace] == ["order", "support"]


def test_runs_are_repeatable_and_do_not_mutate_environment():
    env = app.demo_environment()
    before = deepcopy(env)
    assert app.run("agent", "C", env) == app.run("agent", "C", env)
    assert env == before


@pytest.mark.parametrize("kwargs", [
    {"budget": -1}, {"budget": True}, {"budget": 1.5},
    {"max_steps": -1}, {"max_steps": False},
])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError, match="nonnegative integers"):
        app.run("agent", "B", **kwargs)


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_invalid_costs(value):
    env = app.demo_environment()
    env.costs["carrier"] = value
    with pytest.raises(ValueError, match="positive integers"):
        app.run("agent", "B", env)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, True])
def test_invalid_information_scores(value):
    env = app.demo_environment()
    env.information["carrier"] = value
    with pytest.raises(ValueError, match="finite and nonnegative"):
        app.run("agent", "B", env)


def test_invalid_request_or_environment():
    for mode, order_id in (("invalid", "A"), ("agent", " "), ("agent", None)):
        with pytest.raises(ValueError):
            app.run(mode, order_id)
    env = app.demo_environment()
    env.support["C"] = "guess"
    with pytest.raises(ValueError, match="supported status"):
        app.run("agent", "C", env)


def test_cli_from_another_working_directory(tmp_path):
    result = subprocess.run([sys.executable, str(TOPIC / "example.py")],
                            cwd=tmp_path, check=True, text=True, capture_output=True)
    report = json.loads(result.stdout)
    assert report["synthetic"] is True and len(report["rows"]) == 12
    invalid = subprocess.run([sys.executable, str(TOPIC / "example.py"), "--budget", "-1"],
                             cwd=tmp_path, text=True, capture_output=True)
    assert invalid.returncode == 2 and "nonnegative integers" in invalid.stderr
