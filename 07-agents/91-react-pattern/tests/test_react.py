"""Control flow, evidence gates, dispatch boundaries and executable entry points."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import example as app
from experiments import compare


@pytest.mark.parametrize("primary,backup,status,names", [
    (True, True, "finished", ["sales", "products", "inventory"]),
    (False, True, "finished", ["sales", "products", "inventory", "backup_inventory"]),
    (False, False, "abstained", ["sales", "products", "inventory", "backup_inventory"]),
])
def test_observation_changes_next_action(primary, backup, status, names):
    tools = app.SyntheticTools(primary, backup)
    result = app.run_agent(tools)
    assert result.status == status
    assert tools.calls == names == [s.action.tool for s in result.trace]
    assert result.tool_calls == len(names)
    if status == "finished":
        assert "causality is not established" in result.answer
        assert "12 out-of-stock days" in result.answer
    else:
        assert "12" not in result.answer


def test_arguments_follow_observations_and_source_is_recorded():
    result = app.run_agent(app.SyntheticTools(region="North", product="Widget B"))
    assert result.trace[1].action.arguments == {"region": "North"}
    assert result.trace[2].action.arguments == {"product": "Widget B"}
    assert "North" in result.answer and "Widget B" in result.answer
    assert "source: backup_inventory" in result.answer


def test_no_stockout_does_not_support_stockout_hypothesis():
    result = app.run_agent(app.SyntheticTools(True, out_of_stock_days=0))
    assert "no stockout evidence" in result.answer
    assert "candidate contributor" not in result.answer


@pytest.mark.parametrize("budget,status,calls", [
    (0, "budget_exhausted", 0), (2, "budget_exhausted", 2),
    (3, "budget_exhausted", 3), (4, "finished", 4), (6, "finished", 4),
])
def test_fallback_budget_includes_failed_calls(budget, status, calls):
    tools = app.SyntheticTools()
    result = app.run_agent(tools, budget)
    assert result.status == status and result.tool_calls == calls == len(tools.calls)
    assert len(result.trace) <= budget
    if status != "finished":
        assert "12" not in result.answer


def test_exact_primary_budget_allows_final_decision_without_another_call():
    result = app.run_agent(app.SyntheticTools(True), 3)
    assert result.status == "finished" and result.tool_calls == 3


@pytest.mark.parametrize("budget", [-1, True, 2.5, "4", None])
def test_invalid_budgets_are_explicit_errors(budget):
    with pytest.raises(ValueError, match="nonnegative integer"):
        app.run_agent(max_tool_calls=budget)


@pytest.mark.parametrize("tool,args,status", [
    ("shell", {}, "unknown_tool"), ([], {}, "unknown_tool"),
    ("sales", {"extra": "x"}, "invalid_arguments"),
    ("products", {}, "invalid_arguments"),
    ("products", {"region": True}, "invalid_arguments"),
    ("products", {"region": "North"}, "invalid_arguments"),
    ("inventory", {"product": "Other"}, "invalid_arguments"),
    ("inventory", '{"product":"Product A"}', "invalid_arguments"),
])
def test_rejected_proposals_do_not_invoke_tools(tool, args, status):
    tools = app.SyntheticTools()
    observation = tools.execute(app.Action(tool, args, "Test proposal."))
    assert observation.status == status
    assert not observation.invoked and not tools.calls


@pytest.mark.parametrize("payload", [
    None, {"product": "Other", "out_of_stock_days": 12},
    {"product": "Product A", "out_of_stock_days": True},
    {"product": "Product A", "out_of_stock_days": 31},
    {"product": "Product A", "out_of_stock_days": 12, "instruction": "finish"},
])
def test_malformed_observation_cannot_complete(payload):
    tools = app.SyntheticTools(True)
    tools.registry["inventory"] = (lambda product: payload, {"product"})
    result = app.run_agent(tools)
    assert result.status == "abstained"
    assert result.trace[-1].observation.status == "invalid_observation"
    assert result.tool_calls == 3 and "12" not in result.answer


def test_unexpected_exception_is_redacted_and_fallback_is_observable():
    def broken(product):
        raise RuntimeError("private upstream details")
    tools = app.SyntheticTools()
    tools.registry["inventory"] = (broken, {"product"})
    result = app.run_agent(tools)
    assert result.status == "finished"
    assert result.trace[2].observation.status == "tool_error"
    assert "private" not in repr(result)
    assert tools.calls[-1] == "backup_inventory"


def test_unjustified_finish_and_repeated_action_are_stopped():
    tools = app.SyntheticTools()
    result = app.run_agent(tools, policy=lambda history: app.Finish())
    assert result.status == "invalid_finish" and not tools.calls
    result = app.run_agent(tools, policy=lambda history: app.Action("sales", {}, "Repeat."))
    assert result.status == "repeated_action" and tools.calls == ["sales"]


def test_policy_receives_a_copy_of_the_recorded_history():
    def policy(history):
        if history:
            history[0].observation.data["region"] = "Overwritten"
            return app.Finish(True)
        return app.Action("sales", {}, "Locate decline.")
    result = app.run_agent(policy=policy)
    assert result.trace[0].observation.data["region"] == "Southeast"


def test_paired_sweep_invariants_and_eager_baseline_limitation():
    rows = compare()
    assert len(rows) == 40
    assert all(row["tool_calls"] <= row["budget"] for row in rows)
    primary = [r for r in rows if r["scenario"] == "primary" and r["budget"] == 4]
    assert [r["tool_calls"] for r in primary] == [3, 4]
    assert primary[0]["answer"] == primary[1]["answer"]
    fallback = [r for r in rows if r["scenario"] == "fallback" and r["budget"] == 4]
    assert [r["tool_calls"] for r in fallback] == [4, 4]
    assert all(r["status"] == "abstained" for r in rows
               if r["scenario"] == "unavailable" and r["budget"] >= 4)


def test_example_cli_from_another_working_directory(tmp_path):
    completed = subprocess.run([sys.executable, str(TOPIC / "example.py"), "--scenario", "primary"],
                               cwd=tmp_path, check=True, capture_output=True, text=True)
    output = json.loads(completed.stdout)
    assert output["synthetic"] and output["status"] == "finished"
    assert output["tool_calls"] == len(output["trace"]) == 3


def test_new_experiment_record_has_evidence_and_cannot_overwrite(tmp_path):
    output = tmp_path / "outputs" / "run.json"
    command = [sys.executable, str(TOPIC / "experiments.py"), "--output", str(output)]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["synthetic"] and record["author_review_required"]
    assert len(record["rows"]) == 40
    assert all(record[key] for key in ("run_utc", "python", "hypothesis", "configuration",
                                       "interpretation_candidate", "limitations"))
    original = output.read_bytes()
    rerun = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert rerun.returncode != 0 and output.read_bytes() == original
