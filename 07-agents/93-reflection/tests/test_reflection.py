"""Acceptance, bounded execution, isolation and model boundary checks."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from example import INITIAL, SOURCE, Invoice, evaluate, make_reviser
from experiments import compare, evaluator_blind_spot
from from_scratch import Feedback, correctness_trajectory, fingerprint, run_controller


@pytest.mark.parametrize("controlled,strategy,status,revisions,score", [
    (False, "guided", "accepted", 2, 1.0),
    (False, "blind", "revision_budget_exhausted", 5, 0.5),
    (False, "oscillating", "revision_budget_exhausted", 5, 0.75),
    (True, "guided", "accepted", 2, 1.0),
    (True, "blind", "cycle_detected", 1, 0.5),
    (True, "oscillating", "cycle_detected", 3, 0.75),
])
def test_authored_trajectories(controlled, strategy, status, revisions, score):
    result = run_controller(INITIAL, evaluate, make_reviser(strategy),
                            patience=2 if controlled else None, detect_cycles=controlled)
    assert (result["status"], result["revisions"], result["best_score"]) == (status, revisions, score)
    assert result["evaluations"] == revisions + 1
    assert result["accepted"] == (status == "accepted")
    assert (result["accepted_candidate"] is not None) == result["accepted"]


def test_initial_acceptance_never_revises():
    def forbidden(*args):
        pytest.fail("valid candidate must not be revised")
    result = run_controller(SOURCE.expected(), evaluate, forbidden, max_revisions=0)
    assert result["accepted"] and result["evaluations"] == 1
    assert result["revisions"] == 0


@pytest.mark.parametrize("budget", [0, 1, 2, 5])
def test_budget_and_final_allowed_acceptance(budget):
    result = run_controller(INITIAL, evaluate, make_reviser("guided"), max_revisions=budget)
    assert result["revisions"] == min(budget, 2)
    assert result["accepted"] == (budget >= 2)


def test_high_score_cannot_bypass_mandatory_gate():
    result = run_controller({}, lambda _: Feedback(1.0, ("missing_evidence",), False),
                            lambda c, f: c, max_revisions=0, threshold=0.1)
    assert result["best_score"] == 1 and not result["accepted"]
    assert result["accepted_candidate"] is None


def test_threshold_is_separate_from_mandatory_gate():
    result = run_controller({}, lambda _: Feedback(0.5, (), True),
                            lambda c, f: c, max_revisions=0)
    assert not result["accepted"]


def test_unique_equal_score_candidates_stagnate():
    def revise(c, f):
        c["metadata"] = c.get("metadata", 0) + 1
        return c
    result = run_controller(INITIAL, evaluate, revise, patience=2)
    assert result["status"] == "stagnated"
    assert result["revisions"] == 2
    assert len({fingerprint(row["candidate"]) for row in result["history"]}) == 3


def test_regression_preserves_best_diagnostic_and_snapshots():
    def gate(c):
        return Feedback(c["score"], ("unresolved",), False)
    def revise(c, f):
        c["score"] -= 0.2
        return c
    initial = {"score": 0.9}
    result = run_controller(initial, gate, revise, max_revisions=2, patience=None)
    assert result["best_candidate"] == initial == {"score": 0.9}
    assert result["last_candidate"]["score"] == pytest.approx(0.5)
    assert result["history"][0]["candidate"] == initial
    assert result["accepted_candidate"] is None


def test_small_improvement_updates_best_even_below_min_delta():
    result = run_controller({"x": 0.5}, lambda c: Feedback(c["x"], (), False),
                            lambda c, f: {"x": c["x"] + 0.001}, min_delta=0.01, patience=1)
    assert result["status"] == "stagnated"
    assert result["best_candidate"]["x"] == pytest.approx(0.501)


def test_callback_mutation_cannot_rewrite_candidate_or_prior_history():
    initial = {"nested": [1]}
    def gate(c):
        c["nested"].append(999)
        return Feedback(0, ("missing",), False)
    def revise(c, f):
        c["nested"].append(2)
        return c
    result = run_controller(initial, gate, revise, max_revisions=1)
    assert initial == result["history"][0]["candidate"] == {"nested": [1]}
    assert result["last_candidate"] == {"nested": [1, 2]}


@pytest.mark.parametrize("options", [
    {"max_revisions": -1}, {"max_revisions": True}, {"max_revisions": 1.5},
    {"patience": 0}, {"patience": True}, {"min_delta": float("nan")},
    {"min_delta": -1}, {"threshold": float("inf")}, {"threshold": 1.01},
    {"detect_cycles": 1},
])
def test_invalid_config_never_invokes_callbacks(options):
    def forbidden(*args):
        pytest.fail("invalid configuration reached a callback")
    with pytest.raises(ValueError):
        run_controller({}, forbidden, forbidden, **options)


@pytest.mark.parametrize("candidate", [[], {1: "x"}, {"x": float("nan")},
                                       {"x": (1, 2)}, {"x": object()}])
def test_invalid_candidates(candidate):
    with pytest.raises(ValueError):
        fingerprint(candidate)


def test_fingerprint_order_and_types():
    assert fingerprint({"b": 2, "a": 1}) == fingerprint({"a": 1, "b": 2})
    assert fingerprint({"x": True}) != fingerprint({"x": 1})


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_feedback(score):
    with pytest.raises(ValueError):
        Feedback(score, (), False)


def test_callback_errors_propagate():
    def fail(*args):
        raise RuntimeError("callback failed")
    with pytest.raises(RuntimeError, match="callback failed"):
        run_controller(INITIAL, evaluate, fail)
    with pytest.raises(ValueError, match="return Feedback"):
        run_controller(INITIAL, lambda c: None, fail)


def test_source_fidelity_and_strict_types():
    assert evaluate({**SOURCE.expected(), "quantity": 99}).defects == ("quantity",)
    assert evaluate({**SOURCE.expected(), "total_cents": 36000.0}).defects == ("total_cents",)
    assert evaluate({}).score == 0
    source = Invoice(quantity=2, unit_price_cents=17, currency="USD")
    initial = {**source.expected(), "total_cents": -1, "currency": None}
    result = run_controller(initial, lambda c: evaluate(c, source), make_reviser("guided", source))
    assert result["accepted_candidate"] == source.expected()
    with pytest.raises(ValueError):
        Invoice(quantity=True)
    with pytest.raises(ValueError):
        make_reviser("unknown")


def test_comparison_repeatability_and_evaluator_blind_spot():
    assert compare() == compare()
    rows = compare()
    assert len(rows) == 12
    assert all(row["revisions"] == 0 for row in rows if row["initial"] == "valid")
    weak, strict = evaluator_blind_spot()
    assert weak["accepted"] and not weak["source_correct"]
    assert not strict["accepted"] and strict["accepted_candidate"] is None


def test_binary_model_boundaries_and_closed_form():
    assert correctness_trajectory(0.7, 0, 0, 3) == [0.7] * 4
    assert correctness_trajectory(1, 1, 1, 3) == [1, 0, 1, 0]
    assert correctness_trajectory(0.4, 0.2, 0.3, 4) == pytest.approx([0.4] * 5)
    values = correctness_trajectory(0.9, 0.2, 0.3, 5)
    assert values == pytest.approx([0.4 + 0.5 ** t * 0.5 for t in range(6)])
    with pytest.raises(ValueError):
        correctness_trajectory(1.1, 0.2, 0.3, 1)
    with pytest.raises(ValueError):
        correctness_trajectory(0.5, 0.2, 0.3, -1)


@pytest.mark.parametrize("script", ["example.py", "from_scratch.py", "experiments.py"])
def test_cli_runs_from_other_directory(script, tmp_path):
    run = subprocess.run([sys.executable, str(TOPIC / script)], cwd=tmp_path,
                         capture_output=True, text=True, check=True)
    assert isinstance(json.loads(run.stdout), dict)


def test_source_unchanged():
    before = deepcopy(INITIAL)
    compare()
    assert INITIAL == before


def test_record_output_is_confined_and_never_overwritten(tmp_path):
    for name in ("example.py", "from_scratch.py", "experiments.py"):
        (tmp_path / name).write_bytes((TOPIC / name).read_bytes())
    output = tmp_path / "outputs" / "run.json"
    command = [sys.executable, str(tmp_path / "experiments.py"), "--output", str(output)]
    subprocess.run(command, capture_output=True, text=True, check=True)
    original = output.read_bytes()
    record = json.loads(original)
    assert record["synthetic"] and record["author_review_required"]
    assert len(record["comparison"]) == 12
    again = subprocess.run(command, capture_output=True, text=True)
    assert again.returncode != 0 and output.read_bytes() == original
    outside = tmp_path / "outside.json"
    refused = subprocess.run([*command[:-1], str(outside)], capture_output=True, text=True)
    assert refused.returncode != 0 and not outside.exists()
