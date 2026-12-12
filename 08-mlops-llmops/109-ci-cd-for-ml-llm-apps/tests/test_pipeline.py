import json
import subprocess
import sys
from pathlib import Path

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

import example
from from_scratch import paired_bootstrap_gate


def test_normalization_preserves_words_and_ignores_case_and_whitespace():
    assert example.normalize("  TEN\tDays\n") == "ten days"


@pytest.mark.parametrize("response", [
    [],
    {"answer": "10 days"},
    {"answer": "10 days", "source": "doc-01", "score": 1},
    {"answer": 10, "source": "doc-01"},
    {"answer": "   ", "source": None},
    {"answer": "10 days", "source": 1},
    {"answer": "10 days", "source": ""},
])
def test_schema_rejects_malformed_responses(response):
    assert not example.valid_schema(response)


def test_unknown_question_abstains_and_invalid_inputs_raise():
    assert example.answer_question("unseen-question", "healthy") == example.ABSTENTION
    with pytest.raises(ValueError, match="question"):
        example.answer_question(" ", "healthy")
    with pytest.raises(ValueError, match="version"):
        example.answer_question("policy-01", "unavailable")


@pytest.mark.parametrize(("question", "response", "failed_check"), [
    ("policy-01", {"answer": "10 days", "source": "doc-02"}, "retrieval_generation_integration"),
    ("policy-02", {"answer": "20 days"}, "in_process_smoke"),
])
def test_functional_failure_stops_before_evaluation(monkeypatch, question, response, failed_check):
    original = example.answer_question

    def serve(case_id, version):
        return response if case_id == question else original(case_id, version)

    monkeypatch.setattr(example, "answer_question", serve)
    report = example.release_report("healthy")
    assert report["functional_checks"][failed_check] is False
    assert report["eligible"] is False
    assert "evaluation_gates" not in report


def test_correct_answer_with_wrong_citation_fails_behavioral_case(monkeypatch):
    monkeypatch.setitem(example.OVERRIDES["healthy"], "policy-03", {
        "answer": "30 days", "source": "doc-02",
    })
    result = example.evaluate("healthy")
    assert result.failed_cases == ("policy-03",)
    assert result.invalid_responses == ()


def test_invalid_response_vetoes_even_when_quality_gates_pass(monkeypatch):
    monkeypatch.setitem(example.OVERRIDES["healthy"], "policy-03", {"answer": "30 days"})
    report = example.release_report("healthy")
    assert report["candidate"]["invalid_responses"] == ("policy-03",)
    assert report["evaluation_gates"] == {
        "response_contract": False,
        "minimum_quality": True,
        "point_non_regression": True,
        "zero_critical_failures": True,
    }
    assert report["eligible"] is False


def test_critical_failure_vetoes_even_when_both_quality_gates_pass():
    baseline = example.Evaluation(100, (), (), ())
    candidate = example.Evaluation(100, ("missing-evidence",), (), ("missing-evidence",))
    assert example.release_gates(baseline, candidate) == {
        "response_contract": True,
        "minimum_quality": True,
        "point_non_regression": True,
        "zero_critical_failures": False,
    }


def test_quality_gates_include_exact_boundaries():
    baseline = example.Evaluation(100, tuple(map(str, range(8))), (), ())
    candidate = example.Evaluation(100, tuple(map(str, range(10))), (), ())
    assert all(example.release_gates(baseline, candidate).values())


@pytest.mark.parametrize(("candidate", "exit_code", "correct", "failed_gates"), [
    ("healthy", 0, 12, set()),
    ("regressed", 1, 8, {"minimum_quality", "point_non_regression", "zero_critical_failures"}),
])
def test_release_cli_reports_functional_and_evaluation_results(candidate, exit_code, correct, failed_gates):
    result = subprocess.run(
        [sys.executable, str(TOPIC / "example.py"), "--candidate", candidate],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == exit_code, result.stderr
    report = json.loads(result.stdout)
    assert all(report["functional_checks"].values())
    assert report["baseline"]["correct"] == 11
    assert report["candidate"]["correct"] == correct
    assert report["candidate"]["invalid_responses"] == []
    assert report["candidate"]["critical_failures"] == (["unknown-01"] if failed_gates else [])
    assert {name for name, passed in report["evaluation_gates"].items() if not passed} == failed_gates
    assert report["eligible"] is (exit_code == 0)


def test_paired_resampling_keeps_identical_outcomes_together():
    result = paired_bootstrap_gate([0, 1, 0], [0, 1, 0], tolerance=0, n_resamples=100)
    assert result.delta == result.lower_bound == 0
    assert result.passes


def test_positive_point_change_can_fail_seeded_lower_bound():
    baseline = [1] * 17 + [0, 0, 1]
    candidate = [1] * 17 + [1, 1, 0]
    first = paired_bootstrap_gate(baseline, candidate)
    assert first == paired_bootstrap_gate(baseline, candidate)
    assert first.delta == pytest.approx(0.05)
    assert first.lower_bound == pytest.approx(-0.10)
    assert not first.passes


@pytest.mark.parametrize(("baseline", "candidate", "kwargs", "error"), [
    ([], [], {}, "aligned"),
    ([0, 1], [0], {}, "aligned"),
    ([0, 1], [float("nan"), 1], {}, "scores"),
    ([0, 1], [1, 2], {}, "scores"),
    ([0, 1], [0, 1], {"confidence": 1}, "confidence"),
    ([0, 1], [0, 1], {"tolerance": -0.01}, "tolerance"),
    ([0, 1], [0, 1], {"n_resamples": 1}, "n_resamples"),
    ([0, 1], [0, 1], {"n_resamples": 2.5}, "n_resamples"),
    ([0, 1], [0, 1], {"seed": 0.5}, "seed"),
])
def test_bootstrap_rejects_invalid_inputs(baseline, candidate, kwargs, error):
    with pytest.raises(ValueError, match=error):
        paired_bootstrap_gate(baseline, candidate, **kwargs)
