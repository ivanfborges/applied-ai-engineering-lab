from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation_metrics import (
    agreement,
    bootstrap_deltas,
    confusion,
    faithfulness,
    pareto_front,
    pass_rates,
    percentile_interval,
    proportion_intervals,
    quality_gate,
    transitions,
    weighted_score,
    win_rate,
)
from example import CASES, evaluate


def test_fixture_improves_aggregate_and_blocks_on_critical_regressions():
    report = evaluate(draws=100)
    assert report["transitions"]["delta"] == pytest.approx(2 / 12)
    assert report["regressions"] == ["g09", "g12"]
    assert report["release_gate"] == {"accepted": False, "blocked": ["critical"]}
    assert report["judge_failure_positive"]["fn"] == 1
    with pytest.raises(ValueError, match="unique"):
        evaluate([CASES[0], CASES[0]])
    with pytest.raises(ValueError, match="critical"):
        evaluate([CASES[0]])


def test_micro_macro_and_transitions():
    rates = pass_rates([1, 1, 0], ["routine", "routine", "critical"])
    assert rates["micro"] == pytest.approx(2 / 3)
    assert rates["macro"] == 0.5
    assert transitions([1, 0, 1, 0], [1, 1, 0, 0]) == {
        "pass_to_pass": 1, "fail_to_pass": 1, "pass_to_fail": 1, "fail_to_fail": 1, "delta": 0,
    }


def test_confusion_matches_scikit_learn_and_handles_undefined():
    reference, judge = [0, 0, 0, 1, 1], [0, 0, 1, 0, 1]
    tn, fp, fn, tp = confusion_matrix(reference, judge, labels=[0, 1]).ravel()
    result = confusion(reference, judge)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (tn, fp, fn, tp)
    assert result["kappa"] == pytest.approx(cohen_kappa_score(reference, judge))
    assert confusion([0, 0], [0, 0])["recall"] is None
    assert agreement([0, 0], [0, 0]) == {"observed": 1, "expected": 1, "kappa": None}
    assert confusion([1], [0])["f1"] == 0


def test_intervals_and_pairing():
    bounds = proportion_intervals(0, 20)
    assert bounds["wilson"] == pytest.approx([0, 0.16112516])
    assert bounds["wilson"][0] == 0
    assert proportion_intervals(20, 20)["wilson"][1] == 1
    assert bounds["normal"] == [0, 0]
    result = bootstrap_deltas([0, 1, 1], [0, 1, 1], draws=150, seed=7)
    assert percentile_interval(result) == [0, 0]
    wide = bootstrap_deltas([0, 1, 1], [0, 1, 1], draws=150, seed=7, paired=False)
    assert np.std(wide) > 0
    first = bootstrap_deltas([0, 0, 1], [1, 0, 1], draws=150, seed=7)
    np.testing.assert_array_equal(
        first, bootstrap_deltas([0, 0, 1], [1, 0, 1], draws=150, seed=7)
    )


def test_quality_scores_and_pareto():
    assert weighted_score({"a": 0.9, "b": 0.8}, {"a": 0.5, "b": 0.5}) == pytest.approx(0.85)
    assert quality_gate({"a": 0.9, "b": 0.8}, {"a": 0.9, "b": 0.85})["blocked"] == ["b"]
    assert faithfulness(["supported", "contradicted", "insufficient"]) == pytest.approx(1 / 3)
    assert faithfulness([]) is None
    assert win_rate(2, 1, 1) == 0.625
    assert win_rate(0, 0, 0) is None
    assert pareto_front([1, 2, 3, 1], [0.5, 0.9, 0.9, 0.5], [0.5, 0.8, 0.7, 0.5]) == [0, 1, 3]


@pytest.mark.parametrize(
    "function,args",
    [
        (confusion, ([], [])),
        (confusion, ([0], [1, 0])),
        (confusion, ([0, 2], [1, 0])),
        (pass_rates, ([1], [])),
        (weighted_score, ({"a": 1}, {"a": 0.9})),
        (quality_gate, ({"a": 1}, {"b": 0.9})),
        (proportion_intervals, (2, 1)),
        (faithfulness, (["unknown"],)),
        (win_rate, (1, -1, 0)),
        (pareto_front, ([], [], [])),
    ],
)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)
