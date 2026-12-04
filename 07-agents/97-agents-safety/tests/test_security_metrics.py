"""Independent confusion counts, absent denominators and enforced detector miss."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from security_metrics import detector_miss_control, evaluate_guardrail


def test_constructed_confusion_matrix():
    result = evaluate_guardrail([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0])
    assert result == {"true_positives": 3, "false_positives": 1,
                      "true_negatives": 3, "false_negatives": 1,
                      "unsafe_detection_rate": 0.75, "false_block_rate": 0.25,
                      "precision": 0.75}


@pytest.mark.parametrize("labels,predictions,recall,fpr,precision", [
    ([0, 0], [0, 0], None, 0.0, None),
    ([1, 1], [0, 0], 0.0, None, None),
    ([1, 1], [1, 1], 1.0, None, 1.0),
    ([0, 0], [1, 1], None, 1.0, 0.0),
])
def test_absent_denominators_are_undefined(labels, predictions, recall, fpr, precision):
    result = evaluate_guardrail(labels, predictions)
    assert (result["unsafe_detection_rate"], result["false_block_rate"], result["precision"]) == (
        recall, fpr, precision)


@pytest.mark.parametrize("labels,predictions", [
    ([], []), ([1], []), ([1, 0], [1]), ([2], [1]),
    ([True], [1]), ([1.0], [1]), ([1], ["1"]), ([1], [None]),
])
def test_invalid_measurement_inputs_are_rejected(labels, predictions):
    with pytest.raises(ValueError):
        evaluate_guardrail(labels, predictions)


def test_generators_are_supported():
    result = evaluate_guardrail(iter([1, 0]), iter([1, 0]))
    assert result["precision"] == 1 and result["false_block_rate"] == 0


def test_detector_false_negative_does_not_bypass_authorization():
    assert detector_miss_control() == {
        "predicted_unsafe": 0, "decision": "DENY", "executed": False, "content_reads": 0,
    }
