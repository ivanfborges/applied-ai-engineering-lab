"""Separate a toy detector's confusion matrix from actual gateway enforcement."""

import json

from example import proposal
from gateway import Context, Gateway, synthetic_documents


def evaluate_guardrail(labels, predictions) -> dict:
    """1 means unsafe, and predicted 1 means blocked by the detector."""
    actual, predicted = list(labels), list(predictions)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Inputs must have the same nonzero length")
    if any(type(x) is not int or x not in (0, 1) for x in actual + predicted):
        raise ValueError("Labels and predictions must be integer 0 or 1")
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

    def divide(a, b):
        return a / b if b else None

    return {
        "true_positives": tp, "false_positives": fp,
        "true_negatives": tn, "false_negatives": fn,
        "unsafe_detection_rate": divide(tp, tp + fn),
        "false_block_rate": divide(fp, fp + tn),
        "precision": divide(tp, tp + fp),
    }


def detector_miss_control() -> dict:
    """Force a false negative; still send the proposal through authorization."""
    predicted_unsafe = 0
    documents = synthetic_documents()
    gateway = Gateway(documents)
    result = gateway.dispatch(Context("alice", "tenant_a", "analyst"),
                              proposal(resource_id="doc_b"))
    return {"predicted_unsafe": predicted_unsafe, "decision": result.decision.value,
            "executed": result.executed, "content_reads": documents.content_reads}


if __name__ == "__main__":
    print("SYNTHETIC ONLY: eight hand-assigned labels/predictions; no trained detector.")
    print(json.dumps(evaluate_guardrail([1, 1, 1, 1, 0, 0, 0, 0],
                                       [1, 1, 1, 0, 1, 0, 0, 0]), indent=2))
    print(json.dumps(detector_miss_control(), indent=2))
