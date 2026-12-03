"""Three handwritten revision policies on one synthetic invoice; no LLM."""

from copy import deepcopy
from dataclasses import dataclass
import json

from from_scratch import Candidate, Feedback, run_controller


@dataclass(frozen=True)
class Invoice:
    quantity: int = 3
    unit_price_cents: int = 12000
    currency: str = "BRL"

    def __post_init__(self):
        if type(self.quantity) is not int or self.quantity < 1:
            raise ValueError("quantity must be a positive integer")
        if type(self.unit_price_cents) is not int or self.unit_price_cents < 0:
            raise ValueError("unit_price_cents must be a nonnegative integer")
        if self.currency not in ("BRL", "USD", "EUR"):
            raise ValueError("currency must be BRL, USD or EUR in this toy schema")

    def expected(self) -> Candidate:
        return {"quantity": self.quantity, "unit_price_cents": self.unit_price_cents,
                "total_cents": self.quantity * self.unit_price_cents,
                "currency": self.currency}


SOURCE = Invoice()
INITIAL = {**SOURCE.expected(), "total_cents": 30000, "currency": None}
STRATEGIES = ("guided", "blind", "oscillating")


def evaluate(candidate: Candidate, source: Invoice = SOURCE) -> Feedback:
    """Check source fidelity in four fields; ignore extra metadata fields."""
    expected = source.expected()
    defects = tuple(field for field, value in expected.items()
                    if type(candidate.get(field)) is not type(value)
                    or candidate.get(field) != value)
    return Feedback(1 - len(defects) / len(expected), defects, not defects)


def make_reviser(strategy: str, source: Invoice = SOURCE):
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")

    def revise(candidate: Candidate, feedback: Feedback) -> Candidate:
        result = deepcopy(candidate)
        if strategy == "blind" or not feedback.defects:
            return result
        field = feedback.defects[0]
        result[field] = source.expected()[field]
        if strategy == "oscillating":
            # Fix one field while deliberately corrupting the other.
            if field == "currency":
                result["total_cents"] = 30000
            else:
                result["currency"] = None
        return result

    return revise


def run_examples(*, controlled: bool = False) -> dict:
    return {strategy: run_controller(
        INITIAL, evaluate, make_reviser(strategy), max_revisions=5,
        detect_cycles=controlled, patience=2 if controlled else None,
    ) for strategy in STRATEGIES}


if __name__ == "__main__":
    print(json.dumps(run_examples(), indent=2))
