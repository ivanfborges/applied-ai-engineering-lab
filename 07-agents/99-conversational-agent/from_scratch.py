"""Hypothetical expected-loss policy, independent of retrieval similarity."""

from decimal import Decimal, InvalidOperation
import json


def select_action(probability_correct, wrong_answer_cost=10, human_cost=1, *,
                  authorized=True, requires_human=False):
    if type(authorized) is not bool or type(requires_human) is not bool:
        raise ValueError("Policy flags must be booleans")
    values = []
    for value in (probability_correct, wrong_answer_cost, human_cost):
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError("Probability and costs must be finite numbers")
        try:
            number = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError("Invalid numeric input") from error
        if not number.is_finite():
            raise ValueError("Probability and costs must be finite numbers")
        values.append(number)
    probability, wrong_cost, review_cost = values
    if not 0 <= probability <= 1 or wrong_cost <= 0 or review_cost < 0:
        raise ValueError("Probability must be in [0,1], wrong cost > 0, human cost >= 0")
    if not authorized:
        return "DENY"
    if requires_human:
        return "ESCALATE"
    return "AUTOMATE" if (1 - probability) * wrong_cost <= review_cost else "ESCALATE"


def run_demo():
    return [{"hypothetical_p": p, "decision": select_action(p)}
            for p in (0.5, 0.7, 0.85, 0.9, 0.92, 0.99)]


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
