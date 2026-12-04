"""Analytical boundaries, mandatory constraints and invalid decision inputs."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from from_scratch import select_action


@pytest.mark.parametrize("p,decision", [(0, "ESCALATE"), (0.85, "ESCALATE"),
                                       (0.9, "AUTOMATE"), (1, "AUTOMATE")])
def test_hypothetical_threshold_includes_tie(p, decision):
    assert select_action(p) == decision


def test_hard_constraints_override_expected_loss():
    assert select_action(1, authorized=False, requires_human=True) == "DENY"
    assert select_action(1, requires_human=True) == "ESCALATE"


def test_free_human_escalation_and_expensive_human_boundary():
    assert select_action(0.99, human_cost=0) == "ESCALATE"
    assert select_action(1, human_cost=0) == "AUTOMATE"
    assert select_action(0, human_cost=10) == "AUTOMATE"


@pytest.mark.parametrize("kwargs", [
    {"probability_correct": -0.1}, {"probability_correct": 1.1},
    {"probability_correct": float("nan")}, {"probability_correct": float("inf")},
    {"probability_correct": True}, {"probability_correct": "0.9"},
    {"wrong_answer_cost": 0}, {"wrong_answer_cost": float("inf")},
    {"human_cost": -1}, {"human_cost": float("nan")},
    {"authorized": "yes"}, {"requires_human": 1},
])
def test_invalid_policy_inputs(kwargs):
    with pytest.raises(ValueError):
        select_action(**({"probability_correct": 0.95} | kwargs))
