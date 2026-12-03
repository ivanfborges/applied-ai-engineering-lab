"""Behavioral gates and actual mock balance changes, without external services."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from from_scratch import Action, ApprovalWorkflow, GateError, MockRefunds, Policy, Reviewer


POLICY = Policy()
ACTION = Action("demo", "order-1", 2500, 0, "evidence-1")
ROSTER = {"alice": Reviewer("demo", "reviewer"), "sam": Reviewer("demo", "senior"),
          "outsider": Reviewer("other", "senior"), "agent": Reviewer("demo", "senior")}


def workflow(action=ACTION, name="wf-1", **kwargs):
    return ApprovalWorkflow(name, "agent", action, POLICY, now=0, expires_at=10, **kwargs)


def approve(w, reviewer="alice", roster=None):
    w.decide(reviewer, "approve", "checked fictional evidence", roster or ROSTER, now=1)


def test_pending_approval_causes_zero_effects():
    w, store = workflow(), MockRefunds()
    with pytest.raises(GateError, match="requires approval"):
        w.execute(ACTION, POLICY, ROSTER, store, now=1)
    assert w.state == "awaiting_approval"
    assert store.remaining_cents == 100_000 and not store.receipts
    assert w.audit[-1].event == "denied"


def test_approved_execution_and_replay_change_balance_once():
    w, store = workflow(), MockRefunds()
    approve(w)
    receipt = w.execute(ACTION, POLICY, ROSTER, store, now=2)
    assert w.execute(ACTION, POLICY, ROSTER, store, now=20) == receipt
    assert w.state == "completed" and store.remaining_cents == 97_500
    assert store.version == 1 and len(store.receipts) == 1
    assert w.audit[-1].event == "receipt_replayed"


@pytest.mark.parametrize("reviewer", ["unknown", "outsider", "agent"])
def test_unknown_cross_tenant_and_self_approval_denied(reviewer):
    w = workflow()
    with pytest.raises(GateError, match="lacks authority"):
        approve(w, reviewer)
    assert w.state == "awaiting_approval"


def test_rejection_is_terminal_and_cannot_execute():
    w, store = workflow(), MockRefunds()
    w.decide("alice", "reject", "missing evidence", ROSTER, now=1)
    with pytest.raises(GateError):
        approve(w)
    with pytest.raises(GateError):
        w.execute(ACTION, POLICY, ROSTER, store, now=2)
    assert w.state == "rejected" and not store.receipts


@pytest.mark.parametrize("amount,state", [(10_000, "awaiting_approval"),
                                           (10_001, "escalated"),
                                           (50_000, "escalated"), (50_001, "blocked")])
def test_routing_boundaries(amount, state):
    assert workflow(replace(ACTION, amount_cents=amount)).state == state


def test_escalation_requires_senior_and_does_not_execute():
    w, store = workflow(), MockRefunds()
    w.decide("alice", "escalate", "ambiguous evidence", ROSTER, now=1)
    assert w.state == "escalated" and not store.receipts
    with pytest.raises(GateError):
        approve(w)
    approve(w, "sam")
    assert w.execute(ACTION, POLICY, ROSTER, store, now=2).amount_cents == 2500


def test_hard_limit_cannot_be_overridden_by_senior():
    w = workflow(replace(ACTION, amount_cents=50_001))
    with pytest.raises(GateError):
        approve(w, "sam")
    assert w.state == "blocked"


def test_duplicate_decision_is_refused_without_changing_approval():
    w = workflow()
    approve(w)
    with pytest.raises(GateError):
        approve(w, "sam")
    assert w.state == "approved"


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("tick", [10, 11])
def test_expiry_at_boundary_fails_closed(approved, tick):
    w, store = workflow(), MockRefunds()
    if approved:
        approve(w)
    with pytest.raises(GateError, match="expired"):
        if approved:
            w.execute(ACTION, POLICY, ROSTER, store, now=tick)
        else:
            w.decide("alice", "approve", "late", ROSTER, now=tick)
    assert w.state == "expired" and not store.receipts


@pytest.mark.parametrize("change", [dict(amount_cents=2501), dict(order_id="order-2"),
                                    dict(tenant="other"), dict(resource_version=1),
                                    dict(evidence_id="different")])
def test_every_material_action_change_invalidates_approval(change):
    w, store = workflow(), MockRefunds()
    approve(w)
    with pytest.raises(GateError, match="payload differs"):
        w.execute(replace(ACTION, **change), POLICY, ROSTER, store, now=2)
    assert w.state == "invalidated" and not store.receipts


@pytest.mark.parametrize("policy", [replace(POLICY, version="v2"),
                                   replace(POLICY, hard_limit_cents=40_000)])
def test_changed_policy_content_or_version_invalidates_approval(policy):
    w, store = workflow(), MockRefunds()
    approve(w)
    with pytest.raises(GateError):
        w.execute(ACTION, policy, ROSTER, store, now=2)
    assert w.state == "invalidated" and not store.receipts


def test_revoked_reviewer_cannot_authorize_later_execution():
    w, store = workflow(), MockRefunds()
    approve(w)
    with pytest.raises(GateError):
        w.execute(ACTION, POLICY, {}, store, now=2)
    assert w.state == "invalidated" and not store.receipts


@pytest.mark.parametrize("change", ["version", "balance", "tenant", "order"])
def test_execution_revalidates_current_resource(change):
    w, store = workflow(), MockRefunds()
    approve(w)
    if change == "version":
        store.version = 1
    elif change == "balance":
        store.remaining_cents = 2499
    elif change == "tenant":
        store.tenant = "other"
    else:
        store.order_id = "different"
    before = store.remaining_cents
    with pytest.raises(GateError):
        w.execute(ACTION, POLICY, ROSTER, store, now=2)
    assert w.state == "invalidated" and store.remaining_cents == before
    assert not store.receipts


def test_execution_identifier_cannot_be_reused_for_changed_action():
    first, store = workflow(), MockRefunds()
    approve(first)
    first.execute(ACTION, POLICY, ROSTER, store, now=2)
    other_action = replace(ACTION, resource_version=1, amount_cents=3000)
    other = workflow(other_action)
    approve(other)
    with pytest.raises(GateError, match="identifier reused"):
        other.execute(other_action, POLICY, ROSTER, store, now=2)
    assert len(store.receipts) == 1 and store.remaining_cents == 97_500


def test_immutable_proposal_audit_and_complete_event_order():
    w = workflow()
    with pytest.raises(FrozenInstanceError):
        w.action.amount_cents = 99
    approve(w)
    w.execute(ACTION, POLICY, ROSTER, MockRefunds(), now=2)
    assert [e.event for e in w.audit] == ["proposed", "routed", "approve", "completed"]
    assert [e.sequence for e in w.audit] == list(range(1, 5))
    assert len({e.action_hash for e in w.audit}) == 1
    with pytest.raises(FrozenInstanceError):
        w.audit[0].actor = "different"


@pytest.mark.parametrize("value", [-1, 0, True, 2.5])
def test_invalid_amounts(value):
    with pytest.raises(ValueError):
        replace(ACTION, amount_cents=value)


@pytest.mark.parametrize("reason,decision", [("", "approve"), ("reason", "yes")])
def test_invalid_decision_input(reason, decision):
    w = workflow()
    with pytest.raises(ValueError):
        w.decide("alice", decision, reason, ROSTER, now=1)
    assert w.state == "awaiting_approval"


def test_clock_cannot_go_backwards():
    w = workflow()
    approve(w)
    with pytest.raises(ValueError):
        w.execute(ACTION, POLICY, ROSTER, MockRefunds(), now=0)


def test_policy_and_proposal_validation():
    with pytest.raises(ValueError):
        Policy(reviewer_limit_cents=100, hard_limit_cents=99)
    with pytest.raises(ValueError):
        replace(ACTION, evidence_id=" ")
    with pytest.raises(ValueError):
        ApprovalWorkflow("w", "agent", ACTION, POLICY, now=1, expires_at=1)
