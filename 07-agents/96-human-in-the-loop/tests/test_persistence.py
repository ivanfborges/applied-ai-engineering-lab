"""Actual SQLite reopen, gates, audit order and local transactional receipts."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from from_scratch import Action, Policy, Reviewer
from hitl_persistence import DurableWorkflow, TRANSITIONS, scenario_traces


ACTION = Action("demo", "order", 2500, 0, "evidence")
ROSTER = {"alice": Reviewer("demo", "reviewer"), "senior": Reviewer("demo", "senior"),
          "foreign": Reviewer("other", "senior"), "agent": Reviewer("demo", "senior")}


@pytest.fixture
def engine(tmp_path):
    db = DurableWorkflow(tmp_path / "workflow.sqlite")
    db.propose("w", "a", ACTION)
    yield db
    db.close()


def approve(engine):
    return engine.decide("w", "alice", "approve", "checked", ROSTER, now=1)


def test_restart_resumes_pending_and_replay_after_restart_does_not_repeat(tmp_path):
    path = tmp_path / "durable.sqlite"
    first = DurableWorkflow(path)
    first.propose("w", "a", ACTION)
    first.close()
    second = DurableWorkflow(path)
    assert second.checkpoint("w")["state"] == "AWAITING_APPROVAL"
    approve(second)
    receipt = second.execute("w", ACTION, Policy(), ROSTER, now=2)
    second.close()
    third = DurableWorkflow(path)
    replay = third.execute("w", ACTION, Policy(), {}, now=20)
    assert replay.receipt == receipt.receipt
    assert third.db.execute("SELECT remaining FROM resources").fetchone()[0] == 97_500
    assert third.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 1
    third.close()


@pytest.mark.parametrize("actor", ["unknown", "foreign", "agent"])
def test_unauthorized_decisions_are_audited_and_persisted(engine, actor):
    result = engine.decide("w", actor, "approve", "attempt", ROSTER, now=1)
    assert not result.accepted and result.state == "AWAITING_APPROVAL"
    assert engine.audit("w")[-1]["event"] == "denied"


def test_execute_without_approval_and_after_rejection(engine):
    assert not engine.execute("w", ACTION, Policy(), ROSTER, now=1).accepted
    engine.decide("w", "alice", "reject", "unsupported", ROSTER, now=2)
    assert not engine.execute("w", ACTION, Policy(), ROSTER, now=3).accepted
    assert engine.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 0


@pytest.mark.parametrize("kind", ["action", "context", "policy", "authority", "expiry"])
def test_revalidation_and_expiry(engine, kind):
    approve(engine)
    action, policy, roster, now = ACTION, Policy(), ROSTER, 2
    if kind == "action":
        action = replace(ACTION, amount_cents=2501)
    elif kind == "context":
        with engine.db:
            engine.db.execute("UPDATE resources SET version=version+1")
    elif kind == "policy":
        policy = Policy(version="v2")
    elif kind == "authority":
        roster = {}
    else:
        now = 10
    result = engine.execute("w", action, policy, roster, now=now)
    assert not result.accepted
    assert result.state == ("EXPIRED" if kind == "expiry" else "INVALIDATED")
    assert engine.checkpoint("w")["state"] == result.state
    assert engine.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 0


def test_approval_fields_and_transition_policy(engine):
    approve(engine)
    row = engine.checkpoint("w")
    import json
    record = json.loads(row["approval_json"])
    assert set(record) == {"workflow_id", "action_id", "action_hash", "binding", "reviewer_id",
                           "policy_version", "approved_at", "expires_at"}
    assert record["reviewer_id"] == "alice" and record["approved_at"] == 1
    engine.execute("w", ACTION, Policy(), ROSTER, now=2)
    for event in engine.audit("w"):
        if event["state"] != event["old_state"]:
            assert event["state"] in TRANSITIONS[event["old_state"]]


def test_escalation_and_hard_block(engine):
    engine.decide("w", "alice", "escalate", "specialist needed", ROSTER, now=1)
    assert not engine.decide("w", "alice", "approve", "attempt", ROSTER, now=2).accepted
    assert engine.decide("w", "senior", "approve", "checked", ROSTER, now=3).accepted
    engine.propose("b", "b:a", replace(ACTION, amount_cents=50_001))
    assert not engine.decide("b", "senior", "approve", "attempt", ROSTER, now=1).accepted


def test_eight_scenarios_execute_real_sqlite_and_expected_effects(tmp_path):
    traces = scenario_traces(tmp_path)
    assert {k: v["effects"] for k,v in traces.items()} == {
        "A_success": 1, "B_rejected": 0, "C_unauthorized": 0, "D_modified": 0,
        "E_duplicate": 1, "F_expired": 0, "G_restart": 1, "H_context": 0}
    assert any(e["event"] == "restored" for e in traces["G_restart"]["events"])


def test_unexpected_receipt_failure_rolls_back_balance_state_and_audit(engine):
    import sqlite3
    approve(engine)
    before = engine.audit("w")
    with engine.db:
        engine.db.execute("CREATE TRIGGER fail_receipt BEFORE INSERT ON receipts BEGIN SELECT RAISE(ABORT,'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        engine.execute("w", ACTION, Policy(), ROSTER, now=2)
    assert engine.checkpoint("w")["state"] == "APPROVED"
    assert engine.db.execute("SELECT remaining FROM resources").fetchone()[0] == 100_000
    assert engine.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 0
    assert engine.audit("w") == before
