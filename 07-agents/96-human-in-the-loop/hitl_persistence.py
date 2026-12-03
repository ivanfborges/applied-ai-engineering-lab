"""SQLite approval checkpoints and transactional local mock effects, no network."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sqlite3

from from_scratch import Action, Policy, Reviewer, digest, integer, nonempty


@dataclass(frozen=True)
class DecisionResult:
    accepted: bool
    state: str
    reason: str
    receipt: str | None = None


TRANSITIONS = {
    "PROPOSED": {"VALIDATED"},
    "VALIDATED": {"AWAITING_APPROVAL", "ESCALATED", "BLOCKED"},
    "AWAITING_APPROVAL": {"APPROVED", "REJECTED", "ESCALATED", "EXPIRED", "INVALIDATED"},
    "ESCALATED": {"APPROVED", "REJECTED", "EXPIRED", "INVALIDATED"},
    "APPROVED": {"EXECUTING", "EXPIRED", "INVALIDATED"},
    "EXECUTING": {"COMPLETED", "FAILED"},
}


class DurableWorkflow:
    """Trusted local host; IDs are application identities, not authentication.

    Serial SQLite transactions include resource update, receipt and audit.
    There is deliberately no external side effect or distributed guarantee.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS workflows (
                id TEXT PRIMARY KEY, action_id TEXT NOT NULL, action_json TEXT NOT NULL,
                action_hash TEXT NOT NULL, policy_json TEXT NOT NULL, binding TEXT NOT NULL,
                state TEXT NOT NULL, proposer TEXT NOT NULL, reviewer TEXT,
                approved_at INTEGER, expires_at INTEGER NOT NULL, last_tick INTEGER NOT NULL,
                required_role TEXT NOT NULL, approval_json TEXT);
            CREATE TABLE IF NOT EXISTS resources (
                tenant TEXT, order_id TEXT, version INTEGER NOT NULL,
                remaining INTEGER NOT NULL CHECK(remaining >= 0), PRIMARY KEY(tenant,order_id));
            CREATE TABLE IF NOT EXISTS receipts (
                workflow_id TEXT PRIMARY KEY, binding TEXT NOT NULL, receipt TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, workflow_id TEXT NOT NULL,
                tick INTEGER NOT NULL, event TEXT NOT NULL, old_state TEXT NOT NULL,
                state TEXT NOT NULL, actor TEXT NOT NULL, reason TEXT NOT NULL);
        ''')
        self.db.commit()

    def close(self):
        self.db.close()

    def _get(self, workflow_id):
        row = self.db.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        if row is None:
            raise ValueError("unknown workflow")
        return dict(row)

    def checkpoint(self, workflow_id):
        return self._get(workflow_id)

    def audit(self, workflow_id=None):
        query = "SELECT * FROM audit" + (" WHERE workflow_id=?" if workflow_id else "") + " ORDER BY seq"
        return [dict(row) for row in self.db.execute(query, (workflow_id,) if workflow_id else ())]

    def _event(self, row, now, event, actor, reason, state=None):
        target = state or row["state"]
        if target != row["state"] and target not in TRANSITIONS.get(row["state"], set()):
            raise ValueError(f"invalid transition {row['state']} -> {target}")
        self.db.execute("INSERT INTO audit(workflow_id,tick,event,old_state,state,actor,reason) VALUES(?,?,?,?,?,?,?)",
                        (row["id"], now, event, row["state"], target, actor, reason))
        self.db.execute("UPDATE workflows SET state=?,last_tick=? WHERE id=?", (target, now, row["id"]))
        row["state"] = target

    def _time(self, row, now):
        integer(now, "now", row["last_tick"])

    def _allowed(self, row, actor, roster):
        action = json.loads(row["action_json"])
        reviewer = roster.get(actor)
        return (reviewer is not None and actor != row["proposer"]
                and reviewer.tenant == action["tenant"]
                and (reviewer.role == "senior" or row["required_role"] == "reviewer"))

    def propose(self, workflow_id, action_id, action, policy=Policy(), *, now=0,
                expires_at=10, proposer="agent"):
        for name, value in (("workflow_id", workflow_id), ("action_id", action_id), ("proposer", proposer)):
            nonempty(value, name)
        integer(now, "now")
        integer(expires_at, "expires_at", now+1)
        payload, config = asdict(action), asdict(policy)
        binding = digest({"workflow_id": workflow_id, "action_id": action_id,
                          "action": payload, "policy": config, "expires_at": expires_at})
        role = "senior" if action.amount_cents > policy.reviewer_limit_cents else "reviewer"
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT INTO workflows VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (workflow_id, action_id, json.dumps(payload), digest(payload), json.dumps(config),
                             binding, "PROPOSED", proposer, None, None, expires_at, now, role, None))
            row = self._get(workflow_id)
            self._event(row, now, "proposal", proposer, "fictional refund submitted")
            self._event(row, now, "validate", "policy", "typed proposal validated", "VALIDATED")
            state = ("BLOCKED" if action.amount_cents > policy.hard_limit_cents
                     else "ESCALATED" if role == "senior" else "AWAITING_APPROVAL")
            self._event(row, now, "route", "policy", "mandatory refund approval", state)
            self.db.execute("INSERT OR IGNORE INTO resources VALUES(?,?,?,?)",
                            (action.tenant, action.order_id, 0, 100_000))
        return self.checkpoint(workflow_id)

    def decide(self, workflow_id, actor, decision, reason, roster, *, now):
        nonempty(actor, "actor")
        nonempty(reason, "reason")
        if decision not in {"approve", "reject", "escalate"}:
            raise ValueError("unknown decision")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self._get(workflow_id)
            self._time(row, now)
            state = None
            refusal = None
            if row["state"] not in {"AWAITING_APPROVAL", "ESCALATED"}:
                refusal = "not awaiting a decision"
            elif now >= row["expires_at"]:
                refusal, state = "approval deadline reached", "EXPIRED"
            elif not self._allowed(row, actor, roster):
                refusal = "reviewer lacks scoped authority"
            elif decision == "escalate" and row["state"] == "ESCALATED":
                refusal = "already at highest tier"
            if refusal:
                self._event(row, now, "denied", actor, refusal, state)
                return DecisionResult(False, row["state"], refusal)
            target = {"approve": "APPROVED", "reject": "REJECTED", "escalate": "ESCALATED"}[decision]
            if decision == "approve":
                approval = {"workflow_id": workflow_id, "action_id": row["action_id"],
                            "action_hash": row["action_hash"], "binding": row["binding"],
                            "reviewer_id": actor, "policy_version": json.loads(row["policy_json"])["version"],
                            "approved_at": now, "expires_at": row["expires_at"]}
                self.db.execute("UPDATE workflows SET reviewer=?,approved_at=?,approval_json=? WHERE id=?",
                                (actor, now, json.dumps(approval), workflow_id))
            if decision == "escalate":
                self.db.execute("UPDATE workflows SET required_role='senior' WHERE id=?", (workflow_id,))
            self._event(row, now, decision, actor, reason, target)
            return DecisionResult(True, target, reason)

    def execute(self, workflow_id, candidate, policy, roster, *, now):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self._get(workflow_id)
            self._time(row, now)
            refusal, target = None, None
            if digest(asdict(candidate)) != row["action_hash"]:
                refusal = "action modified; renewed validation and approval required"
                target = "INVALIDATED" if row["state"] in {"APPROVED", "AWAITING_APPROVAL", "ESCALATED"} else None
            elif row["state"] == "COMPLETED":
                receipt = self.db.execute("SELECT receipt FROM receipts WHERE workflow_id=?", (workflow_id,)).fetchone()[0]
                self._event(row, now, "duplicate_receipt", "executor", "no additional mock effect")
                return DecisionResult(True, "COMPLETED", "cached receipt", receipt)
            elif row["state"] != "APPROVED":
                refusal = "execution requires approval"
            elif now >= row["expires_at"]:
                refusal, target = "approval expired", "EXPIRED"
            elif (asdict(policy) != json.loads(row["policy_json"])
                  or not self._allowed(row, row["reviewer"], roster)):
                refusal, target = "policy or reviewer authority changed", "INVALIDATED"
            else:
                approval = json.loads(row["approval_json"])
                binding = digest({"workflow_id": workflow_id, "action_id": row["action_id"],
                                  "action": json.loads(row["action_json"]),
                                  "policy": json.loads(row["policy_json"]), "expires_at": row["expires_at"]})
                if approval["binding"] != binding or row["binding"] != binding:
                    refusal, target = "approval binding mismatch", "INVALIDATED"
                resource = self.db.execute("SELECT * FROM resources WHERE tenant=? AND order_id=?",
                                           (candidate.tenant, candidate.order_id)).fetchone()
                if resource is None or resource["version"] != candidate.resource_version:
                    refusal, target = "resource context changed", "INVALIDATED"
                elif resource["remaining"] < candidate.amount_cents:
                    refusal, target = "insufficient refundable balance", "INVALIDATED"
            if refusal:
                self._event(row, now, "denied", "executor", refusal, target)
                return DecisionResult(False, row["state"], refusal)
            self._event(row, now, "revalidate", "executor", "policy, consent and resource checked", "EXECUTING")
            receipt = f"mock:{workflow_id}:{row['binding'][:12]}"
            self.db.execute("UPDATE resources SET remaining=remaining-?,version=version+1 WHERE tenant=? AND order_id=?",
                            (candidate.amount_cents, candidate.tenant, candidate.order_id))
            self.db.execute("INSERT INTO receipts VALUES(?,?,?)", (workflow_id, row["binding"], receipt))
            self._event(row, now, "execute", "executor", "SQLite mock effect and receipt committed together", "COMPLETED")
            return DecisionResult(True, "COMPLETED", "local mock effect", receipt)


def scenario_traces(directory):
    """Execute all eight requested durable-control scenarios in separate databases."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    roster = {"alice": Reviewer("demo", "reviewer"), "sam": Reviewer("demo", "senior")}
    policy = Policy()
    traces = {}
    for name in ("A_success", "B_rejected", "C_unauthorized", "D_modified",
                 "E_duplicate", "F_expired", "G_restart", "H_context"):
        db = directory / f"{name}.sqlite"
        if db.exists():
            raise ValueError("scenario database must be new; preserve historical runs")
        engine = DurableWorkflow(db)
        action = Action("demo", "order-1", 2500, 0, "synthetic-evidence")
        engine.propose(name, f"{name}:act", action, now=0, expires_at=10)
        if name == "G_restart":
            engine.close()
            engine = DurableWorkflow(db)
            assert engine.checkpoint(name)["state"] == "AWAITING_APPROVAL"
            with engine.db:
                row = engine._get(name)
                engine._event(row, 1, "restored", "host", "new connection loaded SQLite checkpoint")
        actor = "unknown" if name == "C_unauthorized" else "alice"
        engine.decide(name, actor, "reject" if name == "B_rejected" else "approve",
                      "scripted synthetic reviewer decision", roster, now=2)
        if name == "H_context":
            with engine.db:
                engine.db.execute("UPDATE resources SET version=version+1")
        candidate = replace(action, amount_cents=25_000) if name == "D_modified" else action
        engine.execute(name, candidate, policy, roster, now=10 if name == "F_expired" else 3)
        if name == "E_duplicate":
            engine.close()
            engine = DurableWorkflow(db)
            engine.execute(name, action, policy, roster, now=4)
        traces[name] = {"events": engine.audit(name), "checkpoint": engine.checkpoint(name),
                        "effects": engine.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]}
        engine.close()
    return traces
