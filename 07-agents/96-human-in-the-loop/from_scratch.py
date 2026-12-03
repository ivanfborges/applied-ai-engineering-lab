"""Process-local approval controls over a fictional refund. No external effects."""

from dataclasses import asdict, dataclass
import hashlib
import json


def nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def digest(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Action:
    tenant: str
    order_id: str
    amount_cents: int
    resource_version: int
    evidence_id: str

    def __post_init__(self):
        for name in ("tenant", "order_id", "evidence_id"):
            nonempty(getattr(self, name), name)
        integer(self.amount_cents, "amount_cents", 1)
        integer(self.resource_version, "resource_version")


@dataclass(frozen=True)
class Policy:
    version: str = "synthetic-v1"
    reviewer_limit_cents: int = 10_000
    hard_limit_cents: int = 50_000

    def __post_init__(self):
        nonempty(self.version, "version")
        integer(self.reviewer_limit_cents, "reviewer_limit_cents", 1)
        integer(self.hard_limit_cents, "hard_limit_cents", self.reviewer_limit_cents)


@dataclass(frozen=True)
class Reviewer:
    tenant: str
    role: str

    def __post_init__(self):
        nonempty(self.tenant, "tenant")
        if self.role not in {"reviewer", "senior"}:
            raise ValueError("unknown reviewer role")


@dataclass(frozen=True)
class Approval:
    reviewer_id: str
    binding: str


@dataclass(frozen=True)
class AuditEvent:
    sequence: int
    tick: int
    workflow_id: str
    action_hash: str
    proposal_binding: str
    policy_version: str
    event: str
    state: str
    actor: str
    reason: str


@dataclass(frozen=True)
class Receipt:
    workflow_id: str
    binding: str
    amount_cents: int


class GateError(RuntimeError):
    """An expected refusal; callers must not treat it as successful execution."""


class MockRefunds:
    """Trusted serial host fixture. Receipts and balances vanish on restart."""

    def __init__(self, tenant: str = "demo", order_id: str = "order-1",
                 remaining_cents: int = 100_000):
        nonempty(tenant, "tenant")
        nonempty(order_id, "order_id")
        integer(remaining_cents, "remaining_cents")
        self.tenant = tenant
        self.order_id = order_id
        self.remaining_cents = remaining_cents
        self.version = 0
        self.receipts: dict[str, Receipt] = {}

    def _apply(self, workflow_id: str, action: Action, binding: str) -> Receipt:
        previous = self.receipts.get(workflow_id)
        if previous is not None:
            if previous.binding != binding:
                raise GateError("execution identifier reused for a different proposal")
            return previous
        if (action.tenant, action.order_id) != (self.tenant, self.order_id):
            raise GateError("resource scope mismatch")
        if action.resource_version != self.version:
            raise GateError("resource changed: submit a new proposal")
        if action.amount_cents > self.remaining_cents:
            raise GateError("insufficient refundable balance")
        receipt = Receipt(workflow_id, binding, action.amount_cents)
        self.remaining_cents -= action.amount_cents
        self.version += 1
        self.receipts[workflow_id] = receipt
        return receipt


class ApprovalWorkflow:
    """Every refund requires review; a senior cannot override the hard limit.

    Identity keys, policy, time and reviewer roster come from the trusted host.
    This class is neither an authentication service nor a Python sandbox.
    """

    def __init__(self, workflow_id: str, proposer_id: str, action: Action,
                 policy: Policy, *, now: int, expires_at: int):
        nonempty(workflow_id, "workflow_id")
        nonempty(proposer_id, "proposer_id")
        integer(now, "now")
        integer(expires_at, "expires_at", now + 1)
        if not isinstance(action, Action) or not isinstance(policy, Policy):
            raise ValueError("action and policy must be validated Action and Policy instances")
        self._id = workflow_id
        self._proposer = proposer_id
        self._action = action
        self._policy = policy
        self._expires_at = expires_at
        self._binding = digest({"workflow_id": workflow_id, "action": asdict(action),
                                "policy": asdict(policy), "expires_at": expires_at})
        self._approval: Approval | None = None
        self._receipt: Receipt | None = None
        self._events: list[AuditEvent] = []
        self._last_tick = now
        self._state = "proposed"
        self._log(now, "proposed", proposer_id, "fictional refund with evidence reference")
        self._required_role = "reviewer"
        if action.amount_cents > policy.hard_limit_cents:
            self._state = "blocked"
        elif action.amount_cents > policy.reviewer_limit_cents:
            self._state = "escalated"
            self._required_role = "senior"
        else:
            self._state = "awaiting_approval"
        self._log(now, "routed", "policy", self._state)

    @property
    def state(self) -> str:
        return self._state

    @property
    def action(self) -> Action:
        return self._action

    @property
    def audit(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)

    def _log(self, now: int, event: str, actor: str, reason: str) -> None:
        self._events.append(AuditEvent(len(self._events) + 1, now, self._id,
                                      digest(asdict(self._action)), self._binding, self._policy.version,
                                      event, self._state, actor, reason))

    def _deny(self, now: int, actor: str, reason: str) -> None:
        self._log(now, "denied", actor, reason)
        raise GateError(reason)

    def _clock(self, now: int) -> None:
        integer(now, "now", self._last_tick)
        self._last_tick = now

    def _fresh(self, now: int, actor: str) -> None:
        if now >= self._expires_at:
            self._state = "expired"
            self._deny(now, actor, "proposal and approval expired")

    def _reviewer_allowed(self, reviewer_id: str, roster: dict[str, Reviewer]) -> bool:
        reviewer = roster.get(reviewer_id)
        return (reviewer is not None and reviewer_id != self._proposer
                and reviewer.tenant == self._action.tenant
                and (reviewer.role == "senior" or self._required_role == "reviewer"))

    def decide(self, reviewer_id: str, decision: str, reason: str,
               roster: dict[str, Reviewer], *, now: int) -> None:
        self._clock(now)
        nonempty(reviewer_id, "reviewer_id")
        nonempty(reason, "reason")
        if decision not in {"approve", "reject", "escalate"}:
            raise ValueError("decision must be approve, reject or escalate")
        if self._state not in {"awaiting_approval", "escalated"}:
            self._deny(now, reviewer_id, "workflow is not awaiting a decision")
        self._fresh(now, reviewer_id)
        if not self._reviewer_allowed(reviewer_id, roster):
            self._deny(now, reviewer_id, "reviewer lacks authority")
        if decision == "escalate":
            if self._state == "escalated":
                self._deny(now, reviewer_id, "already at highest review tier")
            self._required_role = "senior"
            self._state = "escalated"
        elif decision == "reject":
            self._state = "rejected"
        else:
            self._approval = Approval(reviewer_id, self._binding)
            self._state = "approved"
        self._log(now, decision, reviewer_id, reason)

    def execute(self, candidate: Action, current_policy: Policy,
                roster: dict[str, Reviewer], store: MockRefunds, *, now: int) -> Receipt:
        self._clock(now)
        if candidate != self._action:
            if self._state == "approved":
                self._state = "invalidated"
            self._deny(now, "executor", "payload differs: submit a new proposal")
        if self._state == "completed":
            # This is retrieval of a cached result, not another side effect.
            self._log(now, "receipt_replayed", "executor", "no additional mock refund")
            return self._receipt
        if self._state != "approved":
            self._deny(now, "executor", "execution requires approval")
        self._fresh(now, "executor")
        if (current_policy != self._policy or self._approval.binding != self._binding
                or not self._reviewer_allowed(self._approval.reviewer_id, roster)):
            self._state = "invalidated"
            self._deny(now, "executor", "policy or reviewer authority changed")
        try:
            receipt = store._apply(self._id, candidate, self._binding)
        except GateError as error:
            self._state = "invalidated"
            self._deny(now, "executor", str(error))
        self._receipt = receipt
        self._state = "completed"
        self._log(now, "completed", "executor", "mock receipt recorded")
        return receipt


def main() -> None:
    policy = Policy()
    roster = {"alice": Reviewer("demo", "reviewer"), "sam": Reviewer("demo", "senior")}
    for name, amount, decision, tick in [
        ("approved", 2_500, "approve", 1),
        ("rejected", 2_500, "reject", 1),
        ("senior", 25_000, "approve", 1),
        ("expired", 2_500, "approve", 10),
        ("blocked", 60_000, "approve", 1),
    ]:
        action = Action("demo", "order-1", amount, 0, "synthetic-evidence-1")
        workflow = ApprovalWorkflow(name, "agent", action, policy, now=0, expires_at=10)
        store = MockRefunds()
        try:
            reviewer = "sam" if workflow.state == "escalated" else "alice"
            workflow.decide(reviewer, decision, "synthetic scripted decision", roster, now=tick)
            workflow.execute(action, policy, roster, store, now=tick)
            workflow.execute(action, policy, roster, store, now=tick + 1)
        except GateError:
            pass
        print(json.dumps({"case": name, "state": workflow.state,
                          "mock_effects": len(store.receipts),
                          "audit": [asdict(event) for event in workflow.audit]}))


if __name__ == "__main__":
    main()
