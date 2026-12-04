"""Instrument the Day 99 SQLite controller using a deterministic virtual clock.

Timings, tokens, costs and identity checks are synthetic assumptions. Business
operations and receipts execute the existing local application logic.
"""

from dataclasses import asdict, dataclass
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from conversational_agent import (
    AccessContext, ConversationalAgent, DOCUMENTS, Faults, Result, route_message,
)


COMPONENTS = (
    "User interface", "API gateway", "Identity", "Orchestrator", "Intent router",
    "Conversation state", "Policy engine", "Knowledge base", "Retrieval",
    "SQL database", "Business tools", "Transactional API", "Response validation",
    "Fallback", "Human support queue", "Observability", "Business analytics",
)
POSITIONS = {
    "User interface": (0, 4.8), "API gateway": (0, 3.7), "Identity": (0, 2.6),
    "Orchestrator": (1.6, 3.7), "Intent router": (3.2, 4.8),
    "Conversation state": (3.2, 3.7), "Policy engine": (3.2, 2.6),
    "Knowledge base": (4.8, 4.8), "Retrieval": (4.8, 3.7),
    "SQL database": (4.8, 2.6), "Business tools": (4.8, 1.4),
    "Transactional API": (6.4, 1.4), "Response validation": (6.4, 3.7),
    "Fallback": (6.4, .3), "Human support queue": (8, .3),
    "Observability": (8, 3.7), "Business analytics": (8, 2.6),
}
EDGES = (
    ("User interface", "API gateway"), ("API gateway", "Identity"),
    ("Identity", "Orchestrator"), ("Orchestrator", "Intent router"),
    ("Intent router", "Conversation state"), ("Conversation state", "Policy engine"),
    ("Policy engine", "Knowledge base"), ("Knowledge base", "Retrieval"),
    ("Policy engine", "SQL database"), ("Policy engine", "Business tools"),
    ("Business tools", "Transactional API"), ("Transactional API", "SQL database"),
    ("Retrieval", "Response validation"), ("SQL database", "Response validation"),
    ("Transactional API", "Response validation"), ("Response validation", "Fallback"),
    ("Fallback", "Human support queue"), ("Response validation", "Observability"),
    ("Human support queue", "Observability"), ("Observability", "Business analytics"),
)
STATES = (
    "Request received", "Intent detected", "Identity validated", "Authorization checked",
    "Business rules validated", "Awaiting confirmation", "Executing", "Verifying",
    "Completed", "Denied", "Aborted", "Uncertain", "Reconciling", "Escalated",
)
LAB_DOCUMENTS = DOCUMENTS + (
    ("refunds-v1", "Refund policy: approved refunds take 7 business days."),
    ("returns-cost-v1", "Return shipping: damaged products qualify for free return shipping."),
)


@dataclass(frozen=True)
class Event:
    event_id: str
    trace_id: str
    request_id: str
    request: str
    component: str
    route: str
    previous_state: str
    next_state: str
    start_ms: float
    end_ms: float
    duration_ms: float
    tokens: int
    cost_usd: float
    success: bool
    status: str
    escalation_reason: str | None
    authorization: bool | None
    detail: str
    database: list[dict[str, Any]]


class InstrumentedAgent(ConversationalAgent):
    """Visual adapter; expands only two read-only commands, never mutation syntax."""

    def __init__(self, trace_id: str, **kwargs: Any):
        super().__init__(**kwargs)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.vectors = self.vectorizer.fit_transform([text for _, text in LAB_DOCUMENTS])
        self.trace_id = trace_id
        self.visual_events: list[Event] = []
        self.clock = 0.0
        self.state = "Request received"
        self.request_id = ""
        self.request = ""
        self.visual_route = ""

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute(
            "SELECT tenant,id,owner,status,version FROM orders ORDER BY tenant,id"
        )]

    def emit(self, component: str, state: str, detail: str, *, success: bool = True,
             status: str = "completed", authorization: bool | None = None,
             reason: str | None = None, tokens: int = 0) -> None:
        duration = {
            "Retrieval": 45, "SQL database": 24, "Transactional API": 65,
            "Business tools": 5, "Human support queue": 18,
            "Intent router": 12, "Response validation": 8,
        }.get(component, 3)
        event = Event(
            f"{self.trace_id}-e{len(self.visual_events):03d}", self.trace_id,
            self.request_id, self.request, component, self.visual_route, self.state,
            state, self.clock, self.clock + duration, duration, tokens,
            round(tokens * .000002 + (.0001 if component in {
                "Retrieval", "SQL database", "Transactional API"
            } else 0), 8), success, status, reason, authorization, detail, self.snapshot(),
        )
        self.visual_events.append(event)
        self.clock += duration
        self.state = state

    def handle(self, text: str, context: AccessContext) -> Result:
        self.request, self.request_id = text, f"{self.trace_id}-r{len(self.events):02d}"
        if text == "Can I cancel order 101 and what is the cancellation policy?":
            route = "multi_source"
        elif text == "Refund policy?":
            route = "knowledge"
        else:
            route, _ = route_message(text)
        self.visual_route = route
        self.emit("User interface", "Request received", "Synthetic message received")
        self.emit("API gateway", "Request received", "Local request envelope accepted")
        self.emit("Identity", "Identity validated", "Trusted synthetic identity; no authentication service")
        self.emit("Orchestrator", "Identity validated", "Single deterministic controller")
        self.emit("Intent router", "Intent detected", f"Rule/grammar route: {route}", tokens=80)
        self.emit("Conversation state", "Intent detected", "Load session and pending workflow")
        self.emit("Policy engine", "Authorization checked", "Scoped read or action-bound consent required")
        if route == "multi_source":
            knowledge = self._knowledge("cancellation policy", context)
            lookup = self._lookup(101, context)
            if knowledge.outcome == lookup.outcome == "answered":
                result = Result(route, "answered", knowledge.message + " " + lookup.message,
                                evidence_id=knowledge.evidence_id)
            else:
                result = self._handoff(route, "multi_source_incomplete", context)
            self.events.append({"route": route, "outcome": result.outcome})
        elif text == "Refund policy?":
            result = self._knowledge("refund policy", context)
            self.events.append({"route": route, "outcome": result.outcome})
        else:
            result = super().handle(text, context)
        state, status = {
            "awaiting_confirmation": ("Awaiting confirmation", "waiting"),
            "unavailable_or_forbidden": ("Denied", "denied"),
            "invalid_confirmation": ("Denied", "denied"),
            "ineligible": ("Aborted", "denied"),
            "state_changed": ("Aborted", "denied"),
            "pending_delivery": ("Escalated", "waiting"),
            "queued": ("Escalated", "escalated"),
            "handoff_active": ("Escalated", "waiting"),
        }.get(result.outcome, ("Completed", "completed"))
        self.emit("Response validation", "Verifying", result.message, tokens=50)
        self.emit("Conversation state", state, f"Returned outcome: {result.outcome}", status=status)
        self.emit("Observability", state, "Retain operation errors even after recovery", status=status)
        self.emit("Business analytics", state, "Outcome is not an independent correctness label", status=status)
        return result

    def _order(self, order_id: int, context: AccessContext) -> Any:
        try:
            row = super()._order(order_id, context)
        except ConnectionError:
            self.emit("SQL database", "Uncertain", "Read service unavailable", success=False, status="failed")
            raise
        self.emit("SQL database", "Authorization checked", "Fixed tenant/owner-scoped query",
                  authorization=row is not None, status="completed" if row else "denied")
        return row

    def _knowledge(self, query: str, context: AccessContext) -> Result:
        from sklearn.metrics.pairwise import cosine_similarity
        self.emit("Knowledge base", "Executing", "Read shared fictional policies")
        if self.faults.retrieval_down:
            self.emit("Retrieval", "Uncertain", "Synthetic retrieval outage", success=False, status="failed")
            return self._handoff("knowledge", "retrieval_unavailable", context)
        scores = cosine_similarity(self.vectorizer.transform([query]), self.vectors)[0]
        best = int(scores.argmax())
        accepted = scores[best] > 0 and scores[best] >= self.threshold
        evidence = f"{LAB_DOCUMENTS[best][0]}: {LAB_DOCUMENTS[best][1]}"
        self.emit("Retrieval", "Verifying", f"Top score {scores[best]:.3f}; threshold {self.threshold:.2f}; "
                  + (f"accepted evidence {evidence}" if accepted else "evidence not accepted"),
                  status="completed" if accepted else "waiting")
        if not accepted:
            return self._handoff("knowledge", "insufficient_evidence", context)
        source, text = LAB_DOCUMENTS[best]
        return Result("knowledge", "answered", text, evidence_id=source)

    def _prepare(self, order_id: int, context: AccessContext) -> Result:
        result = super()._prepare(order_id, context)
        waiting = result.outcome == "awaiting_confirmation"
        self.emit("Policy engine", "Business rules validated" if waiting else "Denied", result.message,
                  status="waiting" if waiting else "denied")
        if waiting:
            self.emit("Conversation state", "Awaiting confirmation", "Consent bound to identity, session, order and version",
                      status="waiting")
        return result

    def _cancel_api(self, grant: Any, context: AccessContext) -> str:
        self.emit("Policy engine", "Business rules validated", "Backend rechecks owner/status/version", authorization=True)
        self.emit("Business tools", "Executing", f"Stable operation ID: confirmation {grant['id']}")
        try:
            outcome = super()._cancel_api(grant, context)
        except TimeoutError:
            self.emit("Transactional API", "Uncertain", "Timeout: committed state may differ from agent knowledge",
                      success=False, status="failed")
            raise
        self.emit("Transactional API", "Verifying", f"Atomic mutation/receipt: {outcome}")
        return outcome

    def _receipt(self, token: int, context: AccessContext) -> Any:
        self.emit("Business tools", "Reconciling", f"Read authoritative receipt for operation {token}", status="waiting")
        try:
            receipt = super()._receipt(token, context)
        except ConnectionError:
            self.emit("SQL database", "Uncertain", "Receipt lookup unavailable", success=False, status="failed")
            raise
        self.emit("SQL database", "Verifying", "Receipt found" if receipt else "No committed mock receipt")
        return receipt

    def _handoff(self, route: str, reason: str, context: AccessContext,
                 operation_id: int | None = None) -> Result:
        self.emit("Fallback", "Uncertain" if reason == "outcome_unknown" else "Escalated",
                  reason, reason=reason, status="waiting")
        result = super()._handoff(route, reason, context, operation_id)
        self.emit("Human support queue", "Escalated", result.outcome + "; not assigned or resolved",
                  reason=reason, status="waiting" if result.outcome == "pending_delivery" else "escalated")
        return result


@dataclass(frozen=True)
class Scenario:
    name: str
    messages: tuple[str, ...]
    expected_outcomes: tuple[str, ...]
    resolved_goal: str | None = None
    fault: str = "none"
    threshold: float = .25


SCENARIOS = (
    Scenario("Policy evidence", ("Return policy?",), ("answered",), "returns-v1"),
    Scenario("Order lookup", ("Where is order 101?",), ("answered",), "pending"),
    Scenario("Authorized cancellation", ("Cancel order 101", "Confirm 1"),
             ("awaiting_confirmation", "cancelled"), "cancelled"),
    Scenario("Confirmation required", ("Cancel order 101",), ("awaiting_confirmation",)),
    Scenario("Unauthorized cancellation", ("Cancel order 103",), ("unavailable_or_forbidden",)),
    Scenario("Insufficient evidence", ("Return policy?",), ("queued",), threshold=1),
    Scenario("Temporary service failure", ("Where is order 101?",), ("queued",), fault="read_down"),
    Scenario("Timeout after commit", ("Cancel order 101", "Confirm 1"),
             ("awaiting_confirmation", "cancelled"), "cancelled", "after"),
    Scenario("Unknown transaction outcome", ("Cancel order 101", "Confirm 1", "Confirm 1"),
             ("awaiting_confirmation", "queued", "queued"), fault="unknown"),
    Scenario("Explicit human request", ("Human support",), ("queued",)),
    Scenario("Multi-source information", ("Can I cancel order 101 and what is the cancellation policy?",),
             ("answered",), "multi_source"),
    Scenario("Duplicate confirmation", ("Cancel order 101", "Confirm 1", "Confirm 1"),
             ("awaiting_confirmation", "cancelled", "cancelled"), "cancelled"),
    Scenario("Invalid business state", ("Cancel order 102",), ("ineligible",)),
    Scenario("Timeout before commit", ("Cancel order 101", "Confirm 1"),
             ("awaiting_confirmation", "cancelled"), "cancelled", "before"),
    Scenario("Support unavailable", ("Human support",), ("pending_delivery",), fault="support_down"),
    Scenario("Refund evidence", ("Refund policy?",), ("answered",), "refunds-v1"),
)


def simulate_scenario(scenario: Scenario, index: int = 0) -> dict[str, Any]:
    faults = Faults()
    if scenario.fault in {"before", "after"}:
        faults.api_timeout = scenario.fault
    elif scenario.fault == "unknown":
        faults.api_timeout, faults.receipt_down = "after", True
    elif scenario.fault != "none":
        setattr(faults, scenario.fault, True)
    agent = InstrumentedAgent(f"trace-{index:03d}", faults=faults, threshold=scenario.threshold)
    try:
        context = AccessContext("shop", "alice", "visual-session")
        results = [agent.handle(message, context) for message in scenario.messages]
        snapshot = agent.snapshot()
        order = next(row for row in snapshot if row["tenant"] == "shop" and row["id"] == 101)
        response = results[-1]
        if scenario.resolved_goal == "cancelled":
            resolved = order["status"] == "cancelled" and response.outcome == "cancelled"
        elif scenario.resolved_goal == "pending":
            resolved = response.message == "Order 101: pending." and order["status"] == "pending"
        elif scenario.resolved_goal == "multi_source":
            resolved = response.evidence_id == "cancellation-v1" and "Order 101: pending." in response.message
        elif scenario.resolved_goal:
            resolved = response.evidence_id == scenario.resolved_goal
        else:
            resolved = False
        return {
            "trace_id": agent.trace_id, "scenario": scenario.name,
            "route": agent.visual_route, "messages": list(scenario.messages),
            "events": [asdict(event) for event in agent.visual_events],
            "results": [asdict(result) for result in results], "database": snapshot,
            "operational_success": response.outcome in {"answered", "cancelled"},
            "automation_eligible": scenario.name not in {"Unauthorized cancellation", "Invalid business state", "Explicit human request", "Support unavailable"},
            "response_correct": tuple(r.outcome for r in results) == scenario.expected_outcomes,
            "verified_resolved": bool(resolved), "outcome": response.outcome,
            "api_attempts": agent.api_attempts, "latency_ms": agent.clock,
            "handoffs": [dict(row) for row in agent.db.execute("SELECT reason,operation_id,delivery FROM handoffs")],
            "tokens": sum(event.tokens for event in agent.visual_events),
            "cost_usd": round(sum(event.cost_usd for event in agent.visual_events), 8),
            "assumptions": "Virtual sequential timing, hypothetical usage/prices, trusted synthetic identity",
        }
    finally:
        agent.close()


def demonstration_traces() -> list[dict[str, Any]]:
    return [simulate_scenario(scenario, index) for index, scenario in enumerate(SCENARIOS)]


def validate_trace(trace: dict[str, Any]) -> None:
    events = trace["events"]
    if not events or len({event["event_id"] for event in events}) != len(events):
        raise ValueError("A trace requires events with unique IDs")
    previous_end = 0.0
    for event in events:
        if event["trace_id"] != trace["trace_id"] or not event["request_id"].startswith(trace["trace_id"] + "-r"):
            raise ValueError("Event must belong to its declared trace and request")
        if event["component"] not in COMPONENTS or event["next_state"] not in STATES:
            raise ValueError("Invalid component or workflow state")
        if event["start_ms"] != previous_end or event["duration_ms"] <= 0:
            raise ValueError("Virtual event intervals must be positive and contiguous")
        if event["end_ms"] - event["start_ms"] != event["duration_ms"]:
            raise ValueError("Duration does not match event interval")
        previous_end = event["end_ms"]
