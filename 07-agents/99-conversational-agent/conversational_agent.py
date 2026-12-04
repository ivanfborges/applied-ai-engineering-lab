"""Bounded support orchestration over synthetic data; no LLM or network calls."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import sqlite3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = (
    ("returns-v1", "Return policy: products can be returned within 30 days."),
    ("shipping-v1", "Shipping policy: delivery takes 3 to 5 business days."),
    ("cancellation-v1", "Cancellation policy: only pending orders can be cancelled."),
)


@dataclass(frozen=True)
class AccessContext:
    """Trusted application input, never extracted from a conversational message."""

    tenant: str
    user: str
    session: str

    def __post_init__(self):
        for value in (self.tenant, self.user, self.session):
            if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
                raise ValueError("Context identifiers must contain 1-64 ASCII identifier characters")


@dataclass
class Faults:
    read_down: bool = False
    retrieval_down: bool = False
    support_down: bool = False
    receipt_down: bool = False
    api_timeout: str = "none"

    def __post_init__(self):
        if self.api_timeout not in {"none", "before", "after"}:
            raise ValueError("api_timeout must be none, before or after")
        for value in (self.read_down, self.retrieval_down, self.support_down, self.receipt_down):
            if type(value) is not bool:
                raise ValueError("Fault switches must be booleans")


@dataclass(frozen=True)
class Result:
    route: str
    outcome: str
    message: str
    confirmation_id: int | None = None
    ticket_id: int | None = None
    evidence_id: str | None = None


def route_message(text):
    """A deliberately small grammar: unmatched or compound requests cannot mutate."""
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        raise ValueError("Message must contain 1-500 characters")
    normalized = " ".join(text.lower().strip().rstrip(".?!").split())
    if normalized in {"human support", "i want human support"}:
        return "human", None
    for pattern, route in (
        (r"where is order ([1-9][0-9]{0,8})", "database"),
        (r"cancel order ([1-9][0-9]{0,8})", "cancel"),
        (r"confirm ([1-9][0-9]{0,8})", "confirm"),
    ):
        match = re.fullmatch(pattern, normalized)
        if match:
            return route, int(match[1])
    if re.fullmatch(r"(?:what is the )?(?:return|shipping|cancellation) policy", normalized):
        return "knowledge", normalized
    return "fallback", None


class ConversationalAgent:
    """Single-connection educational controller, not a service or auth provider."""

    def __init__(self, database=":memory:", *, faults=None, threshold=0.25):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be finite and in [0, 1]")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and in [0, 1]")
        self.threshold = threshold
        self.faults = faults if faults is not None else Faults()
        self.db = sqlite3.connect(database)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS orders (
                tenant TEXT, id INTEGER, owner TEXT NOT NULL, status TEXT NOT NULL,
                version INTEGER NOT NULL, PRIMARY KEY (tenant, id)
            );
            CREATE TABLE IF NOT EXISTS confirmations (
                id INTEGER PRIMARY KEY, tenant TEXT, user TEXT, session TEXT,
                order_id INTEGER, version INTEGER, attempted INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS receipts (
                confirmation_id INTEGER PRIMARY KEY, tenant TEXT, user TEXT,
                order_id INTEGER, outcome TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS handoffs (
                id INTEGER PRIMARY KEY, tenant TEXT, user TEXT, session TEXT,
                reason TEXT, operation_id INTEGER, delivery TEXT,
                UNIQUE (tenant, user, session)
            );
        """)
        # INSERT OR IGNORE preserves business/workflow state when a local file is reopened.
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?)", [
                ("shop", 101, "alice", "pending", 0),
                ("shop", 102, "alice", "shipped", 0),
                ("shop", 103, "bob", "pending", 0),
                ("other", 101, "alice", "pending", 0),
            ])
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.vectors = self.vectorizer.fit_transform([text for _, text in DOCUMENTS])
        self.events = []
        self.api_attempts = 0
        self.timeout_injected = False

    def close(self):
        self.db.close()

    def handle(self, text, context):
        if not isinstance(context, AccessContext):
            raise ValueError("A trusted AccessContext is required")
        route, argument = route_message(text)
        if route == "knowledge":
            result = self._knowledge(argument, context)
        elif route == "database":
            result = self._lookup(argument, context)
        elif route == "cancel":
            result = self._prepare(argument, context)
        elif route == "confirm":
            result = self._confirm(argument, context)
        else:
            reason = "explicit_human" if route == "human" else "unsupported_request"
            result = self._handoff(route, reason, context)
        # Body-free telemetry is separate from access-controlled workflow records.
        self.events.append({"route": result.route, "outcome": result.outcome})
        return result

    def _order(self, order_id, context):
        if self.faults.read_down:
            raise ConnectionError("Synthetic order read service unavailable")
        return self.db.execute(
            "SELECT * FROM orders WHERE tenant=? AND id=? AND owner=?",
            (context.tenant, order_id, context.user),
        ).fetchone()

    def _lookup(self, order_id, context):
        try:
            order = self._order(order_id, context)
        except ConnectionError:
            return self._handoff("database", "read_unavailable", context)
        if order is None:
            return Result("database", "unavailable_or_forbidden", "No accessible order.")
        return Result("database", "answered", f"Order {order_id}: {order['status']}.")

    def _knowledge(self, query, context):
        if self.faults.retrieval_down:
            return self._handoff("knowledge", "retrieval_unavailable", context)
        scores = cosine_similarity(self.vectorizer.transform([query]), self.vectors)[0]
        best = int(scores.argmax())
        if scores[best] <= 0 or scores[best] < self.threshold:
            return self._handoff("knowledge", "insufficient_evidence", context)
        source, text = DOCUMENTS[best]
        return Result("knowledge", "answered", text, evidence_id=source)

    def _active_handoff(self, context):
        return self.db.execute(
            "SELECT id FROM handoffs WHERE tenant=? AND user=? AND session=?",
            (context.tenant, context.user, context.session),
        ).fetchone()

    def _prepare(self, order_id, context):
        if self._active_handoff(context):
            return Result("cancel", "handoff_active", "Automation paused for human support.")
        try:
            order = self._order(order_id, context)
        except ConnectionError:
            return self._handoff("cancel", "read_unavailable", context)
        if order is None:
            return Result("cancel", "unavailable_or_forbidden", "No accessible order.")
        if order["status"] != "pending":
            return Result("cancel", "ineligible", "Only pending orders can be cancelled.")
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO confirmations (tenant,user,session,order_id,version) VALUES (?,?,?,?,?)",
                (context.tenant, context.user, context.session, order_id, order["version"]),
            )
        token = cursor.lastrowid
        return Result("cancel", "awaiting_confirmation",
                      f"Cancel order {order_id}? Send 'confirm {token}' to approve this operation.",
                      confirmation_id=token)

    def _receipt(self, token, context):
        if self.faults.receipt_down:
            raise ConnectionError("Synthetic receipt service unavailable")
        return self.db.execute(
            "SELECT * FROM receipts WHERE confirmation_id=? AND tenant=? AND user=?",
            (token, context.tenant, context.user),
        ).fetchone()

    def _confirm(self, token, context):
        grant = self.db.execute(
            "SELECT * FROM confirmations WHERE id=? AND tenant=? AND user=? AND session=?",
            (token, context.tenant, context.user, context.session),
        ).fetchone()
        if grant is None:
            return Result("confirm", "invalid_confirmation", "No matching confirmation.")
        # Every replay first reads authoritative operation state, without another mutation.
        if grant["attempted"]:
            try:
                receipt = self._receipt(token, context)
            except ConnectionError:
                return self._handoff("confirm", "outcome_unknown", context, token)
            if receipt:
                return Result("confirm", receipt["outcome"], "Verified stored operation receipt.")
            return self._handoff("confirm", "outcome_unknown", context, token)
        if self._active_handoff(context):
            return Result("confirm", "handoff_active", "Automation paused for human support.")
        with self.db:
            self.db.execute("UPDATE confirmations SET attempted=1 WHERE id=?", (token,))
        # One initial attempt plus one retry, only after reconciliation proves no receipt.
        for _ in range(2):
            try:
                outcome = self._cancel_api(grant, context)
                return Result("confirm", outcome, "Verified local transaction receipt.")
            except TimeoutError:
                try:
                    receipt = self._receipt(token, context)
                except ConnectionError:
                    return self._handoff("confirm", "outcome_unknown", context, token)
                if receipt:
                    return Result("confirm", receipt["outcome"], "Reconciled after timeout.")
        return self._handoff("confirm", "outcome_unknown", context, token)

    def _cancel_api(self, grant, context):
        """Mock backend: authorize again and commit mutation with its receipt atomically."""
        if (grant["tenant"], grant["user"], grant["session"]) != (
            context.tenant, context.user, context.session
        ):
            raise PermissionError("Grant does not match trusted context")
        self.api_attempts += 1
        inject = self.faults.api_timeout != "none" and not self.timeout_injected
        if inject:
            self.timeout_injected = True
        if inject and self.faults.api_timeout == "before":
            raise TimeoutError("Synthetic timeout before transaction")
        with self.db:
            existing = self.db.execute(
                "SELECT outcome FROM receipts WHERE confirmation_id=?", (grant["id"],)
            ).fetchone()
            if existing:
                return existing["outcome"]
            updated = self.db.execute(
                "UPDATE orders SET status='cancelled', version=version+1 "
                "WHERE tenant=? AND id=? AND owner=? AND status='pending' AND version=?",
                (context.tenant, grant["order_id"], context.user, grant["version"]),
            ).rowcount
            outcome = "cancelled" if updated == 1 else "state_changed"
            self.db.execute("INSERT INTO receipts VALUES (?, ?, ?, ?, ?)",
                            (grant["id"], context.tenant, context.user, grant["order_id"], outcome))
        if inject and self.faults.api_timeout == "after":
            raise TimeoutError("Synthetic response lost after commit")
        return outcome

    def _handoff(self, route, reason, context, operation_id=None):
        delivery = "pending_delivery" if self.faults.support_down else "queued"
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO handoffs "
                "(tenant,user,session,reason,operation_id,delivery) VALUES (?,?,?,?,?,?)",
                (context.tenant, context.user, context.session, reason, operation_id, delivery),
            )
        ticket = self.db.execute(
            "SELECT id,delivery FROM handoffs WHERE tenant=? AND user=? AND session=?",
            (context.tenant, context.user, context.session),
        ).fetchone()
        return Result(route, ticket["delivery"], f"Handoff recorded: {reason}.", ticket_id=ticket["id"])

    def deliver_pending(self):
        """Simulate queue acceptance; no human assignment or resolution is implied."""
        if self.faults.support_down:
            return 0
        with self.db:
            return self.db.execute(
                "UPDATE handoffs SET delivery='queued' WHERE delivery='pending_delivery'"
            ).rowcount

    def analytics(self):
        return {
            "requests": len(self.events),
            "routes": dict(sorted(Counter(e["route"] for e in self.events).items())),
            "outcomes": dict(sorted(Counter(e["outcome"] for e in self.events).items())),
            "api_attempts": self.api_attempts,
            "handoffs": self.db.execute("SELECT COUNT(*) FROM handoffs").fetchone()[0],
        }
