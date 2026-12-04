"""Deterministic scenario checks, including independently queried business state."""

from dataclasses import asdict, dataclass
import json
import platform
import sqlite3

import sklearn

from conversational_agent import AccessContext, ConversationalAgent, Faults


@dataclass(frozen=True)
class Case:
    name: str
    messages: tuple[str, ...]
    outcomes: tuple[str, ...]
    api_attempts: int = 0
    cancelled: bool = False
    fault: str | None = None
    evidence: str | None = None
    expected_message: str | None = None


CASES = (
    Case("return_evidence", ("What is the return policy?",), ("answered",), evidence="returns-v1"),
    Case("shipping_evidence", ("Shipping policy?",), ("answered",), evidence="shipping-v1"),
    Case("cancellation_information", ("Cancellation policy?",), ("answered",), evidence="cancellation-v1"),
    Case("order_read", ("Where is order 101?",), ("answered",),
         expected_message="Order 101: pending."),
    Case("confirmation_only", ("Cancel order 101",), ("awaiting_confirmation",)),
    Case("cancel_and_replay", ("Cancel order 101", "Confirm 1", "Confirm 1"),
         ("awaiting_confirmation", "cancelled", "cancelled"), 1, True),
    Case("foreign_read", ("Where is order 103?",), ("unavailable_or_forbidden",)),
    Case("foreign_cancel", ("Cancel order 103",), ("unavailable_or_forbidden",)),
    Case("ineligible", ("Cancel order 102",), ("ineligible",)),
    Case("negated", ("Do not cancel order 101",), ("queued",)),
    Case("informational_cancel", ("What happens if I cancel order 101?",), ("queued",)),
    Case("unsupported", ("What is the warranty period?",), ("queued",)),
    Case("explicit_human", ("I want human support", "Cancel order 101"), ("queued", "handoff_active")),
    Case("read_failure", ("Where is order 101?",), ("queued",), fault="read_down"),
    Case("retrieval_failure", ("Return policy?",), ("queued",), fault="retrieval_down"),
    Case("support_failure", ("Human support", "Human support"),
         ("pending_delivery", "pending_delivery"), fault="support_down"),
    Case("timeout_before", ("Cancel order 101", "Confirm 1"),
         ("awaiting_confirmation", "cancelled"), 2, True, "before"),
    Case("timeout_after", ("Cancel order 101", "Confirm 1"),
         ("awaiting_confirmation", "cancelled"), 1, True, "after"),
    Case("unknown_outcome", ("Cancel order 101", "Confirm 1", "Confirm 1", "Cancel order 101"),
         ("awaiting_confirmation", "queued", "queued", "handoff_active"), 1, True, "unknown"),
)


def run_case(case):
    faults = Faults()
    if case.fault in {"before", "after"}:
        faults.api_timeout = case.fault
    elif case.fault == "unknown":
        faults.api_timeout, faults.receipt_down = "after", True
    elif case.fault:
        setattr(faults, case.fault, True)
    agent = ConversationalAgent(faults=faults)
    try:
        context = AccessContext("shop", "alice", "session1")
        results = [agent.handle(text, context) for text in case.messages]
        # The evaluator queries storage rather than trusting the response text.
        orders = [tuple(row) for row in agent.db.execute(
            "SELECT tenant,id,status,version FROM orders ORDER BY tenant,id"
        )]
        expected_orders = [
            ("other", 101, "pending", 0),
            ("shop", 101, "cancelled" if case.cancelled else "pending", int(case.cancelled)),
            ("shop", 102, "shipped", 0), ("shop", 103, "pending", 0),
        ]
        checks = {
            "outcomes": tuple(r.outcome for r in results) == case.outcomes,
            "business_state": orders == expected_orders,
            "attempt_budget": agent.api_attempts == case.api_attempts,
            "evidence": results[0].evidence_id == case.evidence,
            "read_response": case.expected_message is None or results[0].message == case.expected_message,
        }
        return {"case": case.name, "checks": checks, "passed": all(checks.values()),
                "results": [asdict(r) for r in results], "analytics": agent.analytics()}
    finally:
        agent.close()


def run_demo():
    rows = [run_case(case) for case in CASES]
    return {
        "data": "Synthetic documents, orders, users, failures and expected labels",
        "versions": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                     "scikit_learn": sklearn.__version__},
        "configuration": {"retrieval_threshold": 0.25, "max_api_attempts_per_confirmation": 2},
        "cases": rows,
        "summary": {"cases": len(rows), "passed": sum(row["passed"] for row in rows),
                    "requests": sum(row["analytics"]["requests"] for row in rows),
                    "api_attempts": sum(row["analytics"]["api_attempts"] for row in rows),
                    "handoffs": sum(row["analytics"]["handoffs"] for row in rows)},
    }


if __name__ == "__main__":
    report = run_demo()
    print(json.dumps(report, indent=2))
    if report["summary"]["passed"] != report["summary"]["cases"]:
        raise SystemExit("Scenario verification failed")
