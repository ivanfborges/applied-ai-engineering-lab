"""Immutable visual fixtures; the original analytical fixture is unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from from_scratch import Claim, Judgment, Source


BASE_SOURCES = (
    Source("S1", "fictional-hr", "2026-01", "vacation",
           "Employees may carry over a maximum of five unused vacation days."),
    Source("S2", "fictional-hr", "2026-01", "probation",
           "The employee probation period is 90 days."),
    Source("S3", "fictional-hr", "2026-01", "remote",
           "Employees may work remotely two days per week."),
)
BASE_CLAIMS = (
    Claim("C1", BASE_SOURCES[0].text, ("S1",)),
    Claim("C2", BASE_SOURCES[0].text.replace("five", "fifteen"), ("S1",)),
    Claim("C3", "The probation period is 90 days."),
    Claim("C4", BASE_SOURCES[2].text, ("S3", "S2", "S9")),
)
BASE_JUDGMENTS = {
    "C1": Judgment(frozenset({"S1"})),
    "C2": Judgment(contradicting=frozenset({"S1"})),
    "C3": Judgment(frozenset({"S2"})),
    "C4": Judgment(frozenset({"S3"})),
}
EXTRA_SOURCES = (
    Source("S4", "fictional-finance", "2026-01", "reimbursement",
           "The maximum reimbursement for a meal is 40 dollars."),
    Source("S5", "fictional-finance", "2026-01", "receipts",
           "A receipt is required for reimbursement. Without a receipt, reimbursement is not allowed."),
    Source("S6", "fictional-benefits", "2026-01", "eligibility",
           "Employees become eligible for the fitness benefit only after completing probation."),
    Source("S7", "fictional-benefits", "2026-01", "enrollment",
           "The benefit enrollment deadline is March 31, 2026."),
)
EXTRA_CLAIMS = (
    Claim("C5", "Staff can transfer up to five untaken leave days to the next year.", ("S1",)),
    Claim("C6", "Employees cannot carry over any unused vacation days.", ("S1",)),
    Claim("C7", "The maximum reimbursement for a meal is 400 dollars.", ("S4",)),
    Claim("C8", "Employees may work remotely five days per week.", ("S3",)),
    Claim("C9", "The benefit enrollment deadline is March 31, 2027.", ("S7",)),
    Claim("C10", "Reimbursement is allowed without a receipt.", ("S5",)),
    Claim("C11", "Employees are eligible for the fitness benefit before completing probation.", ("S6",)),
    Claim("C12", "Employees receive a bonus for unused vacation days.", ("S1",)),
    Claim("C13", "A meal reimbursement cannot exceed forty dollars.", ("S4",)),
    Claim("C14", "A receipt is required for reimbursement.", ("S5",)),
)
EXTRA_JUDGMENTS = {
    "C5": Judgment(frozenset({"S1"})),
    "C6": Judgment(contradicting=frozenset({"S1"})),
    "C7": Judgment(contradicting=frozenset({"S4"})),
    "C8": Judgment(contradicting=frozenset({"S3"})),
    "C9": Judgment(contradicting=frozenset({"S7"})),
    "C10": Judgment(contradicting=frozenset({"S5"})),
    "C11": Judgment(contradicting=frozenset({"S6"})),
    "C12": Judgment(),
    "C13": Judgment(frozenset({"S4"})),
    "C14": Judgment(frozenset({"S5"})),
}
ALL_SOURCES = BASE_SOURCES + EXTRA_SOURCES
ALL_CLAIMS = BASE_CLAIMS + EXTRA_CLAIMS
ALL_JUDGMENTS = {**BASE_JUDGMENTS, **EXTRA_JUDGMENTS}
ASSOCIATED_SOURCE = {
    "C1": "S1", "C2": "S1", "C3": "S2", "C4": "S3", "C5": "S1",
    "C6": "S1", "C7": "S4", "C8": "S3", "C9": "S7", "C10": "S5",
    "C11": "S6", "C12": "S1", "C13": "S4", "C14": "S5",
}


@dataclass(frozen=True)
class PolicyVersion:
    source_id: str
    effective: str
    until: str | None
    authority: int
    revision: int
    scope: str
    carryover_days: int
    text: str


POLICIES = (
    PolicyVersion("S1-old", "2024-01-01", "2026-01-01", 3, 1, "all", 15,
                  "Employees may carry over a maximum of fifteen unused vacation days."),
    PolicyVersion("S1-new", "2026-01-01", None, 3, 2, "all", 5, BASE_SOURCES[0].text),
    PolicyVersion("S-advice", "2026-01-01", None, 1, 1, "all", 15,
                  "Employees may carry over a maximum of fifteen unused vacation days."),
    PolicyVersion("S-local", "2026-01-01", None, 3, 2, "branch-A", 7,
                  "Employees may carry over a maximum of seven unused vacation days."),
)
RISK_CATEGORIES = ("General description", "Employee eligibility", "Financial amount",
                   "Contractual obligation", "Regulatory deadline")
RISK_WEIGHTS = (1.0, 3.0, 8.0, 5.0, 10.0)
RISK_SUPPORT = {
    "Unsupported description": (False, True, True, True, True),
    "Unsupported deadline": (True, True, True, True, False),
    "All supported": (True, True, True, True, True),
}
PIPELINE_STAGES = (
    "User question", "Candidate retrieval", "Metadata filtering", "Reranking",
    "Context with source IDs", "Scripted answer", "Scripted atomic claims",
    "Citation ID validation", "Deterministic checks", "Annotated semantic support",
    "Accept / revise / reject / abstain", "Answer + provenance",
)
