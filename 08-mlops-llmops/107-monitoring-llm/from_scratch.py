"""Aggregate supplied claim labels without inferring truth from evidence support."""

from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Literal, Sequence


Evidence = Literal["supported", "contradicted", "insufficient"]
Factuality = Literal["correct", "false", "unresolved"]


@dataclass(frozen=True)
class Claim:
    evidence: Evidence
    factuality: Factuality

    def __post_init__(self) -> None:
        if self.evidence not in ("supported", "contradicted", "insufficient"):
            raise ValueError(f"unknown evidence label: {self.evidence!r}")
        if self.factuality not in ("correct", "false", "unresolved"):
            raise ValueError(f"unknown factuality label: {self.factuality!r}")


@dataclass(frozen=True)
class Rate:
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        if self.denominator == 0:
            return None
        return self.numerator / self.denominator


@dataclass(frozen=True)
class ClaimSummary:
    claim_review_coverage: Rate
    claimless_reviews: int
    groundedness_micro: Rate
    groundedness_macro: float | None
    contradiction: Rate
    insufficient_evidence: Rate
    factual_claim_coverage: Rate
    factual_response_coverage: Rate
    hallucination_claim: Rate
    hallucination_response: Rate


def summarize_claims(reviews: Sequence[tuple[Claim, ...] | None]) -> ClaimSummary:
    """Summarize delivered replies. None is unreviewed and () is claimless."""
    evidence: Counter[Evidence] = Counter()
    facts: Counter[Factuality] = Counter()
    support_by_reply = []
    reviewed = claimless = positive = negative = 0

    for claims in reviews:
        if claims is None:
            continue
        reviewed += 1
        if not claims:
            claimless += 1
            continue
        if any(not isinstance(claim, Claim) for claim in claims):
            raise ValueError("claim reviews must contain Claim records")
        reply_evidence = Counter(claim.evidence for claim in claims)
        reply_facts = Counter(claim.factuality for claim in claims)
        evidence.update(reply_evidence)
        facts.update(reply_facts)
        support_by_reply.append(reply_evidence["supported"] / len(claims))

        # One verified false claim settles a positive. A negative needs every claim checked.
        if reply_facts["false"]:
            positive += 1
        elif not reply_facts["unresolved"]:
            negative += 1

    total = evidence.total()
    resolved = facts["correct"] + facts["false"]
    determinate = positive + negative
    return ClaimSummary(
        claim_review_coverage=Rate(reviewed, len(reviews)),
        claimless_reviews=claimless,
        groundedness_micro=Rate(evidence["supported"], total),
        groundedness_macro=mean(support_by_reply) if support_by_reply else None,
        contradiction=Rate(evidence["contradicted"], total),
        insufficient_evidence=Rate(evidence["insufficient"], total),
        factual_claim_coverage=Rate(resolved, total),
        factual_response_coverage=Rate(determinate, reviewed - claimless),
        hallucination_claim=Rate(facts["false"], resolved),
        hallucination_response=Rate(positive, determinate),
    )


if __name__ == "__main__":
    reviews = [
        (Claim("supported", "false"), Claim("insufficient", "correct")),
        (Claim("contradicted", "unresolved"),),
        (),
        None,
    ]
    print("Synthetic claim reviews")
    print(summarize_claims(reviews))
