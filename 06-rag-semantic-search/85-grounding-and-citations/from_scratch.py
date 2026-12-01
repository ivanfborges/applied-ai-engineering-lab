"""Educational citation metrics over explicit annotations, plus snapshot auditing.

No function in this module infers semantic support from natural-language text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _ids(values: object, name: str, expected_type: type) -> None:
    if not isinstance(values, expected_type):
        raise ValueError(f"{name} must be a {expected_type.__name__}")
    for value in values:
        _text(value, name)


@dataclass(frozen=True)
class Source:
    source_id: str
    document_id: str
    version: str
    section: str
    text: str

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _text(value, name)

    @property
    def snapshot_sha256(self) -> str:
        """Bind the exact text and locator metadata, including its version."""
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.claim_id, "claim_id")
        _text(self.text, "text")
        _ids(self.citations, "citations", tuple)


@dataclass(frozen=True)
class Judgment:
    """AI-assisted synthetic annotations; one source must suffice for support."""

    supporting: frozenset[str] = frozenset()
    contradicting: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        _ids(self.supporting, "supporting", frozenset)
        _ids(self.contradicting, "contradicting", frozenset)
        if self.supporting & self.contradicting:
            raise ValueError("A source cannot both support and contradict one claim")


@dataclass(frozen=True)
class Reference:
    source_id: str
    snapshot_sha256: str
    start: int
    end: int
    quote: str


def _valid_span(start: int, end: int, length: int) -> bool:
    return (type(start) is int and type(end) is int
            and 0 <= start < end <= length)


def make_reference(source: Source, start: int, end: int) -> Reference:
    """Offsets use Python Unicode code points and the half-open interval [a,b)."""
    if not _valid_span(start, end, len(source.text)):
        raise ValueError("Reference must select a nonempty in-bounds character span")
    return Reference(source.source_id, source.snapshot_sha256, start, end,
                     source.text[start:end])


def audit_reference(reference: Reference, sources: Sequence[Source]) -> list[str]:
    """Check identity and exact quotation; this does not check entailment."""
    catalog = _catalog(sources)
    if reference.source_id not in catalog:
        return ["unknown_source"]
    source = catalog[reference.source_id]
    issues = []
    if reference.snapshot_sha256 != source.snapshot_sha256:
        issues.append("snapshot_mismatch")
    if not _valid_span(reference.start, reference.end, len(source.text)):
        issues.append("invalid_span")
    elif reference.quote != source.text[reference.start:reference.end]:
        issues.append("quote_mismatch")
    return issues


def _catalog(sources: Sequence[Source]) -> dict[str, Source]:
    catalog = {source.source_id: source for source in sources}
    if len(catalog) != len(sources):
        raise ValueError("Source IDs must be unique")
    return catalog


def evaluate_grounding(
    claims: Sequence[Claim],
    sources: Sequence[Source],
    judgments: Mapping[str, Judgment],
) -> dict:
    """Aggregate annotations against the supplied available context.

    Citations are deduplicated within each claim. Unknown IDs count in link
    denominators. An annotation can refer to a source absent from this context.
    Missing claim annotations raise instead of silently becoming negatives.
    """
    known = set(_catalog(sources))
    claim_ids = {claim.claim_id for claim in claims}
    if len(claim_ids) != len(claims):
        raise ValueError("Claim IDs must be unique")
    if set(judgments) != claim_ids:
        raise ValueError("Judgments must cover exactly the supplied claim IDs")

    rows = []
    for claim in claims:
        cited = set(claim.citations)
        judgment = judgments[claim.claim_id]
        support = judgment.supporting & known
        contradiction = judgment.contradicting & known
        rows.append({
            "claim_id": claim.claim_id,
            "supported_by_context": bool(support),
            "supported_by_citations": bool(support & cited),
            "supporting_context_ids": sorted(support),
            "contradicting_context_ids": sorted(contradiction),
            "unique_citations": sorted(cited),
            "supporting_citations": sorted(support & cited),
            "contradicting_citations": sorted(contradiction & cited),
            "unavailable_citations": sorted(cited - known),
            "valid_citation_count": len(cited & known),
        })

    n = len(rows)
    links = sum(len(row["unique_citations"]) for row in rows)
    supported = sum(row["supported_by_context"] for row in rows)
    complete = sum(row["supported_by_citations"] for row in rows)
    useful = sum(len(row["supporting_citations"]) for row in rows)
    valid = sum(row["valid_citation_count"] for row in rows)
    return {
        "counts": {"claims": n, "supported_claims": supported,
                   "sufficiently_cited_claims": complete, "citation_links": links,
                   "supporting_links": useful, "valid_links": valid},
        "metrics": {
            "faithfulness": supported / n if n else None,
            "citation_completeness": complete / n if n else None,
            "citation_precision": useful / links if links else None,
            "citation_validity": valid / links if links else None,
        },
        "claims": rows,
    }
