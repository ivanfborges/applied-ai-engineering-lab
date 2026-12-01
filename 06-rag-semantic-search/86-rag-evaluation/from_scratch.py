"""Educational aggregation over explicit labels; no semantic inference."""

from collections.abc import Sequence


def unique_ids(values: Sequence[str], name: str) -> set[str]:
    """Reject duplicates instead of silently inflating or dropping annotations."""
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of unique strings")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate IDs")
    return set(values)


def _binary(relevance: Sequence[int]) -> None:
    if not isinstance(relevance, (list, tuple)) or any(
        type(value) is not int or value not in (0, 1) for value in relevance
    ):
        raise ValueError("relevance must be a list or tuple of integer 0/1 labels")


def precision_at_k(relevance: Sequence[int]) -> float | None:
    """K is the length of the supplied ranked prefix."""
    _binary(relevance)
    return sum(relevance) / len(relevance) if relevance else None


def context_precision(relevance: Sequence[int]) -> float:
    """AP-style normalization by relevant items retrieved, not all gold items."""
    _binary(relevance)
    hits = 0
    total = 0.0
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def coverage(found: Sequence[str], required: Sequence[str]) -> float | None:
    """ID recall or normalized reference-claim coverage, depending on inputs."""
    found_set = unique_ids(found, "found")
    required_set = unique_ids(required, "required")
    return len(found_set & required_set) / len(required_set) if required_set else None


def claim_labels(
    claims: Sequence[str], supported: Sequence[str], contradicted: Sequence[str]
) -> list[str]:
    claim_set = unique_ids(claims, "claims")
    support_set = unique_ids(supported, "supported")
    contradiction_set = unique_ids(contradicted, "contradicted")
    if claim_set & support_set & contradiction_set:
        raise ValueError("conflicting evidence: resolve source authority before scoring")
    return [
        "supported" if claim in support_set else
        "contradicted" if claim in contradiction_set else "insufficient"
        for claim in claims
    ]


def faithfulness(labels: Sequence[str]) -> float | None:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, (list, tuple)):
        raise ValueError("labels must be a list or tuple")
    if any(label not in ("supported", "contradicted", "insufficient") for label in labels):
        raise ValueError("unknown claim-support label")
    return labels.count("supported") / len(labels) if labels else None


if __name__ == "__main__":
    print(f"Precision@5: {precision_at_k([1, 0, 1, 0, 1]):.6f}")
    print(f"Context precision: {context_precision([1, 0, 1, 0, 1]):.6f}")
    print(f"Context recall: {coverage(['a', 'b', 'c'], ['a', 'b', 'c', 'd']):.6f}")
    print(f"Faithfulness: {faithfulness(['supported'] * 3 + ['insufficient']):.6f}")
