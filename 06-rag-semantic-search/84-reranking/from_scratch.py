"""Educational MMR, full-universe ranking metrics and verbatim extraction."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import re

import numpy as np


def integer(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def unit_rows(embeddings: np.ndarray) -> np.ndarray:
    values = np.asarray(embeddings, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("embeddings must be a finite matrix with at least one feature")
    # Scale before taking norms so very large finite vectors do not overflow.
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("zero-norm embeddings have undefined cosine similarity")
    scaled = values / scales
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def minmax_scores(scores: np.ndarray) -> np.ndarray:
    """Within-pool scale alignment for MMR; not probability calibration."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("scores must be a finite vector")
    if len(values) == 0 or values.max() == values.min():
        return np.zeros_like(values)
    # Avoid overflow in max-min for scores with extreme magnitudes.
    values = values / np.max(np.abs(values))
    return (values - values.min()) / np.ptp(values)


def maximal_marginal_relevance(relevance: np.ndarray, embeddings: np.ndarray,
                               k: int = 3, lambda_mult: float = 0.5) -> list[int]:
    """Seed with maximum relevance; ties keep input order, including at lambda=0.

    Use compatible relevance/similarity scales. Signed cosine is retained:
    negative similarity rewards novelty rather than being clipped to zero.
    """
    integer(k, "k")
    if not np.isfinite(lambda_mult) or not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be finite and in [0, 1]")
    relevance = np.asarray(relevance, dtype=float)
    vectors = unit_rows(embeddings)
    if relevance.ndim != 1 or len(relevance) != len(vectors) or not np.isfinite(relevance).all():
        raise ValueError("relevance must be a finite vector matching embeddings")
    if k > len(relevance):
        raise ValueError("k must not exceed candidate count")
    if k == 0:
        return []
    selected = [int(np.argmax(relevance))]
    available = np.ones(len(relevance), dtype=bool)
    available[selected] = False
    redundancy = vectors @ vectors[selected[0]]
    while len(selected) < k:
        objective = lambda_mult * relevance - (1 - lambda_mult) * redundancy
        objective[~available] = -np.inf
        chosen = int(np.argmax(objective))
        selected.append(chosen)
        available[chosen] = False
        redundancy = np.maximum(redundancy, vectors @ vectors[chosen])
    return selected


def ranking_metrics(ranking: list[str], grades: dict[str, int], k: int) -> dict:
    """Unjudged IDs are rejected; IDCG uses all qrels, never just candidates."""
    integer(k, "k", 1)
    if len(set(ranking)) != len(ranking) or any(doc_id not in grades for doc_id in ranking):
        raise ValueError("ranking must contain distinct, judged IDs")
    for grade in grades.values():
        integer(grade, "relevance grade")
        if grade > 3:
            raise ValueError("this educational contract uses grades 0 through 3")
    relevant = {doc_id for doc_id, grade in grades.items() if grade > 0}
    if not relevant:
        return {"recall": None, "rr": None, "ndcg": None}
    top = ranking[:k]
    discount = np.log2(np.arange(2, len(top) + 2))
    dcg = np.sum([(2 ** grades[doc_id] - 1) for doc_id in top] / discount)
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = np.sum((2.0 ** np.asarray(ideal) - 1) / np.log2(np.arange(2, len(ideal) + 2)))
    return {
        "recall": len(set(top) & relevant) / len(relevant),
        "rr": next((1 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant), 0.0),
        "ndcg": float(dcg / idcg),
    }


@dataclass(frozen=True)
class Span:
    doc_id: str
    start: int
    end: int
    text: str


def sentence_spans(doc_id: str, text: str) -> list[Span]:
    if not isinstance(doc_id, str) or not doc_id.strip() or not isinstance(text, str) or not text.strip():
        raise ValueError("doc_id and text must be nonempty strings")
    return [Span(doc_id, match.start(), match.end(), match.group())
            for match in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text, flags=re.DOTALL)]


STOP_WORDS = frozenset("a an and are be for from in is it of on or the to what when which with within".split())


def terms(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower())) - STOP_WORDS


def extract_sentences(doc_id: str, text: str, query: str, *, max_sentences: int = 2,
                      word_budget: int = 60) -> list[Span]:
    """Greedy lexical extraction; skip over-budget sentences without cutting them.

    Sentence punctuation is intentionally simple; abbreviations and complex
    documents need a real segmenter. Word counts are whitespace units, not tokens.
    """
    integer(max_sentences, "max_sentences")
    integer(word_budget, "word_budget")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    spans = sentence_spans(doc_id, text)
    query_terms = terms(query)
    scores = [len(query_terms & terms(span.text)) for span in spans]
    selected = []
    remaining = word_budget
    for index in sorted(range(len(spans)), key=lambda i: (-scores[i], i)):
        if len(selected) >= max_sentences:
            break
        cost = len(spans[index].text.split())
        if scores[index] > 0 and cost <= remaining:
            selected.append(spans[index])
            remaining -= cost
    return sorted(selected, key=lambda span: span.start)


def evidence_coverage(retained: list[Span], required: list[Span]) -> float | None:
    """Fraction of required source intervals wholly included, not semantic truth."""
    if not required:
        return None
    return sum(any(span.doc_id == fact.doc_id and span.start <= fact.start and span.end >= fact.end
                   for span in retained) for fact in required) / len(required)


def demo() -> None:
    relevance = np.array([1.0, 0.95, 0.8, 0.1])
    embeddings = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]])
    for weight in (0.0, 0.5, 1.0):
        print(f"synthetic lambda={weight}: {maximal_marginal_relevance(relevance, embeddings, 3, weight)}")


if __name__ == "__main__":
    demo()
