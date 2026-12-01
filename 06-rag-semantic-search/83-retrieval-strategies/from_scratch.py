"""Educational exhaustive BM25, cosine search, rank fusion and ID-based metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
import re

import numpy as np


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_ids(ids: list[str]) -> None:
    if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids):
        raise ValueError("document IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document IDs")


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode words; hyphenated identifiers split into components."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return re.findall(r"\w+", text.lower())


def bm25_scores(query: str, documents: list[str], *, k1: float = 1.5,
                b: float = 0.75) -> np.ndarray:
    """Positive log1p IDF; distinct query terms; full-corpus statistics."""
    if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("k1 must be finite and positive; b must be in [0, 1]")
    query_terms = set(tokenize(query))
    counts = [Counter(tokenize(document)) for document in documents]
    scores = np.zeros(len(counts), dtype=np.float64)
    lengths = np.array([sum(count.values()) for count in counts], dtype=float)
    if not counts or lengths.mean() == 0:
        return scores
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    for term in sorted(query_terms):
        frequencies = np.array([count[term] for count in counts], dtype=float)
        df = np.count_nonzero(frequencies)
        idf = np.log1p((len(counts) - df + 0.5) / (df + 0.5))
        # Empty documents with b=1 have a zero denominator and contribute zero.
        factor = np.divide(frequencies * (k1 + 1), frequencies + norm,
                           out=np.zeros_like(frequencies), where=frequencies + norm > 0)
        scores += idf * factor
    return scores


def cosine_scores(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    documents = np.asarray(documents, dtype=np.float64)
    if (query.ndim != 1 or documents.ndim != 2 or query.size == 0
            or documents.shape[1] != query.size):
        raise ValueError("expected query [dimension] and documents [count, dimension]")
    if not np.isfinite(query).all() or not np.isfinite(documents).all():
        raise ValueError("embeddings must be finite")
    query_norm = np.linalg.norm(query)
    norms = np.linalg.norm(documents, axis=1)
    if not np.isfinite(query_norm) or not np.isfinite(norms).all():
        raise ValueError("embedding norms overflow")
    if query_norm == 0 or np.any(norms == 0):
        raise ValueError("cosine is undefined for zero vectors")
    return (documents / norms[:, None]) @ (query / query_norm)


def top_k(ids: list[str], scores: np.ndarray, k: int, *,
          eligible: set[str] | None = None,
          positive_only: bool = False) -> list[tuple[str, float]]:
    """Filter before sorting; score descending then document ID ascending."""
    positive_integer(k, "k")
    validate_ids(ids)
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError("one finite score is required per document ID")
    if eligible is not None and not eligible <= set(ids):
        raise ValueError("eligible IDs must belong to the corpus")
    pairs = [(doc_id, float(value)) for doc_id, value in zip(ids, values)
             if (eligible is None or doc_id in eligible) and (not positive_only or value > 0)]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:k]


def reciprocal_rank_fusion(rankings: list[list[str]], *,
                           c: float = 60) -> list[tuple[str, float]]:
    """One-based ranks; absence contributes zero; reject duplicates within a list."""
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be finite and positive")
    scores = defaultdict(float)
    for ranking in rankings:
        validate_ids(ranking)
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (c + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def retrieval_metrics(ranking: list[str], relevant: set[str], universe: set[str],
                      k: int) -> dict[str, float | None]:
    """Fixed-k precision; eligible-corpus recall; RR truncated at k.

    No-positive queries have undefined recall and RR, represented by None.
    They are retained in reports and excluded from answerable-query means.
    """
    positive_integer(k, "k")
    validate_ids(ranking)
    validate_ids(list(universe))
    validate_ids(list(relevant))
    if not set(ranking) <= universe or not relevant <= universe:
        raise ValueError("ranked and relevant IDs must belong to the eligible universe")
    retrieved = ranking[:k]
    hits = sum(doc_id in relevant for doc_id in retrieved)
    first = next((rank for rank, doc_id in enumerate(retrieved, 1) if doc_id in relevant), None)
    return {"precision_at_k": hits / k,
            "recall_at_k": hits / len(relevant) if relevant else None,
            "rr_at_k": (1 / first if first else 0.0) if relevant else None}
