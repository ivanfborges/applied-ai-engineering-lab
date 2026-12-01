"""Shared calculations for the visual lab; rendering consumes these results."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

import numpy as np
from scipy.stats import binom

from from_scratch import (bm25_scores, cosine_scores, positive_integer,
                          reciprocal_rank_fusion, retrieval_metrics, top_k, tokenize)
from lab_data import DEFAULT_FILTERS


STRATEGIES = ("dense", "sparse", "weighted", "rrf", "hybrid-pre", "hybrid-post")


def identifier_tokens(text: str) -> list[str]:
    return re.findall(r"\w+(?:-\w+)*", text.lower())


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("scores must be a finite vector")
    if values.size == 0:
        return values.copy()
    span = np.ptp(values)
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def bm25_components(query: str, documents: list[str], k1=1.5, b=0.75) -> dict:
    # Keep the analytical implementation as the scoring authority and verify the
    # explanation's additive decomposition against it.
    scores = bm25_scores(query, documents, k1=k1, b=b)
    counts = [Counter(tokenize(text)) for text in documents]
    lengths = np.array([sum(count.values()) for count in counts], dtype=float)
    result = {}
    for term in sorted(set(tokenize(query))):
        f = np.array([count[term] for count in counts], dtype=float)
        df = np.count_nonzero(f)
        idf = np.log1p((len(counts) - df + .5) / (df + .5))
        denominator = f + k1 * (1 - b + b * lengths / lengths.mean()) if lengths.size and lengths.mean() else np.zeros_like(f)
        result[term] = np.divide(idf * f * (k1 + 1), denominator,
                                 out=np.zeros_like(f), where=denominator > 0)
    total = np.sum(list(result.values()), axis=0) if result else np.zeros(len(documents))
    if not np.allclose(total, scores):
        raise RuntimeError("BM25 explanation differs from canonical scoring")
    return result


def term_factor(frequency, length_ratio, k1=1.5, b=.75):
    if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("invalid BM25 parameters")
    f, ratio = np.broadcast_arrays(np.asarray(frequency, float), np.asarray(length_ratio, float))
    if not np.isfinite(f).all() or not np.isfinite(ratio).all() or np.any(f < 0) or np.any(ratio <= 0):
        raise ValueError("frequency must be nonnegative and length ratio positive")
    denominator = f + k1 * (1 - b + b * ratio)
    return f * (k1 + 1) / denominator


def eligible_mask(documents: list[dict], filters: dict | None = None) -> np.ndarray:
    filters = {**DEFAULT_FILTERS, **(filters or {})}
    if filters["year_min"] > filters["year_max"]:
        raise ValueError("minimum year exceeds maximum year")
    return np.array([all(filters[key] == "all" or doc[key] == filters[key]
                         for key in ("tenant_id", "jurisdiction", "status", "document_type"))
                     and filters["year_min"] <= doc["year"] <= filters["year_max"]
                     for doc in documents], dtype=bool)


def graded_metrics(ranking: list[str], qrels: dict[str, int], eligible: set[str],
                   candidates: list[str], k: int) -> dict:
    if any(not isinstance(grade, int) or isinstance(grade, bool) or grade < 0 for grade in qrels.values()):
        raise ValueError("grades must be nonnegative integers")
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0 and doc_id in eligible}
    metrics = retrieval_metrics(ranking, relevant, eligible, k)
    if len(candidates) != len(set(candidates)) or not set(candidates) <= eligible:
        raise ValueError("candidates must be unique eligible IDs")
    gains = [2 ** qrels.get(doc_id, 0) - 1 for doc_id in ranking[:k]]
    dcg = sum(gain / np.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sorted((2 ** qrels.get(doc_id, 0) - 1 for doc_id in eligible), reverse=True)[:k]
    idcg = sum(gain / np.log2(rank + 2) for rank, gain in enumerate(ideal))
    return {**metrics, "hit_at_k": float(bool(set(ranking[:k]) & relevant)) if relevant else None,
            "ndcg_at_k": float(dcg / idcg) if idcg else None,
            "candidate_coverage": len(set(candidates) & relevant) / len(relevant) if relevant else None,
            "returned": len(ranking[:k]), "relevant_count": len(relevant)}


@dataclass(frozen=True)
class Settings:
    top_k: int = 5
    candidate_k: int = 15
    k1: float = 1.5
    b: float = .75
    alpha: float = .5
    c: float = 60


def retrieve(documents: list[dict], query: dict, dense: np.ndarray, strategy: str,
             settings: Settings = Settings(), filters: dict | None = None) -> dict:
    positive_integer(settings.top_k, "top_k")
    positive_integer(settings.candidate_k, "candidate_k")
    if strategy not in STRATEGIES or not np.isfinite(settings.alpha) or not 0 <= settings.alpha <= 1:
        raise ValueError("invalid strategy or alpha")
    if not np.isfinite(settings.c) or settings.c <= 0:
        raise ValueError("c must be positive")
    ids = [doc["document_id"] for doc in documents]
    dense = np.asarray(dense, dtype=float)
    if dense.shape != (len(ids),) or not np.isfinite(dense).all():
        raise ValueError("dense scores must align with documents")
    policy = {**DEFAULT_FILTERS, **(filters or {}), **query.get("constraints", {})}
    mask = eligible_mask(documents, policy)
    eligible = {doc_id for doc_id, yes in zip(ids, mask) if yes}
    sparse = bm25_scores(query["text"], [doc["text"] for doc in documents], k1=settings.k1, b=settings.b)
    # Normalization always uses the same eligible population, including for the
    # post-filter control. Out-of-population values may fall outside [0,1].
    normalized = []
    for values in (dense, sparse):
        subset = values[mask]
        span = np.ptp(subset) if subset.size else 0
        normalized.append((values - subset.min()) / span if span > 0 else np.zeros_like(values))
    weighted = settings.alpha * normalized[0] + (1 - settings.alpha) * normalized[1]
    pool = set(ids) if strategy == "hybrid-post" else eligible
    dense_list = top_k(ids, dense, settings.candidate_k, eligible=pool)
    sparse_list = top_k(ids, sparse, settings.candidate_k, eligible=pool, positive_only=True)
    union = {doc_id for doc_id, _ in dense_list + sparse_list}
    fused = reciprocal_rank_fusion([[doc_id for doc_id, _ in pairs] for pairs in (dense_list, sparse_list)], c=settings.c)
    if strategy == "dense":
        ranked = dense_list
    elif strategy == "sparse":
        ranked = sparse_list
    elif strategy == "weighted":
        ranked = top_k(ids, weighted, max(1, len(ids)), eligible=union)
    else:
        ranked = fused
    candidates = [doc_id for doc_id, _ in ranked if doc_id in eligible]
    returned = candidates[:settings.top_k]
    return {"ranking": returned, "candidates": candidates, "eligible": sorted(eligible),
            "dense_list": [doc_id for doc_id, _ in dense_list],
            "sparse_list": [doc_id for doc_id, _ in sparse_list],
            "fusion": [{"id": doc_id, "score": float(score)} for doc_id, score in ranked],
            "raw_dense": dense.tolist(), "raw_sparse": sparse.tolist(),
            "normalized_dense": normalized[0].tolist(), "normalized_sparse": normalized[1].tolist(),
            "weighted": weighted.tolist(), "mask": mask.tolist(),
            "metrics": graded_metrics(returned, query["qrels"], eligible, candidates, settings.top_k)}


def starvation(seed=83, trials=3000, k=5, budgets=(5, 10, 20, 40, 80), probabilities=(.05, .1, .25, .5, .8)) -> list[dict]:
    positive_integer(trials, "trials")
    positive_integer(k, "k")
    rng = np.random.default_rng(seed)
    rows = []
    for p in probabilities:
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("p must be in [0,1]")
        for budget in budgets:
            positive_integer(budget, "budget")
            if budget > 100:
                raise ValueError("rank-correlated simulation supports budgets up to 100")
            counts = rng.binomial(budget, p, size=trials)
            # Rank-dependent Bernoulli probabilities, calibrated over a fixed
            # 100-position population. Top-ranked candidates are less eligible.
            ranks = np.arange(100)
            propensity = np.clip(p + .8 * min(p, 1-p) * (2 * ranks / 99 - 1), 0, 1)
            correlated = (rng.random((trials, budget)) < propensity[:budget]).sum(axis=1)
            rows.append({"p": p, "budget": budget, "k": k, "trials": trials,
                         "expected": budget * p, "theory_success": float(binom.sf(k - 1, budget, p)),
                         "observed_mean": float(counts.mean()), "observed_success": float(np.mean(counts >= k)),
                         "mc_se": float(np.std(counts >= k, ddof=1) / np.sqrt(trials)),
                         "correlated_expected": float(propensity[:budget].sum()),
                         "correlated_mean": float(correlated.mean()),
                         "correlated_success": float(np.mean(correlated >= k))})
    return rows
