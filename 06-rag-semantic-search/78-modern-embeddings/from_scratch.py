"""Educational dense-vector geometry; no embedding model is trained here."""

from __future__ import annotations

import json
import platform

import numpy as np


def _matrix(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    array = raw.astype(np.float64)
    if array.ndim != 2 or 0 in array.shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite (rows, dimensions) matrix")
    return array


def normalize_rows(values) -> np.ndarray:
    """Normalize nonzero rows, scaling first to avoid norm overflow/underflow."""
    array = _matrix(values, "vectors")
    scales = np.max(np.abs(array), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("Cannot normalize zero vectors")
    scaled = array / scales
    return scaled / np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))


def pairwise_scores(queries, documents, metric: str = "cosine") -> np.ndarray:
    """Return Q-by-D scores; cosine/dot maximize, cosine_distance/euclidean minimize."""
    q = _matrix(queries, "queries")
    d = _matrix(documents, "documents")
    if q.shape[1] != d.shape[1]:
        raise ValueError("Query and document dimensions must match")
    if metric in ("cosine", "cosine_distance"):
        cosine = np.clip(normalize_rows(q) @ normalize_rows(d).T, -1.0, 1.0)
        return cosine if metric == "cosine" else 1.0 - cosine
    if metric not in ("dot", "euclidean"):
        raise ValueError("metric must be cosine, cosine_distance, dot or euclidean")
    # Direct differences avoid cancellation for nearby vectors; this is a tiny-corpus reference.
    with np.errstate(over="ignore", invalid="ignore"):
        if metric == "dot":
            scores = q @ d.T
        else:
            differences = q[:, None, :] - d[None, :, :]
            scales = np.max(np.abs(differences), axis=2)
            scaled = differences / np.where(scales == 0, 1.0, scales)[:, :, None]
            scores = scales * np.sqrt(np.sum(scaled * scaled, axis=2))
    if not np.isfinite(scores).all():
        raise ValueError("Scores exceed the finite float64 range; rescale inputs")
    return scores


def rank_scores(scores, k: int, *, largest: bool = True) -> np.ndarray:
    """Return row-wise indices with exact ties resolved by original document order."""
    array = _matrix(scores, "scores")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    if not 1 <= k <= array.shape[1]:
        raise ValueError("k must be between 1 and the number of documents")
    if not isinstance(largest, (bool, np.bool_)):
        raise ValueError("largest must be boolean")
    return np.argsort(-array if largest else array, axis=1, kind="stable")[:, :k]


def masked_mean_pool(hidden_states, mask) -> np.ndarray:
    """Pool (batch, tokens, hidden) states using a binary inclusion mask."""
    raw = np.asarray(hidden_states)
    if raw.dtype.kind not in "iuf":
        raise ValueError("hidden_states must contain real numbers")
    states = raw.astype(np.float64)
    included = np.asarray(mask)
    if states.ndim != 3 or 0 in states.shape or not np.isfinite(states).all():
        raise ValueError("hidden_states must be finite, nonempty and three-dimensional")
    if included.shape != states.shape[:2] or included.dtype.kind not in "biuf":
        raise ValueError("mask must be a binary (batch, tokens) matrix")
    if not np.isin(included, [0, 1]).all():
        raise ValueError("mask must contain only 0 and 1")
    counts = included.sum(axis=1, keepdims=True)
    if np.any(counts == 0):
        raise ValueError("Each sequence must include at least one token")
    # Divide before summing so finite large states need not overflow an intermediate sum.
    weights = included / counts
    return np.sum(states * weights[:, :, None], axis=1)


def geometry_experiment() -> dict:
    query = np.array([[1.0, 0.0]])
    documents = np.array([[2.0, 0.2], [0.9, 0.4], [-1.0, 0.0], [1.0, 1.0]])
    ids = np.array(["A", "B", "C", "D"])
    result = {}
    for label, q, d in (
        ("raw", query, documents),
        ("unit", normalize_rows(query), normalize_rows(documents)),
    ):
        result[label] = {}
        for metric in ("cosine", "dot", "euclidean"):
            scores = pairwise_scores(q, d, metric)
            order = rank_scores(scores, 4, largest=metric != "euclidean")[0]
            result[label][metric] = {"scores": scores[0].tolist(), "ranking": ids[order].tolist()}
    cosine = pairwise_scores(query, documents)
    unit_q, unit_d = normalize_rows(query), normalize_rows(documents)
    result["unit_identity_max_absolute_error"] = float(np.max(np.abs(
        pairwise_scores(unit_q, unit_d, "euclidean") ** 2 - 2 * (1 - cosine)
    )))
    result["positive_scale_cosine_max_absolute_change"] = float(np.max(np.abs(
        cosine - pairwise_scores(query, documents * 10)
    )))
    return {
        "hypothesis": "Magnitude can change raw metric rankings; unit normalization aligns them.",
        "configuration": {"query": query.tolist(), "documents": documents.tolist(),
                          "ids": ids.tolist(), "scale_control": 10, "dtype": "float64",
                          "python": platform.python_version(), "numpy": np.__version__},
        "result": result,
        "interpretation_candidate": "Direction and magnitude answer different geometric questions.",
        "review_status": "author review required",
        "limitation": "Four hand-authored synthetic vectors; no learned semantics or relevance benchmark.",
    }


if __name__ == "__main__":
    print(json.dumps(geometry_experiment(), indent=2, allow_nan=False))
