"""Educational cosine, half-life and composite scoring for eligible memories."""

import numpy as np


def cosine_scores(query, vectors):
    """Return signed cosine scores; reject zero, malformed and nonfinite vectors."""
    q = np.asarray(query, dtype=float)
    x = np.asarray(vectors, dtype=float)
    if q.ndim != 1 or q.size == 0 or x.ndim != 2 or x.shape[1] != q.size:
        raise ValueError("query must be (d,) and vectors must be (n, d), with d > 0")
    if not np.isfinite(q).all() or not np.isfinite(x).all():
        raise ValueError("vectors must be finite")
    q_scale = np.max(np.abs(q))
    x_scale = np.max(np.abs(x), axis=1)
    if q_scale == 0 or np.any(x_scale == 0):
        raise ValueError("cosine requires nonzero vectors")
    # Scale before taking norms so large finite coordinates do not overflow.
    q = q / q_scale
    x = x / x_scale[:, None]
    q /= np.linalg.norm(q)
    x /= np.linalg.norm(x, axis=1)[:, None]
    return np.clip(x @ q, -1.0, 1.0)


def recency_scores(ages_days, half_life=30.0):
    ages = np.asarray(ages_days, dtype=float)
    if ages.ndim != 1 or not np.isfinite(ages).all() or np.any(ages < 0):
        raise ValueError("ages must be a finite nonnegative vector")
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life must be finite and positive")
    with np.errstate(over="ignore", under="ignore"):
        return np.exp2(-ages / half_life)


def composite_scores(relevance, recency, importance, confidence,
                     weights=(0.6, 0.2, 0.1, 0.1)):
    """Combine [0, 1] signals; this heuristic is not a truth probability."""
    columns = [np.asarray(s, dtype=float) for s in
               (relevance, recency, importance, confidence)]
    if any(c.ndim != 1 for c in columns) or len({c.shape for c in columns}) != 1:
        raise ValueError("signals must be equally sized one-dimensional vectors")
    signals = np.column_stack(columns)
    w = np.asarray(weights, dtype=float)
    if (w.shape != (4,) or not np.isfinite(w).all() or np.any(w < 0)
            or not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("four finite nonnegative weights must sum to one")
    if not np.isfinite(signals).all() or np.any((signals < 0) | (signals > 1)):
        raise ValueError("all signals must be finite and in [0, 1]")
    return signals @ w


def main():
    relevance = cosine_scores([1, 0], [[1, 0], [0.8, 0.6], [0, 1]])
    recency = recency_scores([30, 0, 0])
    print("Synthetic vectors; already-authorized candidates; no retrieval benchmark.")
    print("relevance:", relevance.tolist())
    print("recency:", recency.tolist())
    print("composite:", composite_scores(relevance, recency,
                                         [0.5] * 3, [1.0] * 3).tolist())


if __name__ == "__main__":
    main()
