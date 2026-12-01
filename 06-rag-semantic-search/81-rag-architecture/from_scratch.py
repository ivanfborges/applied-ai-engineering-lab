"""Educational exact cosine search on synthetic vectors; no semantic encoder."""

import numpy as np


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def cosine_scores(query, vectors) -> np.ndarray:
    """Return zero for zero-vector comparisons, an explicit search convention."""
    query = np.asarray(query, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    if query.ndim != 1 or not query.size:
        raise ValueError("query must be a nonempty one-dimensional vector")
    if vectors.ndim != 2 or vectors.shape[1] != query.size or not len(vectors):
        raise ValueError("vectors must be a nonempty matrix matching query dimensions")
    if not np.isfinite(query).all() or not np.isfinite(vectors).all():
        raise ValueError("vectors and query must be finite")
    # Rescale before computing norms to avoid overflow for large finite values.
    query = query / max(float(np.max(np.abs(query))), 1e-300)
    scales = np.max(np.abs(vectors), axis=1, keepdims=True)
    vectors = vectors / np.where(scales == 0, 1, scales)
    query_norm = np.linalg.norm(query)
    norms = np.linalg.norm(vectors, axis=1)
    normalized = vectors / np.where(norms == 0, 1, norms)[:, None]
    return normalized @ (query / query_norm) if query_norm else np.zeros(len(vectors))


def retrieve(query, vectors, k: int = 3) -> list[tuple[int, float]]:
    """Exact ranking, descending score then original row; k is capped at row count."""
    positive_integer(k, "k")
    scores = cosine_scores(query, vectors)
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(index), float(scores[index])) for index in order]


if __name__ == "__main__":
    labels = ("deployment", "training", "analytics", "similar deployment")
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.9, 0.1, 0]])
    print("Synthetic vectors; coordinates are authored, not model embeddings.")
    for index, score in retrieve([1, 0, 0], vectors):
        print(f"{labels[index]}: {score:.6f}")
