"""Educational IVF-Flat: Lloyd partitions, exact candidate scoring and shortfalls."""

import json

import numpy as np


def positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def matrix(values, name):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return result


def squared_l2(queries, vectors):
    """Return squared L2 distances, rejecting results outside finite float64."""
    queries, vectors = matrix(queries, "queries"), matrix(vectors, "vectors")
    if queries.shape[1] != vectors.shape[1]:
        raise ValueError("query and vector dimensions must agree")
    # Direct differences avoid cancellation for nearby vectors with large offsets.
    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.stack([np.sum((vectors - query) ** 2, axis=1) for query in queries])
    if not np.isfinite(distances).all():
        raise ValueError("squared L2 distances exceed finite float64 range")
    return distances


def exact_search(vectors, queries, k):
    distances = squared_l2(queries, vectors)
    k = positive_int(k, "k")
    if k > distances.shape[1]:
        raise ValueError("k cannot exceed the corpus size")
    ids = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(distances, ids, axis=1), ids


def recall_at_k(expected, predicted):
    """Mean set overlap; -1 is missing, never a neighbor or a denominator change."""
    expected, predicted = np.asarray(expected), np.asarray(predicted)
    if expected.ndim != 2 or min(expected.shape) == 0 or predicted.shape != expected.shape:
        raise ValueError("expected and predicted must have the same nonempty (queries, k) shape")
    for name, ids, minimum in (("expected", expected, 0), ("predicted", predicted, -1)):
        if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < minimum):
            raise ValueError(f"{name} contains invalid neighbor IDs")
        if any(len(set(row[row >= 0])) != np.sum(row >= 0) for row in ids):
            raise ValueError(f"{name} contains duplicate neighbor IDs")
    return float(np.mean([len(set(e) & set(p[p >= 0])) / len(e)
                          for e, p in zip(expected, predicted)]))


def pareto_mask(recalls, latencies):
    """Non-dominated points for maximizing recall and minimizing latency only."""
    recalls, latencies = np.asarray(recalls, dtype=float), np.asarray(latencies, dtype=float)
    if (recalls.ndim != 1 or recalls.size == 0 or latencies.shape != recalls.shape
            or not np.isfinite(recalls).all() or not np.isfinite(latencies).all()
            or np.any((recalls < 0) | (recalls > 1)) or np.any(latencies <= 0)):
        raise ValueError("recalls must be in [0, 1] and latencies positive, finite and shape-aligned")
    return np.array([not np.any((recalls >= r) & (latencies <= t)
                               & ((recalls > r) | (latencies < t)))
                     for r, t in zip(recalls, latencies)])


def synthetic_data(n=20_000, nq=200, dimension=64, seed=42):
    n, nq, dimension = (positive_int(v, name) for v, name in
                         ((n, "n"), (nq, "nq"), (dimension, "dimension")))
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(32, dimension))

    def sample(size):
        return np.ascontiguousarray(centers[rng.integers(0, 32, size)]
                                    + rng.normal(0, 0.6, (size, dimension)), dtype=np.float32)

    return sample(n), sample(nq)


class SimpleIVF:
    """Static squared-L2 index; no compression, updates or production optimizations."""

    def __init__(self, nlist=16, iterations=25, seed=42):
        self.nlist = positive_int(nlist, "nlist")
        self.iterations = positive_int(iterations, "iterations")
        self.seed = seed
        self.vectors = None

    def fit(self, vectors):
        vectors = matrix(vectors, "vectors").copy()
        if self.nlist > len(vectors):
            raise ValueError("nlist cannot exceed corpus size")
        rng = np.random.default_rng(self.seed)
        centroids = vectors[rng.choice(len(vectors), self.nlist, replace=False)].copy()
        for _ in range(self.iterations):
            labels = np.argmin(squared_l2(centroids, vectors), axis=0)
            updated = centroids.copy()
            for cluster in range(self.nlist):
                members = vectors[labels == cluster]
                if len(members):
                    updated[cluster] = members.mean(axis=0)
            if np.array_equal(updated, centroids):
                break
            centroids = updated
        # Assign after the final centroid update so lists and centroids agree.
        labels = np.argmin(squared_l2(centroids, vectors), axis=0)
        self.vectors, self.centroids = vectors, centroids
        self.lists = [np.flatnonzero(labels == cluster) for cluster in range(self.nlist)]
        return self

    def search(self, queries, k=10, nprobe=1):
        if self.vectors is None:
            raise ValueError("fit the index before searching")
        queries = matrix(queries, "queries")
        k, nprobe = positive_int(k, "k"), positive_int(nprobe, "nprobe")
        if k > len(self.vectors) or nprobe > self.nlist:
            raise ValueError("k must not exceed corpus size; nprobe must not exceed nlist")
        coarse = squared_l2(queries, self.centroids)
        distances = np.full((len(queries), k), np.inf)
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        counts = np.zeros(len(queries), dtype=np.int64)
        for row, query in enumerate(queries):
            probes = np.argsort(coarse[row], kind="stable")[:nprobe]
            candidates = np.concatenate([self.lists[cluster] for cluster in probes])
            counts[row] = len(candidates)
            if len(candidates):
                scores = squared_l2(query[None, :], self.vectors[candidates])[0]
                order = np.lexsort((candidates, scores))[:k]
                distances[row, :len(order)] = scores[order]
                ids[row, :len(order)] = candidates[order]
        return distances, ids, counts


def main():
    vectors, queries = synthetic_data(n=2048, nq=40, dimension=16)
    _, truth = exact_search(vectors, queries, 10)
    index = SimpleIVF(nlist=16).fit(vectors)
    results = []
    for nprobe in (1, 2, 4, 8, 16):
        _, ids, counts = index.search(queries, 10, nprobe)
        results.append({"nprobe": nprobe, "recall_at_10": recall_at_k(truth, ids),
                        "mean_candidates": float(counts.mean())})
    print(json.dumps({"data": "synthetic Gaussian mixture; seed=42; n=2048; nq=40; d=16",
                      "hypothesis": "More lists recover more exact neighbors; all lists recover exact top-k.",
                      "configuration": {"nlist": 16, "iterations": 25, "metric": "squared L2"},
                      "results": results,
                      "interpretation_candidate": "Review partition coverage and candidate workload together.",
                      "review_status": "author review required",
                      "limitation": "Educational float64 IVF, one seed; no latency or production claim."}, indent=2))


if __name__ == "__main__":
    main()
