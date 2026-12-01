"""Educational exact search and IVF routing; centroid fitting uses sklearn KMeans."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def matrix(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or min(array.shape) == 0 or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty real numeric matrix")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def normalize_rows(values) -> np.ndarray:
    array = matrix(values, "vectors")
    scale = np.max(np.abs(array), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("zero vectors have no cosine direction")
    scaled = array / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def squared_l2(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    # Explicit differences avoid cancellation from ||q||^2 + ||x||^2 - 2 q.x.
    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.sum((queries[:, None, :] - vectors[None, :, :]) ** 2, axis=2)
    if not np.isfinite(distances).all():
        raise ValueError("squared distances exceed finite float64 range")
    return distances


def ranked_candidates(queries, vectors, candidate_ids, k):
    distances = np.full((len(queries), k), np.inf)
    ids = np.full((len(queries), k), -1, dtype=np.int64)
    if len(candidate_ids):
        scores = squared_l2(queries, vectors[candidate_ids])
        for row, values in enumerate(scores):
            order = np.lexsort((candidate_ids, values))[:k]
            distances[row, :len(order)] = values[order]
            ids[row, :len(order)] = candidate_ids[order]
    return distances, ids


def exact_l2(vectors, queries, k: int, eligible=None):
    """Return squared L2 distances and original row IDs, padded with inf and -1.

    Ties use ascending row ID. Eligibility is a teaching mask, not authorization.
    """
    vectors, queries = matrix(vectors, "vectors"), matrix(queries, "queries")
    k = positive_integer(k, "k")
    if queries.shape[1] != vectors.shape[1]:
        raise ValueError("query and vector dimensions must match")
    if eligible is None:
        eligible = np.ones(len(vectors), dtype=bool)
    eligible = np.asarray(eligible)
    if eligible.dtype.kind != "b" or eligible.shape != (len(vectors),):
        raise ValueError("eligible must be a boolean mask with one entry per vector")
    return ranked_candidates(queries, vectors, np.flatnonzero(eligible), k)


def neighbor_recall(expected, retrieved) -> float:
    """Mean set overlap / valid exact count per query; -1 is never a neighbor.

    Empty exact populations are undefined and rejected. Duplicate valid IDs are
    rejected; missing retrieved slots remain misses, including shortfalls.
    """
    expected, retrieved = np.asarray(expected), np.asarray(retrieved)
    if expected.ndim != 2 or expected.shape != retrieved.shape or min(expected.shape) == 0:
        raise ValueError("ID matrices must have the same nonempty 2D shape")
    for values in (expected, retrieved):
        if values.dtype.kind not in "iu" or np.any(values < -1):
            raise ValueError("IDs must be integers >= -1")
        for row in values:
            valid = row[row >= 0]
            if len(np.unique(valid)) != len(valid):
                raise ValueError("duplicate valid IDs are not allowed")
    recalls = []
    for truth, result in zip(expected, retrieved):
        truth, result = set(truth[truth >= 0]), set(result[result >= 0])
        if not truth:
            raise ValueError("recall is undefined for an empty exact population")
        recalls.append(len(truth & result) / len(truth))
    return float(np.mean(recalls))


class SimpleIVF:
    """Static L2-only teaching index with copied vectors and inspectable lists.

    No persistence, CRUD, concurrency, tenant enforcement or compressed storage.
    """

    def __init__(self, nlist: int = 8, seed: int = 79):
        self.nlist = positive_integer(nlist, "nlist")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        self.seed = int(seed)

    def fit(self, vectors):
        vectors = matrix(vectors, "vectors")
        if self.nlist > len(np.unique(vectors, axis=0)):
            raise ValueError("nlist cannot exceed the number of distinct vectors")
        model = KMeans(n_clusters=self.nlist, random_state=self.seed, n_init=1, max_iter=100)
        labels = model.fit_predict(vectors)
        self.vectors = vectors
        self.centroids = model.cluster_centers_.copy()
        self.lists = [np.flatnonzero(labels == cluster) for cluster in range(self.nlist)]
        return self

    def search(self, queries, k: int = 10, nprobe: int = 1):
        """Return squared distances, global row IDs and scanned vector counts."""
        if not hasattr(self, "vectors"):
            raise ValueError("fit the index before search")
        k, nprobe = positive_integer(k, "k"), positive_integer(nprobe, "nprobe")
        if nprobe > self.nlist:
            raise ValueError("nprobe cannot exceed nlist")
        queries = matrix(queries, "queries")
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("query and vector dimensions must match")
        centroid_distances = squared_l2(queries, self.centroids)
        distances = np.full((len(queries), k), np.inf)
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        counts = np.zeros(len(queries), dtype=np.int64)
        for row in range(len(queries)):
            probes = np.argsort(centroid_distances[row], kind="stable")[:nprobe]
            candidates = np.concatenate([self.lists[cluster] for cluster in probes])
            counts[row] = len(candidates)
            distances[row:row + 1], ids[row:row + 1] = ranked_candidates(
                queries[row:row + 1], self.vectors, candidates, k
            )
        return distances, ids, counts


def filtering_control() -> dict:
    """Construct a result shortfall even with exact global search."""
    vectors = np.column_stack((np.arange(6), np.zeros(6)))
    queries = [[0.0, 0.0]]
    eligible = np.array([False, False, False, False, True, True])
    _, truth = exact_l2(vectors, queries, 2, eligible)
    _, global_ids = exact_l2(vectors, queries, 3)
    kept = global_ids[0][eligible[global_ids[0]]][:2]
    postfiltered = np.full((1, 2), -1, dtype=np.int64)
    postfiltered[0, :len(kept)] = kept
    return {"eligible_exact_ids": truth.tolist(), "global_top3_ids": global_ids.tolist(),
            "postfiltered_ids": postfiltered.tolist(),
            "eligible_neighbor_recall": neighbor_recall(truth, postfiltered)}


if __name__ == "__main__":
    import json
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(79)
    vectors, queries = rng.normal(size=(512, 16)), rng.normal(size=(12, 16))
    with threadpool_limits(limits=1):
        index = SimpleIVF().fit(vectors)
        truth_distances, truth = exact_l2(vectors, queries, 5)
        distances, ids, counts = index.search(queries, 5, nprobe=8)
    np.testing.assert_array_equal(ids, truth)
    np.testing.assert_allclose(distances, truth_distances)
    print(json.dumps({"synthetic": True, "seed": 79, "n": 512, "d": 16,
                      "queries": 12, "k": 5, "nlist": 8, "nprobe": 8,
                      "full_probe_recall": neighbor_recall(truth, ids),
                      "scanned_per_query": counts.tolist(),
                      "filtering_control": filtering_control()}, indent=2))
