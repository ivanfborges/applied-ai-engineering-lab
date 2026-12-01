"""Deterministic educational geometry, recorded search steps and retrieval controls."""

from __future__ import annotations

import heapq
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import (exact_l2, matrix, neighbor_recall, normalize_rows,
                          positive_integer, ranked_candidates, squared_l2)


COLORS = {"unvisited": "#94a3b8", "evaluated": "#0072B2", "query": "#E69F00",
          "result": "#009E73", "structure": "#8856a7", "rejected": "#D55E00"}
DOMAINS = ["AI", "Environmental law", "Finance", "Healthcare", "Software"]


def metric_trace(steps=8):
    """Angle, magnitude and a continuous radial path to unit normalization."""
    steps = positive_integer(steps, "steps")
    if steps < 2:
        raise ValueError("steps must be at least two")
    states = []
    for phase in ("angle", "magnitude", "normalization"):
        for progress in np.linspace(0., 1., steps):
            angle = np.pi * progress if phase == "angle" else np.pi / 3
            magnitude = 1.4 if phase == "angle" else .5 + 1.5 * progress if phase == "magnitude" else 2 - progress
            vector = magnitude * np.array([np.cos(angle), np.sin(angle)])
            states.append({"phase":phase, "progress":float(progress), "angle":float(angle),
                           "magnitude":float(magnitude), "vector":vector,
                           "cosine":float(np.cos(angle)), "dot":float(vector[0]),
                           "distance":float(np.linalg.norm(np.array([1., 0.]) - vector))})
    return states


def semantic_space(n=100, seed=79):
    """Hand-named Gaussian groups: geometry only, no learned semantic embeddings."""
    n = positive_integer(n, "n")
    centers = np.array([[-3, -1, 1], [2, 2, 0], [-1, 3, 2], [2, -2, 2], [0, 0, -2.]])
    labels = np.arange(n) % len(centers)
    rng = np.random.default_rng(seed)
    return centers[labels] + rng.normal(0, 1.05, (n, 3)), labels, centers


def metric_ranking(vectors, query, k=5, metric="euclidean", normalize=False):
    vectors, query = matrix(vectors, "vectors"), matrix([query], "query")
    k = positive_integer(k, "k")
    if vectors.shape[1] != query.shape[1]:
        raise ValueError("query and vector dimensions must match")
    if normalize:
        vectors, query = normalize_rows(vectors), normalize_rows(query)
    if metric == "cosine":
        values = normalize_rows(vectors) @ normalize_rows(query)[0]
        costs = -values
    elif metric == "dot":
        values = vectors @ query[0]
        costs = -values
    elif metric == "euclidean":
        values = np.sqrt(squared_l2(query, vectors)[0])
        costs = values
    else:
        raise ValueError("metric must be cosine, dot or euclidean")
    if not np.isfinite(values).all():
        raise ValueError("metric values must be finite")
    ids = np.lexsort((np.arange(len(vectors)), costs))[:k]
    return ids, values[ids]


def exact_trace(vectors, query, k=3):
    vectors, query = matrix(vectors, "vectors"), matrix([query], "query")
    k = positive_integer(k, "k")
    values = squared_l2(query, vectors)[0]
    frames = []
    for stop in range(len(vectors) + 1):
        visited = np.arange(stop)
        ids = visited[np.lexsort((visited, values[:stop]))[:k]]
        frames.append({"evaluated": visited.tolist(), "ids": ids.tolist(),
                       "current": stop - 1, "calculations": stop,
                       "remaining": len(vectors) - stop,
                       "best_distance": float(np.sqrt(values[ids[0]])) if len(ids) else None})
    return frames


def graph_layers(vectors, neighbors=3):
    """Nested kNN layers plus a coordinate-order chain; not HNSW construction.

    Symmetrization can exceed the requested local neighbor count. There is no
    efConstruction simulation: actual FAISS benchmarks cover real construction.
    """
    vectors = matrix(vectors, "vectors")
    neighbors = positive_integer(neighbors, "neighbors")
    layers = []
    for stride in (1, 3, 9):
        ids = np.arange(0, len(vectors), stride)
        distances = squared_l2(vectors[ids], vectors[ids])
        graph = {int(i): set() for i in ids}
        for row, item in enumerate(ids):
            order = np.lexsort((ids, distances[row]))
            for candidate in ids[order][ids[order] != item][:neighbors]:
                graph[int(item)].add(int(candidate))
                graph[int(candidate)].add(int(item))
        chain = ids[np.argsort(vectors[ids, 0], kind="stable")]
        for first, second in zip(chain[:-1], chain[1:]):
            graph[int(first)].add(int(second))
            graph[int(second)].add(int(first))
        layers.append({item: sorted(edges) for item, edges in graph.items()})
    return layers


def graph_trace(vectors, query, k=3, ef=6, neighbors=3):
    """Greedy upper descent and bounded best-first base search, HNSW-inspired."""
    vectors, query = matrix(vectors, "vectors"), matrix([query], "query")
    k, ef = positive_integer(k, "k"), positive_integer(ef, "ef")
    if ef < k:
        raise ValueError("ef must be at least k")
    layers, cache, frames, traversed = graph_layers(vectors, neighbors), {}, [], []

    def distance(item):
        if item not in cache:
            cache[item] = float(squared_l2(query, vectors[item:item + 1])[0, 0])
        return cache[item]

    def record(layer, current, candidates, rejected=()):
        ranked = sorted(cache, key=lambda i: (cache[i], i))[:k]
        frames.append({"layer": layer, "current": int(current), "evaluated": list(cache),
                       "candidates": sorted(candidates), "rejected": list(rejected),
                       "ids": ranked, "calculations": len(cache),
                       "edges": [[a, b] for edge_layer, a, b in traversed if edge_layer == layer]})

    entry = min(layers[-1])
    distance(entry)
    for layer in (2, 1):
        while True:
            previous = entry
            for candidate in layers[layer][entry]:
                distance(candidate)
                traversed.append((layer, previous, candidate))
                record(layer, previous, [entry, candidate])
                if (distance(candidate), candidate) < (distance(entry), entry):
                    entry = candidate
            if previous == entry:
                break
        record(layer, entry, [entry])
    pending, best, discovered = [(distance(entry), entry)], [(-distance(entry), -entry)], {entry}
    while pending:
        cost, current = heapq.heappop(pending)
        if len(best) >= ef and (cost, current) > (-best[0][0], -best[0][1]):
            break
        for candidate in layers[0][current]:
            if candidate in discovered:
                continue
            discovered.add(candidate)
            value = distance(candidate)
            traversed.append((0, current, candidate))
            rejected = []
            if len(best) < ef or (value, candidate) < (-best[0][0], -best[0][1]):
                heapq.heappush(pending, (value, candidate))
                heapq.heappush(best, (-value, -candidate))
                if len(best) > ef:
                    rejected.append(-heapq.heappop(best)[1])
            else:
                rejected.append(candidate)
            record(0, current, [-item for _, item in best], rejected)
    result = sorted((-item for _, item in best), key=lambda i: (cache[i], i))[:k]
    record(0, entry, result)
    frames[-1]["ids"] = result
    return {"layers": layers, "frames": frames, "ids": result,
            "calculations": len(cache), "ef": ef}


def lloyd_trace(vectors, nlist=4, seed=79, iterations=12):
    """Record actual Lloyd assignments/updates; routing later uses these centroids."""
    vectors = matrix(vectors, "vectors")
    nlist, iterations = positive_integer(nlist, "nlist"), positive_integer(iterations, "iterations")
    if nlist > len(np.unique(vectors, axis=0)):
        raise ValueError("nlist exceeds distinct vectors")
    centers = vectors[np.random.default_rng(seed).choice(len(vectors), nlist, replace=False)].copy()
    frames = []
    for step in range(iterations):
        labels = np.argmin(squared_l2(vectors, centers), axis=1)
        frames.append({"centers": centers.copy(), "labels": labels.copy(), "step": step,
                       "stage": "assign vectors to current centroids"})
        updated = np.array([vectors[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                            for i in range(nlist)])
        frames.append({"centers": updated.copy(), "labels": labels.copy(), "step": step,
                       "stage": "update centroids; empty clusters retain their center"})
        if np.allclose(centers, updated, rtol=0, atol=1e-12):
            centers = updated
            break
        centers = updated
    labels = np.argmin(squared_l2(vectors, centers), axis=1)
    return {"vectors": vectors, "centers": centers, "labels": labels, "frames": frames}


def ivf_probe(model, query, k=5, nprobe=1):
    nprobe = positive_integer(nprobe, "nprobe")
    if nprobe > len(model["centers"]):
        raise ValueError("nprobe exceeds nlist")
    query = matrix([query], "query")
    costs = squared_l2(query, model["centers"])[0]
    selected = np.argsort(costs, kind="stable")[:nprobe]
    candidates = np.flatnonzero(np.isin(model["labels"], selected))
    distances, ids = ranked_candidates(query, model["vectors"], candidates, positive_integer(k, "k"))
    _, truth = exact_l2(model["vectors"], query, k)
    return {"selected": selected, "candidates": candidates, "ids": ids[0],
            "distances": distances[0], "recall": neighbor_recall(truth, ids),
            "centroid_calculations": len(costs), "vector_calculations": len(candidates)}


def boundary_fixture():
    # Query picks centroid 0, but the nearest vector (ID 2) belongs to list 1.
    return {"vectors": np.array([[-2., 0], [-.5, 0], [.1, 0], [2., 0]]),
            "centers": np.array([[-1., 0], [1., 0]]), "labels": np.array([0, 0, 1, 1])}, [-.1, 0]


def fit_pq(training, subvectors=2, codewords=8, seed=79):
    training = matrix(training, "training")
    subvectors, codewords = positive_integer(subvectors, "subvectors"), positive_integer(codewords, "codewords")
    if training.shape[1] % subvectors or codewords > len(training) or codewords > 65536:
        raise ValueError("dimension must divide into subvectors; codewords <= min(training count, 65536)")
    width = training.shape[1] // subvectors
    books = []
    for part in range(subvectors):
        block = training[:, part * width:(part + 1) * width]
        if len(np.unique(block, axis=0)) < codewords:
            raise ValueError("insufficient distinct training subvectors")
        books.append(KMeans(codewords, n_init=1, max_iter=50, random_state=seed + part).fit(block).cluster_centers_)
    return np.array(books)


def pq_encode(vectors, books):
    vectors = matrix(vectors, "vectors")
    books = np.asarray(books, dtype=float)
    if books.ndim != 3 or not np.isfinite(books).all() or min(books.shape) < 1:
        raise ValueError("codebooks must be a nonempty finite 3D array")
    m, _, width = books.shape
    if vectors.shape[1] != m * width:
        raise ValueError("vector and codebook dimensions differ")
    return np.column_stack([np.argmin(squared_l2(vectors[:, i * width:(i + 1) * width], books[i]), axis=1)
                            for i in range(m)]).astype(np.uint16)


def pq_decode(codes, books):
    codes, books = np.asarray(codes), np.asarray(books)
    if books.ndim != 3 or min(books.shape) < 1 or not np.isfinite(books).all():
        raise ValueError("invalid codebooks")
    if codes.ndim != 2 or codes.shape[1] != len(books) or codes.dtype.kind not in "iu":
        raise ValueError("codes must be an integer matrix, one column per subvector")
    if np.any(codes < 0) or np.any(codes >= books.shape[1]):
        raise ValueError("invalid codeword ID")
    return np.concatenate([books[i, codes[:, i]] for i in range(len(books))], axis=1)


def adc_distances(query, codes, books):
    query = matrix([query], "query")
    reconstructed = pq_decode(codes, books)
    if query.shape[1] != reconstructed.shape[1]:
        raise ValueError("query dimensions differ")
    width = books.shape[2]
    tables = [squared_l2(query[:, i * width:(i + 1) * width], books[i])[0] for i in range(len(books))]
    return np.sum([table[codes[:, i]] for i, table in enumerate(tables)], axis=0), tables


def storage_bytes(n, dimension, precision="float32", replicas=1, subvectors=8,
                  codewords=256, graph_bytes_per_vector=0, metadata_bytes_per_vector=0):
    n, dimension, replicas = (positive_integer(v, name) for v, name in
                               ((n, "n"), (dimension, "dimension"), (replicas, "replicas")))
    if precision not in ("float32", "float16", "int8", "pq"):
        raise ValueError("unknown precision")
    for value in (graph_bytes_per_vector, metadata_bytes_per_vector):
        if not np.isfinite(value) or value < 0:
            raise ValueError("overhead assumptions must be finite and nonnegative")
    books = 0
    if precision == "pq":
        subvectors, codewords = positive_integer(subvectors, "subvectors"), positive_integer(codewords, "codewords")
        if dimension % subvectors or codewords < 2:
            raise ValueError("PQ requires dimension divisible by subvectors and >=2 codewords")
        bits = int(np.ceil(np.log2(codewords)))
        payload = n * int(np.ceil(subvectors * bits / 8))
        books = codewords * dimension * 4
    else:
        payload = n * dimension * {"float32": 4, "float16": 2, "int8": 1}[precision]
    overhead = n * (graph_bytes_per_vector + metadata_bytes_per_vector)
    return {"payload": payload, "codebooks": books, "overhead_assumption": overhead,
            "replicated_total": replicas * (payload + books + overhead)}


def filtered_search(vectors, query, metadata, tenant="A", category="all", version=2,
                    access=1, k=5, budget=10):
    """Synthetic eligibility model; never a replacement for application policies."""
    vectors = matrix(vectors, "vectors")
    if len(metadata) != len(vectors):
        raise ValueError("metadata must align with vectors")
    budget, k = positive_integer(budget, "budget"), positive_integer(k, "k")
    eligible = np.array([r["tenant"] == tenant and (category == "all" or r["category"] == category)
                         and r["version"] == version and r["access"] <= access for r in metadata])
    _, truth = exact_l2(vectors, [query], k, eligible)
    _, global_ids = exact_l2(vectors, [query], budget)
    global_ids = global_ids[0][global_ids[0] >= 0]
    kept = global_ids[eligible[global_ids]][:k]
    post = np.full((1, k), -1, dtype=int)
    post[0, :len(kept)] = kept
    return {"eligible": eligible, "truth": truth[0], "global": global_ids, "post": post[0],
            "recall": neighbor_recall(truth, post) if np.any(truth >= 0) else None}


def rrf(rankings, constant=60.):
    if not np.isfinite(constant) or constant <= 0:
        raise ValueError("RRF constant must be finite and positive")
    contributions = {}
    for column, ranking in enumerate(rankings):
        if len(set(ranking)) != len(ranking):
            raise ValueError("rankings must contain unique IDs")
        for rank, item in enumerate(ranking, 1):
            contributions.setdefault(item, [0.] * len(rankings))[column] = 1 / (constant + rank)
    order = sorted(contributions, key=lambda item: (-sum(contributions[item]), item))
    return order, contributions


def hybrid_fixture():
    documents = [
        "Decree 4321 defines wetland restoration obligations.",
        "Rules require repairing damaged marsh ecosystems.",
        "Decree 9876 defines bank account reporting obligations.",
        "Neural search indexes numerical document representations.",
        "Restoration of wetland habitats and ecological remediation.",
        "Software release 4321 changes account login settings.",
        "Clinical care guidance for respiratory symptoms.",
        "Environmental reporting for industrial emissions.",
    ]
    queries = ["Decree 4321", "repair damaged marsh ecosystems"]
    # Coordinates and relevance are authored teaching judgments, not a model output.
    dense = np.array([[1, .1, 0], [1, .2, 0], [0, 1, .1], [.1, 0, 1],
                      [1, .15, 0], [0, 1, .3], [0, .2, 1], [.6, .3, .1]])
    query_vectors = [[.9, .15, 0], [1, .15, 0]]
    lexical = TfidfVectorizer().fit(documents)
    sparse_scores = (lexical.transform(queries) @ lexical.transform(documents).T).toarray()
    rows = []
    for i, query in enumerate(queries):
        dense_ids, scores = metric_ranking(dense, query_vectors[i], len(documents), "cosine")
        sparse_ids = np.lexsort((np.arange(len(documents)), -sparse_scores[i]))
        sparse_ids = sparse_ids[sparse_scores[i, sparse_ids] > 0]
        rows.append({"query": query, "dense": dense_ids[:5].tolist(), "lexical": sparse_ids[:5].tolist(),
                     "dense_scores": scores[:5].tolist(), "lexical_scores": sparse_scores[i, sparse_ids[:5]].tolist(),
                     "relevant": [0] if i == 0 else [0, 1, 4]})
    return {"documents": documents, "queries": rows}


def rank_positions(lexical, dense, fused, progress):
    """Continuous two-stage interpolation: lexical -> dense -> fused ranks."""
    if not np.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("progress must be in [0,1]")
    first, second = (lexical, dense) if progress <= .5 else (dense, fused)
    alpha = progress * 2 if progress <= .5 else (progress - .5) * 2
    missing_rank = max(len(lexical), len(dense), len(fused)) + 1
    return {item:(1-alpha)*(first.index(item)+1 if item in first else missing_rank)
                  +alpha*(second.index(item)+1 if item in second else missing_rank) for item in fused}


def context_pipeline(budget=90):
    budget = positive_integer(budget, "budget")
    # Small deterministic pipeline with explicit duplicate/source/token metadata.
    records = [{"id": f"C{i}", "source": f"DOC{i // 2}", "fingerprint": "same" if i in (2, 3) else str(i),
                "tenant": "B" if i in (0, 6) else "A", "tokens": 24 + 5 * (i % 3),
                "rerank": [0.95, .6, .9, .85, .75, .8, .99, .5][i]} for i in range(8)]
    eligible = [r for r in records if r["tenant"] == "A"]
    unique, seen = [], set()
    for record in eligible:
        if record["fingerprint"] not in seen:
            unique.append(record)
            seen.add(record["fingerprint"])
    reranked = sorted(unique, key=lambda r: (-r["rerank"], r["id"]))
    context, used = [], 0
    for record in reranked:
        if used + record["tokens"] <= budget:
            context.append(record)
            used += record["tokens"]
    return {"retrieved": records, "eligible": eligible, "deduplicated": unique,
            "reranked": reranked, "context": context, "tokens": used, "budget": budget}


def retrieval_states(budget=90):
    """Map the actual fixture records to each conceptual query-flow stage."""
    pipeline = context_pipeline(budget)
    definitions = [("User query", None), ("Authentication", None), ("Authorization", None),
                   ("Query embedding", None), ("Dense + lexical", "retrieved"),
                   ("Candidate fusion", "retrieved"), ("Access gate", "eligible"),
                   ("Deduplicate", "deduplicated"), ("Rerank", "reranked"),
                   ("Context budget", "context"), ("LLM", "context")]
    states, previous = [], []
    for label, key in definitions:
        records = pipeline[key] if key else []
        ids = {record["id"] for record in records}
        states.append({"stage":label, "records":records,
                       "removed":[r["id"] for r in previous if r["id"] not in ids],
                       "token_units":sum(r["tokens"] for r in records) if key == "context" else None,
                       "budget":budget})
        previous = records
    return states


def dimensional_samples(seed=79, pairs=256):
    pairs = positive_integer(pairs, "pairs")
    rows = []
    for dimension in (2, 8, 32, 128, 384, 768, 1536):
        rng = np.random.default_rng(seed + dimension)
        first, second = rng.normal(size=(2, pairs, dimension))
        distances = np.linalg.norm(first - second, axis=1)
        cosine = np.sum(normalize_rows(first) * normalize_rows(second), axis=1)
        corpus, query = rng.normal(size=(128, dimension)), rng.normal(size=dimension)
        radial = np.linalg.norm(corpus - query, axis=1)
        rows.append({"dimension": dimension, "distances": distances, "cosine": cosine,
                     "distance_cv": float(distances.std() / distances.mean()),
                     "nearest": float(radial.min()), "farthest": float(radial.max()),
                     "raw_bytes": 128 * dimension * 4})
    return rows
