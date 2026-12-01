"""Inspectable synthetic ANN mechanisms. Graph and ScaNN pipelines are educational."""

import heapq

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

from from_scratch import exact_search, matrix, positive_int, recall_at_k, squared_l2


def mixture(n=120, dimension=2, seed=42):
    n, dimension = positive_int(n, "n"), positive_int(dimension, "dimension")
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 2.5, (4, dimension))
    labels = rng.integers(0, 4, n)
    return centers[labels] + rng.normal(0, 0.8, (n, dimension))


def unit(values):
    values = matrix(values, "vectors")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero vectors cannot be normalized")
    return values / norms


def ranking(vectors, query, metric="l2", normalize=False, k=5):
    vectors, query = matrix(vectors, "vectors"), matrix([query], "query")
    if normalize:
        vectors, query = unit(vectors), unit(query)
    if metric == "l2":
        scores = np.sqrt(squared_l2(query, vectors)[0])
        order = np.argsort(scores, kind="stable")
    elif metric in ("cosine", "inner"):
        scores = (unit(vectors) @ unit(query)[0] if metric == "cosine" else vectors @ query[0])
        order = np.argsort(-scores, kind="stable")
    else:
        raise ValueError("metric must be l2, cosine or inner")
    return order[:positive_int(k, "k")], scores


def lloyd_trace(vectors, nlist=6, seed=42, iterations=12):
    vectors = matrix(vectors, "vectors")
    nlist, iterations = positive_int(nlist, "nlist"), positive_int(iterations, "iterations")
    if nlist > len(vectors):
        raise ValueError("nlist exceeds training size")
    rng = np.random.default_rng(seed)
    centers = vectors[rng.choice(len(vectors), nlist, replace=False)].copy()
    states = []
    for iteration in range(iterations):
        labels = np.argmin(squared_l2(centers, vectors), axis=0)
        states.append(dict(centers=centers.copy(), labels=labels.copy(), phase="assignment", iteration=iteration))
        updated = centers.copy()
        for cluster in range(nlist):
            members = vectors[labels == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
        states.append(dict(centers=updated.copy(), labels=labels.copy(), phase="centroid update", iteration=iteration))
        converged = np.allclose(centers, updated, rtol=0, atol=1e-10)
        centers = updated
        if converged:
            break
    labels = np.argmin(squared_l2(centers, vectors), axis=0)
    states.append(dict(centers=centers.copy(), labels=labels.copy(), phase="final lists", iteration=iteration))
    return dict(vectors=vectors, centers=centers, labels=labels,
                lists=[np.flatnonzero(labels == c) for c in range(nlist)], states=states)


def probe(model, query, nprobe=1, k=5):
    nprobe, k = positive_int(nprobe, "nprobe"), positive_int(k, "k")
    if nprobe > len(model["centers"]) or k > len(model["vectors"]):
        raise ValueError("nprobe or k exceeds its search universe")
    order = np.argsort(squared_l2([query], model["centers"])[0], kind="stable")[:nprobe]
    candidates = np.concatenate([model["lists"][c] for c in order])
    distances = squared_l2([query], model["vectors"][candidates])[0] if len(candidates) else np.array([])
    ids = candidates[np.lexsort((candidates, distances))[:k]]
    padded = np.full((1, k), -1, dtype=int)
    padded[0, :len(ids)] = ids
    truth = exact_search(model["vectors"], [query], k)[1]
    return dict(ids=ids, truth=truth[0], candidates=candidates, partitions=order,
                recall=recall_at_k(truth, padded), centroid_evaluations=len(model["centers"]),
                vector_evaluations=len(candidates))


def boundary_case(seed=42):
    vectors = mixture(120, 2, seed)
    model = lloyd_trace(vectors, 6, seed)
    rng = np.random.default_rng(seed + 101)
    for query in rng.uniform(vectors.min(axis=0), vectors.max(axis=0), (2000, 2)):
        result = probe(model, query, 1, 5)
        if 0 < result["recall"] < 1:
            return model, query
    raise RuntimeError("could not find a boundary failure for this seed")


def exact_trace(vectors, query, k=5, batch=8, candidate_ids=None):
    candidates = np.arange(len(vectors)) if candidate_ids is None else np.asarray(candidate_ids, dtype=int)
    if len(candidates) != len(np.unique(candidates)) or np.any((candidates < 0) | (candidates >= len(vectors))):
        raise ValueError("candidate IDs must be distinct and valid")
    states = []
    cache, previous = {}, 0
    for end in list(range(0, len(candidates), positive_int(batch, "batch"))) + [len(candidates)]:
        added = candidates[previous:end]
        if len(added):
            cache.update(zip(added.tolist(), squared_l2([query], vectors[added])[0].tolist()))
        visited = candidates[:end]
        scores = np.array([cache[int(i)] for i in visited])
        ids = visited[np.lexsort((visited, scores))[:k]]
        states.append(dict(visited=visited.copy(), ids=ids, evaluations=end))
        previous = end
    return states


def build_graph(vectors, M=2, seed=42):
    """Sample HNSW-style levels; brute-force nearest older nodes per layer, no pruning."""
    vectors = matrix(vectors, "vectors")
    M = positive_int(M, "M")
    if M < 2:
        raise ValueError("M must be at least two for level sampling")
    rng = np.random.default_rng(seed)
    levels = np.floor(-np.log(np.maximum(rng.random(len(vectors)), 1e-15)) / np.log(M)).astype(int)
    layers = [nx.Graph() for _ in range(int(levels.max()) + 1)]
    events = []
    for node, level in enumerate(levels):
        selected, candidates = [], []
        for layer in range(level + 1):
            older = np.array(sorted(layers[layer].nodes), dtype=int)
            if len(older):
                distances = squared_l2(vectors[node:node + 1], vectors[older])[0]
                choices = older[np.lexsort((older, distances))[:M]]
                candidates.extend((layer, int(other)) for other in older)
            else:
                choices = []
            layers[layer].add_node(node)
            for other in choices:
                layers[layer].add_edge(node, int(other))
                selected.append((layer, int(other)))
        events.append(dict(node=node, level=int(level), candidates=candidates, selected=selected))
    return dict(vectors=vectors, levels=levels, layers=layers, events=events, M=M)


def graph_search(graph, query, k=5, ef=8):
    """Greedy upper descent, then bounded best-first base search on the recorded graph."""
    k, ef = positive_int(k, "k"), positive_int(ef, "ef")
    if not k <= ef <= len(graph["vectors"]):
        raise ValueError("require k <= ef <= corpus size")
    vectors, layers = graph["vectors"], graph["layers"]
    query = matrix([query], "query")[0]
    cache, states = {}, []

    def distance(node):
        if node not in cache:
            cache[node] = float(np.sum((vectors[node] - query) ** 2))
        return cache[node]

    def record(layer, current, visited, expanded, queue, best, phase):
        states.append(dict(layer=layer, current=current, visited=sorted(visited), expanded=sorted(expanded),
                           queue=[int(i) for _, i in sorted(queue)], ids=[int(i) for _, i in sorted(best)[:k]],
                           calculations=len(cache), phase=phase, ef=ef))

    entry = min(layers[-1].nodes)
    distance(entry)
    for layer in range(len(layers) - 1, 0, -1):
        while True:
            neighbors = sorted(layers[layer].neighbors(entry))
            choices = [entry] + neighbors
            target = min(choices, key=lambda node: (distance(node), node))
            record(layer, entry, cache, {entry}, [(distance(i), i) for i in choices],
                   [(distance(target), target)], "greedy upper layer")
            if distance(target) >= distance(entry):
                break
            entry = target
        record(layer - 1, entry, cache, set(), [(distance(entry), entry)],
               [(distance(entry), entry)], "descend")
    visited, expanded = {entry}, set()
    queue, best = [(distance(entry), entry)], [(distance(entry), entry)]
    record(0, entry, visited, expanded, queue, best, "base entry")
    while queue:
        score, current = heapq.heappop(queue)
        worst = max(best)
        if len(best) >= ef and score > worst[0]:
            break
        expanded.add(current)
        for other in sorted(layers[0].neighbors(current)):
            if other in visited:
                continue
            visited.add(other)
            candidate = (distance(other), other)
            if len(best) < ef or candidate < max(best):
                heapq.heappush(queue, candidate)
                best.append(candidate)
                best.sort()
                best = best[:ef]
        record(0, current, visited, expanded, queue, best, "expand base candidates")
    record(0, entry, visited, expanded, queue, best, "final approximate neighbors")
    ids = np.array(states[-1]["ids"], dtype=int)
    truth = exact_search(vectors, [query], k)[1][0]
    return dict(states=states, ids=ids, truth=truth,
                recall=recall_at_k(truth[None], ids[None]), calculations=len(cache), ef=ef, query=query)


def graph_case(seed=42, n=48):
    graph = build_graph(mixture(n, 2, seed), M=2, seed=seed)
    rng = np.random.default_rng(seed + 5)
    for query in rng.normal(0, 4, (1000, 2)):
        narrow = graph_search(graph, query, k=3, ef=3)
        if narrow["recall"] < 1:
            return graph, query
    raise RuntimeError("no narrow-search failure found; choose another seed")


def fit_pq(vectors, m=4, bits=3, seed=42):
    vectors = matrix(vectors, "vectors")
    m, bits = positive_int(m, "m"), positive_int(bits, "bits")
    if vectors.shape[1] % m or not 1 <= bits <= 8 or len(vectors) < 2**bits:
        raise ValueError("PQ requires divisible dimensions, 1..8 bits and enough training rows")
    width = vectors.shape[1] // m
    books = np.array([KMeans(2**bits, n_init=1, max_iter=40, random_state=seed + j)
                      .fit(vectors[:, j * width:(j + 1) * width]).cluster_centers_
                      for j in range(m)], dtype=np.float32)
    return books


def encode_pq(vectors, books):
    vectors = matrix(vectors, "vectors")
    if books.ndim != 3 or vectors.shape[1] != books.shape[0] * books.shape[2]:
        raise ValueError("vector and codebook dimensions disagree")
    return np.array([np.argmin(squared_l2(vectors[:, j * books.shape[2]:(j + 1) * books.shape[2]], book), axis=1)
                     for j, book in enumerate(books)], dtype=np.uint8).T.copy()


def decode_pq(codes, books):
    codes = np.asarray(codes)
    if (codes.ndim != 2 or codes.shape[1] != len(books) or not np.issubdtype(codes.dtype, np.integer)
            or np.any(codes < 0) or np.any(codes >= books.shape[1])):
        raise ValueError("invalid PQ codes")
    return np.concatenate([books[j, codes[:, j]] for j in range(len(books))], axis=1)


def adc(query, codes, books):
    decode_pq(codes, books)
    query = np.asarray(query, dtype=float)
    if query.shape != (books.shape[0] * books.shape[2],) or not np.isfinite(query).all():
        raise ValueError("invalid ADC query")
    chunks = query.reshape(books.shape[0], books.shape[2])
    lookup = np.sum((books - chunks[:, None, :]) ** 2, axis=2)
    contributions = np.array([lookup[j, codes[:, j]] for j in range(len(books))]).T
    return contributions.sum(axis=1), lookup, contributions


def error_decomposition(x, query, error, parallel_weight=4.0):
    x, query, error = [np.asarray(v, dtype=float) for v in (x, query, error)]
    if x.shape != query.shape or x.shape != error.shape or x.ndim != 1 or not all(np.isfinite(v).all() for v in (x, query, error)):
        raise ValueError("finite, equal-shape vectors required")
    if np.linalg.norm(x) == 0 or np.linalg.norm(query) == 0 or parallel_weight <= 0:
        raise ValueError("nonzero x/query and positive weight required")
    parallel = x * (error @ x) / (x @ x)
    perpendicular = error - parallel
    projection = query * (error @ query) / (query @ query)
    reconstructed = x - error
    return dict(x=x, query=query, error=error, reconstructed=reconstructed, parallel=parallel,
                perpendicular=perpendicular, query_projection=projection,
                exact=float(query @ x), approximate=float(query @ reconstructed),
                score_error=float(query @ error), norm=float(np.linalg.norm(error)),
                loss=float(parallel_weight * (parallel @ parallel) + perpendicular @ perpendicular))


def scann_pipeline(seed=42, nprobe=1, shortlist=12, k=5):
    """L2 partitioning + PQ inner-product scores + exact rescoring; not ScaNN."""
    vectors = mixture(256, 8, seed)
    query = np.random.default_rng(seed + 7).normal(size=8)
    model = lloyd_trace(vectors, 8, seed)
    candidates = probe(model, query, nprobe, k)["candidates"]
    books = fit_pq(vectors, 4, 2, seed)
    codes = encode_pq(vectors, books)
    reconstructed = decode_pq(codes, books)
    scores = reconstructed[candidates] @ query
    shortlist_ids = candidates[np.argsort(-scores, kind="stable")[:max(k, shortlist)]]
    final = shortlist_ids[np.argsort(-(vectors[shortlist_ids] @ query), kind="stable")[:k]]
    truth = np.argsort(-(vectors @ query), kind="stable")[:k]
    return dict(vectors=vectors, query=query, candidates=candidates, shortlist=shortlist_ids,
                final=final, truth=truth, approximate_scores=reconstructed @ query,
                exact_scores=vectors @ query, codes=codes, books=books)


def dimensionality(seed=42, n=256, pairs=500):
    rng = np.random.default_rng(seed)
    records, distributions = [], {}
    for dimension in (2, 8, 16, 32, 64, 128, 256, 768):
        for kind in ("Gaussian", "Unit sphere", "Clustered"):
            x = rng.normal(size=(n, dimension))
            queries = rng.normal(size=(16, dimension))
            if kind == "Unit sphere":
                x, queries = unit(x), unit(queries)
            elif kind == "Clustered":
                # Four separated components with intrinsic variation limited to four axes.
                centers = rng.normal(0, 3, (4, dimension))
                x = centers[rng.integers(0, 4, n)]
                queries = centers[rng.integers(0, 4, 16)]
                x[:, :min(4, dimension)] += rng.normal(0, .5, (n, min(4, dimension)))
                queries[:, :min(4, dimension)] += rng.normal(0, .5, (16, min(4, dimension)))
            first = rng.integers(0, n, pairs)
            second = (first + rng.integers(1, n, pairs)) % n
            distances = np.linalg.norm(x[first] - x[second], axis=1)
            all_distances = np.sqrt(squared_l2(queries, x))
            nearest, farthest = all_distances.min(axis=1), all_distances.max(axis=1)
            records.append(dict(dimension=dimension, distribution=kind,
                                mean_distance=float(distances.mean()), distance_cv=float(distances.std() / distances.mean()),
                                nearest=float(nearest.mean()), farthest=float(farthest.mean()),
                                relative_contrast=float(np.mean((farthest - nearest) / np.maximum(nearest, 1e-15))),
                                exact_ids=np.argsort(all_distances, axis=1)[:, :5].tolist()))
            distributions[(dimension, kind)] = distances
    return records, distributions


def rag_scenarios():
    # Authored labels deliberately disagree with the 1D distance order.
    vectors = np.arange(12, dtype=float)[:, None]
    truth = exact_search(vectors, [[-.2]], 5)[1][0]
    relevant = {2, 5, 8, 10}
    eligible = {2, 5, 6, 7, 8, 9, 10, 11}
    scenarios = {"Exact embedding rank": list(truth),
                 "Low ANN coverage": [0, 3, 6, 7, 9],
                 "Rerank exact candidates": list(truth),
                 "Rerank missing candidates": [0, 3, 6, 7, 9],
                 "Post-filter small pool": list(truth),
                 "Over-retrieve then filter": list(range(12)),
                 "Eligible-only retrieval": [2, 5, 6, 7, 8, 9, 10, 11]}
    rows = []
    for name, retrieved in scenarios.items():
        filtered = [i for i in retrieved if i in eligible] if ("filter" in name.lower() or "Eligible" in name) else retrieved.copy()
        reranked = sorted(filtered, key=lambda i: (i not in relevant, i)) if ("Rerank" in name or "retrieve" in name.lower() or "Eligible" in name) else filtered.copy()
        final = reranked[:2]
        rows.append(dict(name=name, retrieved=retrieved, filtered=filtered, reranked=reranked, final=final,
                         ann_recall_at_5=len(set(retrieved[:5]) & set(truth)) / 5,
                         relevance_recall=len(set(final) & relevant) / len(relevant),
                         precision=len(set(final) & relevant) / len(final) if final else 0,
                         candidate_relevance_recall=len(set(retrieved) & relevant) / len(relevant)))
    return dict(vectors=vectors, truth=truth, relevant=sorted(relevant), eligible=sorted(eligible), rows=rows)


def storage(n=1_000_000, dimension=768, precision=4, M=16, code_bytes=64, replicas=1, retain=False):
    for name, value in (("n", n), ("dimension", dimension), ("precision", precision),
                        ("M", M), ("code_bytes", code_bytes), ("replicas", replicas)):
        positive_int(value, name)
    # Illustrative base capacity 2M plus expected M-capacity upper layers; 32-bit IDs.
    graph = n * 4 * (2 * M + M / (M - 1)) if M > 1 else n * 4 * 2
    return dict(raw_float32=n * dimension * 4 * replicas, raw_float16=n * dimension * 2 * replicas,
                selected_raw=n * dimension * precision * replicas,
                pq_codes=n * code_bytes * replicas,
                graph_overhead=graph * replicas,
                pq_with_originals=(n * code_bytes + (n * dimension * precision if retain else 0)) * replicas)
