"""Real CPU FAISS sweeps with independent training, database and query samples."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from example import load_faiss
from from_scratch import neighbor_recall, normalize_rows, positive_integer


def samples(n, dimension, queries, distribution, seed=79, training=2048):
    for value, name in ((n, "n"), (dimension, "dimension"), (queries, "queries"), (training, "training")):
        positive_integer(value, name)
    if distribution not in ("gaussian", "clustered"):
        raise ValueError("unknown distribution")
    centers = np.random.default_rng(seed).normal(size=(8, dimension))
    arrays = []
    for offset, count in enumerate((training, n, queries), 1):
        rng = np.random.default_rng(seed + offset)
        values = rng.normal(size=(count, dimension))
        if distribution == "clustered":
            labels = rng.integers(0, len(centers), count)
            values = centers[labels] + .3 * values
        arrays.append(np.ascontiguousarray(normalize_rows(values), dtype="float32"))
    return arrays


def pareto_indices(rows):
    """Non-dominated mean-recall/p95 points within one matched dataset slice."""
    groups = {(r["distribution"], r["n"], r["dimension"]) for r in rows}
    selected = []
    for group in groups:
        indices = [i for i, r in enumerate(rows) if (r["distribution"], r["n"], r["dimension"]) == group]
        for i in indices:
            a = rows[i]
            dominated = any(rows[j]["recall"] >= a["recall"] and rows[j]["p95_ms"] <= a["p95_ms"]
                            and (rows[j]["recall"] > a["recall"] or rows[j]["p95_ms"] < a["p95_ms"])
                            for j in indices if j != i)
            if not dominated:
                selected.append(i)
    return sorted(selected)


def benchmark(folder, seed=79, n=2048, repeats=3, extended=False):
    faiss = load_faiss()
    n, repeats = positive_integer(n, "n"), positive_integer(repeats, "repeats")
    if n < 512:
        raise ValueError("benchmark n must be >=512")
    sizes = sorted({max(512, n // 2), n} | ({n * 2} if extended else set()))
    dimensions = (16, 32, 128) if extended else (16, 32)
    query_count = 64 if extended else 24
    configs = {"M": (8, 16, 32) if extended else (8, 16),
               "efSearch": (8, 32, 128) if extended else (8, 32),
               "nlist": (16, 32, 64) if extended else (16, 32)}
    previous = faiss.omp_get_max_threads()
    rows = []
    faiss.omp_set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            for distribution in ("gaussian", "clustered"):
                for dimension in dimensions:
                    for size in sizes:
                        training_count = max(2048, 40 * max(configs["nlist"]))
                        training, vectors, queries = samples(size, dimension, query_count, distribution, seed, training_count)
                        flat = faiss.IndexFlatIP(dimension)
                        start = perf_counter()
                        flat.add(vectors)
                        flat_build = perf_counter() - start
                        _, truth = flat.search(queries, 5)

                        def record(index, family, train_s, add_s, **parameters):
                            for query in queries[:6]:
                                index.search(query[None], 5)
                            durations, ids = [], []
                            for repeat in range(repeats):
                                for query in queries:
                                    start = perf_counter()
                                    _, result = index.search(query[None], 5)
                                    durations.append(1000 * (perf_counter() - start))
                                    if repeat == 0:
                                        ids.append(result[0])
                            rows.append({"distribution": distribution, "n": size, "dimension": dimension,
                                         "family": family, "M": 0, "efSearch": 0, "nlist": 0, "nprobe": 0,
                                         **parameters, "recall": neighbor_recall(truth, np.array(ids)),
                                         "p50_ms": float(np.percentile(durations, 50)),
                                         "p95_ms": float(np.percentile(durations, 95)),
                                         "training_s": train_s, "add_s": add_s,
                                         "construction_s": train_s + add_s,
                                         "serialized_bytes": int(faiss.serialize_index(index).nbytes),
                                         "queries": query_count, "repeats": repeats, "k": 5,
                                         "train_n": training_count if family == "IVF" else 0,
                                         "seed": seed, "threads": 1})

                        record(flat, "Flat", 0., flat_build)
                        for connectivity in configs["M"]:
                            hnsw = faiss.IndexHNSWFlat(dimension, connectivity, faiss.METRIC_INNER_PRODUCT)
                            hnsw.hnsw.efConstruction = 64
                            start = perf_counter()
                            hnsw.add(vectors)
                            build = perf_counter() - start
                            for ef in configs["efSearch"]:
                                hnsw.hnsw.efSearch = ef
                                record(hnsw, "HNSW", 0., build, M=connectivity, efSearch=ef)
                        for partitions in configs["nlist"]:
                            ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, partitions, faiss.METRIC_INNER_PRODUCT)
                            ivf.cp.seed, ivf.cp.niter = seed, 15
                            start = perf_counter()
                            ivf.train(training)
                            train_s = perf_counter() - start
                            start = perf_counter()
                            ivf.add(vectors)
                            add_s = perf_counter() - start
                            probes = sorted({1, min(4, partitions), partitions} | ({min(16, partitions)} if extended else set()))
                            for nprobe in probes:
                                ivf.nprobe = nprobe
                                record(ivf, "IVF", train_s, add_s, nlist=partitions, nprobe=nprobe)
                                if nprobe == partitions and rows[-1]["recall"] != 1:
                                    raise AssertionError("full IVFFlat must recover exact fixture neighbors")
    finally:
        faiss.omp_set_num_threads(previous)
    frontier = set(pareto_indices(rows))
    for i, row in enumerate(rows):
        row["pareto"] = i in frontier
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "08_benchmark_results.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "hypothesis": "Index effort and geometry affect exact-neighbor agreement; exhaustive IVFFlat recovers the baseline.",
                "seed": seed, "sizes": sizes, "dimensions": dimensions, "extended": extended,
                "parameters": configs, "efConstruction": 64, "ivf_training_iterations": 15,
                "query_count": query_count, "repeats": repeats, "warmup_queries": 6,
                "metric": "normalized float32 inner product", "threads": 1,
                "timing": "serial individual calls; fixed configuration order; warm repeated queries; train/add timed separately once per built index",
                "platform": platform.platform(), "processor": platform.processor(),
                "python": platform.python_version(),
                "versions": {p: importlib.metadata.version(p) for p in
                             ("numpy", "scikit-learn", "faiss-cpu", "matplotlib", "Pillow", "plotly")},
                "interpretation_candidate": "Inspect matched slices and filtered coverage separately; author review required.",
                "limitations": "Synthetic vectors, one seed, no semantic relevance or serving evaluation. Warm fixed-order timings have no confidence interval. Serialized bytes are not RAM; shared index build times repeat across search-parameter rows and must not be summed. Pareto membership is local to distribution/n/d, sensitive to timing noise."}
    (folder / "08_benchmark_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return rows, metadata
