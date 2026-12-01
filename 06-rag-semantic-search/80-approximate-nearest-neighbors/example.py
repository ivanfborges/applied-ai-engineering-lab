"""Warmed serial CPU FAISS search-effort sweeps on synthetic vectors."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from from_scratch import pareto_mask, positive_int, recall_at_k, synthetic_data


TOPIC = Path(__file__).resolve().parent


def load_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError('Install the canonical extra: python -m pip install -e ".[dev,vector-search]"') from exc
    return faiss


def build_indexes(vectors, nlist=64, seed=42):
    faiss = load_faiss()
    if (not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or min(vectors.shape) == 0
            or vectors.dtype != np.float32 or not vectors.flags.c_contiguous
            or not np.isfinite(vectors).all()):
        raise ValueError("vectors must be a nonempty finite contiguous float32 matrix")
    nlist = positive_int(nlist, "nlist")
    if len(vectors) < 39 * nlist:
        raise ValueError("use at least 39 training vectors per IVF centroid in this experiment")
    dimension = vectors.shape[1]
    indexes, builds = {}, {}
    for name in ("flat", "hnsw", "ivf"):
        start = perf_counter()
        if name == "flat":
            index = faiss.IndexFlatL2(dimension)
        elif name == "hnsw":
            index = faiss.IndexHNSWFlat(dimension, 16, faiss.METRIC_L2)
            index.hnsw.efConstruction = 100
            index.hnsw.rng = faiss.RandomGenerator(seed)
        else:
            index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dimension), dimension, nlist, faiss.METRIC_L2)
            index.cp.seed = seed
            index.cp.niter = 25
            index.cp.nredo = 1
            index.cp.max_points_per_centroid = len(vectors)
            index.train(vectors)
        index.add(vectors)
        builds[name] = perf_counter() - start
        indexes[name] = index
    return indexes, builds


def measure(index, queries, truth, repeats=3, seed=42):
    repeats = positive_int(repeats, "repeats")
    if (queries.ndim != 2 or min(queries.shape) == 0 or queries.shape[1] != index.d
            or queries.dtype != np.float32 or not queries.flags.c_contiguous
            or not np.isfinite(queries).all()):
        raise ValueError("queries must be nonempty finite contiguous float32 with index dimensions")
    if np.asarray(truth).ndim != 2 or truth.shape[0] != len(queries):
        raise ValueError("truth must contain one row per query")
    recall_at_k(truth, truth)
    if np.any(truth >= index.ntotal):
        raise ValueError("ground-truth IDs exceed corpus bounds")
    k = truth.shape[1]
    for row in range(min(16, len(queries))):
        index.search(queries[row:row + 1], k)
    rng = np.random.default_rng(seed)
    predictions = np.full_like(truth, -1)
    elapsed, samples = [], []
    for repeat in range(repeats):
        for row in rng.permutation(len(queries)):
            query = queries[row:row + 1]
            start = perf_counter()
            _, ids = index.search(query, k)
            milliseconds = (perf_counter() - start) * 1000
            if np.any((ids < -1) | (ids >= index.ntotal)):
                raise ValueError("search returned IDs outside [-1, corpus size)")
            if repeat and not np.array_equal(predictions[row], ids[0]):
                raise RuntimeError("search results changed across repeats on a fixed index")
            predictions[row] = ids[0]
            elapsed.append(milliseconds)
            samples.append({"repeat": repeat, "query": int(row), "latency_ms": milliseconds})
    return {"recall_at_k": recall_at_k(truth, predictions),
            "p50_ms": float(np.percentile(elapsed, 50)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "missing_slots": int(np.sum(predictions == -1)),
            "latency_samples": samples}


def run_experiment(quick=False):
    faiss = load_faiss()
    n, nq, dimension, nlist = (4096, 64, 32, 32) if quick else (20_000, 200, 64, 64)
    config = {"n": n, "queries": nq, "dimension": dimension, "nlist": nlist,
              "seed": 42, "clusters": 32, "noise_std": 0.6, "k": 10, "repeats": 3,
              "M": 16, "efConstruction": 100, "ivf_iterations": 25,
              "ivf_training": "all corpus vectors; one restart", "threads": 1,
              "metric": "squared L2; no normalization", "quick": quick}
    vectors, queries = synthetic_data(n, nq, dimension, config["seed"])
    previous = faiss.omp_get_max_threads()
    rows = []
    try:
        faiss.omp_set_num_threads(1)
        with threadpool_limits(limits=1):
            indexes, builds = build_indexes(vectors, nlist)
            # Per-query reference avoids mixing batch and singleton distance kernels.
            truth = np.vstack([indexes["flat"].search(q[None, :], 10)[1] for q in queries])
            probes = sorted({1, 2, 4, 8, 16, 32, nlist})
            configurations = [("flat", None)] + [("hnsw", ef) for ef in (16, 32, 64, 128, 256)]
            configurations += [("ivf", probe) for probe in probes]
            # Fixed shuffled configuration order reduces an always-first-index bias.
            order = np.random.default_rng(42).permutation(len(configurations))
            for position in order:
                family, effort = configurations[position]
                index = indexes[family]
                if family == "hnsw":
                    index.hnsw.efSearch = effort
                elif family == "ivf":
                    index.nprobe = effort
                row = {"family": family, "effort": effort, "build_seconds": builds[family],
                       "serialized_bytes": int(faiss.serialize_index(index).nbytes),
                       **measure(index, queries, truth)}
                if family == "ivf":
                    _, list_ids = index.quantizer.search(queries, effort)
                    counts = np.array([sum(index.invlists.list_size(int(i)) for i in lists)
                                       for lists in list_ids])
                    row["mean_candidates"] = float(counts.mean())
                    row["p95_candidates"] = float(np.percentile(counts, 95))
                rows.append(row)
            rows.sort(key=lambda row: (row["family"], row["effort"] or 0))
            mask = pareto_mask([r["recall_at_k"] for r in rows], [r["p95_ms"] for r in rows])
            for row, frontier in zip(rows, mask):
                row["recall_p95_frontier"] = bool(frontier)
            controls = {"flat_recall_one": rows[0]["recall_at_k"] == 1.0,
                        "exhaustive_ivf_recall_one": next(r for r in rows if r["family"] == "ivf"
                                                          and r["effort"] == nlist)["recall_at_k"] == 1.0}
            if not all(controls.values()):
                raise RuntimeError(f"exact-search controls failed: {controls}; inspect numerical ties")
    finally:
        faiss.omp_set_num_threads(previous)
    return {"created_utc": datetime.now(timezone.utc).isoformat(),
            "hypothesis": "Increasing query effort on fixed indexes improves neighbor coverage at a latency cost.",
            "configuration": config,
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "machine": platform.machine(),
                            "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
                            "versions": {p: version(p) for p in ("numpy", "faiss-cpu", "threadpoolctl")},
                            "faiss_compile_options": faiss.get_compile_options()},
            "source_sha256": {p: hashlib.sha256((TOPIC / p).read_bytes()).hexdigest()
                              for p in ("example.py", "from_scratch.py")},
            "data_sha256": {"corpus": hashlib.sha256(vectors.tobytes()).hexdigest(),
                            "queries": hashlib.sha256(queries.tobytes()).hexdigest()},
            "controls": controls, "results": rows,
            "interpretation_candidate": "Inspect recall, latency, build cost and size jointly; no automatic winner selected.",
            "review_status": "author review required",
            "limitations": "One synthetic seed; warm serial Python search calls, pooled repeat timings; no concurrency, cold cache, RSS, service latency, semantic judgments or downstream RAG. Serialized bytes are not process memory. Frontier excludes size/build objectives and has no uncertainty model."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use 4096 vectors, 64 queries, 32 dimensions and 32 lists")
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs")
    args = parser.parse_args()
    record = run_experiment(args.quick)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / ("run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    for row in record["results"]:
        print(f"{row['family']:5} effort={str(row['effort']):>4} recall={row['recall_at_k']:.4f} "
              f"p50={row['p50_ms']:.4f}ms p95={row['p95_ms']:.4f}ms")
    print(f"Record: {path}")
    print("Synthetic local measurements; author review required.")


if __name__ == "__main__":
    main()
