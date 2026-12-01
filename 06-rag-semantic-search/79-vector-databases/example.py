"""Small synthetic FAISS comparison; outputs are descriptive local measurements."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from from_scratch import SimpleIVF, exact_l2, filtering_control, neighbor_recall, normalize_rows


def load_faiss():
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError('Install from the repository root: python -m pip install -e ".[dev,vector-search]"') from error
    return faiss


def synthetic_vectors(n: int = 4096, dimension: int = 32, queries: int = 64, seed: int = 79):
    rng = np.random.default_rng(seed)
    documents = normalize_rows(rng.normal(size=(n, dimension))).astype("float32")
    heldout_queries = normalize_rows(rng.normal(size=(queries, dimension))).astype("float32")
    return np.ascontiguousarray(documents), np.ascontiguousarray(heldout_queries)


def build_indexes(vectors):
    faiss = load_faiss()
    dimension = vectors.shape[1]
    flat = faiss.IndexFlatIP(dimension)
    flat.add(vectors)
    hnsw = faiss.IndexHNSWFlat(dimension, 16, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 80
    hnsw.hnsw.efSearch = 32
    hnsw.add(vectors)
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, 32, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed = 79
    ivf.cp.niter = 20
    ivf.train(vectors)
    ivf.add(vectors)
    return flat, hnsw, ivf


def measure(index, queries, truth, k: int = 10, repeats: int = 3) -> dict:
    for query in queries[:8]:
        index.search(query[None, :], k)
    durations, rows = [], []
    for repeat in range(repeats):
        for query in queries:
            start = perf_counter_ns()
            _, ids = index.search(query[None, :], k)
            durations.append((perf_counter_ns() - start) / 1e6)
            if repeat == 0:
                rows.append(ids[0])
    return {"neighbor_recall_at_10": neighbor_recall(truth, np.asarray(rows)),
            "p50_ms": float(np.percentile(durations, 50)),
            "p95_ms": float(np.percentile(durations, 95)),
            "timed_calls": len(durations)}


def run_experiment() -> dict:
    faiss = load_faiss()
    old_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            vectors, queries = synthetic_vectors()
            flat, hnsw, ivf = build_indexes(vectors)
            _, truth = flat.search(queries, 10)
            _, numpy_truth = exact_l2(vectors, queries, 10)
            np.testing.assert_array_equal(truth, numpy_truth)
            results = {"flat": measure(flat, queries, truth),
                       "hnsw_ef32": measure(hnsw, queries, truth)}
            for nprobe in (4, 32):
                ivf.nprobe = nprobe
                results[f"ivf_nprobe{nprobe}"] = measure(ivf, queries, truth)
            if results["ivf_nprobe32"]["neighbor_recall_at_10"] != 1.0:
                raise AssertionError("exhaustive IVFFlat must match Flat on this untied fixture")
            educational = SimpleIVF(nlist=32).fit(vectors)
            for nprobe in (4, 32):
                _, ids, counts = educational.search(queries, 10, nprobe)
                results[f"educational_ivf_nprobe{nprobe}"] = {
                    "neighbor_recall_at_10": neighbor_recall(numpy_truth, ids),
                    "mean_scanned_vectors": float(np.mean(counts)),
                }
            if results["educational_ivf_nprobe32"]["neighbor_recall_at_10"] != 1.0:
                raise AssertionError("full educational IVF must match exhaustive L2")
    finally:
        faiss.omp_set_num_threads(old_threads)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Full IVFFlat probing recovers exact neighbors; bounded global top-k can underfill after filtering.",
        "configuration": {"synthetic": True, "distribution": "independent Gaussian, L2-normalized",
                          "seed": 79, "n": 4096, "dimension": 32, "queries": 64, "k": 10,
                          "faiss_metric": "inner_product", "educational_metric": "squared_l2",
                          "nlist": 32, "faiss_ivf_train_iterations": 20,
                          "hnsw_M": 16, "efConstruction": 80, "efSearch": 32,
                          "threads": 1, "warmup_queries_per_index": 8, "repeats": 3,
                          "timing": "serial single-query search calls; excludes build, embedding and network"},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(),
                        "packages": {name: importlib.metadata.version(name) for name in
                                     ("numpy", "scikit-learn", "faiss-cpu", "threadpoolctl")}},
        "results": results,
        "filtering_control": filtering_control(),
        "interpretation_candidate": "Exact coverage is recovered by exhaustive probing in this fixture. Filtering requires an eligible baseline. Author review required.",
        "limitations": "Synthetic geometry, one seed, warm serial calls with repeated queries, no concurrent users, relevance labels, database serving or production evidence. FAISS and sklearn centroid training differ; partial-probe recalls are not implementation parity checks.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    record = run_experiment()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = args.output_dir / f"run-{stamp}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(json.dumps(record, indent=2, allow_nan=False))
    print(f"Ignored run record: {target}")


if __name__ == "__main__":
    main()
