"""Real CPU FAISS grids: build controls separate from fixed-index query sweeps."""

from datetime import datetime, timezone
import hashlib
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from example import load_faiss, measure
from from_scratch import pareto_mask, positive_int, synthetic_data


def run_benchmark(folder, *, n=20_000, dimension=64, queries=200, k=10, seed=42,
                  repeats=3, threads=1, hnsw_m=(8, 16), ef_construction=(40, 100),
                  ef_search=(16, 64, 128), nlists=(32, 64), nprobes=(1, 4, 16, "all"),
                  pq_m=(4, 8), pq_bits=(4, 8)):
    for name, value in (("n", n), ("dimension", dimension), ("queries", queries), ("k", k),
                        ("repeats", repeats), ("threads", threads)):
        positive_int(value, name)
    if k > n or any(e < k for e in ef_search):
        raise ValueError("require k <= n and every efSearch >= k")
    if any(dimension % m for m in pq_m):
        raise ValueError("dimension must be divisible by every PQ subquantizer count")
    if any(not 1 <= b <= 8 for b in pq_bits) or any(n < 39 * max(c, 2**max(pq_bits)) for c in nlists):
        raise ValueError("use 1..8 PQ bits and at least 39 training rows per coarse/PQ centroid")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "benchmark_results.csv").exists():
        raise FileExistsError("benchmark folder already contains results; use a new run directory")
    faiss = load_faiss()
    vectors, query_vectors = synthetic_data(n, queries, dimension, seed)
    rows, timings, build_ids = [], {}, []
    previous = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(threads)
        with threadpool_limits(limits=threads):
            start = perf_counter()
            reference = faiss.IndexFlatL2(dimension)
            reference.add(vectors)
            flat_build = perf_counter() - start
            truth = np.vstack([reference.search(q[None], k)[1] for q in query_vectors])

            def evaluate(index, family, build_id, build_seconds, params, effort):
                config_id = f"{build_id}__{effort}"
                if config_id in timings:
                    raise RuntimeError("duplicate configuration identity")
                result = measure(index, query_vectors, truth, repeats=repeats, seed=seed)
                timings[config_id] = result.pop("latency_samples")
                pooled = [sample["latency_ms"] for sample in timings[config_id]]
                index.search(query_vectors, k)
                batch_seconds = []
                batch_ids = None
                for _ in range(repeats):
                    begin = perf_counter()
                    _, batch_ids = index.search(query_vectors, k)
                    batch_seconds.append(perf_counter() - begin)
                from from_scratch import recall_at_k
                row = dict(config_id=config_id, build_id=build_id, family=family, **params,
                           effort=effort, build_seconds=build_seconds,
                           serialized_bytes=int(faiss.serialize_index(index).nbytes), **result,
                           p99_ms=float(np.percentile(pooled, 99)),
                           batch_qps=queries / float(np.median(batch_seconds)),
                           batch_recall_at_k=recall_at_k(truth, batch_ids),
                           batch_seconds=json.dumps(batch_seconds), latency_calls=len(pooled))
                if family == "ivf_flat" and index.nprobe == index.nlist and row["recall_at_k"] != 1:
                    raise RuntimeError("full-list IVF-Flat exact control failed")
                if family == "flat" and row["recall_at_k"] != 1:
                    raise RuntimeError("Flat exact control failed")
                rows.append(row)
                print(f"{config_id}: recall={row['recall_at_k']:.4f}, p95={row['p95_ms']:.4f}ms", flush=True)

            evaluate(reference, "flat", "flat", flat_build, {}, "exhaustive")
            for M in hnsw_m:
                for efc in ef_construction:
                    begin = perf_counter()
                    index = faiss.IndexHNSWFlat(dimension, int(M), faiss.METRIC_L2)
                    index.hnsw.efConstruction = int(efc)
                    index.hnsw.rng = faiss.RandomGenerator(seed)
                    index.add(vectors)
                    elapsed = perf_counter() - begin
                    build_id = f"hnsw_M{M}_efc{efc}"
                    build_ids.append(build_id)
                    for ef in ef_search:
                        index.hnsw.efSearch = int(ef)
                        evaluate(index, "hnsw", build_id, elapsed, dict(M=M, efConstruction=efc,
                                                                 efSearch=ef), f"ef{ef}")
            for nlist in nlists:
                for family, m, bits in [("ivf_flat", 0, 0)] + [("ivf_pq", m, bits) for m in pq_m for bits in pq_bits]:
                    begin = perf_counter()
                    quantizer = faiss.IndexFlatL2(dimension)
                    if family == "ivf_flat":
                        index = faiss.IndexIVFFlat(quantizer, dimension, int(nlist), faiss.METRIC_L2)
                    else:
                        index = faiss.IndexIVFPQ(quantizer, dimension, int(nlist), int(m), int(bits), faiss.METRIC_L2)
                        index.pq.cp.seed = seed
                        index.pq.cp.niter = 20
                        index.pq.cp.nredo = 1
                        index.pq.cp.max_points_per_centroid = n
                    index.cp.seed = seed
                    index.cp.niter = 25
                    index.cp.nredo = 1
                    index.cp.max_points_per_centroid = n
                    index.max_codes = 0
                    index.train(vectors)
                    index.add(vectors)
                    elapsed = perf_counter() - begin
                    build_id = f"{family}_lists{nlist}_m{m}_b{bits}"
                    build_ids.append(build_id)
                    for p in sorted({nlist if p == "all" else int(p) for p in nprobes}):
                        if not 1 <= p <= nlist:
                            raise ValueError("nprobe must be in [1, nlist]")
                        index.nprobe = p
                        evaluate(index, family, build_id, elapsed,
                                 dict(nlist=nlist, nprobe=p, pq_m=m, pq_bits=bits,
                                      pq_code_bytes=int(np.ceil(m * bits / 8))), f"probe{p}")
    finally:
        faiss.omp_set_num_threads(previous)
    table = pd.DataFrame(rows)
    table["pareto_recall_p95"] = pareto_mask(table.recall_at_k, table.p95_ms)
    table.to_csv(folder / "benchmark_results.csv", index=False, na_rep="")
    config = dict(n=n, dimension=dimension, queries=queries, k=k, seed=seed, repeats=repeats, threads=threads,
                  hnsw_m=list(hnsw_m), ef_construction=list(ef_construction), ef_search=list(ef_search),
                  nlists=list(nlists), nprobes=list(nprobes), pq_m=list(pq_m), pq_bits=list(pq_bits))
    sources = ["ann_benchmark.py", "example.py", "from_scratch.py"]
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(), configuration=config,
                    hypothesis="Explore recall, warm latency, batch throughput, build cost and stored size jointly.",
                    interpretation_candidate="Inspect workload-specific non-dominated settings; no automatic production recommendation.",
                    review_status="author review required", platform=platform.platform(), cpu=platform.processor(),
                    python=platform.python_version(), versions={p: version(p) for p in ("numpy", "faiss-cpu", "pandas", "threadpoolctl")},
                    compile_options=faiss.get_compile_options(),
                    source_sha256={p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in sources},
                    corpus_sha256=hashlib.sha256(vectors.tobytes()).hexdigest(),
                    query_sha256=hashlib.sha256(query_vectors.tobytes()).hexdigest(),
                    csv_sha256=hashlib.sha256((folder / "benchmark_results.csv").read_bytes()).hexdigest(),
                    scann=dict(available=importlib.util.find_spec("scann") is not None,
                               evaluated=False, reason="Optional ScaNN benchmark is not enabled; no metric-compatible adapter validated."),
                    protocol="Singleton Flat reference; 16 warmups; repeated shuffled singleton calls. Separate warmed full-query batches, QPS from median batch duration. Build once per build_id; fixed deterministic build/query order. Corpus-only training, no subsampling. One thread by default.",
                    limitations="Synthetic one-seed session; no uncertainty intervals or load control. p99 uses correlated repeated queries and very few tail calls. Batch QPS is not singleton or service throughput. Batch kernels may differ numerically from singleton kernels. Serialized bytes are not RSS. No ScaNN, real relevance or production evidence.")
    (folder / "benchmark_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (folder / "benchmark_timings.json").write_text(json.dumps(timings), encoding="utf-8")
    return table, metadata
