"""Generate the Day 83 offline retrieval laboratory and dated synthetic evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import webbrowser

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import example as study
from from_scratch import cosine_scores, positive_integer, tokenize
from lab_core import STRATEGIES, Settings, retrieve, starvation
from lab_data import DEFAULT_FILTERS, make_corpus, make_queries


TOPIC = Path(__file__).resolve().parent
MODULES = ("dense", "sparse", "bm25", "comparison", "hybrid", "rrf",
           "filtering", "starvation", "evaluation", "pipeline")


def load_model(model_id, revision, cache, *, prepare=False, seed=83):
    if model_id == study.MODEL_ID and revision == study.MODEL_REVISION:
        if prepare:
            return study.model_snapshot(cache, download=True)
        return study.load_encoder(cache)
    # Alternative models require immutable revisions and their own explicit cache.
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("custom models require a 40-character immutable --model-revision")
    try:
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
    try:
        snapshot = snapshot_download(model_id, revision=revision, cache_dir=cache,
                                     local_files_only=not prepare, token=False,
                                     allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    except OSError as error:
        raise RuntimeError("Pinned model unavailable. Explicitly prepare the same model/revision/cache with --prepare-model while online.") from error
    if prepare:
        return snapshot
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    encoder = SentenceTransformer(snapshot, device="cpu", local_files_only=True,
                                  trust_remote_code=False, token=False,
                                  model_kwargs={"attn_implementation": "eager"})
    encoder.eval()
    return encoder


def encode(encoder, texts):
    lengths = [len(encoder.tokenizer(text, truncation=False)["input_ids"]) for text in texts]
    if max(lengths) > encoder.max_seq_length:
        raise ValueError("Corpus exceeds this encoder's token limit; shorten or explicitly chunk it")
    vectors = np.asarray(encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                        show_progress_bar=False, batch_size=16), dtype=float)
    if not np.isfinite(vectors).all() or vectors.shape[0] != len(texts) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6):
        raise RuntimeError("Invalid normalized embeddings")
    return vectors, max(lengths)


def evaluate(documents, queries, dense_scores, settings, repeats, doc_vectors, query_vectors):
    dev = [(i, query) for i, query in enumerate(queries) if query["split"] == "development"]
    tuning = []
    for alpha in (0, .25, .5, .75, 1):
        values = [retrieve(documents, query, dense_scores[i], "weighted", replace(settings, alpha=alpha))["metrics"]["ndcg_at_k"] for i, query in dev]
        tuning.append({"parameter": "alpha", "value": alpha, "dev_ndcg": float(np.mean(values))})
    for c in (1, 10, 30, 60, 100):
        values = [retrieve(documents, query, dense_scores[i], "rrf", replace(settings, c=c))["metrics"]["ndcg_at_k"] for i, query in dev]
        tuning.append({"parameter": "c", "value": c, "dev_ndcg": float(np.mean(values))})
    alpha = max([row for row in tuning if row["parameter"] == "alpha"], key=lambda row: row["dev_ndcg"])["value"]
    c = max([row for row in tuning if row["parameter"] == "c"], key=lambda row: row["dev_ndcg"])["value"]
    selected = replace(settings, alpha=alpha, c=c)
    rows, latency = [], []
    for i, query in enumerate(queries):
        for strategy in STRATEGIES:
            result = retrieve(documents, query, dense_scores[i], strategy, selected)
            # Include original-space cosine and shared diagnostic bookkeeping;
            # model loading and embedding are measured separately.
            for _ in range(2):
                retrieve(documents, query, cosine_scores(query_vectors[i], doc_vectors), strategy, selected)
            samples = []
            for repeat in range(repeats):
                start = time.perf_counter()
                retrieve(documents, query, cosine_scores(query_vectors[i], doc_vectors), strategy, selected)
                elapsed = (time.perf_counter() - start) * 1000
                samples.append(elapsed)
                latency.append({"query_id": query["query_id"], "strategy": strategy,
                                "repeat": repeat, "scored_pipeline_ms": elapsed})
            rows.append({"query_id": query["query_id"], "kind": query["kind"], "split": query["split"],
                         "strategy": strategy, **result["metrics"],
                         "ranking": " ".join(result["ranking"]),
                         "pipeline_p50_ms": float(np.median(samples)),
                         "pipeline_p95_ms": float(np.quantile(samples, .95))})
    return rows, latency, tuning, selected


def build_bundle(args):
    documents, queries = make_corpus(), make_queries()
    start = time.perf_counter()
    encoder = load_model(args.embedding_model, args.model_revision, args.model_cache, seed=args.seed)
    loading = time.perf_counter() - start
    start = time.perf_counter()
    vectors, max_tokens = encode(encoder, [doc["text"] for doc in documents] + [query["text"] for query in queries])
    encoding = time.perf_counter() - start
    doc_vectors, query_vectors = vectors[:len(documents)], vectors[len(documents):]
    pca = PCA(n_components=3, svd_solver="full").fit(doc_vectors)
    dense = np.array([cosine_scores(vector, doc_vectors) for vector in query_vectors])
    settings = Settings(top_k=args.top_k, candidate_k=args.candidate_k)
    evaluation, latency, tuning, selected = evaluate(documents, queries, dense, settings, 3 if args.quick else 15, doc_vectors, query_vectors)
    vocabulary = sorted({term for doc in documents for term in tokenize(doc["text"])})
    counts = np.array([[tokenize(doc["text"]).count(term) for term in vocabulary] for doc in documents])
    sensitivities = []
    for axis, values in (("top_k", [1, 3, 5, 10, 20]), ("candidate_k", [1, 3, 5, 10, 20, 40]), ("alpha", [0, .25, .5, .75, 1])):
        for value in values:
            config = replace(selected, **{axis: value})
            for strategy in ("dense", "sparse", "weighted", "rrf", "hybrid-post"):
                for i, query in enumerate(queries):
                    if query["split"] == "held-out":
                        result = retrieve(documents, query, dense[i], strategy, config)
                        sensitivities.append({"axis": axis, "value": value, "strategy": strategy,
                                              "query_id": query["query_id"], **result["metrics"]})
    fixture = {"documents": documents, "queries": queries}
    bundle = {
        **fixture, "dense": dense.tolist(), "projection": pca.transform(doc_vectors).tolist(),
        "query_projection": pca.transform(query_vectors).tolist(), "variance": pca.explained_variance_ratio_.tolist(),
        "vocabulary": vocabulary, "counts": counts.tolist(), "defaults": asdict(settings),
        "filters": DEFAULT_FILTERS, "evaluation": evaluation, "latency": latency,
        "sensitivities": sensitivities, "tuning": tuning, "selected": asdict(selected),
        "starvation": starvation(args.seed, trials=500 if args.quick else 5000, k=args.top_k),
        "record": {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "hypothesis": "Lexical and dense signals may complement or harm each other; eligible candidate depth controls both coverage and final ordering; independent filtering models can fail under rank correlation.",
                   "model": args.embedding_model, "revision": args.model_revision,
                   "encoder_method": "encode, shared encoder, no retrieval-specific prompts",
                   "dimensions": int(vectors.shape[1]), "token_limit": encoder.max_seq_length,
                   "max_input_tokens": max_tokens, "seed": args.seed, "cpu_threads": 1,
                   "default_model_seed": 83, "device": "cpu", "attention": "eager",
                   "model_loading_seconds": loading, "embedding_generation_seconds": encoding,
                   "fixture_sha256": sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
                   "versions": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "Pillow", "scikit-learn", "plotly", "scipy", "sentence-transformers", "torch", "transformers")},
                   "python": platform.python_version(), "platform": platform.platform(),
                   "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in [*TOPIC.glob("lab_*.*"), TOPIC / "visualization_lab.py", TOPIC / "from_scratch.py", TOPIC / "example.py"]},
                   "interpretation_candidate": "Inspect query-level errors and returned counts alongside metrics; author review required.",
                   "limitations": "Assistant-authored English synthetic fixture, template dependence, six development and six reserved queries (one unsupported), no independent judgments, no ANN, reranker, LLM or production authorization. Warm CPU timings include original-space cosine, both diagnostic score views, fusion and metric bookkeeping; exclude encoding; not optimized strategy or service latency."},
    }
    return bundle, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=(*MODULES, "all"), default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save", action="store_true", help="Explicit synonym for the default save behavior")
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--embedding-model", default=study.MODEL_ID)
    parser.add_argument("--model-revision", default=study.MODEL_REVISION)
    parser.add_argument("--model-cache", type=Path, default=study.MODEL_CACHE)
    parser.add_argument("--prepare-model", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    positive_integer(args.top_k, "top_k")
    positive_integer(args.candidate_k, "candidate_k")
    if args.embedding_model != study.MODEL_ID and args.model_revision == study.MODEL_REVISION:
        parser.error("provide --model-revision for an alternative embedding model")
    if args.prepare_model:
        print(load_model(args.embedding_model, args.model_revision, args.model_cache, prepare=True))
        return
    output = args.output_dir or TOPIC / "outputs" / ("visual_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("--output-dir must be empty; preserve dated records by choosing a new directory")
    print("Encoding real local model and measuring synthetic retrieval...", flush=True)
    bundle, vectors = build_bundle(args)
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(output / "embeddings.npz", embeddings=vectors)
    for key, filename in (("evaluation", "09_results.csv"), ("latency", "09_latency.csv"), ("sensitivities", "09_sensitivity.csv"), ("starvation", "08_simulation.csv")):
        pd.DataFrame(bundle[key]).to_csv(output / filename, index=False)
    from lab_render import render
    modules = MODULES if args.module == "all" else (args.module,)
    render(bundle, output, modules, quick=args.quick, gifs=not args.no_gif)
    manifest = {str(p.relative_to(output)): {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
                for p in output.rglob("*") if p.is_file()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest)} artifacts in {output}")
    print("Gallery:", output / "index.html")
    if args.show:
        webbrowser.open((output / "index.html").resolve().as_uri())


if __name__ == "__main__":
    main()
