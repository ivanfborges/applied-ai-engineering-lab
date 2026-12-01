"""Dense/BM25/RRF diagnostics on synthetic text, with local-only CPU inference."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from from_scratch import (bm25_scores, cosine_scores, positive_integer,
                          reciprocal_rank_fusion, retrieval_metrics, top_k, validate_ids)


TOPIC = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Reuse the pinned cache already prepared by Day 78 and the canonical CI setup.
MODEL_CACHE = TOPIC.parent / "78-modern-embeddings" / "outputs" / "model-cache"
MODEL_FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
]


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    tenant: str = "alpha"
    jurisdiction: str = "region-a"
    status: str = "active"


@dataclass(frozen=True)
class Policy:
    tenant: str = "alpha"
    jurisdiction: str = "region-a"
    status: str = "active"


DOCUMENTS = [
    Document("D1", "A sanctioned party can contest a decision by submitting a formal objection to the review board."),
    Document("D2", "To appeal an environmental fine, file an administrative appeal using the review procedure."),
    Document("D3", "Annual statistics count environmental fines and penalty revenue. This report contains no appeal procedure."),
    Document("D4", "ERR-417 means the document parser rejected the input encoding. Convert the file to UTF-8 and retry."),
    Document("D5", "ERR-418 means the document parser found an unsupported format. Export a supported file type."),
    Document("D6", "Protecting wildlife requires preserving habitats and restoring damaged ecosystems."),
    Document("D7", "Back up the database before a schema migration and verify that restoration succeeds."),
    Document("D8", "Appeal an environmental fine by filing an administrative appeal. ERR-417 input encoding repair.", tenant="beta"),
    Document("D9", "Appeal an environmental fine by filing an administrative appeal.", jurisdiction="region-b"),
    Document("D10", "Appeal an environmental fine by filing an administrative appeal.", status="retired"),
]
# Synthetic judgments authored for this demonstration by the assistant, pending review.
QUERIES = [
    {"id": "Q1", "kind": "paraphrase", "text": "How do I challenge a sanction?", "relevant": ["D1", "D2"]},
    {"id": "Q2", "kind": "identifier", "text": "ERR-417", "relevant": ["D4"]},
    {"id": "Q3", "kind": "lexical", "text": "How can I appeal an environmental fine?", "relevant": ["D1", "D2"]},
    {"id": "Q4", "kind": "conceptual", "text": "How can I protect biodiversity?", "relevant": ["D6"]},
    {"id": "Q5", "kind": "unsupported", "text": "What is the orbital period of Neptune?", "relevant": []},
]


def eligible_ids(documents: list[Document], policy: Policy) -> set[str]:
    validate_ids([doc.id for doc in documents])
    if any(not isinstance(value, str) or not value.strip() for value in asdict(policy).values()):
        raise ValueError("policy fields must be nonempty strings")
    return {doc.id for doc in documents if (doc.tenant, doc.jurisdiction, doc.status)
            == (policy.tenant, policy.jurisdiction, policy.status)}


def model_snapshot(cache: Path = MODEL_CACHE, *, download: bool = False) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
    try:
        snapshot = Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=cache,
            allow_patterns=MODEL_FILES, local_files_only=not download, token=False,
        ))
    except OSError as error:
        raise RuntimeError("Pinned model unavailable; run example.py --prepare-model while online with the same --model-cache") from error
    if any(not (snapshot / name).is_file() for name in MODEL_FILES):
        raise RuntimeError("Incomplete pinned cache; run example.py --prepare-model with the same --model-cache")
    return snapshot


def load_encoder(cache: Path = MODEL_CACHE):
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
    torch.set_num_threads(1)
    torch.manual_seed(83)
    torch.use_deterministic_algorithms(True)
    encoder = SentenceTransformer(
        str(model_snapshot(cache)), device="cpu", local_files_only=True,
        trust_remote_code=False, token=False,
        model_kwargs={"attn_implementation": "eager"},
    )
    encoder.eval()
    if encoder.get_embedding_dimension() != 384 or encoder.max_seq_length != 256:
        raise RuntimeError("Pinned encoder must have 384 dimensions and a 256-token limit")
    return encoder


def encode_texts(encoder, texts: list[str]) -> np.ndarray:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("texts must contain nonempty strings")
    lengths = [len(encoder.tokenizer(text, truncation=False)["input_ids"]) for text in texts]
    if max(lengths) > encoder.max_seq_length:
        raise ValueError("Text exceeds the token limit; chunk explicitly before encoding")
    vectors = np.asarray(encoder.encode(
        texts, batch_size=8, show_progress_bar=False, convert_to_numpy=True,
        normalize_embeddings=True,
    ), dtype=np.float64)
    if (vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)):
        raise RuntimeError("Encoder must return finite unit-normalized 384D rows")
    return vectors


def compare_rankings(query: str, documents: list[Document], dense: np.ndarray,
                     relevant: set[str], *, policy: Policy = Policy(),
                     depth: int = 3, k: int = 2, c: float = 60) -> dict:
    positive_integer(depth, "depth")
    positive_integer(k, "k")
    ids = [doc.id for doc in documents]
    eligible = eligible_ids(documents, policy)
    sparse = bm25_scores(query, [doc.text for doc in documents])
    candidates = {
        "dense": top_k(ids, dense, depth, eligible=eligible),
        "sparse": top_k(ids, sparse, depth, eligible=eligible, positive_only=True),
    }
    fused = reciprocal_rank_fusion([[doc_id for doc_id, _ in pairs] for pairs in candidates.values()], c=c)
    result = {}
    for name, pairs in {**candidates, "hybrid": fused}.items():
        ranking = [doc_id for doc_id, _ in pairs]
        metrics = retrieval_metrics(ranking, relevant, eligible, k)
        result[name] = {
            "candidates": [{"id": doc_id, "score": score} for doc_id, score in pairs],
            "returned": ranking[:k], "metrics": metrics,
            "candidate_recall": len(set(ranking) & relevant) / len(relevant) if relevant else None,
        }
    return result


def filtering_control() -> dict:
    """Hold scores fixed to isolate ranking-before-filtering candidate loss."""
    ids = ["foreign", "retired", "valid-a", "valid-b"]
    scores = np.array([0.99, 0.98, 0.80, 0.70])
    eligible = {"valid-a", "valid-b"}
    pre = [doc_id for doc_id, _ in top_k(ids, scores, 2, eligible=eligible)]
    post = [doc_id for doc_id, _ in top_k(ids, scores, 2) if doc_id in eligible]
    return {"ids": ids, "scores": scores.tolist(), "eligible": sorted(eligible),
            "k": 2, "pre_filter": pre, "post_filter": post,
            "limitation": "Constructed fixed scores, not an ANN or semantic relevance measurement"}


def run(cache: Path = MODEL_CACHE, *, depths: tuple[int, ...] = (1, 3, 6),
        k: int = 2) -> dict:
    positive_integer(k, "k")
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("depths must be nonempty and distinct")
    for depth in depths:
        positive_integer(depth, "depth")
    encoder = load_encoder(cache)
    texts = [doc.text for doc in DOCUMENTS] + [query["text"] for query in QUERIES]
    vectors = encode_texts(encoder, texts)
    document_vectors = vectors[:len(DOCUMENTS)]
    query_vectors = vectors[len(DOCUMENTS):]
    rows = []
    summaries = []
    for depth in depths:
        for query, vector in zip(QUERIES, query_vectors):
            results = compare_rankings(query["text"], DOCUMENTS,
                                       cosine_scores(vector, document_vectors),
                                       set(query["relevant"]), depth=depth, k=k)
            rows.append({"depth": depth, "query_id": query["id"], "results": results})
        group = [row for row in rows if row["depth"] == depth]
        for strategy in ("dense", "sparse", "hybrid"):
            answerable = [row["results"][strategy] for row in group
                          if row["results"][strategy]["metrics"]["recall_at_k"] is not None]
            summaries.append({"depth": depth, "strategy": strategy,
                              "answerable_queries": len(answerable),
                              **{metric: float(np.mean([item["metrics"][metric] for item in answerable]))
                                 for metric in ("precision_at_k", "recall_at_k", "rr_at_k")},
                              "candidate_recall": float(np.mean([item["candidate_recall"] for item in answerable]))})
    fixture = {"documents": [asdict(doc) for doc in DOCUMENTS], "queries": QUERIES}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Lexical and semantic rankings may be complementary; RRF need not outperform either. Deeper lists may improve candidate coverage without improving final ranking.",
        "configuration": {"model": MODEL_ID, "revision": MODEL_REVISION,
                          "dimensions": 384, "token_limit": 256, "device": "cpu",
                          "seed": 83, "threads": 1, "attention": "eager",
                          "encoder_method": "encode, normalized", "bm25_k1": 1.5,
                          "bm25_b": 0.75, "rrf_c": 60, "depths": list(depths), "k": k,
                          "policy": asdict(Policy()), "bm25_statistics": "full synthetic corpus",
                          "sparse_candidates": "positive BM25 scores only",
                          "model_cache": str(cache.resolve())},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: version(name) for name in
                                     ("numpy", "torch", "sentence-transformers", "transformers", "huggingface-hub")}},
        "source_sha256": {name: sha256((TOPIC / name).read_bytes()).hexdigest()
                          for name in ("example.py", "from_scratch.py")},
        "fixture_sha256": sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
        "synthetic_fixture": fixture, "eligible_ids": sorted(eligible_ids(DOCUMENTS, Policy())),
        "rows": rows, "summary": summaries, "filtering_control": filtering_control(),
        "interpretation_candidate": "Inspect per-query failures and candidate versus final recall before inferring complementarity; author review required.",
        "limitations": "Ten synthetic English documents, four answerable diagnostics and one unsupported query; assistant-authored judgments pending review; no held-out evaluation or tuning, ANN, reranker, LLM, latency, cost or production authorization test.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--prepare-model", action="store_true", help="Explicitly allow downloading pinned public model files, then exit")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 3, 6])
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    if args.prepare_model:
        print(model_snapshot(args.model_cache, download=True))
        return
    record = run(args.model_cache, depths=tuple(args.depths), k=args.k)
    output = TOPIC / "outputs" / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(record["summary"], indent=2))
    print(f"Ignored run record: {output}")


if __name__ == "__main__":
    main()
