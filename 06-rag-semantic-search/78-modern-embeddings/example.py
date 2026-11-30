"""CPU sentence embeddings versus a corpus-fitted TF-IDF baseline on synthetic text."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from from_scratch import normalize_rows, pairwise_scores, rank_scores


TOPIC = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_CACHE = TOPIC / "outputs" / "model-cache"
MODEL_FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
]
DOCUMENTS = [
    "Reduce cloud infrastructure expenses through resource optimization.",
    "Optimize BigQuery queries to lower processing costs.",
    "Deploy containerized applications using Cloud Run.",
    "Increase cloud infrastructure capacity during peak demand.",
    "A vector database stores and retrieves numerical embeddings.",
    "Regular physical exercise improves cardiovascular health.",
    "Machine learning models learn patterns from training data.",
]
QUERIES = [
    "How can I spend less money on cloud computing?",
    "Where can I store semantic vectors?",
    "How can I improve my physical fitness?",
]
DOCUMENT_IDS = [f"D{i + 1}" for i in range(len(DOCUMENTS))]


def lexical_scores(documents: list[str], queries: list[str]) -> np.ndarray:
    """Fit vocabulary/IDF on documents only; an OOV query returns zero scores."""
    for texts in (documents, queries):
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("documents and queries must contain nonempty strings")
    vectorizer = TfidfVectorizer(lowercase=True, norm="l2")
    document_vectors = vectorizer.fit_transform(documents)
    query_vectors = vectorizer.transform(queries)
    return cosine_similarity(query_vectors, document_vectors)


def model_snapshot(*, download: bool = False) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError('Install the canonical extra: python -m pip install -e ".[dev,nlp,embeddings]"') from error
    try:
        snapshot = Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE,
            allow_patterns=MODEL_FILES, local_files_only=not download, token=False,
        ))
    except OSError as error:
        raise RuntimeError("Pinned model unavailable; run example.py --prepare-model while online") from error
    missing = [name for name in MODEL_FILES if not (snapshot / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete model cache ({missing}); run example.py --prepare-model")
    return snapshot


def load_encoder():
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError('Install the canonical extra: python -m pip install -e ".[dev,nlp,embeddings]"') from error
    torch.set_num_threads(1)
    torch.manual_seed(78)
    torch.use_deterministic_algorithms(True)
    encoder = SentenceTransformer(
        str(model_snapshot()), device="cpu", local_files_only=True,
        trust_remote_code=False, token=False,
        model_kwargs={"attn_implementation": "eager"},
    )
    encoder.eval()
    if encoder.get_embedding_dimension() != 384 or encoder.max_seq_length != 256:
        raise RuntimeError("Pinned model configuration differs from the expected 384D/256-token contract")
    return encoder


def encode_texts(encoder, texts: list[str]) -> np.ndarray:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("texts must contain nonempty strings")
    # Reject truncation rather than silently embedding only an initial portion of a document.
    lengths = [len(encoder.tokenizer(text, truncation=False)["input_ids"]) for text in texts]
    if max(lengths) > encoder.max_seq_length:
        raise ValueError("Text exceeds the model token limit; chunk explicitly before encoding")
    vectors = encoder.encode(
        texts, batch_size=8, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=False,
    )
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise RuntimeError("Encoder returned an invalid embedding matrix")
    return vectors


def summarize_scores(scores: np.ndarray, k: int) -> list[dict]:
    order = rank_scores(scores, k)
    return [
        {"query_id": f"Q{i + 1}", "query": QUERIES[i],
         "ranking": [{"document_id": DOCUMENT_IDS[j], "score": float(scores[i, j])}
                     for j in row],
         "all_zero": bool(np.all(scores[i] == 0))}
        for i, row in enumerate(order)
    ]


def run_experiment(*, lexical_only: bool = False) -> dict:
    lexical = lexical_scores(DOCUMENTS, QUERIES)
    fixture = {"documents": DOCUMENTS, "queries": QUERIES, "document_ids": DOCUMENT_IDS}
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Dense and lexical representations can produce different rankings for paraphrases and distractors.",
        "configuration": {
            "data": "hand-authored synthetic English corpus; no external evaluation dataset",
            **fixture, "fixture_sha256": sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
            "tfidf": {"fit": "documents only", "lowercase": True, "norm": "l2",
                      "analyzer": "word", "ngram_range": [1, 1]},
            "top_k": 3, "tie_policy": "original document order for exact ties",
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scikit-learn": version("scikit-learn")},
        },
        "result": {"tfidf_scores": lexical.tolist(), "tfidf_top3": summarize_scores(lexical, 3)},
        "interpretation_candidate": "Inspect paraphrases and topical distractors before assigning relevance; score differences alone do not establish a winner.",
        "review_status": "author review required",
        "limitation": "Seven synthetic documents and three queries; no approved relevance judgments, benchmark, latency or production claim.",
    }
    if lexical_only:
        report["configuration"]["dense_execution"] = "not requested"
        return report
    encoder = load_encoder()
    d = encode_texts(encoder, DOCUMENTS)
    q = encode_texts(encoder, QUERIES)
    unit_q, unit_d = normalize_rows(q), normalize_rows(d)
    cosine = pairwise_scores(q, d)
    dot = pairwise_scores(unit_q, unit_d, "dot")
    euclidean = pairwise_scores(unit_q, unit_d, "euclidean")
    report["configuration"].update({
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": "cpu",
        "seed": 78, "torch_threads": 1, "batch_size": 8, "max_seq_length": 256,
        "encoding": "encode for both roles; this model has no query/document prefixes",
        "model_output_dtype": "float32", "score_dtype": "float64",
        "normalization": "model includes Normalize; explicit NumPy L2 normalization again before metric comparison",
        "attention": "eager", "truncation": "rejected", "trust_remote_code": False,
    })
    report["configuration"]["versions"].update({
        name: version(name) for name in ("torch", "sentence-transformers", "transformers", "tokenizers", "huggingface-hub")
    })
    report["result"].update({
        "document_shape": list(d.shape), "query_shape": list(q.shape),
        "encoder_document_norms": np.linalg.norm(d, axis=1).tolist(),
        "cosine_scores": cosine.tolist(), "dense_top3": summarize_scores(cosine, 3),
        "normalized_dot_max_absolute_error": float(np.max(np.abs(cosine - dot))),
        "unit_distance_identity_max_absolute_error": float(np.max(np.abs(euclidean ** 2 - 2 * (1 - cosine)))),
        "normalized_rankings_agree": bool(
            np.array_equal(rank_scores(cosine, 7), rank_scores(dot, 7)) and
            np.array_equal(rank_scores(cosine, 7), rank_scores(euclidean, 7, largest=False))
        ),
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-model", action="store_true", help="Explicitly download the pinned public model, then exit")
    actions.add_argument("--lexical-only", action="store_true", help="Run TF-IDF without loading the neural encoder")
    args = parser.parse_args()
    if args.prepare_model:
        print(model_snapshot(download=True))
        return
    report = run_experiment(lexical_only=args.lexical_only)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    output = TOPIC / "outputs" / ("run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
    print(serialized)
    print(f"Ignored execution record: {output}")


if __name__ == "__main__":
    main()
