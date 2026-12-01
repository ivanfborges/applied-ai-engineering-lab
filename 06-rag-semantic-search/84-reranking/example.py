"""Synthetic TF-IDF -> pinned cross-encoder -> MMR -> extractive context."""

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
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import (Span, evidence_coverage, extract_sentences, integer,
                          maximal_marginal_relevance, minmax_scores, ranking_metrics,
                          sentence_spans)


TOPIC = Path(__file__).resolve().parent
MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
# Shared pinned cache already used by Day 78; no import of its visual code.
MODEL_CACHE = TOPIC.parent / "78-modern-embeddings" / "outputs" / "model-cache"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


@dataclass(frozen=True)
class Document:
    id: str
    text: str


# Fictional procedural rules, not legal guidance or a public benchmark dataset.
DOCUMENTS = [
    Document("payment", "Environmental fine payment deadlines are 30 days. Payment does not file an administrative appeal."),
    Document("filing", "An administrative appeal against an environmental fine must be filed within 20 days of notification. The registry also stores inspection photographs."),
    Document("duplicate", "An administrative appeal against an environmental fine must be filed within 20 days of notification. The registry stores electronic copies."),
    Document("exception", "The appeal filing deadline may be extended only if a documented system outage prevents submission. An extension is not automatic. Registry staff archive daily reports."),
    Document("attachments", "Administrative appeals require a signed form and supporting documents. The environmental fine reference number belongs on the form."),
    Document("inspection", "Environmental inspection procedures require field reports. Inspectors classify the severity of each environmental violation."),
    Document("archive", "The government maintains an electronic document archive. Public archive opening hours vary by office."),
    Document("notice", "Notification of an environmental fine is delivered to the registered contact. Contact details must be current."),
]

QUERIES = [
    {"id": "deadline", "text": "What is the filing deadline and exception for an administrative appeal against an environmental fine?",
     "grades": {"payment": 0, "filing": 3, "duplicate": 3, "exception": 2, "attachments": 1, "inspection": 0, "archive": 0, "notice": 1},
     "facts": [("filing", 0), ("exception", 0), ("exception", 1)]},
    {"id": "requirements", "text": "Which form and supporting documents are required for an administrative appeal?",
     "grades": {"payment": 0, "filing": 0, "duplicate": 0, "exception": 0, "attachments": 3, "inspection": 0, "archive": 0, "notice": 0},
     "facts": [("attachments", 0)]},
]


def model_snapshot(cache: Path = MODEL_CACHE, *, download: bool = False) -> Path:
    from huggingface_hub import snapshot_download
    try:
        path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=cache,
                                     allow_patterns=MODEL_FILES, local_files_only=not download, token=False))
    except OSError as error:
        raise RuntimeError("Pinned reranker unavailable; run example.py --prepare-model with the same --model-cache") from error
    if any(not (path / name).is_file() for name in MODEL_FILES):
        raise RuntimeError("Incomplete pinned reranker cache; run example.py --prepare-model")
    return path


def load_reranker(cache: Path = MODEL_CACHE):
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
    torch.set_num_threads(1)
    torch.manual_seed(84)
    torch.use_deterministic_algorithms(True)
    model = CrossEncoder(str(model_snapshot(cache)), device="cpu", local_files_only=True,
                         trust_remote_code=False, token=False, max_length=512,
                         activation_fn=torch.nn.Identity(), model_kwargs={"attn_implementation": "eager"})
    model.eval()
    return model


def score_pairs(model, query: str, texts: list[str]) -> np.ndarray:
    if not isinstance(query, str) or not query.strip() or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("query and passages must be nonempty strings")
    if not texts:
        return np.empty(0)
    lengths = [len(model.tokenizer(query, text, truncation=False)["input_ids"]) for text in texts]
    if max(lengths) > 512:
        raise ValueError("Pair exceeds 512 tokens including special tokens; chunk explicitly rather than truncate silently")
    scores = np.asarray(model.predict([(query, text) for text in texts], batch_size=8,
                                      show_progress_bar=False, convert_to_numpy=True), dtype=float)
    if scores.shape != (len(texts),) or not np.isfinite(scores).all():
        raise RuntimeError("Reranker must return one finite logit per pair")
    return scores


def compressed_context(documents: list[Document], query: str, budget: int) -> list[Span]:
    integer(budget, "budget")
    retained = []
    remaining = budget
    for doc in documents:
        spans = extract_sentences(doc.id, doc.text, query, max_sentences=2, word_budget=remaining)
        retained.extend(spans)
        remaining -= sum(len(span.text.split()) for span in spans)
    return retained


def run(cache: Path = MODEL_CACHE, *, depths: tuple[int, ...] = (2, 5, 8), k: int = 3) -> dict:
    integer(k, "k", 1)
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("depths must be nonempty and distinct")
    for depth in depths:
        integer(depth, "depth", 1)
        if depth > len(DOCUMENTS):
            raise ValueError("depth cannot exceed the corpus size")
    model = load_reranker(cache)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([doc.text for doc in DOCUMENTS])
    by_id = {doc.id: doc for doc in DOCUMENTS}
    rows = []
    for query in QUERIES:
        scores = (matrix @ vectorizer.transform([query["text"]]).T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")
        required = [sentence_spans(doc_id, by_id[doc_id].text)[index] for doc_id, index in query["facts"]]
        for depth in depths:
            candidates = order[:depth]
            ids = [DOCUMENTS[i].id for i in candidates]
            logits = score_pairs(model, query["text"], [by_id[doc_id].text for doc_id in ids])
            reranked = [ids[i] for i in np.argsort(-logits, kind="stable")]
            candidate_recall = ranking_metrics(ids, query["grades"], depth)["recall"]
            for weight in (0.0, 0.5, 1.0):
                chosen = maximal_marginal_relevance(minmax_scores(logits), matrix[candidates].toarray(),
                                                    min(k, depth), weight)
                selected = [ids[i] for i in chosen]
                whole = [Span(doc_id, 0, len(by_id[doc_id].text), by_id[doc_id].text) for doc_id in selected]
                for budget in (25, 60):
                    spans = compressed_context([by_id[doc_id] for doc_id in selected], query["text"], budget)
                    rows.append({
                        "query": query["id"], "depth": depth, "k": k, "lambda": weight,
                        "word_budget": budget, "candidates": ids, "tfidf_scores": scores[candidates].tolist(),
                        "logits": logits.tolist(), "mmr_relevance": minmax_scores(logits).tolist(),
                        "reranked": reranked, "selected": selected, "candidate_recall": candidate_recall,
                        "initial_metrics": ranking_metrics(ids, query["grades"], k),
                        "reranked_metrics": ranking_metrics(reranked, query["grades"], k),
                        "selected_metrics": ranking_metrics(selected, query["grades"], k),
                        "whole_evidence_coverage": evidence_coverage(whole, required),
                        "compressed_evidence_coverage": evidence_coverage(spans, required),
                        "original_words": sum(len(span.text.split()) for span in whole),
                        "retained_words": sum(len(span.text.split()) for span in spans),
                        "spans": [asdict(span) for span in spans],
                    })
    inputs = {"documents": [asdict(doc) for doc in DOCUMENTS], "queries": QUERIES}
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Reranking may improve order within fixed candidates; MMR and lexical compression may sacrifice relevant evidence.",
        "config": {"synthetic": True, "model": MODEL_ID, "revision": MODEL_REVISION, "cpu_threads": 1,
                   "seed": 84, "batch_size": 8, "max_pair_tokens": 512, "activation": "identity logits",
                   "depths": list(depths), "k": k, "lambdas": [0, 0.5, 1], "word_budgets": [25, 60],
                   "redundancy": "TF-IDF cosine", "mmr_scaling": "candidate-pool min-max logits",
                   "input_sha256": sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()},
        "versions": {"python": platform.python_version(), **{name: version(name) for name in
                     ("numpy", "scikit-learn", "torch", "sentence-transformers", "transformers", "huggingface-hub")}},
        "inputs": inputs, "rows": rows,
        "interpretation_candidate": "Inspect candidate ceilings, order changes and lost exception spans; author review required.",
        "limitations": "Two hand-labeled synthetic queries; no held-out evaluation, LLM, factual verification, legal applicability or service latency measurement. Word budgets are not tokenizer budgets.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-model", action="store_true", help="Explicitly allow pinned public model download")
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs")
    args = parser.parse_args()
    if args.prepare_model:
        print(model_snapshot(args.model_cache, download=True))
        return
    record = run(args.model_cache)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = args.output_dir / f"reranking-{stamp}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(f"Synthetic diagnostic: {len(record['rows'])} configurations; {target}")
    for query_id in (query["id"] for query in QUERIES):
        for row in record["rows"]:
            if row["query"] == query_id and row["lambda"] == 0.5 and row["word_budget"] == 60:
                print(f"{query_id} K={row['depth']}: candidate recall={row['candidate_recall']:.3f}; "
                      f"nDCG@3 {row['initial_metrics']['ndcg']:.3f} -> {row['reranked_metrics']['ndcg']:.3f}; "
                      f"evidence whole/compressed={row['whole_evidence_coverage']:.3f}/{row['compressed_evidence_coverage']:.3f}")


if __name__ == "__main__":
    main()
