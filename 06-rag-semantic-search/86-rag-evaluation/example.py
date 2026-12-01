"""Replay synthetic annotated responses; no retriever, generator or LLM judge."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import (
    claim_labels, context_precision, coverage, faithfulness, precision_at_k, unique_ids,
)

TOPIC = Path(__file__).resolve().parent
DATA = TOPIC / "data"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: empty dataset")
    return rows


def _text(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")


def validate_dataset(corpus: dict, golden: list[dict], responses: list[dict]) -> None:
    """Validate the bounded fixture contract, including references and versions."""
    try:
        _text(corpus["version"], "corpus version")
        claims, documents = corpus["claims"], corpus["documents"]
        if not isinstance(claims, dict) or not claims or not isinstance(documents, dict) or not documents:
            raise ValueError("claims and documents must be nonempty mappings")
        unique_ids(list(claims), "claim catalog")
        unique_ids(list(documents), "document catalog")
        for text in claims.values():
            _text(text, "claim text")
        for document in documents.values():
            _text(document["text"], "document text")
            support = unique_ids(document["supports"], "supports")
            contradiction = unique_ids(document["contradicts"], "contradicts")
            if (support | contradiction) - claims.keys() or support & contradiction:
                raise ValueError("invalid document claim annotations")
        if not golden or not responses:
            raise ValueError("golden cases and responses must be nonempty")
        unique_ids([row["question_id"] for row in golden], "question IDs")
        unique_ids([row["scenario_id"] for row in responses], "scenario IDs")
        questions = {row["question_id"]: row for row in golden}
        for row in golden:
            for field in ("question", "reference_answer", "category", "annotation_notes"):
                _text(row[field], field)
            if row["corpus_version"] != corpus["version"] or row["dataset_version"] != "synthetic-v1":
                raise ValueError("dataset/corpus version mismatch")
            if row["split"] != "educational_fixture" or type(row["answerable"]) is not bool:
                raise ValueError("invalid split or answerability")
            required = unique_ids(row["reference_claims"], "reference claims")
            relevant = unique_ids(row["relevant_ids"], "relevant IDs")
            if required - claims.keys() or relevant - documents.keys():
                raise ValueError("unknown gold claim/document ID")
            if row["answerable"] != bool(required) or row["answerable"] != bool(relevant):
                raise ValueError("answerability must agree with required evidence")
            supported = {claim for doc in relevant for claim in documents[doc]["supports"]}
            if required - supported:
                raise ValueError("gold evidence does not cover reference claims")
        for row in responses:
            question = questions[row["question_id"]]
            _text(row["answer"], "answer")
            retrieved = unique_ids(row["retrieved_ids"], "retrieved IDs")
            generated = unique_ids(row["claim_ids"], "generated claims")
            if retrieved - documents.keys() or generated - claims.keys():
                raise ValueError("unknown response claim/document ID")
            unique_ids(row["reverse_questions"], "reverse questions")
            if type(row["abstained"]) is not bool or (row["abstained"] and generated):
                raise ValueError("abstention must be boolean and contain no factual claims")
            if row["corpus_version"] != question["corpus_version"]:
                raise ValueError("response corpus version mismatch")
    except (KeyError, TypeError) as error:
        raise ValueError(f"malformed evaluation fixture: {error}") from error


def relevance_proxy(question: str, reverse_questions: list[str], vectorizer) -> float | None:
    """Manually supplied reverse questions + frozen lexical vectors, not Ragas."""
    _text(question, "question")
    unique_ids(reverse_questions, "reverse questions")
    if not reverse_questions:
        return None
    vectors = vectorizer.transform([question, *reverse_questions])
    if any(value == 0 for value in vectors.getnnz(axis=1)):
        return None
    return float((vectors[1:] @ vectors[0].T).toarray().mean())


def evaluate(corpus: dict, golden: list[dict], responses: list[dict]) -> list[dict]:
    validate_dataset(corpus, golden, responses)
    documents = corpus["documents"]
    # Fit on source text only: candidate responses never change the vocabulary/IDF.
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 1), norm="l2")
    vectorizer.fit([doc["text"] for doc in documents.values()])
    questions = {row["question_id"]: row for row in golden}
    results = []
    for response in responses:
        question = questions[response["question_id"]]
        retrieved = response["retrieved_ids"]
        supported = sorted({c for doc in retrieved for c in documents[doc]["supports"]})
        contradicted = sorted({c for doc in retrieved for c in documents[doc]["contradicts"]})
        labels = claim_labels(response["claim_ids"], supported, contradicted)
        evidence_labels = claim_labels(question["reference_claims"], supported, contradicted)
        relevance = [int(doc in question["relevant_ids"]) for doc in retrieved]
        metrics = {
            "precision_at_k": precision_at_k(relevance),
            "context_precision": context_precision(relevance),
            "context_recall_ids": coverage(retrieved, question["relevant_ids"]),
            "context_recall_claims": faithfulness(evidence_labels),
            "faithfulness": faithfulness(labels),
            "answer_completeness": coverage(response["claim_ids"], question["reference_claims"]),
            "answer_relevance_tfidf_proxy": relevance_proxy(
                question["question"], response["reverse_questions"], vectorizer
            ),
            "abstention_policy_match": float(response["abstained"] == (not question["answerable"])),
        }
        results.append({
            "scenario_id": response["scenario_id"], "question_id": response["question_id"],
            "category": question["category"], "retrieved_ids": retrieved,
            "answer": response["answer"], "claim_ids": response["claim_ids"],
            "claim_labels": labels, "reference_evidence_labels": evidence_labels,
            "metrics": metrics,
        })
    return results


def summarize(rows: list[dict]) -> dict:
    """Descriptive scenario means with explicit defined counts, not system quality."""
    summary = {}
    for metric in rows[0]["metrics"]:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        summary[metric] = {"mean": mean(values) if values else None,
                           "defined": len(values), "total": len(rows)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs")
    args = parser.parse_args()
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    golden = read_jsonl(DATA / "golden_dataset.jsonl")
    responses = read_jsonl(DATA / "responses.jsonl")
    rows = evaluate(corpus, golden, responses)
    now = datetime.now(timezone.utc)
    inputs = [DATA / name for name in ("corpus.json", "golden_dataset.jsonl", "responses.jsonl")]
    report = {
        "created_utc": now.isoformat(), "synthetic": True,
        "dataset_version": "synthetic-v1", "corpus_version": corpus["version"],
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "code_sha256": {name: hashlib.sha256((TOPIC / name).read_bytes()).hexdigest()
                        for name in ("example.py", "from_scratch.py")},
        "hypothesis": "Ordering, evidence coverage and generated claims change different metrics.",
        "configuration": {"retrieval": "fixed annotated rankings", "generation": "fixed authored responses",
                          "judge": "explicit AI-assisted claim annotations, author review required",
                          "tfidf": "source-only fit; lowercase, default token pattern, unigrams, L2",
                          "seed": "not applicable: no random sampling"},
        "results": rows, "scenario_summary": summarize(rows),
        "interpretation_candidate": "Inspect paired controls; faithfulness alone cannot establish completeness or correctness. Author review required.",
        "limitations": "Small constructed cases, no held-out estimate, no automatic entailment, LLM, latency or cost measurement.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / f"evaluation-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    for row in rows:
        values = " ".join(f"{key}={value:.3f}" if value is not None else f"{key}=undefined"
                          for key, value in row["metrics"].items())
        print(f"{row['scenario_id']}: {values}")
    print(f"Synthetic diagnostic saved to {destination}")


if __name__ == "__main__":
    main()
