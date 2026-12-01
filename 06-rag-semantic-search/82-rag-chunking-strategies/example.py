"""Controlled synthetic chunking diagnostics; no dense encoder or LLM is used."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import boundary_ranges, integer, window_ranges


@dataclass(frozen=True)
class Document:
    document_id: str
    source: str
    version: str
    text: str

    def __post_init__(self):
        for value in asdict(self).values():
            if not isinstance(value, str) or not value.strip():
                raise ValueError("document fields must be nonblank strings")


@dataclass(frozen=True)
class Chunk:
    document_id: str
    source: str
    version: str
    start: int
    end: int
    text: str
    parent_id: str | None = None

    @property
    def chunk_id(self) -> str:
        digest = hashlib.sha256(self.text.encode()).hexdigest()[:12]
        return f"{self.document_id}:{self.version}:{self.start}:{self.end}:{digest}"


# Entirely authored fictional policies, not legal or operational guidance.
DOCUMENTS = (
    Document("penalties", "synthetic://orion/penalties", "v1",
             "Administrative penalties depend on violation severity. "
             "A penalty reduction of 30 percent applies to voluntary remediation. "
             "The reduction does not apply to repeat offenders.\n\n"
             "Payment receipts are archived by the finance office. "
             "Archived receipts include the transaction date and account identifier."),
    Document("appeals", "synthetic://orion/appeals", "v1",
             "Appeals must be submitted within 20 business days. "
             "The deadline begins after official notification. "
             "Late appeals are normally rejected.\n\n"
             "Appeal records remain available for five years. "
             "The records office provides copies on request."),
    Document("inspections", "synthetic://orion/inspections", "v1",
             "Inspectors record the location date and supporting evidence. "
             "Environmental inspections require a signed report. "
             "The report is stored in the inspection archive.\n\n"
             "Inspection schedules are published every Monday. "
             "Urgent inspections may occur outside the published schedule."),
    Document("permits", "synthetic://orion/permits", "v1",
             "Transport permits expire after twelve months. "
             "Permit renewal requires a current vehicle inspection certificate.\n\n"
             "Permit applications are processed by the transport office. "
             "Applicants receive a receipt after filing."),
)

# Exact quotes define gold positions independently of candidate chunk boundaries.
QUERIES = (
    ("rule-and-exception", "When does the penalty reduction apply and who is excluded?",
     "penalties", ("A penalty reduction of 30 percent applies to voluntary remediation.",
                   "The reduction does not apply to repeat offenders.")),
    ("exception", "Does the reduction apply to repeat offenders?", "penalties",
     ("The reduction does not apply to repeat offenders.",)),
    ("deadline", "What is the appeals deadline and when does it begin?", "appeals",
     ("Appeals must be submitted within 20 business days.",
      "The deadline begins after official notification.")),
    ("inspection", "What do inspectors record?", "inspections",
     ("Inspectors record the location date and supporting evidence.",)),
    ("renewal", "What certificate is required for permit renewal?", "permits",
     ("Permit renewal requires a current vehicle inspection certificate.",)),
    ("unsupported", "What is the inspection fee?", None, ()),
)


def make_chunk(doc: Document, start: int, end: int, parent_id: str | None = None) -> Chunk:
    words = doc.text.split()
    integer(start, "start")
    integer(end, "end", 1)
    if not start < end <= len(words):
        raise ValueError("chunk offsets must select a nonempty source range")
    return Chunk(doc.document_id, doc.source, doc.version, start, end,
                 " ".join(words[start:end]), parent_id)


def position_set(chunks: list[Chunk]) -> set[tuple[str, str, int]]:
    return {(c.document_id, c.version, i) for c in chunks for i in range(c.start, c.end)}


def evidence_positions(doc: Document, quotes: tuple[str, ...]) -> set[tuple[str, str, int]]:
    words = doc.text.split()
    spans = []
    for quote in quotes:
        target = quote.split()
        matches = [i for i in range(len(words) - len(target) + 1)
                   if words[i:i + len(target)] == target]
        if not target or len(matches) != 1:
            raise ValueError("each evidence quote must occur exactly once")
        spans.append(make_chunk(doc, matches[0], matches[0] + len(target)))
    return position_set(spans)


def coverage(chunks: list[Chunk], gold: set[tuple[str, str, int]]) -> dict:
    positions = position_set(chunks)
    raw_words = sum(c.end - c.start for c in chunks)
    hits = len(positions & gold)
    return {
        "evidence_recall": hits / len(gold) if gold else None,
        "context_precision": hits / len(positions) if positions else None,
        "unique_words": len(positions), "body_words": raw_words,
        "repeated_words": raw_words - len(positions),
        "complete_evidence": gold <= positions if gold else None,
    }


def pack_context(candidates: list[Chunk], budget: int) -> tuple[list[Chunk], list[str]]:
    """Greedy whole-unit packing; skip oversized units, preserve ranked order."""
    integer(budget, "budget", 1)
    selected, skipped = [], []
    seen = set()
    used = 0
    for chunk in candidates:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        length = chunk.end - chunk.start
        if used + length > budget:
            skipped.append(chunk.chunk_id)
            continue
        selected.append(chunk)
        used += length
    return selected, skipped


class Study:
    def __init__(self, documents: tuple[Document, ...] = DOCUMENTS):
        if not documents or len({d.document_id for d in documents}) != len(documents):
            raise ValueError("documents must be nonempty with unique IDs")
        self.documents = {d.document_id: d for d in documents}
        # Freeze vocabulary and IDF across every segmentation configuration.
        self.vectorizer = TfidfVectorizer(norm="l2", smooth_idf=True, stop_words="english")
        self.vectorizer.fit([d.text for d in documents])
        self.parents = {}
        for doc in documents:
            start = 0
            for paragraph in re.split(r"\n\s*\n", doc.text.strip()):
                end = start + len(paragraph.split())
                if end > start:
                    parent = make_chunk(doc, start, end)
                    self.parents[parent.chunk_id] = parent
                start = end

    def chunks(self, strategy: str, size: int = 16, overlap: int = 0,
               threshold: float = 0.7) -> list[Chunk]:
        window_ranges(0, size, overlap)
        if strategy not in {"fixed", "structure", "parent-child", "lexical"}:
            raise ValueError("unknown strategy")
        result = []
        for doc in self.documents.values():
            if strategy == "fixed":
                result.extend(make_chunk(doc, a, b) for a, b in
                              window_ranges(len(doc.text.split()), size, overlap))
                continue
            if strategy == "lexical":
                words = doc.text.split()
                ends = [i + 1 for i, word in enumerate(words) if word.endswith((".", "!", "?"))]
                if not ends or ends[-1] != len(words):
                    ends.append(len(words))
                starts = [0] + ends[:-1]
                sentences = [" ".join(words[a:b]) for a, b in zip(starts, ends)]
                vectors = self.vectorizer.transform(sentences).toarray()
                groups = boundary_ranges(vectors, threshold, min_units=1, max_units=3)
                for a, b in groups:
                    start, end = starts[a], ends[b - 1]
                    result.extend(make_chunk(doc, start + x, start + y)
                                  for x, y in window_ranges(end - start, size))
                continue
            for parent in self.parents.values():
                if parent.document_id == doc.document_id:
                    result.extend(make_chunk(doc, parent.start + a, parent.start + b,
                                             parent.chunk_id) for a, b in
                                  window_ranges(parent.end - parent.start, size, overlap))
        return result

    def expand(self, hits: list[Chunk]) -> list[Chunk]:
        result = []
        seen = set()
        for child in hits:
            parent = self.parents.get(child.parent_id)
            if parent is None:
                raise ValueError("unresolved parent reference")
            if (child.document_id, child.version, child.source) != (
                parent.document_id, parent.version, parent.source
            ) or not parent.start <= child.start < child.end <= parent.end:
                raise ValueError("child provenance must match its parent")
            if parent.chunk_id not in seen:
                result.append(parent)
                seen.add(parent.chunk_id)
        return result

    def search(self, chunks: list[Chunk], query: str, top_k: int) -> tuple[list[Chunk], list[float]]:
        integer(top_k, "top_k", 1)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonblank")
        if not chunks:
            raise ValueError("at least one chunk is required")
        matrix = self.vectorizer.transform([c.text for c in chunks])
        scores = (matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].chunk_id))
        order = [i for i in order if scores[i] > 0][:top_k]
        return [chunks[i] for i in order], [float(scores[i]) for i in order]


CONFIGURATIONS = (
    ("fixed-8-0", "fixed", 8, 0, 0.7),
    ("fixed-8-4", "fixed", 8, 4, 0.7),
    ("fixed-16-0", "fixed", 16, 0, 0.7),
    ("fixed-16-4", "fixed", 16, 4, 0.7),
    ("fixed-32-0", "fixed", 32, 0, 0.7),
    ("structure-32", "structure", 32, 0, 0.7),
    ("children-8-0", "structure", 8, 0, 0.7),
    ("parent-child-8-0", "parent-child", 8, 0, 0.7),
    ("lexical-0.5", "lexical", 32, 0, 0.5),
    ("lexical-0.9", "lexical", 32, 0, 0.9),
)


def run_study(top_k: int = 3, budget: int = 40) -> dict:
    integer(top_k, "top_k", 1)
    integer(budget, "budget", 1)
    study = Study()
    results = []
    for name, strategy, size, overlap, threshold in CONFIGURATIONS:
        chunks = study.chunks(strategy, size, overlap, threshold)
        cases = []
        for case_id, question, doc_id, quotes in QUERIES:
            gold = evidence_positions(study.documents[doc_id], quotes) if doc_id else set()
            hits, scores = study.search(chunks, question, top_k)
            candidates = study.expand(hits) if strategy == "parent-child" else hits
            context, skipped = pack_context(candidates, budget)
            cases.append({
                "case": case_id, "question": question, "answerable": bool(gold),
                "gold_positions": sorted(gold), "retrieval": coverage(hits, gold),
                "context": coverage(context, gold),
                "hits": [{"score": score, **asdict(chunk), "chunk_id": chunk.chunk_id}
                         for chunk, score in zip(hits, scores)],
                "selected_context": [asdict(c) for c in context], "skipped_budget": skipped,
            })
        answerable = [c for c in cases if c["answerable"]]
        indexed_words = sum(c.end - c.start for c in chunks)
        results.append({
            "name": name, "strategy": strategy, "size": size, "overlap": overlap,
            "threshold": threshold if strategy == "lexical" else None,
            "index_chunks": len(chunks), "indexed_words": indexed_words,
            "index_amplification": indexed_words / sum(len(d.text.split()) for d in DOCUMENTS),
            "mean_evidence_recall": float(np.mean([c["context"]["evidence_recall"] for c in answerable])),
            "mean_context_precision": float(np.mean([c["context"]["context_precision"] or 0.0 for c in answerable])),
            "complete_cases": sum(c["context"]["complete_evidence"] for c in answerable),
            "cases": cases,
        })
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data": "authored synthetic fictional policies; no external dataset",
        "hypothesis": "Segmentation and parent expansion change evidence coverage and redundancy under one body-word cap.",
        "configuration": {"top_k": top_k, "context_body_words": budget,
                          "representation": "document-fitted TF-IDF; english stopwords; L2; smooth IDF",
                          "tie_break": "chunk_id ascending", "seed": "none; no randomized steps"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
        "documents": [asdict(d) for d in DOCUMENTS],
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("example.py", "from_scratch.py")},
        "interpretation_candidate": "Inspect matched child-only/parent expansion and size/overlap controls; no universal winner implied. Author review required.",
        "limitations": "Five answerable diagnostics and one unsupported query; words not model tokens; lexical vectors; no LLM, latency or production benchmark.",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--context-words", type=int, default=40)
    parser.add_argument("--output", type=Path, help="Optional new JSON record; existing files are preserved")
    args = parser.parse_args()
    try:
        report = run_study(args.top_k, args.context_words)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        print("Synthetic diagnostics; author interpretation review required")
        print("configuration       chunks indexed  recall precision complete/5")
        for result in report["results"]:
            print(f"{result['name']:20} {result['index_chunks']:4} {result['indexed_words']:7} "
                  f"{result['mean_evidence_recall']:.3f} {result['mean_context_precision']:.3f} "
                  f"{result['complete_cases']}/5")
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
