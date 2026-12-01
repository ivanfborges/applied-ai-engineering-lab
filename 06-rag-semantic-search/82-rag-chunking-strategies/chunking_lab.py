"""Shared, offline educational corpus, segmentation, retrieval and measurement core."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from functools import lru_cache
import json
import math
import platform
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from example import Document, Chunk, coverage, evidence_positions, pack_context, position_set
from from_scratch import adjacent_distances, integer, window_ranges


TOPIC = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = ("config.json", "config_sentence_transformers.json", "modules.json",
               "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
DEFAULT_CACHE = TOPIC.parent / "78-modern-embeddings/outputs/model-cache"
STRATEGIES = ("fixed", "overlap", "recursive", "structure", "semantic", "parent-child")


@dataclass(frozen=True)
class LabDocument(Document):
    topic: str = "Unspecified"
    department: str = "general"
    access_group: str = "public"
    effective_date: str = "2026-01-01"
    document_type: str = "policy"

    def __post_init__(self):
        # Splitters accept empty sources; the analytical study keeps its stricter contract.
        for key, value in asdict(self).items():
            if not isinstance(value, str) or (key != "text" and not value.strip()):
                raise ValueError("document metadata must be nonblank strings; text must be a string")


@dataclass(frozen=True)
class LabChunk(Chunk):
    section_heading: str = ""
    metadata: tuple[tuple[str, str], ...] = ()
    boundary_reason: str = "window"


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    kind: str
    evidence: tuple[tuple[str, str], ...]


RULE = "An administrative penalty reduction of 30 percent may apply to voluntary remediation."
EXCEPTION = "The reduction does not apply to repeat offenders."
DOMAINS = (
    ("penalties", "Administrative penalties", "legal", RULE + " " + EXCEPTION,
     "Penalty severity depends on documented harm and the remediation history."
     " Compliance reviewers distinguish a reduction in the penalty from an appeal of the decision."),
    ("environment", "Environmental inspections", "environment",
     "Environmental inspectors must record the location date and supporting evidence.",
     "Water sampling requires a traceable container and a signed field record."
     " An emergency spill investigation can proceed before the routine inspection schedule."),
    ("appeals", "Legal appeals", "legal",
     "Appeals must be filed within 20 business days after official notification.",
     "The appeals clerk records the notification date and preserves the original filing."
     " A late appeal requires a separately documented procedural exception."),
    ("cloud", "Cloud computing", "platform",
     "Cloud services scale container instances when incoming request traffic increases.",
     "A deployment revision receives traffic through an explicit routing policy."
     " A service account identifies a workload while a billing account pays for resources."),
    ("learning", "Machine learning", "research",
     "Decision trees recursively partition feature spaces to predict labels.",
     "Model validation separates training observations from held out examples."
     " A decision boundary is a property of the fitted predictor rather than a legal ruling."),
    ("governance", "Data governance", "data",
     "Data owners approve access requests before sensitive records are released.",
     "Data stewards document field definitions ownership retention and quality checks."
     " A catalog entry describes a dataset while the underlying store enforces access."),
    ("finance", "Financial compliance", "finance",
     "Financial transaction evidence must be retained for seven years.",
     "An audit trail links approvals ledger entries and the reconciliation record."
     " A credit balance describes an account and does not represent environmental credits."),
)


def synthetic_corpus() -> tuple[tuple[LabDocument, ...], tuple[Query, ...]]:
    """Authored templates deliberately repeat background text; no external dataset."""
    documents = []
    for doc_id, topic, department, rule, background in DOMAINS:
        sections = []
        for number, heading in enumerate(("Rules and exceptions", "Definitions and scope",
                                           "Evidence and records", "Related operations")):
            paragraphs = []
            if number == 0:
                paragraphs.append(rule)
            if number == 1:
                paragraphs.append(f"Definition: {topic.lower()} records describe the scope of this fictional policy. "
                                  "The definition applies to records and does not grant permission to release them.")
            for cycle in range(3):
                paragraphs.append(
                    background + f" The {department} department maintains register {number + 1} review {cycle + 1}. "
                    f"This {heading.lower()} section records the responsible reviewer the revision date and the decision basis. "
                    "Reviewers compare the original evidence with the current record before closing the case. "
                    "Unresolved questions remain attached to the source record for a later documented review."
                )
            if number == 3:
                other = DOMAINS[(number + len(documents)) % len(DOMAINS)]
                paragraphs.append(f"Cross-domain comparison: {other[4]}")
            sections.append("# " + heading + "\n\n" + "\n\n".join(paragraphs))
        documents.append(LabDocument(doc_id, f"synthetic://atlas/{doc_id}", "v2",
                                     "\n\n".join(sections), topic, department))
    current = documents[0]
    documents.append(replace(current, document_id="penalties-old", version="v1",
                             effective_date="2024-01-01", text=current.text.replace("30 percent", "10 percent")))
    documents.append(replace(current, document_id="penalties-private", access_group="restricted",
                             document_type="internal memo", department="investigations",
                             text=current.text.replace("30 percent", "45 percent")))
    queries = (
        Query("rule", "What penalty reduction may apply to voluntary remediation?", "conditional", (("penalties", RULE),)),
        Query("exception", "Can repeat offenders receive the reduction?", "exception", (("penalties", EXCEPTION),)),
        Query("rule-exception", "Explain the administrative penalty reduction and its exception for repeat offenders.",
              "multi-evidence", (("penalties", RULE), ("penalties", EXCEPTION))),
        Query("paraphrase", "Can recurring violators receive a discount for fixing damage?", "paraphrased",
              (("penalties", RULE), ("penalties", EXCEPTION))),
        Query("appeal", "What is the appeal filing deadline after notification?", "atomic", (("appeals", DOMAINS[2][3]),)),
        Query("inspect", "What evidence do environmental inspectors record?", "atomic", (("environment", DOMAINS[1][3]),)),
        Query("scale", "When do cloud services scale container instances?", "conditional", (("cloud", DOMAINS[3][3]),)),
        Query("owner", "Who approves access before sensitive records are released?", "atomic", (("governance", DOMAINS[5][3]),)),
        Query("retention", "How many years must financial transaction evidence be retained?", "atomic", (("finance", DOMAINS[6][3]),)),
        Query("fee", "What is the inspection fee in dollars?", "unanswerable", ()),
    )
    return tuple(documents), queries


class Representation:
    """Frozen document-fitted TF-IDF, or local-only pinned dense encoding with caching."""
    def __init__(self, documents, mode="tfidf", cache_dir=DEFAULT_CACHE):
        if mode not in ("tfidf", "dense"):
            raise ValueError("embedding must be tfidf or dense")
        self.mode = mode
        self.cache = {}
        self.token_lengths = {}
        self.vectorizer = None
        self.model = None
        if mode == "tfidf":
            self.vectorizer = TfidfVectorizer(norm="l2", stop_words="english", smooth_idf=True)
            self.vectorizer.fit([d.text for d in documents])
            self.dimension = len(self.vectorizer.vocabulary_)
        else:
            try:
                import torch
                from huggingface_hub import snapshot_download
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
            try:
                snapshot = snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                             cache_dir=cache_dir, allow_patterns=list(MODEL_FILES),
                                             local_files_only=True, token=False)
            except OSError as error:
                raise RuntimeError("Pinned dense model missing. Run visualize_chunking.py --prepare-model explicitly while online.") from error
            torch.set_num_threads(1)
            torch.manual_seed(82)
            self.model = SentenceTransformer(snapshot, device="cpu", local_files_only=True,
                                             trust_remote_code=False, token=False,
                                             model_kwargs={"attn_implementation": "eager"})
            self.model.eval()
            self.dimension = self.model.get_embedding_dimension()
            if self.dimension != 384 or self.model.max_seq_length != 256:
                raise RuntimeError("Pinned model must satisfy the 384D / 256-token contract")

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension))
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("embedding inputs must be nonblank strings")
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            if self.mode == "tfidf":
                values = self.vectorizer.transform(missing).toarray()
            else:
                # Long word chunks are represented by a mean of token-ID windows, never silently truncated.
                windows, owners = [], []
                for owner, text in enumerate(missing):
                    ids = self.model.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
                    self.token_lengths[text] = len(ids) + 2
                    for start, end in window_ranges(len(ids), 250):
                        windows.append(self.model.tokenizer.decode(ids[start:end]))
                        owners.append(owner)
                lengths = [len(self.model.tokenizer(t, truncation=False)["input_ids"]) for t in windows]
                if not lengths or max(lengths) > 256:
                    raise ValueError("Decoded dense subwindow exceeds 256 tokens; no truncation allowed")
                encoded = self.model.encode(windows, batch_size=16, normalize_embeddings=True,
                                             convert_to_numpy=True, show_progress_bar=False)
                values = np.stack([encoded[np.array(owners) == i].mean(axis=0) for i in range(len(missing))])
            values = normalize(np.asarray(values, dtype=np.float64))
            if values.shape != (len(missing), self.dimension) or not np.isfinite(values).all():
                raise RuntimeError("invalid representation matrix")
            self.cache.update(zip(missing, values))
        return np.stack([self.cache[t] for t in texts])


@lru_cache(maxsize=128)
def document_words(doc):
    return tuple(doc.text.split())


@lru_cache(maxsize=128)
def section_ranges(doc):
    words = document_words(doc)
    matches = list(re.finditer(r"(?m)^# (.+)$", doc.text))
    if not matches:
        return [(0, len(words), "Unsectioned") ] if words else []
    result = []
    if doc.text[:matches[0].start()].strip():
        result.append((0, len(doc.text[:matches[0].start()].split()), "Preamble"))
    for i, match in enumerate(matches):
        a = len(doc.text[:match.start()].split())
        b = len(doc.text[:matches[i + 1].start()].split()) if i + 1 < len(matches) else len(words)
        result.append((a, b, match.group(1)))
    return result


def sentence_ranges(text):
    words = text.split()
    if not words:
        return []
    ends = [i + 1 for i, word in enumerate(words) if word.endswith((".", "!", "?"))]
    if not ends or ends[-1] != len(words):
        ends.append(len(words))
    return list(zip([0] + ends[:-1], ends))


def make_chunk(doc, start, end, parent_id=None, reason="window"):
    integer(start, "start")
    integer(end, "end", 1)
    words = document_words(doc)
    if not start < end <= len(words):
        raise ValueError("invalid source word range")
    heading = next((h for a, b, h in section_ranges(doc) if a <= start < b), "Unsectioned")
    metadata = tuple((k, str(getattr(doc, k))) for k in
                     ("topic", "department", "access_group", "effective_date", "document_type"))
    return LabChunk(doc.document_id, doc.source, doc.version, start, end,
                    " ".join(words[start:end]), parent_id, heading, metadata, reason)


def recursive_ranges(doc, size):
    """Section -> paragraph -> sentence -> word fallback, with an inspectable trace."""
    integer(size, "size", 1)
    words = doc.text.split()
    paragraphs = []
    for match in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", doc.text, re.S):
        paragraphs.append((len(doc.text[:match.start()].split()), len(doc.text[:match.end()].split())))
    sentences = sentence_ranges(doc.text)
    trace = []

    def split(a, b, level):
        if b - a <= size:
            trace.append(dict(start=a, end=b, level=level, decision="keep", words=b-a))
            return [(a, b, level)]
        trace.append(dict(start=a, end=b, level=level, decision="split", words=b-a))
        if level == "section":
            units = [(max(a, x), min(b, y)) for x, y in paragraphs if x < b and y > a]
            next_level = "paragraph"
        elif level == "paragraph":
            units = [(max(a, x), min(b, y)) for x, y in sentences if x < b and y > a]
            next_level = "sentence"
        else:
            return [(a+x, a+y, "word cap") for x, y in window_ranges(b-a, size)]
        # Fill any gap defensively so formatting heuristics cannot drop source positions.
        cursor, result = a, []
        for x, y in units:
            if x > cursor:
                result.extend(split(cursor, x, next_level))
            result.extend(split(x, y, next_level))
            cursor = y
        if cursor < b:
            result.extend(split(cursor, b, next_level))
        # Greedily merge adjacent small siblings, never crossing the current parent.
        merged = []
        for x, y, why in result:
            if merged and merged[-1][1] == x and y - merged[-1][0] <= size:
                merged[-1] = (merged[-1][0], y, next_level + " pack")
            else:
                merged.append((x, y, why))
        return merged

    result = []
    for a, b, _ in section_ranges(doc):
        result.extend(split(a, b, "section"))
    return result, trace


def semantic_ranges(doc, representation, size=64, minimum=8, threshold=0.65,
                    threshold_mode="fixed", window=1):
    integer(size, "size", 1)
    integer(minimum, "minimum", 1)
    integer(window, "sentence window", 1)
    if minimum > size:
        raise ValueError("minimum must not exceed size")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if threshold_mode not in ("fixed", "percentile") or not 0 <= threshold <= (100 if threshold_mode == "percentile" else 2):
        raise ValueError("invalid threshold mode or range")
    sentences = sentence_ranges(doc.text)
    if not sentences:
        return [], dict(distances=[], similarities=[], threshold=threshold, sentence_ranges=[])
    words = doc.text.split()
    windows = [" ".join(words[sentences[max(0, i-window+1)][0]:sentences[min(len(sentences)-1, i+window-1)][1]])
               for i in range(len(sentences))]
    distances = adjacent_distances(representation.encode(windows))
    cutoff = float(np.percentile(distances, threshold)) if threshold_mode == "percentile" and len(distances) else threshold
    result, start = [], 0
    for i, (_, end) in enumerate(sentences):
        # Hard word caps can split a sentence; minimum is soft at forced boundaries and the tail.
        while end - start > size:
            earlier = [b for _, b in sentences[:i] if start < b <= start + size]
            stop = max(earlier) if earlier else start + size
            result.append((start, stop, "max size"))
            start = stop
        if i < len(distances) and end - start >= minimum and distances[i] > cutoff:
            result.append((start, end, "distance"))
            start = end
    if start < len(words):
        result.append((start, len(words), "document end"))
    return result, dict(distances=distances.tolist(), similarities=(1-distances).tolist(),
                        threshold=cutoff, sentence_ranges=sentences)


def chunk_documents(documents, strategy="fixed", size=64, overlap=0, representation=None,
                    parent_size=160, threshold=0.65, minimum=8, threshold_mode="fixed", window=1):
    window_ranges(0, size, overlap)
    integer(parent_size, "parent_size", 1)
    if strategy not in STRATEGIES:
        raise ValueError("unknown chunking strategy")
    if strategy not in ("fixed", "overlap", "parent-child") and overlap:
        raise ValueError("overlap is supported for windows and parent-child only")
    if strategy == "fixed" and overlap:
        raise ValueError("use overlap strategy for overlapping windows")
    if strategy == "parent-child" and parent_size < size:
        raise ValueError("parent_size must be at least child size")
    chunks, parents, traces = [], {}, []
    for doc in documents:
        if not doc.text.strip():
            continue
        if strategy in ("fixed", "overlap"):
            ranges = [(a, b, "window") for a, b in window_ranges(len(doc.text.split()), size, overlap)]
        elif strategy == "recursive":
            ranges, decisions = recursive_ranges(doc, size)
            traces.extend(dict(document_id=doc.document_id, **t) for t in decisions)
        elif strategy == "semantic":
            if representation is None:
                raise ValueError("semantic boundaries require a fitted representation")
            ranges, _ = semantic_ranges(doc, representation, size, minimum, threshold, threshold_mode, window)
        else:
            ranges = []
            for a, b, _ in section_ranges(doc):
                if strategy == "structure":
                    ranges.extend((a+x, a+y, "section cap") for x, y in window_ranges(b-a, size))
                else:
                    # Parents are bounded inside sections; children never cross parent boundaries.
                    for x, y in window_ranges(b-a, parent_size):
                        parent = make_chunk(doc, a+x, a+y, reason="parent section")
                        parents[parent.chunk_id] = parent
                        chunks.extend(make_chunk(doc, a+x+u, a+x+v, parent.chunk_id, "child")
                                      for u, v in window_ranges(y-x, size, overlap))
        chunks.extend(make_chunk(doc, a, b, reason=why) for a, b, why in ranges)
    return chunks, parents, traces


def eligible(chunk_or_doc, filters=None):
    filters = filters or {}
    metadata = dict(chunk_or_doc.metadata) if isinstance(chunk_or_doc, LabChunk) else asdict(chunk_or_doc)
    metadata.update(version=chunk_or_doc.version, document_id=chunk_or_doc.document_id)
    for field, value in filters.items():
        if field == "effective_on":
            if metadata["effective_date"] > value:
                return False
        elif field not in metadata:
            raise ValueError(f"unknown metadata field: {field}")
        elif value is not None and metadata[field] != value:
            return False
    return True


def embedding_text(chunk, enrich=False):
    return (chunk.section_heading + ". " + chunk.text) if enrich else chunk.text


def retrieve(chunks, query, representation, top_k=3, filters=None, enrich=False):
    integer(top_k, "top_k", 1)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonblank")
    candidates = [c for c in chunks if eligible(c, filters)]
    if not candidates:
        return [], [], 0
    vectors = representation.encode([embedding_text(c, enrich) for c in candidates])
    scores = vectors @ representation.encode([query])[0]
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].chunk_id))
    order = [i for i in order if scores[i] > 1e-12][:top_k]
    return [candidates[i] for i in order], [float(scores[i]) for i in order], len(candidates)


def expand_parents(hits, parents, filters=None):
    expanded = []
    for child in hits:
        parent = parents.get(child.parent_id)
        if parent is None:
            raise ValueError("missing parent reference")
        if (child.document_id, child.version, child.source) != (parent.document_id, parent.version, parent.source) or not parent.start <= child.start < child.end <= parent.end:
            raise ValueError("child and parent provenance mismatch")
        if not eligible(child, filters) or not eligible(parent, filters):
            raise ValueError("parent expansion violates metadata eligibility")
        expanded.append(parent)
    unique = list({c.chunk_id: c for c in expanded}.values())
    return expanded, unique


class Laboratory:
    def __init__(self, mode="tfidf", cache_dir=DEFAULT_CACHE):
        self.documents, self.queries = synthetic_corpus()
        self.by_id = {d.document_id: d for d in self.documents}
        self.representation = Representation(self.documents, mode, cache_dir)
        self.chunk_cache = {}

    def gold(self, query):
        positions = set()
        for doc_id, quote in query.evidence:
            positions |= evidence_positions(self.by_id[doc_id], (quote,))
        return positions

    def evaluate(self, strategy="fixed", size=64, overlap=0, top_k=3, budget=160,
                 filters=None, enrich=False, query=None, **kwargs):
        query = query or self.queries[2]
        key = (strategy, size, overlap, tuple(sorted(kwargs.items())))
        if key not in self.chunk_cache:
            if len(self.chunk_cache) >= 128:
                self.chunk_cache.pop(next(iter(self.chunk_cache)))
            self.chunk_cache[key] = chunk_documents(self.documents, strategy, size, overlap,
                                                    self.representation, **kwargs)
        chunks, parents, trace = self.chunk_cache[key]
        hits, scores, candidate_count = retrieve(chunks, query.text, self.representation,
                                                top_k, filters, enrich)
        expanded, unique = expand_parents(hits, parents, filters) if strategy == "parent-child" else (hits, hits)
        selected, skipped = pack_context(unique, budget)
        gold = self.gold(query)
        metrics = coverage(selected, gold)
        return dict(chunks=chunks, parents=parents, trace=trace, hits=hits, scores=scores,
                    candidates=expanded, unique=unique, selected=selected, skipped=skipped,
                    metrics=metrics, retrieval_metrics=coverage(hits, gold), gold=gold,
                    query=query, candidate_count=candidate_count)


def summary_row(lab, config, top_k=3, budget=160):
    results = [lab.evaluate(query=q, top_k=top_k, budget=budget,
                           filters={"version": "v2", "access_group": "public"}, **config)
               for q in lab.queries]
    chunks = results[0]["chunks"]
    answered = [r for r in results if r["gold"]]
    indexed_words = sum(c.end-c.start for c in chunks)
    source_words = sum(len(d.text.split()) for d in lab.documents)
    row = {**config, "embedding": lab.representation.mode, "top_k": top_k, "budget_words": budget,
           "index_chunks": len(chunks), "indexed_words": indexed_words, "source_words": source_words,
           "index_amplification": indexed_words/source_words,
           "mean_evidence_recall": float(np.mean([r["metrics"]["evidence_recall"] for r in answered])),
           "mean_context_precision": float(np.mean([r["metrics"]["context_precision"] or 0 for r in answered])),
           "mean_context_words": float(np.mean([r["metrics"]["body_words"] for r in answered])),
           "duplicate_context_ratio": float(np.mean([r["metrics"]["repeated_words"] / max(1, r["metrics"]["body_words"]) for r in answered])),
           "unsupported_context_words": sum(r["metrics"]["body_words"] for r in results if not r["gold"]),
           "complete_cases": sum(r["metrics"]["complete_evidence"] for r in answered),
           "answerable_queries": len(answered)}
    return row, results


def pareto_mask(frame):
    values = frame[["mean_evidence_recall", "mean_context_precision", "index_amplification"]].to_numpy().copy()
    values[:, 2] *= -1
    return np.array([not np.any(np.all(values >= point, axis=1) & np.any(values > point, axis=1)) for point in values])


def experiments(lab, top_k=3, budget=160):
    rows, detailed = [], []
    for size in (16, 32, 64, 128, 256):
        for ratio in (0, .1, .2, .3, .5):
            overlap = int(size*ratio)
            config = dict(strategy="overlap" if overlap else "fixed", size=size, overlap=overlap)
            row, results = summary_row(lab, config, top_k, budget)
            row["requested_overlap_ratio"] = ratio
            row["actual_overlap_ratio"] = overlap/size
            rows.append(row)
            detailed.extend(dict(config=config, query=r["query"].query_id,
                                  metrics=r["metrics"], retrieval_metrics=r["retrieval_metrics"],
                                  hits=[c.chunk_id for c in r["hits"]], scores=r["scores"],
                                  selected=[asdict(c) for c in r["selected"]], skipped=r["skipped"])
                            for r in results)
    for strategy in ("recursive", "structure", "semantic", "parent-child"):
        row, _ = summary_row(lab, dict(strategy=strategy, size=32 if strategy == "parent-child" else 64,
                                      overlap=0), top_k, budget)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["pareto"] = pareto_mask(frame)
    return frame, detailed


def projection(vectors, components=3):
    values = np.asarray(vectors)
    count = min(components, *values.shape)
    pca = PCA(n_components=count, svd_solver="full")
    coords = pca.fit_transform(values)
    return np.pad(coords, ((0, 0), (0, components-count))), pca.explained_variance_ratio_.tolist()


def amplification(length, size, overlap, dimension=384):
    ranges = window_ranges(length, size, overlap)
    indexed = sum(b-a for a, b in ranges)
    return dict(length=length, size=size, overlap=overlap, overlap_ratio=overlap/size,
                chunks=len(ranges), indexed_words=indexed, repeated_words=indexed-length,
                measured_amplification=indexed/length if length else None,
                theoretical_amplification=1/(1-overlap/size),
                estimated_raw_vector_bytes=len(ranges)*dimension*4)


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, default=json_safe, indent=2, allow_nan=False), encoding="utf-8")


def run_metadata(lab):
    import importlib.metadata
    packages = ("numpy", "pandas", "scikit-learn", "matplotlib", "plotly", "Pillow")
    if lab.representation.mode == "dense":
        packages += ("sentence-transformers", "torch", "transformers", "huggingface-hub")
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), seed=82,
                randomness="No stochastic NumPy steps; full-SVD PCA; torch manual seed 82 in dense mode",
                corpus="authored synthetic educational templates; repeated background; no external dataset",
                corpus_sha256=sha256(json.dumps([asdict(d) for d in lab.documents], sort_keys=True).encode()).hexdigest(),
                documents=[asdict(d) for d in lab.documents], queries=[asdict(q) for q in lab.queries],
                representation=lab.representation.mode, dense_model=MODEL_ID if lab.representation.mode == "dense" else None,
                dense_revision=MODEL_REVISION if lab.representation.mode == "dense" else None,
                dense_long_text_policy="mean of normalized embeddings of nonoverlapping <=250-token decoded subwindows, then L2",
                dense_max_original_tokens=max(lab.representation.token_lengths.values(),default=0),
                dense_long_inputs=sum(n>256 for n in lab.representation.token_lengths.values()),
                versions={"python":platform.python_version(), **{name: importlib.metadata.version(name) for name in packages}},
                hypothesis="Granularity, expansion, eligibility and overlap change evidence admission and indexed work under a shared word budget.",
                interpretation="Author review required; synthetic diagnostic findings only; no LLM or latency benchmark.")
