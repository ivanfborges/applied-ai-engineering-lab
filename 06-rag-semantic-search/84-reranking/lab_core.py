"""Calculations shared by offline exports, controls and real-model diagnostics."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import integer, maximal_marginal_relevance, minmax_scores, ranking_metrics, sentence_spans, unit_rows
from lab_data import QUERIES, fixture
from example import MODEL_CACHE, MODEL_ID, MODEL_REVISION, model_snapshot


METHODS = ("retrieval", "cross_encoder", "mmr", "cross_encoder_mmr")


def pairwise_loss(delta):
    values = np.asarray(delta, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("score differences must be finite")
    return np.logaddexp(0, -values)


def mmr_trace(relevance, vectors, k, weight):
    order = maximal_marginal_relevance(relevance, vectors, k, weight)
    normalized = unit_rows(vectors)
    trace = []
    for step, chosen in enumerate(order):
        selected = order[:step]
        redundancy = np.max(normalized @ normalized[selected].T, axis=1) if selected else np.zeros(len(relevance))
        objective = weight * np.asarray(relevance) - (1 - weight) * redundancy
        trace.append({"selected": selected, "chosen": chosen, "relevance": list(map(float, relevance)),
                      "redundancy": redundancy.tolist(), "objective": objective.tolist(),
                      "initialization": step == 0})
    return order, trace


def ranking(data, qi, depth, k, weight, method):
    integer(depth, "candidate count", 1)
    integer(k, "final k", 1)
    if depth > len(data["documents"]) or k > depth:
        raise ValueError("require k <= candidate count <= corpus size")
    if method not in METHODS:
        raise ValueError("unknown ranking method")
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("lambda must be in [0, 1]")
    candidates = np.argsort(-data["retrieval"][qi], kind="stable")[:depth]
    relevance = data["scores"][qi, candidates] if "cross_encoder" in method else data["retrieval"][qi, candidates]
    if "mmr" in method:
        local = maximal_marginal_relevance(minmax_scores(relevance), data["vectors"][candidates], k, weight)
    else:
        local = np.argsort(-relevance, kind="stable")[:k]
    return candidates, candidates[local]


def metrics(data, qi, selected, k):
    docs = data["documents"]
    ids = [docs[int(i)]["id"] for i in selected]
    grades = {doc["id"]: int(data["grades"][qi, i]) for i, doc in enumerate(docs)}
    base = ranking_metrics(ids, grades, k)
    gained = [2 ** grades[doc_id] - 1 for doc_id in ids[:k]]
    base["dcg"] = float(np.sum(np.array(gained) / np.log2(np.arange(2, len(gained) + 2))))
    base["precision"] = sum(grades[doc_id] > 0 for doc_id in ids[:k]) / k
    values = data["vectors"][np.asarray(selected, dtype=int)]
    pair = (values @ values.T)[np.triu_indices(len(values), 1)]
    base.update({"redundancy": float(pair.mean()) if pair.size else 0.0,
                 "max_redundancy": float(pair.max()) if pair.size else 0.0,
                 "mean_relevance": float(np.mean(data["grades"][qi, selected] / 3)) if len(selected) else 0.0,
                 "categories": len({docs[int(i)]["category"] for i in selected})})
    needed = data["queries"][qi]["facts"]
    base["evidence_coverage"] = sum(any(docs[int(i)]["id"] == doc_id for i in selected)
                                      for doc_id, _ in needed) / len(needed)
    return base


def tokenize_sentences(data, qi, scorer=None, tokenizer=None):
    spans = []
    for di, doc in enumerate(data["documents"]):
        for si, span in enumerate(sentence_spans(doc["id"], doc["text"])):
            spans.append({**asdict(span), "sentence_id": f"{doc['id']}:s{si}", "sentence_index": si,
                          "doc_index": di, "essential": (doc["id"], si) in [tuple(x) for x in data["queries"][qi]["facts"]]})
    texts = [span["text"] for span in spans]
    if scorer is None:
        vec = TfidfVectorizer(stop_words="english")
        encoded = vec.fit_transform(texts)
        scores = (encoded @ vec.transform([data["queries"][qi]["text"]]).T).toarray().ravel()
    else:
        scores = scorer(data["queries"][qi]["text"], texts)
    for i, span in enumerate(spans):
        span["score"] = float(scores[i])
        span["cost"] = len(tokenizer.encode(span["text"], add_special_tokens=False)) if tokenizer else len(span["text"].split())
    return spans


def compress(data, qi, selected, budget, preserve=False):
    integer(budget, "budget")
    allowed = set(map(int, selected))
    spans = data["sentences"][qi]
    candidates = [i for i, span in enumerate(spans) if span["doc_index"] in allowed]
    priority = sorted(candidates, key=lambda i: (-spans[i]["score"], i))
    kept = set()
    remaining = budget
    for i in priority:
        # Preserve adjacent context as an atomic group, without reading qrels.
        group = {j for j in candidates if spans[j]["doc_index"] == spans[i]["doc_index"]
                 and abs(spans[j]["sentence_index"] - spans[i]["sentence_index"]) <= 1} if preserve else {i}
        added = group - kept
        cost = sum(spans[j]["cost"] for j in added)
        if added and cost <= remaining:
            kept.update(added)
            remaining -= cost
    order = {int(di): pos for pos, di in enumerate(selected)}
    result = sorted(kept, key=lambda i: (order[spans[i]["doc_index"]], spans[i]["start"]))
    required = sum(span["essential"] for span in spans)
    retained = sum(spans[i]["essential"] for i in kept)
    original = sum(spans[i]["cost"] for i in candidates)
    return {"spans": [spans[i] for i in result], "original_size": original,
            "compressed_size": budget - remaining, "compression_ratio": 1 - (budget - remaining) / original if original else 0,
            "evidence_retention": retained / required if required else None,
            "lost_evidence": required - retained, "budget": budget, "preserve": preserve}


def whole_context(data, qi, selected, budget):
    integer(budget, "budget")
    retained = []
    remaining = budget
    for di in selected:
        spans = [s for s in data["sentences"][qi] if s["doc_index"] == int(di)]
        cost = sum(s["cost"] for s in spans)
        if cost <= remaining:
            retained.extend(spans)
            remaining -= cost
    required = sum(s["essential"] for s in data["sentences"][qi])
    return {"spans": retained, "compressed_size": budget - remaining,
            "evidence_retention": sum(s["essential"] for s in retained) / required}


def candidate_analysis(data, k):
    rows = []
    for qi, query in enumerate(data["queries"]):
        for depth in (3, 5, 10, 20, 50):
            if depth < k or depth > len(data["documents"]):
                continue
            candidates, after = ranking(data, qi, depth, k, .5, "cross_encoder")
            _, before = ranking(data, qi, depth, k, .5, "retrieval")
            positives = data["grades"][qi] > 0
            denominator = int(positives.sum())
            available = int(positives[candidates].sum())
            rows.append({"query": query["id"], "depth": depth, "k": k,
                         "candidate_recall": available / denominator,
                         "before": metrics(data, qi, before, k)["recall"],
                         "after": metrics(data, qi, after, k)["recall"],
                         "oracle": min(k, available) / denominator})
    return pd.DataFrame(rows)


def metric_table(data, depth, k, weight):
    rows = []
    for qi, query in enumerate(data["queries"]):
        for method in METHODS:
            _, selected = ranking(data, qi, depth, k, weight, method)
            rows.append({"query": query["id"], "method": method, "depth": depth, "k": k,
                         "lambda": weight, **metrics(data, qi, selected, k)})
    return pd.DataFrame(rows)


def pareto_mask(latencies, qualities):
    latency = np.asarray(latencies, dtype=float)
    quality = np.asarray(qualities, dtype=float)
    if latency.ndim != 1 or latency.shape != quality.shape or not np.isfinite(latency).all() or not np.isfinite(quality).all() or np.any(latency < 0):
        raise ValueError("latency and quality must be aligned finite vectors, with nonnegative latency")
    return np.array([not np.any((latency <= x) & (quality >= y) & ((latency < x) | (quality > y)))
                     for x, y in zip(latency, quality)])


class NeuralBackend:
    def __init__(self, device="cpu", dense=False):
        import torch
        from sentence_transformers import CrossEncoder
        torch.set_num_threads(1)
        torch.manual_seed(84)
        torch.use_deterministic_algorithms(True)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.device = device
        started = perf_counter()
        self.model = CrossEncoder(str(model_snapshot()), device=device, local_files_only=True,
                                  token=False, trust_remote_code=False, max_length=512,
                                  activation_fn=torch.nn.Identity(), model_kwargs={"attn_implementation": "eager"})
        self.model.eval()
        self.loading_ms = (perf_counter() - started) * 1000
        self.encoder = None
        if dense:
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer
            path = snapshot_download("sentence-transformers/all-MiniLM-L6-v2",
                                     revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                                     cache_dir=MODEL_CACHE, local_files_only=True, token=False,
                                     allow_patterns=["config.json","config_sentence_transformers.json","modules.json",
                                                     "sentence_bert_config.json","1_Pooling/config.json","model.safetensors",
                                                     "tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt"])
            self.encoder = SentenceTransformer(path, device=device, local_files_only=True, token=False,
                                               trust_remote_code=False, model_kwargs={"attn_implementation": "eager"})

    def synchronize(self):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    def score(self, query, texts, batch=8):
        if not texts:
            return np.empty(0)
        if max(len(self.model.tokenizer(query, text, truncation=False)["input_ids"]) for text in texts) > 512:
            raise ValueError("pair exceeds 512 tokens; explicit chunking is required")
        result = np.asarray(self.model.predict([(query, text) for text in texts], batch_size=batch,
                                              show_progress_bar=False, convert_to_numpy=True), dtype=float)
        if result.shape != (len(texts),) or not np.isfinite(result).all():
            raise RuntimeError("expected a finite logit per pair")
        return result

    def attention(self, query, text):
        import torch
        # Access the actual sequence-classification backbone, not an invented map.
        backbone = self.model.model
        encoded = self.model.tokenizer(query, text, return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[1] > 512:
            raise ValueError("attention pair exceeds model limit")
        with torch.inference_mode():
            output = backbone(**{key: value.to(self.device) for key, value in encoded.items()}, output_attentions=True)
        if not output.attentions:
            raise RuntimeError("selected backbone did not return attention tensors")
        attention = torch.stack(output.attentions)[:, 0].cpu().numpy()
        tokens = self.model.tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
        types = encoded["token_type_ids"][0].tolist()
        q = [i for i, group in enumerate(types) if group == 0 and tokens[i] not in ("[CLS]", "[SEP]")]
        d = [i for i, group in enumerate(types) if group == 1 and tokens[i] != "[SEP]"]
        return {"query_tokens": [tokens[i] for i in q], "document_tokens": [tokens[i] for i in d],
                "q_to_d": attention[:, :, q, :][:, :, :, d],
                "d_to_q": attention[:, :, d, :][:, :, :, q],
                "row_sum_max_error": float(np.max(np.abs(attention.sum(axis=-1) - 1))), "kind": "real eager self-attention"}


def synthetic_attention(query, text, seed):
    rng = np.random.default_rng(seed)
    qt, dt = query.split()[:20], text.split()[:28]
    logits = rng.normal(size=(3, 4, len(qt), len(dt)))
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    reverse = weights.transpose(0, 1, 3, 2).copy()
    reverse /= reverse.sum(axis=-1, keepdims=True)
    return {"query_tokens": qt, "document_tokens": dt, "q_to_d": weights, "d_to_q": reverse,
            "kind": "SYNTHETIC token-interaction schematic; not model attention", "row_sum_max_error": None}


def prepare_data(mode="synthetic", seed=84, device="cpu", dense=False):
    if mode not in ("synthetic", "model"):
        raise ValueError("mode must be synthetic or model")
    data = fixture(seed)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([doc["text"] for doc in data["documents"]])
    query_matrix = vectorizer.transform([query["text"] for query in data["queries"]])
    data["tfidf"] = matrix.toarray()
    data["retrieval"] = (query_matrix @ matrix.T).toarray()
    data["mode"] = mode
    data["seed"] = seed
    data["dense"] = dense
    backend = NeuralBackend(device, dense) if mode == "model" else None
    data["score_label"] = "cross-encoder raw logit" if backend else "explicit synthetic fixture score (not model output)"
    data["geometry_label"] = "synthetic 3D unit vectors; no learned semantics"
    data["scores"] = np.array([backend.score(q["text"], [d["text"] for d in data["documents"]])
                               for q in data["queries"]]) if backend else data["synthetic_scores"]
    if backend and dense:
        texts = [d["text"] for d in data["documents"]] + [q["text"] for q in data["queries"]]
        if max(len(backend.encoder.tokenizer(t, truncation=False)["input_ids"]) for t in texts) > 256:
            raise ValueError("dense text exceeds the pinned 256-token limit")
        embeddings = backend.encoder.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
        data["vectors"] = np.asarray(embeddings[:len(data["documents"])], dtype=float)
        data["query_vectors"] = np.asarray(embeddings[len(data["documents"]):], dtype=float)
        data["retrieval"] = data["query_vectors"] @ data["vectors"].T
        from sklearn.decomposition import PCA
        data["projection"] = PCA(n_components=3).fit_transform(embeddings)
        data["geometry_label"] = "PCA of pinned real dense embeddings; projected distances can distort originals"
    else:
        data["projection"] = np.vstack([data["vectors"], data["query_vectors"]])
    data["sentences"] = [tokenize_sentences(data, qi, backend.score if backend else None,
                                           backend.model.tokenizer if backend else None) for qi in range(len(QUERIES))]
    data["size_unit"] = "WordPiece tokens excluding special tokens, per sentence (packing proxy)" if backend else "whitespace words (not tokenizer tokens)"
    data["attentions"] = []
    for qi, query in enumerate(data["queries"]):
        for di in (0, 2, 3, 5, 7, 8):
            doc = data["documents"][di]
            try:
                attn = backend.attention(query["text"], doc["text"]) if backend else synthetic_attention(query["text"], doc["text"], seed + qi * 100 + di)
            except (RuntimeError, AttributeError, TypeError) as error:
                # Explicitly labeled fallback concerns attention only, never ranking scores.
                attn = synthetic_attention(query["text"], doc["text"], seed + qi * 100 + di)
                attn["extraction_error"] = f"{type(error).__name__}: {error}"
            data["attentions"].append({"query_index": qi, "doc_index": di, **attn})
    return data, backend


def benchmark(data, backend, k=3, repeats=3):
    integer(repeats, "repeats", 1)
    query = data["queries"][0]["text"]
    texts = [doc["text"] for doc in data["documents"]]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    rows = []
    def timed(fn):
        if backend:
            backend.synchronize()
        start = perf_counter()
        value = fn()
        if backend:
            backend.synchronize()
        return value, (perf_counter() - start) * 1000
    for depth in (3, 5, 10, 20, 50):
        if depth < k:
            continue
        candidates = np.argsort(-data["retrieval"][0], kind="stable")[:depth]
        for batch in ((1, 8, 16) if backend else (1,)):
            def retrieve():
                if backend and data["dense"]:
                    encoded=backend.encoder.encode([query],normalize_embeddings=True,show_progress_bar=False)
                    return np.argsort(-(encoded @ data["vectors"].T).ravel(),kind="stable")[:depth]
                return np.argsort(-(matrix @ vectorizer.transform([query]).T).toarray().ravel(), kind="stable")[:depth]
            def score():
                return backend.score(query, [texts[i] for i in candidates], batch) if backend else data["scores"][0, candidates].copy()
            # One warmup per measured configuration, excluded from samples.
            retrieve()
            score()
            for repeat in range(repeats):
                _, retrieval_ms = timed(retrieve)
                scores, inference_ms = timed(score)
                if repeat == 0:
                    maximal_marginal_relevance(minmax_scores(scores),data["vectors"][candidates],k,.5)
                chosen, mmr_ms = timed(lambda: maximal_marginal_relevance(minmax_scores(scores), data["vectors"][candidates], k, .5))
                selected = candidates[chosen]
                # Recompute sentence scoring: no cached extraction latency is called end-to-end compression.
                def compression_stage():
                    indices = list(map(int, selected))
                    all_sentences = [s for s in data["sentences"][0] if s["doc_index"] in indices]
                    if backend:
                        values = backend.score(query, [s["text"] for s in all_sentences], batch)
                    else:
                        local = TfidfVectorizer(stop_words="english")
                        encoded = local.fit_transform([s["text"] for s in all_sentences])
                        values = (encoded @ local.transform([query]).T).toarray().ravel()
                    temporary = {**data, "sentences": [list(data["sentences"][0])]}
                    by_id = {s["sentence_id"]: float(v) for s, v in zip(all_sentences, values)}
                    temporary["sentences"][0] = [{**s, "score": by_id.get(s["sentence_id"], s["score"])} for s in temporary["sentences"][0]]
                    return compress(temporary, 0, selected, 60)
                if repeat == 0:
                    compression_stage()
                _, compression_ms = timed(compression_stage)
                rows.append({"depth": depth, "k": k, "batch": batch, "repeat": repeat,
                             "device": backend.device if backend else "cpu", "mode": data["mode"],
                             "retrieval_ms": retrieval_ms, "reranking_ms": inference_ms,
                             "mmr_ms": mmr_ms, "compression_ms": compression_ms,
                             "total_ms": retrieval_ms + inference_ms + mmr_ms + compression_ms,
                             "pairs_per_second": depth / max(inference_ms / 1000, 1e-12),
                             "ndcg": metrics(data, 0, selected, k)["ndcg"],
                             "reranker_work": "actual neural pair inference" if backend else "synthetic score-array lookup; no neural inference"})
    return pd.DataFrame(rows)


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def metadata(data, backend):
    inputs = {"documents": data["documents"], "queries": data["queries"], "seed": data["seed"]}
    source_dir=Path(__file__).resolve().parent
    return {"hypothesis": "More candidate coverage and better ranking need not preserve qualifications under fixed context budgets.",
            "input_sha256": sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
            "source_sha256": {name:sha256((source_dir/name).read_bytes()).hexdigest() for name in
                              ("lab_core.py","lab_data.py","lab_render.py","lab_controls.js","visualization_lab.py","from_scratch.py","example.py")},
            "mode": data["mode"], "seed": data["seed"], "device": backend.device if backend else "cpu",
            "platform": platform.platform(), "processor": platform.processor(),
            "model": MODEL_ID if backend else None, "revision": MODEL_REVISION if backend else None,
            "model_loading_ms": backend.loading_ms if backend else None,
            "dense_model": "sentence-transformers/all-MiniLM-L6-v2" if data["dense"] else None,
            "dense_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41" if data["dense"] else None,
            "versions": {"python": platform.python_version(), **{name: version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "matplotlib", "Pillow", "plotly")},
                         **({name: version(name) for name in ("sentence-transformers", "torch", "transformers")} if backend else {})},
            "interpretation_candidate": "Inspect candidate ceilings, duplicate evidence and qualification loss; author review required.",
            "limitations": "Synthetic English fixtures; no held-out benchmark or LLM. Local warm serial timings are not service SLAs. Attention is not a faithful prediction explanation."}
