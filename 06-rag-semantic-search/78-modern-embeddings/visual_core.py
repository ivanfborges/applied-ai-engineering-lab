"""Actual calculations for the Day 78 visual lab, independent of rendering."""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from example import MODEL_ID, MODEL_REVISION, TOPIC, encode_texts, load_encoder
from from_scratch import masked_mean_pool, normalize_rows, pairwise_scores, rank_scores
from visual_data import CORPUS, JUDGED_QUERIES, PROBES

DIMENSIONS = (2, 3, 8, 32, 128, 384, 768, 1536, 3072)
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def geometry(angle: float, magnitude: float) -> dict:
    if not np.isfinite([angle, magnitude]).all() or not 0 <= angle <= 180 or magnitude <= 0:
        raise ValueError("Angle must be in [0,180] and magnitude positive and finite")
    theta = np.deg2rad(angle)
    b = magnitude * np.array([np.cos(theta), np.sin(theta)])
    return {"angle": angle, "magnitude": magnitude, "b": b,
            "cosine": float(np.cos(theta)), "dot": float(b[0]),
            "cosine_distance": float(1 - np.cos(theta)),
            "euclidean": float(np.linalg.norm(np.array([1, 0]) - b))}


def radial_interpolation(vectors, alpha: float) -> np.ndarray:
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite in [0,1]")
    unit = normalize_rows(vectors)
    return (1 - alpha) * np.asarray(vectors, dtype=float) + alpha * unit


def concentration(seed: int, samples: int) -> dict:
    if not isinstance(samples, int) or not 100 <= samples <= 50000 or seed < 0:
        raise ValueError("Use a nonnegative seed and 100..50000 samples")
    bins = np.linspace(-1, 1, 81)
    rows = []
    for dim in DIMENSIONS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, dim]))
        similarities = []
        for start in range(0, samples, 256):
            n = min(256, samples - start)
            a = normalize_rows(rng.normal(size=(n, dim)))
            b = normalize_rows(rng.normal(size=(n, dim)))
            similarities.extend(np.sum(a * b, axis=1).tolist())
        values = np.asarray(similarities)
        density, _ = np.histogram(values, bins=bins, density=True)
        rows.append({"dimension": dim, "mean": float(values.mean()),
                     "variance": float(values.var()), "std": float(values.std()),
                     "theoretical_std": float(1 / np.sqrt(dim)), "density": density})
    return {"samples": samples, "bins": bins, "rows": rows}


def neighborhood_statistics(vectors, k: int) -> dict:
    unit = normalize_rows(vectors)
    n = len(unit)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k < n:
        raise ValueError("k must be an integer in [1, n-1]")
    scores = pairwise_scores(unit, unit)
    # Do not pass -inf through the finite-only public rank helper.
    scores_without_self = scores.copy()
    np.fill_diagonal(scores_without_self, -2)
    neighbors = rank_scores(scores_without_self, k)
    counts = np.bincount(neighbors.ravel(), minlength=n)
    centered = counts - counts.mean()
    std = float(counts.std())
    skew = float(np.mean(centered ** 3) / std ** 3) if std else 0.0
    off_diagonal = scores[~np.eye(n, dtype=bool)]
    pca = PCA(n_components=3, svd_solver="full").fit(unit)
    return {"mean_pairwise_cosine": float(off_diagonal.mean()), "pairwise": off_diagonal,
            "counts": counts, "neighbors": neighbors, "hub_skewness": skew,
            "max_occurrences": int(counts.max()), "coordinates": pca.transform(unit),
            "pca_explained_variance_ratio": pca.explained_variance_ratio_}


def anisotropy(seed: int, n: int, dim: int = 32, k: int = 5) -> dict:
    if n < 6 or dim < 3:
        raise ValueError("Use at least six samples and three dimensions")
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, dim))
    direction = np.zeros(dim)
    direction[0] = 3 * np.sqrt(dim)
    return {"sample_size": n, "dimension": dim, "k": k,
            "shift_norm": float(np.linalg.norm(direction)),
            "isotropic": neighborhood_statistics(base, k),
            "shared_direction": neighborhood_statistics(base + direction, k)}


def contrastive_training(seed: int, steps: int, temperatures=(0.05, 0.2, 0.8)) -> dict:
    import torch
    import torch.nn.functional as functional
    if steps < 1 or seed < 0 or any(not np.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("Use positive temperatures and steps, and a nonnegative seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    initial = normalize_rows(rng.normal(size=(6, 3)))
    # Query 0 begins closer to another query's positive (hard negative) than its own.
    initial[4] = normalize_rows(initial[:1] + [[0.2, -0.1, 0.1]])[0]
    initial[3] = normalize_rows(initial[:1] + [[0.4, 0.7, -0.5]])[0]
    runs = []
    for temperature in temperatures:
        parameters = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.SGD([parameters], lr=0.08)
        states, losses, positives, negatives, hard = [], [], [], [], []
        for step in range(steps + 1):
            normalized = functional.normalize(parameters, dim=1)
            similarities = normalized[:3] @ normalized[3:].T
            loss = functional.cross_entropy(similarities / temperature, torch.arange(3))
            states.append(normalized.detach().numpy().copy())
            losses.append(float(loss.detach()))
            values = similarities.detach().numpy()
            positives.append(float(np.diag(values).mean()))
            negatives.append(float(values[~np.eye(3, dtype=bool)].mean()))
            hard.append(float(values[0, 1]))
            if step < steps:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        runs.append({"temperature": temperature, "states": np.asarray(states),
                     "loss": losses, "positive": positives, "negative": negatives, "hard_negative": hard})
    return {"initial": initial, "steps": steps, "learning_rate": 0.08, "runs": runs}


def precision_recall(order, relevant: list[str], k: int) -> dict:
    if not relevant or len(set(order)) != len(order) or not 1 <= k <= len(order):
        raise ValueError("Use unique ranked IDs, nonempty relevance judgments and valid k")
    hits = len(set(order[:k]) & set(relevant))
    return {"precision": hits / k, "recall": hits / len(set(relevant)), "hits": hits}


def rrf(dense_order, sparse_order, constant: int = 60) -> np.ndarray:
    dense_order, sparse_order = np.asarray(dense_order), np.asarray(sparse_order)
    n = len(dense_order)
    if constant <= 0 or sorted(dense_order.tolist()) != list(range(n)) or sorted(sparse_order.tolist()) != list(range(n)):
        raise ValueError("Orders must be permutations of the same candidates; constant must be positive")
    scores = np.zeros(n)
    scores[dense_order] += 1 / (constant + np.arange(1, n + 1))
    scores[sparse_order] += 1 / (constant + np.arange(1, n + 1))
    return rank_scores(scores[None], n)[0]


def search(vectors, query, pca, *, k=5, threshold=-1.0, category="All") -> dict:
    if not 1 <= k <= len(vectors) or not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("Invalid top-K or cosine threshold")
    if category != "All" and category not in {row["category"] for row in CORPUS}:
        raise ValueError("Unknown category")
    cosine = pairwise_scores(query, vectors)[0]
    full_order = rank_scores(cosine[None], len(vectors))[0]
    selected = [int(i) for i in full_order if cosine[i] >= threshold and
                (category == "All" or CORPUS[i]["category"] == category)][:k]
    return {"indices": selected, "scores": cosine, "query_coordinates": pca.transform(query)[0]}


def embeddings_cached(texts, encoder, cache_dir: Path, model_id=MODEL_ID, revision=MODEL_REVISION):
    contract = {"model": model_id, "revision": revision, "texts": texts,
                "sentence_transformers": version("sentence-transformers"), "transformers": version("transformers"),
                "torch": version("torch"), "numpy": np.__version__, "attention": "eager", "pooling": "model modules"}
    key = sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as record:
            vectors = record["vectors"]
        if vectors.shape != (len(texts), encoder.get_embedding_dimension()) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding cache; remove the specific corrupted cache record")
    else:
        if model_id == MODEL_ID:
            vectors = encode_texts(encoder, texts)
        else:
            if any(len(encoder.tokenizer(t, truncation=False)["input_ids"]) > encoder.max_seq_length for t in texts):
                raise ValueError("Text exceeds configured encoder limit")
            vectors = np.asarray(encoder.encode(texts, batch_size=8, show_progress_bar=False, convert_to_numpy=True))
        np.savez_compressed(path, vectors=vectors)
        path.with_suffix(".json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return vectors


def pooling_experiment(encoder) -> dict:
    import torch
    sentences = ["Reduce cloud costs.", "Optimize the cloud infrastructure expenditure by shutting down unused virtual machines."]
    features = encoder.preprocess(sentences)
    backbone = encoder[0].auto_model
    with torch.inference_mode():
        hidden = backbone(**features).last_hidden_state.cpu().numpy()
        lookup = backbone.get_input_embeddings()(features["input_ids"]).cpu().numpy()
    mask = features["attention_mask"].cpu().numpy()
    pooled = masked_mean_pool(hidden, mask)
    manual = normalize_rows(pooled)
    actual = encoder.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
    # This pinned chain is Transformer -> mean Pooling -> Normalize; no projection.
    modules = [type(module).__name__ for module in encoder]
    if modules != ["Transformer", "Pooling", "Normalize"]:
        raise ValueError(f"Manual pooling comparison supports the pinned three-module chain, got {modules}")
    return {"sentences": sentences, "ids": features["input_ids"].cpu().numpy(),
            "tokens": [encoder.tokenizer.convert_ids_to_tokens(row) for row in features["input_ids"].tolist()],
            "mask": mask, "hidden": hidden, "lookup": lookup, "pooled": pooled,
            "unmasked": hidden.mean(axis=1), "normalized": manual, "actual": actual,
            "max_absolute_error": float(np.max(np.abs(manual - actual))), "modules": modules}


def prepare_reranker(download=False) -> Path:
    from huggingface_hub import snapshot_download
    files = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]
    path = Path(snapshot_download(RERANK_ID, revision=RERANK_REVISION,
                cache_dir=TOPIC / "outputs" / "model-cache", local_files_only=not download,
                allow_patterns=files, token=False))
    if not all((path / name).is_file() for name in files):
        raise RuntimeError("Incomplete reranker cache; run visualizations.py --prepare-model")
    return path


def rerank(semantic, k: int) -> dict:
    import torch
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(str(prepare_reranker()), device="cpu", local_files_only=True,
                         trust_remote_code=False, token=False, activation_fn=torch.nn.Identity(),
                         model_kwargs={"attn_implementation": "eager"})
    query = JUDGED_QUERIES[0]["text"]
    order = rank_scores(semantic["dense_scores"][:1], k)[0]
    values = np.asarray(model.predict([(query, CORPUS[i]["text"]) for i in order], show_progress_bar=False))
    final = order[rank_scores(values[None], len(order))[0]]
    return {"query": query, "candidate_indices": order, "logits": values,
            "reranked_indices": final, "model": RERANK_ID, "revision": RERANK_REVISION}


def semantic_experiment(encoder, cache_dir: Path, model_id=MODEL_ID, revision=MODEL_REVISION, top_k=5) -> dict:
    texts = [row["text"] for row in CORPUS]
    vectors = embeddings_cached(texts, encoder, cache_dir, model_id, revision)
    queries = embeddings_cached([q["text"] for q in JUDGED_QUERIES], encoder, cache_dir, model_id, revision)
    probes = embeddings_cached([p[1] for p in PROBES], encoder, cache_dir, model_id, revision)
    pca = PCA(n_components=3, svd_solver="full").fit(vectors)
    vectorizer = TfidfVectorizer()
    sparse = vectorizer.fit_transform(texts)
    lexical = (vectorizer.transform([q["text"] for q in JUDGED_QUERIES]) @ sparse.T).toarray()
    dense_scores = pairwise_scores(queries, vectors)
    retrieval = []
    k = top_k
    for i, query in enumerate(JUDGED_QUERIES):
        dense = rank_scores(dense_scores[i:i+1], len(CORPUS))[0]
        lexical_order = rank_scores(lexical[i:i+1], len(CORPUS))[0]
        hybrid = rrf(dense, lexical_order)
        retrieval.append({"query": query, "k": k, "dense_order": dense,
                          "sparse_order": lexical_order, "hybrid_order": hybrid,
                          "metrics": {method: precision_recall([CORPUS[j]["id"] for j in order], query["relevant"], k)
                                      for method, order in [("dense", dense), ("sparse", lexical_order), ("RRF", hybrid)]}})
    return {"vectors": vectors, "queries": queries, "probes": probes,
            "pca": pca, "coordinates": pca.transform(vectors), "query_coordinates": pca.transform(queries),
            "probe_coordinates": PCA(n_components=3, svd_solver="full").fit_transform(probes),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "dense_scores": dense_scores, "lexical_scores": lexical,
            "sparse": sparse, "vocabulary": vectorizer.get_feature_names_out(),
            "probe_scores": pairwise_scores(probes, probes), "retrieval": retrieval}
