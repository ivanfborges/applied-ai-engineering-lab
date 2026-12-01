"""Optional CPU inference from explicit local snapshots; never downloads models."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from synthetic_data import ALL_CLAIMS, ALL_SOURCES


MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_EMBEDDING_SNAPSHOT = (
    Path(__file__).resolve().parents[1] / "78-modern-embeddings" / "outputs" / "model-cache"
    / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / MINILM_REVISION
)


def snapshot_identity(path: Path) -> dict:
    if not path.is_dir() or not (path / "config.json").is_file():
        raise FileNotFoundError("A complete local snapshot with config.json is required; no download attempted")
    files = sorted(p for p in path.rglob("*") if p.is_file())
    hashes = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.relative_to(path).as_posix()] = digest.hexdigest()
    return {"snapshot_name": path.name, "file_sha256": hashes, "device": "cpu", "torch_threads": 1}


def sentence_embeddings(snapshot: Path) -> tuple[np.ndarray, dict]:
    """Use the pinned Day 78 model if its complete snapshot already exists."""
    identity = snapshot_identity(snapshot)
    if snapshot.name != MINILM_REVISION:
        raise ValueError(f"Expected pinned MiniLM snapshot revision {MINILM_REVISION}")
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError('Optional inference requires the canonical ".[dev,embeddings]" extra') from error
    torch.set_num_threads(1)
    model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True,
                                trust_remote_code=False, token=False)
    texts = [s.text for s in ALL_SOURCES] + [c.text for c in ALL_CLAIMS]
    for text in texts:
        if len(model.tokenizer.encode(text, add_special_tokens=True)) > model.max_seq_length:
            raise ValueError("An embedding input exceeds the model token limit; truncation is disabled")
    values = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return values, {**identity, "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                    "revision": MINILM_REVISION, "embedding_dimensions": int(values.shape[1]),
                    "max_sequence_tokens": int(model.max_seq_length),
                    "versions": {p: version(p) for p in ("sentence-transformers", "transformers", "torch")},
                    "origin": "measured local pretrained CPU inference"}


def nli_probabilities(snapshot: Path) -> tuple[np.ndarray, dict]:
    """Return [claim, source, E/C/N] using explicit classifier label names."""
    identity = snapshot_identity(snapshot)
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError('Optional inference requires the canonical ".[dev,embeddings]" extra') from error
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False,
                                              token=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False, token=False, use_safetensors=True,
    ).to("cpu").eval()
    names = {str(label).lower(): int(index) for index, label in model.config.id2label.items()}
    required = ("entailment", "contradiction", "neutral")
    if model.config.num_labels != 3 or set(names) != set(required):
        raise ValueError("NLI config must explicitly map entailment, contradiction and neutral; LABEL_n is ambiguous")
    pairs = [(source.text, claim.text) for claim in ALL_CLAIMS for source in ALL_SOURCES]
    output = []
    token_limit = min(512, getattr(model.config, "max_position_embeddings", 512),
                      tokenizer.model_max_length)
    with torch.inference_mode():
        for start in range(0, len(pairs), 8):
            batch = tokenizer([p[0] for p in pairs[start:start + 8]],
                              [p[1] for p in pairs[start:start + 8]],
                              padding=True, truncation=False, return_tensors="pt")
            if batch["input_ids"].shape[1] > token_limit:
                raise ValueError("NLI pair exceeds the explicit token limit; no truncation performed")
            probs = model(**batch).logits.softmax(dim=-1).cpu().numpy()
            output.extend(probs[:, [names[label] for label in required]])
    values = np.asarray(output).reshape(len(ALL_CLAIMS), len(ALL_SOURCES), 3)
    if not np.isfinite(values).all() or not np.allclose(values.sum(axis=2), 1, atol=1e-5):
        raise ValueError("NLI inference returned invalid probabilities; no replacement predictions generated")
    return values, {**identity, "config_labels": names,
                    "versions": {p: version(p) for p in ("transformers", "torch")},
                    "origin": "measured local pretrained CPU NLI; uncalibrated probabilities",
                    "pair_order": "claim-major, source-minor; premise=source, hypothesis=claim"}
