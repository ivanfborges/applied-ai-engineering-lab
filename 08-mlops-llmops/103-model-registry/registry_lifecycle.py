"""Selection rules and deterministic deployment and RAG teaching fixtures."""

import hashlib
import json
import math

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def pareto_versions(rows):
    objectives = np.array([(-r["f1"], r["p95_ms"], r["size_kib"]) for r in rows])
    return [
        row["version"] for row, point in zip(rows, objectives)
        if not np.any(np.all(objectives <= point, axis=1) & np.any(objectives < point, axis=1))
    ]


def promotion_policy(rows, min_f1, max_p95_ms, max_kib):
    if not all(math.isfinite(value) for value in (min_f1, max_p95_ms, max_kib)):
        raise ValueError("promotion thresholds must be finite")
    if not 0 <= min_f1 <= 1 or min(max_p95_ms, max_kib) < 0:
        raise ValueError("thresholds require F1 in [0, 1] and nonnegative caps")
    eligible = [
        row for row in rows
        if row["f1"] >= min_f1 and row["p95_ms"] <= max_p95_ms and row["size_kib"] <= max_kib
    ]
    winner = min(eligible, key=lambda r: (-r["f1"], r["p95_ms"], r["size_kib"], r["version"]),
                 default=None)
    return {"eligible": [r["version"] for r in eligible],
            "selected": winner["version"] if winner else None}


def default_thresholds(rows):
    baseline = rows[0]
    return {
        "min_f1": max(0.0, baseline["f1"] - 0.05),
        "max_p95_ms": baseline["p95_ms"] * 1.25,
        "max_kib": baseline["size_kib"] * 1.25,
    }


def deployment_events(baseline=1, candidate=3):
    """Use a recorded endpoint revision as the rollback target."""
    if type(baseline) is not int or type(candidate) is not int or min(baseline, candidate) < 1:
        raise ValueError("deployment versions must be positive integers")
    if baseline == candidate:
        raise ValueError("candidate must differ from the deployed version")
    previous = {"version": baseline, "revision": f"endpoint-v{baseline}-r7"}
    proposed = {"version": candidate, "revision": f"endpoint-v{candidate}-r8"}
    # Shares refer to the old and new endpoint revisions, independent of the alias.
    steps = [
        ("Register baseline", [baseline], None, None, 0, 0, "pending"),
        ("Deploy initial champion", [baseline], baseline, None, 100, 0, "pending"),
        ("Register candidate", [baseline, candidate], baseline, candidate, 100, 0, "pending"),
        ("Offline evaluation passes", [baseline, candidate], baseline, candidate, 100, 0, "offline passed"),
        ("Simulated approval granted", [baseline, candidate], baseline, candidate, 100, 0, "approved"),
        ("Move champion alias", [baseline, candidate], candidate, candidate, 100, 0, "approved"),
        ("Start canary", [baseline, candidate], candidate, candidate, 90, 10, "approved"),
        ("Increase canary share", [baseline, candidate], candidate, candidate, 25, 75, "approved"),
        ("Detect operational regression", [baseline, candidate], candidate, candidate, 25, 75, "suspended"),
        ("Restore recorded deployment", [baseline, candidate], candidate, candidate, 100, 0, "suspended"),
        ("Reconcile champion alias", [baseline, candidate], baseline, candidate, 100, 0, "suspended"),
    ]
    events = []
    for name, versions, champion, challenger, old, new, approval in steps:
        traffic = {rev["revision"]: share for rev, share in ((previous, old), (proposed, new)) if share}
        serving = [rev for rev, share in ((previous, old), (proposed, new)) if share]
        events.append({
            "event": name, "registered": versions, "champion": champion, "candidate": challenger,
            "serving": serving, "traffic_pct": traffic, "approval": approval, "rollback_target": previous,
        })
    return events


def simulate_telemetry(seed, events):
    """Quantiles are computed over simulated per-request samples in each window."""
    rng = np.random.default_rng(seed)
    phases = [
        ("Stable baseline", 1, 4, False), ("Canary", 6, 4, False), ("Traffic ramp", 7, 4, False),
        ("Regression", 8, 4, True), ("Rollback initiated", 8, 2, True),
        ("Recovery verification", 9, 4, False),
    ]
    rows = []
    alerts = []
    for phase, event_index, windows, degraded in phases:
        event = events[event_index]
        for _ in range(windows):
            volume = int(rng.integers(380, 521))
            by_version = []
            all_latencies, all_errors, all_success = [], [], []
            allocated = 0
            for index, endpoint in enumerate(event["serving"]):
                revision = endpoint["revision"]
                share = event["traffic_pct"][revision]
                count = volume - allocated if index == len(event["serving"]) - 1 else round(volume * share / 100)
                allocated += count
                incident = degraded and endpoint["version"] == event["candidate"]
                latency = rng.lognormal(np.log(310 if incident else 65), 0.23, count)
                errors = rng.random(count) < (0.12 if incident else 0.004)
                success = (~errors) & (rng.random(count) < (0.77 if incident else 0.95))
                measured = {
                    **endpoint, "share_pct": share, "requests": count,
                    "p95_ms": float(np.quantile(latency, 0.95)),
                    "error_pct": float(100 * errors.mean()), "success_pct": float(100 * success.mean()),
                    "utilization_pct": float(np.clip(rng.normal(88 if incident else 32 + share / 5, 3), 0, 100)),
                }
                by_version.append(measured)
                all_latencies.extend(latency)
                all_errors.extend(errors)
                all_success.extend(success)
            p95 = float(np.quantile(all_latencies, 0.95))
            row = {
                "window": len(rows), "phase": phase, "requests": volume, "p95_ms": p95,
                "error_pct": float(100 * np.mean(all_errors)),
                "success_pct": float(100 * np.mean(all_success)),
                "utilization_pct": max(r["utilization_pct"] for r in by_version),
                "by_version": by_version, "breach": p95 > 180, "champion": event["champion"],
            }
            if row["breach"]:
                alerts.append(row["window"])
            rows.append(row)
    return {"data_kind": "synthetic operational telemetry", "latency_limit_ms": 180,
            "alert_window": alerts[0] if alerts else None, "windows": rows}


RAG_COMPONENTS = {
    "foundation_model": "Foundation model",
    "prompt": "System prompt",
    "embedding": "Embedding model",
    "corpus": "Document corpus",
    "chunking": "Chunking strategy",
    "index": "Vector index",
    "retriever": "Retriever",
    "reranker": "Reranker",
    "agent": "Agent workflow",
    "tools": "Tool schemas",
    "guardrails": "Guardrails",
    "evaluation": "Evaluation dataset",
}
INDEX_INPUTS = ("embedding", "corpus", "chunking")
QUESTION = "How long is the return window for a damaged package?"
DOCUMENTS = {
    "returns": "Standard returns are accepted within fifteen days of delivery.",
    "damage": "Report a damaged package to support. Include photos of the shipping box.",
    "payment": "Payment disputes are handled by the billing support team.",
}


def validate_manifests(manifests):
    seen = set()
    previous = None
    for manifest in manifests:
        release = manifest["release"]
        components = manifest["components"]
        if not isinstance(release, str) or not release or release in seen:
            raise ValueError("release IDs must be unique nonempty strings")
        if set(components) != RAG_COMPONENTS.keys() or any(
            not isinstance(value, str) or not value for value in components.values()
        ):
            raise ValueError("every RAG component requires an explicit version")
        if previous is not None and any(previous[key] != components[key] for key in INDEX_INPUTS):
            if previous["index"] == components["index"]:
                raise ValueError("changed index inputs require a new index version")
        previous = components
        seen.add(release)


def rag_releases():
    manifests = []
    base = {
        "foundation_model": "mock-provider-model@1", "prompt": "prompt@1",
        "embedding": "tfidf-word@1", "corpus": "corpus@1", "chunking": "document@1",
        "retriever": "cosine-top2@1", "reranker": "disabled@1", "agent": "retrieval-only@1",
        "tools": "read-schema@1", "guardrails": "cite-evidence@1", "evaluation": "golden-fixture@1",
    }
    for release in "ABC":
        documents = DOCUMENTS.copy()
        config = base.copy()
        if release in "BC":
            config["prompt"] = "prompt@2"
        if release == "C":
            config["corpus"] = "corpus@2"
            documents["damaged_returns"] = "The return window for a damaged package is thirty days after delivery."
        index_inputs = {key: config[key] for key in INDEX_INPUTS}
        index_inputs["documents"] = documents
        digest = hashlib.sha256(json.dumps(index_inputs, sort_keys=True).encode()).hexdigest()
        config["index"] = f"tfidf:{digest[:12]}"
        vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        features = vectorizer.fit_transform(list(documents.values()))
        scores = cosine_similarity(vectorizer.transform([QUESTION]), features)[0]
        ranking = sorted(zip(documents, scores), key=lambda pair: (-pair[1], pair[0]))[:2]
        manifests.append({
            "release": release, "components": config, "question": QUESTION,
            "evidence": [{"document": key, "score": float(score), "text": documents[key]}
                         for key, score in ranking],
        })
    validate_manifests(manifests)
    return manifests
