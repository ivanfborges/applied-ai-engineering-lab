"""Fixed synthetic fixtures, geometry and deterministic explanatory scenarios."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from memory_engine import Access, MemoryEngine, Record, integer, nonnegative, unit

SEED = 94
NOW = 40.0
ACCESS = Access()
TOPICS = ("Database troubleshooting", "Document processing", "Cloud infrastructure",
          "User preferences", "Programming languages", "Unrelated information")


def fixture(size: int = 32, seed: int = SEED) -> MemoryEngine:
    """Known controls plus unique irrelevant distractors; all information is fictional."""
    integer(size, "size", 24)
    integer(seed, "seed")
    rng = np.random.default_rng(seed)
    records = [
        Record("db-fact", "Database configuration uses PostgreSQL pooling.", "semantic", source="verified-tool"),
        Record("db-incident", "Database connection timeout resolved by reducing batch size.",
               event_timestamp=20, available_at=20, valid_from=20, importance=0.9, source="verified-tool"),
        Record("editor-v1", "Preferred editor is Vim.", "profile", profile_key="editor"),
        Record("language", "Preferred programming language is Python.", "profile", profile_key="language"),
        Record("procedure", "Troubleshooting database connection timeout: inspect logs and connection limits.",
               "procedural", source="verified-tool", importance=0.8),
        Record("task", "Database investigation awaiting logs in this session.", scope="short-term",
               session_id="session-2", event_timestamp=38, available_at=38, valid_from=38, valid_until=42),
        Record("other-session", "Database connection timeout current task.", scope="short-term", session_id="session-9"),
        Record("foreign-user", "Database connection timeout editor private configuration.", user_id="user-b"),
        Record("foreign-tenant", "Database connection timeout editor private configuration.", tenant_id="tenant-b"),
        Record("late", "Database connection timeout backdated report.", event_timestamp=10,
               valid_from=10, available_at=50),
        Record("expired", "Database connection timeout old configuration.", valid_until=25),
        Record("unreliable", "Document router uses the wrong fictional queue label: red.", "semantic",
               source="unverified", confidence=0.2, importance=0.95, event_timestamp=39, available_at=39, valid_from=39),
        Record("router-correct", "Document router uses the verified queue label: blue.", "semantic", source="verified-tool"),
    ]
    engine = MemoryEngine(records)
    for version, start, editor in [(2, 15, "VS Code"), (3, 30, "PyCharm")]:
        engine.supersede(f"editor-v{version-1}", Record(f"editor-v{version}", f"Preferred editor is {editor}.",
                         "profile", profile_key="editor", event_timestamp=start, available_at=start,
                         valid_from=start, version=version), ACCESS)
    episodes = [
        ("episode-1", "Large PDF batch timeout on small worker.", "support"),
        ("episode-2", "Large PDF batch high latency on small worker.", "support"),
        ("episode-3", "Reduced PDF batch completed on small worker.", "support"),
        ("episode-4", "Small PDF batch failed during network outage.", "counterexample"),
        ("episode-5", "Large PDF batch succeeded on larger worker.", "counterexample"),
    ]
    for i, (id, content, _) in enumerate(episodes):
        engine.add(Record(id, content, event_timestamp=5+i, available_at=5+i, valid_from=5+i,
                          source="verified-tool", token_count=18))
    for i in range(size - len(engine.records)):
        day = float(rng.integers(1, 40))
        engine.add(Record(f"noise-{i:05d}", f"Fictional botanical catalog specimen zeta{i} amber quartz.",
                          "semantic", event_timestamp=day, available_at=day, valid_from=day,
                          importance=float(rng.uniform(0.1, 0.9)), confidence=0.8,
                          token_count=int(rng.integers(8, 40))))
    return engine


def geometry(size: int = 120, noise: float = 0.18, seed: int = SEED) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Six controlled clusters in 8D; PCA fits ORIGINAL vectors for display only."""
    integer(size, "size", 6)
    if size > 10000:
        raise ValueError("geometry is bounded to 10000 points")
    nonnegative(noise, "noise")
    integer(seed, "seed")
    rng = np.random.default_rng(seed)
    centers = np.eye(8)[:6]
    groups = np.arange(size) % 6
    vectors = centers[groups] + rng.normal(0, noise, (size, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    meta = pd.DataFrame({"memory_id": [f"vector-{i:04d}" for i in range(size)],
                         "topic": [TOPICS[g] for g in groups],
                         "memory_type": [tuple(("episodic", "semantic", "profile", "procedural"))[i % 4] for i in range(size)],
                         "tenant_id": ["tenant-b" if i % 13 == 0 else "tenant-a" for i in range(size)],
                         "user_id": ["user-b" if i % 7 == 0 else "user-a" for i in range(size)]})
    return vectors, meta, centers


def projection(vectors: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit PCA on memories only; transform the query with the same frozen mapping."""
    pca = PCA(n_components=3, svd_solver="full").fit(vectors)
    return pca.transform(vectors), pca.transform(query[None, :])[0], float(pca.explained_variance_ratio_.sum())


def timeline(day: int, deleted: bool = False) -> pd.DataFrame:
    """Current knowledge at `day`; deletion destroys even historical preference recall."""
    integer(day, "day", 1)
    if day > 60:
        raise ValueError("timeline supports Days 1–60")
    engine = fixture()
    if deleted or day >= 45:
        engine.delete(ACCESS, profile_key="editor")
    rows = []
    for m in engine.records.values():
        if m.profile_key == "editor":
            rows.append({**asdict(m), "reason": engine.reason(m, ACCESS, day)})
    return pd.DataFrame(rows)


def session_story() -> pd.DataFrame:
    """Each response is a deterministic template built from CURRENT or retrieved evidence."""
    rows = []
    store = MemoryEngine()
    steps = [
        ("session-1", "Use Python examples.", Record("language-1", "Python", "profile", profile_key="language")),
        ("session-1", "Database is PostgreSQL.", Record("configuration", "PostgreSQL", "semantic")),
        ("session-1", "A database timeout occurred.", Record("timeout", "Database timeout", scope="short-term")),
        ("session-1", "Verified outcome: smaller batches completed.", Record("outcome", "Smaller batches completed", source="verified-tool")),
        ("session-2", "New session: what database did we use?", None),
        ("session-2", "Use TypeScript from now on.", None),
        ("session-2", "Recall my language and the validated timeout outcome.", None),
    ]
    for step, (session, request, new) in enumerate(steps, 1):
        actor = replace(ACCESS, session_id=session)
        if new is not None:
            store.add(replace(new, event_timestamp=step, available_at=step, valid_from=step))
        if step == 6:
            store.supersede("language-1", Record("language-2", "TypeScript", "profile", profile_key="language",
                             version=2, event_timestamp=6, available_at=6, valid_from=6), actor)
        used = []
        if step == 5:
            used = [store.records["configuration"]]
        elif step == 7:
            used = [store.records["language-2"], store.records["outcome"]]
        elif new is not None:
            used = [store.records[new.memory_id]]
        elif step == 6:
            used = [store.records["language-2"]]
        assert all(store.reason(m, actor, step) == "eligible" for m in used)
        rows.append({"step": step, "session": session, "request": request,
                     "without_memory": "Current request only: " + request,
                     "with_memory": "Reconstructed evidence: " + "; ".join(m.content for m in used),
                     "used_ids": ", ".join(m.memory_id for m in used), "stored_records": len(store.records)})
    return pd.DataFrame(rows)


def consolidation(approved: bool = False, min_support: int = 3) -> tuple[Record, pd.DataFrame]:
    """Heuristic evidence accounting; approval is simulated, never the author's review."""
    integer(min_support, "min_support", 1)
    engine = fixture()
    evidence = [m for m in engine.records.values() if m.memory_id.startswith("episode-")]
    rows = [{"memory_id": m.memory_id, "content": m.content, "source": m.source,
             "role": "support" if i < 3 else "counterexample"} for i, m in enumerate(evidence)]
    support, contradiction = 3, 2
    confidence = support / (support + contradiction)
    status = "active" if approved and support >= min_support else "candidate"
    candidate = Record("candidate-semantic", "Large PDF batches may raise timeout risk on constrained workers; validate applicability.",
                       "semantic", event_timestamp=10, available_at=10, valid_from=10,
                       confidence=confidence, source="deterministic-consolidation", status=status,
                       provenance=tuple(m.memory_id for m in evidence), token_count=24)
    return candidate, pd.DataFrame(rows)


def context_candidates(count: int = 10, redundancy: float = 0.3, seed: int = SEED) -> pd.DataFrame:
    """Explicit synthetic token costs; same additive score for all packing comparisons."""
    integer(count, "count", 1)
    if count > 30:
        raise ValueError("context experiment supports <=30 candidates")
    unit(redundancy, "redundancy")
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        group = 0 if i < int(count * redundancy) else i
        rows.append({"memory_id": f"context-{i:02d}", "content": f"synthetic evidence topic{group}",
                     "token_count": int(rng.integers(8, 100)), "score": float(rng.uniform(0.2, 1)),
                     "eligible": i % 9 != 8, "selected": False,
                     "reason": "eligible" if i % 9 != 8 else "expired", "group": group})
    return pd.DataFrame(rows)


def write_schedule(asynchronous: bool) -> pd.DataFrame:
    """Constructed milliseconds, not measured service latency."""
    stages = [("Observe", 0, 20), ("Extract", 20, 80), ("Validate", 100, 40), ("Store", 140, 30)]
    response = 20 if asynchronous else 170
    rows = [{"stage": stage, "start_ms": start, "duration_ms": duration} for stage, start, duration in stages]
    rows.append({"stage": "Response ready", "start_ms": response, "duration_ms": 1})
    return pd.DataFrame(rows)
