"""Synthetic, process-local memory lifecycle. No LLM, API or automatic extraction."""

from dataclasses import dataclass, replace
from datetime import date
import json
import math

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import composite_scores, recency_scores


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _date(value, name):
    if type(value) is not date:
        raise ValueError(f"{name} must be a datetime.date (day resolution)")


def _unit(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"{name} must be finite and in [0, 1]")


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Scope:
    """Caller-supplied demo scope; production must derive it from authentication."""

    tenant_id: str
    user_id: str
    thread_id: str

    def __post_init__(self):
        for name in ("tenant_id", "user_id", "thread_id"):
            _text(getattr(self, name), name)


@dataclass(frozen=True)
class Memory:
    id: str
    tenant_id: str
    user_id: str
    kind: str
    text: str
    source: str
    effective_at: date
    available_at: date
    thread_id: str | None = None
    valid_until: date | None = None
    importance: float = 0.5
    confidence: float = 1.0
    profile_key: str | None = None

    def __post_init__(self):
        for name in ("id", "tenant_id", "user_id", "text", "source"):
            _text(getattr(self, name), name)
        if self.kind not in ("episodic", "semantic", "profile"):
            raise ValueError("kind must be episodic, semantic or profile")
        if self.thread_id is not None:
            _text(self.thread_id, "thread_id")
        for name in ("effective_at", "available_at"):
            _date(getattr(self, name), name)
        if self.available_at < self.effective_at:
            raise ValueError("available_at cannot precede effective_at")
        if self.valid_until is not None:
            _date(self.valid_until, "valid_until")
            if self.valid_until <= self.effective_at:
                raise ValueError("valid_until must follow effective_at")
        _unit(self.importance, "importance")
        _unit(self.confidence, "confidence")
        if self.kind == "profile":
            _text(self.profile_key, "profile_key")
            if self.thread_id is not None:
                raise ValueError("this example stores profiles across threads")
        elif self.profile_key is not None:
            raise ValueError("profile_key is only defined for profile records")


@dataclass(frozen=True)
class Hit:
    memory: Memory
    relevance: float
    recency: float
    score: float
    word_cost: int


def _owner(memory):
    return memory.tenant_id, memory.user_id


def _visible(memory, scope):
    return (_owner(memory) == (scope.tenant_id, scope.user_id)
            and memory.thread_id in (None, scope.thread_id))


def _profile_identity(memory):
    return memory.tenant_id, memory.user_id, memory.profile_key


class AgentMemory:
    """One-process store with explicit writes and immutable public records."""

    def __init__(self):
        self._records: dict[str, Memory] = {}

    def add(self, memory):
        if not isinstance(memory, Memory):
            raise ValueError("add requires a Memory record")
        if memory.id in self._records:
            raise ValueError("memory ID already exists")
        if memory.kind == "profile":
            for old in self._records.values():
                if old.kind != "profile" or _profile_identity(old) != _profile_identity(memory):
                    continue
                if (memory.effective_at < (old.valid_until or date.max)
                        and old.effective_at < (memory.valid_until or date.max)):
                    raise ValueError("overlapping profile versions; use supersede_profile")
        self._records[memory.id] = memory

    def eligible(self, scope, as_of):
        _date(as_of, "as_of")
        return tuple(m for m in self._records.values()
                     if _visible(m, scope)
                     and m.available_at <= as_of and m.effective_at <= as_of
                     and (m.valid_until is None or as_of < m.valid_until))

    def profile(self, scope, key, as_of):
        """Exact-key lookup avoids hoping a preference wins similarity ranking."""
        _text(key, "key")
        return next((m for m in self.eligible(scope, as_of)
                     if m.kind == "profile" and m.profile_key == key), None)

    def supersede_profile(self, scope, old_id, replacement):
        old = self._records.get(old_id)
        if old is None or not _visible(old, scope):
            raise ValueError("profile unavailable in this scope")
        if not isinstance(replacement, Memory) or old.kind != "profile" or replacement.kind != "profile":
            raise ValueError("updates require two profile records")
        if _profile_identity(old) != _profile_identity(replacement):
            raise ValueError("replacement must preserve tenant, user and profile key")
        if replacement.id in self._records or old.valid_until is not None:
            raise ValueError("replacement ID must be new and old version must be open")
        if (replacement.available_at != replacement.effective_at
                or replacement.effective_at <= max(old.effective_at, old.available_at)):
            raise ValueError("corrections must be immediate and strictly later; no backdating")
        # Validate the complete candidate state before making the update visible.
        candidate = AgentMemory()
        candidate._records = dict(self._records)
        candidate._records[old_id] = replace(old, valid_until=replacement.effective_at)
        candidate.add(replacement)
        self._records = candidate._records

    def forget_user(self, scope):
        """Remove this tenant/user's records across threads from this live store."""
        ids = [key for key, m in self._records.items()
               if _owner(m) == (scope.tenant_id, scope.user_id)]
        for key in ids:
            del self._records[key]
        return len(ids)

    def retrieve(self, query, scope, as_of, *, top_k=3, word_budget=80,
                 min_relevance=0.05, half_life=30.0,
                 weights=(0.6, 0.2, 0.1, 0.1)):
        _text(query, "query")
        _count(top_k, "top_k")
        _count(word_budget, "word_budget")
        _unit(min_relevance, "min_relevance")
        # Validate ranking controls even when there are no eligible records.
        recency_scores([], half_life)
        composite_scores([], [], [], [], weights)
        candidates = sorted(self.eligible(scope, as_of), key=lambda m: m.id)
        if not candidates or top_k == 0 or word_budget == 0:
            return []
        vectorizer = TfidfVectorizer(stop_words="english")
        analyzer = vectorizer.build_analyzer()
        if not any(analyzer(m.text) for m in candidates):
            return []
        # The query and ineligible memories cannot change the fitted vocabulary/IDF.
        matrix = vectorizer.fit_transform([m.text for m in candidates])
        relevance = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        relevance = np.clip(relevance, 0.0, 1.0)
        recency = recency_scores([(as_of - m.effective_at).days for m in candidates], half_life)
        scores = composite_scores(relevance, recency,
                                  [m.importance for m in candidates],
                                  [m.confidence for m in candidates], weights)
        hits = [Hit(m, float(v), float(r), float(s), len(m.text.split()))
                for m, v, r, s in zip(candidates, relevance, recency, scores)
                if v > 0 and v >= min_relevance]
        hits.sort(key=lambda h: (-h.score, h.memory.id))
        selected = []
        for hit in hits:
            if hit.word_cost <= word_budget:
                selected.append(hit)
                word_budget -= hit.word_cost
            if len(selected) == top_k:
                break
        return selected


def synthetic_store():
    """Fictional users, preferences, incidents and uncalibrated metadata."""
    store = AgentMemory()

    def add(id, kind, text, day, **kwargs):
        memory = Memory(id, "tenant-a", "user-1", kind, text, "synthetic fixture",
                        day, day, **kwargs)
        store.add(memory)
        return memory

    add("db-fact", "semantic", "Database service uses PostgreSQL connection pooling.",
        date(2026, 11, 1), importance=0.8)
    add("db-incident", "episodic", "Database connection timeout resolved after reducing batch size.",
        date(2026, 11, 20), importance=0.9)
    add("task", "episodic", "Database connection investigation is waiting for logs.",
        date(2026, 12, 2), thread_id="thread-a", valid_until=date(2026, 12, 4))
    add("editor-v1", "profile", "Preferred editor is Vim.", date(2026, 11, 1),
        profile_key="editor")
    current = Memory("editor-v2", "tenant-a", "user-1", "profile", "Preferred editor is VS Code.",
                     "synthetic explicit correction", date(2026, 11, 15), date(2026, 11, 15),
                     profile_key="editor")
    store.supersede_profile(Scope("tenant-a", "user-1", "thread-a"), "editor-v1", current)
    store.add(Memory("foreign-user", "tenant-a", "user-2", "semantic",
                     "Database connection timeout private record.", "synthetic fixture",
                     date(2026, 11, 1), date(2026, 11, 1)))
    store.add(Memory("foreign-tenant", "tenant-b", "user-1", "semantic",
                     "Database connection timeout private record.", "synthetic fixture",
                     date(2026, 11, 1), date(2026, 11, 1)))
    store.add(Memory("late-report", "tenant-a", "user-1", "episodic",
                     "Database connection timeout delayed incident report.", "synthetic late ingestion",
                     date(2026, 11, 25), date(2026, 12, 5)))
    return store


def run_demo():
    store = synthetic_store()
    scope = Scope("tenant-a", "user-1", "thread-a")
    now = date(2026, 12, 3)
    rows = []
    for name, query, thread, at in [
        ("database_current", "database connection timeout", "thread-a", now),
        ("database_other_thread", "database connection timeout", "thread-b", now),
        ("editor_historical", "preferred editor", "thread-a", date(2026, 11, 10)),
        ("editor_current", "preferred editor", "thread-a", now),
        ("unrelated", "volcano astronomy", "thread-a", now),
    ]:
        hits = store.retrieve(query, replace(scope, thread_id=thread), at)
        rows.append({"case": name, "ids": [h.memory.id for h in hits],
                     "words": sum(h.word_cost for h in hits)})
    before = store.profile(scope, "editor", date(2026, 11, 10))
    current = store.profile(scope, "editor", now)
    deleted = store.forget_user(scope)
    return {"synthetic": True, "as_of": now.isoformat(), "cases": rows,
            "profile_before": before.text, "profile_current": current.text,
            "deleted_records": deleted,
            "after_deletion": len(store.retrieve("database", scope, now))}


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
