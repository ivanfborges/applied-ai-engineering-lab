"""Educational visual-lab engine; synthetic day timestamps and token costs.

This extends the visual experiments without changing the analytical example.
Identity and source labels are trusted inputs in this offline simulation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from from_scratch import composite_scores, cosine_scores, recency_scores

TYPES = ("episodic", "semantic", "profile", "procedural")
COLORS = {"episodic": "#e58b35", "semantic": "#38a877", "profile": "#9f7aea",
          "procedural": "#29b6cf", "query": "#e7bb41", "rejected": "#dc5d64",
          "short-term": "#528ddd", "long-term": "#c4cdd7"}


def nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def unit(value: float, name: str) -> None:
    nonnegative(value, name)
    if value > 1:
        raise ValueError(f"{name} must be <= 1")


def normalize_weights(values: Sequence[float]) -> np.ndarray:
    """Convert nonnegative slider values to a convex combination; reject all zero."""
    w = np.asarray(values, dtype=float)
    if w.shape != (4,) or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("use four finite nonnegative weights with a positive total")
    w = w / w.max()
    return w / w.sum()


@dataclass(frozen=True)
class Access:
    tenant_id: str = "tenant-a"
    user_id: str = "user-a"
    session_id: str = "session-2"

    def __post_init__(self) -> None:
        if any(not isinstance(s, str) or not s.strip() for s in asdict(self).values()):
            raise ValueError("access identifiers must be nonempty strings")


@dataclass(frozen=True)
class Record:
    memory_id: str
    content: str
    memory_type: str = "episodic"
    scope: str = "long-term"
    tenant_id: str = "tenant-a"
    user_id: str = "user-a"
    session_id: str = "session-1"
    event_timestamp: float = 1.0
    available_at: float = 1.0
    valid_from: float = 1.0
    valid_until: float | None = None
    end_available_at: float | None = None
    importance: float = 0.5
    confidence: float = 1.0
    source: str = "explicit-user"
    token_count: int = 12
    version: int = 1
    status: str = "active"
    profile_key: str | None = None
    embedding: tuple[float, ...] = ()
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("memory_id", "content", "tenant_id", "user_id", "session_id", "source"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        if self.memory_type not in TYPES or self.scope not in ("short-term", "long-term"):
            raise ValueError("unknown memory type or persistence scope")
        if self.status not in ("active", "candidate", "superseded", "invalidated"):
            raise ValueError("unknown status")
        for name in ("event_timestamp", "available_at", "valid_from"):
            nonnegative(getattr(self, name), name)
        if self.available_at < self.event_timestamp:
            raise ValueError("event must not occur after availability")
        if self.valid_until is not None:
            nonnegative(self.valid_until, "valid_until")
            if self.valid_until <= self.valid_from:
                raise ValueError("validity interval must have positive length")
        if self.end_available_at is not None:
            nonnegative(self.end_available_at, "end_available_at")
            if self.valid_until is None or self.end_available_at < self.available_at:
                raise ValueError("known end requires an interval and cannot predate ingestion")
        if self.status in ("superseded", "invalidated") and self.end_available_at is None:
            raise ValueError("closed status requires the date when closure became known")
        for name in ("importance", "confidence"):
            unit(getattr(self, name), name)
        integer(self.token_count, "token_count", 1)
        integer(self.version, "version", 1)
        if self.memory_type == "profile" and not self.profile_key:
            raise ValueError("profiles need an explicit key")
        if self.embedding and (not np.isfinite(self.embedding).all() or not np.any(self.embedding)):
            raise ValueError("stored synthetic vectors must be finite and nonzero")


class MemoryEngine:
    """Immutable records, local atomic corrections and hard retrieval filters."""

    def __init__(self, records: Iterable[Record] = ()) -> None:
        self.records: dict[str, Record] = {}
        for record in records:
            self.add(record)

    @staticmethod
    def owns(record: Record, access: Access) -> bool:
        return (record.tenant_id, record.user_id) == (access.tenant_id, access.user_id)

    def add(self, record: Record, *, actor: Access | None = None,
            validate_write: bool = False, approved_procedure: bool = False) -> None:
        if record.memory_id in self.records:
            raise ValueError("duplicate memory ID")
        if actor is not None and not self.owns(record, actor):
            raise ValueError("write outside actor namespace")
        if validate_write and (record.confidence < 0.7 or record.source not in ("explicit-user", "verified-tool")):
            raise ValueError("write rejected by synthetic provenance policy")
        if validate_write and record.memory_type == "procedural" and not approved_procedure:
            raise ValueError("procedural writes need explicit approval")
        if record.memory_type == "profile":
            for old in self.records.values():
                old_namespace = (old.tenant_id, old.user_id, old.profile_key, old.scope,
                                 old.session_id if old.scope == "short-term" else None)
                new_namespace = (record.tenant_id, record.user_id, record.profile_key, record.scope,
                                 record.session_id if record.scope == "short-term" else None)
                if old.memory_type != "profile" or old_namespace != new_namespace:
                    continue
                if ((old.valid_until is None or record.valid_from < old.valid_until)
                        and (record.valid_until is None or old.valid_from < record.valid_until)):
                    raise ValueError("overlapping profile intervals; supersede instead")
        self.records[record.memory_id] = record

    def reason(self, record: Record, access: Access, now: float,
               memory_type: str = "all", *, filters: bool = True) -> str:
        """Explain hard rejection. Bypass is only for labeled unsafe comparisons."""
        nonnegative(now, "now")
        if memory_type not in (*TYPES, "all"):
            raise ValueError("unknown memory type filter")
        if not filters:
            return "eligible (unsafe bypass)"
        if not self.owns(record, access):
            return "unauthorized"
        if record.scope == "short-term" and record.session_id != access.session_id:
            return "other session"
        if record.available_at > now:
            return "not yet available"
        if record.valid_from > now:
            return "not yet effective"
        if record.status == "candidate":
            return "unapproved candidate"
        end_known = record.end_available_at is None or record.end_available_at <= now
        if record.valid_until is not None and end_known and now >= record.valid_until:
            return record.status if record.status != "active" else "expired"
        if memory_type != "all" and record.memory_type != memory_type:
            return "type filter"
        return "eligible"

    def supersede(self, old_id: str, new: Record, actor: Access) -> None:
        old = self.records.get(old_id)
        if old is None or not self.owns(old, actor) or not self.owns(new, actor):
            raise ValueError("record unavailable in actor namespace")
        if (old.memory_type, old.scope, old.profile_key, old.session_id) != (new.memory_type, new.scope, new.profile_key, new.session_id):
            raise ValueError("preserve type, scope, originating session and profile key")
        if (old.valid_until is not None or new.valid_from <= old.valid_from
                or new.available_at < max(new.valid_from, old.available_at)
                or new.version != old.version + 1):
            raise ValueError("invalid version transition")
        candidate = MemoryEngine()
        candidate.records = dict(self.records)
        candidate.records[old_id] = replace(old, valid_until=new.valid_from,
                                            end_available_at=new.available_at, status="superseded")
        candidate.add(new)
        self.records = candidate.records

    def invalidate(self, memory_id: str, actor: Access, when: float) -> None:
        record = self.records.get(memory_id)
        nonnegative(when, "when")
        if record is None or not self.owns(record, actor) or when <= max(record.valid_from, record.available_at):
            raise ValueError("invalid invalidation")
        if record.valid_until is not None:
            raise ValueError("record already closed")
        self.records[memory_id] = replace(record, valid_until=when,
                                          end_available_at=when, status="invalidated")

    def delete(self, actor: Access, *, profile_key: str | None = None,
               memory_id: str | None = None) -> int:
        """Physically remove matching live records; no historical recovery in this store."""
        ids = [m.memory_id for m in self.records.values() if self.owns(m, actor)
               and (profile_key is None or m.profile_key == profile_key)
               and (memory_id is None or m.memory_id == memory_id)]
        for key in ids:
            del self.records[key]
        return len(ids)

    def table(self) -> pd.DataFrame:
        """Debug view of synthetic data only, not an authorization-aware service API."""
        return pd.DataFrame([asdict(m) for m in self.records.values()])

    def rank(self, query: str, access: Access, now: float, *, memory_type: str = "all",
             half_life: float = 30, weights: Sequence[float] = (0.6, 0.2, 0.1, 0.1),
             threshold: float = 0.05, filters: bool = True,
             relevance_gate: bool = True) -> pd.DataFrame:
        """Score only eligible text. Return explicit reasons for every synthetic row."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty")
        unit(threshold, "threshold")
        w = normalize_weights(weights)
        recency_scores([], half_life)
        nonnegative(now, "now")
        if memory_type not in (*TYPES, "all"):
            raise ValueError("unknown memory type filter")
        all_records = sorted(self.records.values(), key=lambda m: m.memory_id)
        columns = ["memory_id", "content", "memory_type", "scope", "tenant_id", "user_id",
                   "source", "token_count", "version", "status", "reason", "eligible", "relevance",
                   "recency", "importance", "confidence", "similarity_part", "recency_part",
                   "importance_part", "confidence_part", "score", "rank", "selected"]
        reasons = {m.memory_id: self.reason(m, access, now, memory_type, filters=filters) for m in all_records}
        candidates = [m for m in all_records if reasons[m.memory_id].startswith("eligible")]
        relevance = np.zeros(len(candidates))
        if candidates:
            vectorizer = TfidfVectorizer(stop_words="english")
            if any(vectorizer.build_analyzer()(m.content) for m in candidates):
                matrix = vectorizer.fit_transform([m.content for m in candidates])
                relevance = np.clip((matrix @ vectorizer.transform([query]).T).toarray().ravel(), 0, 1)
        values: dict[str, dict] = {}
        if candidates:
            recency = recency_scores([max(0, now - m.event_timestamp) for m in candidates], half_life)
            scores = composite_scores(relevance, recency, [m.importance for m in candidates],
                                      [m.confidence for m in candidates], w)
            for m, v, r, s in zip(candidates, relevance, recency, scores):
                values[m.memory_id] = dict(relevance=float(v), recency=float(r), score=float(s))
                if relevance_gate and (v <= 0 or v < threshold):
                    reasons[m.memory_id] = "below relevance threshold"
        rows = []
        for m in all_records:
            signals = values.get(m.memory_id, dict(relevance=0.0, recency=0.0, score=0.0))
            row = {key: getattr(m, key) for key in columns if hasattr(m, key)}
            row.update(signals, reason=reasons[m.memory_id], eligible=reasons[m.memory_id].startswith("eligible"),
                       rank=0, selected=False)
            row.update(dict(zip(("similarity_part", "recency_part", "importance_part", "confidence_part"),
                                w * [signals["relevance"], signals["recency"], m.importance, m.confidence])))
            # Rejected records have no scoring contribution; metadata is shown separately.
            if m.memory_id not in values:
                row.update({key: 0.0 for key in ("similarity_part", "recency_part", "importance_part", "confidence_part")})
            rows.append(row)
        table = pd.DataFrame(rows, columns=columns)
        if not table.empty:
            table = table.sort_values(["eligible", "score", "memory_id"], ascending=[False, False, True]).reset_index(drop=True)
            table.loc[table.eligible, "rank"] = np.arange(1, int(table.eligible.sum()) + 1)
        return table


def select_context(table: pd.DataFrame, budget: int, strategy: str = "score", top_k: int | None = None,
                   redundancy: float = 0.0) -> pd.DataFrame:
    """Compare score, density and exact 0/1 packing under the SAME additive utility.

    `diversity` is a separate greedy objective with a lexical-overlap penalty.
    Costs are synthetic tokens, not measured provider tokenizer lengths.
    """
    integer(budget, "budget")
    if top_k is not None:
        integer(top_k, "top_k")
    unit(redundancy, "redundancy")
    if strategy not in ("score", "density", "exact", "diversity"):
        raise ValueError("unknown context strategy")
    result = table.copy(deep=True).reset_index(drop=True)
    if result.empty:
        return result
    required = {"memory_id", "content", "score", "token_count", "eligible"}
    if not required <= set(result.columns):
        raise ValueError("context candidates lack required columns")
    if result.memory_id.duplicated().any() or result.memory_id.map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise ValueError("context IDs must be unique nonempty strings")
    if (not np.isfinite(result.score.to_numpy(dtype=float)).all()
            or not result.score.between(0, 1).all()):
        raise ValueError("context scores must be finite and in [0, 1]")
    if not result.token_count.map(lambda value: isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0).all():
        raise ValueError("context token costs must be positive integers")
    if not result.eligible.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("eligibility must contain booleans")
    candidates = result[result.eligible].copy()
    limit = len(candidates) if top_k is None else top_k
    if strategy == "exact" and (len(candidates) > 30 or budget > 4000):
        raise ValueError("educational exact solver supports <=30 candidates and <=4000 tokens")
    selected: list[int] = []
    if strategy == "exact":
        states: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {(0, 0): (0.0, ())}
        for index, row in candidates.iterrows():
            for (cost, count), (utility, ids) in list(states.items()):
                new_cost = cost + int(row.token_count)
                key = new_cost, count + 1
                candidate = utility + float(row.score), ids + (index,)
                if new_cost <= budget and count < limit and candidate[0] > states.get(key, (-1, ()))[0]:
                    states[key] = candidate
        selected = list(max(states.values(), key=lambda value: value[0])[1])
    else:
        candidates["priority"] = candidates.score / candidates.token_count if strategy == "density" else candidates.score
        candidates = candidates.sort_values(["priority", "memory_id"], ascending=[False, True])
        remaining = budget
        while len(candidates) and len(selected) < limit:
            fitting = candidates[candidates.token_count <= remaining].copy()
            if fitting.empty:
                break
            if strategy == "diversity" and selected:
                chosen_words = [set(result.loc[i, "content"].lower().split()) for i in selected]
                def adjusted(row: pd.Series) -> float:
                    words = set(row.content.lower().split())
                    overlap = max(len(words & old) / max(1, len(words | old)) for old in chosen_words)
                    return float(row.score) - redundancy * overlap
                fitting["priority"] = fitting.apply(adjusted, axis=1)
                fitting = fitting.sort_values(["priority", "memory_id"], ascending=[False, True])
            index = int(fitting.index[0])
            selected.append(index)
            remaining -= int(result.loc[index, "token_count"])
            candidates = candidates.drop(index)
    result["selected"] = False
    result.loc[selected, "selected"] = True
    result.loc[result.eligible & ~result.selected, "reason"] = "context budget / K"
    return result


def dense_retrieval(query: np.ndarray, vectors: np.ndarray, metadata: pd.DataFrame,
                    access: Access, top_k: int = 5, threshold: float = 0.0,
                    memory_type: str = "all") -> pd.DataFrame:
    """Signed cosine in ORIGINAL synthetic space; projection is for display only."""
    integer(top_k, "top_k")
    if not isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("dense threshold must be in [-1, 1]")
    if len(vectors) != len(metadata) or memory_type not in (*TYPES, "all"):
        raise ValueError("metadata alignment or type filter invalid")
    result = metadata.copy()
    result["cosine"] = cosine_scores(query, vectors)
    result["normalized_similarity"] = (result.cosine + 1) / 2
    result["authorized"] = (result.tenant_id == access.tenant_id) & (result.user_id == access.user_id)
    result["selected"] = False
    eligible = result[result.authorized & (result.cosine >= threshold)
                      & ((result.memory_type == memory_type) if memory_type != "all" else True)]
    indices = eligible.sort_values(["cosine", "memory_id"], ascending=[False, True]).head(top_k).index
    result.loc[indices, "selected"] = True
    return result
