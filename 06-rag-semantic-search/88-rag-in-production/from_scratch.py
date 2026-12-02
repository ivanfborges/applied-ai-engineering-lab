"""Educational, single-process response cache; no authentication or semantic verifier."""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real


def nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


@dataclass(frozen=True)
class Scope:
    """Trusted caller supplies a fingerprint of the *effective* permission set."""

    tenant: str
    authorization_revision: str
    kb_version: str
    prompt_version: str = "prompt-v1"
    model_policy_version: str = "primary-fallback-v1"
    embedding_version: str = "constructed-v1"
    conversation_digest: str = "no-history"

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in asdict(self).values()):
            raise ValueError("Every scope field must be a nonempty string")


@dataclass(frozen=True)
class Answer:
    text: str
    source_id: str
    source_version: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in asdict(self).values()):
            raise ValueError("Answer text and provenance must be nonempty strings")


def cache_key(query: str, scope: Scope) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    if not isinstance(scope, Scope):
        raise ValueError("scope must be a Scope")
    payload = json.dumps([asdict(scope), query], sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def unit_vector(vector) -> tuple[float, ...]:
    try:
        values = tuple(vector)
    except TypeError as exc:
        raise ValueError("embedding must be a nonempty finite numeric vector") from exc
    if not values or any(isinstance(v, bool) or not isinstance(v, Real)
                         or not math.isfinite(v) for v in values):
        raise ValueError("embedding must be a nonempty finite numeric vector")
    # Scale before taking the norm to avoid overflow for large finite coordinates.
    scale = max(abs(v) for v in values)
    if scale == 0:
        raise ValueError("embedding cannot be zero")
    scaled = tuple(v / scale for v in values)
    norm = math.hypot(*scaled)
    return tuple(v / norm for v in scaled)


@dataclass(frozen=True)
class Entry:
    query: str
    scope: Scope
    answer: Answer
    expires_ms: float
    embedding: tuple[float, ...] | None


class ResponseCache:
    """Explicit monotonic simulated time, absolute TTL and bounded FIFO eviction."""

    def __init__(self, ttl_ms: float = 30_000, max_entries: int = 128):
        self.ttl_ms = nonnegative(ttl_ms, "ttl_ms")
        if self.ttl_ms == 0:
            raise ValueError("ttl_ms must be positive")
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self.entries: OrderedDict[str, Entry] = OrderedDict()
        self._last_ms = 0.0
        self._dimension: int | None = None

    def _advance(self, now_ms):
        now_ms = nonnegative(now_ms, "now_ms")
        if now_ms < self._last_ms:
            raise ValueError("cache clock cannot move backward")
        self._last_ms = now_ms
        for key in list(self.entries):
            if self.entries[key].expires_ms <= now_ms:
                del self.entries[key]
        return now_ms

    def _vector(self, embedding):
        vector = unit_vector(embedding)
        if self._dimension is not None and len(vector) != self._dimension:
            raise ValueError("embedding dimension does not match this cache")
        return vector

    def put(self, query: str, scope: Scope, answer: Answer, now_ms: float,
            embedding=None):
        key = cache_key(query, scope)
        if not isinstance(answer, Answer):
            raise ValueError("answer must be an Answer")
        vector = None if embedding is None else self._vector(embedding)
        now_ms = self._advance(now_ms)
        expiry = now_ms + self.ttl_ms
        if not math.isfinite(expiry):
            raise ValueError("expiry overflow")
        if vector is not None:
            self._dimension = len(vector)
        self.entries.pop(key, None)
        self.entries[key] = Entry(query, scope, answer, expiry, vector)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)

    def exact(self, query: str, scope: Scope, now_ms: float) -> Entry | None:
        key = cache_key(query, scope)
        self._advance(now_ms)
        return self.entries.get(key)

    def semantic(self, embedding, scope: Scope, now_ms: float,
                 threshold: float = 0.9) -> tuple[Entry | None, float | None]:
        if not isinstance(scope, Scope):
            raise ValueError("scope must be a Scope")
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("threshold must be finite and in [-1, 1]")
        vector = self._vector(embedding)
        self._advance(now_ms)
        best, score = None, -math.inf
        for entry in self.entries.values():
            if entry.scope != scope or entry.embedding is None:
                continue
            similarity = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(vector, entry.embedding))))
            if similarity > score:
                best, score = entry, similarity
        if best is None or score < threshold:
            return None, None
        return best, score


def demo() -> dict:
    scope = Scope("fictional-shop", "refund-readers-v1", "kb-v1")
    cache = ResponseCache(ttl_ms=1000)
    cache.put("Refund before 30 days?", scope,
              Answer("Eligible within 30 days.", "refund-policy", "kb-v1"),
              now_ms=0, embedding=[1.0, 0.0])
    # Hand-constructed vectors expose a false hit; these are not model embeddings.
    hit, score = cache.semantic([0.999, 0.01], scope, now_ms=1, threshold=0.99)
    return {
        "synthetic": True,
        "incoming_query": "Refund after 30 days?",
        "cached_query": hit.query if hit else None,
        "cosine": score,
        "equivalent_intent_label": False,
        "accepted_by_similarity_only": hit is not None,
        "expired_at_boundary": cache.exact("Refund before 30 days?", scope, 1000) is None,
        "interpretation_status": "author review required",
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
