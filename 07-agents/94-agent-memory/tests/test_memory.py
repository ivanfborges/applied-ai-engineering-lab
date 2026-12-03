"""Numerical agreement and synthetic lifecycle controls, without an LLM."""

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import AgentMemory, Memory, Scope, run_demo, synthetic_store
from from_scratch import composite_scores, cosine_scores, recency_scores

NOW = date(2026, 12, 3)
SCOPE = Scope("tenant-a", "user-1", "thread-a")


def record(id="memory", **kwargs):
    values = dict(id=id, tenant_id="tenant-a", user_id="user-1", kind="semantic",
                  text="Database connection timeout.", source="synthetic test",
                  effective_at=date(2026, 11, 1), available_at=date(2026, 11, 1))
    values.update(kwargs)
    return Memory(**values)


def test_cosine_agrees_with_sklearn():
    rng = np.random.default_rng(94)
    query, vectors = rng.normal(size=7), rng.normal(size=(13, 7))
    np.testing.assert_allclose(cosine_scores(query, vectors),
                               cosine_similarity(vectors, query[None, :]).ravel(), atol=1e-14)


def test_large_finite_vectors_and_empty_candidates():
    np.testing.assert_allclose(cosine_scores([1e308, 1e308], [[1e308, 1e308]]), [1])
    assert cosine_scores([1, 0], np.empty((0, 2))).shape == (0,)
    np.testing.assert_allclose(cosine_scores([1, 0], [[-1, 0], [0, 1]]), [-1, 0])


@pytest.mark.parametrize("query,vectors", [
    ([0, 0], [[1, 0]]), ([1, 0], [[0, 0]]), ([1], [[1, 0]]),
    ([], [[]]), ([[1, 0]], [[1, 0]]), ([1, 0], [1, 0]),
    ([np.nan, 0], [[1, 0]]), ([1, 0], [[np.inf, 0]]),
])
def test_invalid_cosine(query, vectors):
    with pytest.raises(ValueError):
        cosine_scores(query, vectors)


def test_half_life_and_composite_hand_calculation():
    np.testing.assert_allclose(recency_scores([0, 30, 60]), [1, 0.5, 0.25])
    score = composite_scores([0.8], [0.5], [0.5], [1.0])
    np.testing.assert_allclose(score, [0.73])
    np.testing.assert_allclose(composite_scores([0.8], [0], [0], [0], (1, 0, 0, 0)), [0.8])


@pytest.mark.parametrize("ages,half_life", [([-1], 30), ([np.nan], 30),
                                                        ([1], 0), ([1], -1), ([1], np.inf)])
def test_invalid_decay(ages, half_life):
    with pytest.raises(ValueError):
        recency_scores(ages, half_life)


@pytest.mark.parametrize("weights", [(1, 1, 0, 0), (-1, 1, 1, 0),
                                    (np.nan, 0, 0, 1), (1, 0, 0)])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        composite_scores([1], [1], [1], [1], weights)


@pytest.mark.parametrize("signals", [([1.1], [1], [1], [1]),
                                     ([np.nan], [1], [1], [1]),
                                     ([1, 0], [1], [1], [1]),
                                     ([[1]], [1], [1], [1])])
def test_invalid_signals(signals):
    with pytest.raises(ValueError):
        composite_scores(*signals)


@pytest.mark.parametrize("kwargs", [
    {"id": ""}, {"tenant_id": " "}, {"source": ""}, {"text": ""},
    {"kind": "unknown"}, {"importance": np.nan}, {"confidence": 1.1},
    {"confidence": True}, {"thread_id": ""}, {"profile_key": "editor"},
    {"kind": "profile"}, {"kind": "profile", "profile_key": "editor", "thread_id": "a"},
    {"effective_at": datetime(2026, 11, 1)},
    {"available_at": date(2026, 10, 31)}, {"valid_until": date(2026, 11, 1)},
])
def test_invalid_memory(kwargs):
    with pytest.raises(ValueError):
        record(**kwargs)


@pytest.mark.parametrize("kwargs", [{"user_id": ""}, {"tenant_id": ""}, {"thread_id": ""}])
def test_invalid_scope(kwargs):
    with pytest.raises(ValueError):
        replace(SCOPE, **kwargs)


def test_filter_before_vectorizer_fit_and_ranking():
    store = AgentMemory()
    store.add(record())
    baseline = store.retrieve("database connection", SCOPE, NOW)
    for id, kwargs in [
        ("other-user", {"user_id": "user-2"}),
        ("other-tenant", {"tenant_id": "tenant-b"}),
        ("other-thread", {"thread_id": "thread-b"}),
        ("expired", {"valid_until": date(2026, 12, 1)}),
        ("not-yet-known", {"available_at": date(2026, 12, 5)}),
        ("future", {"effective_at": date(2026, 12, 5), "available_at": date(2026, 12, 5)}),
    ]:
        store.add(record(id, text="Database database connection connection private.", **kwargs))
    assert store.retrieve("database connection", SCOPE, NOW) == baseline


def test_thread_and_cross_thread_memory():
    store = synthetic_store()
    assert "task" in {m.id for m in store.eligible(SCOPE, NOW)}
    ids = {m.id for m in store.eligible(replace(SCOPE, thread_id="thread-b"), NOW)}
    assert "task" not in ids
    assert {"db-fact", "db-incident", "editor-v2"} <= ids


def test_effective_available_and_exclusive_end_boundaries():
    store = AgentMemory()
    store.add(record(available_at=date(2026, 11, 5), valid_until=date(2026, 11, 10)))
    assert not store.eligible(SCOPE, date(2026, 11, 4))
    assert len(store.eligible(SCOPE, date(2026, 11, 5))) == 1
    assert len(store.eligible(SCOPE, date(2026, 11, 9))) == 1
    assert not store.eligible(SCOPE, date(2026, 11, 10))


def test_profile_update_preserves_history_and_exact_key():
    store = synthetic_store()
    assert store.profile(SCOPE, "editor", date(2026, 11, 14)).id == "editor-v1"
    assert store.profile(SCOPE, "editor", date(2026, 11, 15)).id == "editor-v2"
    assert store.profile(SCOPE, "missing-key", NOW) is None
    assert store.profile(replace(SCOPE, user_id="user-2"), "editor", NOW) is None
    assert store.profile(SCOPE, "editor", date(2026, 10, 31)) is None


def test_duplicate_and_overlapping_profiles_are_rejected():
    store = synthetic_store()
    with pytest.raises(ValueError, match="already exists"):
        store.add(record("db-fact"))
    with pytest.raises(ValueError, match="overlapping"):
        store.add(record("bad-profile", kind="profile", profile_key="editor"))
    store.add(record("different-key", kind="profile", profile_key="frontend_language"))


@pytest.mark.parametrize("kwargs", [
    {"tenant_id": "tenant-b"}, {"user_id": "user-2"}, {"profile_key": "language"},
    {"id": "db-fact"}, {"available_at": date(2026, 12, 4)},
    {"effective_at": date(2026, 11, 10), "available_at": date(2026, 11, 10)},
])
def test_invalid_profile_update_is_atomic(kwargs):
    store = synthetic_store()
    before = store.eligible(SCOPE, NOW)
    replacement = record("editor-v3", kind="profile", profile_key="editor",
                         effective_at=NOW, available_at=NOW)
    with pytest.raises(ValueError):
        store.supersede_profile(SCOPE, "editor-v2", replace(replacement, **kwargs))
    assert store.eligible(SCOPE, NOW) == before


def test_unauthorized_update_and_already_superseded_version():
    store = synthetic_store()
    replacement = record("editor-v3", kind="profile", profile_key="editor",
                         effective_at=NOW, available_at=NOW)
    with pytest.raises(ValueError):
        store.supersede_profile(replace(SCOPE, tenant_id="tenant-b"), "editor-v2", replacement)
    with pytest.raises(ValueError):
        store.supersede_profile(SCOPE, "editor-v1", replacement)
    with pytest.raises(ValueError):
        store.supersede_profile(SCOPE, "db-fact", record("new-fact"))


def test_three_profile_versions():
    store = synthetic_store()
    store.supersede_profile(SCOPE, "editor-v2", record(
        "editor-v3", kind="profile", profile_key="editor", text="Preferred editor is PyCharm.",
        effective_at=date(2026, 12, 1), available_at=date(2026, 12, 1)))
    assert store.profile(SCOPE, "editor", date(2026, 11, 14)).id == "editor-v1"
    assert store.profile(SCOPE, "editor", date(2026, 11, 30)).id == "editor-v2"
    assert store.profile(SCOPE, "editor", date(2026, 12, 1)).id == "editor-v3"


@pytest.mark.parametrize("kwargs", [
    {"top_k": -1}, {"top_k": True}, {"word_budget": -1}, {"word_budget": 1.5},
    {"min_relevance": np.nan}, {"min_relevance": -0.1}, {"half_life": 0},
    {"weights": (1, 1, 0, 0)},
])
def test_invalid_retrieval_even_with_empty_store(kwargs):
    with pytest.raises(ValueError):
        AgentMemory().retrieve("database", SCOPE, NOW, **kwargs)


def test_abstention_does_not_turn_recency_into_relevance():
    store = synthetic_store()
    assert not store.retrieve("volcano astronomy", SCOPE, NOW, min_relevance=0,
                              weights=(0, 1, 0, 0))
    assert not store.retrieve("the and", SCOPE, NOW)
    assert not store.retrieve("database", SCOPE, NOW, top_k=0)
    assert not store.retrieve("database", SCOPE, NOW, word_budget=0)
    empty_vocabulary = AgentMemory()
    empty_vocabulary.add(record(text="the and a !"))
    assert not empty_vocabulary.retrieve("database", SCOPE, NOW)


def test_budget_skips_large_record_and_ties_use_id():
    store = AgentMemory()
    for id, text in [("a-long", "database " * 8), ("b-short", "database"), ("c-short", "database")]:
        store.add(record(id, text=text))
    hits = store.retrieve("database", SCOPE, NOW, word_budget=2, top_k=2)
    assert [h.memory.id for h in hits] == ["b-short", "c-short"]
    assert sum(h.word_cost for h in hits) == 2
    assert len(store.retrieve("database", SCOPE, NOW, top_k=1)) == 1


def test_forgetting_covers_history_future_and_all_threads_only_for_owner():
    store = synthetic_store()
    assert store.forget_user(SCOPE) == 6
    assert not store.eligible(SCOPE, NOW)
    assert not store.eligible(replace(SCOPE, thread_id="thread-b"), date(2026, 12, 10))
    assert store.profile(SCOPE, "editor", date(2026, 11, 10)) is None
    assert store.retrieve("database", replace(SCOPE, user_id="user-2"), NOW)
    assert store.retrieve("database", replace(SCOPE, tenant_id="tenant-b"), NOW)
    assert store.forget_user(SCOPE) == 0


def test_demo_is_deterministic_and_expected_cases_are_explicit():
    result = run_demo()
    assert result == run_demo()
    cases = {row["case"]: row["ids"] for row in result["cases"]}
    assert set(cases["database_current"]) == {"db-fact", "db-incident", "task"}
    assert set(cases["database_other_thread"]) == {"db-fact", "db-incident"}
    assert cases["editor_historical"] == ["editor-v1"]
    assert cases["editor_current"] == ["editor-v2"]
    assert cases["unrelated"] == []
    assert result["after_deletion"] == 0
