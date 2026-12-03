"""Visual-engine correctness, small exact optimization and synthetic metrics."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import STRATEGIES, evaluate, metrics, summary
from memory_engine import Access, MemoryEngine, Record, dense_retrieval, normalize_weights, select_context
from simulation_data import ACCESS, NOW, consolidation, context_candidates, fixture, geometry, session_story, timeline


@pytest.mark.parametrize("weights", [(0, 0, 0, 0), (-1, 1, 0, 0), (np.nan, 0, 1, 0), (1, 2)])
def test_invalid_slider_weights(weights):
    with pytest.raises(ValueError):
        normalize_weights(weights)


def test_weight_normalization_and_stability():
    np.testing.assert_allclose(normalize_weights([6, 2, 1, 1]), [.6, .2, .1, .1])
    np.testing.assert_allclose(normalize_weights([1e308]*4), [.25]*4)
    engine = fixture()
    pd.testing.assert_frame_equal(engine.rank("database", ACCESS, NOW), engine.rank("database", ACCESS, NOW))


@pytest.mark.parametrize("changes", [{"memory_type": "unknown"}, {"scope": "global"}, {"confidence": 2},
                                      {"event_timestamp": -1}, {"available_at": 0}, {"token_count": 0},
                                      {"version": 0}, {"embedding": (0, 0)}, {"embedding": (np.nan, 1)},
                                      {"valid_until": 1}, {"memory_type": "profile"},
                                      {"status": "invalidated"}])
def test_invalid_records(changes):
    with pytest.raises(ValueError):
        Record("a", "synthetic observation", **changes)


def test_all_hard_rejection_reasons_and_score_independence():
    engine = fixture()
    table = engine.rank("database", ACCESS, NOW)
    reasons = table.set_index("memory_id").reason
    for id, expected in [("foreign-user", "unauthorized"), ("foreign-tenant", "unauthorized"),
                         ("late", "not yet available"), ("expired", "expired"),
                         ("other-session", "other session"), ("editor-v1", "superseded")]:
        assert reasons[id] == expected
    before = table.loc[table.eligible, ["memory_id", "score"]].reset_index(drop=True)
    engine.add(Record("extra-foreign", "database database database", user_id="user-b"))
    after = engine.rank("database", ACCESS, NOW)
    pd.testing.assert_frame_equal(before, after.loc[after.eligible, ["memory_id", "score"]].reset_index(drop=True))
    assert not engine.rank("volcano astronomy", ACCESS, NOW, weights=(0, 1, 0, 0), threshold=0).eligible.any()


def test_late_ingestion_and_backdated_correction_do_not_rewrite_past_knowledge():
    engine = MemoryEngine([Record("v1", "Vim", "profile", profile_key="editor")])
    engine.supersede("v1", Record("v2", "VS Code", "profile", profile_key="editor", version=2,
                                  event_timestamp=15, valid_from=15, available_at=30), ACCESS)
    assert engine.reason(engine.records["v1"], ACCESS, 20) == "eligible"
    assert engine.reason(engine.records["v2"], ACCESS, 20) == "not yet available"
    assert engine.reason(engine.records["v1"], ACCESS, 30) == "superseded"
    assert engine.reason(engine.records["v2"], ACCESS, 30) == "eligible"


def test_failed_update_is_atomic_and_namespace_bound():
    engine = fixture()
    before = engine.table()
    new = Record("v4", "New editor", "profile", profile_key="editor", version=4,
                 event_timestamp=35, available_at=35, valid_from=35)
    with pytest.raises(ValueError):
        engine.supersede("editor-v3", replace(new, user_id="user-b"), ACCESS)
    with pytest.raises(ValueError):
        engine.supersede("editor-v3", replace(new, memory_id="db-fact"), ACCESS)
    pd.testing.assert_frame_equal(before, engine.table())


def test_profile_content_can_have_either_scope_without_cross_session_conflict():
    engine = MemoryEngine([Record("global", "Concise", "profile", profile_key="style")])
    engine.add(Record("session-a", "Detailed", "profile", scope="short-term", profile_key="style"))
    engine.add(Record("session-b", "Brief", "profile", scope="short-term", profile_key="style", session_id="session-2"))
    assert engine.reason(engine.records["session-a"], ACCESS, NOW) == "other session"
    assert engine.reason(engine.records["session-b"], ACCESS, NOW) == "eligible"
    assert engine.reason(engine.records["global"], ACCESS, NOW) == "eligible"


def test_invalidation_and_deletion_distinct_from_decay():
    engine = fixture()
    engine.invalidate("unreliable", ACCESS, 41)
    assert engine.reason(engine.records["unreliable"], ACCESS, 40) == "eligible"
    assert engine.reason(engine.records["unreliable"], ACCESS, 41) == "invalidated"
    assert engine.delete(ACCESS, profile_key="editor") == 3
    assert "editor-v1" not in engine.records
    assert not engine.rank("editor", ACCESS, 10).eligible.any()
    assert "foreign-user" in engine.records
    assert timeline(10, deleted=True).empty
    assert timeline(45).empty


def test_write_policy_and_procedural_approval():
    engine = MemoryEngine()
    for record in (Record("untrusted", "queue red", source="unverified", confidence=.2),
                   Record("foreign", "queue blue", user_id="user-b"),
                   Record("procedure", "inspect logs", "procedural")):
        with pytest.raises(ValueError):
            engine.add(record, actor=ACCESS, validate_write=True)
    engine.add(Record("approved", "inspect logs", "procedural"), actor=ACCESS,
               validate_write=True, approved_procedure=True)
    assert len(engine.records) == 1


def test_consolidation_has_support_contradictions_provenance_and_explicit_gate():
    candidate, evidence = consolidation()
    assert candidate.status == "candidate" and len(candidate.provenance) == 5
    assert evidence.role.value_counts().to_dict() == {"support": 3, "counterexample": 2}
    assert candidate.confidence == .6
    assert consolidation(True)[0].status == "active"
    assert consolidation(True, 4)[0].status == "candidate"
    engine = MemoryEngine([candidate])
    assert not engine.rank("PDF batches", ACCESS, NOW).eligible.any()


def test_dense_original_space_scores_match_sklearn_and_owner_filter():
    vectors, meta, centers = geometry()
    ranked = dense_retrieval(centers[0], vectors, meta, ACCESS, 8, -.5)
    np.testing.assert_allclose(ranked.cosine, cosine_similarity(vectors, centers[0][None]).ravel(), atol=1e-14)
    assert ranked.loc[ranked.selected, "authorized"].all()
    assert ranked.selected.sum() <= 8
    np.testing.assert_allclose(ranked.normalized_similarity, (ranked.cosine+1)/2)
    with pytest.raises(ValueError):
        dense_retrieval(np.zeros(8), vectors, meta, ACCESS)


@pytest.mark.parametrize("budget", [0, 10, 40, 80, 160, 400])
@pytest.mark.parametrize("k", [0, 1, 3, 10])
def test_exact_dominates_greedy_and_all_packings_respect_budget(budget, k):
    candidates = context_candidates()
    values = {}
    for strategy in ("score", "density", "exact", "diversity"):
        selected = select_context(candidates, budget, strategy, top_k=k).query("selected")
        assert selected.token_count.sum() <= budget
        assert len(selected) <= k
        assert selected.eligible.all()
        values[strategy] = selected.score.sum()
    assert values["exact"] + 1e-12 >= max(values["score"], values["density"])


def test_exact_against_exhaustive_subsets_and_greedy_failure():
    candidates = context_candidates(6)
    budget = 130
    brute = max(candidates.loc[list(ids), "score"].sum()
                for n in range(7) for ids in combinations(candidates[candidates.eligible].index, n)
                if candidates.loc[list(ids), "token_count"].sum() <= budget)
    assert select_context(candidates, budget, "exact").query("selected").score.sum() == pytest.approx(brute)
    example = pd.DataFrame({"memory_id": ["a", "b", "c"], "content": ["x", "y", "z"],
                            "token_count": [6, 5, 5], "score": [.9, .8, .8], "eligible": True})
    assert select_context(example, 10, "score").query("selected").score.sum() == .9
    assert select_context(example, 10, "exact").query("selected").score.sum() == 1.6


@pytest.mark.parametrize("kwargs", [{"budget": -1}, {"budget": True}, {"budget": 80, "strategy": "other"},
                                     {"budget": 5000, "strategy": "exact"}])
def test_invalid_selection_parameters(kwargs):
    with pytest.raises(ValueError):
        select_context(context_candidates(), **kwargs)


def test_metric_definitions_and_empty_gold_policy():
    result = metrics(["wrong", "a"], ["a", "b"], 3)
    assert result["precision"] == .5 and result["recall"] == .5 and result["mrr"] == .5
    assert result["ndcg"] == pytest.approx((1/np.log2(3))/(1+1/np.log2(3)))
    empty = metrics([], [], 3)
    assert np.isnan(empty["recall"]) and np.isnan(empty["ndcg"]) and empty["abstention_correct"] == 1
    assert metrics([], ["a"], 3)["recall"] == 0
    with pytest.raises(ValueError):
        metrics(["a", "a"], ["a"], 3)


@pytest.mark.parametrize("column,value", [("token_count", 0), ("token_count", 2.5),
                                          ("score", np.nan), ("score", 1.1), ("eligible", "yes")])
def test_invalid_candidate_values_fail_explicitly(column, value):
    table = context_candidates(2)
    table[column] = value
    with pytest.raises(ValueError):
        select_context(table, 80)


def test_actual_evaluation_controls_have_zero_strict_boundary_failures():
    results = evaluate()
    assert len(results) == 72
    strict = results[results.strategy.isin(STRATEGIES[4:])]
    assert strict.unauthorized_rate.max() == 0 and strict.stale_rate.max() == 0
    assert results[results.strategy == STRATEGIES[3]].unauthorized_rate.max() > 0
    assert strict.synthetic_tokens.max() <= 80
    assert len(summary(results)) == 6
    assert len(session_story()) == 7
