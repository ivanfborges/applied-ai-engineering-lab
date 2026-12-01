"""Numerical oracles, source preservation and required real-model integration."""

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.metrics import ndcg_score

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as core

spec = importlib.util.spec_from_file_location("day84_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)


def reference_mmr(relevance, embeddings, k, weight):
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = normalized @ normalized.T
    selected = [int(np.argmax(relevance))] if k else []
    while len(selected) < k:
        remaining = [i for i in range(len(relevance)) if i not in selected]
        selected.append(max(remaining, key=lambda i: weight * relevance[i] -
                            (1 - weight) * max(similarity[i, j] for j in selected)))
    return selected


@pytest.mark.parametrize("weight", [0, 0.2, 0.5, 1])
def test_incremental_mmr_matches_independent_full_matrix(weight):
    rng = np.random.default_rng(84)
    vectors = rng.normal(size=(12, 4))
    relevance = rng.random(12)
    for k in (0, 1, 5, 12):
        assert core.maximal_marginal_relevance(relevance, vectors, k, weight) == reference_mmr(relevance, vectors, k, weight)


def test_mmr_hand_calculation_duplicates_signed_cosine_and_seed():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]])
    relevance = np.array([1, 0.95, 0.8, 0.1])
    assert core.maximal_marginal_relevance(relevance, vectors, 2, 0.5) == [0, 3]
    assert core.maximal_marginal_relevance(relevance, vectors, 3, 0) == [0, 3, 2]
    assert core.maximal_marginal_relevance(relevance, vectors, 4, 1) == [0, 1, 2, 3]
    assert core.maximal_marginal_relevance([1, 1, 1], np.ones((3, 2)), 3) == [0, 1, 2]


def test_unit_norm_scale_invariance_and_extreme_finite_values():
    vectors = np.array([[3, 4], [-4, 3]])
    assert_allclose(core.unit_rows(vectors), core.unit_rows(vectors * 1e300))
    assert_allclose(core.unit_rows(vectors) @ core.unit_rows(vectors).T, np.eye(2), atol=1e-15)
    assert core.maximal_marginal_relevance([], np.empty((0, 2)), 0) == []


@pytest.mark.parametrize("relevance,vectors,k,weight", [
    ([1], [[0, 0]], 1, 0.5), ([1], [[np.nan, 1]], 1, 0.5),
    ([np.inf], [[1, 0]], 1, 0.5), ([1, 2], [[1, 0]], 1, 0.5),
    ([[1]], [[1, 0]], 1, 0.5), ([1], [1, 0], 1, 0.5),
    ([1], [[]], 1, 0.5), ([1], [[1, 0]], -1, 0.5),
    ([1], [[1, 0]], 2, 0.5), ([1], [[1, 0]], True, 0.5),
    ([1], [[1, 0]], 0.5, 0.5), ([1], [[1, 0]], 1, -0.1),
    ([1], [[1, 0]], 1, 1.1), ([1], [[1, 0]], 1, np.nan),
])
def test_mmr_invalid_inputs(relevance, vectors, k, weight):
    with pytest.raises(ValueError):
        core.maximal_marginal_relevance(relevance, vectors, k, weight)


def test_minmax_alignment_is_not_calibration():
    assert_allclose(core.minmax_scores([-4, 0, 4]), [0, 0.5, 1])
    assert_allclose(core.minmax_scores([-1e308, 0, 1e308]), [0, 0.5, 1])
    assert_allclose(core.minmax_scores([5, 5]), [0, 0])
    assert core.minmax_scores([]).size == 0
    with pytest.raises(ValueError):
        core.minmax_scores([np.nan])


def test_metrics_hand_calculation_full_universe_and_sklearn_agreement():
    grades = {"a": 3, "b": 2, "c": 0, "missing": 1}
    result = core.ranking_metrics(["c", "a", "b"], grades, 3)
    expected = (7 / math.log2(3) + 3 / math.log2(4)) / (7 + 3 / math.log2(3) + 1 / math.log2(4))
    assert result == pytest.approx({"recall": 2 / 3, "rr": 0.5, "ndcg": expected})
    # sklearn treats y_true as gains; convert our exponential-grade convention.
    gains = 2.0 ** np.array([[3, 2, 0, 1]]) - 1
    assert result["ndcg"] == pytest.approx(ndcg_score(gains, [[3, 2, 4, 1]], k=3))
    # Candidate-only normalization would incorrectly award 1.0 here.
    assert core.ranking_metrics(["b"], grades, 1)["ndcg"] == pytest.approx(3 / 7)
    assert core.ranking_metrics([], grades, 3) == {"recall": 0, "rr": 0, "ndcg": 0}
    assert core.ranking_metrics(["c"], {"c": 0}, 2) == {"recall": None, "rr": None, "ndcg": None}


@pytest.mark.parametrize("ranking,grades,k", [
    (["a", "a"], {"a": 1}, 1), (["unknown"], {"a": 1}, 1),
    ([], {"a": -1}, 1), ([], {"a": 4}, 1), ([], {"a": 1.5}, 1),
    ([], {"a": True}, 1), ([], {"a": 1}, 0),
])
def test_invalid_metric_contract(ranking, grades, k):
    with pytest.raises(ValueError):
        core.ranking_metrics(ranking, grades, k)


def test_extraction_verbatim_offsets_original_order_and_qualification_loss():
    text = "  Archive records. Appeal deadline is 20 days. An extension is not automatic.  "
    spans = core.sentence_spans("doc", text)
    assert [span.text for span in spans] == ["Archive records.", "Appeal deadline is 20 days.", "An extension is not automatic."]
    kept = core.extract_sentences("doc", text, "appeal deadline extension", word_budget=12)
    for span in kept:
        assert span.text == text[span.start:span.end]
    assert kept == spans[1:]
    # A condition without overlapping terms is lost even with a generous budget.
    lost = core.extract_sentences("doc", text, "appeal deadline", word_budget=100)
    assert lost == [spans[1]]
    assert core.evidence_coverage(lost, spans[1:]) == 0.5
    assert core.evidence_coverage(kept, spans[1:]) == 1
    assert core.evidence_coverage([], []) is None
    assert core.evidence_coverage([core.Span("other", 0, 100, text)], spans[1:]) == 0


def test_extraction_skips_long_sentences_and_obeys_shared_budget():
    text = "Appeal deadline is very far away in this long sentence. Appeal tomorrow."
    assert [span.text for span in core.extract_sentences("doc", text, "appeal deadline", word_budget=3)] == ["Appeal tomorrow."]
    assert core.extract_sentences("doc", text, "unknown", word_budget=100) == []
    assert core.extract_sentences("doc", text, "appeal", max_sentences=0) == []
    docs = [app.Document("a", "Appeal tomorrow."), app.Document("b", "Appeal today.")]
    assert len(app.compressed_context(docs, "appeal", 3)) == 1


@pytest.mark.parametrize("kwargs", [{"word_budget": -1}, {"max_sentences": -1}, {"word_budget": True}])
def test_invalid_extraction_parameters(kwargs):
    with pytest.raises(ValueError):
        core.extract_sentences("doc", "Text.", "query", **kwargs)


def test_pair_length_guard_runs_before_inference():
    class GuardedModel:
        def tokenizer(self, query, text, truncation):
            assert truncation is False
            return {"input_ids": list(range(513))}

        def predict(self, *args, **kwargs):
            raise AssertionError("overlong input must not reach inference")

    with pytest.raises(ValueError, match="512"):
        app.score_pairs(GuardedModel(), "query", ["text"])


def test_incomplete_cache_is_rejected_without_network(tmp_path, monkeypatch):
    import huggingface_hub

    def snapshot(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        assert kwargs["revision"] == app.MODEL_REVISION
        assert kwargs["token"] is False
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    with pytest.raises(RuntimeError, match="Incomplete"):
        app.model_snapshot(tmp_path)


@pytest.mark.integration
def test_real_pinned_cpu_model_scores_and_pipeline_boundaries():
    model = app.load_reranker()
    scores = app.score_pairs(model, "What is the capital of France?",
                             ["Paris is the capital of France.", "Bananas are yellow fruit."])
    assert scores.shape == (2,) and np.isfinite(scores).all()
    assert scores[0] > scores[1]
    assert_allclose(scores, app.score_pairs(model, "What is the capital of France?",
                                           ["Paris is the capital of France.", "Bananas are yellow fruit."]), atol=1e-6)
    assert app.score_pairs(model, "query", []).size == 0
    record = app.run(depths=(2, 8))
    assert len(record["rows"]) == 24
    docs = {doc.id: doc.text for doc in app.DOCUMENTS}
    for row in record["rows"]:
        assert set(row["selected"]) <= set(row["candidates"])
        assert set(row["reranked"]) == set(row["candidates"])
        assert row["selected_metrics"]["recall"] <= row["candidate_recall"]
        assert row["reranked_metrics"]["recall"] <= row["candidate_recall"]
        assert row["compressed_evidence_coverage"] <= row["whole_evidence_coverage"]
        assert row["retained_words"] <= row["word_budget"]
        for span in row["spans"]:
            assert span["text"] == docs[span["doc_id"]][span["start"]:span["end"]]
        if row["lambda"] == 1:
            assert row["selected"] == row["reranked"][:row["k"]]
