"""Independent numerical oracles, eligibility boundaries and real cached encoding."""

from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.metrics.pairwise import cosine_similarity


TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as core

spec = importlib.util.spec_from_file_location("day83_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)


def test_bm25_hand_calculation_and_repeated_query_terms():
    # N=2, df(cat)=1, avg length=1.5, f=2 in the first document.
    expected = math.log(2) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
    assert_allclose(core.bm25_scores("cat", ["cat cat", "dog"]), [expected, 0])
    assert_allclose(core.bm25_scores("cat cat", ["cat cat", "dog"]), [expected, 0])


def test_bm25_saturation_and_length_normalization():
    frequencies = np.array([1, 2, 5, 20, 1000])
    docs = ["cat " * count for count in frequencies]
    scores = core.bm25_scores("cat", docs, b=0)
    idf = math.log1p(0.5 / 5.5)
    assert_allclose(scores / idf, frequencies * 2.5 / (frequencies + 1.5))
    assert np.all(np.diff(scores) > 0) and scores[-1] < idf * 2.5
    short_long = ["cat", "cat dog dog dog"]
    assert core.bm25_scores("cat", short_long)[0] > core.bm25_scores("cat", short_long)[1]
    assert_allclose(np.diff(core.bm25_scores("cat", short_long, b=0)), 0)


@pytest.mark.parametrize("query,docs,expected", [
    ("cat", [], []), ("", ["cat", "dog"], [0, 0]),
    ("unseen", ["cat", "dog"], [0, 0]), ("cat", ["", ""], [0, 0]),
    ("cat", ["", "cat"], [0, math.log(2) * 2.5 / 3.625]),
])
def test_bm25_empty_oov_and_zero_length(query, docs, expected):
    assert_allclose(core.bm25_scores(query, docs), expected)
    assert np.isfinite(core.bm25_scores(query, docs, b=1)).all()


@pytest.mark.parametrize("kwargs", [{"k1": 0}, {"k1": -1}, {"k1": np.nan},
                                    {"k1": np.inf}, {"b": -0.1}, {"b": 1.1}, {"b": np.nan}])
def test_bm25_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        core.bm25_scores("cat", ["cat"], **kwargs)


def test_tokenizer_contract():
    assert core.tokenize("ERR-417 Ação_A") == ["err", "417", "ação_a"]
    with pytest.raises(ValueError):
        core.tokenize(None)


def test_cosine_against_sklearn_and_scale_invariance():
    query = np.array([1.0, 2, -1])
    docs = np.array([[3.0, 2, 1], [-1, -2, 1], [1, 0, 0]])
    assert_allclose(core.cosine_scores(query, docs), cosine_similarity([query], docs)[0])
    assert_allclose(core.cosine_scores(query * 3, docs * 5), core.cosine_scores(query, docs))
    assert core.cosine_scores(query, np.empty((0, 3))).size == 0


@pytest.mark.parametrize("query,docs", [([0, 0], [[1, 1]]), ([1, 1], [[0, 0]]),
                                       ([1, np.nan], [[1, 1]]), ([1], [[1, 2]]),
                                       ([[1, 1]], [[1, 1]]), ([1], [[np.inf]]), ([], [[]])])
def test_cosine_invalid_inputs(query, docs):
    with pytest.raises(ValueError):
        core.cosine_scores(query, docs)


def test_ranking_ties_filters_and_positive_only():
    ids = ["b", "a", "c"]
    assert core.top_k(ids, [1, 1, 0], 5) == [("a", 1), ("b", 1), ("c", 0)]
    assert core.top_k(ids, [1, 1, 0], 5, eligible={"c"}, positive_only=True) == []
    assert core.top_k(ids, [1, 1, 0], 5, eligible=set()) == []
    assert core.top_k([], [], 1) == []


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        core.top_k(["a"], [1], k)
    with pytest.raises(ValueError):
        core.retrieval_metrics([], set(), set(), k)


@pytest.mark.parametrize("ids,scores,eligible", [(["a", "a"], [1, 1], None),
    ([""], [1], None), (["a"], [np.nan], None), (["a"], [np.inf], None),
    (["a"], [1, 2], None), (["a"], [1], {"unknown"})])
def test_invalid_ranking_inputs(ids, scores, eligible):
    with pytest.raises(ValueError):
        core.top_k(ids, scores, 1, eligible=eligible)


def test_rrf_manual_ranks_absence_and_deduplication():
    result = core.reciprocal_rank_fusion([["D1", "D3", "D5"], ["D3", "D2", "D1"]])
    assert [doc_id for doc_id, _ in result] == ["D3", "D1", "D2", "D5"]
    assert_allclose([score for _, score in result],
                    [1/62 + 1/61, 1/61 + 1/63, 1/62, 1/63])
    assert core.reciprocal_rank_fusion([["b"], ["a"]]) == [("a", 1/61), ("b", 1/61)]
    assert core.reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        core.reciprocal_rank_fusion([["a", "a"]])


@pytest.mark.parametrize("c", [0, -1, np.inf, np.nan])
def test_rrf_invalid_constant(c):
    with pytest.raises(ValueError):
        core.reciprocal_rank_fusion([], c=c)


def test_metrics_full_eligible_denominator_fixed_k_and_cutoff():
    universe = {"a", "b", "c", "d"}
    metrics = core.retrieval_metrics(["b", "a", "c"], {"a", "c", "d"}, universe, 2)
    assert metrics == {"precision_at_k": 0.5, "recall_at_k": 1/3, "rr_at_k": 0.5}
    assert core.retrieval_metrics(["a"], {"a"}, universe, 3)["precision_at_k"] == 1/3
    assert core.retrieval_metrics(["b", "a"], {"a"}, universe, 1)["rr_at_k"] == 0
    assert core.retrieval_metrics(["a"], set(), universe, 2) == {
        "precision_at_k": 0, "recall_at_k": None, "rr_at_k": None}


@pytest.mark.parametrize("ranking,relevant,universe", [(["a", "a"], {"a"}, {"a"}),
    (["foreign"], {"a"}, {"a"}), ([], {"foreign"}, {"a"})])
def test_metrics_reject_invalid_ids(ranking, relevant, universe):
    with pytest.raises(ValueError):
        core.retrieval_metrics(ranking, relevant, universe, 2)


def test_policy_and_full_corpus_statistics():
    eligible = app.eligible_ids(app.DOCUMENTS, app.Policy())
    assert eligible == {f"D{i}" for i in range(1, 8)}
    for field, value in [("tenant", "beta"), ("jurisdiction", "region-b"), ("status", "retired")]:
        altered = replace(app.DOCUMENTS[0], **{field: value})
        assert app.eligible_ids([altered], app.Policy()) == set()
    results = app.compare_rankings("appeal", app.DOCUMENTS, np.arange(10), {"D1", "D2"}, depth=10)
    full = core.bm25_scores("appeal", [doc.text for doc in app.DOCUMENTS])
    for item in results["sparse"]["candidates"]:
        position = next(i for i, doc in enumerate(app.DOCUMENTS) if doc.id == item["id"])
        assert item["score"] == full[position]
    for strategy in results.values():
        assert {item["id"] for item in strategy["candidates"]} <= eligible
    assert results["hybrid"]["candidate_recall"] == 1
    assert results["hybrid"]["metrics"]["recall_at_k"] < 1


def test_no_eligible_no_lexical_matches_and_filtering_counterexample():
    result = app.compare_rankings("unseen", app.DOCUMENTS, np.ones(10), set(),
                                  policy=app.Policy(tenant="missing"))
    assert all(value["candidates"] == [] for value in result.values())
    default = app.compare_rankings("xylophonic", app.DOCUMENTS, np.ones(10), set())
    assert default["sparse"]["candidates"] == []
    control = app.filtering_control()
    assert control["pre_filter"] == ["valid-a", "valid-b"]
    assert control["post_filter"] == []
    with pytest.raises(ValueError):
        app.eligible_ids(app.DOCUMENTS, app.Policy(tenant=""))


def test_missing_model_fails_locally_without_download(tmp_path, monkeypatch):
    import huggingface_hub
    original = huggingface_hub.snapshot_download
    calls = []

    def checked(*args, **kwargs):
        calls.append(kwargs)
        assert kwargs["local_files_only"] is True
        return original(*args, **kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", checked)
    with pytest.raises(RuntimeError, match="prepare-model"):
        app.model_snapshot(tmp_path / "absent")
    assert len(calls) == 1


@pytest.mark.integration
def test_real_cpu_model_norms_token_limit_and_retrieval():
    encoder = app.load_encoder()
    texts = [doc.text for doc in app.DOCUMENTS] + [query["text"] for query in app.QUERIES]
    vectors = app.encode_texts(encoder, texts)
    assert vectors.shape == (15, 384)
    assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert_allclose(app.encode_texts(encoder, [texts[0]])[0], vectors[0], atol=1e-6)
    scores = core.cosine_scores(vectors[10], vectors[:10])
    assert_allclose(scores, cosine_similarity(vectors[10:11], vectors[:10])[0], atol=1e-7)
    result = app.compare_rankings(app.QUERIES[0]["text"], app.DOCUMENTS, scores, {"D1", "D2"})
    assert all(set(item["returned"]) <= app.eligible_ids(app.DOCUMENTS, app.Policy())
               for item in result.values())
    with pytest.raises(ValueError, match="token limit"):
        app.encode_texts(encoder, ["word " * 300])
    with pytest.raises(ValueError):
        app.encode_texts(encoder, [""])
