"""Numerical contracts, independent sklearn checks and required cached-model integration."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances


TOPIC = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("from_scratch", TOPIC / "from_scratch.py")
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
spec = importlib.util.spec_from_file_location("day78_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@pytest.mark.numerical
def test_geometry_against_independent_sklearn_and_identities():
    rng = np.random.default_rng(78)
    q, d = rng.normal(size=(3, 17)), rng.normal(size=(7, 17))
    cosine = core.pairwise_scores(q, d)
    assert_allclose(cosine, cosine_similarity(q, d), atol=1e-14)
    assert_allclose(core.pairwise_scores(q, d, "euclidean"), euclidean_distances(q, d), atol=1e-14)
    assert_allclose(cosine.T, core.pairwise_scores(d, q), atol=1e-14)
    assert_allclose(cosine, core.pairwise_scores(q * 3, d * 17), atol=1e-14)
    uq, ud = core.normalize_rows(q), core.normalize_rows(d)
    assert_allclose(np.linalg.norm(ud, axis=1), 1, atol=1e-14)
    assert_allclose(core.pairwise_scores(uq, ud, "dot"), cosine, atol=1e-14)
    assert_allclose(core.pairwise_scores(uq, ud, "euclidean") ** 2, 2 * (1 - cosine), atol=1e-14)
    assert_allclose(core.pairwise_scores(q, d, "cosine_distance"), 1 - cosine)


def test_analytical_extremes_and_nonmetric_cosine_distance():
    assert_allclose(core.pairwise_scores([[1, 0]], [[1, 0], [0, 1], [-1, 0]]), [[1, 0, -1]])
    points = [[1, 0], [0.5, np.sqrt(3) / 2], [-0.5, np.sqrt(3) / 2]]
    distances = core.pairwise_scores(points, points, "cosine_distance")
    assert distances[0, 2] > distances[0, 1] + distances[1, 2]
    assert_allclose(core.pairwise_scores([[0, 0]], [[3, 4]], "euclidean"), [[5]])
    assert_allclose(core.pairwise_scores([[0, 0]], [[3, 4]], "dot"), [[0]])


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_finite_extreme_norms(scale):
    assert_allclose(core.normalize_rows([[3 * scale, 4 * scale]]), [[0.6, 0.8]])
    assert_allclose(core.pairwise_scores([[0, 0]], [[3 * scale, 4 * scale]], "euclidean"), [[5 * scale]], rtol=1e-14, atol=0)


@pytest.mark.parametrize("bad", [[], [[]], [1, 2], [[[1]]], [[np.nan]], [[np.inf]], [["1"]], [[True]], [[1j]]])
def test_invalid_matrices(bad):
    with pytest.raises(ValueError):
        core.normalize_rows(bad)


@pytest.mark.parametrize("metric", ["cosine", "cosine_distance"])
def test_zero_vector_direction_is_undefined(metric):
    with pytest.raises(ValueError, match="zero"):
        core.pairwise_scores([[0, 0]], [[1, 0]], metric)


def test_dimensions_metric_and_overflow_errors():
    with pytest.raises(ValueError, match="dimensions"):
        core.pairwise_scores([[1]], [[1, 2]])
    with pytest.raises(ValueError, match="metric"):
        core.pairwise_scores([[1]], [[1]], "unknown")
    with pytest.raises(ValueError, match="float64"):
        core.pairwise_scores([[1e308]], [[1e308]], "dot")
    with pytest.raises(ValueError, match="float64"):
        core.pairwise_scores([[-1e308]], [[1e308]], "euclidean")


def test_exact_ties_and_distance_direction():
    assert core.rank_scores([[0.5, 0.9, 0.9, -1]], 3).tolist() == [[1, 2, 0]]
    assert core.rank_scores([[0.5, 0.9, 0.9, -1]], 3, largest=False).tolist() == [[3, 0, 1]]
    assert core.rank_scores([[0, 0, 0]], 3).tolist() == [[0, 1, 2]]
    result = core.geometry_experiment()["result"]
    assert result["raw"]["cosine"]["ranking"] == ["A", "B", "D", "C"]
    assert result["raw"]["dot"]["ranking"] == ["A", "D", "B", "C"]
    assert result["raw"]["euclidean"]["ranking"] == ["B", "D", "A", "C"]
    assert len({tuple(result["unit"][metric]["ranking"]) for metric in ("cosine", "dot", "euclidean")}) == 1


@pytest.mark.parametrize("k", [True, 1.0, 0, -1, 4])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        core.rank_scores([[1, 2, 3]], k)


def test_masked_mean_ignores_padding_and_batch_isolation():
    states = np.array([[[1, 2], [3, 4], [999, 999]], [[2, 6], [-999, -999], [6, 2]]])
    assert_allclose(core.masked_mean_pool(states, [[1, 1, 0], [1, 0, 1]]), [[2, 3], [4, 4]])
    assert_allclose(core.masked_mean_pool([[[1e308], [1e308]]], [[1, 1]]), [[1e308]])


@pytest.mark.parametrize("mask", [[[0, 0]], [[1, 2]], [[1, 0.5]], [[1, np.nan]], [[1]], [["1", "0"]]])
def test_invalid_pool_masks(mask):
    with pytest.raises(ValueError):
        core.masked_mean_pool([[[1], [2]]], mask)


def test_pool_cancellation_can_produce_undefined_cosine():
    pooled = core.masked_mean_pool([[[1, 0], [-1, 0]]], [[1, 1]])
    with pytest.raises(ValueError, match="zero"):
        core.normalize_rows(pooled)


@pytest.mark.integration
def test_lexical_fit_excludes_query_vocabulary_and_idf():
    scores = app.lexical_scores(["cloud cost", "vector database"], ["cloud cost", "qzxunknown"])
    assert_allclose(scores, [[1, 0], [0, 0]], atol=1e-14)
    first = app.lexical_scores(app.DOCUMENTS, app.QUERIES)
    extended = app.lexical_scores(app.DOCUMENTS, app.QUERIES + ["unseen new query"])
    assert_allclose(first, extended[:3], atol=0)


@pytest.mark.parametrize("documents,queries", [([], ["x"]), (["x"], []), ([""], ["x"]), (["cloud"], [None])])
def test_invalid_text_inputs(documents, queries):
    with pytest.raises(ValueError):
        app.lexical_scores(documents, queries)


@pytest.mark.integration
def test_real_pinned_cpu_encoder_and_retrieval():
    # Required resource, prepared explicitly before tests; never download or silently skip here.
    encoder = app.load_encoder()
    vectors = app.encode_texts(encoder, app.DOCUMENTS + app.QUERIES)
    assert vectors.shape == (10, 384)
    assert_allclose(vectors[:1], app.encode_texts(encoder, [app.DOCUMENTS[0]]), atol=2e-6)
    scores = core.pairwise_scores(vectors[7:], vectors[:7])
    assert scores.shape == (3, 7)
    assert np.all(np.abs(scores) <= 1)
    assert_allclose(scores, cosine_similarity(vectors[7:], vectors[:7]), atol=1e-14)
    with pytest.raises(ValueError, match="token limit"):
        app.encode_texts(encoder, ["cloud " * 300])
    with pytest.raises(ValueError, match="nonempty"):
        app.encode_texts(encoder, [""])
