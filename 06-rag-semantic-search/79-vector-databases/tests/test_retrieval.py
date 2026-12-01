"""Independent numerical oracles and required local FAISS integration."""

import importlib.util
from pathlib import Path
import sys

import faiss
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits


TOPIC = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("from_scratch", TOPIC / "from_scratch.py")
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
spec = importlib.util.spec_from_file_location("day79_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@pytest.fixture(autouse=True)
def single_thread():
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    faiss.omp_set_num_threads(previous)


@pytest.mark.numerical
def test_exact_matches_independent_sklearn_distances():
    rng = np.random.default_rng(79)
    vectors, queries = rng.normal(size=(41, 7)), rng.normal(size=(5, 7))
    expected = euclidean_distances(queries, vectors, squared=True)
    order = np.argsort(expected, axis=1)[:, :8]
    distances, ids = core.exact_l2(vectors, queries, 8)
    assert_array_equal(ids, order)
    assert_allclose(distances, np.take_along_axis(expected, order, axis=1), atol=1e-13)


def test_ties_original_ids_shortfalls_and_empty_eligibility():
    vectors = [[-1, 0], [1, 0], [2, 0]]
    distances, ids = core.exact_l2(vectors, [[0, 0]], 5)
    assert_array_equal(ids, [[0, 1, 2, -1, -1]])
    assert_allclose(distances, [[1, 1, 4, np.inf, np.inf]])
    distances, ids = core.exact_l2(vectors, [[0, 0]], 2, [False, True, False])
    assert_array_equal(ids, [[1, -1]])
    assert_allclose(distances, [[1, np.inf]])
    distances, ids = core.exact_l2(vectors, [[0, 0]], 2, [False] * 3)
    assert_array_equal(ids, [[-1, -1]])
    assert np.isinf(distances).all()


def test_filtered_population_counterexample():
    result = core.filtering_control()
    assert result["eligible_exact_ids"] == [[4, 5]]
    assert result["global_top3_ids"] == [[0, 1, 2]]
    assert result["postfiltered_ids"] == [[-1, -1]]
    assert result["eligible_neighbor_recall"] == 0.0


def test_recall_sentinels_shortfalls_and_per_query_denominator():
    # Padding cannot turn a shared -1 into a match or dilute a short truth set.
    assert core.neighbor_recall([[1, 2, -1], [3, -1, -1]],
                                [[2, -1, -1], [3, -1, -1]]) == 0.75
    assert core.neighbor_recall([[1, 2]], [[-1, -1]]) == 0


@pytest.mark.parametrize("truth,found", [
    ([[1, 1]], [[1, 2]]), ([[1, 2]], [[1, 1]]),
    ([[-1, -1]], [[-1, -1]]), ([[1, -2]], [[1, -1]]),
    ([[1.0]], [[1]]), ([[True]], [[1]]), ([[1]], [[1, 2]]),
    ([], []), ([1], [1]),
])
def test_recall_rejects_invalid_or_undefined_populations(truth, found):
    with pytest.raises(ValueError):
        core.neighbor_recall(truth, found)


@pytest.mark.parametrize("bad", [[], [[]], [1, 2], [[np.nan]], [[np.inf]], [[True]], [["1"]], [[1j]]])
def test_matrix_rejects_invalid_vectors(bad):
    with pytest.raises(ValueError):
        core.exact_l2(bad, [[1]], 1)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_invalid_k_and_index_counts(bad):
    with pytest.raises(ValueError):
        core.exact_l2([[1]], [[1]], bad)
    with pytest.raises(ValueError):
        core.SimpleIVF(bad)


def test_dimensions_masks_overflow_and_normalization():
    with pytest.raises(ValueError, match="dimensions"):
        core.exact_l2([[1, 2]], [[1]], 1)
    for mask in ([1, 0], [True], [[True, False]]):
        with pytest.raises(ValueError, match="boolean mask"):
            core.exact_l2([[1], [2]], [[1]], 1, mask)
    with pytest.raises(ValueError, match="float64"):
        core.exact_l2([[1e308]], [[-1e308]], 1)
    with pytest.raises(ValueError, match="zero"):
        core.normalize_rows([[0, 0]])
    for scale in (1e-300, 1e300):
        assert_allclose(core.normalize_rows([[3 * scale, 4 * scale]]), [[0.6, 0.8]])


@pytest.mark.numerical
def test_ivf_all_probes_recovers_exact_and_candidate_sets_are_nested():
    rng = np.random.default_rng(79)
    vectors, queries = rng.normal(size=(140, 5)), rng.normal(size=(9, 5))
    original = vectors.copy()
    index = core.SimpleIVF(nlist=5).fit(vectors)
    vectors[:] = 0  # Fitting owns a copy of caller data.
    exact_distances, exact_ids = core.exact_l2(original, queries, 10)
    previous_count, previous_recall = np.zeros(9), 0
    for nprobe in range(1, 6):
        distances, ids, counts = index.search(queries, 10, nprobe)
        assert np.all(counts >= previous_count)
        recall = core.neighbor_recall(exact_ids, ids)
        assert recall >= previous_recall
        previous_count, previous_recall = counts, recall
    assert_array_equal(ids, exact_ids)
    assert_allclose(distances, exact_distances)
    assert_array_equal(counts, np.full(9, 140))
    assert_array_equal(np.sort(np.concatenate(index.lists)), np.arange(140))


def test_ivf_ties_and_padding_with_one_partition():
    index = core.SimpleIVF(nlist=1).fit([[-1, 0], [1, 0]])
    distances, ids, counts = index.search([[0, 0]], k=3)
    assert_array_equal(ids, [[0, 1, -1]])
    assert_allclose(distances, [[1, 1, np.inf]])
    assert_array_equal(counts, [2])


def test_ivf_state_invalid_probes_and_dimension():
    with pytest.raises(ValueError, match="fit"):
        core.SimpleIVF().search([[1]])
    with pytest.raises(ValueError, match="distinct"):
        core.SimpleIVF(2).fit([[1], [1]])
    index = core.SimpleIVF(2).fit([[0], [1], [2]])
    for nprobe in (0, 3, True, 1.5):
        with pytest.raises(ValueError):
            index.search([[1]], nprobe=nprobe)
    with pytest.raises(ValueError, match="dimensions"):
        index.search([[1, 2]])


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        core.SimpleIVF(seed=seed)


@pytest.mark.integration
def test_real_faiss_flat_metrics_ivf_exhaustive_hnsw_and_missing_ids(tmp_path):
    vectors, queries = app.synthetic_vectors(1600, 16, 12)
    flat, hnsw, ivf = app.build_indexes(vectors)
    scores, truth = flat.search(queries, 10)
    l2_distances, l2_ids = core.exact_l2(vectors, queries, 10)
    assert_array_equal(truth, l2_ids)
    assert_allclose(scores, 1 - l2_distances / 2, atol=2e-6)
    ivf.nprobe = ivf.nlist
    full_scores, full_ids = ivf.search(queries, 10)
    assert_array_equal(full_ids, truth)
    assert_allclose(full_scores, scores, atol=1e-6)
    approximate_scores, approximate_ids = hnsw.search(queries, 10)
    assert 0 <= core.neighbor_recall(truth, approximate_ids) <= 1
    assert approximate_ids.min() >= 0
    assert approximate_ids.max() < len(vectors)
    direct_scores = np.einsum("qd,qkd->qk", queries, vectors[approximate_ids])
    assert_allclose(approximate_scores, direct_scores, atol=2e-6)
    assert np.all(np.diff(approximate_scores, axis=1) <= 1e-6)
    # A real library round-trip checks that stored index row IDs remain aligned.
    target = tmp_path / "flat.faiss"
    faiss.write_index(flat, str(target))
    restored = faiss.read_index(str(target))
    assert_array_equal(restored.search(queries, 10)[1], truth)
    short = faiss.IndexFlatIP(16)
    short.add(vectors[:2])
    short_ids = short.search(queries[:1], 4)[1]
    assert_array_equal(short_ids[:, 2:], [[-1, -1]])
