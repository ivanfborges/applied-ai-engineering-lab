"""Numerical oracles, candidate-loss controls and required real FAISS integration."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import faiss
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from threadpoolctl import threadpool_limits


TOPIC = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("from_scratch", TOPIC / "from_scratch.py")
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
spec = importlib.util.spec_from_file_location("day80_example", TOPIC / "example.py")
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
def test_distances_and_exact_ranking_against_scalar_oracle():
    rng = np.random.default_rng(80)
    vectors, queries = rng.normal(size=(31, 5)), rng.normal(size=(7, 5))
    expected = np.array([[sum((float(a) - float(b)) ** 2 for a, b in zip(q, x))
                          for x in vectors] for q in queries])
    distances, ids = core.exact_search(vectors, queries, 9)
    order = np.argsort(expected, axis=1)[:, :9]
    assert_array_equal(ids, order)
    assert_allclose(distances, np.take_along_axis(expected, order, axis=1), atol=1e-13)
    assert_allclose(core.squared_l2([[1e12 + 1]], [[1e12], [1e12 + 2]]), [[1, 1]])


@pytest.mark.numerical
@pytest.mark.parametrize("queries,vectors", [
    ([[0.0]], [[1e200], [9e199]]),  # Squaring overflows and would invent a tie.
    ([[1e308]], [[-1e308]]),  # The subtraction itself is not representable.
    ([[0.0, 0.0]], [[1e154, 1e154]]),  # Individual squares fit, their sum does not.
])
def test_unrepresentable_squared_distances_raise(queries, vectors):
    # A library caller may promote runtime warnings to exceptions. The public
    # contract must still be ValueError rather than a warning or an inf ranking.
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(ValueError, match="squared L2 distances.*float64"):
            core.squared_l2(queries, vectors)
        with pytest.raises(ValueError, match="squared L2 distances.*float64"):
            core.exact_search(vectors, queries, 1)


@pytest.mark.numerical
def test_large_representable_squared_distances_keep_metric_and_order():
    distances, ids = core.exact_search([[1e150], [9e149]], [[0.0]], 2)
    assert_array_equal(ids, [[1, 0]])
    assert_allclose(distances, [[8.1e299, 1e300]], rtol=1e-14)


def test_recall_shortfalls_order_and_fixed_denominator():
    assert core.recall_at_k([[0, 1, 2], [3, 4, 5]], [[2, 0, -1], [5, -1, -1]]) == 0.5
    assert core.recall_at_k([[1, 2]], [[2, 1]]) == 1
    assert core.recall_at_k([[1, 2]], [[-1, -1]]) == 0


@pytest.mark.parametrize("expected,predicted", [
    ([], []), ([[1]], [[1, 2]]), ([[1, 1]], [[1, 2]]),
    ([[1, 2]], [[2, 2]]), ([[-1]], [[-1]]), ([[0]], [[-2]]),
    ([[1.0]], [[1]]), ([[1]], [[1.0]]),
])
def test_invalid_recall_inputs(expected, predicted):
    with pytest.raises(ValueError):
        core.recall_at_k(expected, predicted)


def test_pareto_dominance_and_equal_points():
    assert_array_equal(core.pareto_mask([0.7, 0.8, 0.9, 0.8, 0.8], [1, 1, 2, 1, 3]),
                       [False, True, True, True, False])


@pytest.mark.parametrize("recalls,latencies", [([], []), ([0.5], [0]),
    ([1.1], [1]), ([np.nan], [1]), ([0.8], [np.inf]), ([0.8], [1, 2])])
def test_invalid_pareto_inputs(recalls, latencies):
    with pytest.raises(ValueError):
        core.pareto_mask(recalls, latencies)


@pytest.mark.numerical
def test_ivf_partition_coverage_full_probe_and_nested_recall():
    vectors, queries = core.synthetic_data(512, 15, 8)
    index = core.SimpleIVF(nlist=8).fit(vectors)
    assert_array_equal(np.sort(np.concatenate(index.lists)), np.arange(len(vectors)))
    nearest = np.argmin(core.squared_l2(index.centroids, index.vectors), axis=0)
    for cluster, ids in enumerate(index.lists):
        assert np.all(nearest[ids] == cluster)
    exact_distances, truth = core.exact_search(vectors, queries, 10)
    previous_recall, previous_counts = 0, np.zeros(len(queries))
    for nprobe in (1, 2, 4, 8):
        distances, ids, counts = index.search(queries, 10, nprobe)
        recall = core.recall_at_k(truth, ids)
        assert recall >= previous_recall
        assert np.all(counts >= previous_counts)
        previous_recall, previous_counts = recall, counts
    assert_array_equal(ids, truth)
    assert_allclose(distances, exact_distances)
    assert_array_equal(counts, np.full(len(queries), len(vectors)))


def test_empty_lists_ties_and_missing_slots():
    index = core.SimpleIVF(3).fit([[0.0], [0.0], [0.0]])
    distances, ids, counts = index.search([[0]], 3, 3)
    assert_array_equal(ids, [[0, 1, 2]])
    assert_array_equal(distances, [[0, 0, 0]])
    assert_array_equal(counts, [3])
    index = core.SimpleIVF(3).fit([[0.0], [100.0], [200.0]])
    distances, ids, counts = index.search([[0]], 3, 1)
    assert_array_equal(ids, [[0, -1, -1]])
    assert_allclose(distances, [[0, np.inf, np.inf]])
    assert_array_equal(counts, [1])


def test_deterministic_refit_and_input_copy():
    vectors, queries = core.synthetic_data(100, 4, 3)
    index = core.SimpleIVF(4).fit(vectors)
    first = index.search(queries, 5, 2)
    index.fit(vectors)
    for left, right in zip(first, index.search(queries, 5, 2)):
        assert_array_equal(left, right)
    vectors[:] = 0
    for left, right in zip(first, index.search(queries, 5, 2)):
        assert_array_equal(left, right)


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_integer_parameters(value):
    with pytest.raises(ValueError):
        core.SimpleIVF(nlist=value)
    with pytest.raises(ValueError):
        core.SimpleIVF(iterations=value)
    with pytest.raises(ValueError):
        core.exact_search([[0]], [[0]], value)


@pytest.mark.parametrize("values", [[], [[np.nan]], [[np.inf]], [1, 2]])
def test_invalid_vectors(values):
    with pytest.raises(ValueError):
        core.SimpleIVF().fit(values)


def test_unfitted_shape_and_bound_errors():
    with pytest.raises(ValueError, match="fit"):
        core.SimpleIVF().search([[1]])
    with pytest.raises(ValueError, match="nlist"):
        core.SimpleIVF(2).fit([[0]])
    index = core.SimpleIVF(1).fit([[0], [1]])
    for kwargs in ({"k": 3}, {"nprobe": 2}, {"k": 0}, {"nprobe": 0}):
        with pytest.raises(ValueError):
            index.search([[0]], **kwargs)
    with pytest.raises(ValueError, match="dimensions"):
        index.search([[0, 1]], k=1)


@pytest.mark.integration
def test_real_faiss_exact_oracle_full_probe_and_search_effort():
    vectors, queries = core.synthetic_data(512, 12, 8)
    indexes, builds = app.build_indexes(vectors, nlist=8)
    distances, truth = core.exact_search(vectors, queries, 10)
    flat_distances, flat_ids = indexes["flat"].search(queries, 10)
    assert_array_equal(flat_ids, truth)
    assert_allclose(flat_distances, distances, atol=3e-5, rtol=3e-5)
    ivf = indexes["ivf"]
    ivf.nprobe = 8
    full_distances, full_ids = ivf.search(queries, 10)
    assert_array_equal(full_ids, truth)
    assert_allclose(full_distances, distances, atol=3e-5, rtol=3e-5)
    for family, index in indexes.items():
        if family == "hnsw":
            index.hnsw.efSearch = 128
        result = app.measure(index, queries, truth, repeats=2)
        assert result["recall_at_k"] == 1
        assert len(result["latency_samples"]) == 24
        assert 0 < result["p50_ms"] <= result["p95_ms"]
        assert result["missing_slots"] == 0
        assert builds[family] > 0


def test_benchmark_rejects_invalid_inputs():
    vectors, queries = core.synthetic_data(512, 4, 8)
    with pytest.raises(ValueError, match="float32"):
        app.build_indexes(vectors.astype(float), nlist=8)
    with pytest.raises(ValueError, match="39"):
        app.build_indexes(vectors, nlist=64)
    index = faiss.IndexFlatL2(8)
    index.add(vectors)
    for truth in (np.array([[0]]), np.full((4, 1), 512), np.full((4, 1), -1)):
        with pytest.raises(ValueError):
            app.measure(index, queries, truth)


@pytest.mark.integration
def test_quick_cli_records_complete_real_sweep(tmp_path):
    command = [sys.executable, str(TOPIC / "example.py"), "--quick", "--output-dir", str(tmp_path)]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
    paths = list(tmp_path.glob("run-*.json"))
    assert len(paths) == 1
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    assert all(record["controls"].values())
    assert record["review_status"] == "author review required"
    assert record["configuration"]["quick"] is True
    assert len(record["results"]) == 12
    for row in record["results"]:
        assert len(row["latency_samples"]) == 64 * 3
        assert 0 <= row["recall_at_k"] <= 1
        assert row["serialized_bytes"] > 0
        if row["family"] == "ivf" and row["effort"] == 32:
            assert row["mean_candidates"] == 4096
    assert record["source_sha256"]["example.py"]
    assert record["data_sha256"]["queries"] != record["data_sha256"]["corpus"]
