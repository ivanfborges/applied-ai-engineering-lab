"""Independent mathematical controls for synthetic visual traces and real FAISS grids."""

import importlib.util
import json
from pathlib import Path
import sys

import faiss
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits


TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
for name in ("from_scratch", "example", "ann_visual_core", "ann_benchmark"):
    spec = importlib.util.spec_from_file_location(name, TOPIC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
core, bench = sys.modules["ann_visual_core"], sys.modules["ann_benchmark"]


@pytest.fixture(autouse=True)
def single_thread():
    old = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        yield
    faiss.omp_set_num_threads(old)


def test_normalization_rankings_and_score_identity():
    vectors, query = core.mixture(90, 3), np.array([2.5, .8, 1.])
    unit_x, unit_q = core.unit(vectors), core.unit([query])[0]
    rankings = [core.ranking(vectors, query, metric, True, 90)[0] for metric in ("l2", "cosine", "inner")]
    assert_array_equal(rankings[0], rankings[1])
    assert_array_equal(rankings[0], rankings[2])
    assert_allclose(np.sum((unit_x - unit_q)**2, axis=1), 2 - 2 * unit_x @ unit_q, atol=1e-14)
    with pytest.raises(ValueError, match="zero"):
        core.unit([[0, 0]])


@pytest.mark.parametrize("seed", [42, 43, 17])
def test_ivf_partition_invariants_and_boundary_failure(seed):
    model, query = core.boundary_case(seed)
    lists = model["lists"]
    assert_array_equal(np.sort(np.concatenate(lists)), np.arange(len(model["vectors"])))
    assert 0 < core.probe(model, query, 1)["recall"] < 1
    previous, count = 0, 0
    for p in range(1, len(lists) + 1):
        result = core.probe(model, query, p)
        assert result["recall"] >= previous
        assert len(result["candidates"]) >= count
        assert np.all((result["ids"] >= 0) & (result["ids"] < len(model["vectors"])))
        previous, count = result["recall"], len(result["candidates"])
    assert result["recall"] == 1
    assert count == len(model["vectors"])


def test_exact_trace_counts_and_current_best_match_independent_sort(monkeypatch):
    x = core.mixture(60)
    query = np.array([1., 2.])
    evaluated = 0
    original = core.squared_l2

    def counted(queries, vectors):
        nonlocal evaluated
        evaluated += len(vectors)
        return original(queries, vectors)

    monkeypatch.setattr(core, "squared_l2", counted)
    states = core.exact_trace(x, query, 5, batch=7)
    assert evaluated == 60
    assert states[0]["evaluations"] == 0
    assert states[-1]["evaluations"] == 60
    for state in states[1:]:
        seen = state["visited"]
        independent = sorted(seen, key=lambda i: (sum((x[i] - query)**2), i))[:5]
        assert_array_equal(state["ids"], independent)
    with pytest.raises(ValueError):
        core.exact_trace(x, query, candidate_ids=[0, 0])


@pytest.mark.parametrize("seed", [42, 43])
def test_graph_real_traversal_narrow_failure_and_exhaustive_recovery(seed):
    graph, query = core.graph_case(seed)
    assert all(i in graph["layers"][layer] for i, level in enumerate(graph["levels"]) for layer in range(level + 1))
    for event in graph["events"]:
        assert all(other < event["node"] and level <= event["level"] for level, other in event["selected"])
    narrow = core.graph_search(graph, query, k=3, ef=3)
    broad = core.graph_search(graph, query, k=3, ef=len(graph["vectors"]))
    assert narrow["recall"] < 1
    assert broad["recall"] == 1
    assert broad["calculations"] == len(graph["vectors"])
    assert any(state["phase"] == "descend" for state in narrow["states"])
    assert all(len(state["ids"]) <= 3 for state in narrow["states"])
    assert all(0 <= state["calculations"] <= len(graph["vectors"]) for state in narrow["states"])
    with pytest.raises(ValueError):
        core.graph_search(graph, query, k=5, ef=3)


def test_layer_sampling_population_uses_M_parameterization():
    n, M = 200_000, 4
    levels = np.floor(-np.log(np.random.default_rng(42).random(n)) / np.log(M)).astype(int)
    for level in range(4):
        count = np.sum(levels >= level)
        probability = M**(-level)
        expected, sd = n * probability, np.sqrt(n * probability * (1 - probability))
        assert abs(count - expected) <= max(1, 5 * sd)


def test_pq_codes_reconstruction_and_adc_against_direct_distance():
    x = core.mixture(180, 12)
    books = core.fit_pq(x, 3, 3)
    codes = core.encode_pq(x, books)
    rebuilt = core.decode_pq(codes, books)
    assert codes.dtype == np.uint8
    assert codes.shape == (180, 3)
    assert np.all(codes < 8)
    query = np.arange(12) / 8
    distances, lookup, contributions = core.adc(query, codes, books)
    assert_allclose(distances, np.sum((rebuilt - query)**2, axis=1), rtol=2e-7, atol=2e-7)
    assert_allclose(distances, contributions.sum(axis=1))
    assert_allclose(lookup[0], [sum((query[:4] - word)**2) for word in books[0]])
    with pytest.raises(ValueError):
        core.decode_pq(np.full((2, 3), 8), books)


@pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 9))
def test_quantization_error_components_and_score_error(angle):
    x, q = np.array([1.6, .4, .8]), np.array([1., 1., .2])
    e = .6 * np.array([np.cos(angle), np.sin(angle), 0])
    result = core.error_decomposition(x, q, e)
    assert_allclose(result["parallel"] + result["perpendicular"], e, atol=1e-15)
    assert abs(result["parallel"] @ result["perpendicular"]) < 1e-14
    assert_allclose(result["norm"], .6)
    assert_allclose(result["exact"] - result["approximate"], q @ e, atol=1e-14)
    assert_allclose(result["query_projection"] @ q, q @ e, atol=1e-14)
    assert result["loss"] >= 0


def test_scann_inspired_pipeline_cannot_rescore_absent_items():
    result = core.scann_pipeline()
    assert set(result["final"]) <= set(result["shortlist"]) <= set(result["candidates"])
    expected = sorted(result["shortlist"], key=lambda i: -result["exact_scores"][i])[:5]
    assert_array_equal(result["final"], expected)


def test_dimensionality_populations_rankings_and_finite_statistics():
    records, samples = core.dimensionality(n=64, pairs=100)
    assert len(records) == 24
    for row in records:
        assert 0 <= row["nearest"] <= row["farthest"]
        assert row["relative_contrast"] >= 0
        assert np.isfinite(row["distance_cv"])
        assert len(row["exact_ids"]) == 16
        assert len(samples[(row["dimension"], row["distribution"])]) == 100


def test_rag_neighbor_recall_relevance_and_filtering_are_distinct():
    data = core.rag_scenarios()
    rows = {row["name"]: row for row in data["rows"]}
    exact = rows["Exact embedding rank"]
    rerank = rows["Rerank exact candidates"]
    assert exact["ann_recall_at_5"] == 1 and exact["precision"] == 0
    assert rerank["precision"] > exact["precision"]
    assert rows["Rerank missing candidates"]["relevance_recall"] == 0
    assert len(rows["Post-filter small pool"]["final"]) < 2
    assert rows["Over-retrieve then filter"]["candidate_relevance_recall"] > exact["candidate_relevance_recall"]
    for row in data["rows"]:
        assert set(row["final"]) <= set(row["filtered"]) <= set(row["retrieved"])
        assert 0 <= row["relevance_recall"] <= 1


def test_storage_replication_precision_and_retention():
    a, b = core.storage(n=100, dimension=8), core.storage(n=100, dimension=8, replicas=3, retain=True)
    assert a["raw_float32"] == 3200
    assert a["raw_float16"] == 1600
    assert b["pq_codes"] == 3 * a["pq_codes"]
    assert b["pq_with_originals"] == 3 * (a["pq_codes"] + 3200)


@pytest.mark.integration
def test_real_small_faiss_grid_records_and_configuration_identities(tmp_path):
    table, metadata = bench.run_benchmark(tmp_path, n=640, dimension=8, queries=12, k=5, repeats=2,
                                         hnsw_m=(4,), ef_construction=(20,), ef_search=(8, 16),
                                         nlists=(4,), nprobes=(1, "all"), pq_m=(2,), pq_bits=(2,))
    assert len(table) == 7 and table.config_id.nunique() == 7
    assert set(table.family) == {"flat", "hnsw", "ivf_flat", "ivf_pq"}
    assert table[(table.family == "ivf_flat") & (table.nprobe == 4)].recall_at_k.iloc[0] == 1
    assert table[table.family == "flat"].recall_at_k.iloc[0] == 1
    assert np.all(table.p99_ms >= table.p95_ms)
    assert np.all(table.batch_qps > 0)
    assert np.all(table.latency_calls == 24)
    assert metadata["scann"]["evaluated"] is False
    assert len(json.loads((tmp_path / "benchmark_timings.json").read_text())) == 7
    persisted = pd.read_csv(tmp_path / "benchmark_results.csv")
    assert_allclose(persisted.recall_at_k, table.recall_at_k)
    assert (table.groupby("build_id").build_seconds.nunique() == 1).all()
    with pytest.raises(FileExistsError):
        bench.run_benchmark(tmp_path, n=640, dimension=8, queries=12, k=5,
                            hnsw_m=(4,), ef_construction=(20,), ef_search=(8,),
                            nlists=(4,), pq_m=(2,), pq_bits=(2,))
