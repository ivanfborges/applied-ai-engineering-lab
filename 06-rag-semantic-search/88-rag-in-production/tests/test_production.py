"""Cache scope/expiry, bounded serving, cost accounting and paired diagnostics."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import example as app
from from_scratch import Answer, ResponseCache, Scope, cache_key, demo, unit_vector


@pytest.fixture
def scope():
    return Scope("tenant-a", "permissions-v1", "kb-v1")


def request(base_scope, **kwargs):
    return replace(app.Request(0, 0, "refund", base_scope, 100, 300, 200), **kwargs)


def test_absolute_ttl_is_not_extended_by_reads(scope):
    cache = ResponseCache(ttl_ms=100)
    answer = Answer("30 days", "refund", "kb-v1")
    cache.put("refund", scope, answer, 10)
    assert cache.exact("refund", scope, 109).answer == answer
    assert cache.exact("refund", scope, 110) is None


@pytest.mark.parametrize("field", list(Scope.__dataclass_fields__))
def test_every_scope_dimension_isolates_exact_and_semantic_entries(scope, field):
    cache = ResponseCache()
    cache.put("refund", scope, Answer("30 days", "refund", "kb-v1"), 0, [1, 0])
    other = replace(scope, **{field: "different"})
    assert cache_key("refund", scope) != cache_key("refund", other)
    assert cache.exact("refund", other, 1) is None
    assert cache.semantic([1, 0], other, 1) == (None, None)


def test_exact_query_is_not_silently_rewritten(scope):
    assert cache_key("Refund?", scope) != cache_key("refund?", scope)
    assert cache_key("a", scope) == cache_key("a", replace(scope))


def test_fifo_and_expiration_remove_entries(scope):
    cache = ResponseCache(ttl_ms=10, max_entries=2)
    answer = Answer("text", "id", "kb-v1")
    for i in range(3):
        cache.put(str(i), scope, answer, i)
    assert cache.exact("0", scope, 2) is None
    assert cache.exact("1", scope, 2).answer == answer
    assert cache.exact("2", scope, 12) is None
    assert not cache.entries


def test_semantic_selects_best_eligible_entry_and_expires(scope):
    cache = ResponseCache(ttl_ms=10)
    cache.put("low", scope, Answer("low", "a", "v1"), 0, [0, 1])
    cache.put("high", scope, Answer("high", "b", "v1"), 0, [1, 0])
    hit, score = cache.semantic([2, 0], scope, 1, 1.0)
    assert hit.query == "high" and score == 1.0
    assert cache.semantic([1, 0], scope, 10) == (None, None)


def test_semantic_threshold_tie_and_dimension(scope):
    cache = ResponseCache()
    for query in ("first", "second"):
        cache.put(query, scope, Answer(query, "id", "v1"), 0, [1, 0])
    assert cache.semantic([1, 0], scope, 0)[0].query == "first"
    assert cache.semantic([0, 1], scope, 0, 0.1) == (None, None)
    with pytest.raises(ValueError, match="dimension"):
        cache.semantic([1, 0, 0], scope, 0)
    with pytest.raises(ValueError, match="backward"):
        cache.exact("first", scope, 10)
        cache.exact("first", scope, 9)


@pytest.mark.parametrize("vector", [[], [0, 0], [float("nan")], [float("inf")], ["x"], [True], None, [[1]]])
def test_invalid_vectors(vector):
    with pytest.raises(ValueError):
        unit_vector(vector)


def test_normalization_handles_large_finite_values():
    assert unit_vector([1e308, 1e308]) == pytest.approx([2 ** -0.5, 2 ** -0.5])


@pytest.mark.parametrize("threshold", [-1.1, 1.1, float("nan"), True])
def test_invalid_threshold(scope, threshold):
    with pytest.raises(ValueError):
        ResponseCache().semantic([1], scope, 0, threshold)


@pytest.mark.parametrize("kwargs", [{"ttl_ms": 0}, {"ttl_ms": -1}, {"ttl_ms": float("inf")}, {"max_entries": 0}, {"max_entries": True}])
def test_invalid_cache_configuration(kwargs):
    with pytest.raises(ValueError):
        ResponseCache(**kwargs)


def test_constructed_similarity_is_not_intent_equivalence():
    result = demo()
    assert result["cosine"] > 0.99
    assert result["accepted_by_similarity_only"]
    assert not result["equivalent_intent_label"]
    assert result["expired_at_boundary"]


def test_missing_evidence_and_retrieval_failure_never_call_models(scope):
    config = app.Config(cache=False)
    for row in (request(scope, query="unknown"), request(scope, retrieval_failure=True)):
        result = app.simulate((row,), config)[0]
        assert result["answer"] is None
        assert not result["fallback_attempted"]
        assert [s["stage"] for s in result["stages"]] == ["request", "retrieval"]


def test_primary_failure_can_fallback_with_same_evidence(scope):
    row = app.simulate((request(scope, primary_failure=True),), app.Config(cache=False))[0]
    assert row["fallback_attempted"] and row["correct"]
    assert row["answer"]["source_id"] == "refund"
    assert row["latency_ms"] == 625
    assert row["cost_units"] == pytest.approx(sum(app.CHARGES[k] for k in ("request", "retrieval", "primary", "fallback", "validation")))


def test_failed_primary_and_fallback_are_both_charged(scope):
    req = request(scope, primary_failure=True, fallback_failure=True)
    row = app.simulate((req,), app.Config(cache=False))[0]
    assert row["answer"] is None and row["fallback_attempted"]
    assert row["cost_units"] == pytest.approx(0.0031)
    assert app.summarize([row])["cost_per_correct_answer"] is None


def test_deadline_caps_retrieval_and_prevents_generation(scope):
    row = app.simulate((request(scope, retrieval_ms=2000),), app.Config(cache=False, deadline_ms=100))[0]
    assert row["latency_ms"] == 100
    assert row["status"] == "deadline"
    assert row["cost_units"] == pytest.approx(0.0003)
    assert not row["stages"][-1]["completed"]


def test_primary_cap_reserves_time_for_fallback_validation(scope):
    row = app.simulate((request(scope, primary_ms=2000, fallback_ms=200),), app.Config(cache=False))[0]
    assert row["correct"] and row["fallback_attempted"]
    assert row["latency_ms"] == 975
    primary = next(s for s in row["stages"] if s["stage"] == "primary")
    assert primary["duration_ms"] == 650 and not primary["completed"]


def test_no_fallback_when_validation_reserve_exhausts_budget(scope):
    config = app.Config(cache=False, deadline_ms=125)
    row = app.simulate((request(scope),), config)[0]
    assert row["answer"] is None and not row["fallback_attempted"]


def test_timed_out_fallback_never_returns_an_answer(scope):
    config = app.Config(cache=False, deadline_ms=800)
    row = app.simulate((request(scope, primary_failure=True, fallback_ms=2000),), config)[0]
    assert row["answer"] is None and row["latency_ms"] <= 800
    assert row["fallback_attempted"]


def test_oracle_detects_wrong_answer_after_shape_gate_and_cache_reuse(scope):
    first = request(scope, primary_wrong=True)
    second = replace(first, request_id=1, arrival_ms=2000, primary_wrong=False)
    rows = app.simulate((first, second), app.Config())
    assert all(row["status"] == "answered" and not row["correct"] for row in rows)
    assert rows[1]["cache_hit"]
    assert app.summarize(rows)["correct_cache_hit_rate"] == 0


def test_version_control_isolates_kb_update_and_preserves_ablation(scope):
    before = request(scope)
    after = replace(before, request_id=1, arrival_ms=2000, scope=replace(scope, kb_version="kb-v2"))
    safe = app.simulate((before, after), app.Config())
    unsafe = app.simulate((before, after), app.Config(version_key=False))
    assert safe[1]["correct"] and not safe[1]["cache_hit"]
    assert unsafe[1]["cache_hit"] and unsafe[1]["stale"] and not unsafe[1]["correct"]


def test_expiry_causes_recompute_in_simulator(scope):
    first = request(scope)
    second = replace(first, request_id=1, arrival_ms=2000)
    rows = app.simulate((first, second), app.Config(ttl_ms=100))
    assert not rows[1]["cache_hit"] and rows[1]["correct"]


def test_paired_outcomes_and_aggregate_accounting():
    requests = app.workload(100)
    assert requests == app.workload(100)
    for config in (app.Config(), app.Config(cache=False), app.Config(fallback=False)):
        rows = app.simulate(requests, config)
        assert [r["request_id"] for r in rows] == [r.request_id for r in requests]
        assert all(0 <= r["latency_ms"] <= config.deadline_ms for r in rows)
        assert all(r["cost_units"] == pytest.approx(sum(s["charge"] for s in r["stages"])) for r in rows)
        assert all(r["latency_ms"] == pytest.approx(sum(s["duration_ms"] for s in r["stages"])) for r in rows)
        assert app.summarize(rows)["answer_rate"] + app.summarize(rows)["abstention_rate"] == pytest.approx(1)


def test_percentiles_use_request_distribution():
    assert app.percentile([0, 100], 0.95) == 95
    assert app.percentile([17], 0.99) == 17
    with pytest.raises(ValueError):
        app.percentile([], 0.95)
    with pytest.raises(ValueError):
        app.summarize([])


def test_paired_quality_counts_wins_and_losses_without_unpairing():
    baseline = [{"request_id": i, "correct": value} for i, value in enumerate([True, False, True, False])]
    candidate = [{"request_id": i, "correct": value} for i, value in enumerate([False, True, True, False])]
    assert app.paired_quality(baseline, candidate) == {
        "gained_correct": 1, "lost_correct": 1, "both_correct": 1,
        "both_incorrect_or_abstained": 1}
    with pytest.raises(ValueError, match="paired"):
        app.paired_quality(baseline, candidate[::-1])


@pytest.mark.parametrize("kwargs", [{"deadline_ms": 0}, {"primary_cap_ms": -1}, {"validation_ms": float("nan")}, {"fallback": "yes"}])
def test_invalid_serving_config(kwargs):
    with pytest.raises(ValueError):
        app.Config(**kwargs)


def test_invalid_requests_and_overlap(scope):
    with pytest.raises(ValueError):
        request(scope, retrieval_ms=-1)
    with pytest.raises(ValueError):
        request(scope, scope=replace(scope, kb_version="missing"))
    with pytest.raises(ValueError, match="non-overlapping"):
        app.simulate((request(scope), request(scope, request_id=1, arrival_ms=1)), app.Config())
    with pytest.raises(ValueError):
        app.workload(1)


def test_cli_runs_from_another_working_directory(tmp_path):
    result = subprocess.run([sys.executable, str(TOPIC / "example.py"), "--requests", "10"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "SYNTHETIC" in result.stdout and "unversioned-cache-control" in result.stdout
    result = subprocess.run([sys.executable, str(TOPIC / "from_scratch.py")],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["accepted_by_similarity_only"]
