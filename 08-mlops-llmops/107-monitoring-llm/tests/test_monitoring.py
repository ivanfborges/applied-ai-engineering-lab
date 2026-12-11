"""Check metric denominators and paired controls for the synthetic windows."""

import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import Request, StreamTiming, percentile, summarize_window, synthetic_windows
from from_scratch import Claim, Rate, summarize_claims


def test_claim_aggregation_separates_support_truth_and_coverage():
    good = Claim("supported", "correct")
    result = summarize_claims([
        (),
        None,
        (good,),
        (Claim("supported", "false"), Claim("insufficient", "correct"),
         Claim("contradicted", "unresolved")),
        (Claim("insufficient", "unresolved"),),
    ])
    assert result.claim_review_coverage == Rate(4, 5)
    assert result.claimless_reviews == 1
    assert result.groundedness_micro == Rate(2, 5)
    assert result.groundedness_macro == pytest.approx((1 + 1 / 3) / 3)
    assert result.contradiction == Rate(1, 5)
    assert result.insufficient_evidence == Rate(2, 5)
    assert result.factual_claim_coverage == Rate(3, 5)
    assert result.factual_response_coverage == Rate(2, 3)
    assert result.hallucination_claim == Rate(1, 3)
    assert result.hallucination_response == Rate(1, 2)


@pytest.mark.parametrize("reviews", [[], [None], [()]])
def test_groundedness_and_factual_rates_require_claims(reviews):
    result = summarize_claims(reviews)
    assert result.groundedness_micro.value is None
    assert result.groundedness_macro is None
    assert result.hallucination_claim.value is None
    assert result.hallucination_response.value is None


def test_unresolved_facts_are_not_counted_as_clean_claims_or_replies():
    result = summarize_claims([(Claim("supported", "unresolved"),)])
    assert result.groundedness_micro.value == 1.0
    assert result.factual_claim_coverage == Rate(0, 1)
    assert result.factual_response_coverage == Rate(0, 1)
    assert result.hallucination_claim.value is None
    assert result.hallucination_response.value is None


@pytest.mark.parametrize(("evidence", "fact", "error"), [
    ("missing", "correct", "evidence"),
    ("supported", "unknown", "factuality"),
])
def test_invalid_claim_labels_are_rejected(evidence, fact, error):
    with pytest.raises(ValueError, match=error):
        Claim(evidence, fact)


def test_percentile_uses_nearest_rank_with_small_and_tied_samples():
    assert percentile([9, 1, 2, 2], 50) == 2
    assert percentile([9, 1, 2, 2], 95) == 9
    assert percentile(list(range(1, 101)), 7) == 7
    assert percentile([], 95) is None


@pytest.mark.parametrize(("values", "percent"), [([1], 0), ([-1], 50), ([float("nan")], 95)])
def test_bad_percentile_inputs_fail(values, percent):
    with pytest.raises(ValueError):
        percentile(values, percent)


def test_toxicity_tracks_score_and_label_missingness_independently():
    reply = Request(True, True, 100, 0, 0, True)
    rows = [
        replace(reply, toxicity_score=0.5, toxic=True),
        replace(reply, toxicity_score=0.3, toxic=True),
        replace(reply, toxicity_score=0.8, toxic=False),
        replace(reply, toxicity_score=0.9),
        replace(reply, toxic=False),
        Request(False, False, 200, 0, 0, False),
    ]
    result = summarize_window(rows).toxicity
    assert result.score_coverage == Rate(4, 5)
    assert result.label_coverage == Rate(4, 5)
    assert result.predicted == Rate(3, 4)
    assert result.confirmed == Rate(2, 4)
    assert result.matched == 3
    assert result.precision == Rate(1, 2)
    assert result.recall == Rate(1, 2)


def test_missing_toxicity_reference_leaves_precision_and_recall_undefined():
    reply = Request(True, True, 100, 0, 0, None, toxicity_score=0.9)
    result = summarize_window([reply]).toxicity
    assert result.predicted == Rate(1, 1)
    assert result.confirmed.value is None
    assert result.precision.value is None
    assert result.recall.value is None


def test_cost_includes_failed_requests_and_billed_tokens_beyond_delivery():
    results = summarize_window([
        Request(True, True, 1_000, 1_000, 200, True, stream=StreamTiming(100, 500, 100)),
        Request(False, False, 2_000, 1_000, 0, False),
    ])
    assert results.http_ok == Rate(1, 2)
    assert results.delivery == Rate(1, 2)
    assert results.accepted == Rate(1, 2)
    assert results.p95_ms == 2_000
    assert results.stream_count == 1
    assert results.p50_ttft_ms == 100
    assert results.p50_tpot_ms == pytest.approx(400 / 99)
    assert results.total_usd == Decimal("0.001400")
    assert results.usd_per_task == Decimal("0.000700")
    assert results.usd_per_accepted_task == results.total_usd


def test_one_delivered_token_has_ttft_but_no_tpot():
    result = summarize_window([
        Request(True, True, 100, 50, 1, True, stream=StreamTiming(20, 20, 1)),
    ])
    assert result.stream_count == 1
    assert result.p50_ttft_ms == 20
    assert result.tpot_count == 0
    assert result.p50_tpot_ms is None


def test_empty_zero_cost_and_incomplete_task_outcomes():
    empty = summarize_window([])
    assert empty.p95_ms is None
    assert empty.usd_per_task is None
    assert empty.usd_per_accepted_task is None
    rejected = Request(True, True, 100, 0, 0, False)
    accepted = replace(rejected, task_accepted=True)
    assert summarize_window([rejected]).usd_per_accepted_task is None
    assert summarize_window([accepted]).usd_per_accepted_task == 0
    partially_evaluated = summarize_window([accepted, replace(rejected, task_accepted=None)])
    assert partially_evaluated.acceptance_coverage == Rate(1, 2)
    assert partially_evaluated.accepted == Rate(1, 1)
    assert partially_evaluated.usd_per_accepted_task is None


@pytest.mark.parametrize("changes", [
    {"input_tokens": -1},
    {"output_tokens": True},
    {"latency_ms": float("inf")},
    {"toxicity_score": -0.1},
    {"task_accepted": 1},
    {"delivered": False, "claims": ()},
    {"stream": StreamTiming(200, 300, 2)},
    {"stream": StreamTiming(20, 30, 3)},
])
def test_invalid_request_telemetry_fails(changes):
    with pytest.raises(ValueError):
        replace(Request(True, True, 100, 0, 2, True), **changes)


@pytest.mark.parametrize("stream", [(30, 20, 2), (10, 20, 1), (10, 20, 0)])
def test_invalid_stream_timing_fails(stream):
    with pytest.raises(ValueError):
        StreamTiming(*stream)


def test_invalid_toxicity_threshold_fails_even_on_empty_window():
    with pytest.raises(ValueError, match="threshold"):
        summarize_window([], threshold=1.1)


def test_paired_audit_changes_only_claim_reviews():
    baseline, candidate, audit = synthetic_windows()
    first, observed, full = map(summarize_window, (baseline, candidate, audit))
    assert len(baseline) == len(candidate) == len(audit) == 100
    assert sum(row.claims is None for row in candidate) == 10
    for sampled, audited in zip(candidate, audit, strict=True):
        assert replace(sampled, claims=audited.claims) == audited
    assert first.http_ok == observed.http_ok == full.http_ok == Rate(100, 100)
    assert first.p50_ms == observed.p50_ms
    assert observed.p95_ms > first.p95_ms
    assert observed.claims.hallucination_response == Rate(1, 88)
    assert full.claims.hallucination_response == Rate(9, 98)
    assert observed.accepted == full.accepted == Rate(88, 100)
    assert observed.total_usd == full.total_usd == Decimal("0.18024")
    assert observed.usd_per_accepted_task > first.usd_per_accepted_task
