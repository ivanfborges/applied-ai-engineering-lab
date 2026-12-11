"""Numerical contracts and controlled alternatives for the visual lab."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from from_scratch import Claim
import visual_models as model
from visual_monitoring import (
    Event, Interventions, MonitoringPolicy, alert_transitions, production_bank, rolling_monitor, simulate_events,
)
from visualizations import experiment_data


def test_support_and_truth_remain_separate_with_missing_labels():
    replies = [
        (Claim("supported", "unresolved"),),
        (Claim("supported", "false"), Claim("insufficient", "correct"),
         Claim("contradicted", "unresolved"), Claim("insufficient", "correct")),
        (),
        None,
    ]
    result = model.claim_metrics(replies)
    assert result["micro"] == 2 / 5
    assert result["macro"] == (1 + 1 / 4) / 2
    assert result["contradicted"] == 1 / 5
    assert result["insufficient"] == 2 / 5
    assert result["false_claim"] == 1 / 3
    assert result["false_reply"] == 1
    assert result["factual_coverage"] == 3 / 5
    assert result["reply_coverage"] == 1 / 2


def test_empty_claims_and_invalid_categories():
    result = model.claim_metrics([(), None])
    assert result["macro"] is None and result["micro"] is None and result["false_reply"] is None
    assert result["claims"] == 0
    with pytest.raises(ValueError, match="evidence"):
        Claim("unknown", "correct")
    with pytest.raises(ValueError, match="factuality"):
        Claim("supported", "unsupported")


def test_joint_claim_distribution_changes_truth_when_supporting_sources_are_stale():
    bank = np.full((3, 4, 5), 0.25)
    reliable = model.claim_replies(bank, 4, 1, 1, 0)
    stale = model.claim_replies(bank, 4, 0, 1, 0)
    assert [len(reply) for reply in reliable] == [1, 2, 3]
    assert model.claim_metrics(reliable)["false_claim"] == 0
    assert model.claim_metrics(stale)["false_claim"] == 1
    assert model.claim_metrics(reliable)["micro"] == model.claim_metrics(stale)["micro"] == 1
    assert model.claim_replies(bank, 0, 0, 0, 0) == [(), (), ()]


@pytest.mark.parametrize(("threshold", "expected"), [
    (0, model.Confusion(2, 3, 0, 0)),
    (0.5, model.Confusion(2, 2, 1, 0)),
    (1, model.Confusion(1, 0, 3, 1)),
])
def test_confusion_threshold_includes_scores_equal_to_the_threshold(threshold, expected):
    actual = model.confusion([0.5, 1], [0, 0.5, 0.75], threshold)
    assert actual == expected


def test_tied_score_curve_and_empty_precision():
    curve = model.threshold_curve(np.array([0.5, 1.0]), np.array([0.5, 0.0]))
    np.testing.assert_allclose(curve["fpr"], [0, 0, 0.5, 1])
    np.testing.assert_allclose(curve["recall"], [0, 0.5, 1, 1])
    assert np.isnan(curve["precision"][0])
    result = model.confusion([0.7], [0.1], 1).metrics()
    assert result["precision"] is None and result["recall"] == 0 and result["specificity"] == 1
    with pytest.raises(ValueError):
        model.confusion([1.1], [0], 0.5)


def test_latency_quantiles_with_outcomes_and_inclusive_slo():
    rows = np.array([[0, 1, 1], [0, 0, 1], [0, 1, 0], [0, 1, 1]])
    result = model.latency_sample(rows, 2, 0, 0.5, 8, 2, 10)
    assert model.quantile([7, 0, 2, 1], 0.5) == 1
    assert model.quantile([7, 0, 2, 1], 0.95) == 7
    assert model.quantile([], 0.99) is None
    assert result["timeouts"] == 1 and result["failed"] == 1 and result["miss"] == 0.5
    assert result["quantiles"] == result["theory"] == [2, 2, 2, 2]
    np.testing.assert_allclose(result["elapsed"], [2, 10, 2, 2])
    with pytest.raises(ValueError):
        model.quantile([1], 0)


@pytest.mark.parametrize("output", [0, 1, 12])
def test_streaming_handles_zero_and_one_token_and_buffering(output):
    plain = model.inference_timeline(800, output, 0.4, 0.5, 1000, 50, False)
    buffered = model.inference_timeline(800, output, 0.4, 0.5, 1000, 50, True)
    assert len(plain["tokens"]) == output
    assert plain["end"] == buffered["end"] == pytest.approx(1.96 + output / 50)
    assert plain["model_ttft"] == buffered["model_ttft"]
    if output == 0:
        assert plain["model_ttft"] is None and buffered["client_ttft"] is None
    else:
        assert plain["client_ttft"] == plain["model_ttft"] == pytest.approx(1.84)
        assert buffered["client_ttft"] == buffered["end"]
    if output <= 1:
        assert plain["tpot"] is None and plain["throughput"] is None
    else:
        assert plain["tpot"] == 0.02 and plain["throughput"] == 50


def test_context_accounting_cap_and_information_loss_are_explicit():
    series = model.context_series(18, 5, 360, 8000)
    for rows in series.values():
        assert all(sum(row["components"]) == row["input"] <= 8000 for row in rows)
        assert rows[-1]["cumulative_tokens"] == sum(row["input"] + row["output"] for row in rows)
        assert rows[-1]["cumulative_cost"] == pytest.approx(sum(
            model.token_cost(row["input"], row["output"], 0.50, 2.0) for row in rows
        ))
    assert series["Sliding window"][-1]["retained"] < series["Unlimited history"][-1]["retained"]
    assert series["Compression"][-1]["retained"] < 1
    assert series["Compression"][-1]["cumulative_tokens"] < series["Unlimited history"][-1]["cumulative_tokens"]


def test_retry_cost_counts_failed_attempts_and_logical_tasks_once():
    policy = model.CostPolicy(1000, 100, 0.50, 2.00, 0.5, 1, 0.0002, 0.0001)
    trials = np.array([[0.1, 0.1, 0.1], [0.8, 0.1, 0.2], [0.8, 0.1, 0.8]])
    result = model.task_costs(policy, trials)
    assert model.token_cost(1000, 100, 0.50, 2.00) == pytest.approx(0.0007)
    assert (result["tasks"], result["attempts"], result["accepted"]) == (3, 5, 2)
    assert result["total"] == pytest.approx(0.0046)
    assert result["per_request"] == pytest.approx(0.0046 / 5)
    assert result["per_success"] == pytest.approx(0.0046 / 2)
    assert model.task_costs(replace(policy, probability=0), trials)["per_success"] is None
    assert model.cost_expectation(replace(policy, probability=0))[2] is None
    assert model.token_cost(0, 0, 1, 2) == 0
    with pytest.raises(ValueError):
        model.token_cost(-1, 0, 1, 2)


@pytest.mark.parametrize(("failures", "size", "expected"), [
    (0, 20, (0, 0.1611251580528194)),
    (5, 10, (0.236593090512564, 0.763406909487436)),
    (20, 20, (0.8388748419471806, 1)),
])
def test_wilson_bounds_and_zero_count(failures, size, expected):
    assert model.wilson_interval(failures, size) == pytest.approx(expected)


def test_weighting_uses_population_mix_and_validates_positive_strata_sizes():
    weighted = model.weighted_strata((1, 16), (100, 100), (0.9, 0.1))
    assert weighted == pytest.approx(0.025)
    assert weighted != 17 / 200
    with pytest.raises(ValueError):
        model.weighted_strata((0, 16), (0, 100), (0.9, 0.1))
    with pytest.raises(ValueError):
        model.wilson_interval(5, 4)


def test_synthetic_evaluator_forward_model_and_perfect_detector():
    assert model.detected_prevalence(0.02, 0.90, 0.95) == pytest.approx(0.067)
    assert model.detected_prevalence(0.02, 1, 1) == 0.02
    assert model.detected_prevalence(0, 1, 0.95) == pytest.approx(0.05)
    assert model.evaluator_sample(42, 0.02, 0.90, 0.95, 10_000, 100)["se"] < 0.003
    with pytest.raises(ValueError):
        model.detected_prevalence(0.02, 1.1, 0.95)


def test_pareto_duplicates_and_maximized_quality_dimension():
    a = model.Objectives(2, 0.01, 0.9)
    lower_quality = model.Objectives(2, 0.01, 0.8)
    cheaper_slower = model.Objectives(3, 0.007, 0.9)
    assert not model.dominates(a, a)
    assert model.dominates(a, lower_quality)
    assert model.pareto_mask([a, a, lower_quality, cheaper_slower]) == [True, True, False, True]


def test_slo_boundary_values_are_inclusive_for_every_constraint():
    limits = model.Limits()
    boundary = vars(limits)
    assert model.slo_compliance(boundary, limits)
    for field, delta in (("latency", 0.001), ("cost", 0.001), ("success", -0.001),
                         ("groundedness", -0.001), ("hallucination", 0.001)):
        assert not model.slo_compliance({**boundary, field: boundary[field] + delta}, limits)


def test_repeatability_and_nontrivial_configuration_cloud():
    assert experiment_data("toxicity", 42, True) == experiment_data("toxicity", 42, True)
    assert experiment_data("toxicity", 42, True) != experiment_data("toxicity", 43, True)
    cloud = experiment_data("pareto", 42, True)["configurations"]
    assert len(cloud) == 144 and 0 < sum(row["pareto"] for row in cloud) < len(cloud)
    assert 0 < sum(model.slo_compliance(row, model.Limits()) for row in cloud) < len(cloud)


def test_alert_persistence_missingness_and_recovery():
    assert alert_transitions([True, None, True, True, False, None, False, False, True], 2, 2) == [
        (3, "opened"), (7, "recovered")
    ]


def test_as_of_coverage_and_rolling_proportions_pool_request_counts():
    sample = Event("req", "trace", 0, "baseline", "v1", "success", True, 2.0,
                   1200, 140, 0.001, 4, 3, True, False, 1, True)
    failure = replace(sample, outcome="failed", accepted=False, review_ready_window=None, evaluator_flag=None)
    fresh = replace(sample, window=1, latent_claims=1, latent_supported=1,
                    latent_false_reply=False, evaluator_flag=False, review_ready_window=2)
    cohorts = [[sample, failure, failure], [fresh], []]
    rows, _ = rolling_monitor(cohorts, MonitoringPolicy(window=3, min_sample=1))
    assert rows[0]["coverage"] == 0 and rows[0]["flags"] is None and rows[0]["ground"] is None
    assert rows[1]["api"] == 0.5 and rows[1]["coverage"] == 0.5
    assert rows[1]["flags"] == 1 and rows[1]["ground"] == 3 / 4
    assert rows[2]["flags"] == 0.5 and rows[2]["ground"] == 4 / 5


@pytest.mark.parametrize("field", ["provider", "context", "evaluator"])
def test_isolated_incident_toggles_preserve_unrelated_ground_truth(field):
    bank = production_bank(42, 28, 20)
    off = Interventions(False, False, False, False, False)
    base = simulate_events(bank, off, review_rate=1, delay=0)
    changed = simulate_events(bank, replace(off, **{field: True}), review_rate=1, delay=0)
    pairs = [(first, second) for a, b in zip(base, changed, strict=True) for first, second in zip(a, b, strict=True)]
    assert any(first != second for first, second in pairs)
    for first, second in pairs:
        assert first.request_id == second.request_id and first.trace_id == second.trace_id
        assert first.latent_false_reply == second.latent_false_reply
        assert first.latent_supported == second.latent_supported
        assert first.accepted == second.accepted
        assert first.review_ready_window == second.review_ready_window
        if field != "provider":
            assert first.elapsed_s == second.elapsed_s
        if field != "context":
            assert first.inference_usd == second.inference_usd


def test_no_samples_remain_missing_and_do_not_trigger_quality_alerts():
    cohorts = simulate_events(production_bank(42, 24, 12), review_rate=0)
    rows, alerts = rolling_monitor(cohorts, MonitoringPolicy(min_sample=1))
    assert all(row["ground"] is None and row["flags"] is None for row in rows)
    assert not {alert["metric"] for alert in alerts} & {"Groundedness", "Evaluator flags"}
