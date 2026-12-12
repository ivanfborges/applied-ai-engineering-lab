import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

from visual_data import (
    COST_LIMIT, LATENCY_LIMIT, QUALITY_FLOOR, ROLLOUT_LEVELS, STRATEGIES,
    acceptance_population, application_evidence, bootstrap_scenarios, confidence_intervals,
    expected_failures, manifest_scenarios, paired_bootstrap, quality_decision, zero_failure_upper,
)
from visual_delivery import STAGES, pipeline_trace, schedule_matrix
from visual_rollout import RolloutPolicy, simulate_canary


@pytest.fixture(scope="module")
def release_evidence():
    return application_evidence(42, 480)


def test_application_data_uses_shared_cases_and_operation_samples(release_evidence):
    assert [row["correct"] for row in release_evidence.values()] == [11, 12, 8]
    healthy, regressed = release_evidence["healthy"], release_evidence["regressed"]
    assert healthy["eligible"] and not regressed["eligible"]
    assert regressed["critical_failures"] == ("unknown-01",)
    assert (regressed["valid_citations"], regressed["citation_count"]) == (10, 11)
    assert (regressed["correct_abstentions"], regressed["abstention_count"]) == (1, 2)
    for row in release_evidence.values():
        assert all((*row["unit_checks"].values(), *row["integration_checks"].values(), *row["smoke_checks"].values()))
        assert row["p95_seconds"] == pytest.approx(np.quantile(row["latency_seconds"], .95))
        assert row["mean_cost_usd"] == pytest.approx(np.mean(row["tokens"]) * .00002)


def test_pipeline_rejection_blocks_every_later_stage(release_evidence):
    healthy = pipeline_trace(release_evidence["healthy"], "Promoted")
    regressed = pipeline_trace(release_evidence["regressed"], "Promoted")
    assert "Holding" in healthy[-4]["states"]
    assert healthy[-1]["states"] == ["Passed"] * len(STAGES)
    assert regressed[-1]["states"] == ["Passed"] * 3 + ["Failed"] + ["Skipped"] * 5
    holding = pipeline_trace(release_evidence["healthy"], "Holding")
    assert holding[-1]["states"][-2:] == ["Holding", "Pending"]


@pytest.mark.parametrize(("values", "absolute", "relative"), [
    ((.95, .9, .02, .91), True, False),
    ((.85, .9, .04, .89), False, True),
    ((.92, .9, .02, .9), True, True),
])
def test_absolute_and_relative_gates(values, absolute, relative):
    decision = quality_decision(*values)
    assert decision["absolute"] is absolute
    assert decision["relative"] is relative
    assert decision["approved"] is (absolute and relative)


def test_paired_bootstrap_records_true_draws_and_empirical_bound():
    scenarios = bootstrap_scenarios(42, 600, 480)
    assert scenarios == bootstrap_scenarios(42, 600, 480)
    assert [row["passes"] for row in scenarios.values()] == [False, True]
    for data in scenarios.values():
        diffs = np.array(data["candidate"]) - np.array(data["baseline"])
        assert data["means"][0] == pytest.approx(np.mean(diffs[data["first_indices"]]))
        assert np.any(np.bincount(data["first_indices"], minlength=len(diffs)) > 1)
        assert data["lower_bound"] == sorted(data["means"])[int((len(data["means"]) - 1) * (1 - data["confidence"]))]
    assert paired_bootstrap([1, 0], [1, 0], 120, 42)["means"] == [0.0] * 120


def test_acceptance_boundary_and_safety_veto(release_evidence):
    points = {record["name"]: record for record in acceptance_population(release_evidence, 42)}
    boundary = points["Inclusive boundary"]
    assert (boundary["quality"], boundary["p95_seconds"], boundary["mean_cost_usd"]) == (
        QUALITY_FLOOR, LATENCY_LIMIT, COST_LIMIT,
    )
    assert boundary["reasons"] == []
    assert points["Inside volume, unsafe"]["reasons"] == ["Critical safety veto"]


@pytest.mark.parametrize(("candidate", "terminal"), [("healthy", "Promoted"), ("regressed", "Rolled back")])
def test_canary_routes_conserve_traffic_and_enforce_stage_evidence(candidate, terminal):
    result = simulate_canary(candidate, 42, 480)
    assert result == simulate_canary(candidate, 42, 480)
    rows, policy = result["rows"], result["policy"]
    assert rows[-1]["decision"] == terminal
    for row in rows:
        assert row["incoming"] == row["candidate_requests"] + row["stable_requests"]
        assert 0 <= row["target_fraction"] <= 1
        assert 0 <= row["candidate_errors"] <= row["candidate_requests"]
        if row["decision"] == "Promoting":
            assert row["window_candidate_requests"] >= policy["min_requests"]
            assert row["delayed_labels"] >= policy["min_labels"]
            assert row["quality"] >= policy["min_quality"]
            assert row["window_error_rate"] <= policy["max_error_rate"]
            assert row["window_p95"] <= policy["max_p95_seconds"]
            assert row["mean_cost_usd"] <= policy["max_mean_cost_usd"]
    assert rows[-1]["cumulative_errors"] == sum(row["candidate_errors"] for row in rows)
    assert rows[-1]["cumulative_expected"] == pytest.approx(
        sum(row["candidate_requests"] for row in rows) * result["profile"][0]
    )
    assert rows[1]["delayed_labels"] == 0
    if candidate == "healthy":
        assert tuple(dict.fromkeys(row["target_fraction"] for row in rows)) == (0, *ROLLOUT_LEVELS)
    else:
        assert rows[-2]["decision"] == "Rolling back"
        assert rows[-1]["candidate_requests"] == 0
        assert rows[-1]["stable_requests"] == rows[-1]["incoming"]


def test_passing_time_cannot_promote_without_enough_mature_labels():
    policy = RolloutPolicy(min_labels=100_000, max_minutes=8, max_error_rate=1)
    rows = simulate_canary("healthy", 42, 480, policy)["rows"]
    assert rows[-1]["decision"] == "Holding"
    assert {row["target_fraction"] for row in rows} == {0, .05}


def test_risk_and_confidence_boundary_values():
    assert expected_failures(1_000, .05, 10, .1) == 50
    assert expected_failures(1_000, 1, 10, .1) == 1_000
    with pytest.raises(ValueError, match="fractions"):
        expected_failures(1_000, 1.1, 10, .1)
    exact = zero_failure_upper(100)
    assert (1 - exact) ** 100 == pytest.approx(.05)
    assert confidence_intervals(0, 30)["wald"] == [0, 0]
    assert confidence_intervals(0, 30)["wilson"] == pytest.approx([0, .1135134])
    assert confidence_intervals(30, 30)["wilson"] == pytest.approx([.8864866, 1])


def test_rollback_restores_complete_manifest_and_shadow_never_serves():
    records = manifest_scenarios()
    assert [bool(record["issues"]) for record in records] == [False, True, True, False, True, False]
    assert records[0]["manifest"] == records[-1]["manifest"]
    served, inventory, mirrors, _ = STRATEGIES["Shadow"]
    assert served[-1] == 0 and mirrors[-1] == 1 and inventory[-1] == .5
    assert schedule_matrix("Application code") != schedule_matrix("Embedding model")


@pytest.mark.rendering
def test_selected_export_cli_writes_decodable_static_gallery(tmp_path):
    output = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, str(TOPIC / "visualizations.py"), "--only", "pipeline", "--no-gif",
         "--quick", "--output-dir", str(output)],
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "reports" / "run.json").read_text(encoding="utf-8"))
    assert report["configuration"]["modules"] == ["pipeline"]
    assert not list((output / "animations").iterdir())
    assert all((output / artifact["path"]).is_file() for artifact in report["artifacts"])
    with Image.open(output / "figures" / "01_cicd_pipeline_summary.png") as image:
        image.verify()
