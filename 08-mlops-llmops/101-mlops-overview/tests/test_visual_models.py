"""Scientific invariants and workflow behavior for the separate visual phase."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_statistics import SCENARIOS, drift_metrics, drift_study, predictive_metrics, recovery_study, sample_window
from lab_workflows import (Task, automation_events, critical_path, default_tasks, dependency_graph,
                           deployment, lifecycle_events, promotion, schedule, selection_table, task_graph)


def test_identical_samples_have_zero_distribution_metrics():
    data = np.linspace(-2, 2, 101)
    report = drift_metrics(data, data)
    for name in ("mean_shift", "psi", "js_divergence", "ks", "wasserstein"):
        assert report[name] == pytest.approx(0)


def test_js_is_divergence_and_smoothing_covers_empty_bins():
    report = drift_metrics(np.arange(10.0), np.arange(10.0) + 100)
    p, q = report["hist_reference"], report["hist_current"]
    assert all(v > 0 for v in p + q)
    assert sum(p) == pytest.approx(1) and sum(q) == pytest.approx(1)
    assert report["js_divergence"] == pytest.approx(jensenshannon(p, q) ** 2)
    assert 0 <= report["js_divergence"] <= np.log(2)
    assert report["wasserstein"] == pytest.approx(100)
    assert report["ks"] == 1


def test_constant_reference_is_explicit_not_infinite():
    unchanged = drift_metrics(np.ones(10), np.ones(10))
    changed = drift_metrics(np.ones(10), np.ones(10) * 2)
    assert unchanged["mean_shift"] is None and not unchanged["constant_reference_changed"]
    assert changed["mean_shift"] is None and changed["constant_reference_changed"]
    assert np.isfinite(changed["psi"])


@pytest.mark.parametrize("values", [[], [1], [1, np.nan], [1, np.inf], [[1, 2]], [1j, 2j]])
def test_invalid_samples(values):
    with pytest.raises(ValueError):
        drift_metrics(values, [0, 1])


@pytest.mark.parametrize("kwargs", [{"bins": 1}, {"bins": True}, {"smoothing": 0}, {"smoothing": np.inf}])
def test_invalid_histogram_policy(kwargs):
    with pytest.raises(ValueError):
        drift_metrics([0, 1], [1, 2], **kwargs)


def test_joint_distribution_controls_and_repeatability():
    base = sample_window(101, 1000)
    harmless = sample_window(101, 1000, "Harmless covariate shift")
    concept = sample_window(101, 1000, "Concept drift")
    skew = sample_window(101, 1000, "Training-serving skew")
    np.testing.assert_array_equal(base["y"], harmless["y"])
    np.testing.assert_array_equal(base["X"], concept["X"])
    assert not np.array_equal(base["y"], concept["y"])
    np.testing.assert_array_equal(base["y"], skew["y"])
    np.testing.assert_array_equal(skew["served"], base["X"][:, ::-1])
    np.testing.assert_array_equal(base["X"], sample_window(101, 1000)["X"])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generated_quality_and_metrics_are_finite(scenario):
    study = drift_study(scenario=scenario, n=100, windows=4, onset=1)
    rows = study["rows"]
    assert len(rows) == 4
    assert np.isfinite(rows[["auc", "f1", "ks", "psi", "prediction_js"]]).all().all()


def test_critical_path_and_serial_parallel_bounds():
    tasks = default_tasks()
    critical = critical_path(tasks)
    assert critical["duration"] == 20
    assert "train_B" in critical["path"]
    assert schedule(tasks, workers=3)["makespan"] == 20
    assert schedule(tasks, workers=1)["makespan"] == critical["sequential_duration"] == 32


def test_dependencies_retry_and_failure_propagation():
    retried = schedule(failures={"train_B": 1})
    assert retried["statuses"]["register"] == "completed"
    assert len(retried["attempts"].query("task == 'train_B'")) == 2
    assert retried["makespan"] == 29
    failed = schedule(failures={"schema": 2})
    assert failed["statuses"]["schema"] == "failed"
    assert failed["statuses"]["register"] == "skipped"
    denied = schedule(gate_pass=False)
    assert denied["statuses"]["gate"] == "rejected"
    assert denied["statuses"]["register"] == "skipped"
    rows = retried["attempts"]
    assert rows.query("task == 'evaluate'").start.iloc[0] >= rows[rows.task.str.startswith("train")].end.max()


def test_cycles_missing_dependencies_and_bad_duration():
    for tasks in ([Task("a", 1, ("b",)), Task("b", 1, ("a",))], [Task("a", 1, ("unknown",))],
                  [Task("a", 0)], [Task("a", 1), Task("a", 1)]):
        with pytest.raises(ValueError):
            task_graph(tasks)


def test_five_gates_and_boundaries():
    candidate = {"auc": 0.9, "latency_ms": 100, "cost": 0.4, "error_rate": 0.02}
    assert promotion(candidate, improvement=0)["eligible"]
    assert promotion(candidate, incumbent_auc=.8, improvement=.1)["checks"]["relative_quality"]
    candidate["error_rate"] = 0.03
    assert not promotion(candidate, improvement=0)["checks"]["error_rate"]
    for bad in (float("nan"), float("inf"), -0.1, 1.01):
        with pytest.raises(ValueError):
            promotion({**candidate, "error_rate": bad})
    with pytest.raises(ValueError):
        promotion({"auc": .9})


def test_pareto_and_empty_feasible_set():
    rows = [{"name": "a", "latency_ms": 1., "hypothetical_cost": .1, "validation_auc": .9},
            {"name": "b", "latency_ms": 2., "hypothetical_cost": .2, "validation_auc": .8}]
    table = selection_table(rows)
    assert table.pareto.tolist() == [True, False]
    assert table.best.tolist() == [True, False]
    assert not selection_table(rows, max_latency=0).feasible.any()
    with pytest.raises(ValueError):
        selection_table([{**rows[0], "latency_ms": -1}])


def test_single_target_class_has_explicit_undefined_auc():
    result = predictive_metrics(np.ones(5), np.linspace(.6, .9, 5))
    assert result["auc"] is None and result["f1"] == 1.0


def test_shadow_responses_and_rollback():
    shadow = deployment("Shadow", candidate_error=1.0)
    assert set(shadow["rows"].serving) == {"incumbent"}
    assert shadow["rows"].mirrored.any()
    assert shadow["rolled_back"]
    direct = deployment("Direct", candidate_error=1.0)
    assert direct["rows"].serving.iloc[0] == "candidate"
    assert direct["rows"].serving.iloc[-1] == "incumbent"
    zero = deployment("Canary", fraction=0)
    assert not zero["rows"].candidate_called.any()


def test_ab_assigns_consistent_users_without_safety_stop():
    rows = deployment("A/B", candidate_error=0, max_error=1)["rows"]
    assert rows.groupby("user").serving.nunique().max() == 1


@pytest.mark.parametrize("outcome", ["improves", "rejected", "rollback"])
def test_delayed_labels_release_and_rollback(outcome):
    result = recovery_study(outcome=outcome, n=200)
    rows = result["rows"]
    assert rows.observed_f1.iloc[:2].isna().all()
    np.testing.assert_allclose(rows.observed_f1.iloc[2:], rows.eventual_f1.iloc[:-2])
    assert all(event.get("evidence_window", -1) <= event["window"] - 2 for event in result["events"])
    events = [event["event"] for event in result["events"]]
    assert any("investigation" in event for event in events)
    if outcome == "rejected":
        assert "Candidate rejected" in events and set(rows.version) == {"v1"}
    else:
        assert "Gate passed" in events and "v2" in set(rows.version)
    if outcome == "rollback":
        assert any("Rollback" in event for event in events)
        assert rows.version.iloc[-1] == "v1"


def test_zero_delay_and_no_automatic_release_from_alert():
    rows = recovery_study(delay=0, n=100)["rows"]
    np.testing.assert_allclose(rows.observed_f1, rows.eventual_f1)
    steps = automation_events("Monitoring alert", approved=True)
    assert not any(step.startswith("CD:") for step in steps)
    assert not any("CT:" in step for step in automation_events("Code change"))
    assert "Vector index" in __import__("networkx").descendants(dependency_graph(), "Embedding model")


def test_rejected_lifecycle_exposes_skipped_downstream_stages():
    final = lifecycle_events(False)[-1]
    assert final["status"]["Quality gate"] == "failed"
    assert final["status"]["Register"] == "skipped"
    assert final["status"]["Deploy (simulated)"] == "skipped"
