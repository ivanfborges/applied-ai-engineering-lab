"""Policy boundaries, monitoring blind spots and real local MLflow integration."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import MODEL_NAME, fingerprint, run_lifecycle, synthetic_splits
from from_scratch import auc_gate, evaluate_candidate, mean_shift


def test_auc_boundary():
    assert auc_gate(0.8, 0.8)["eligible"]
    assert not auc_gate(np.nextafter(0.8, 0.0), 0.8)["eligible"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.01, True, "0.9", 0.9j])
def test_auc_rejects_invalid_evidence_and_policy(value):
    with pytest.raises(ValueError):
        auc_gate(value)
    with pytest.raises(ValueError):
        auc_gate(0.9, value)


@pytest.mark.parametrize("field,value,failed", [
    ("auc", 0.84, "absolute_quality"),
    ("auc", 0.88, "relative_quality"),
    ("latency_ms", 101.0, "latency"),
    ("cost", 0.41, "cost"),
])
def test_each_mandatory_gate_can_reject(field, value, failed):
    candidate = {"auc": 0.91, "latency_ms": 65.0, "cost": 0.28}
    assert evaluate_candidate(candidate, 0.88)["eligible"]
    candidate[field] = value
    result = evaluate_candidate(candidate, 0.88)
    assert not result["eligible"] and not result["checks"][failed]


def test_operational_boundaries_and_missing_evidence():
    result = evaluate_candidate({"auc": 0.9, "latency_ms": 100, "cost": 0.4},
                                0.8, min_improvement=0.0)
    assert result["eligible"]
    with pytest.raises(ValueError):
        evaluate_candidate({"auc": 0.9}, 0.8)
    with pytest.raises(ValueError):
        evaluate_candidate({"auc": 0.9, "latency_ms": float("nan"), "cost": 0.2}, 0.8)


def test_known_standardized_shift_and_strict_threshold():
    reference = np.array([[-1.0, -2.0], [1.0, 2.0]])
    current = reference + [0.5, 3.0]
    report = mean_shift(reference, current, threshold=0.5)
    np.testing.assert_allclose(report["scores"], [0.5, 1.5])
    assert report["drifted_features"] == [1]


def test_variance_only_change_is_a_documented_blind_spot():
    reference = np.array([[-1.0], [1.0]])
    assert mean_shift(reference, reference * 10)["drifted_features"] == []


@pytest.mark.parametrize("reference,current", [
    ([], [[1.0]]), ([[1.0]], [[2.0]]), ([[1.0], [1.0]], [[1.0]]),
    ([[-1.0], [1.0]], [[float("nan")]]),
    ([[-1.0], [1.0]], [[1.0, 2.0]]),
    ([[-1.0], [1.0]], []), ([[1e308], [-1e308]], [[0.0]]),
    ([[1j], [2j]], [[1.0]]),
])
def test_monitoring_invalid_inputs(reference, current):
    with pytest.raises(ValueError):
        mean_shift(reference, current)


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf"), True])
def test_monitoring_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        mean_shift([[-1.0], [1.0]], [[0.0]], threshold)


def test_fingerprint_includes_values_shapes_and_dtypes():
    X = np.arange(8, dtype=float).reshape(4, 2)
    assert fingerprint(X) == fingerprint(np.asfortranarray(X))
    assert fingerprint(X) != fingerprint(X.reshape(2, 4))
    assert fingerprint(X) != fingerprint(X.astype(np.float32))
    assert fingerprint(X) != fingerprint(X + 1)
    with pytest.raises(ValueError):
        fingerprint(np.array([object()]))


def test_splits_are_disjoint_complete_and_repeatable():
    X, y, splits = synthetic_splits(42)
    assert [len(splits[k]) for k in ("train", "validation", "test")] == [1200, 400, 400]
    all_ids = np.concatenate(list(splits.values()))
    assert len(np.unique(all_ids)) == len(y) == len(X)
    X2, y2, splits2 = synthetic_splits(42)
    assert fingerprint(X, y) == fingerprint(X2, y2)
    for name in splits:
        np.testing.assert_array_equal(splits[name], splits2[name])


@pytest.fixture(scope="module")
def lifecycle_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("day101")
    accepted = run_lifecycle(root / "accepted", minimum_auc=0.0)
    rejected = run_lifecycle(root / "rejected", minimum_auc=1.0)
    return root, accepted, rejected


@pytest.mark.integration
def test_registry_gate_and_exact_version_roundtrip(lifecycle_runs):
    from mlflow.tracking import MlflowClient

    _, accepted, rejected = lifecycle_runs
    assert accepted["gate"]["eligible"]
    assert accepted["registry"]["roundtrip_predictions_equal"]
    assert accepted["registry"]["pinned_uri"].endswith("/1")
    assert not rejected["gate"]["eligible"] and rejected["registry"] is None
    for report, count in ((accepted, 1), (rejected, 0)):
        client = MlflowClient(tracking_uri=report["tracking_uri"], registry_uri=report["tracking_uri"])
        assert len(client.search_registered_models()) == count
        if count:
            alias = client.get_model_version_by_alias(MODEL_NAME, "challenger")
            assert alias.version == report["registry"]["version"]
            assert alias.tags["review_status"] == "author_review_required"


@pytest.mark.integration
def test_only_validation_selects_and_only_winner_has_test_metric(lifecycle_runs):
    from mlflow.tracking import MlflowClient

    _, accepted, rejected = lifecycle_runs
    assert accepted["selected"] == rejected["selected"]
    assert accepted["gate"]["auc"] == rejected["gate"]["auc"]
    for report in (accepted, rejected):
        expected = max(report["candidates"], key=lambda row: row["validation_auc"])
        assert report["selected"] == expected["name"]
        client = MlflowClient(tracking_uri=report["tracking_uri"], registry_uri=report["tracking_uri"])
        for row in report["candidates"]:
            run = client.get_run(row["run_id"])
            assert ("test_auc" in run.data.metrics) == (row["name"] == expected["name"])
            assert any(key.startswith("model.") for key in run.data.params)


@pytest.mark.integration
def test_preprocessing_is_train_fitted_and_lineage_is_persisted(lifecycle_runs):
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    root, report, _ = lifecycle_runs
    X, _, splits = synthetic_splits(42)
    mlflow.set_tracking_uri(report["tracking_uri"])
    logistic = next(row for row in report["candidates"] if row["name"] == "logistic")
    loaded = mlflow.sklearn.load_model(logistic["model_uri"])
    scaler = loaded.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, X[splits["train"]].mean(axis=0))
    assert scaler.n_samples_seen_ == 1200
    assert report["monitoring"]["shifted"]["drifted_features"] == [0]
    persisted = json.loads((root / "accepted" / "report.json").read_text(encoding="utf-8"))
    assert persisted["lineage"] == report["lineage"]
    client = MlflowClient(tracking_uri=report["tracking_uri"], registry_uri=report["tracking_uri"])
    artifact = client.download_artifacts(logistic["run_id"], "lineage.json", str(root))
    assert json.loads(Path(artifact).read_text(encoding="utf-8")) == report["lineage"]


def test_invalid_configuration_and_existing_run_are_preserved(tmp_path):
    for kwargs in ({"minimum_auc": 1.01}, {"seed": -1}, {"seed": True}):
        with pytest.raises(ValueError):
            run_lifecycle(tmp_path / "must_not_exist", **kwargs)
    assert not (tmp_path / "must_not_exist").exists()
    marker = tmp_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_lifecycle(tmp_path)
    assert marker.read_text(encoding="utf-8") == "keep"
