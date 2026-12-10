"""Version integrity, alias transactions and real MLflow lineage."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from from_scratch import AliasConflict, IntegrityError, LocalRegistry


def test_versions_and_history_survive_reopening(tmp_path):
    database = tmp_path / "registry.db"
    registry = LocalRegistry(database)
    metadata = {"recipe": {"seed": 42}}
    first = registry.register(b"first", metadata)
    metadata["recipe"]["seed"] = 0
    second = registry.register(b"second", metadata)
    assert (first, second) == (1, 2)
    registry.set_alias("champion", first, expected_version=None)
    registry.set_alias("champion", second, expected_version=first)
    registry.set_alias("champion", first, expected_version=second)
    registry.set_alias("champion", first, expected_version=first)

    reopened = LocalRegistry(database)
    assert reopened.resolve("champion") == first
    assert reopened.history("champion") == [(None, first), (first, second), (second, first)]
    assert reopened.load(first) == (b"first", {"recipe": {"seed": 42}})
    assert reopened.load(second) == (b"second", {"recipe": {"seed": 0}})


def test_corrupt_artifact_cannot_be_loaded_or_promoted(tmp_path):
    database = tmp_path / "registry.db"
    registry = LocalRegistry(database)
    first = registry.register(b"first", {})
    second = registry.register(b"second", {})
    registry.set_alias("champion", first, expected_version=None)
    connection = sqlite3.connect(database)
    try:
        with connection:
            connection.execute("UPDATE versions SET artifact = ? WHERE version = ?", (b"changed", second))
    finally:
        connection.close()

    with pytest.raises(IntegrityError, match=f"version {second}"):
        registry.load(second)
    with pytest.raises(IntegrityError):
        registry.set_alias("champion", second, expected_version=first)
    assert registry.resolve("champion") == first
    assert registry.history("champion") == [(None, first)]


def test_competing_alias_changes_use_one_expected_version(tmp_path):
    registry = LocalRegistry(tmp_path / "registry.db")
    first, second, third = (registry.register(payload, {}) for payload in (b"a", b"b", b"c"))
    registry.set_alias("champion", first, expected_version=None)
    ready = Barrier(2, timeout=5)

    def change(version):
        ready.wait()
        try:
            registry.set_alias("champion", version, expected_version=first)
        except AliasConflict:
            return None
        return version

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(change, (second, third)))
    assert results.count(None) == 1
    winner = next(result for result in results if result is not None)
    assert registry.resolve("champion") == winner
    assert registry.history("champion") == [(None, first), (first, winner)]


def test_invalid_inputs_do_not_mutate_registry(tmp_path):
    registry = LocalRegistry(tmp_path / "registry.db")
    with pytest.raises(ValueError, match="nonempty bytes"):
        registry.register(b"", {})
    with pytest.raises(ValueError, match="JSON object"):
        registry.register(b"x", [])
    with pytest.raises(ValueError):
        registry.register(b"x", {"f1": float("nan")})
    assert registry.register(b"x", {}) == 1
    with pytest.raises(ValueError, match="positive SQLite integer"):
        registry.load(True)
    with pytest.raises(ValueError, match="alias must start"):
        registry.set_alias("../candidate", 1, expected_version=None)
    with pytest.raises(KeyError, match="unknown version"):
        registry.set_alias("candidate", 2, expected_version=None)
    with pytest.raises(KeyError, match="unknown alias"):
        registry.resolve("candidate")
    assert registry.history("candidate") == []


@pytest.mark.integration
def test_mlflow_cli_preserves_lineage_and_separates_holdout(tmp_path):
    from mlflow.tracking import MlflowClient

    output = tmp_path / "registry with spaces"
    result = subprocess.run(
        [sys.executable, str(TOPIC / "example.py"), "--output-dir", str(output)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    tracking_uri = "sqlite:///" + (output / "mlflow.db").as_posix()
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    model_name = "day103_synthetic_classifier"
    registered = client.search_model_versions(f"name = '{model_name}'")
    assert {str(row.version) for row in registered} == {"1", "2"}
    selected = max(report["candidates"], key=lambda row: row["validation"]["f1"])
    assert len(report["candidates"]) == 2
    assert len({row["run_id"] for row in report["candidates"]}) == 2
    assert report["selected"] == selected["name"]
    assert report["pinned_uri"] == f"models:/{model_name}/{selected['version']}"
    assert str(client.get_model_version_by_alias(model_name, "candidate").version) == selected["version"]
    for key in ("retraining_max_abs_error", "recovery_max_abs_error"):
        assert report["prediction_check"][key] <= report["prediction_check"]["atol"]

    lineage = report["lineage"]
    dataset = lineage["dataset"]
    snapshot_run_id = dataset["uri"].split("/")[1]
    snapshot = Path(client.download_artifacts(snapshot_run_id, "dataset.npz"))
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == dataset["sha256"]
    with np.load(snapshot, allow_pickle=False) as arrays:
        splits = [arrays[key] for key in ("train", "validation", "test")]
        assert [len(split) for split in splits] == [1200, 400, 400]
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(len(arrays["y"])))
    for filename, digest in lineage["code"]["file_sha256"].items():
        archived = Path(client.download_artifacts(snapshot_run_id, f"source/{filename}"))
        assert hashlib.sha256(archived.read_bytes()).hexdigest() == digest

    for candidate in report["candidates"]:
        run_id = candidate["run_id"]
        row = client.get_model_version(model_name, candidate["version"])
        metrics = client.get_run(run_id).data.metrics
        params = client.get_run(run_id).data.params
        assert row.run_id == run_id
        assert row.tags["dataset_sha256"] == dataset["sha256"]
        assert row.tags["artifact_sha256"] == candidate["artifact_sha256"]
        assert params["max_depth"] == str(candidate["parameters"]["max_depth"])
        assert params["n_estimators"] == str(candidate["parameters"]["n_estimators"])
        artifact = Path(client.download_artifacts(run_id, "lineage.json"))
        assert json.loads(artifact.read_text(encoding="utf-8")) == lineage
        expected = {f"validation_{key}": value for key, value in candidate["validation"].items()}
        if candidate == selected:
            expected.update({f"holdout_{key}": value for key, value in report["holdout"].items()})
        assert metrics == expected
