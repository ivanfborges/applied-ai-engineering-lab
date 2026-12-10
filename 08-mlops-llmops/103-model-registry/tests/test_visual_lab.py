"""Measured-run invariants, local policy and deployment, and explorer controls."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

from from_scratch import IntegrityError, LocalRegistry
from registry_experiments import (
    compare_probabilities, dataset_fixture, integrity_demo, read_run, run_experiments, verify_payload,
)
from registry_lifecycle import (
    deployment_events, pareto_versions, promotion_policy, rag_releases, simulate_telemetry, validate_manifests,
)


@pytest.fixture(scope="module")
def measured_run(tmp_path_factory):
    return run_experiments(tmp_path_factory.mktemp("day103"), quick=True)


def test_training_snapshots_share_size_and_leave_evaluation_untouched():
    data = dataset_fixture(42, 900)
    combined = np.concatenate([data[key] for key in ("pool", "validation", "test")])
    np.testing.assert_array_equal(np.sort(combined), np.arange(900))
    assert len(data["A"]) == len(data["B"])
    assert set(data["A"]) | set(data["B"]) <= set(data["pool"])
    assert np.mean(data["y"][data["B"]]) < np.mean(data["y"][data["A"]])
    np.testing.assert_array_equal(dataset_fixture(42, 900)["validation"], data["validation"])


def test_policy_is_inclusive_and_uses_explicit_tie_break():
    rows = [
        {"version": 1, "f1": .8, "p95_ms": 4, "size_kib": 10},
        {"version": 2, "f1": .9, "p95_ms": 6, "size_kib": 10},
        {"version": 3, "f1": .8, "p95_ms": 4, "size_kib": 10},
        {"version": 4, "f1": .7, "p95_ms": 5, "size_kib": 20},
    ]
    assert pareto_versions(rows) == [1, 2, 3]
    assert promotion_policy(rows, .8, 4, 10) == {"eligible": [1, 3], "selected": 1}
    assert promotion_policy(rows, 1, 4, 10) == {"eligible": [], "selected": None}
    with pytest.raises(ValueError):
        promotion_policy(rows, .8, float("nan"), 10)


def test_recorded_rollback_target_survives_alias_and_traffic_divergence():
    states = deployment_events(baseline=2, candidate=7)
    assert states[5]["champion"] == 7
    assert states[5]["serving"] == [{"version": 2, "revision": "endpoint-v2-r7"}]
    assert set(states[7]["traffic_pct"].values()) == {25, 75}
    assert states[9]["champion"] == 7
    assert states[9]["serving"] == [states[9]["rollback_target"]]
    assert states[10]["champion"] == 2
    telemetry = simulate_telemetry(42, states)
    assert telemetry == simulate_telemetry(42, states)
    assert telemetry["alert_window"] == 12
    for window in telemetry["windows"]:
        assert sum(item["requests"] for item in window["by_version"]) == window["requests"]
    for window in telemetry["windows"][18:]:
        assert {item["version"] for item in window["by_version"]} == {2}
        assert not window["breach"]


def test_predictions_distinguish_labels_from_equivalent_probabilities():
    metrics = compare_probabilities([.2, .8], [.24, .6], [0, 1], [0, 1], atol=.19)
    assert metrics["max_abs"] == pytest.approx(.2)
    assert metrics["mean_abs"] == pytest.approx(.12)
    assert metrics["agreement"] == 1
    assert not metrics["allclose"]
    assert compare_probabilities([.5], [.5], [0], [1])["allclose"]
    with pytest.raises(ValueError, match="aligned"):
        compare_probabilities([.2], [.2, .3], [0], [0])


def test_hash_control_changes_a_copy_and_rejects_it():
    payload = b"baseline"
    result = integrity_demo(payload)
    assert result["expected"] == hashlib.sha256(payload).hexdigest()
    assert verify_payload(payload, result["expected"]) == result["expected"]
    assert result["changed_byte"] ^ result["original_byte"] == 1
    assert 0 < result["hamming_bits"] <= 256
    assert result["modified_rejected_before_load"]
    with pytest.raises(IntegrityError, match="digest"):
        verify_payload(b"changed", result["expected"])


def test_prompt_only_release_retains_retrieved_evidence_but_corpus_release_rebuilds():
    a, b, c = manifests = rag_releases()
    validate_manifests(manifests)
    assert a["evidence"] == b["evidence"] != c["evidence"]
    assert c["evidence"][0]["document"] == "damaged_returns"
    assert a["components"]["foundation_model"] == c["components"]["foundation_model"]
    invalid = deepcopy(manifests)
    invalid[2]["components"]["index"] = b["components"]["index"]
    with pytest.raises(ValueError, match="index version"):
        validate_manifests(invalid)


@pytest.mark.integration
def test_measured_run_reuses_verified_bytes_and_rejects_a_modified_file(measured_run, tmp_path):
    run, report, reused = measured_run
    assert not reused
    assert len(report["versions"]) == 7
    versions = report["versions"]
    assert len({row["run_id"] for row in versions}) == len(versions)
    assert set(row["dataset"] for row in versions) == {"A", "B"}
    expected = max(versions, key=lambda row: row["f1"])["version"]
    assert report["validation_winner"] == expected
    assert LocalRegistry(run / "registry.db").resolve("candidate") == expected
    assert report["reproducibility"][0]["allclose"]
    assert all(row["p95_ms"] >= row["median_ms"] >= 0 for row in versions)
    again, repeated, was_reused = run_experiments(run.parent, quick=True)
    assert again == run and repeated == report and was_reused
    clone = tmp_path / "corrupt-copy"
    shutil.copytree(run, clone)
    (clone / "models" / "v1.joblib").write_bytes(b"corrupted copy")
    with pytest.raises(IntegrityError, match="failed verification"):
        read_run(clone)


@pytest.mark.integration
def test_explorer_loads_the_verified_run_and_exercises_controls(measured_run, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app

    run, _, _ = measured_run
    monkeypatch.setattr(app, "RUN_ROOT", run.parent)
    dashboard = AppTest.from_string("from app import main\nmain()", default_timeout=25).run()
    assert not dashboard.exception
    assert len(dashboard.tabs) == 9
    assert dashboard.selectbox(key="model_version").value == 1
    dashboard.session_state["lab_tab"] = "Promotion policy"
    dashboard.run()
    dashboard.slider(key="minimum_f1").set_value(1.0).run()
    assert not dashboard.exception
    assert any("Eligible:** none" in item.value for item in dashboard.markdown)
    dashboard.session_state["lab_tab"] = "Artifact integrity"
    dashboard.run()
    dashboard.toggle(key="integrity_copy").set_value(True).run()
    assert any("rejected before deserialization" in item.value for item in dashboard.error)
    dashboard.session_state["lab_tab"] = "RAG release versioning"
    dashboard.run()
    dashboard.radio(key="rag_release").set_value("C").run()
    assert not dashboard.exception
    chart = json.loads(dashboard.get("plotly_chart")[0].proto.spec)
    assert "RAG release C" in chart["layout"]["title"]["text"]
