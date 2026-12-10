"""Real tracked artifacts, registry/serving separation, temporary exports and UI controls."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_experiments import RegistryLab, train_experiments
from visualizations import generate


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    root = tmp_path_factory.mktemp("visual_tracking")
    return root, train_experiments(root / "tracking", quick=True)


@pytest.mark.integration
def test_actual_tracking_has_lineage_and_one_test_winner(tracked):
    from mlflow.tracking import MlflowClient
    root, report = tracked
    assert len(report["rows"]) == 6
    assert len({row["dataset_sha256"] for row in report["rows"]}) == 1
    assert len({row["run_id"] for row in report["rows"]}) == 6
    assert all(row["artifact_bytes"] > 0 and row["latency_ms"] > 0 for row in report["rows"])
    ids = report["configuration"]["split_ids"]
    assert len(set(ids["train"]) & set(ids["validation"])) == 0
    assert len(set(ids["test"]) & (set(ids["train"]) | set(ids["validation"]))) == 0
    client = MlflowClient(tracking_uri=report["tracking_uri"], registry_uri=report["tracking_uri"])
    for row in report["rows"]:
        metrics = client.get_run(row["run_id"]).data.metrics
        assert ("test_auc" in metrics) == (row["name"] == report["selected"])
        assert row["hypothetical_cost"] == pytest.approx(.02 + .04 * row["latency_ms"] + .002 * row["artifact_bytes"] / 2**20)
    with pytest.raises(FileExistsError):
        train_experiments(root / "tracking", quick=True)


@pytest.mark.integration
def test_real_registry_alias_does_not_mutate_loaded_model(tracked):
    _, report = tracked
    row = next(row for row in report["rows"] if row["name"] == report["selected"])
    lab = RegistryLab(report)
    first, second, third = (lab.register(row) for _ in range(3))
    lab.review(first)
    lab.deploy(first)
    loaded = lab.loaded
    lab.review(second)
    lab.alias(second, "champion")
    assert lab.serving == first and lab.loaded is loaded
    assert str(lab.client.get_model_version_by_alias(lab.name, "champion").version) == second
    lab.deploy(second)
    assert lab.serving == second and lab.loaded is not loaded
    lab.review(third, False)
    with pytest.raises(ValueError):
        lab.deploy(third)
    with pytest.raises(ValueError):
        lab.alias(third)
    lab.deploy(first)
    assert lab.serving == first
    assert str(lab.client.get_model_version_by_alias(lab.name, "champion").version) == second


@pytest.mark.rendering
def test_temporary_png_gif_and_offline_html_exports(tmp_path, tracked):
    root, _ = tracked
    output = generate(tmp_path / "exports", ("pipeline", "selection", "dependencies"), quick=True,
                      frames=8, dpi=60, tracking_report=root / "tracking" / "tracking.json")
    with Image.open(output / "ml_pipeline_execution.gif") as animation:
        assert animation.n_frames > 5 and animation.size[0] >= 600
    with Image.open(output / "pipeline_critical_path.png") as image:
        assert image.size[0] >= 600
    for name in ("model_selection_3d.html", "pipeline_gantt.html", "ai_system_dependencies.html"):
        text = (output / name).read_text(encoding="utf-8")
        assert "Plotly.newPlot" in text and '<html lang="en">' in text
        assert '<script src="https:' not in text
    assert "selectionResult" in (output / "model_selection_3d.html").read_text(encoding="utf-8")
    assert (output / "visual_report.json").stat().st_size > 0


@pytest.mark.integration
def test_dashboard_navigation_and_policy_controls(monkeypatch, tracked):
    import lab_experiments
    from streamlit.testing.v1 import AppTest
    _, report = tracked
    monkeypatch.setattr(lab_experiments, "latest_tracking", lambda: report)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=60).run()
    assert not app.exception
    sections = app.selectbox(key="navigation").options
    for section in sections:
        app.selectbox(key="navigation").set_value(section).run()
        assert not app.exception, (section, app.exception)
    app.selectbox(key="navigation").set_value("Quality Gates").run()
    app.slider(key="control_gate_auc").set_value(.7).run()
    assert app.metric[0].value == "Rejected"
    app.selectbox(key="navigation").set_value("Deployment Strategies").run()
    app.selectbox(key="control_strategy").set_value("Shadow").run()
    assert not app.exception
    app.selectbox(key="navigation").set_value("ML Pipeline Simulator").run()
    app.selectbox(key="control_failure").set_value("schema").run()
    app.slider(key="control_fail_attempts").set_value(2).run()
    assert not app.exception
    app.button(key="reset_controls").click().run()
    assert app.slider(key="control_fail_attempts").value == 1
