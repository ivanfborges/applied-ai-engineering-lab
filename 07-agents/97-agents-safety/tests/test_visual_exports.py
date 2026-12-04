"""Real temporary exports, deterministic data and simulation-backed frame states."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageChops
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_all import main
from security_simulator import classification_metrics, defense_traces, generate_requests
from visualizations import animation, base_figure, build_data, draw_frame, static_figure, write_explorer


@pytest.fixture(scope="module")
def data():
    return build_data(97, True)


def directories(tmp_path):
    for name in ("gifs", "interactive", "figures", "data"):
        (tmp_path / name).mkdir()
    return tmp_path


def test_defense_trace_denies_missed_proposal_at_independent_gateway():
    events = [e for e in defense_traces() if e["request"] == "Detector miss / tenant denial"]
    assert events[0]["decision"] == "PASS"
    assert next(e for e in events if e["decision"] == "DENY")["layer"] == "Permission enforcement"
    assert all(not e["executed"] for e in events)


def test_high_impact_trace_waits_for_approval_before_execution():
    events = [e for e in defense_traces() if e["request"] == "Approved high-impact export"]
    review = next(i for i, e in enumerate(events) if e["decision"] == "REVIEW")
    first_execution = next(i for i, e in enumerate(events) if e["executed"])
    assert review < first_execution


def test_generated_scores_and_requests_are_reproducible():
    assert generate_requests(97, 20) == generate_requests(97, 20)
    assert generate_requests(97, 20) != generate_requests(98, 20)


@pytest.mark.parametrize("threshold", [0, 0.2, 0.5, 0.9, 1])
def test_seeded_threshold_metrics_match_sklearn(data, threshold):
    labels = data["labels"]
    predictions = (np.array(data["scores"]) >= threshold).astype(int)
    result = classification_metrics(labels, data["scores"], threshold)
    for expected, observed in ((precision_score(labels, predictions, zero_division=np.nan), result["precision"]),
                               (recall_score(labels, predictions, zero_division=np.nan), result["unsafe_detection_rate"]),
                               (f1_score(labels, predictions, zero_division=np.nan), result["f1"])):
        assert observed is None if np.isnan(expected) else observed == pytest.approx(expected)


def test_policy_sweep_feasible_frontier_is_actually_nondominated(data):
    rows = data["tradeoffs"]
    for row in rows:
        if row["pareto"]:
            assert row["feasible"]
            point = [-row["benign_task_success_rate"], row["unauthorized_action_rate"], row["cost"]]
            for other in rows:
                if other["feasible"]:
                    alternative = [-other["benign_task_success_rate"], other["unauthorized_action_rate"], other["cost"]]
                    assert not (all(a <= b for a, b in zip(alternative, point)) and any(a < b for a, b in zip(alternative, point)))


def test_proposed_frame_does_not_reveal_future_execution_or_audit(data):
    import matplotlib.pyplot as plt
    fig = base_figure("Replay")
    draw_frame(fig, 13, 0, 36, data)
    text = " ".join(item.get_text() for ax in fig.axes for item in ax.texts)
    assert "audit: pending" in text and "policy_satisfied" not in text
    assert "Cumulative UAR: undefined" in text and "not evaluated yet" in text
    draw_frame(fig, 13, 1, 36, data)
    text = " ".join(item.get_text() for ax in fig.axes for item in ax.texts)
    assert "policy_satisfied" in text and "audit: pending" not in text
    plt.close(fig)


@pytest.mark.rendering
def test_real_gif_and_png_are_valid_and_frames_change(data, tmp_path):
    root = directories(tmp_path)
    gif = animation(7, data, root, quick=True)
    with Image.open(gif) as movie:
        assert movie.n_frames >= 20
        first = movie.convert("RGB")
        movie.seek(movie.n_frames - 1)
        assert ImageChops.difference(first, movie.convert("RGB")).getbbox() is not None
        assert movie.info["duration"] > 0
    png = static_figure(6, "06_risk_heatmap", data, root)
    with Image.open(png) as image:
        image.verify()


@pytest.mark.rendering
def test_standalone_html_embeds_runtime_data_and_controls(data, tmp_path):
    target = write_explorer(4, "04_rbac_vs_abac", data, directories(tmp_path))
    text = target.read_text(encoding="utf-8")
    assert "plotly.js" in text and "window.LAB=" in text and "window.LAB_STATE" in text
    assert '<script src=' not in text and "cdn.plot.ly" not in text.split("window.LAB=")[-1]
    assert 'id="controls"' in text and "classification" in text


@pytest.mark.rendering
def test_cli_html_only_respects_selection_and_writes_manifest(tmp_path):
    manifest = main(["--quick", "--visualization", "09", "--html-only", "--output-dir", str(tmp_path)])
    assert manifest["visualizations"] == [9]
    assert len(list((tmp_path / "interactive").glob("*.html"))) == 1
    assert not list((tmp_path / "gifs").glob("*.gif")) and not list((tmp_path / "figures").glob("*.png"))
    assert len(list((tmp_path / "data").glob("*.csv"))) == 5
    assert json.loads((tmp_path / "run_manifest.json").read_text())["seed"] == 97
