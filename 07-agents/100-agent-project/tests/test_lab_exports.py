"""Real temporary exports, span-driven frames and dashboard interactions."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_models import Config, build_experiments
from scenarios import SCENARIOS, run_scenario
from visualize import (
    ANIMATED, STATIC, animation_frame, cost_surface, export_gif, export_html,
    freshness_interactive, generate, reliability_surface, static_plot, waterfall_interactive,
)


@pytest.fixture(scope="module")
def lab():
    return build_experiments(Config(tasks=100))


@pytest.fixture(scope="module")
def trace():
    return run_scenario(SCENARIOS[1])


@pytest.mark.rendering
@pytest.mark.parametrize("name", STATIC)
def test_static_exports_really_render(tmp_path, lab, trace, name):
    figure = static_plot(name, lab, trace)
    try:
        path = tmp_path / f"{name}.png"
        figure.savefig(path, dpi=60)
        with Image.open(path) as image:
            assert image.size == (720, 420)
    finally:
        plt.close(figure)


@pytest.mark.rendering
@pytest.mark.parametrize("name", ANIMATED)
def test_gif_exports_contain_multiple_frames(tmp_path, lab, trace, name):
    path = tmp_path / f"{name}.gif"
    export_gif(path, name, lab, [trace], frames=3, dpi=60)
    with Image.open(path) as image:
        assert image.n_frames == 3
        assert image.info["duration"] == 400
        assert image.size == (720, 420)


@pytest.mark.rendering
@pytest.mark.parametrize("name", ["surface", "freshness", "cost", "waterfall"])
def test_standalone_html_exports(tmp_path, lab, trace, name):
    builders = {"surface": reliability_surface, "freshness": lambda: freshness_interactive(lab),
                "cost": lambda: cost_surface(lab), "waterfall": lambda: waterfall_interactive(trace)}
    path = tmp_path / f"{name}.html"
    export_html(path, builders[name]())
    source = path.read_text(encoding="utf-8")
    assert "plotly.js" in source and "Plotly.newPlot" in source
    assert '<script src="https://' not in source
    assert "author interpretation review required" in source


@pytest.mark.rendering
def test_generator_uses_unique_runs_and_manifest(tmp_path):
    first = generate(tmp_path, Config(tasks=50), selected="reliability_heatmap", gifs=False, dpi=60)
    second = generate(tmp_path, Config(tasks=50), selected="reliability_heatmap", gifs=False, dpi=60)
    assert first != second
    manifest = json.loads((first / "manifest.json").read_text())
    assert [record["path"] for record in manifest["artifacts"]] == ["reliability_heatmap.png"]
    assert (first / "execution_traces.json").exists()
    assert (first / ".gitignore").read_text() == "*\n"


def test_last_animation_frame_reaches_terminal_event(lab, trace):
    for name in ("agent_architecture", "agent_state_machine"):
        figure = animation_frame(name, lab, [trace], 1.0)
        try:
            assert any("DEGRADED" in text.get_text() for text in figure.texts)
        finally:
            plt.close(figure)


def test_freshness_slider_preserves_title_schema_and_export_space(lab, tmp_path):
    figure = freshness_interactive(lab)
    assert all("title.text" in step.args[1] for step in figure.layout.sliders[0].steps)
    export_html(tmp_path / "freshness.html", figure)
    assert figure.layout.margin.b == 190
    assert figure.layout.annotations[0].y == -.32


def test_dashboard_views_and_parameter_submission():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30).run()
    assert not app.exception
    select = lambda label: next(widget for widget in app.selectbox if widget.label == label)
    initial_trace = app.session_state["trace"]["trace_id"]
    next(widget for widget in app.slider if widget.label == "Execution event").set_value(1).run()
    assert app.session_state["trace"]["trace_id"] == initial_trace
    for view in ("Scenario explorer", "Reliability analysis", "Validation and safety", "Latency and cost", "Observability"):
        select("Lab view").select(view).run()
        assert not app.exception, view
    assert app.session_state["trace"]["trace_id"] == initial_trace
    select("Runtime scenario").select("Unauthorized proposal").run()
    assert app.session_state["trace"]["status"] == "rejected"
    assert app.session_state["trace"]["calls"] == 0
    select("Maximum tool-call budget").select(0)
    next(widget for widget in app.number_input if widget.label == "Monte Carlo tasks").set_value(100)
    next(widget for widget in app.button if widget.label == "Run simulation").click().run()
    assert not app.exception
    applied, _, _, _, focused = app.session_state["simulation"]
    assert applied["budget"] == 0 and applied["tasks"] == 100
    assert focused["correct_rate"] == 0 and focused["cost_per_success"] is None
