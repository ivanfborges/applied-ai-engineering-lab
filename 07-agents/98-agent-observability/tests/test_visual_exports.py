"""Real exports in temporary directories; no tracked preview is regenerated."""

import json
import hashlib
from pathlib import Path
import sys

import pandas as pd
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import AgentConfig, demonstration_traces, scenarios, simulate
from lab_analysis import (configuration_landscape, execution_variants, population,
                          reliability_monte_carlo, retry_monte_carlo, sampling_comparison)
from visualizations import (RenderOptions, export_cost, export_dashboard, export_graph,
                            export_latency, export_parallel, export_pareto, export_retries,
                            export_sampling, export_semantic, export_tokens, export_trace)
from run_lab import refresh_html


@pytest.mark.rendering
@pytest.mark.parametrize("group", ["trace", "graph", "parallel", "tokens", "latency", "retries", "cost", "pareto", "sampling", "semantic", "dashboard"])
def test_all_groups_really_export_valid_files(tmp_path, group):
    options = RenderOptions(frames=6, fps=8, width=800, height=500)
    traces = demonstration_traces()
    tasks = scenarios(60)
    frame = population(AgentConfig(), tasks)
    if group == "trace": export_trace(tmp_path, traces, options)
    elif group == "graph": export_graph(tmp_path, traces[1], options)
    elif group == "parallel": export_parallel(tmp_path, execution_variants(), options)
    elif group == "tokens": export_tokens(tmp_path, options)
    elif group == "latency": export_latency(tmp_path, {"balanced": frame}, options)
    elif group == "retries": export_retries(tmp_path, retry_monte_carlo(98, 500), reliability_monte_carlo(99, 500), options)
    elif group == "cost": export_cost(tmp_path, traces, frame, options)
    elif group == "pareto": export_pareto(tmp_path, configuration_landscape(128, 8, 20), options)
    elif group == "sampling":
        comparison, retained = sampling_comparison(frame)
        export_sampling(tmp_path, frame, comparison, retained, options)
    elif group == "semantic": export_semantic(tmp_path, frame, traces, options)
    elif group == "dashboard": export_dashboard(tmp_path, {"balanced": frame}, {"balanced": [simulate(AgentConfig(), tasks[0])]})
    files = list(tmp_path.iterdir())
    assert files and any(p.suffix == ".html" for p in files)
    for path in files:
        if path.suffix in {".png", ".gif"}:
            with Image.open(path) as image:
                assert image.width == options.width and image.height == options.height
                if path.suffix == ".gif":
                    assert image.n_frames >= 2 and image.info["duration"] > 0
        else:
            text = path.read_text(encoding="utf-8")
            assert "plotly.js" in text and "window.LAB=" in text
            assert '<script src="https://' not in text
            assert "author interpretation review required" in text


def test_render_options_reject_unbounded_or_unreadable_sizes():
    with pytest.raises(ValueError): RenderOptions(frames=0)
    with pytest.raises(ValueError): RenderOptions(fps=100)
    with pytest.raises(ValueError): RenderOptions(width=100)


def test_report_refresh_preserves_source_and_validates_hashes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    export_tokens(source, RenderOptions(frames=6, width=800, height=500, gifs=False))
    files = sorted(source.iterdir())
    manifest = {"status": "complete", "artifacts": [
        {"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
    (source / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    refreshed = refresh_html(source, tmp_path / "refreshed")
    assert (refreshed / "token_consumption_comparison.png").read_bytes() == (source / "token_consumption_comparison.png").read_bytes()
    assert json.loads((source / "run.json").read_text()) == manifest
    assert json.loads((refreshed / "run.json").read_text())["refresh_scope"].startswith("HTML only")
    (source / "token_growth_surface.html").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        refresh_html(source, tmp_path / "refreshed")
