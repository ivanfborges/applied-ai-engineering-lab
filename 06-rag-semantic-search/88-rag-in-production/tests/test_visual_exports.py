"""Small real Pillow/HTML exports in temporary directories, not tracked previews."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import visual_rendering as render
import visual_experiments as experiments


@pytest.mark.rendering
def test_real_pillow_frames_and_offline_semantic_geometry(tmp_path):
    def draw(ax,i):
        ax.clear();ax.plot([0,1],[0,i]);ax.set_ylim(-1,3)
    render.animate(tmp_path/"test.gif",draw,3,size=(5,3))
    with Image.open(tmp_path/"test.gif") as image:
        assert image.n_frames==3 and image.width==500
    pairs=experiments.semantic_pairs(42,20)
    render.semantic_plots({"pairs":pairs,"thresholds":experiments.threshold_table(pairs)},tmp_path,no_gif=True)
    page=(tmp_path/"03_semantic_cache_3d.html").read_text(encoding="utf-8")
    assert '<script src="https://' not in page
    assert '"method":"restyle"' in page and 'spherical cap' in page
    with Image.open(tmp_path/"03_semantic_cache_precision_recall.png") as image:assert image.width>1000


@pytest.mark.rendering
def test_dependency_waterfall_and_lifecycle_actual_trace_export(tmp_path):
    render.parallel_plots(tmp_path,no_gif=True)
    page=(tmp_path/"05_pipeline_waterfall.html").read_text(encoding="utf-8")
    # Plotly escapes slashes in its inline JSON; the browser decodes the label.
    assert 'parallel / contention' in page.replace('\\u002f','/') and 'Dependency-respecting' in page
    assert '<script src="https://' not in page
    scenario=experiments.lifecycle_examples()
    assert len(scenario.traces)==5 and scenario.frame.loc[1,"cache_hit"]
    render.monitoring_plots({"simulations":{"ingestion lag":scenario}},tmp_path,no_gif=True)
    page=(tmp_path/"11_production_monitoring_dashboard.html").read_text(encoding="utf-8")
    arguments=page[page.rindex('Plotly.newPlot('):].split(',',1)[1].lstrip()
    data,end=json.JSONDecoder().raw_decode(arguments)
    layout,_=json.JSONDecoder().raw_decode(arguments[end:].lstrip().removeprefix(',').lstrip())
    selected=layout["updatemenus"][0]
    label=selected["buttons"][selected["active"]]["label"]
    assert all(label.removeprefix('Window ') in trace['name'] for trace in data if trace.get('visible') is True)
