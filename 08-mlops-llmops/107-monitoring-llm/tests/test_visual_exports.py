"""Exercise the export entry point with small real local artifacts."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualizations import EXPERIMENTS, experiment_data, generate, write_telemetry


@pytest.mark.rendering
def test_real_pillow_animation_and_self_contained_html_generation(tmp_path):
    output = tmp_path / "run"
    manifest = generate(output, ["groundedness"], seed=19, quick=True, frames=9, fps=6)
    gif, html = (output / filename for filename in EXPERIMENTS["groundedness"][2])
    with Image.open(gif) as animation:
        assert animation.format == "GIF" and animation.n_frames >= 8
        animation.seek(animation.n_frames - 1)
        animation.load()
    markup = html.read_text(encoding="utf-8")
    assert 'id="lab-data"' in markup and "plotly.js v" in markup
    assert "groundednessPage" in markup and '<script src=' not in markup
    assert html.name in (output / "index.html").read_text(encoding="utf-8")
    assert json.loads((output / "lab_run.json").read_text(encoding="utf-8")) == manifest
    assert {asset["file"]: asset["sha256"] for asset in manifest["assets"]} == {
        path.name: sha256(path.read_bytes()).hexdigest() for path in (gif, html)
    }


def test_request_level_telemetry_contains_trace_joins_and_optional_review(tmp_path):
    path = tmp_path / "telemetry.csv"
    data = experiment_data("monitoring", 42, True)
    write_telemetry(path, data)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(map(len, data["bank"]["cohorts"]))
    assert len({row["trace_id"] for row in rows}) == len({row["request_id"] for row in rows}) == len(rows)
    assert {row["deployment"] for row in rows} == {"stable", "candidate"}
    assert {row["evaluator"] for row in rows} == {"v1", "v2"}
    assert any(row["review_ready_window"] == "" for row in rows)
    assert all(row["evaluator_flag"] == "" or int(row["review_ready_window"]) >= int(row["window"]) + 4 for row in rows)


def test_architecture_nodes_fit_inside_the_visible_axes():
    from visual_render import architecture, plt

    fig = plt.figure()
    try:
        architecture(fig, 1, {}, static=True)
        ax = fig.axes[0]
        left, right = ax.get_xlim()
        bottom, top = ax.get_ylim()
        for node in ax.patches:
            padding = node.get_boxstyle().pad
            assert left < node.get_x() - padding < node.get_x() + node.get_width() + padding < right
            assert bottom < node.get_y() - padding < node.get_y() + node.get_height() + padding < top
    finally:
        plt.close(fig)
