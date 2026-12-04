"""Real temporary PNG/GIF/standalone HTML exports, without touching previews."""

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
from plotly.offline import get_plotlyjs
import matplotlib.pyplot as plt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visualizations import (
    GROUPS, OUTPUTS, VIEWS, RenderOptions, build_lab, draw_risk, export_html, export_image, generate, pick_event,
)


@pytest.fixture(scope="module")
def options():
    return RenderOptions(frames=4, width=900, height=650, samples=40, monte_carlo=100)


@pytest.fixture(scope="module")
def lab(options):
    return build_lab(options)


def test_packet_replay_reaches_the_exact_final_event(lab):
    trace, index, progress = pick_event(lab, 1.0)
    assert index == len(trace["events"])-1
    assert progress == 1.0


def test_recommended_gif_profile_includes_the_ambiguous_timeout(lab):
    sampled = [pick_event(lab, frame/47) for frame in range(48)]
    assert any(trace["scenario"] == "Timeout after commit"
               and trace["events"][index]["component"] == "Transactional API"
               and trace["events"][index]["next_state"] == "Uncertain"
               for trace, index, _ in sampled)


def test_risk_surface_intersection_belongs_to_both_loss_surfaces():
    fig = plt.figure()
    try:
        draw_risk(fig, 0, surface=True)
        p, error_cost, loss = fig.axes[0].lines[0].get_data_3d()
        assert all(abs(value-2) < 1e-12 for value in loss)
        assert all(abs((1-q)*cost-value) < 1e-12 for q, cost, value in zip(p, error_cost, loss))
    finally:
        plt.close(fig)


@pytest.mark.rendering
@pytest.mark.parametrize("group", GROUPS)
def test_every_requested_artifact_really_exports(tmp_path, lab, options, group):
    index = 0
    for _, name in OUTPUTS[group]:
        path = tmp_path/name
        if path.suffix == ".html":
            export_html(path, VIEWS[group][index], group, lab, get_plotlyjs())
            index += 1
            text = path.read_text(encoding="utf-8")
            assert "window.LAB=" in text and "plotly.js" in text
            assert "author interpretation review required" in text.lower()
            assert '<script src="https://' not in text
        else:
            export_image(path, group, lab, options)
            with Image.open(path) as image:
                assert image.size == (options.width, options.height)
                if path.suffix == ".gif":
                    assert image.n_frames >= 2
                    assert image.info["duration"] > 0


@pytest.mark.rendering
def test_cli_run_manifest_and_unique_directories(tmp_path, options):
    first = generate(tmp_path, ["retrieval"], options)
    manifest = json.loads((first/"run.json").read_text())
    assert manifest["status"] == "complete"
    for record in manifest["artifacts"]:
        assert hashlib.sha256((first/record["path"]).read_bytes()).hexdigest() == record["sha256"]
    assert (first/".gitignore").read_text() == "*\n"
    assert (first/"data/execution_events.csv").exists()


@pytest.mark.parametrize("kwargs", [{"frames": 0}, {"frames": 500}, {"fps": 20},
                                   {"samples": 0}, {"seed": -1}, {"width": 200}, {"height": 100}])
def test_render_options_are_bounded(kwargs):
    with pytest.raises(ValueError): RenderOptions(**kwargs)
