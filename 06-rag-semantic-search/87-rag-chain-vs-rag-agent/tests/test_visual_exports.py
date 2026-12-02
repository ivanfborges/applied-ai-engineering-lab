"""Small real exports to temporary folders; never overwrite learning runs."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pytest
from PIL import Image

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import visual_rendering as render
from lab_evaluation import CASES
from simulation import Backend, Config, corpus, run


@pytest.mark.rendering
def test_real_pillow_animation_and_offline_model_controls(tmp_path):
    fig, ax = plt.subplots(figsize=(5, 3))
    def draw(frame):
        ax.clear()
        ax.plot([0, 1], [0, frame])
        ax.set_ylim(-1, 3)
    target = tmp_path/"smoke.gif"
    render.gif(fig, draw, 3, target)
    with Image.open(target) as image:
        assert image.n_frames == 3 and image.width >= 500
    render.model_html("latency_budget_simulator", tmp_path, {})
    page = (tmp_path/"latency_budget_simulator.html").read_text(encoding="utf-8")
    assert "Requested retrieval calls" in page and "Plotly.react" in page
    assert '<script src="https://' not in page
    assert "__DATA__" not in page and "__CONTROLS__" not in page


@pytest.mark.rendering
def test_trajectory_uses_discrete_steps_and_preserves_original_space_scores(tmp_path):
    backend = Backend(corpus())
    case = next(case for case in CASES if case["id"] == "multihop")
    result = run(case["question"], backend, Config())
    before = backend.scores(case["question"]).copy()
    target = tmp_path/"trajectory.html"
    render.trajectory_3d(case, backend, result, target, 42)
    page = target.read_text(encoding="utf-8")
    assert '"method":"restyle"' in page and '"label":"3"' in page
    assert '"method":"animate"' not in page
    assert (backend.scores(case["question"]) == before).all()
