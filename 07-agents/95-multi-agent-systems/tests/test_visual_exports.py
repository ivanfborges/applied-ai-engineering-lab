"""Real temporary Matplotlib/Pillow/HTML exports and command-line contracts."""

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from multi_agent_simulation import supervisor_story
import multi_agent_html as web
import multi_agent_visuals as viz
from visualize_multi_agent_systems import Config, generate, movie, still


@pytest.mark.rendering
def test_real_transition_gif_and_plot(tmp_path):
    config = Config(tmp_path, quick=True)
    story = supervisor_story("recoverable")
    still(config, "comparison.png", lambda: viz.supervisor_frame(story, len(story)-1))
    movie(config, "transition.gif", lambda i: viz.supervisor_frame(story, i, 0.5), 3)
    with Image.open(tmp_path/"transition.gif") as image:
        assert image.n_frames == 3
        assert image.info["duration"] > 0
        image.seek(2)
        assert image.width >= 600
    with Image.open(tmp_path/"comparison.png") as image:
        assert image.width >= 900


@pytest.mark.rendering
def test_critic_quick_group_writes_real_manifest_and_offline_page(tmp_path):
    output = tmp_path/"new_run"
    result = generate(Config(output, quick=True), ("critic",))
    files = ("generator_critic.gif", "critic_confusion_matrix.png", "critic_accuracy_heatmap.png",
             "critic_coverage_heatmap.png", "critic_reliability_surface.html", "index.html", "run_manifest.json")
    assert all((output/name).stat().st_size > 100 for name in files)
    page = (output/"critic_reliability_surface.html").read_text(encoding="utf-8")
    assert '<script src=' not in page and 'cdn.plot.ly' not in page.split('<body>')[-1]
    assert 'id="alpha"' in page and 'UNDEFINED (zero acceptance)' in page
    assert result["tasks_per_quantitative_configuration"] == 100_000
    manifest = json.loads((output/"run_manifest.json").read_text())
    assert manifest["source_sha256"] and manifest["results"]["critic"]["coverage"] > 0
    with pytest.raises(ValueError, match="new or empty"):
        generate(Config(output, quick=True), ("critic",))


def test_cli_help_and_invalid_sample_count_are_explicit(tmp_path):
    command = [sys.executable, str(TOPIC/"visualize_multi_agent_systems.py")]
    result = subprocess.run(command+["--help"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0 and "--only" in result.stdout and "--trade-config" in result.stdout
    result = subprocess.run(command+["--only", "majority", "--tasks", "100"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "at least 100000" in result.stderr


def test_native_controls_and_zero_acceptance_are_preserved_in_exports(tmp_path):
    web.correlation_page(tmp_path/"correlation.html")
    page = (tmp_path/"correlation.html").read_text(encoding="utf-8")
    assert all(f'id="{name}"' in page for name in ("p", "n", "rho"))
    assert "surfacecolor:gain" in page and "heatmap" in page


@pytest.mark.parametrize("settings", [{"tasks": 0}, {"seed": -1}, {"tasks": True}])
def test_invalid_generator_config(tmp_path, settings):
    with pytest.raises(ValueError):
        Config(tmp_path, **settings)
