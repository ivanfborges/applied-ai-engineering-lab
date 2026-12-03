"""Small real exports to temporary folders; never regenerate public previews."""

from pathlib import Path
import sys

from PIL import Image
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hitl_html as web
import hitl_rendering as viz
from hitl_simulation import population, sweep
from visualize import Config, generate, movie, still


@pytest.mark.rendering
def test_real_gif_png_and_bundled_html(tmp_path):
    data = population(40, 42)
    config = Config(tmp_path, n_actions=40, fps=4, quick=True)
    movie(config, "risk.gif", lambda i: viz.risk(data, i*100), 2)
    still(config, "coverage.png", lambda: viz.coverage(sweep(data), 1))
    web.model_page(tmp_path / "dashboard.html", data)
    with Image.open(tmp_path / "risk.gif") as image:
        assert image.n_frames == 2
        for i in range(image.n_frames):
            image.seek(i)
            image.convert("RGB").load()
    with Image.open(tmp_path / "coverage.png") as image:
        assert image.width >= 1000
        image.verify()
    text = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert '<script src=' not in text and "Plotly.react" in text
    assert 'id="bias"' in text and 'id="t1"' in text


@pytest.mark.rendering
def test_cli_group_export_and_history_guard(tmp_path):
    output = tmp_path / "new"
    config = Config(output, n_actions=20, quick=True)
    result = generate(config, ("dashboard",))
    assert (output / "run_manifest.json").is_file()
    assert result["population"]["n"] == 20
    with pytest.raises(ValueError, match="new or empty"):
        generate(config, ("dashboard",))


@pytest.mark.parametrize("kwargs", [dict(seed=-1), dict(n_actions=0), dict(fps=1), dict(n_actions=200001)])
def test_invalid_generator_config(tmp_path, kwargs):
    with pytest.raises(ValueError):
        Config(tmp_path, **kwargs)
