"""Real temporary exports; never touch selected previews or historical runs."""

from pathlib import Path
import sys

import pytest
from PIL import Image

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from visualizations import Config, create_visualizations


@pytest.mark.rendering
def test_real_gif_png_csv_and_offline_html(tmp_path):
    record = create_visualizations(Config(tmp_path, quick=True), ("cycles", "surfaces"))
    gif = tmp_path / "animations/cycle_detection.gif"
    with Image.open(gif) as image:
        assert image.n_frames == 7
        assert image.width >= 900 and image.info["loop"] == 0
    with Image.open(tmp_path / "figures/controller_comparison.png") as image:
        assert image.width == 1920 and image.height == 1120
    document = (tmp_path / "interactive/correction_regression_surface.html").read_text(encoding="utf-8")
    assert 'id="p0"' in document and "updateSurface" in document
    assert '<script src=' not in document
    assert (tmp_path / "experiments/controller_execution_logs.csv").is_file()
    assert record["synthetic"] and record["author_review_required"]
    with pytest.raises(ValueError, match="new or empty"):
        create_visualizations(Config(tmp_path, quick=True), ("cycles",))
