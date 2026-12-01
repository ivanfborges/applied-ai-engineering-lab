"""Real temporary exports; numerical tests live in test_visual_core.py."""

import json
from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visualize_chunking import VisualLab


@pytest.mark.rendering
def test_real_gif_png_html_and_csv_exports(tmp_path):
    suite=VisualLab(tmp_path/"run",quick=True)
    suite.sliding_window()
    suite.semantic_boundaries()
    suite.embedding_space()
    suite.heatmaps()
    suite.tradeoffs()
    suite.finish()
    for gif in (tmp_path/"run/animations").glob("*.gif"):
        with Image.open(gif) as image:
            assert image.n_frames>2
            assert image.width>=1200
            assert sum(image.seek(i) or image.info.get("duration",0) for i in range(image.n_frames))>=15000
    with Image.open(tmp_path/"run/figures/10_chunking_heatmaps.png") as image:
        assert image.width>1500
    for path in (tmp_path/"run/interactive").glob("*.html"):
        text=path.read_text(encoding="utf-8")
        assert "plotly" in text.lower()
        assert '<script src="https://' not in text
        assert "'\n'" not in text
    assert (tmp_path/"run/results/chunking_experiments.csv").is_file()
    record=json.loads((tmp_path/"run/results/run_record.json").read_text())
    assert record["artifacts"] and record["corpus_sha256"]
    with pytest.raises(ValueError,match="empty"):
        VisualLab(tmp_path/"run",quick=True)
