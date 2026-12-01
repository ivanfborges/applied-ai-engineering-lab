"""Real temporary exports; never overwrite historical runs or preview candidates."""

from pathlib import Path
import sys
import json
from html.parser import HTMLParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
import pytest

import rag_visual_core as core
import rag_architecture_visualizations as visual


@pytest.mark.rendering
def test_real_gif_png_and_self_contained_html(tmp_path):
    index = core.Index()
    visual.export_chunking(tmp_path, quick=True)
    visual.embedding_html(tmp_path, index)
    image = Image.open(tmp_path / "03_chunking_animation.gif")
    assert image.n_frames > 1 and image.size == (1440, 900)
    duration = 0
    for i in range(image.n_frames):
        image.seek(i)
        duration += image.info["duration"]
    assert 8000 <= duration <= 20000
    assert Image.open(tmp_path / "03_chunking_comparison.png").width > 1000
    content = (tmp_path / "04_embedding_space_3d.html").read_text(encoding="utf-8")
    class AssetParser(HTMLParser):
        external = []

        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if tag in ("script", "link", "img", "iframe") and name in ("src", "href") and value.startswith(("http:", "https:", "//")):
                    self.external.append(value)

    parser = AssetParser()
    parser.feed(content)
    assert not parser.external and "queryVector(ds)" in content
    assert "PCA can distort" in content


@pytest.mark.integration
def test_actual_csv_grid_metrics_and_readback(tmp_path):
    data, detail = core.experiment_grid(quick=True)
    assert len(data) == 36 and len(detail) == 36 * 12
    path = tmp_path / "measurements.csv"
    data.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    pd.testing.assert_frame_equal(data, loaded, check_dtype=False, rtol=1e-12)
    assert (data.overlap < data["size"]).all()
    assert (detail.loc[detail.query_id.isin(["Q11", "Q12"]), ["precision", "recall", "rr", "hit"]].isna()).all().all()
    for row in data.to_dict("records"):
        group = detail[(detail["size"] == row["size"]) & (detail.overlap == row["overlap"]) & (detail.k == row["k"]) & (detail.strategy == row["strategy"])]
        assert row["coverage_after"] == pytest.approx(group.coverage_after.mean())


def test_refuse_existing_run_directory(tmp_path):
    (tmp_path / "historical.txt").write_text("keep")
    with pytest.raises(ValueError, match="empty"):
        visual.run(tmp_path, "chunking", quick=True)
    assert (tmp_path / "historical.txt").read_text() == "keep"
