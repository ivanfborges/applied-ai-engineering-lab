"""Real bounded exports into temporary paths; never touches curated previews."""

import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import visualize_react as visual
import react_simulation as sim


@pytest.mark.rendering
def test_all_seven_real_export_groups(tmp_path):
    config = visual.Config(tmp_path, quick=True, cycles=6, trials=1000)
    visual.visualize_loop(config)
    visual.visualize_graph(config)
    visual.visualize_context(config)
    visual.visualize_reliability(config)
    visual.visualize_operations(config)
    runs, summary = visual.visualize_comparison(config)
    visual.visualize_trajectory(config)
    visual.dashboard(config, runs, summary)
    pngs = list(tmp_path.glob("*.png")); gifs = list(tmp_path.glob("*.gif")); htmls = list(tmp_path.glob("*.html"))
    assert len(pngs) == len(gifs) == 7 and len(htmls) == 6
    for path in pngs:
        with Image.open(path) as picture:
            picture.load()
            assert picture.width >= 2000 and picture.height >= 1200
            assert np.asarray(picture).std() > 10
    for path in gifs:
        with Image.open(path) as picture:
            assert picture.n_frames > 1
            picture.seek(picture.n_frames - 1); picture.load()
    for path in htmls:
        document = path.read_text(encoding="utf-8")
        assert '<html lang="en">' in document
        assert not re.search(r'<script[^>]+src\s*=', document, re.I)
        assert not re.search(r'<(?:link|img|iframe)[^>]+(?:src|href)="https?://', document, re.I)
    with (tmp_path / "06_experiment_results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(runs) == 18
    for row, run in zip(rows, runs):
        assert row["scenario"] == run["scenario"] and row["strategy"] == run["strategy"]
        assert int(row["tool_calls"]) == run["tool_calls"]
        assert float(row["cost_usd"]) == run["cost_usd"]


@pytest.mark.rendering
def test_independent_cli_skip_gif_and_manifest(tmp_path):
    command = [sys.executable, str(TOPIC / "visualize_react.py"), "--visualization", "7", "--skip-gif", "--output-dir", str(tmp_path)]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert (tmp_path / "07_agent_state_trajectory.html").exists()
    document = (tmp_path / "07_agent_state_trajectory.html").read_text(encoding="utf-8")
    assert "Plotly.animate('react-plot', null);" not in document
    assert not list(tmp_path.glob("*.gif"))
    record = json.loads(next(tmp_path.glob("run-*.json")).read_text(encoding="utf-8"))
    assert record["groups"] == [7] and record["author_review_required"]
    assert len(record["sources_sha256"]) == 3
