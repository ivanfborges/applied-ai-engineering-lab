"""Real temporary GIF/SVG/HTML/CSV exports and data provenance contracts."""

import csv
import json
from pathlib import Path
import re
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab_models as m
import lab_rendering as r
import visualization_lab as lab


@pytest.mark.rendering
def test_real_trace_exports_share_model_outputs(tmp_path):
    r.setup()
    lab.execution(tmp_path)
    with (tmp_path / '08_execution_results.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = m.comparison_records()
    assert len(rows) == len(expected) == 15
    for row, episode in zip(rows, expected):
        assert int(row['cost']) == episode['cost']
        assert json.loads(row['trace_json']) == episode['trace']
        assert row['supported'] == str(episode['supported'])
    html = (tmp_path / '08_execution_dashboard.html').read_text(encoding='utf-8')
    payload = json.loads(re.search(r'const DATA=(.*?);\nconst el=', html, re.S).group(1))
    assert payload['C'][2] == expected[8]
    assert '<script src=' not in html
    with Image.open(tmp_path / '08_execution_comparison.gif') as image:
        assert image.n_frames >= 15
        assert image.width >= 800
        image.seek(image.n_frames - 1)
        image.convert('RGB').getbbox()
    with Image.open(tmp_path / '08_cost_comparison.png') as image:
        assert image.format == 'PNG' and image.width >= 800


@pytest.mark.rendering
def test_headless_svg_and_gif_helpers(tmp_path):
    def draw(fig, index=0):
        ax = fig.subplots()
        ax.plot([0, 1], [0, index+1])
        ax.set(title='Computed temporary export', xlabel='Step', ylabel='Value')
    r.figure(tmp_path / 'check.svg', draw, (4, 3))
    r.animation(tmp_path / 'check.gif', 2, draw, (4, 3))
    assert '<svg' in (tmp_path / 'check.svg').read_text(encoding='utf-8')
    with Image.open(tmp_path / 'check.gif') as image:
        assert image.n_frames == 2
