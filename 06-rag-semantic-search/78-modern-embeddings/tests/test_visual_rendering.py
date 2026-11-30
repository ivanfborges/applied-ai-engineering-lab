"""Bounded real exports in temporary directories, not tracked preview overwrites."""

from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
from visualizations import Settings, main
from visual_html import geometry_html
from visual_render import geometry_gif


@pytest.mark.rendering
def test_real_gif_and_standalone_html(tmp_path):
    geometry_html(tmp_path)
    geometry_gif(tmp_path,Settings(frames=9,dpi=60,fps=4))
    page=(tmp_path/"01_cosine_similarity_interactive.html").read_text(encoding="utf-8")
    assert 'id="angle"' in page and 'id="magnitude"' in page
    assert "plotly.js" in page and '<script src=' not in page
    with Image.open(tmp_path/"01_cosine_similarity_geometry.gif") as image:
        assert image.n_frames>=9
        assert image.width>=600 and image.height>=360
        assert image.info["loop"]==0
        image.seek(image.n_frames-1)
        assert image.info["duration"]==900


def test_cli_list_and_invalid_parameters():
    result=subprocess.run([sys.executable,str(TOPIC/"visualizations.py"),"--list"],capture_output=True,text=True,check=True)
    assert len(result.stdout.strip().splitlines())==15
    with pytest.raises(SystemExit):main(["--demo","geometry","--frames","0"])


def test_history_directory_cannot_be_overwritten(tmp_path):
    with pytest.raises(SystemExit):main(["--demo","geometry","--output-dir",str(tmp_path)])
