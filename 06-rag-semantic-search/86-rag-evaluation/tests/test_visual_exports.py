"""Real temporary raster, animation and standalone HTML exports."""

from pathlib import Path
import sys

from PIL import Image
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
from visual_core import build_data
from visual_render import generate


@pytest.mark.rendering
def test_real_quick_exports(tmp_path):
    artifacts=generate(tmp_path,build_data(),['precision','relevance','evaluator'],quick=True)
    assert len(artifacts)==10
    for name in artifacts:
        path=tmp_path/name
        assert path.is_file() and path.stat().st_size>100
        if path.suffix in ('.gif','.png'):
            with Image.open(path) as image:
                assert image.width>=1000 and image.height>=500
                if path.suffix=='.gif':
                    assert image.n_frames==3
                    assert image.info['loop']==0
        elif path.suffix=='.html' and name!='index.html':
            content=path.read_text(encoding='utf-8')
            assert 'Plotly' in content and 'LAB_DATA=' in content
            assert '<script src=' not in content
            assert 'author review' in content
