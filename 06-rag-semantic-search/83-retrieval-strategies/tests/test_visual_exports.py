"""Real bounded exports in temporary paths; no model or historical asset writes."""

from dataclasses import asdict
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from PIL import Image
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import lab_render as render
from lab_data import DEFAULT_FILTERS,make_corpus,make_queries
from lab_core import Settings


@pytest.mark.rendering
def test_real_png_gif_and_offline_gallery(tmp_path):
    fig,ax=plt.subplots();ax.plot([0,1],[0,1]);render.save(fig,tmp_path,'temporary.png')
    def draw(fig,t):
        ax=fig.add_subplot(111);ax.bar(['observed'],[t]);ax.set_ylim(0,1)
    render.animate(tmp_path,'temporary.gif',draw,quick=True)
    with Image.open(tmp_path/'temporary.png') as image:assert min(image.size)>200
    with Image.open(tmp_path/'temporary.gif') as image:
        assert image.n_frames>=10
        for frame in range(image.n_frames):image.seek(frame);image.load()
    data={'documents':make_corpus(),'queries':make_queries(),'defaults':asdict(Settings()),'filters':DEFAULT_FILTERS}
    render.write_gallery(data,tmp_path,'bm25')
    html=(tmp_path/'index.html').read_text(encoding='utf-8')
    assert 'Plotly' in html and 'const DATA=' in html and '<select id="module">' in html
    assert '<script src=' not in html
