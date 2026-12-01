"""Real local exports go to temporary directories, never public previews."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
from lab_core import benchmark, prepare_data
from lab_render import generate
from visualization_lab import arguments


@pytest.mark.rendering
def test_real_png_gif_html_and_csv_exports(tmp_path):
    data,_=prepare_data()
    data['benchmark']=benchmark(data,None,3,1)
    config={'seed':84,'candidates':5,'top_k':3,'lambda_mult':.5,'budget':60,'fps':4,'repeats':1,'device':'cpu'}
    artifacts=generate(data,config,tmp_path,[1,5,8,9,11])
    assert len(artifacts)>10
    for path in artifacts:
        assert path.is_file() and path.stat().st_size>0
        if path.suffix=='.png':
            with Image.open(path) as image:assert image.width>=800 and image.height>=400
        elif path.suffix=='.gif':
            with Image.open(path) as image:
                # Pillow merges identical pause frames while preserving duration.
                assert image.n_frames>=3
                duration=0
                for frame in range(image.n_frames):
                    image.seek(frame)
                    duration+=image.info['duration']
                assert duration==4500
        elif path.suffix=='.html':
            text=path.read_text(encoding='utf-8')
            assert 'plotly.js' in text and 'const DATA=' in text
            assert '<script src=' not in text
            assert 'id="lambda"' in text and 'id="query"' in text
    table=pd.read_csv(tmp_path/'metrics'/'11_benchmark_results.csv')
    assert (tmp_path/'static'/'01_similarity_vs_relevance.png').read_bytes()!=(tmp_path/'static'/'01_score_disagreement.png').read_bytes()
    assert np.isfinite(table['total_ms']).all() and (table['total_ms']>=0).all()
    assert set(table['reranker_work'])=={'synthetic score-array lookup; no neural inference'}


@pytest.mark.parametrize('argv',[
    ['--all','--top-k','20','--candidates','3'],['--all','--lambda','nan'],
    ['--all','--fps','0'],['--all','--budget','-1'],['--all','--dense'],
    ['--all','--repeats','0'],['--all','--candidates','61'],
])
def test_cli_invalid_configuration(argv):
    with pytest.raises(SystemExit):arguments(argv)
