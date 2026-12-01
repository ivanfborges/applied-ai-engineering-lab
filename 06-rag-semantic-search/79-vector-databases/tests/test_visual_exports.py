"""Actual bounded raster/HTML exports and real measured CSV integration."""

from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
import pytest
from threadpoolctl import threadpool_limits

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import experiments
import visual_render as render
import visualizations
from visual_html import gallery


@pytest.mark.rendering
def test_real_metrics_gif_png_and_self_contained_html(tmp_path):
    with threadpool_limits(limits=1):
        render.metrics(tmp_path,79,512,4,True)
    with Image.open(tmp_path/"02_similarity_metrics.gif") as image:
        assert image.n_frames==24 and image.info["loop"]==0
        for i in (0,12,23):
            image.seek(i)
            assert image.info["duration"]==250
            assert np.asarray(image.convert("RGB")).std()>10
    with Image.open(tmp_path/"02_normalization_equivalence.png") as image:
        assert image.width>=800 and image.height>=400
    html=(tmp_path/"02_similarity_metrics_interactive.html").read_text(encoding="utf-8")
    assert '<script src=' not in html and 'plotly.js' in html.lower()
    assert 'MODE="metrics"' in html and 'window.labState' in html
    gallery(tmp_path)
    index=(tmp_path/"index.html").read_text(encoding="utf-8")
    assert '02_similarity_metrics.gif' in index and '02_normalization_equivalence.png' in index


@pytest.mark.integration
def test_real_benchmark_writes_measured_rows_metadata_and_matched_frontier(tmp_path):
    rows,metadata=experiments.benchmark(tmp_path,n=512,repeats=1)
    assert len(rows)==44
    assert metadata["threads"]==1 and metadata["query_count"]==24
    assert {r["distribution"] for r in rows}=={"gaussian","clustered"}
    assert {r["dimension"] for r in rows}=={16,32}
    assert all(r["serialized_bytes"]>0 and r["training_s"]>=0 and r["add_s"]>=0
               and r["p95_ms"]>=r["p50_ms"]>=0 for r in rows)
    assert all(r["recall"]==1 for r in rows if r["family"]=="Flat" or (r["family"]=="IVF" and r["nprobe"]==r["nlist"]))
    assert len((tmp_path/"08_benchmark_results.csv").read_text().splitlines())==45
    render.benchmark_plots(tmp_path,rows,metadata)
    assert (tmp_path/"08_faiss_recall_latency.html").is_file()


def test_cli_validation_and_html_only_storage(tmp_path):
    folder=visualizations.main(["--only","storage","--interactive","--output-dir",str(tmp_path)])
    assert (folder/"13_vector_storage_calculator.html").is_file()
    assert (folder/"visual_run.json").is_file()
    assert not list(folder.glob("*.gif"))
    for arguments in (["--fps","0"],["--dataset-size","2"],["--repetitions","0"],["--seed","-1"]):
        with pytest.raises(SystemExit):visualizations.main(arguments)


@pytest.mark.rendering
def test_three_filter_panels_and_moving_chunk_pipeline_exports(tmp_path):
    with threadpool_limits(limits=1):
        render.filtering(tmp_path,79,512,4,True)
        render.architecture(tmp_path,79,512,4,True)
    for name,frames in (("10_metadata_filtering.gif",16),("12_rag_retrieval_architecture.gif",45)):
        with Image.open(tmp_path/name) as image:
            assert image.n_frames==frames and image.width>=1275
            for index in (0,frames//2,frames-1):
                image.seek(index)
                assert np.asarray(image.convert("RGB")).std()>10
    record=json.loads((tmp_path/"12_pipeline_record.json").read_text())
    assert record["animation_trace"][-1]["records"]==record["context"]
    assert record["animation_trace"][6]["removed"]==["C0","C6"]
    assert record["tokens"]<=record["budget"]
