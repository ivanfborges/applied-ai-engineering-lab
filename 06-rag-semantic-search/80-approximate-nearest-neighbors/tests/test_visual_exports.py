"""Real temporary GIF/PNG/HTML export smoke; no curated asset is overwritten."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from PIL import Image
import pytest
from threadpoolctl import threadpool_limits


TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
for name in ("from_scratch", "example", "ann_visual_core", "ann_benchmark", "ann_visuals", "visualize_ann"):
    spec = importlib.util.spec_from_file_location(name, TOPIC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
app = sys.modules["visualize_ann"]


@pytest.mark.rendering
def test_smoke_exports_real_animation_offline_html_and_manifest(tmp_path):
    with threadpool_limits(limits=1):
        folder = app.main(["--smoke", "--output-dir", str(tmp_path)])
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["quick"] is True
    with Image.open(folder / "01_vector_normalization.gif") as image:
        assert image.n_frames >= 10
        assert image.width > 900
    with Image.open(folder / "07_pq_reconstruction_heatmap.png") as image:
        assert image.width > 1200
    document = (folder / "01_embedding_geometry_3d.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in document and 'Query ' in document
    assert '<script src=' not in document
    assert '<script src="https://' not in document
    assert (folder / "index.html").is_file()
    for entry in manifest["outputs"]:
        assert hashlib.sha256((folder / entry["name"]).read_bytes()).hexdigest() == entry["sha256"]


def test_parser_distinguishes_build_and_query_parameters():
    parsed = app.parser().parse_args(["--section", "benchmark", "--n", "20000", "--dimension", "64",
                                     "--hnsw-m", "8,16", "--ef-search", "16,64", "--pq-bits", "4,8"])
    assert parsed.hnsw_m == (8, 16)
    assert parsed.ef_search == (16, 64)
    assert parsed.pq_bits == (4, 8)
    with pytest.raises(SystemExit):
        app.parser().parse_args(["--pq-m", "0"])


@pytest.mark.rendering
def test_benchmark_replot_uses_saved_measurements_and_rejects_changed_csv(tmp_path):
    source = tmp_path / "measured"
    with threadpool_limits(limits=1):
        table, metadata = sys.modules["ann_benchmark"].run_benchmark(
            source, n=640, dimension=8, queries=8, k=5, repeats=1,
            hnsw_m=(4,), ef_construction=(20,), ef_search=(8,),
            nlists=(4,), nprobes=(1, "all"), pq_m=(2,), pq_bits=(2,))
        destination = app.main(["--section", "benchmark", "--benchmark-record", str(source),
                                "--output-dir", str(tmp_path / "replots")])
    assert (source / "benchmark_results.csv").read_bytes() == (destination / "benchmark_results.csv").read_bytes()
    provenance = json.loads((destination / "10_plot_provenance.json").read_text())
    assert provenance["rows"] == len(table)
    assert provenance["csv_sha256"] == metadata["csv_sha256"]
    assert provenance["configurations"] == table.config_id.tolist()
    with Image.open(destination / "10_recall_latency_tradeoff.png") as image:
        assert image.width > 1000
    assert (destination / "10_pareto_frontier.html").is_file()
    (source / "benchmark_results.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        app.main(["--section", "benchmark", "--benchmark-record", str(source),
                  "--output-dir", str(tmp_path / "replots")])
