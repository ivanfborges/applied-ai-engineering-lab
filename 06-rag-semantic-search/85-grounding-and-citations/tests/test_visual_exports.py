"""Real temporary PNG/GIF/offline-HTML exports and optional-model failure handling."""

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import visual_core as core
from synthetic_data import POLICIES, RISK_SUPPORT, RISK_WEIGHTS
from dataclasses import asdict


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.resources = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])
        if tag in ("script", "img", "link"):
            self.resources.extend(attrs[k] for k in ("src", "href") if k in attrs)


@pytest.mark.rendering
def test_all_smoke_exports_gifs_navigation_and_manifest(tmp_path):
    command = [sys.executable, str(TOPIC / "visualize.py"), "--smoke-test", "--output-dir", str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "Generated 29 artifacts" in result.stdout
    runs = list(tmp_path.iterdir())
    assert len(runs) == 1
    folder = runs[0]
    manifest = json.loads((folder / "artifact_manifest.json").read_text())
    import hashlib
    assert len(manifest) == 29
    assert len(list(folder.glob("*.gif"))) == 7
    assert len(list(folder.glob("*.png"))) == 9
    assert len(list(folder.glob("*.html"))) == 10
    for name, metadata in manifest.items():
        path = folder / name
        assert path.stat().st_size == metadata["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
    for path in folder.glob("*.html"):
        parser = Links()
        text = path.read_text(encoding="utf-8")
        parser.feed(text)
        assert all((folder / link).is_file() for link in parser.links)
        assert not parser.resources, "No remote or server-dependent resources allowed"
        if path.name != "index.html":
            assert 'id="lab-data"' in text and "plotly.js" in text
            assert "synthetic" in text.lower()
    for path in folder.glob("*.gif"):
        with Image.open(path) as image:
            assert 1 < image.n_frames <= 3
            assert image.size == (950, 532)
            assert image.info["duration"] >= 500
    for path in folder.glob("*.png"):
        with Image.open(path) as image:
            assert image.size == (1920, 1072)
            assert 150 <= image.info["dpi"][0] <= 200
    record = json.loads((folder / "run_record.json").read_text())
    assert record["mode"] == "smoke"
    assert record["optional_inference"]["nli"]["status"] == "not requested"
    assert record["data"]["nli"] is None
    assert record["summary"]["baseline"]["metrics"]["citation_precision"] == .4


@pytest.mark.integration
def test_unavailable_optional_snapshots_skip_without_fabricating_predictions(tmp_path):
    command = [sys.executable, str(TOPIC / "visualize.py"), "--experiment", "metrics", "--no-gif",
               "--with-nli", "--with-embeddings", "--embedding-model-dir", str(tmp_path / "missing"),
               "--output-dir", str(tmp_path / "runs")]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "Optional nli SKIPPED" in result.stdout and "Optional embeddings SKIPPED" in result.stdout
    folder = next((tmp_path / "runs").iterdir())
    assert not list(folder.glob("*.gif"))
    record = json.loads((folder / "run_record.json").read_text())
    assert record["data"]["nli"] is None
    assert record["data"]["representations"]["method"] == "TF-IDF / TruncatedSVD"
    for option in record["optional_inference"].values():
        assert option["status"] == "skipped" and not option["replacement_predictions"]


@pytest.mark.integration
def test_javascript_dynamic_metrics_match_python_oracles():
    executable = shutil.which("node")
    if executable is None:
        pytest.skip("Optional Node.js parity check unavailable; Python core does not require Node.js")
    code = r'''
const lab = require(process.argv[1]);
const policies = JSON.parse(process.argv[2]);
const result = {
 threshold: lab.thresholdMetrics([0,.5,.75,.8,1],[false,true,false,true,true],.75),
 zero: lab.thresholdMetrics([.1,.9],[true,false],1),
 weighted: lab.weighted([true,true,true,true,false],[1,3,8,5,10]),
 unweightedRisk: lab.weighted([true,false],[0,0]),
 temporal: lab.temporal(policies,'2026-01-01','branch-A'),
 three: lab.threeClass([[.75,.2,.05],[.1,.75,.15],[.4,.4,.2]],.75,.75)
};
process.stdout.write(JSON.stringify(result));
'''
    output = subprocess.check_output([executable, "-e", code, str(TOPIC / "visual_controls.js"),
                                      json.dumps([asdict(p) for p in POLICIES])], text=True)
    actual = json.loads(output)
    assert actual["threshold"] == core.threshold_metrics([0,.5,.75,.8,1], [False,True,False,True,True], .75)
    assert actual["zero"] == core.threshold_metrics([.1,.9], [True,False], 1)
    assert actual["weighted"] == core.weighted_faithfulness(RISK_SUPPORT["Unsupported deadline"], RISK_WEIGHTS)
    assert actual["unweightedRisk"] is None
    assert actual["temporal"] == core.temporal_resolution("2026-01-01", "branch-A")
    assert actual["three"] == ["accept", "reject", "abstain"]
