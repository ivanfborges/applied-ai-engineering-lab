"""Exercise the published entry points and real export formats."""

import json
from pathlib import Path
import sys

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from visual_lab.run import main


@pytest.mark.rendering
def test_cli_rendering_smoke(tmp_path):
    result = main(["--experiment", "point_in_time", "--quick", "--customers", "6", "--days", "12",
                   "--frames", "4", "--dpi", "60", "--output-root", str(tmp_path)])
    assert result == 0
    first, = list(tmp_path.iterdir())
    report = json.loads((first / "report.json").read_text(encoding="utf-8"))
    assert report["failures"] == {} and list(report["experiments"]) == ["point_in_time"]
    assert set(report["files"]) == {"02_point_in_time_join.gif", "02_point_in_time_join.png", "02_point_in_time_join.html"}
    with Image.open(first / "02_point_in_time_join.gif") as gif:
        assert gif.n_frames == 4
        assert gif.info["duration"] >= 100
    with Image.open(first / "02_point_in_time_join.png") as png:
        assert png.width > 500
        png.verify()
    html = (first / "02_point_in_time_join.html").read_text(encoding="utf-8")
    assert 'id="control-4"' in html and "Plotly.react" in html
    assert "<script src=" not in html


@pytest.mark.integration
def test_dashboard_views_and_explicit_model_trigger():
    app = AppTest.from_file(str(TOPIC / "visual_lab/dashboard.py"), default_timeout=45).run()
    assert not app.exception
    for section in app.radio(key="section").options:
        app.radio(key="section").set_value(section).run()
        assert not app.exception, section
        assert app.header[0].value == section
        if section == "Temporal model evaluation":
            assert not app.metric
            [button for button in app.button if button.label == "Run temporal model experiment"][0].click().run()
            assert not app.exception and not app.error
            metric, = [item for item in app.metric if item.label == "Held-out requests"]
            assert int(metric.value.replace(",", "")) > 0
        else:
            assert app.get("plotly_chart"), section
