"""Real export smoke and Streamlit interaction checks; artifacts use tmp_path."""

from pathlib import Path
import sys

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from generate_visualizations import Config, generate

SECTIONS = ("Agent memory overview", "Memory taxonomy and lifecycle", "Memory decay", "Embedding space",
            "Composite ranking", "Temporal validity", "Memory consolidation", "Context budget optimization",
            "Isolation and reliability", "Evaluation dashboard")


@pytest.mark.rendering
def test_real_pillow_export_and_no_run_overwrite(tmp_path):
    manifest = generate(Config(tmp_path / "run", quick=True), ("comparison",))
    assert len(manifest["artifacts"]) == 3
    with Image.open(tmp_path / "run/animations/01_agent_memory_comparison.gif") as image:
        assert image.n_frames == 7 and image.width >= 700
        image.seek(image.n_frames-1)
        image.convert("RGB").load()
    with pytest.raises(ValueError, match="preserve"):
        generate(Config(tmp_path / "run", quick=True), ("comparison",))


def test_all_dashboard_sections_and_meaningful_controls():
    app = AppTest.from_file(str(TOPIC / "app.py"), default_timeout=60).run()
    assert not app.exception
    next(button for button in app.button if button.label == "Step forward").click().run()
    assert not app.exception and app.slider(key="story_step").value == 2
    next(button for button in app.button if button.label == "Step backward").click().run()
    assert not app.exception and app.slider(key="story_step").value == 1
    for section in SECTIONS:
        app.selectbox(key="section").select(section).run()
        assert not app.exception, (section, app.exception)
    app.selectbox(key="section").select("Temporal validity").run()
    app.toggle(key="temporal_deleted").set_value(True).run()
    assert not app.exception
    assert app.dataframe[0].value.empty
    app.selectbox(key="section").select("Composite ranking").run()
    app.text_input(key="rank_query").set_value("volcano astronomy").run()
    next(button for button in app.button if button.label == "Reset section defaults").click().run()
    assert next(widget for widget in app.text_input if widget.label == "Current query").value == "database connection timeout"
    for label in ("Similarity weight", "Recency weight", "Importance weight", "Confidence weight"):
        next(widget for widget in app.slider if widget.label == label).set_value(0.0)
    app.run()
    assert not app.exception and app.warning
    app.selectbox(key="section").select("Evaluation dashboard").run()
    app.button(key="FormSubmitter:evaluation_controls-Run evaluation").click().run(timeout=60)
    assert not app.exception
    assert len(app.dataframe[1].value) == 72
