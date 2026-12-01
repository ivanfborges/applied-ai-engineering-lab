"""Local AppTest behavior; browser rendering requires separate inspection."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


def test_all_sections_and_query_controls():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not app.exception
    for section in ("Ingestion and chunking", "Embedding space", "Indexing and retrieval", "Context assembly", "Generation", "Evaluation", "Failure analysis"):
        app.selectbox(key="section").set_value(section).run()
        assert not app.exception, section
    app.selectbox(key="scenario").set_value("context truncation").run()
    assert not app.exception
    app.selectbox(key="section").set_value("Generation").run()
    next(item for item in app.selectbox if item.label == "Generation scenario").set_value("Incomplete context").run()
    assert not app.exception
    assert "Requests carrying key JOB-42 are" in app.code[0].value
    assert "must not create a second invoice" not in app.code[0].value
    app.text_input(key="query").set_value("").run()
    assert not app.exception
    assert any("nonempty" in item.value for item in app.info)
