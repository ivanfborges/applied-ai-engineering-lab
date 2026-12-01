"""Native Streamlit control checks; real-browser evidence is separate."""

from pathlib import Path
from streamlit.testing.v1 import AppTest


APP=Path(__file__).resolve().parents[1]/"chunking_dashboard.py"


def test_views_controls_and_metadata_recompute():
    app=AppTest.from_file(str(APP),default_timeout=120).run()
    assert not app.exception
    count=app.session_state["last_candidate_count"]
    app.selectbox(key="access").set_value("All").run()
    assert not app.exception
    assert app.session_state["last_candidate_count"]>count
    app.selectbox(key="strategy").set_value("parent-child").run()
    assert not app.exception
    app.slider(key="top_k").set_value(1).run()
    assert not app.exception
    app.slider(key="budget").set_value(8).run()
    assert not app.exception
    assert app.session_state["last_metrics"]["body_words"]<=8
    app.slider(key="budget").set_value(160).run()
    for view in ("Parent relationships","Embedding space","Similarity boundaries","Evidence and chunks"):
        app.selectbox(key="view").set_value(view).run()
        assert not app.exception,view
    app.selectbox(key="strategy").set_value("semantic").run()
    app.selectbox(key="cutoff_mode").set_value("percentile").run()
    app.slider(key="window").set_value(2).run()
    assert not app.exception
    app.selectbox(key="query").set_value("fee").run()
    assert not app.exception
    assert app.session_state["last_metrics"]["evidence_recall"] is None
