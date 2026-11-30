"""Real local UI behavior; no browser or model downloads inside tests."""

from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))


@pytest.mark.integration
def test_live_query_filter_threshold_and_blank_input():
    app=AppTest.from_file(str(TOPIC/"app.py"),default_timeout=180).run()
    assert not app.exception
    assert len(app.info)==1
    app.button(key="search").click().run()
    assert not app.exception and len(app.session_state["result_ids"])==5
    app.selectbox(key="category").select("Cooking").run()
    assert len(app.session_state["result_ids"])==5
    assert all(int(doc[1:])>=43 for doc in app.session_state["result_ids"])
    app.slider(key="threshold").set_value(1.0).run()
    assert not app.session_state["result_ids"] and len(app.warning)==1
    app.text_input(key="query_text").set_value("")
    app.button(key="search").click().run()
    assert len(app.error)==1 and not app.exception
