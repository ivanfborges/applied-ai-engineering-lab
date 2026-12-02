"""Optional local playground UI, with actual shared-core recomputation."""
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))


def test_playground_recomputes_cost_and_disables_irrelevant_semantic_control():
    at=AppTest.from_file(str(TOPIC/"playground.py"),default_timeout=60).run()
    assert not at.exception
    assert at.slider(key="threshold").disabled
    cost=next(m.value for m in at.metric if m.label=="Total hypothetical cost")
    at.number_input(key="input_price").set_value(20.0).run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label=="Total hypothetical cost")!=cost
    at.selectbox(key="cache").select("semantic").run()
    assert not at.exception and not at.slider(key="threshold").disabled
    assert len(at.dataframe)==2
