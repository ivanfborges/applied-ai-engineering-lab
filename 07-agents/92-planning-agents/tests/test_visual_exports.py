"""Bounded actual exports and stateful Streamlit controls; no curated asset writes."""

from pathlib import Path
import re
import subprocess
import sys

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import visualizations as visual


@pytest.mark.rendering
def test_all_groups_export_real_artifacts_to_temporary_directory(tmp_path):
    config = visual.RenderConfig(tmp_path, quick=True, trials=200, policy_trials=5, tradeoff_trials=3)
    for render in visual.GROUPS.values():
        result = render(config)
        assert result
    gifs = list(tmp_path.glob("*.gif"))
    pngs = list(tmp_path.glob("*.png"))
    htmls = list(tmp_path.glob("*.html"))
    assert {p.name for p in gifs} == {
        "task_decomposition.gif", "sequential_vs_parallel.gif", "dynamic_replanning.gif",
        "agent_architecture_comparison.gif", "long_horizon_reliability.gif",
        "retry_execution.gif", "checkpoint_recovery.gif", "idempotency_demonstration.gif"}
    assert len(htmls) == 3 and len(pngs) == 14
    for path in gifs:
        with Image.open(path) as picture:
            assert picture.n_frames > 1
            picture.seek(picture.n_frames-1); picture.load()
    for path in pngs:
        with Image.open(path) as picture:
            assert picture.width >= 2000 and picture.height >= 1200
            picture.load()
    for path in htmls:
        document = path.read_text(encoding="utf-8")
        assert '<html lang="en">' in document
        assert not re.search(r'<script[^>]+src\s*=', document, re.I)
        assert not re.search(r'<(?:img|link|iframe)[^>]+(?:src|href)="https?://', document, re.I)


@pytest.mark.rendering
def test_cli_selected_group_is_offline_and_rejects_overwrite(tmp_path):
    output = tmp_path / "selected"
    command = [sys.executable, str(TOPIC / "visualizations.py"), "--scenario", "surfaces",
               "--skip-gif", "--output-dir", str(output)]
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "Generated 1 groups" in result.stdout
    assert (output / "run.json").exists()
    assert subprocess.run(command, capture_output=True).returncode != 0


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_dashboard_controls_preserve_live_state_and_apply_settings(tmp_path):
    app = AppTest.from_file(str(TOPIC / "dashboard.py"), default_timeout=30).run()
    assert not app.exception
    app.session_state["checkpoint_path"] = str(tmp_path / "job.sqlite")
    button(app, "Advance one execution event").click().run()
    assert not app.exception and app.session_state["sim"].calls > 0
    calls = app.session_state["sim"].calls
    button(app, "Interrupt").click().run()
    assert app.session_state["sim"].status == "interrupted"
    button(app, "Resume checkpoint").click().run()
    assert not app.exception and app.session_state["sim"].calls >= calls
    completed_calls = app.session_state["sim"].calls
    assert visual.Simulator.restore(tmp_path / "job.sqlite").calls == completed_calls
    button(app, "Resume checkpoint").click().run()
    assert not app.exception and app.session_state["sim"].calls == completed_calls
    button(app, "Compare strategies").click().run()
    assert len(app.session_state["comparison"]) == 4
    button(app, "Reset").click().run()
    assert app.session_state["sim"].calls == 0
    next(item for item in app.slider if item.label == "Number of tasks").set_value(5).run()
    assert len(app.session_state["sim"].tasks) == 7
    button(app, "Reset").click().run()
    assert len(app.session_state["sim"].tasks) == 5
    next(item for item in app.slider if item.label == "Workers").set_value(3).run()
    button(app, "Run simulation").click().run()
    assert app.session_state["sim"].config.workers == 3 and not app.exception
    button(app, "Reset").click().run()
    button(app, "Inject a failure").click().run()
    assert any(e.kind == "failure_injected" for e in app.session_state["sim"].events)
