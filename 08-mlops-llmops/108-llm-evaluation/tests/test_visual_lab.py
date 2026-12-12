from pathlib import Path
import sys

from PIL import Image
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic_data import CANDIDATE, VERSIONS, build_cases, version
from visual_cases import version_metrics
from visual_decisions import interval_decision, strategy_results
from visualize_llm_evaluation import main, run


@pytest.fixture(scope="module")
def cases():
    return build_cases(500, 42)


def test_golden_contract_and_a_missed_contradiction(cases):
    assert len(cases) == 500 * len(VERSIONS)
    assert cases["synthetic"].all()
    assert not cases.duplicated(["case_id", "version"]).any()
    assert cases.groupby("case_id")["gold_source_context"].nunique().eq(1).all()
    assert set(cases["split"]) == {"development", "held-out"}
    special = version(cases, CANDIDATE).loc["D1"]
    assert special["citation_valid"] and special["deterministic_pass"]
    assert not special["judge_failure"] and not special["reference_pass"]
    assert special["faithfulness"] == 0
    abstained = cases.loc[cases["behavior"].eq("abstain")]
    assert abstained["faithfulness"].isna().all()
    pd.testing.assert_frame_equal(cases, build_cases(500, 42))


def test_version_regression_keeps_pairs_and_slice_denominators(cases):
    summary = {row["version"]: row for row in version_metrics(cases)}
    baseline, candidate = summary[VERSIONS[0]], summary[CANDIDATE]
    assert candidate["overall"] > baseline["overall"]
    assert candidate["critical"] < baseline["critical"]
    assert candidate["delta"] == pytest.approx(candidate["overall"] - baseline["overall"])
    assert sum(candidate[key] for key in ("pass_to_pass", "pass_to_fail", "fail_to_pass", "fail_to_fail")) == 500
    assert candidate["denominators"]["faithfulness"] < 500
    assert candidate["denominators"]["correctness"] == 500


def test_strategy_costs_use_actual_routes(cases):
    results, routes = strategy_results(version(cases, CANDIDATE), 42)
    for row in results:
        selected = routes.loc[routes["strategy"].eq(row["strategy"])]
        assert row["recall"] == pytest.approx(selected.loc[selected["failure"], "flagged"].mean())
        assert row["coverage"] == pytest.approx((selected["human"] | selected["judge"]).mean())
        assert row["review_workload"] == int(selected["human"].sum())
    assert any(row["pareto"] for row in results)


@pytest.mark.parametrize(("lo", "hi", "expected"), [
    (-.01, .06, "Non-inferiority supported"),
    (-.11, -.05, "Beyond the allowed degradation"),
    (-.05, .01, "Inconclusive"),
    (-.02, .01, "Inconclusive"),
])
def test_margin_decisions(lo, hi, expected):
    assert interval_decision(lo, hi) == expected


def test_cli_rejects_invalid_size_and_lists_without_exports(capsys):
    main(["--list"])
    assert "bootstrap" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        main(["--quick", "--n-cases", "1"])


@pytest.mark.rendering
def test_exports_render_offline_assets(tmp_path):
    manifest = run(tmp_path, selection=("claims", "uncertainty"), n_cases=200, quick=True)
    assert set(manifest["experiments"]) == {"claims", "uncertainty"}
    gif = tmp_path / "animations" / "08_claim_level_faithfulness.gif"
    with Image.open(gif) as image:
        assert image.format == "GIF" and image.n_frames >= 8
        for i in range(image.n_frames):
            image.seek(i)
            image.load()
    html = (tmp_path / "interactive" / "12_confidence_intervals.html").read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html and '<script src="' not in html
    assert all((tmp_path / name).stat().st_size > 0 for name in manifest["artifacts"])
    with pytest.raises(ValueError, match="empty"):
        run(tmp_path, selection=("pipeline",), n_cases=200, quick=True)
