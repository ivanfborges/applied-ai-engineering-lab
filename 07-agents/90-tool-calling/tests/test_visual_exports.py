"""Real bounded exports into a pytest temporary directory; no public asset writes."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import visualize_tool_calling as lab


REQUIRED = {
    "01_tool_calling_lifecycle.gif", "02_tool_selection_and_arguments.gif",
    "03_constrained_decoding.gif", "03_schema_validation_comparison.png",
    "04_authorization_decision_space.html", "05_validation_and_security_pipeline.gif",
    "05_execution_trace_results.csv", "06_reliability_funnel.gif", "06_reliability_dashboard.html",
    "07_retry_probability_curves.png", "07_retry_probability_surface.html", "07_retry_monte_carlo.gif",
    "07_retry_simulation_results.csv", "08_sequential_parallel_execution.gif",
    "09_backoff_and_jitter.gif", "09_retry_traffic_comparison.png", "10_idempotency_and_side_effects.gif",
    "11_tool_selection_confusion_matrix.png", "11_tool_selection_metrics.png",
    "11_synthetic_evaluation_results.csv", "12_reliability_latency_cost_tradeoff.html",
    "12_retry_policy_comparison.csv"}


@pytest.mark.rendering
def test_complete_quick_export_decodes_and_has_expected_csv_contracts(tmp_path):
    record=lab.main(["--all","--quick","--output-dir",str(tmp_path)])
    assert REQUIRED <= {Path(item["path"]).name for item in record["artifacts"]}
    assert record["config"]["trials"]==2000 and len(record["groups"])==12
    assert len([r for r in record["artifacts"] if r["path"].endswith(".gif")])==9
    assert all(r["frames"]>=2 for r in record["artifacts"] if r["path"].endswith(".gif"))
    contracts={"05_execution_trace_results.csv":{"scenario","stage","status","attempts","total_requests"},
        "07_retry_simulation_results.csv":{"model","trials","empirical","ci_low","ci_high","sampling_error"},
        "11_synthetic_evaluation_results.csv":{"case_id","expected","predicted"},
        "12_retry_policy_comparison.csv":{"completion_rate","mean_latency","p95_latency","mean_attempts","mean_cost","cost_per_success","pareto"}}
    for file,columns in contracts.items():
        data=pd.read_csv(tmp_path/"data"/file)
        assert columns<=set(data.columns) and len(data)>0


@pytest.mark.rendering
def test_zero_success_tradeoff_still_exports_html_and_explicit_undefined_values(tmp_path):
    config=lab.Config(output_dir=tmp_path,trials=100,failure_probability=1)
    lab.visualize_production_tradeoffs(config)
    text=(tmp_path/"data"/"12_retry_policy_comparison.csv").read_text()
    assert "undefined" in text
    lab.validate_artifacts(list((tmp_path/"interactive").glob("*.html")))


@pytest.mark.parametrize("args", [["--trials","0"],["--failure-probability","2"],
    ["--durations","1","-1","3"],["--seed","-1"],["--deadline","nan"]])
def test_cli_rejects_invalid_configuration_before_generating(args,tmp_path):
    with pytest.raises(SystemExit) as error:
        lab.main(args+["--output-dir",str(tmp_path)])
    assert error.value.code==2 and not list(tmp_path.iterdir())
