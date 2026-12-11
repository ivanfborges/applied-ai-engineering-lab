"""Numerical, ASGI evidence and representative export checks."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import PredictRequest, synthetic_score
from visual_data import (
    RETRY_POLICIES, VALID, RetryConfig, contract_cases, execution_snapshot, execution_trials, failure_cases,
    inference_grid, little_law, mm1, observed_inference, observe_readiness, queue_metrics, retry_delay,
    retry_metrics, simulate_queue, simulate_retries, summarize_latency, synthetic_latencies,
)
from visual_flow import simulate_jobs
from visualizations import arguments, run


def test_little_law_example_points():
    np.testing.assert_allclose(little_law([10, 100, 200], [0.1, 0.4, 1]), [1, 40, 200])
    with pytest.raises(ValueError, match="nonnegative"):
        little_law(10, -0.1)


def test_mm1_uses_stationary_domain():
    row = mm1(8, 10)
    assert row == pytest.approx({"utilization": 0.8, "mean_response_s": 0.5,
                                "mean_wait_s": 0.4, "mean_in_system": 4.0})
    assert mm1(0, 10)["mean_wait_s"] == 0
    for lam, mu in ((10, 10), (12, 10), (-1, 10), (0, 0), (1, float("inf"))):
        with pytest.raises(ValueError, match="Stationary"):
            mm1(lam, mu)


def test_queue_replays_and_drains_observed_cohort():
    trace = simulate_queue(8, 10, 3000, 42)
    replay = simulate_queue(8, 10, 3000, 42)
    np.testing.assert_array_equal(trace.end, replay.end)
    assert np.all(trace.start >= trace.arrival)
    assert np.all(trace.start[1:] >= trace.end[:-1])
    assert np.all(trace.end > trace.start)
    result = queue_metrics(trace, 400, 8, 10, 42)
    assert result["observed_arrivals"] == 2600
    assert result["unfinished_after_drain"] == 0
    assert result["final_departure_s"] > result["last_observed_arrival_s"]
    assert result["simulated_response_s"] == pytest.approx(0.5, abs=0.22)
    transient = queue_metrics(simulate_queue(12, 10, 3000, 42), 400, 12, 10, 42)
    assert not transient["stationary"]
    assert "mean_response_s" not in transient
    with pytest.raises(ValueError, match="leaves|leave"):
        queue_metrics(trace, 3000, 8, 10, 42)
    with pytest.raises(ValueError, match="positive"):
        simulate_queue(0, 10, 25, 42)


def test_retry_delays_cap_and_seeded_jitter_respects_budget():
    assert [retry_delay(i, 0.15, 0.7) for i in range(5)] == pytest.approx([0.15, 0.3, 0.6, 0.7, 0.7])
    assert retry_delay(1_000_000, 0.15, 0.7) == 0.7
    cfg = RetryConfig(clients=20)
    rows = simulate_retries("Full jitter", cfg, 42)
    assert rows == simulate_retries("Full jitter", cfg, 42)
    for client in range(cfg.clients):
        attempts = [row for row in rows if row["client"] == client]
        assert attempts[0]["time_s"] == 0
        assert attempts[-1]["time_s"] <= cfg.deadline
        assert len(attempts) <= cfg.max_retries + 1
        for previous, current in zip(attempts, attempts[1:]):
            gap = current["time_s"] - previous["time_s"]
            assert 0 <= gap <= retry_delay(previous["attempt"], cfg.initial_delay, cfg.cap) + 1e-12
            assert not previous["success"]
    for policy in RETRY_POLICIES:
        result = retry_metrics(simulate_retries(policy, cfg, 42), cfg)
        assert result["successes"] + result["failures"] == cfg.clients
        assert result["additional_request_attempts"] == result["attempts"] - cfg.clients
        assert result["additional_inference_executions"] == 0


def test_latency_is_paired_seeded_and_percentiles_are_linear():
    stats = summarize_latency([0, 10, 20, 30, 40])
    assert stats == pytest.approx({"mean": 20, "p50": 20, "p90": 36, "p95": 38, "p99": 39.6})
    outcomes = synthetic_latencies(120, 42)
    repeated = synthetic_latencies(120, 42)
    for name in outcomes:
        np.testing.assert_array_equal(outcomes[name], repeated[name])
        assert outcomes[name].shape == (120, 7)
        assert np.all(outcomes[name] > 0)
    np.testing.assert_allclose(outcomes["Slower inference"][:, 4] - outcomes["Normal"][:, 4], 25)
    np.testing.assert_array_equal(outcomes["Cold starts"][:, :4], outcomes["Normal"][:, :4])


def test_grid_matches_the_actual_request_model_and_api():
    debt, scores, income = [0.0, 0.35, 1.0], [300, 720, 850], 8000
    grid = inference_grid(debt, scores, income)
    assert grid.shape == (3, 3)
    assert np.all((0 < grid) & (grid < 1))
    assert np.all(np.diff(grid, axis=1) > 0)
    assert grid[1, 1] == synthetic_score(PredictRequest(**VALID)) == observed_inference()["score"]


def test_observed_statuses_distinguish_conceptual_edges():
    rows = contract_cases()
    assert all(row["observed"] == row["expected"] for row in rows)
    assert [r["scenario"] for r in rows if r["inference_attempted"]] == ["Valid input"]
    assert next(r for r in rows if r["scenario"] == "Numeric strings")["permissive_accepted"]
    assert not next(r for r in rows if r["scenario"] == "Unexpected field")["permissive_accepted"]
    errors = failure_cases()
    assert [(row["status"], row["inference"]) for row in errors if row["evidence"] == "Observed ASGI"] == [
        (200, "Yes"), (422, "No"), (500, "Yes"), (503, "No")
    ]
    assert [row["status"] for row in errors if row["evidence"] == "Conceptual"] == [429, 504]
    assert observe_readiness()[-1] == {"state": "Model absent", "liveness": 200, "readiness": 503, "prediction": 503}


def test_execution_timestamps_form_a_partition():
    results = execution_trials(count=4, delay=0.01, limit=2)
    for mode, rows in results.items():
        assert all(row.enqueued_s <= row.start_s < row.finish_s for row in rows)
        for time in [0, *(row.start_s for row in rows), *(row.finish_s for row in rows)]:
            completed, active, waiting = execution_snapshot(rows, time)
            assert completed + active + waiting == 4
            if "Bounded" in mode:
                assert active <= 2
        assert execution_snapshot(rows, max(row.finish_s for row in rows)) == (4, 0, 0)
    blocked = results["Blocking in async"]
    assert all(nxt.start_s >= prev.finish_s for prev, nxt in zip(blocked, blocked[1:]))


def test_jobs_preserve_acceptance_and_worker_capacity():
    jobs = simulate_jobs(42)
    assert jobs == simulate_jobs(42)
    assert {job.terminal for job in jobs} == {"Succeeded", "Failed", "Cancelled"}
    for worker in (0, 1):
        assigned = [job for job in jobs if job.worker == worker]
        assert all(later.started >= earlier.ended for earlier, later in zip(assigned, assigned[1:]))
    assert all(job.state(job.ended) == job.terminal for job in jobs)
    cancelled = next(job for job in jobs if job.terminal == "Cancelled")
    assert cancelled.started is None
    assert cancelled.state(cancelled.submitted) == "Queued"


@pytest.mark.rendering
def test_cli_exports_png_gif_offline_html_and_csv(tmp_path):
    directory = run(arguments([
        "--topic", "validation", "--topic", "inference", "--topic", "concurrency", "--topic", "dashboard",
        "--quick", "--seed", "42", "--output-dir", str(tmp_path),
    ]))
    report = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert report["seed"] == 42 and report["quick"]
    assert set(report["topics"]) == {"validation", "inference", "concurrency", "dashboard"}
    with Image.open(directory / "plots/contract_test_matrix.png") as image:
        assert image.format == "PNG" and image.width > 700
    with Image.open(directory / "animations/request_validation.gif") as image:
        assert image.format == "GIF" and image.n_frames >= 24
    html = (directory / "interactive/inference_surface_3d.html").read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html and "Monthly income (BRL)" in html
    assert '<script src="https://' not in html
    dashboard = (directory / "interactive/api_system_dashboard.html").read_text(encoding="utf-8")
    assert "const count = 160;" in dashboard
    assert "const seed = 42;" in dashboard
    assert "<script src=" not in dashboard
    with (directory / "data/concurrency_results.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 20
