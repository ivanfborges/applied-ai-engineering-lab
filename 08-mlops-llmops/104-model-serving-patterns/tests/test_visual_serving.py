"""Validate simulation invariants and one local export."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

from serving_delivery import deduplicate, streaming_metrics, token_schedule
from serving_experiments import continuous_decode, mm1_samples
from serving_render import Gallery, Panel, Span, timeline_gif, timeline_html
from serving_simulation import Policy, Request, cost_per_success, simulate, workload


def test_seeded_traffic_and_queue_are_reproducible():
    policy = Policy(9, workers=2, concurrency=2, queue_capacity=4, retries=2,
                    failure=0.3, permanent_failure=0.15, deadline=1.7)
    loads = {}
    for pattern in ("constant", "poisson", "bursty", "time-varying"):
        work = workload(12, 9, 7, pattern, 42)
        assert work == workload(12, 9, 7, pattern, 42)
        assert [row.arrival for row in work] == sorted(row.arrival for row in work)
        loads[pattern] = len(work)
        run = simulate(work, policy, 42)
        assert run == simulate(work, policy, 42)
        metrics = run.metrics()
        assert metrics["submitted"] == sum(metrics[status] for status in (
            "completed", "rejected", "failed", "dead-lettered", "expired", "unfinished"
        ))
        assert all(s.depth <= 4 and s.busy <= s.warm * 2 for s in run.snapshots)
        assert 0 <= metrics["warm_slot_utilization"] <= 1
        for row in run.traces:
            assert row.retries <= policy.retries
            assert all(row.request.arrival <= a.queued <= a.start <= a.finish for a in row.attempts)
            if row.completion is not None:
                assert row.request.arrival <= row.completion <= row.request.arrival + policy.deadline + 1e-12
    assert len(set(loads.values())) >= 2


def test_bounded_admission_defers_at_most_once():
    work = [Request(0, 0, 32, 0.5), Request(1, 0.04, 32, 0.2)]
    rejected = simulate(work, Policy(2, queue_capacity=0), 42)
    deferred = simulate(work, Policy(2, queue_capacity=0, defer_delay=0.5), 42)
    assert rejected.traces[1].status == "rejected"
    assert deferred.traces[1].events[0] == (0.04, "deferred")
    assert deferred.traces[1].attempts[0].start == pytest.approx(0.54)
    assert deferred.traces[1].status == "completed"
    assert max(s.depth for s in deferred.snapshots) == 0


def test_dynamic_batch_flushes_on_size_then_timeout():
    work = [Request(i, t, 32, 1) for i, t in enumerate((0, 0.10, 0.15, 0.33))]
    run = simulate(work, Policy(2, batch_size=3, batch_delay=0.20, batch_overhead=0.025, per_item=0.01), 42)
    attempts = [row.attempts[0] for row in run.traces]
    assert [a.start for a in attempts] == pytest.approx([0.15, 0.15, 0.15, 0.53])
    assert [a.finish - a.start for a in attempts] == pytest.approx([0.055] * 3 + [0.035])
    assert Counter(a.batch for a in attempts) == {0: 3, 1: 1}


def test_completion_at_deadline_and_running_expiry_hold_worker_until_finish():
    exact = simulate([Request(1, 0, 5, 0.5)], Policy(2, deadline=0.5), 42)
    assert exact.traces[0].completion == 0.5
    run = simulate([Request(1, 0, 5, 1), Request(2, 0.1, 5, 0.1)], Policy(2, deadline=0.5), 42)
    assert [row.status for row in run.traces] == ["expired", "expired"]
    assert len(run.traces[1].attempts) == 0
    assert run.metrics()["busy_slot_s"] == pytest.approx(1)


def test_cold_worker_is_unavailable_until_loading_completes_then_scales_to_zero():
    run = simulate([Request(0, 0.05, 12, 0.12)],
                   Policy(2, workers=0, max_workers=1, scale_interval=0.1,
                          startup=0.2, model_load=0.3, idle_timeout=0.25), 42)
    row = run.traces[0]
    assert row.attempts[0].start == pytest.approx(0.6)
    assert row.attempts[0].cold
    assert [name for _, _, name in run.instance_events] == ["starting", "loading", "warm", "stopped"]
    assert run.snapshots[-1].live == 0


def test_bounded_retries_and_duplicate_job_ids_preserve_one_logical_execution():
    row = Request(1, 0, 32, 0.1)
    inputs, duplicates = deduplicate([(0, row), (0.1, row), (0.2, row)])
    assert duplicates == [(0.1, 1), (0.2, 1)]
    run = simulate(inputs, Policy(5, failure=1, retries=2), 42)
    assert run.metrics()["submitted"] == 1
    assert run.traces[0].status == "dead-lettered"
    assert run.traces[0].retries == 2
    assert run.traces[0].attempts[1].start > run.traces[0].attempts[0].finish
    with pytest.raises(ValueError, match="different payload"):
        deduplicate([(0, row), (0.1, Request(1, 0.1, 33, 0.1))])
    failed = simulate(inputs, Policy(5, permanent_failure=1, retries=2), 42)
    assert failed.traces[0].status == "failed"
    assert not failed.traces[0].retries


def test_streaming_preserves_token_order_and_end_time_including_one_token():
    times = token_schedule(12, 0.8, 0.2, 0.12, 0.3, 42)
    assert all(a < b for a, b in zip(times, times[1:]))
    streamed, buffered = streaming_metrics(times), streaming_metrics(times, buffered=True)
    assert streamed["completion_ms"] == buffered["completion_ms"]
    assert streamed["first_delivered_ms"] < buffered["first_delivered_ms"]
    assert streamed["completion_ms"] == pytest.approx(
        streamed["generation_ttft_ms"] + (len(times) - 1) * streamed["generation_tpot_ms"]
    )
    single = streaming_metrics(token_schedule(1, 0.8, 0.2, 0.12, 0.3, 42))
    assert single["generation_tpot_ms"] is None


def test_continuous_batch_admits_new_sequence_only_between_iterations():
    tokens = continuous_decode([0, 0, 0.15], [1, 3, 2], 2, 0.1)
    assert tokens[0] == pytest.approx([0.1])
    assert tokens[1] == pytest.approx([0.1, 0.2, 0.3])
    assert tokens[2] == pytest.approx([0.3, 0.4])
    assert max(Counter(t for schedule in tokens for t in schedule).values()) <= 2


def test_stationary_theory_across_independent_trials_and_overload_rejection():
    experiments = [mm1_samples(8, 10, seed, 19_000, 2_000) for seed in (42, 1051, 2060, 3069)]
    p95 = np.mean([np.quantile(sample[:, 1], 0.95) for sample in experiments])
    assert p95 == pytest.approx(1.497866, rel=0.12)
    with pytest.raises(ValueError, match="stationary"):
        mm1_samples(10, 10, 42, 100, 20)


def test_unit_cost_for_zero_success_is_undefined():
    assert cost_per_success(10, 5) == 2
    assert cost_per_success(10, 0) is None
    with pytest.raises(ValueError):
        cost_per_success(-2, 0)


def test_small_export_contains_real_frames_and_local_controls(tmp_path):
    from PIL import Image

    gallery = Gallery(tmp_path, quick=True)
    gallery.frames = 3
    panels = [Panel("Worker", ["Request 1"], [Span("Request 1", 0.05, 0.5, "online", "execute")])]
    timeline_gif(gallery, "timeline.gif", "Smoke", "Synthetic model time", panels, 0.7)
    timeline_html(gallery, "timeline.html", "Smoke", "Synthetic model time", panels, 0.7, gif="timeline.gif")
    with Image.open(tmp_path / "animations" / "timeline.gif") as gif:
        assert gif.n_frames >= 3
    html = (tmp_path / "interactive" / "timeline.html").read_text(encoding="utf-8")
    assert 'id="clock"' in html and "../animations/timeline.gif" in html
    assert "cdn.plot.ly/plotly-" not in html[:1800]
