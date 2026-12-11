"""Local scoring parity, job lifecycle, and queueing behavior."""

import json
import sys
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from subprocess import run

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

import example
from example import Features, InMemoryJobs, offline_batch, predict, request_batch
from from_scratch import fcfs_times, simulate_queue, theoretical_queue


def test_all_delivery_paths_preserve_predictions():
    items = [Features(2, 1), Features(-1, 2), Features(3, -1)]
    predictions = [predict(item) for item in items]
    assert predictions[0].probability == pytest.approx(0.8698915256370021)
    assert [row.label for row in predictions] == [1, 0, 1]
    assert request_batch(items) == predictions

    lines = [json.loads(line) for line in example.stream_predictions(items)]
    assert lines == [{"index": i, **asdict(row)} for i, row in enumerate(predictions)]

    source = StringIO("\n".join(json.dumps(asdict(item)) for item in items))
    target = StringIO()
    assert offline_batch(source, target) == len(items)
    assert [json.loads(line) for line in target.getvalue().splitlines()] == [
        asdict(row) for row in predictions
    ]

    jobs = InMemoryJobs()
    for i, item in enumerate(items):
        jobs.submit(str(i), item)
    for i, prediction in enumerate(predictions):
        completed = jobs.process_next()
        assert jobs.status(str(i)) == completed
        assert completed.result == prediction
    assert jobs.process_next() is None


def test_stream_produces_only_consumed_predictions(monkeypatch):
    calls = []

    def observe_predict(item):
        calls.append(item)
        return predict(item)

    monkeypatch.setattr(example, "predict", observe_predict)
    items = [Features(0, 0), Features(1, 1)]
    stream = example.stream_predictions(items)
    assert calls == []
    first_line = next(stream)
    assert first_line.endswith("\n")
    assert json.loads(first_line)["index"] == 0
    assert calls == items[:1]
    assert [json.loads(line)["index"] for line in stream] == [1]
    assert calls == items


def test_job_submission_is_idempotent_before_and_after_processing():
    jobs = InMemoryJobs()
    item = Features(1, 1)
    pending = jobs.submit("a", item)
    assert pending.status == "pending"
    assert pending.result is None
    assert jobs.submit("a", item) == jobs.status("a") == pending
    with pytest.raises(ValueError, match="different features"):
        jobs.submit("a", Features(2, 1))
    completed = jobs.process_next()
    assert completed.status == "completed"
    assert jobs.submit("a", item) == completed
    assert jobs.process_next() is None


def test_job_ids_have_explicit_errors():
    jobs = InMemoryJobs()
    with pytest.raises(ValueError, match="non-blank"):
        jobs.submit(" ", Features(1, 1))
    with pytest.raises(KeyError, match="unknown job ID"):
        jobs.status("missing")


@pytest.mark.parametrize("invalid", [True, "1", float("nan"), float("inf"), -11, 11])
def test_features_reject_invalid_values(invalid):
    with pytest.raises(ValueError, match="x1 must be a number"):
        Features(invalid, 0)


def test_empty_batches_raise():
    with pytest.raises(ValueError, match="at least one item"):
        request_batch([])
    with pytest.raises(ValueError, match="at least one record"):
        offline_batch(StringIO("\n  \n"), StringIO())


@pytest.mark.parametrize(
    "invalid",
    ['{"x1": 1}', '{"x1": 1, "x2": 0, "extra": 0}', "[]", "{", '{"x1": 1, "x2": NaN}'],
)
def test_offline_reports_physical_line_and_leaves_prior_record(invalid):
    output = StringIO()
    with pytest.raises(ValueError, match="line 3"):
        offline_batch(StringIO(f'{{"x1": 0, "x2": 0}}\n\n{invalid}\n'), output)
    assert output.getvalue().count("\n") == 1


def test_offline_cli_accepts_a_file_and_reports_invalid_input(tmp_path):
    source = tmp_path / "items.jsonl"
    command = [sys.executable, str(TOPIC / "example.py"), "--input", str(source)]
    source.write_text('{"x1": 2, "x2": 1}\n', encoding="utf-8")
    valid = run(command, check=True, capture_output=True, text=True)
    assert json.loads(valid.stdout) == asdict(predict(Features(2, 1)))
    assert not valid.stderr

    source.write_text('{"x1": 2, "x2": 1}\ninvalid\n', encoding="utf-8")
    invalid = run(command, check=False, capture_output=True, text=True)
    assert invalid.returncode == 1
    assert json.loads(invalid.stdout) == asdict(predict(Features(2, 1)))
    assert "line 2" in invalid.stderr


def test_fcfs_recurrence_accumulates_backlog_and_recovers_when_idle():
    assert list(fcfs_times([(1, 3), (1, 4), (2, 2), (9, 1)])) == [
        (0, 3), (2, 6), (4, 6), (0, 1)
    ]
    with pytest.raises(ValueError, match="finite and nonnegative"):
        list(fcfs_times([(1, float("nan"))]))


@pytest.mark.parametrize("arrival, service", [(0, 100), (100, 100), (110, 100), (1, float("inf"))])
def test_stationarity_required_for_both_comparisons(arrival, service):
    for operation in (simulate_queue, theoretical_queue):
        with pytest.raises(ValueError, match="stationary M/M/1"):
            operation(arrival, service)


def test_warmup_must_leave_a_nonempty_sample():
    with pytest.raises(ValueError, match="warmup"):
        simulate_queue(50, 100, requests=5, warmup=5)


def test_seeded_queue_matches_theory_at_moderate_utilization():
    theory = theoretical_queue(80, 100)
    assert theory.mean_wait_s == pytest.approx(0.04)
    assert theory.mean_response_s == pytest.approx(0.05)
    assert theory.p95_response_s == pytest.approx(0.1497866136777)

    sample = simulate_queue(80, 100, requests=30_000, warmup=5_000)
    assert sample == simulate_queue(80, 100, requests=30_000, warmup=5_000)
    assert sample.mean_wait_s == pytest.approx(theory.mean_wait_s, rel=0.15)
    assert sample.mean_response_s == pytest.approx(theory.mean_response_s, rel=0.15)
    assert sample.p95_response_s == pytest.approx(theory.p95_response_s, rel=0.15)
