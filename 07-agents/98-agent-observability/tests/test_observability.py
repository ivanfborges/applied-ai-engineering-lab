"""Trace lifecycles, accounting denominators, privacy and overlapping intervals."""

import asyncio
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import Scenario, run_demo, run_task
from from_scratch import Span, SyntheticClock, Tracer
from observability import Pricing, nearest_rank, summarize, validate_spans


def fixture_spans():
    clock = SyntheticClock()
    tracer = Tracer(clock)
    run_task(tracer, clock, Scenario("one"))
    return tracer.spans


def test_five_scenarios_account_for_all_spending_and_failed_usage():
    result = run_demo()
    summary = result["summary"]
    assert (summary["task_attempts"], summary["operational_completions"],
            summary["successful_tasks"], summary["evaluated_tasks"]) == (5, 3, 2, 5)
    assert summary["task_success_rate_among_evaluated"] == 0.4
    assert summary["tool_attempts"] == 7 and summary["tool_errors"] == 3
    assert summary["tool_error_rate"] == pytest.approx(3 / 7)
    assert (summary["input_tokens"], summary["output_tokens"]) == (13000, 2600)
    assert Decimal(summary["cost_usd"]) == Decimal("0.0608")
    assert Decimal(summary["cost_per_success_usd"]) == Decimal("0.0304")
    assert Decimal(summary["cost_per_attempt_usd"]) == Decimal("0.01216")
    assert [t["latency_ms"] for t in result["tasks"]] == [70, 105, 85, 70, 45]
    assert summary["root_latency_p50_ns"] == 70_000_000
    assert summary["root_latency_p95_ns"] == 105_000_000
    assert result == run_demo()


def test_hierarchy_and_recovered_errors_remain_visible():
    clock = SyntheticClock()
    tracer = Tracer(clock)
    run_task(tracer, clock, Scenario("retry", tool_failures=1))
    validate_spans(tracer.spans)
    root = next(s for s in tracer.spans if s.kind == "task")
    assert root.status == "OK" and root.task_success is True
    tools = [s for s in tracer.spans if s.kind == "tool"]
    assert [s.status for s in tools] == ["ERROR", "OK"]
    assert all(s.parent_span_id == root.span_id and s.trace_id == root.trace_id for s in tools)
    assert root.events == ["retry.scheduled", "evaluation.pass"]


@pytest.mark.parametrize("retries,failures,attempts,success", [
    (0, 1, 1, False), (1, 1, 2, True), (1, 9, 2, False), (3, 2, 3, True),
])
def test_retry_limits(retries, failures, attempts, success):
    clock = SyntheticClock()
    tracer = Tracer(clock)
    run_task(tracer, clock, Scenario("budget", tool_failures=failures), max_retries=retries)
    result = summarize(tracer.spans)
    assert result["tool_attempts"] == attempts
    assert result["successful_tasks"] == int(success)
    if not success:
        assert result["cost_per_success_usd"] is None
        assert result["operational_completions"] == 0


def test_semantic_failure_is_independent_of_operational_completion():
    clock = SyntheticClock()
    tracer = Tracer(clock)
    run_task(tracer, clock, Scenario("wrong", semantic_pass=False))
    result = summarize(tracer.spans)
    assert result["operational_completions"] == 1 and result["successful_tasks"] == 0
    assert result["tool_errors"] == 0 and result["cost_per_success_usd"] is None


def test_unknown_evaluation_is_not_silently_counted_as_failure_or_success():
    records = fixture_spans()
    root = next(s for s in records if s.kind == "task")
    root.task_success = None
    result = summarize(records)
    assert result["evaluated_tasks"] == 0 and result["evaluation_coverage"] == 0
    assert result["task_success_rate_among_evaluated"] is None
    assert result["cost_per_success_usd"] is None


def test_empty_population_and_no_tool_denominators():
    result = summarize([])
    assert result["task_attempts"] == 0 and result["cost_usd"] == "0"
    for key in ("cost_per_attempt_usd", "cost_per_success_usd", "tool_error_rate",
                "task_success_rate_among_evaluated", "root_latency_p95_ns"):
        assert result[key] is None
    tracer = Tracer()
    with tracer.span("task.only", "task") as root:
        root.task_success = True
    assert summarize(tracer.spans)["tool_error_rate"] is None


def test_error_payload_is_excluded_and_context_restored_after_failure():
    tracer = Tracer()
    with pytest.raises(ValueError):
        with tracer.span("task.error", "task"):
            with tracer.span("tool.read", "tool"):
                raise ValueError("secret@example.invalid bearer-secret")
    assert "secret" not in repr(tracer.spans)
    assert [s.status for s in tracer.spans] == ["ERROR", "ERROR"]
    with tracer.span("task.next", "task") as following:
        assert following.parent_span_id is None
    assert following.trace_id != tracer.spans[0].trace_id


def test_cancellation_is_recorded_and_propagated():
    tracer = Tracer()
    with pytest.raises(asyncio.CancelledError):
        with tracer.span("task.cancel", "task"):
            raise asyncio.CancelledError()
    assert tracer.spans[0].error_type == "CancelledError"
    with tracer.span("task.after", "task"):
        pass
    validate_spans(tracer.spans)


def test_context_isolation_for_interleaved_async_roots():
    tracer = Tracer()

    async def worker(label):
        with tracer.span(f"task.{label}", "task") as root:
            await asyncio.sleep(0)
            with tracer.span(f"tool.{label}", "tool") as child:
                await asyncio.sleep(0)
                assert child.parent_span_id == root.span_id
            root.task_success = True

    async def batch():
        await asyncio.gather(worker("a"), worker("b"))

    asyncio.run(batch())
    assert summarize(tracer.spans)["successful_tasks"] == 2
    assert len({s.trace_id for s in tracer.spans}) == 2


def test_separate_tracer_does_not_inherit_another_tracers_parent():
    first, second = Tracer(), Tracer()
    with first.span("task.first", "task") as root:
        with second.span("task.second", "task") as other:
            assert other.parent_span_id is None
        with first.span("tool.first", "tool") as child:
            assert child.parent_span_id == root.span_id
    validate_spans(first.spans)
    validate_spans(second.spans)


def test_stale_inherited_context_cannot_attach_to_finished_parent():
    tracer = Tracer()
    gate = asyncio.Event()

    async def late_child():
        await gate.wait()
        with tracer.span("tool.late", "tool"):
            pass

    async def batch():
        with tracer.span("task.early", "task"):
            child = asyncio.create_task(late_child())
        gate.set()
        with pytest.raises(ValueError, match="already closed"):
            await child

    asyncio.run(batch())


def test_overlapping_children_do_not_inflate_root_latency():
    records = (
        Span("t", "root", None, "task", "task", 0, 10, task_success=True),
        Span("t", "a", "root", "tool.a", "tool", 0, 8),
        Span("t", "b", "root", "tool.b", "tool", 2, 10),
    )
    assert sum(s.duration_ns for s in records[1:]) == 16
    assert summarize(records)["root_latency_p95_ns"] == 10


@pytest.mark.parametrize("mutation", [
    {"end_ns": None}, {"end_ns": -1}, {"start_ns": True},
    {"status": "UNKNOWN"}, {"kind": "unknown"},
    {"input_tokens": -1}, {"output_tokens": True},
    {"cost_usd": Decimal("NaN")}, {"cost_usd": Decimal("-1")}, {"cost_usd": 0.1},
    {"parent_span_id": "missing"}, {"trace_id": "foreign"},
    {"start_ns": 999_000_000, "end_ns": 999_000_001},
    {"task_success": True},
])
def test_invalid_model_records_are_rejected(mutation):
    records = list(fixture_spans())
    records[0] = replace(records[0], **mutation)
    with pytest.raises(ValueError):
        summarize(records)


def test_duplicates_missing_roots_parent_cycles_and_rollups_are_rejected():
    records = fixture_spans()
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*records, records[0]])
    with pytest.raises(ValueError, match="no task root"):
        summarize(records[:-1])
    root = next(s for s in records if s.kind == "task")
    root.cost_usd = Decimal("1")
    with pytest.raises(ValueError, match="direct charges"):
        summarize(records)
    cycle = [Span("t", "root", None, "task", "task", 0, 10),
             Span("t", "a", "b", "a", "internal", 0, 10),
             Span("t", "b", "a", "b", "internal", 0, 10)]
    with pytest.raises(ValueError, match="cycle"):
        summarize(cycle)


@pytest.mark.parametrize("value", [-1, True, 1.5, "1", None])
def test_invalid_counts_are_rejected(value):
    with pytest.raises(ValueError):
        Pricing().model_cost(value, 0)
    with pytest.raises(ValueError):
        Scenario("bad", tool_failures=value)
    with pytest.raises(ValueError):
        SyntheticClock().advance_ms(value)
    with pytest.raises(ValueError):
        run_task(Tracer(), SyntheticClock(), Scenario("bad"), max_retries=value)


@pytest.mark.parametrize("price", [Decimal("NaN"), Decimal("Infinity"), Decimal("-1"), 2.0])
def test_invalid_prices_are_rejected(price):
    with pytest.raises(ValueError):
        Pricing(input_per_million=price)


@pytest.mark.parametrize("probability", [0, -0.1, 1.1, float("nan"), True, "0.5"])
def test_invalid_quantile_probabilities_are_rejected(probability):
    with pytest.raises(ValueError):
        nearest_rank([1, 2], probability)


def test_quantile_definition_and_pricing_identity():
    assert nearest_rank([4, 1, 3, 2], 0.5) == 2
    assert nearest_rank([4, 1, 3, 2], 0.95) == 4
    assert nearest_rank([], 0.5) is None
    assert Pricing().model_cost(1000, 200) == Decimal("0.0036")
    with pytest.raises(ValueError):
        nearest_rank([1, None], 0.5)


def test_invalid_span_entry_does_not_corrupt_context():
    tracer = Tracer()
    with pytest.raises(ValueError):
        with tracer.span("orphan", "tool"):
            pass
    with tracer.span("task.valid", "task"):
        with pytest.raises(ValueError):
            with tracer.span("nested.task", "task"):
                pass
        with tracer.span("child"):
            pass
    validate_spans(tracer.spans)
