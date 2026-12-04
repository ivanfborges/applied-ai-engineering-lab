"""Validate complete local traces and aggregate direct charges exactly once."""

from dataclasses import dataclass
from decimal import Decimal
from math import ceil, isfinite
from typing import Iterable

from from_scratch import Span


def nonnegative_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Pricing:
    """Hypothetical USD prices, not a provider quotation."""

    input_per_million: Decimal = Decimal("2")
    output_per_million: Decimal = Decimal("8")
    tool_attempt: Decimal = Decimal("0.002")

    def __post_init__(self):
        for value in (self.input_per_million, self.output_per_million, self.tool_attempt):
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError("prices must be finite nonnegative Decimals")

    def model_cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        nonnegative_integer(input_tokens, "input_tokens")
        nonnegative_integer(output_tokens, "output_tokens")
        return (input_tokens * self.input_per_million
                + output_tokens * self.output_per_million) / Decimal(1_000_000)


def nearest_rank(values: Iterable[int], probability: float) -> int | None:
    """Empirical nearest-rank quantile; returns None for an empty population."""
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not isfinite(probability) or not 0 < probability <= 1):
        raise ValueError("probability must be in (0, 1]")
    population = list(values)
    for value in population:
        nonnegative_integer(value, "latency")
    ordered = sorted(population)
    return ordered[ceil(probability * len(ordered)) - 1] if ordered else None


def validate_spans(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Reject incomplete/duplicated trees rather than silently undercounting them.

    This checks records, not authenticity or whether an unobserved call occurred.
    One collection belongs to one tracer instance; IDs must not be merged across it.
    """
    records = tuple(spans)
    by_id = {s.span_id: s for s in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate span IDs")
    roots: dict[str, Span] = {}
    for span in records:
        if span.kind not in {"task", "model", "tool", "internal"}:
            raise ValueError("unknown span kind")
        if span.status not in {"OK", "ERROR"}:
            raise ValueError("unknown span status")
        nonnegative_integer(span.start_ns, "start_ns")
        nonnegative_integer(span.end_ns, "end_ns")
        if span.duration_ns < 0:
            raise ValueError("negative duration")
        nonnegative_integer(span.input_tokens, "input_tokens")
        nonnegative_integer(span.output_tokens, "output_tokens")
        if (not isinstance(span.cost_usd, Decimal)
                or not span.cost_usd.is_finite() or span.cost_usd < 0):
            raise ValueError("cost must be a finite nonnegative Decimal")
        if span.kind != "model" and (span.input_tokens or span.output_tokens):
            raise ValueError("tokens belong only to model spans")
        if span.kind not in {"model", "tool"} and span.cost_usd:
            raise ValueError("direct charges belong only to model/tool spans")
        if span.task_success is not None and type(span.task_success) is not bool:
            raise ValueError("task_success must be boolean or None")
        if span.kind != "task" and span.task_success is not None:
            raise ValueError("task outcomes belong only to root spans")
        if span.kind == "task":
            if span.parent_span_id is not None or span.trace_id in roots:
                raise ValueError("each trace needs exactly one task root")
            if span.status == "ERROR" and span.task_success is True:
                raise ValueError("an operationally failed task cannot succeed here")
            roots[span.trace_id] = span
        elif span.parent_span_id is None:
            raise ValueError("non-task spans need a parent")
    for span in records:
        if span.trace_id not in roots:
            raise ValueError("trace has no task root")
        visited = {span.span_id}
        child = span
        while child.parent_span_id is not None:
            parent = by_id.get(child.parent_span_id)
            if parent is None or parent.trace_id != child.trace_id:
                raise ValueError("missing parent or cross-trace parent")
            if parent.span_id in visited:
                raise ValueError("cycle in span hierarchy")
            if not parent.start_ns <= child.start_ns <= child.end_ns <= parent.end_ns:
                raise ValueError("child interval lies outside parent")
            visited.add(parent.span_id)
            child = parent
    return records


def summarize(spans: Iterable[Span]) -> dict:
    records = validate_spans(spans)
    tasks = [s for s in records if s.kind == "task"]
    tools = [s for s in records if s.kind == "tool"]
    evaluated = [s for s in tasks if s.task_success is not None]
    successes = sum(s.task_success is True for s in evaluated)
    total_cost = sum((s.cost_usd for s in records), Decimal(0))
    cost_per_success = (
        total_cost / successes if successes and len(evaluated) == len(tasks) else None
    )
    return {
        "task_attempts": len(tasks),
        "operational_completions": sum(s.status == "OK" for s in tasks),
        "evaluated_tasks": len(evaluated),
        "successful_tasks": successes,
        "task_success_rate_among_evaluated": successes / len(evaluated) if evaluated else None,
        "evaluation_coverage": len(evaluated) / len(tasks) if tasks else None,
        "tool_attempts": len(tools),
        "tool_errors": sum(s.status == "ERROR" for s in tools),
        "tool_error_rate": sum(s.status == "ERROR" for s in tools) / len(tools) if tools else None,
        "input_tokens": sum(s.input_tokens for s in records),
        "output_tokens": sum(s.output_tokens for s in records),
        "cost_usd": str(total_cost),
        "cost_per_attempt_usd": str(total_cost / len(tasks)) if tasks else None,
        "cost_per_success_usd": str(cost_per_success) if cost_per_success is not None else None,
        "root_latency_p50_ns": nearest_rank([s.duration_ns for s in tasks], 0.50),
        "root_latency_p95_ns": nearest_rank([s.duration_ns for s in tasks], 0.95),
    }
