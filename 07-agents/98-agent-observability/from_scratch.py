"""Small process-local tracer; deliberately not an OpenTelemetry implementation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import count
import json
from time import perf_counter_ns
from typing import Callable, Iterator


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int | None = None
    status: str = "OK"
    error_type: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    task_success: bool | None = None
    events: list[str] = field(default_factory=list)

    @property
    def duration_ns(self) -> int:
        if self.end_ns is None:
            raise ValueError("span has not finished")
        return self.end_ns - self.start_ns


# Include the tracer owner so independent tracer instances cannot share parents.
_active: ContextVar[tuple[object, Span] | None] = ContextVar("day98_active", default=None)


class Tracer:
    """Context-local nesting with an in-memory, completion-ordered span collection.

    IDs are deterministic within one instance and are not globally unique or
    W3C identifiers. Callers must treat returned spans as trusted mutable records.
    Keep each trace's parent open until all its child tasks finish.
    """

    def __init__(self, clock: Callable[[], int] = perf_counter_ns):
        self._clock = clock
        self._ids = count(1)
        self._finished: list[Span] = []

    @property
    def spans(self) -> tuple[Span, ...]:
        return tuple(self._finished)

    @contextmanager
    def span(self, name: str, kind: str = "internal") -> Iterator[Span]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("span name must be nonempty")
        if kind not in {"task", "model", "tool", "internal"}:
            raise ValueError("unknown span kind")
        context = _active.get()
        parent = context[1] if context is not None and context[0] is self else None
        if parent is not None and parent.end_ns is not None:
            raise ValueError("parent span already closed")
        if (parent is None) != (kind == "task"):
            raise ValueError("a task must be a root; all other spans need a parent")
        span_id = f"s{next(self._ids):04d}"
        span = Span(
            trace_id=parent.trace_id if parent else f"t{span_id[1:]}",
            span_id=span_id,
            parent_span_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            start_ns=self._clock(),
        )
        token = _active.set((self, span))
        try:
            yield span
        except BaseException as exc:
            # Preserve cancellation/interrupts too, without storing payloads or messages.
            span.status = "ERROR"
            span.error_type = type(exc).__name__
            span.events.append("operation.error")
            raise
        finally:
            try:
                span.end_ns = self._clock()
                self._finished.append(span)
            finally:
                _active.reset(token)


class SyntheticClock:
    """Logical nanoseconds for deterministic sequential fixtures, not real latency."""

    def __init__(self):
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, milliseconds: int) -> None:
        if type(milliseconds) is not int or milliseconds < 0:
            raise ValueError("milliseconds must be a nonnegative integer")
        self.now_ns += milliseconds * 1_000_000


def main() -> None:
    tracer = Tracer()
    with tracer.span("task.demo", "task") as task:
        try:
            with tracer.span("tool.lookup", "tool"):
                raise TimeoutError("this message is intentionally not recorded")
        except TimeoutError:
            task.events.append("retry.scheduled")
        with tracer.span("tool.lookup", "tool"):
            pass
        task.task_success = True
    print(json.dumps({
        "duration_source": "local perf_counter_ns; instrumentation overhead only",
        "spans": [
            {"trace_id": s.trace_id, "span_id": s.span_id,
             "parent_span_id": s.parent_span_id, "name": s.name,
             "status": s.status, "error_type": s.error_type,
             "duration_ns": s.duration_ns, "events": s.events}
            for s in tracer.spans
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
