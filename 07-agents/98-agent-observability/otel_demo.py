"""Real SDK spans and W3C carrier propagation; in-memory export only."""

import json


def run_otel_demo() -> dict:
    try:
        from opentelemetry import context, trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.trace import Status, StatusCode
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    except ImportError as exc:
        raise RuntimeError('Install the canonical extras: python -m pip install -e ".[dev,agents]"') from exc
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("day98-local-demo", "1.0")
    propagator = TraceContextTextMapPropagator()
    carriers = []
    with tracer.start_as_current_span("agent.request") as root:
        root.set_attribute("lab.data_source", "synthetic")
        with tracer.start_as_current_span("llm.plan") as span:
            span.set_attribute("lab.input_tokens", 1000)
            span.set_attribute("lab.output_tokens", 200)
        carrier: dict[str, str] = {}
        propagator.inject(carrier)
        carriers.append(carrier)
        # Empty local context models a receiving process; only the carrier is passed.
        token = context.attach(context.Context())
        try:
            extracted = propagator.extract(carrier)
            with tracer.start_as_current_span("retrieval.remote", context=extracted):
                with tracer.start_as_current_span("database.search"):
                    sum(range(100))
            with tracer.start_as_current_span("tool.missing_context"):
                pass
        finally:
            context.detach(token)
        with tracer.start_as_current_span("tool.attempt") as attempt:
            attempt.set_status(Status(StatusCode.ERROR))
            attempt.set_attribute("error.type", "SyntheticTimeout")
            # A fixed event avoids automatically exporting exception messages.
            attempt.add_event("tool.timeout")
        with tracer.start_as_current_span("tool.retry"):
            pass
        root.set_attribute("lab.task_success", True)
        root.set_status(Status(StatusCode.OK))
    provider.force_flush()
    finished = exporter.get_finished_spans()
    result = {
        "duration_source": "actual local SDK timestamps; trivial mock operation/instrumentation overhead",
        "tokens_source": "synthetic counts; not measured model usage",
        "propagated_carrier": carriers[0],
        "spans": [{"name": s.name, "trace_id": format(s.context.trace_id, "032x"),
                   "span_id": format(s.context.span_id, "016x"),
                   "parent_span_id": format(s.parent.span_id, "016x") if s.parent else None,
                   "duration_ms": (s.end_time - s.start_time) / 1e6,
                   "status": s.status.status_code.name,
                   "attributes": dict(s.attributes),
                   "events": [e.name for e in s.events]} for s in finished],
    }
    provider.shutdown()
    return result


if __name__ == "__main__":
    print(json.dumps(run_otel_demo(), indent=2))
