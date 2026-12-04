# Primary references

Consulted December 3, 2026. The local implementation deliberately uses its own
small schema; it is not an SDK integration or a semantic-convention conformance test.

- [OpenTelemetry: traces](https://opentelemetry.io/docs/concepts/signals/traces/)
  — spans, parents, events, links and SDK statuses. The default SDK status is
  `Unset`; this teaching tracer uses an explicit local `OK` default.
- [OpenTelemetry: sampling](https://opentelemetry.io/docs/concepts/sampling/)
  — head/tail selection and the operational cost of tail sampling.
- [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai)
  — maintained GenAI vocabulary. The previous
  [semantic-conventions page](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
  points to this separate repository; check versions before integrating it.
- [Python 3.11: contextvars](https://docs.python.org/3.11/library/contextvars.html)
  — context-local state, tokens, restoration and asyncio support.
- [Python 3.11: time.perf_counter_ns](https://docs.python.org/3.11/library/time.html#time.perf_counter_ns)
  — monotonic high-resolution elapsed-time measurement.
- [Python 3.11: decimal](https://docs.python.org/3.11/library/decimal.html)
  — decimal arithmetic for declared accounting inputs.

No public dataset is used. Scenario labels, token counts, logical durations and
prices are constructed specifically for the educational example.

## Visual lab integration

- [OpenTelemetry Python instrumentation](https://opentelemetry.io/docs/languages/python/instrumentation/)
  — SDK setup, spans and context usage for the local in-memory demonstration.
- [OpenTelemetry Python trace export API](https://opentelemetry-python.readthedocs.io/en/latest/sdk/trace.export.html)
  — span processors/exporter lifecycle. No remote exporter is configured here.

Cloud Trace, LangSmith and Langfuse are potential future backend destinations,
not implemented integrations. A production integration needs supported SDK/export
configuration, propagation across actual service boundaries, access/retention
policy, payload minimization and independent evaluation.
