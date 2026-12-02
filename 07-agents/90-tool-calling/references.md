# References and evidence boundaries

Official documentation consulted on 2026-12-02:

- [Gemini API: function calling](https://ai.google.dev/gemini-api/docs/function-calling):
  capability declarations and the proposal/execution/result lifecycle. The local
  code does not call Gemini or claim compatibility with its current wire format.
- [Pydantic: strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/):
  explicit strict validation rather than default coercion. This study validates
  Python dictionaries, not every JSON-specific type rule.
- [Pydantic: JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/):
  generating the argument contract with `model_json_schema()`.
- [HTTPX: transports](https://www.python-httpx.org/advanced/transports/#mock-transports):
  in-process handler integration through `MockTransport`. It supplies deterministic
  HTTP objects without sending network requests.

Data provenance: fictional process IDs, statuses, access sets, proposed calls and
failure schedules are authored in [example.py](example.py). There is no external
dataset or real judicial record. Numerical reliability examples in the notes
are algebra under stated hypothetical assumptions, not cited benchmark results.

Additional official references for the visual lab:

- [Plotly: standalone HTML export](https://plotly.com/python/interactive-html-export/):
  inline JavaScript for self-contained offline figures.
- [Plotly: dropdown controls](https://plotly.com/python/dropdowns/): local updates
  of predefined conditional reliability scenarios.
- [Matplotlib: PillowWriter](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html):
  GIF export without an FFmpeg requirement.

The visual lab's probability distributions, routing labels, outage schedules,
latencies, account units and cost units are synthetic and originate in
[tool_calling_simulation.py](tool_calling_simulation.py). See
[the visual guide](VISUAL_LAB.md) for assumptions and separately dated evidence.

Dependency ranges live in [pyproject.toml](../../pyproject.toml); exact versions
used for the local run are recorded with its [evidence](notes.md#executed-synthetic-study--2026-12-02).
