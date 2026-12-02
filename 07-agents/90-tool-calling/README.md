# Day 90 — Tool Calling

How should an application handle a model's request to call a function?
A function schema describes a capability; the application must still validate
arguments, enforce permissions, call the selected implementation and validate
its result. This boundary matters for assistants querying business APIs,
retrieval systems and databases, even without an autonomous agent loop.

This study implements a small read-only dispatcher using **Pydantic v2** and
**HTTPX MockTransport**. Every process record, permission set and model proposal
is synthetic. No LLM, external server, credentials or real judicial data are used.

## Executable boundary

1. Validate a normalized envelope containing `call_id`, `name` and `arguments`.
2. Resolve the name through an explicit function registry.
3. Validate strict arguments and reject extra fields.
4. Check tool and process permissions from trusted application context.
5. Execute a fixed-destination GET with at most the configured total attempts.
6. Check the response schema and requested process ID before returning a result
   correlated with `call_id`.

Unknown tools, malformed arguments and forbidden resources cause zero HTTP
requests. Selected transient failures can retry; 403, 404, 429, redirects and
invalid output terminate immediately. Schema validity does not establish that
the requested process was the one the user intended.

## Files and execution

- [example.py](example.py): schema generation, dispatcher, offline API fixture,
  four demonstration calls and a paired retry-budget experiment.
- [notes.md](notes.md): lifecycle, reliability assumptions, failure policy and
  dated experiment evidence with pending interpretation.
- [tests/test_tool_calling.py](tests/test_tool_calling.py): validation, access,
  response binding, HTTP failures, retry limits and CLI integration.
- [interview_questions.md](interview_questions.md): design questions and answers.
- [references.md](references.md): official documentation and source boundaries.

From the repository root, use Python 3.11+ in an isolated environment:

```powershell
python -m pip install -e ".[dev,agents]"
python 07-agents/90-tool-calling/example.py
python 07-agents/90-tool-calling/example.py --schema
python 07-agents/90-tool-calling/example.py --experiment
python scripts/validate_repo.py tests --scope 07-agents/90-tool-calling
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Dependency bounds are centralized in [pyproject.toml](../../pyproject.toml).
The demo returns one successful result after a synthetic 503, then
`invalid_arguments`, `forbidden` and `unknown_tool`. The API trace contains
`[12345, 12345]`. The executed record is in [the notes](notes.md#executed-synthetic-study--2026-12-02).
These analytical commands print JSON to stdout and create no result files.

## Interactive visual learning lab

The separate [visual laboratory guide](VISUAL_LAB.md) connects schemas,
application gates, retry assumptions, idempotency and operational trade-offs
through 12 groups of animations, figures, offline Plotly HTMLs and execution
tables. [visualize_tool_calling.py](visualize_tool_calling.py) is the executable
entry point; [tool_calling_simulation.py](tool_calling_simulation.py) contains its
testable mechanisms. See [numerical tests](tests/test_visual_simulation.py) and
[real temporary-export tests](tests/test_visual_exports.py).

```powershell
python 07-agents/90-tool-calling/visualize_tool_calling.py --all --quick
python 07-agents/90-tool-calling/visualize_tool_calling.py --all --seed 42 --trials 10000
python 07-agents/90-tool-calling/visualize_tool_calling.py --only authorization --show
```

All generated visual artifacts remain ignored under `outputs/`. The guide
recommends four preview candidates for author review; none is embedded or
selected for versioning. Synthetic numerical observations and browser checks
are documented separately from the original analytical study.

## Scope and takeaways

The public tool schema is provider-neutral. A provider adapter must normalize
its own request format and preserve correlation IDs; JSON argument strings must
be parsed before this dispatcher accepts them. Provider schema subsets and
automatic SDK execution require separate integration review.

Permissions are supplied by the demo, not derived through authentication.
The mock uses real HTTPX request/response objects but exercises no sockets,
TLS, real timeout duration or remote authorization. In the analytical demo, retry delays, jitter,
`Retry-After`, global deadlines, idempotent writes, audit persistence and agent
loop budgets are not implemented. The one-second timeout parameter is not an
end-to-end deadline. Do not reuse this educational dispatcher as a production
execution service. The visual lab separately models backoff, deadlines and
idempotency using synthetic clocks and in-memory state; it does not implement
these as production controls in the analytical dispatcher.

The central takeaways are that authorization belongs to the application,
retries need an operation-specific policy, and even validated output is evidence
to interpret rather than a new instruction source. Local checks establish the
tested contracts; **author review required** for interpretations and conclusions.

[Module index](../README.md) · [Previous: agent fundamentals](../89-ai-agent-fundamentals/)
