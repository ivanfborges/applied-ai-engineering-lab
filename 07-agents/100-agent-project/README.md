# Day 100 — Practical Agent Project

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

Can a small tool-using controller recover from an inventory failure without
silently returning invalid or stale evidence? This project integrates proposal
validation, read permissions, result acceptance, structured logging and bounded
fallback in a standard-library Python implementation.

All inventory records and failures are **synthetic**. The policy deterministically
proposes `lookup_live`; observations determine whether the runtime selects
`lookup_cache` or stops. This is a controlled workflow and an educational agent
runtime baseline, not evidence of LLM reasoning or autonomous planning.

## Execution contract

1. Validate an exact ASCII `SKU-NNN` request and an exact tool/argument envelope.
   Bind the proposed SKU to the request. Reject unknown tools and extra fields.
2. Check application-supplied SKU and tool permissions before each read.
3. Execute at most one primary read and one fallback read. Failed attempts count.
4. Accept only a matching SKU, a non-negative integer quantity (including zero),
   an aware observation timestamp and an age within the configured inclusive limit.
   Future timestamps fail. The same age gate applies to both sources.
5. Select fallback after timeout, explicit service unavailability, missing record
   or result rejection. A permission denial stops execution. Unexpected exceptions
   receive a terminal failure event and propagate.

The cache response remains visibly `degraded` even when accepted. A missing record
never implies zero stock. `escalated` means the runtime stopped for review; it
does not mean a person was notified. `budget_exhausted` is a separate terminal
status. Every ordinary outcome contains exactly one terminal event and no
inventory data unless evidence passed validation.

## Run from the repository root

Python 3.11+ is sufficient for the example; tests use the canonical `dev` extra:

```powershell
python -m pip install -e ".[dev]"
python 07-agents/100-agent-project/example.py --logs
python 07-agents/100-agent-project/example.py --freshness-study
python scripts/validate_repo.py tests --scope 07-agents/100-agent-project
```

`--logs` emits JSON events to stderr; the result JSON goes to stdout. Logs contain
trace IDs, event sequence, tool names, attempt counts, fixed failure categories
and terminal status. They omit raw requests, tool payloads and exception messages.
UUIDs and measured local span durations vary across runs; business outcomes and
the five-case freshness diagnostic are deterministic. The controller records
monotonic root/child spans; it makes no token or monetary measurements. The
separate visual simulator models latency and unit costs explicitly.

Use `--output 07-agents/100-agent-project/outputs/run.json` for an optional ignored
export. The script resolves that path against the current working directory.
The documented execution commands do not need credentials or network services.

## Constructed cases

| Request | Primary evidence | Fallback evidence | Default outcome |
|---|---|---|---|
| `SKU-001` | 25 units, age 0 s | Not called | `success` |
| `SKU-002` | Simulated timeout | 12 units, age 60 s | `degraded` |
| `SKU-003` | Invalid quantity -10 | 8 units, age 900 s | `escalated` |
| `SKU-999` | Missing | Missing | `escalated` |
| `invalid` | Not executed | Not executed | `rejected` |

These cases were executed locally; see the dated [experiment record](experiments.md).
The freshness diagnostic repeats them at four acceptance thresholds. It measures
policy acceptance on designed fixtures, not inventory truth or service reliability.
Implementation and local checks are separate from **author interpretation review,
which remains required**.

## Interactive engineering laboratory

The separate [visual laboratory](VISUAL_LAB.md) adds nine runtime scenarios,
event-driven architecture/FSM animations, measured local waterfalls, analytical
reliability surfaces, paired Monte Carlo evaluation, validation ablations,
shared-outage analysis and simulated cost/latency trade-offs.

```powershell
python 07-agents/100-agent-project/experiments.py --tasks 10000 --seed 100
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72
python 07-agents/100-agent-project/visualize.py --quick --visual agent_architecture
python -m streamlit run 07-agents/100-agent-project/dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The four inspected previews below are intentional public candidates; all full
runs, CSVs, standalone HTMLs and other animations remain ignored. Their hashes
and source runs are captured in the [preview manifest](assets/preview_manifest.json).

![Actual event-driven primary, recovery, escalation and rejection paths](assets/agent_architecture.gif)

![Analytical reliability and absolute fallback improvement](assets/reliability_heatmap.png)

![Locally measured monotonic spans for synthetic timeout recovery](assets/execution_trace_waterfall.png)

![Paired synthetic validation ablations separate acceptance from correctness](assets/validation_ablation.png)

The [visual results](VISUAL_RESULTS.md) record the executed 10,000-task workload,
uncertainty, assumptions and review candidates. The [guide](VISUAL_LAB.md)
defines metrics and denominators and provides Windows/Linux setup, CLI controls
and the complete output inventory. The analytical heatmap's conditional identity
is not the full simulator's correctness model.

## Files and study path

- [inventory_agent.py](inventory_agent.py): reusable controller, contracts and events.
- [example.py](example.py): fictional source adapters, five cases and threshold diagnostic.
- [scenarios.py](scenarios.py): nine runtime scenarios shared by dashboard and exports.
- [lab_models.py](lab_models.py), [experiments.py](experiments.py): shared synthetic
  workloads, oracle evaluation, mathematical expectations and CSV/JSON export.
- [visualize.py](visualize.py): bounded PNG/GIF/standalone Plotly generation.
- [dashboard.py](dashboard.py): six-view local Streamlit explorer with applied configuration and downloads.
- [tests/test_inventory_agent.py](tests/test_inventory_agent.py): denial, validation,
  age boundaries, fallback, budgets and logging invariants.
- [tests/test_lab_models.py](tests/test_lab_models.py), [tests/test_lab_exports.py](tests/test_lab_exports.py):
  span trees, mathematical agreement, paired metrics, real temporary exports and dashboard smoke tests.
- [notes.md](notes.md): state transitions, conditional reliability model and trade-offs.
- [experiments.md](experiments.md): executed configuration, results and review candidates.
- [interview_questions.md](interview_questions.md): design questions tied to this project.
- [references.md](references.md): primary Python references and related module studies.

Read the controller's `run` method after the overview, then inspect one timeout
trace and one rejected result. A second from-scratch implementation or notebook
would duplicate the same mechanism.

## Boundaries and takeaways

The application owns execution permission, fallback eligibility and acceptance.
Schema validity alone does not establish freshness or task identity. Returning
some response is different from returning acceptable evidence; cache age must
remain visible. A bounded fallback can improve accepted completion on a fixture
while accepting older evidence.

The access context is a trusted in-process fixture, not authentication or tenant
isolation. Provenance identifies the dispatched adapter, not a cryptographically
verified source. Observation timestamps are source claims. There is no real API,
enforced network deadline, retry/backoff scheduler, durable state, distributed
tracing, reservation or purchase operation, human-support integration, LLM or
production validation. Structural/freshness gates can still accept a wrong but
well-formed quantity; the simulator includes such hidden errors. A quantity is
a snapshot, not a guarantee that stock can be reserved. Proposed further
experiments are distinguished from the executed visual diagnostics in [notes.md](notes.md).
