# Day 98 — Agent Observability

**How can a task finish without exceptions, yet fail its objective or become
expensive through retries?** Observability connects the final outcome to the
model calls, tool attempts, errors, waiting and resource usage that preceded it.
This is useful when diagnosing agent regressions, attributing spending or
investigating a slow task after a prompt, tool or deployment change.

This study builds a small tracer and a deterministic, instrumented workflow.
It separates **operational completion**, **evaluated task success** and
**tool-attempt errors**. The example uses five constructed scenarios, synthetic
token usage, hypothetical USD prices and a logical clock. It makes no network
requests and needs no model, credentials or external dataset.

## What the example makes observable

| Signal | Recorded evidence | Interpretation boundary |
|---|---|---|
| Trace and spans | One task root, shared trace ID, parent IDs and operation intervals | Local hierarchy; no distributed propagation |
| Tool calls | One span and direct charge per attempt, including timeouts | A recovered task keeps its failed attempt |
| Model usage | Input/output counts and direct cost on every model-call span | Counts are scripted; failed-call usage is assumed known |
| Latency | Root duration and nearest-rank P50/P95 | Example times are simulated, not measured inference latency |
| Errors and events | Exception class and fixed retry/evaluation codes | No exception message, prompt, document or response body |
| Task outcome | Independent scripted evaluation label, possibly unknown | Exception-free execution does not establish answer quality |

The [executed fixture record](experiments.md) reports two evaluated successes,
three operational completions and three failed attempts out of seven tool
attempts. Total hypothetical spending is **USD 0.0608**; cost per successful
task is **USD 0.0304**, including spending on all failed tasks. These values
are fixture diagnostics. **Interpretation review by the author remains pending.**

## Run from the repository root

Python 3.11+; the analytical runtime uses only the standard library. Its tests require pytest
from the canonical repository `dev` extra, installed with
`python -m pip install -e ".[dev]"` when needed.

```powershell
python 07-agents/98-agent-observability/example.py
python 07-agents/98-agent-observability/from_scratch.py
python scripts/validate_repo.py tests --scope 07-agents/98-agent-observability/tests/test_observability.py
```

That is the analytical-only check. The **complete topic suite** also exercises
the visual simulator, real local OpenTelemetry SDK, JavaScript parity and exports.
It requires the `agents` extra and **Node.js on PATH**, not just pytest:

```powershell
python -m pip install -e ".[dev,agents]"  # Explicit setup only when needed.
node --version
python scripts/validate_repo.py tests --scope 07-agents/98-agent-observability
```

Tests use local mocks and in-memory export, without credentials or network calls.
See the [daily validation map](../../docs/validation.md#daily-agents-checks)
to choose a proportional scope; analytical-only success is not full-topic coverage.

`example.py` prints JSON with configuration, summary, per-task outcomes and
every span. IDs, timings and totals are deterministic within each fresh run.
`from_scratch.py` demonstrates a real monotonic clock and exception recovery;
its durations vary and measure local instrumentation overhead around trivial
operations. Neither command creates files. Optional redirected telemetry belongs
in an ignored `outputs/` directory; no generated assets are selected for publication.

## Interactive visual learning lab

The separate [visual lab guide](VISUAL_LAB.md) connects eleven experiments to
one virtual-time execution model: animated trace waterfalls, service context,
dependency scheduling, token growth, latency tails, retries, cost attribution,
three-objective Pareto configurations, sampling bias, semantic outcomes and an
interactive dashboard. HTML exports bundle Plotly and work locally offline.

```powershell
python -m pip install -e ".[dev,agents]"
python 07-agents/98-agent-observability/run_lab.py --all --quick
python 07-agents/98-agent-observability/run_lab.py --experiment tokens --experiment pareto --no-gifs
python 07-agents/98-agent-observability/otel_demo.py
```

The [run entrypoint](run_lab.py) creates a new dated folder under ignored
`outputs/` and prints its path. Open its `index.html` locally. It never overwrites
a completed run. `--seed`, `--frames`, `--fps`, `--output-dir` and `--show` control
reproduction and presentation. The default complete profile uses 120 frames;
quick mode uses 36 frames and smaller task/configuration samples.

The [shared simulator](simulator.py) and [analysis functions](lab_analysis.py)
generate telemetry and statistics; [visualizations.py](visualizations.py) and
[lab_interactions.js](lab_interactions.js) render it. [Simulator tests](tests/test_lab_simulator.py)
cover invariants and Python/JavaScript parity; [export tests](tests/test_visual_exports.py)
generate real PNGs, GIFs and offline HTMLs in temporary directories. Node.js is
required for the parity test, as in the repository's full validation contract.

[otel_demo.py](otel_demo.py) additionally creates real SDK spans, passes a W3C
carrier across an isolated local context and exports to memory. Its timestamps
measure trivial local operations and SDK overhead, not remote inference. No
network service is started. The [visual run record](VISUAL_RESULTS.md) distinguishes
executed evidence, limitations and preview candidates awaiting author selection.
Complete exports remain ignored; no preview has been promoted to a public asset.

## Files and reading path

- [from_scratch.py](from_scratch.py): context manager, `ContextVar`, monotonic clock, retained errors and deterministic local IDs.
- [observability.py](observability.py): validated span trees, Decimal cost arithmetic, denominator policies and root-latency quantiles.
- [example.py](example.py): bounded synthetic workflow, failed model usage and independent evaluation control.
- [tests/test_observability.py](tests/test_observability.py): hierarchy, async context isolation, cancellation, retry budgets, accounting and invalid records.
- [notes.md](notes.md): formulas, sampling bias, privacy, instrumentation trade-offs and proposed follow-up experiments.
- [experiments.md](experiments.md): dated configuration, executed results and interpretation candidates.
- [interview_questions.md](interview_questions.md) and [references.md](references.md): focused interview preparation and primary sources.

The [tool-calling study](../90-tool-calling/) explains execution boundaries;
[agent memory](../94-agent-memory/) explains context management;
[safety and guardrails](../97-agents-safety/) explains independent authorization.
Recording an unsafe action cannot prevent it.

## Design limits and takeaways

The tracer is an educational mechanism, not an OpenTelemetry SDK replacement.
Its schema and `OK`/`ERROR` statuses are local conventions. There is no exporter,
collector, metrics backend, sampling, distributed context, durable storage or
billing reconciliation. Production instrumentation should use a maintained SDK
and the [OpenTelemetry trace model](https://opentelemetry.io/docs/concepts/signals/traces/).
The analytical tracer remains separate from the small real SDK demonstration
in the visual lab; neither is a distributed service deployment.

Complete local trees are validated before aggregation. This detects missing
parents and duplicate IDs, but cannot detect a call that was never instrumented.
Span records and names are trusted inputs; omitting payloads in the fixture is
not a general redaction system. Keep real secrets and personal data out of them.
The collector is process-local, unbounded and not designed for threaded services.

Root latency, summed work and business outcome answer different questions.
Count direct charges once; retain failed attempts; report evaluation coverage;
leave undefined ratios as `None`. Five scripted tasks cannot estimate production
reliability, model quality, tail latency or the value of a retry policy.
