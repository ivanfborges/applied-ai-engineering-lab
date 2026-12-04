# Visual lab execution record — December 3, 2026

Executed by the AI coding assistant on Windows with stable Python 3.11.14.
This record is separate from the original [five-scenario analytical run](experiments.md).
**All interpretation candidates and proposed preview selections require author review.**

## Hypotheses and executed configuration

The lab tests five linked hypotheses within its declared synthetic models:

1. Root duration and dependency critical-path duration agree, while summed
   concurrent tool work can exceed elapsed time.
2. Retaining all attempts exposes spending and errors that the final task
   outcome alone conceals.
3. Full-history input accounting follows its arithmetic-series identity;
   summarization has additional model-call input/output costs.
4. Independent retry/required-step Monte Carlo observations agree with their
   mathematical expectations within declared simulation uncertainty; persistent
   outages do not gain the same reliability from repeated attempts.
5. Outcome-enriched retention distorts naive population rates; known positive
   inclusion probabilities allow a weighted ratio estimate with finite-sample error.

Executed command from the repository root:

```powershell
$py = ".local/environments/n09-full-2026-11-13/Scripts/python.exe"
& $py 07-agents/98-agent-observability/run_lab.py --all --quick
```

Seed 98; quick render configuration 960×600, 36 frames and 12 configured fps.
There are 2,000 matched tasks per latency/dashboard configuration, a separate
10,000-task sampling population, 48 Pareto configurations with 80 matched tasks
each, and 20,000 Monte Carlo trials per cell. Each run's `run.json` records exact
versions, sample sizes, source hashes where available and artifact hashes.
UTC run IDs can fall on December 4 while the author's São Paulo date is December 3.

Environment: NumPy 2.4.6, pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0,
Plotly 6.9.0, NetworkX 3.6.1, OpenTelemetry SDK 1.45.3 and pytest 9.2.0.
The optional `agents` extra now declares the SDK; no external inference service,
cloud account or collector was used.

## Obtained simulation results

| Configuration | Tasks | Operational completion | Overall task success | Mean virtual ms | P95 virtual ms | Hypothetical USD / success |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | 2,000 | 78.55% | 74.65% | 1,518.67 | 3,275.56 | 0.030462 |
| Higher retry | 2,000 | 85.35% | 80.75% | 1,818.35 | 3,848.65 | 0.032878 |
| Human assisted | 2,000 | 99.85% | 96.50% | 3,125.73 | 7,419.08 | 0.076300 |

The higher-retry configuration also has a different tool-failure probability
than balanced. This table is **not** an isolated causal estimate of increasing
the retry limit. Human correction is assumed successful; 617 of its successful
tasks required simulated human help, while 1,313 succeeded automatically.

For the explicit scheduling fixtures, sequential/parallel/slow/retry/contention
root durations were 750/390/930/550/870 virtual ms. The ideal parallel example
has 720 ms of summed tool work but only 390 ms of elapsed time including
dispatch/join. DAG longest paths reproduce these root intervals.

The 48-configuration finite landscape contained seven three-objective Pareto
points and zero configurations with undefined cost per success in this run.
This is conditional on 80 tasks per configuration and hypothetical quality/prices.

Across the independent retry cells, maximum absolute success deviation from
theory was 0.00685. Across the required-step reliability cells it was 0.0104131.
Tests compare every cell with six declared standard errors plus one-trial
discretization tolerance; mathematical expectations were not fitted to results.
The rendered markers use ±2 SE for illustration, not simultaneous-coverage guarantees.

The 10,000-task sampling population's true failure rate was 24.74%:

| Retention | Retained traces | Naive failure rate | IPW ratio estimate |
|---|---:|---:|---:|
| Uniform head | 990 | 24.7475% | 24.7475% |
| Error enriched | 3,219 | 76.8562% | 24.9295% |
| Slow enriched | 1,880 | 22.0213% | 24.3367% |
| Cost enriched | 1,895 | 20.4222% | 24.1039% |

The weighted estimates are realized ratio estimates, not exact recovery or
unbiasedness guarantees. Browser controls use a different deterministic draw
function and therefore can retain different traces from the Python table.

## Generated artifacts and execution history

The first `--all --quick` run completed all eleven groups: nine GIFs, nine PNGs,
twelve interactive HTML reports and a local index. CSV populations, Monte Carlo
tables, landscape rows, demonstration traces and real SDK spans were also saved.
All outputs remain ignored. The non-quick 120-frame/large-sample profile has
not been executed.

A report-only refresh copied a completed run into a new directory and rebuilt
HTML from its saved data; it preserved the original files and numerical results.
The source includes `--refresh-html <completed-run-folder>` for this operation.
Source artifact hashes are checked before copying. It never rerenders GIFs or
claims a new stochastic experiment occurred.

An initial browser check exposed an exact-end floating-point comparison and
HTML integer-step anchoring that could prevent ordinary numeric input values
from triggering updates. Both were corrected. Parallel Gantt exports were also
improved to place independent tools on separate lanes rather than overlapping
their bars. A new complete quick run is used for the final review, preserving
the earlier run and report-only refresh as historical execution records. Final
reviewed reports are in `outputs/run-20261204T013334025700Z/`, a report-only
refresh of `run-20261204T012813714897Z`. The seven CSV hashes and numerical
summaries match the first complete quick run exactly. HTML refreshes record
their renderer/JavaScript hashes separately from simulation provenance.

The first numerical test run found an empty-sample NumPy dtype issue in the
weighted estimator; empty matching vectors now return `None`. Installation
initially encountered local-cache access and sandbox networking restrictions;
the SDK was then installed in the isolated environment using an allowed
repository-local cache. The first browser launch required access to the local
browser daemon outside the workspace; the approved local launch succeeded.

## Executed verification

The final topic suite passed **104 tests**: 44 simulator/SDK/statistical/parity
cases, the original 47 analytical cases and 13 real-export/refresh checks.
There were no skips or warnings. The existing Day 90 analytical regression
also passed 54 tests after adding the SDK dependency. Offline dependency checking
reported all 106 installed packages compatible. JavaScript syntax passed with
`node --check`.

Repository-wide parsing passed for 774 public Python files. The internal-link
check passed for 3,030 links across 457 Markdown files; `git diff --check`
reported no whitespace errors. These are local checks, not a remote CI run.

The Playwright CLI audit completed **44 checks** across all twelve interactive
reports in Chrome 158.0.8127.108 on Windows. It exercised task/time selectors,
context fragmentation, scheduling, token-price controls, a latency SLO, retry
surface units, zero-success cost, Pareto quality constraints, real mouse-driven
3D rotation, weighted sampling, semantic-failure inspection and dashboard
configuration/sample/trace/financial selectors. A 430×900 dashboard check
confirmed visible selectors; the main viewport was 1440×1000.

The completed audit recorded zero JavaScript/console errors and zero external
HTTP requests; HTTP requests were blocked during the audit. Four Canvas2D
readback-performance warnings occurred. Chrome used software WebGL
(SwiftShader). An earlier rotation assertion targeted a zero-height Plotly
container; DOM inspection identified the actual canvas, and the corrected
mouse test passed. This is not native-GPU performance, cross-browser coverage,
complete mobile validation, GitHub rendering or an accessibility audit.

All nine GIFs were decoded. Eight contain 36 distinct frames; context growth
contains 20 distinct iteration states, with repeated configured frames coalesced
by Pillow. Every GIF is 960×600 with an observed 2,880 ms loop. The 12 fps
configuration is quantized by GIF timing. Representative frames from the trace,
parallel, context and sampling animations and selected full PNGs were inspected.

## Review candidates and limits

Four inspected candidates, pending **author selection**, total 1,317,082 bytes:

- `agent_trace_waterfall.gif`: one recovered outcome can retain a failed tool span.
- `sequential_vs_parallel.gif`: independent tool lanes explain elapsed time versus total work.
- `token_consumption_comparison.png`: context policies, summary overhead and cumulative accounting.
- `sampling_comparison.png`: an error-enriched debugging sample distorts naive rates.

| Candidate | Bytes | SHA-256 prefix |
|---|---:|---|
| `agent_trace_waterfall.gif` | 736,178 | `83d485fac4368883` |
| `sequential_vs_parallel.gif` | 404,984 | `96f942e008f1ac41` |
| `token_consumption_comparison.png` | 102,261 | `543ef42633e307c5` |
| `sampling_comparison.png` | 73,659 | `2b5bd1ba756a9d51` |

No candidate has been allowlisted or linked as a public preview. Full galleries
and HTML runtimes remain local. Root READMEs and the module's prior analytical
evidence summaries are deliberately left as they were at the start of this
visual request; the request reserves root updates until author review/selection.

The traces, model usage, quality and costs are synthetic; service latency is
virtual. SDK durations measure local trivial work/overhead only and may be zero
at the available timestamp resolution. No real model, human reviewer, API,
distributed deployment, invoice reconciliation, Linux CI or production service
was evaluated. Numerical checks and browser behavior do not approve the
interpretations on the author's behalf.
