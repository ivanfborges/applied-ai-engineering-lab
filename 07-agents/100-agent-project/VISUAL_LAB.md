# Day 100 visual laboratory

This separate phase connects **recorded controller behavior**, **analytical
identities** and **paired synthetic simulation**. Those are different evidence
types. None establishes production reliability or author approval of conclusions.
The executed run and inspected previews are recorded in [VISUAL_RESULTS.md](VISUAL_RESULTS.md).

## Install and run offline after environment setup

The core still uses only Python 3.11+'s standard library. Visuals use dependencies
already declared in the repository's canonical `pyproject.toml`: NumPy, pandas,
Matplotlib, Pillow, Plotly, NetworkX and Streamlit. Tests additionally use `dev`.
No topic-specific requirements file or orchestration framework is needed.
The dashboard's accessible `alt` labels require Streamlit 1.65+; that minimum is
declared in the canonical dependency range. The executed environment uses 1.67.0.

From the repository root, create an isolated environment if one is not available:

```powershell
python -m venv .local/environments/day100
.\.local\environments\day100\Scripts\python.exe -m pip install -e ".[dev]"
# Activate only if desired; subsequent commands can use the explicit interpreter.
.\.local\environments\day100\Scripts\Activate.ps1
```

Linux/macOS equivalent:

```bash
python3 -m venv .local/environments/day100
. .local/environments/day100/bin/activate
python -m pip install -e '.[dev]'
```

Dependency acquisition may require internet or an existing package cache. Once
installed, execution requires no internet, model download, API key or service.
The example environment location is already ignored by this repository.

From the topic folder:

```powershell
python example.py --logs
python experiments.py
python visualize.py
python -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Or from the repository root:

```powershell
python 07-agents/100-agent-project/experiments.py --tasks 10000 --seed 100
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72
python 07-agents/100-agent-project/visualize.py --quick --visual agent_architecture
python 07-agents/100-agent-project/visualize.py --visual reliability_surface_3d --no-gifs
python -m streamlit run 07-agents/100-agent-project/dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
python scripts/validate_repo.py tests --scope 07-agents/100-agent-project
```

Both experiment and visual CLIs accept `--output`, `--seed`, `--tasks`, `--quick`
and `--scenario`. The visual CLI also accepts `--visual`, `--frames` and
`--gifs`/`--no-gifs`. Quick mode uses 1,000 tasks; visualization quick mode uses
12 frames at 90 dpi and samples event histories coarsely. Use the full 72-frame
profile to inspect the execution progression. Runs use new timestamp/UUID
subdirectories and never reuse historical output directories.

## Which question does each output answer?

| Question | Output names | Evidence |
|---|---|---|
| Where did validation, execution and recovery occur? | `agent_architecture.gif`, `agent_state_machine.gif` | Actual event histories from four runtime scenarios |
| Which operations consumed local time? | `execution_trace_waterfall.png`, `.html` | Actual monotonic root/child spans; no injected sleeps |
| How much room is left for fallback? | `reliability_heatmap.png`, `reliability_surface_3d.html`, `.gif` | Analytical surface and absolute gain |
| Does response acceptance equal correctness? | `monte_carlo_evaluation.png`, `outcome_distribution.png`, `reliability_convergence.gif` | Shared synthetic workload, independent quantity truth, Wilson intervals |
| What does shared infrastructure break? | `correlated_failures_analysis.png` | Separate latent-outage availability experiment |
| Which gates affect accepted errors? | `validation_ablation.png` | Five isolated read-only simulator ablations |
| When does cache age change the answer? | `fallback_freshness_tradeoff.png`, `.html` | Age threshold sweep with synthetic inventory changes |
| What does the average hide? | `latency_distribution.png`, `latency_percentiles.png`, `reliability_latency_tradeoff.png` | Lognormal modeled durations and outcome-conditional CSV |
| What does another call buy? | `cost_reliability_tradeoff.png`, `execution_budget_analysis.png`, `cost_latency_reliability_3d.html` | Budgets 0/1/2, unit costs and Pareto membership |

The full generator produces 12 PNGs, four GIFs and four self-contained HTML plots.
Pillow writes GIFs without FFmpeg. HTML embeds Plotly.js for offline use; the 3D
plots need browser WebGL support. All three dimensions represent actual variables.
The rotating GIF is a Matplotlib view of the same analytical surface, not a
screen recording of Plotly.

## Controller instrumentation

Nine scenarios are shared through [scenarios.py](scenarios.py). In addition to
the five analytical cases, they include an unknown tool proposal, wrong proposed
SKU, malformed response and a one-call timeout budget. The runtime keeps exact
argument/permission/result gates enabled in every scenario. Its policy interface
remains injectable; no actual model policy is implemented.

Each event includes trace/span/parent IDs, monotonic elapsed seconds, state,
attempt count and remaining budget. Spans cover request validation, decision
policy, argument validation, authorization, primary/fallback execution,
result/fallback validation and termination. Span durations are `end - start`.
All operation spans are children of one root task. Logging and Python overhead
are included in root time; durations vary by machine and load. There is no
distributed propagation/export, tracing SDK, persistence or production audit log.

Architecture and FSM animations consume the recorded event sequence. Their
terminal states have no outgoing tool invocations. Event replay in the dashboard
reuses one captured trace, rather than calling tools on each slider movement.
Each animated scenario is an independent trace; resetting to the next scenario
does not resume a terminated task.
`ESCALATED` means stopped for review, not delivery to an actual human. Timeouts
are exceptions deliberately raised by fictional adapters, not enforced deadlines.

## Workload and independent truth

[lab_models.py](lab_models.py) generates one workload and evaluates every strategy
on the same task IDs, random draws, quantities, ages and durations. The simulator
uses vectorized execution masks rather than running the controller 10,000 times;
it is an explicitly simplified policy model. It never disables runtime controls.

Default parameters are captured in each `experiment.json`:

- 10,000 tasks, seed 100; 6% invalid requests.
- Latent per-task outage probability $h=0.4c$, with strength $c=0.2$ by default.
  This is not a requested Pearson correlation; observed failure correlation is
  separately estimated in the shared-outage experiment.
- Conditional on infrastructure being up: live availability 0.82, cache
  availability 0.78. Live visible-invalid probability 0.12; cache visible-invalid
  probability 0.04. Live hidden-error probability 0.03 can pass structural gates.
- Recovery eligibility probability 0.95. Source availability, invalid payloads,
  eligibility and hidden errors use independent draws conditional on the outage.
- Inventory truth is an integer from 0 through 49. A visibly invalid response is
  -1. A hidden live error returns truth +1. Cache age is uniformly sampled from
  integer seconds 0–300 with probability 0.7 or 301–1,200 with probability 0.3.
- At age $a$, a cache quantity changes with probability $1-e^{-0.001a}$;
  changed cache returns truth +1. This never changes back within the model.
  Some old records remain correct and some young ones are wrong.

The live/cache controls represent availability **when shared infrastructure is
up**, not unconditional end-to-end correctness. Actual conditional fallback
recovery is estimated on the subset that reached fallback. These different
quantities must not be substituted for one another.

## Strategy comparison and ablations

| Strategy | Input gate | Output gate | Age gate | Recovery and unresolved behavior |
|---|---|---|---|---|
| A: primary only | Yes | No | No | No fallback; unresolved failure |
| B: unconditional fallback | No | No | No | Fallback after missing primary response, ignoring eligibility; unresolved failure |
| C: validated fallback | Yes | Yes | No | Eligible fallback after primary rejection/failure; unresolved failure |
| D: bounded safe fallback | Yes | Yes | Yes | Eligible fallback; safe escalation or explicit budget exhaustion |

All strategies obey their declared call limit; "unconditional" does not mean
unlimited calls. Strategy B accepts a returned primary payload even if wrong;
it does not know it needs recovery. This A–D comparison changes several policy
choices and is not an isolated causal estimate of validation. The separate
ablation table holds fallback eligibility and safe escalation fixed while
varying only input/output/age gates across five strategies.

Budget experiments permit only 0, 1 or 2 calls. There are no retries or additional
independent recovery draws. This prevents hidden assumptions about independent
retries. Budget exhaustion is distinct from safe escalation.

## Metrics and denominators

Every generated `rows.csv` entry has an oracle category based on quantity truth
and request validity, separate from the strategy's returned status. The six
categories partition all tasks: correct primary, correct fallback, incorrect
accepted, correct rejection, safe escalation and unresolved failure. Budget
exhaustion belongs to unresolved failure and has its own status/count.

| Metric | Numerator / denominator |
|---|---|
| Accepted completion | Any accepted response / all attempted tasks |
| Correct task completion | Accepted answer for a valid request with exact true quantity / all tasks |
| Valid-request success | Correct task completion / valid requests |
| Incorrect acceptance (overall) | Accepted answer with invalid request or incorrect quantity / all tasks |
| Invalid-result acceptance | Incorrect accepted answers / incorrect candidate results actually returned by called sources |
| Valid-result rejection | Correct candidate results returned but rejected / all correct candidate results returned |
| Correct rejection | Invalid requests rejected / all invalid requests |
| Safe escalation, budget exhaustion | Respective task count / all tasks |
| Fallback activation | Tasks invoking fallback / all tasks |
| Fallback recovery | Correct fallback answers / fallback invocations |
| Stale acceptance | Accepted cache older than the fixed diagnostic reference 300s / all tasks |
| Fresh-cache availability | Available cache within selected age limit / all tasks, regardless of whether called |

The age sweep also reports age eligibility alone, which does not imply source
availability or correct quantity. The 300-second "stale" reference stays fixed
when the policy threshold changes; it is distinct from the oracle's wrong-answer
label. Result-level denominators can include two candidates for one task.
Undefined ratios return `None` (empty CSV cells), never fabricated zeros.

Correct-completion confidence intervals use 95% Wilson score intervals over
independent task draws within each strategy. Strategies share draws, so their
differences are paired; overlapping marginal intervals are not a paired test.
The convergence GIF uses exact expectations from the full discrete-age/outage
generator. A separate clean-model test verifies the illustrative 0.94 identity.

## Analytical and resource models

For primary acceptance $p$, fallback eligibility $e$ conditional on primary
failure and fallback acceptance $q$ conditional on both failure and eligibility,

$$R=p+(1-p)eq,\qquad \Delta R=(1-p)eq.$$

The displayed heatmap sets $e=1$. This conditional identity does not assume
independence. The Monte Carlo generator additionally has invalid requests,
hidden errors, freshness rules and budgets; `expected_correct` derives its
matching correctness expectation rather than applying the heatmap blindly.

The separate correlation experiment holds up-state availability at .8/.7 and
uses $h=0,.08,.28,.40$. The correct availability expression is

$$R_h=(1-h)[p+(1-p)q].$$

Using marginal cache availability as if it were conditional on primary failure
overestimates redundancy. Empirical conditional rates and their Wilson intervals
are exported alongside exact expectations.
Changing the shared-outage probability changes both marginal availability and
dependence; this experiment does not isolate correlation while holding marginals fixed.

Live and cache latencies are synthetic lognormal draws with log-scale
$\sigma=0.45$ and means 120/40ms. Policy overhead is 1ms; each enabled input or
returned-output validation adds 2ms. Failed calls retain their sampled durations.
Review work has modeled cost but no human queue or review-delay model.

For sequential fallback alone, $E[L]=L_p+(1-p)L_f$ assumes every primary failure
causes an additional read, sufficient budget and no other overhead. The generator's
`expected_latency` instead sums dispatch probabilities times mean durations plus
validation/policy overhead, including eligibility and invalid-request gating.
The summary compares empirical and exact model means. P50/P95/P99 and
outcome-conditional quantiles are exported; the mean identity does not predict
tail latency. Local span timing is a different experiment entirely.

Unit costs are configurable: policy .2, live read 1, cache read .5, validation
.08, safe escalation 2. No currency or provider price is used.
The simulator charges the policy/routing overhead once per attempted task,
including rejected requests; this is a declared accounting simplification,
not a reconstruction of the controller's individual policy invocations.

$$C_{success}=\frac{\text{cost of all attempted tasks}}{\text{number of correct tasks}}.$$

The zero-success value is undefined. Pareto membership minimizes average cost
and P95 modeled latency while maximizing correctness, among only the six
evaluated configurations. Ties are all non-dominated; no universal optimum or
population-level Pareto frontier is claimed.

## Selected preview size exception — December 7, 2026

Keep the existing [architecture replay](assets/agent_architecture.gif) as a
documented exception to the [1 MiB GIF review target](../../docs/visual-assets.md).
It is 1,303,254 bytes, 1080×630, with 43 decoded frames. The four selected inline
images total 1,646,389 bytes (about 1.57 MiB), below the 3 MiB topic target.

The learning question is **where do primary execution, fallback, escalation and
rejection occur as the controller changes state?** The replay follows actual
recorded local event histories. A single architecture still would omit their
ordering and changing active paths. The selected static waterfall serves a
different question—measured local spans—rather than replacing state replay.
This is a technical retention rationale, not a claim that smaller encodings are
impossible, a performance benchmark or personal approval of interpretations.

The existing artifact was selected from
`outputs/trace-refinement/run-20261204T111058Z-b3c976`, generated with:

```powershell
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72 --visual agent_architecture --output 07-agents/100-agent-project/outputs/trace-refinement
```

Its SHA-256 is
`64532792a58156c9baf43b0c686b4889d875e069ed692395035335464312ae4f`,
also recorded in the [preview manifest](assets/preview_manifest.json). This
documentation update did not rerun that command, re-encode the image or change
the manifest. The December 7 audit verified bytes and decoded frames, not a new
browser session or visual review of every GIF frame. Full galleries remain ignored.

## Dashboard and review

The form batches parameter changes; **Run simulation** applies them together.
All parameters key a bounded computation cache. The applied configuration is
displayed above the results. A–D definitions remain fixed; the validation and
fallback controls additionally create a focused selected policy for the KPI row.
Only the cache-age limit and budget affect the deterministic runtime traces.

Use the six views for architecture, scenario replay, reliability, validation,
resource trade-offs and observability. Plotly supports 3D rotation/zoom/hover;
the freshness slider marks a selected threshold across already computed results.
CSV and trace JSON downloads expose the inspected data. Public previews are a
small curated subset; full runs, HTML, CSVs, browser evidence and contact sheets
remain ignored. Browser checks are local evidence, not cross-browser,
accessibility, production or scientific review.
