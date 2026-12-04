# Agent observability — visual learning laboratory

## Execution and evidence boundaries

All agent tasks are synthetic. Virtual time makes thousands of operations fast
and repeatable without sleeps. Model names, token usage, quality labels and
prices are assumptions, not measurements of commercial models. Only
`otel_demo.py` uses actual local SDK timestamps, exported separately in
`otel_measured_spans.json`. It does not measure model inference or network latency.
Measured spans can have zero duration at the clock's observed resolution.

The model receives a request, plans, retrieves via a nested database operation,
executes three independent tools, retries, updates memory, optionally repeats,
generates and validates an answer. Synthetic human correction can recover a
tool failure or detected bad answer; `human_assisted` remains distinct from
automated success. An exhausted iteration/token/cost/deadline budget terminates
the task. `task_success` requires operational completion and simulated semantic
correctness within all applicable budgets.

Budget admission uses exact operation sizes and virtual durations known by the
simulator. Rejected operations do not start or incur cost. This is a deliberate
teaching assumption: real calls require reservations, cancellation/deadlines,
partial-usage reconciliation and policies for uncertain service durations.

`AgentConfig` exposes probabilities, retry and iteration limits, context policy,
worker count, retrieval budget, validator/human policy, prices and budgets.
Task complexity and service durations are log-normal; latent failure/quality
draws are seeded. Failed tool attempts remain visible and billable. Containers
carry zero tokens/cost; direct charges reside on leaf operations only.

Trace parenthood records nesting and correlation. `dependencies` records the
execution DAG. Queueing, dispatch and retry backoff are explicit dependency
nodes; a dynamic-programming longest path sums their durations. Root latency
uses the root interval, never the sum of overlapping spans. Lost propagation
fragments the trace view while leaving the dependency schedule unchanged.

## Install and run on Windows

From the repository root, select a stable Python 3.11+ environment. Dependency
ranges are defined in [pyproject.toml](../../pyproject.toml); no topic-specific
requirements file duplicates them. The `agents` extra includes OpenTelemetry.

```powershell
python -m pip install -e ".[dev,agents]"
python 07-agents/98-agent-observability/run_lab.py --all --quick
python 07-agents/98-agent-observability/run_lab.py --all
python 07-agents/98-agent-observability/run_lab.py --experiment trace
python 07-agents/98-agent-observability/run_lab.py --experiment latency
python 07-agents/98-agent-observability/run_lab.py --experiment tokens
python 07-agents/98-agent-observability/run_lab.py --experiment retries
python 07-agents/98-agent-observability/run_lab.py --experiment cost
python 07-agents/98-agent-observability/run_lab.py --experiment pareto
python 07-agents/98-agent-observability/run_lab.py --experiment sampling
python 07-agents/98-agent-observability/run_lab.py --experiment dashboard
```

Additional group names are `graph`, `parallel` and `semantic`. Repeat
`--experiment` to combine groups. `--seed 98` controls randomness;
`--frames 120 --fps 12` controls GIF quality; `--no-gifs` exports PNG/HTML only.
`--output-dir .local/day98-runs` selects a parent folder, under which each new
run receives its own timestamped directory. `--show` opens the local index
after successful completion. Static/GIF rendering uses Agg and Pillow; no
desktop plotting backend or FFmpeg is required.

After changing only HTML controls, use
`python 07-agents/98-agent-observability/run_lab.py --refresh-html <completed-run-folder>`
to validate source hashes and produce a separate updated report copy without
rerunning simulations or GIF exports. The original completed run is preserved.

The default profile uses 120 frames, 10,000 tasks per latency population,
120 configurations with 400 matched tasks each, and 100,000 Monte Carlo trials
per cell. Quick mode uses 36 frames, 2,000 tasks per latency population,
48 configurations with 80 matched tasks each, and 20,000 Monte Carlo trials
per cell. Sampling retains a population of at least 10,000 even in quick mode.
Quick and complete profiles are different experiments and must not be compared
as equal-sample results. The run manifest records exact versions and parameters.

## Eleven connected questions

| Group | Question and mechanism | Main generated artifacts (local, ignored) |
|---|---|---|
| `trace` | How can a successful root contain failed calls? Three chronological waterfall scenarios plus nine selectable trajectories show active/completed work, usage and outcome. Usage/cost becomes visible on operation completion. | `agent_trace_waterfall.gif`, `.png`, `.html` |
| `graph` | What breaks when a carrier is missing? Service nodes and parent edges reveal one trace versus fragmented service traces. The GIF adds spans over virtual time. | `distributed_trace_graph.gif`, `.html` |
| `parallel` | Why is summed work larger than user waiting? Five dependency schedules compare sequential, ideal parallel, slow dependency, retries and contention. Critical paths include dispatch, backoff and queueing. | `sequential_vs_parallel.gif`, `execution_latency_comparison.png`, `critical_path_analysis.html` |
| `tokens` | Where does quadratic consumption arise? Four context strategies include extra summarizer input/output calls. Eight controls recompute usage/cost; a rotatable surface plots full-history cumulative tokens against iterations and context growth. | `context_growth.gif`, `token_consumption_comparison.png`, `token_growth_surface.html` |
| `latency` | Can the mean pass while the tail fails? Matched populations show histograms, ECDF, boxplots, complexity scatter and measured-from-simulation quantiles. The HTML exposes an adjustable hypothetical SLO. | `latency_distribution.gif`, `latency_percentiles.png`, `latency_ecdf.html` |
| `retries` | When do retries buy reliability rather than repeated work? Independent-trial formulas, Monte Carlo uncertainty and persistent-outage controls appear beside separate success/attempt/cost surfaces. | `reliability_degradation.gif`, `retry_amplification_heatmap.png`, `retry_reliability_surface.html`, `retry_cost_surface.html` |
| `cost` | Which spending belongs in cost per success? Direct-cost decompositions include failures and simulated human help. Cumulative spending/successes and adjustable A/B assumptions avoid a predetermined agent winner. | `task_cost_breakdown.png`, `cost_per_success.gif`, `cost_comparison.html` |
| `pareto` | Which configurations are dominated in three objectives? Cost/success, P95 and overall task success define genuine 3D dominance. Adjustable SLOs change feasibility; a projection can hide latency. | `quality_latency_cost_3d.html`, `pareto_frontier.png`, `pareto_frontier_rotation.gif` |
| `sampling` | Why is a debugging sample not a fleet metric? Uniform, error-, latency- and cost-enriched retention compare true, naive and weighted rates. Animation recalculates estimates as retained observations accumulate. | `trace_sampling_bias.gif`, `sampling_comparison.png`, `sampling_analysis.html` |
| `semantic` | Did the system run, or did it meet the goal? An outcome matrix and trace controls expose incorrect answers, validation rejection and human correction. Labels are generated, not evaluated content. | `operational_vs_semantic_success.png`, `semantic_failure_analysis.html` |
| `dashboard` | Can a metric be traced back to a task? Configuration and sample selectors update all KPIs; a bounded subset of 24 actual population tasks per configuration is available for waterfall/hierarchy/attribute inspection. | `agent_observability_dashboard.html` |

Each HTML bundles Plotly and its own data/controls. Open it directly from the
generated index. Surface/scatter 3D scenes use a meaningful third variable;
drag to rotate, wheel to zoom and hover for values. A browser with WebGL support
is required for those scenes. Plotly's chart toolbar also supports PNG download.
GIFs change execution state, observed sample size, context history or camera
angle; they do not require interactive playback controls.

## Statistical and financial interpretation

The simulation assumes known token counts and charges for every admitted call.
Included charges are planning, generation, context summarization, retrieval,
all tool attempts, a fixed infrastructure/observability fee and optional human
assistance. Queueing/backoff has no separate money charge; validation and memory
have zero direct charge. The fixed orchestration fee combines infrastructure
and observability, which remain separately configurable. Taxes, vendor tiers,
cached/reasoning tokens and real infrastructure metering are excluded.

Cost per success uses total spending across **all** attempted tasks. With no
successes, it is undefined. Such configurations are excluded from the finite
Pareto objective set and explicitly counted. Qualitative labels and policy
parameters are hypothetical. Changing memory/validator/retrieval settings does
not prove improved model quality; model quality is a separately supplied
probability. Validation detects 65% of simulated incorrect answers by assumption.
Human correction is assumed successful and consumes declared virtual time/cost.

Latencies are empirical simulated observations. Quantiles use the nearest-rank
`inverted_cdf` estimator. Parallel component-work sums exceed elapsed time and
are labeled accordingly. Mean, P95 and P99 need a cohort and sample size.
Extreme percentiles in a small cohort are unstable.

For Pareto comparisons, indexed latent draws supply common random numbers
across configurations without coupling draws to call order. Different policies
still execute different paths, so matching reduces some simulation noise but
does not eliminate uncertainty or establish commercial-model superiority.
The frontier belongs to the finite simulated configuration set, not every
possible architecture. Equal objective points do not dominate each other.

Independent reliability assumes every required step must succeed. Retry
formulas assume independent transient failures; the persistent-outage control
shares a failure state across attempts. Monte Carlo markers and declared
standard errors validate those specific mathematical models only.

The sampling estimator is the inverse-probability-weighted ratio
$\sum y_i/\pi_i\,/\,\sum 1/\pi_i$ with known positive inclusion probabilities.
It is not exactly unbiased for every finite sample. Browser retention uses a
deterministic hash and Python uses seeded NumPy draws; their realized samples
can differ. The dashboard's error-enriched view is explicitly a diagnostic
subset and never a fleet estimate. No real telemetry payloads are sampled.

## Checks and review handoff

```powershell
python scripts/validate_repo.py tests --scope 07-agents/98-agent-observability
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
python -m pip check
git diff --check
```

Node.js is needed by the Python/JavaScript numerical parity test. Export tests
render tiny real artifacts in temporary directories. Browser checks are a
separate validation of actual selectors, plots, 3D interaction and offline
requests; they do not establish accessibility, production readiness or scientific
approval. See [VISUAL_RESULTS.md](VISUAL_RESULTS.md) for executed scope and limits.

All full runs, CSVs, telemetry and HTMLs stay ignored. Three to five small
preview candidates are recommended only after inspection; author selection
precedes allowlisting/linking public images and updating root evidence summaries.
The original [analytical run](experiments.md) remains a separate historical fixture.
