# Day 90 — Interactive Tool Calling Visual Learning Lab

The model proposes. The application authorizes. The tool executes.
This offline laboratory separates simulated model decisions, trusted application
policy, external execution and untrusted results. Everything is synthetic;
no credentials, customer records, GPU, paid service or live model are needed.

## Install and reproduce

Use Python 3.11+ in an isolated environment. Dependency bounds are centralized
in [pyproject.toml](../../pyproject.toml); no topic-specific requirements file is
maintained. The shared base supplies plotting and numerical libraries, and the
`agents` extra supplies Pydantic v2 and HTTPX.

```powershell
python -m pip install -e ".[dev,agents]"
python 07-agents/90-tool-calling/visualize_tool_calling.py --all --quick --output-dir 07-agents/90-tool-calling/outputs/quick
python 07-agents/90-tool-calling/visualize_tool_calling.py --all --seed 42 --trials 10000 --output-dir 07-agents/90-tool-calling/outputs/full
python 07-agents/90-tool-calling/visualize_tool_calling.py --only retries --seed 42 --trials 10000
python 07-agents/90-tool-calling/visualize_tool_calling.py --only authorization --show
python 07-agents/90-tool-calling/visualize_tool_calling.py --only security
python 07-agents/90-tool-calling/visualize_tool_calling.py --only tradeoffs --failure-probability 0.7 --deadline 2 --cost-per-attempt 0.02
python scripts/validate_repo.py tests --scope 07-agents/90-tool-calling
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The generator is headless by default. `--show` opens its local gallery index in
the default browser after generation; it does not start a server. Plotly HTMLs
inline JavaScript and work offline. GIFs use Matplotlib's `PillowWriter`; FFmpeg
is not required. A browser with WebGL is needed for the three 3D artifacts.

Default output is the topic's `outputs/`, regardless of working directory.
An explicit relative `--output-dir` is resolved from the current working
directory. Use separate dated run directories to preserve previous evidence;
reusing a directory replaces matching outputs and its run manifest. The index
and manifest describe only the current invocation's generated artifacts.

`--quick` caps trials at 2,000, clients at eight and animation frame counts.
Full defaults are seed 42, 10,000 trials, 24 clients, failure probability 0.5,
attempt duration 0.4, base delay 0.5, delay cap 4, cost per attempt 0.01 and
deadline 3. Times and costs are hypothetical units. `--durations 2 3 4` sets
the Gantt example; `--clients` and `--outage` change the traffic scenario.
Every simulation uses a group-specific seed stream, so `--only retries` and
`--all` give the same retry data for the same configuration. Random simulations
and authored diagnostic cases are different evidence; neither is model inference.

## Source and output map

[visualize_tool_calling.py](visualize_tool_calling.py) owns plots, animations,
CLI, HTML export and artifact checks.
[tool_calling_simulation.py](tool_calling_simulation.py) owns validation,
instrumented dispatch, numerical calculations and state transitions. Its visual
dispatcher reuses the argument/result models and fixed-destination registry from
[example.py](example.py), adds a synthetic business embargo and emits gate events.
The original analytical demo and its dated experiment remain separate.

| Group / `--only` | Question taught | Generated files (names below subfolders of `outputs/`) |
|---|---|---|
| 01 `lifecycle` | Who proposes, authorizes and executes, including rejection? | `animations/01_tool_calling_lifecycle.gif` |
| 02 `selection` | How can tool choice and arguments fail separately? | `animations/02_tool_selection_and_arguments.gif` |
| 03 `constraints` | What survives schema masking, and what can still be wrong? | `animations/03_constrained_decoding.gif`, `figures/03_schema_validation_comparison.png` |
| 04 `authorization` | Why must all three logical conditions hold? | `interactive/04_authorization_decision_space.html` |
| 05 `security` | Which gate stops each actual synthetic dispatch? | `animations/05_validation_and_security_pipeline.gif`, `data/05_execution_trace_results.csv` |
| 06 `reliability` | How do conditional losses accumulate? | `animations/06_reliability_funnel.gif`, `interactive/06_reliability_dashboard.html` |
| 07 `retries` | When does the independent retry formula fit simulation? | `figures/07_retry_probability_curves.png`, `interactive/07_retry_probability_surface.html`, `animations/07_retry_monte_carlo.gif`, `data/07_retry_simulation_results.csv` |
| 08 `execution` | What is the critical path under dependencies? | `animations/08_sequential_parallel_execution.gif` |
| 09 `backoff` | How does jitter change synchronized retry traffic? | `animations/09_backoff_and_jitter.gif`, `figures/09_retry_traffic_comparison.png` |
| 10 `idempotency` | Can a lost acknowledgment hide a committed side effect? | `animations/10_idempotency_and_side_effects.gif` |
| 11 `evaluation` | Which routing mistakes are hidden by aggregate accuracy? | `figures/11_tool_selection_confusion_matrix.png`, `figures/11_tool_selection_metrics.png`, `data/11_synthetic_evaluation_results.csv` |
| 12 `tradeoffs` | Which configurations are dominated on cost, latency and completion? | `interactive/12_reliability_latency_cost_tradeoff.html`, `data/12_retry_policy_comparison.csv` |

Additional outputs include the retry event table `data/09_retry_traffic.csv`,
`data/11_metric_summary.json`, `run_manifest.json` (parameters, package versions,
timestamp, sizes and SHA-256 hashes) and `index.html` (local navigation).
All generated files stay ignored; this guide deliberately does not link to
ignored artifacts as public repository assets.

## How to interpret the models

**Schemas and confidence.** The selection probabilities are invented distributions
over five tools, including no-tool; the animation contains a deliberately wrong
selection. The factorization
$P(t,a\mid x,S)=P(t\mid x,S)P(a\mid t,x,S)$ is conceptual, not a claim about a
particular model's implementation. Candidate-level constrained generation uses
$P_c(a)=P(a)/\sum_{b\in\mathcal A}P(b)$ for valid $a$, zero otherwise. Real decoding
typically applies constraints at token level. A valid status can remain false.

**Trusted policy and data boundaries.** An eight-corner truth table represents
$E=V\land A\land B$. Only $(1,1,1)$ executes. The visual dispatcher reads
permissions and embargo state from application context, never model arguments.
It records actual gate events and HTTPX attempts for 11 scenarios: the requested
ten plus terminal HTTP 403. Invalid/denied calls assert zero API requests.
The four-status constrained-decoding exercise is a separate categorical model;
the read API returns only pending/completed. The result schema is not a general
prompt-injection defense or a factual verifier. Authentication, tenant isolation,
durable authorization and production auditing are not implemented.

**Conditional reliability.** The chain rule gives
$P(S,A,E,R)=P(S)P(A\mid S)P(E\mid S,A)P(R\mid S,A,E)$. The default product is
$0.98\times0.95\times0.99\times0.97=0.8940393$. Conditional rates need no
independence assumption. This funnel concerns authorized task completion;
correct rejection of unauthorized requests has a separate denominator.

**Retries.** Under constant independent failure probability $p$, at most $n$
total attempts and stopping at success, $P(\text{success})=1-p^n$. Full runs
simulate 10,000 trials for each of five $p$ values and ten budgets under two
models. In the persistent-outage model, an episode fails with probability $p$
for every attempt, so its expected completion is $1-p$ regardless of budget.
CSV sampling error is empirical minus the expectation of that row's model;
the independent analytical reference is retained separately. Wilson 95% intervals
are pointwise. Shared draws make rows correlated; six-standard-error assertions
are numerical smoke checks, not a simultaneous coverage guarantee.

**Time and concurrency.** Independent latency ideals are $\sum_i d_i$ sequentially
and $\max_i d_i$ in parallel. With A preceding B and C independent, the critical
path is $\max(d_A+d_B,d_C)$. The Gantt chart models schedules; it does not measure
Python concurrency, scheduling overhead, contention, rate limits or model calls.
Traffic simulations share initial client conditions and a fixed outage. They
stop on success or six total attempts. An attempt takes 0.25 synthetic time units;
service availability is evaluated at request start. With zero backoff, the budget
can expire before recovery. Full jitter draws from
$[0,\min(d_{\max},d_0 2^k)]$, starting at retry index $k=0$.

**Idempotency.** The mock really debits an in-memory balance and loses the first
response after commit. Repeating a stable key returns the stored operation
without a second debit. The store checks a matching payload. Durable storage,
atomic concurrency, authenticated scope and key expiration remain production
requirements outside this sequential toy example.

**Evaluation.** The full routing set has 500 synthetic cases, 100 expected per
class. A sampled authored confusion distribution includes guaranteed diagnostic
mistakes. Accuracy uses all cases; per-class precision and recall use predicted
and expected class counts; F1 is their harmonic mean. Unnecessary-call rate is
calls predicted among the 100 expected no-tool cases divided by 100. Missed-call
rate is no-tool predictions among 400 tool-required cases divided by 400. No
real model, tool-description intervention or prompt comparison was evaluated.

**Trade-offs.** Sixteen configurations cross four policies and budgets 1,2,3,5,
using shared Bernoulli outcome draws and jitter uniforms. Completion concerns
permitted reads. Latency summaries include both successes and failures and stop
at success, exhausted budget or global deadline. A request starts only if its
fixed duration fits the remaining deadline; otherwise the episode ends at that
deadline with no additional attempt. Each started request is charged. Cost per
successful task is **all episode costs / successful episodes**, so failures are
charged too. Zero successes yield `undefined`, no division by zero and no Pareto
point. A configuration dominates another if no worse on completion (maximize),
P95 latency and cost/success (minimize), and strictly better on at least one.
Exact ties do not dominate. Empirical Pareto membership has sampling uncertainty.
The independent-failure model omits upstream load feedback, so it cannot establish
that real immediate retries are preferable to backoff.

## Executed evidence — 2026-12-02

**Hypotheses.** Independent retry outcomes should follow $1-p^n$ within sampling
error, while persistent episode outages should not improve with budget. All
execution gates should block before transport where required. Shared policy
draws should expose the latency and cost of extra attempts, and a stable
server-side key should prevent a second debit after acknowledgment loss.

**Configuration and actual runs.** Codex used Windows, Python 3.11.14, NumPy 2.4.6,
pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0, scikit-learn 1.9.1,
Pydantic 2.14.4 and HTTPX 0.28.1. A successful `--all --quick` run used 2,000 trials
and eight clients. The full `--all --seed 42 --trials 10000` run used the defaults
above, including 24 traffic clients, and generated all 22 requested artifacts
plus two supporting data files. GIFs were decoded frame by frame; PNGs were
decoded and checked for variation; HTML was checked for inline Plotly; CSV
contracts were checked by tests. The full artifacts total approximately 23.7 MB,
mostly inline Plotly JavaScript. The nine GIFs contain 2–58 distinct frames;
Pillow coalesces identical held frames while preserving their duration.

Initial failed smoke/debug runs are separate from completed runs. A pandas
read-only-array failure in Pareto calculation was reproduced and fixed with an
explicit copy. Wilson endpoints were corrected for a $1.1\times10^{-16}$
rounding difference at all-success observations. Browser inspection found a
wide table, a legend/color-scale overlap and long rotated axis labels; focused
presentation refinements preserve the full run and its data. Final artifacts
are collected locally in `outputs/final-2026-12-02/`; full and focused run
manifests remain local. The analytical study's earlier eight-row experiment
is preserved in [notes.md](notes.md).

**Observed numerical results.** These are deterministic synthetic observations
at the recorded seed, not model or service benchmarks:

| Study | Result | Interpretation candidate / limitation |
|---|---|---|
| Conditional funnel | 89.40393% final reliability | Analytical product of hypothetical conditional rates, not a measured success rate |
| Independent retry, $p=0.7,n=3$ | 66.00% empirical vs 65.70% analytical; Wilson 95% interval 65.07–66.92% | Agreement is consistent with the authored independent model |
| Persistent outage, same $p,n$ | 29.91% empirical; expectation 30%; interval 29.02–30.81% | More attempts do not remove an episode-wide outage |
| All retry combinations | 100 rows, 10,000 trials per row; maximum absolute model error 0.76 percentage points | Shared draws correlate rows; assertions are numerical checks, not a joint confidence claim |
| Ideal schedules, durations 2,3,4 | Sequential 9; parallel 4; dependent 5 synthetic time units | Critical path, not measured Python scheduling; speedups 2.25× and 1.80× |
| Outage traffic | Immediate 144 requests / 0 recoveries; fixed 144 / 0; exponential 120 / 24; full jitter 133 / 20 | Same 24 clients, six-attempt cap and outage through time 5; jitter spreads traffic without guaranteeing more completions |
| Idempotency | Two attempts in each case; without key: two debits, balance 800; stable key: one debit, balance 900 | Actual sequential mock state transitions; no durability or concurrent requests |
| Routing evaluation | Accuracy 71.00%; unnecessary calls 27/100 = 27.00%; missed calls 45/400 = 11.25% | Synthetic catalog-routing errors, no LLM inference or description optimization |
| Immediate retry, budget 1 | Completion 49.50%; P95 0.4; mean cost 0.010000; cost/success 0.020202 | Hypothetical time/cost units, all requests included |
| Immediate retry, budget 5 | Completion 97.30%; P95 2.0; mean cost 0.019414; cost/success 0.019953 | More completions also required higher tail latency and mean request cost |
| Deadline-limited budget 5 | Fixed/exponential completion 87.45%; jitter 89.48%; immediate 97.30% | Independent failures omit service load feedback; this does not recommend immediate retries in production |

With constant independent success probability $q$ and cost $c$ per started
attempt, this model's expected total-cost / expected-completion ratio is $c/q$
(0.02 at the defaults), when attempts can occur. Small observed cost/success
differences and empirical Pareto membership therefore reflect sampling as well
as the constructed policy comparisons. They do not establish improved unit
economics from larger retry budgets. Seven of the 16 sampled configurations are
Pareto-efficient, including the four identical budget-one points; exact ties are
retained. Pareto classification is relative to this sampled grid.

**Checks actually completed.** The topic suite passed 97 cases across three
isolated files (54 analytical application, 36 visual mechanism, 7 export/CLI),
with no skips or warnings reported. After the trade-off layout change, the
zero-success export check passed again (one selected, six deselected). These
checks include actual temporary quick exports and same-seed data reproducibility.
Separate full and focused retry CSVs reproduced byte-for-byte; the focused
trade-off CSV also matched the full run. This is local evidence, not Linux CI.

**Browser and visual inspection.** Four self-contained HTMLs were opened offline
in headless Chrome through cached Playwright. The three 3D cameras were rotated
with actual mouse movement; the reliability dropdown changed the execution rate
to 60% and the cumulative result to 54.1842%. No JavaScript/console errors or
external HTTP(S) requests were observed. The browser used software WebGL
(SwiftShader), with Canvas readback/GPU-stall performance warnings; no native GPU
benchmark was performed. The CLI could not write its cache outside the workspace,
so inspection used the already-installed Playwright library directly with local
records. PNG contact sheets, representative initial/middle/final GIF frames and
HTML captures were inspected. Browser validation is desktop/local only, not
cross-browser, mobile, accessibility, GitHub rendering or scientific validation.

All interpretation candidates remain **author review required**.

## Preview candidates and publication review

Recommended small preview set after local inspection:

- `01_tool_calling_lifecycle.gif`: the complete control and trust boundary.
- `05_validation_and_security_pipeline.gif`: actual gate failures and retries.
- `03_schema_validation_comparison.png`: strict versus coercing validation.
- `10_idempotency_and_side_effects.gif`: committed work after acknowledgment loss.

They remain ignored with the full gallery until the author chooses publication
assets and reviews interpretations. No root README change is made in this phase.
The topic README links this guide and executable sources without embedding the
whole output gallery.

Tests live in [test_visual_simulation.py](tests/test_visual_simulation.py) and
[test_visual_exports.py](tests/test_visual_exports.py). The export tests write to
pytest temporary directories, decode GIF frames/PNGs, check standalone HTML and
CSV schemas. Browser/WebGL inspection is separate evidence; automated export
checks alone do not establish readability, accessibility or browser interaction.
