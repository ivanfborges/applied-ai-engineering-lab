# Multi-agent systems: offline scientific learning laboratory

[Topic overview](README.md) · [Analytical foundations](notes.md)

The visual laboratory asks how role ownership, evidence handoffs, dependent
errors, acceptance rules and resource constraints change an execution. All
tasks, policies, durations, token counts, prices and correctness outcomes are
**synthetic**. The animations are deterministic mock workflows or illustrative
samples from seeded simulations. No LLM, API, external dataset, GPU or internet
connection is required during execution. Author interpretation review remains
pending.

The original six analytical control cases and nine voting rows in `notes.md`
remain a separate historical record. This laboratory has its own models,
sampling configurations, source hashes and output manifests.

## Run locally

Use Python 3.11+ as required by the repository and the canonical dependencies
in [pyproject.toml](../../pyproject.toml). In a newly prepared environment, from
the repository root:

```powershell
python -m pip install -e ".[dev]"
```

An existing environment containing NumPy, pandas, Matplotlib, Pillow, NetworkX,
Plotly and pytest needs no installation. No separate topic requirements file,
FFmpeg, Kaleido, browser export engine or agent framework is needed.

```powershell
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --quick
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only architecture
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only majority
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only correlation
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only reliability
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only critic
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only routing
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only scheduling
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only tradeoffs
```

Every invocation defaults to a new UTC timestamped directory under the ignored
topic `outputs/`. `--output PATH` selects a new or empty directory; a nonempty
directory is rejected so previous records cannot be silently overwritten.
The entry point uses paths relative to its source, not the working directory.
The run prints its destination. Open `index.html` there directly in a browser;
no server is needed. The index links eight self-contained scientific HTML
pages and all generated images/tables. Each interactive page embeds the Plotly
runtime, including its license; there are no CDN dependencies or remote fonts.

`--seed 42` is the default. Quick mode reduces image DPI, interpolation and
frame counts and uses **100,000 tasks per quantitative configuration**. Full
mode uses 200,000 tasks. `--tasks N` can override the count but rejects values
below 100,000. Topology animations retain every integer size from 3 through
30 even in quick mode. Small voting/critic/routing animation samples are
explicitly separated from quantitative estimators.

### Configure architectural assumptions

These options affect the trade-off group; they do not silently change the
fixed teaching fixtures used in other groups:

```powershell
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only tradeoffs --seed 7 --accuracy 0.8 --shared-probability 0.5 --voters 5 --attempts 3 --concurrency 2 --input-tokens 800 --output-tokens 200 --input-price 0.000002 --output-price 0.000006 --tool-cost 0.0005 --worker-seconds 2 --alpha 0.2 --beta 0.1 --routing-error 0.2
```

`--trade-config PATH` accepts a JSON object overriding fields of `TradeConfig`,
including `routing_seconds`, `overhead_seconds` and `lognormal_sigma`. Overrides
are validated and the complete effective configuration is saved in the
manifest. Prices are invented currency units per token, not provider prices.
Default input/output counts are per call, including supervisor and critic
calls; differing role token sizes are not modeled. `--help` lists the CLI.

## Source organization

| Source | Responsibility |
|---|---|
| [visualize_multi_agent_systems.py](visualize_multi_agent_systems.py) | CLI, bounded exports, numerical records, versions and SHA-256 manifest |
| [multi_agent_math.py](multi_agent_math.py) | Retry/critic probabilities, Wilson intervals, graph metrics, routing expectations and Pareto dominance |
| [multi_agent_simulation.py](multi_agent_simulation.py) | Supervisor state snapshots, probabilistic routing/critics, pipeline trials, DAG scheduling and architectural cost replay |
| [multi_agent_visuals.py](multi_agent_visuals.py) | Matplotlib figures, graph particles, 3D rotation and Gantt/state frames |
| [multi_agent_html.py](multi_agent_html.py) | Standalone Plotly pages with native labeled controls and 2D complements |
| [from_scratch.py](from_scratch.py) | Reused exact majority probabilities and batched shared-outcome sampling |
| [tests/test_visual_models.py](tests/test_visual_models.py) | Mathematical, sampling, termination, scheduling and cost invariants |
| [tests/test_visual_exports.py](tests/test_visual_exports.py) | Real temporary PNG/GIF/HTML output, CLI errors and preservation of prior runs |

## Learning surfaces and artifact inventory

These filenames refer to **ignored generated artifacts**, not public Git
assets. The full gallery intentionally remains local. Regenerate or open a
completed run's index to access them.

| Group and question | Generated artifacts |
|---|---|
| Architecture: who owns control, and what can cross a role boundary? | `supervisor_worker.gif`, `retry_and_escalation.gif`, `architecture_comparison.gif`, `architecture_comparison.png` |
| Topology: how many channels are possible, and where is connectivity concentrated? | `communication_topology.gif`, `communication_complexity.png`, `topology_metrics.html` |
| State: what survives revision, and why does execution stop? | `agent_state_machine.gif`, `termination_and_budget.gif` |
| Majority: when can independent votes improve or amplify errors? | `majority_voting.png`, `majority_voting_evolution.gif`, `collective_decision.gif`, `majority_voting_interactive.html` |
| Correlation: when do extra agents duplicate the same information? | `correlated_errors.png`, `collective_accuracy_surface.html`, `collective_accuracy_surface.gif`, `collaboration_gain_heatmap.png` |
| Reliability: what happens when every stage must succeed? | `error_propagation.gif`, `pipeline_reliability.png`, `pipeline_reliability_surface.html`, `retry_reliability.png` |
| Critic: what is the relation between accepted accuracy and coverage? | `generator_critic.gif`, `critic_confusion_matrix.png`, `critic_accuracy_heatmap.png`, `critic_coverage_heatmap.png`, `critic_reliability_surface.html` |
| Routing: what does a misroute cost, and what can one correction recover? | `routing_simulation.gif`, `routing_confusion_matrix.png`, `routing_accuracy.html` |
| Scheduling: what can parallelism actually shorten? | `execution_timeline.gif`, `sequential_vs_parallel.png`, `execution_gantt.html` |
| Trade-offs: which configurations remain nondominated under explicit assumptions? | `architecture_tradeoffs.html`, `pareto_frontier.png`, `architecture_metrics.csv` |
| Entry point | `index.html` |

A complete run contains those 36 requested filenames plus supporting CSVs,
execution traces and `run_manifest.json`, **47 files in total**. There are 13
PNGs, 13 GIFs, eight scientific HTML pages plus the index, ten CSVs and two
JSON records. GIF encoders may combine identical frames while preserving dwell
duration; a file's decoded frame count need not equal the requested render
iterations.

### Read the animations

Supervisor nodes distinguish idle, running, completed, rejected, revised and
escalated states. Moving markers represent messages. The trace sidebar shows
task T95, current state/role, worker-plus-critic calls, revision budget, synthetic
tokens, accepted subtasks and intermediate artifacts. Research returns the
fictional policy; analysis binds its amount; calculation initially uses 15%
instead of 10%; the critic rejects it; only calculation revises. Success
returns 10,000 cents. Exhaustion and repeated rejected state lead to
`FAILED` then `HUMAN_REVIEW`. The latter is a local display state, not an
implemented human queue or notification.

The state simulator's budget counts **additional calculation attempts**.
Research/analysis persist during revision. Tokens are explicit constants of
450/550/600/500 for research/analysis/calculation/critic, respectively. Counters
are pedagogical; no tokenizer or provider usage is measured. This visual
fixture differs from `example.py`, whose budget counts worker invocations.
Both implementations are bounded, predefined workflows. Decentralized paths
and ownership handoffs are also scripted; none demonstrates learned planning
or autonomous negotiation. The parallel architecture's phase is schematic,
not a measured timeline.

The critic animation deliberately stratifies its small teaching sample to show
all four outcomes. The routing animation also selects illustrative successful,
misrouted and escalated cases. Their frequencies must not be read as empirical
rates. Matrices and confidence intervals use the complete simulated populations.

### Interactive controls

| Page | Controls and quantitative meaning |
|---|---|
| `topology_metrics.html` | Participants 3–30 and edges/degree/density/diameter/mean path/max degree; exact NetworkX graph metrics |
| `majority_voting_interactive.html` | Odd voter count and individual correctness; independent binomial curves and recorded Monte Carlo points |
| `collective_accuracy_surface.html` | Individual accuracy 0.55/0.70/0.80/0.90, selected count 1–31 and shared probability; surface plus gain heatmap |
| `pipeline_reliability_surface.html` | Stages 1–30, stage reliability 0.80–1.00 and 1–3 total attempts; surface plus 2D retry curves |
| `critic_reliability_surface.html` | Generator correctness and critic false acceptance/rejection; 3D conditional accuracy colored by coverage and a 2D coverage map |
| `routing_accuracy.html` | Routing error, detection probability and one permitted reroute; exact expected success curves and normalized confusion matrix |
| `execution_gantt.html` | Concurrency 1–6, independent/dependent tasks and control overhead; actual precomputed event schedules and critical-path comparison |
| `architecture_tradeoffs.html` | Mean/P95 latency objective; recorded simulated points and recomputed three-objective Pareto membership |

Controls have native labels and keyboard support. Plotly supports hover,
legend selection, rotation and zoom. Three-dimensional surfaces use meaningful
axes; color encodes gain or coverage, with 2D complements. Voter count is
discrete and only odd sizes are evaluated; the surface interpolates between
them for display. Critic gaps mean undefined conditional accuracy at zero
acceptance, never a perfect score. Moving formula controls recomputes exact
expectations in JavaScript, not new Monte Carlo trials. Recorded simulation
points retain their original configuration labels.

## Mathematical contracts and synthetic assumptions

The [analytical notes](notes.md) derive the voting mixture, communication pair
counts, sequential chain rule and critic Bayes formula. The visual models add:

- **Topology:** connected undirected star, binary tree, ring and mesh. The tree
  uses parent `floor((i-1)/2)`. Star/tree have $n-1$ edges, ring $n$, mesh
  $n(n-1)/2$. Average degree is $2E/n$, density $2E/[n(n-1)]$; diameter and
  mean shortest path use unweighted hops. Max degree exposes a structural
  concentration of channels, not a measured supervisor throughput bottleneck.
- **Voting:** 40 independent configurations and 36 shared-outcome configurations
  per run. Correctness indicators have identical marginal $p$. The shared-branch
  probability equals pairwise correlation only for this Bernoulli construction
  with $0<p<1$; it does not specify arbitrary LLM error dependence. Wilson 95%
  intervals describe binomial Monte Carlo uncertainty. Paired-gain standard
  errors reuse the same task's first voter and majority. Configurations reuse
  a seed; they are not independent experiments or equal-compute benchmarks.
- **Pipeline recovery:** $[1-(1-p)^r]^n$ assumes independent unchanged attempts
  and stages. The simulator stops downstream work when a mandatory stage fails
  and charges issued attempts. Eighteen configurations validate the formula at
  $p\in\{0.8,0.95\}$, $n\in\{1,10,30\}$ and $r\in\{1,2,3\}$. Surfaces cover
  the wider displayed grid analytically, not by simulating every pixel.
- **Critic:** the 2x2 matrix contains joint proportions over all candidates,
  with rows correct/incorrect and columns accepted/rejected. It is not row
  normalized. Conditional accepted accuracy divides correct-and-accepted by
  coverage and is undefined at zero coverage. The model is one pass; retries
  require explicit assumptions about the subsequent candidate distribution.
- **Routing:** true task weights are `[.40,.35,.25]` for research/calculation/data
  analysis. Each initial confusion row is `[1-e]` on its diagonal and `e/2`
  elsewhere. The static confusion figure is row normalized. Conditional worker
  correctness is the following explicit synthetic table:

  | True task / selected worker | Research | Calculation | Data analysis |
  |---|---:|---:|---:|
  | Research | .94 | .15 | .25 |
  | Calculation | .10 | .99 | .15 |
  | Data analysis | .20 | .10 | .90 |

  Expected success is $\sum_t w_t\sum_j R_{tj}S_{tj}$. With one reroute, a
  mismatched cell becomes $dS_{tt}+(1-d)S_{tj}$; detection $d=.8$ by default.
  This oracle knows task labels and corrects a detected misroute to the true
  specialist. It does not repair a correctly routed worker's mistake. Final
  unsuccessful cases enter local human-review state. These are intentionally
  strong synthetic validation assumptions.
- **Scheduling:** independent worker durations are 3, 2 and 5 seconds. The DAG
  uses research 3 and calculation 2, then analysis 4 requiring both, then draft
  2. Optional supervisor/aggregation durations are 0.6/0.4 seconds. All jobs
  occupy the same limited pool. A nonpreemptive list scheduler uses input order
  and lowest-slot ties. Dependency-ready waiting is tracked separately from
  slot occupancy. Makespan is scheduled elapsed time; total work includes
  control jobs; idle capacity is $cT-W$ slot-seconds; speedup is each scenario's
  own serial work divided by makespan. Weighted critical path is a lower bound,
  not an optimal-scheduling proof.

### Cost, latency and success: no arbitrary quality score

The default per-call token cost is
$800(0.000002)+200(0.000006)=0.0028$ synthetic currency units. Add 0.0005 per
worker/generator tool invocation. Failed attempts are charged. Worker duration
is $2\exp(Z-\sigma^2/2)$ seconds with $Z\sim N(0,\sigma^2)$ and $\sigma=.25$,
so its mean is two seconds. Every control duration is synthetic too. Calls are
not actual model invocations, and token counts do not change with retries.

| Family | Quality mechanism | Calls and modeled latency |
|---|---|---|
| Single agent | Bernoulli correctness $p=.8$ | One worker call; one sampled worker duration |
| Router | Integrate routing matrix and conditional worker correctness, $e=.2$, no reroute | Router + worker: two calls; worker duration + .3 routing + .2 overhead seconds |
| Supervisor–worker | All three independent mandatory worker results must be correct: $p^3$ | Three workers + supervisor + aggregation: five calls; capacity-limited workers + two .2-second control stages |
| Generator–critic | One correct-and-accepted outcome: $p(1-\beta)$ | Generator + critic: two calls; sampled worker duration + .2 seconds; rejected outputs escalate |
| Parallel voting | Majority of five with shared probability .5 | Five voters + aggregator: six calls; capacity-limited voter durations + .2 seconds |
| Bounded refinement | Up to three independent generator/critic pairs, stop on first acceptance | Two calls per issued pair; sequential duration sum; no acceptance by budget end escalates |

For the feedback families, default false acceptance/rejection rates are
$\alpha=.2,\beta=.1$. If one-pass coverage is $a$ and correct acceptance is
$b=p(1-\beta)$, unconditional success within $r$ attempts is
$b\sum_{k=0}^{r-1}(1-a)^k$. This includes incorrect acceptance as failure and
unaccepted cases as failure; it is not accepted-output accuracy. Attempts are
assumed independent with unchanged correctness and critic rates. A real
targeted revision could instead introduce regression or dependence.

The families deliberately have **unequal** compute budgets and distinct
documented quality mechanisms; a supervisor's three mandatory subtasks impose
more failure opportunities. There is no claim of fair architectural ranking.
The comparison exposes consequences of these assumptions, not measured
architectural intelligence. CLI/JSON overrides permit explicit scenario
changes; a true equal-compute model evaluation remains unperformed.

Mean/P95 latency summarize the simulated durations. Success intervals are 95%
Wilson intervals; latency quantile uncertainty and Pareto-membership uncertainty
are not estimated. Cost per success is total charged cost divided by successful
tasks, including unsuccessful work. At zero successes it is undefined and
exported as an empty CSV field or JSON null. Families without a modeled
acceptance gate have zero *observable* escalation even if outputs are wrong.
Pareto dominance minimizes cost and selected mean/P95 latency while maximizing
unconditional success. Exact duplicate points remain nondominated. The reported
frontier belongs only to the sampled configurations and point estimates.

## Executed visual runs — 2026-12-03

Codex ran quick and full generation on Windows with Python 3.11.14, NumPy 2.4.6,
pandas 3.1.1, Matplotlib 3.11.2, NetworkX 3.6.1, Plotly 6.9.0 and Pillow 12.3.0.
Existing packages were used without installation. The explicit interpreter was
`.local/environments/n09-full-2026-11-13/Scripts/python.exe`.

```powershell
$py = ".\.local\environments\n09-full-2026-11-13\Scripts\python.exe"
& $py 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all --quick --output 07-agents/95-multi-agent-systems/outputs/quick_20261203
& $py 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all --output 07-agents/95-multi-agent-systems/outputs/full_20261203
& $py 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all --output 07-agents/95-multi-agent-systems/outputs/reviewed_20261203
& $py 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all --output 07-agents/95-multi-agent-systems/outputs/final_20261203
```

The quick run generated 47 files. Initial review identified an architecture
legend overlap and a need to stratify the small critic animation sample; these
were corrected for the full run. Review of the full run then identified a
trade-off legend covering one point and rotated labels approaching the footer.
The reviewed run preserves the full resolution and sampling configuration with
corrected spacing. Earlier output directories remain unchanged. See each
manifest for its actual source hashes; do not relabel earlier renders as having
used the latest source.
The final run also places the Gantt legend outside task bars and separates
scheduling tick labels from the footer. It is the recommended complete gallery
for local study; previous runs remain private execution history.

### Hypotheses, observed results and review candidates

**Hypotheses:** the Monte Carlo estimators should agree with their specified
probabilities; complete shared outcomes should eliminate voting gain; explicit
dependencies should constrain schedules despite added workers; critic selection
should trade coverage against correctness; charged retries should alter cost
and latency. These statements concern the constructed models.

Full sampling uses seed 42 and 200,000 tasks per configuration. Observed results
from the full run include:

| Diagnostic | Observed result | Exact reference |
|---|---|---|
| Fully shared voting | Zero paired gain in every tested size/accuracy | Shared voters receive identical outcomes |
| Routing with one allowed correction | Success .908700; 95% CI [.907430,.909955] | .9081875 |
| Critic coverage | .690650 | .690000 |
| Correctness among accepted critic outputs | .913857; conditional 95% CI [.912365,.915325] | .913043 |
| Independent tasks, one versus three slots | 10 versus 5 simulated seconds | Sum versus maximum of 3,2,5 |
| Dependent DAG with control overhead, two slots | 10 simulated seconds | Weighted critical path 10 seconds |
| Recoverable supervisor trace | Completion after six worker/critic calls and 3,200 synthetic tokens | Scripted 15% rejection followed by 10% revision |
| Repeated-state / exhausted trace | Both terminate in local human review after six calls | Different explicit stop reasons |

The 40 voting, 36 correlation and 18 pipeline rows have maximum absolute
simulation-minus-theory discrepancies .002072, .002338 and .001016,
respectively. Those maxima span different probabilities; they are not common
effect sizes or error bounds. CSVs preserve each row's sample size and interval.

| Architecture | Simulated success | Cost/task | Mean / P95 latency (s) | Mean calls | Escalation |
|---|---:|---:|---:|---:|---:|
| Single agent | .800500 | .003300 | 2.000 / 2.922 | 1 | 0 |
| Router | .791465 | .006100 | 2.498 / 3.421 | 2 | 0 |
| Supervisor–worker | .511165 | .015500 | 2.838 / 3.694 | 5 | 0 |
| Generator–critic | .719780 | .006100 | 2.200 / 3.123 | 2 | .240195 |
| Parallel voting | .871295 | .019300 | 2.829 / 3.659 | 6 | 0 |
| Bounded refinement | .934910 | .007910 | 2.853 / 5.908 | 2.593560 | .013485 |

Cost units are invented. The CSV contains unrounded cost-per-success and
confidence intervals. At these point estimates, the mean-latency Pareto set is
single agent, parallel voting and bounded refinement. This is a result of the
chosen synthetic assumptions, not a recommendation for a real application.

**Interpretation candidates — author review required:** accepted evidence and
bounded state transitions make this mock trace inspectable; duplicated outcomes
provide no voting benefit; additional workers cannot shorten the mandatory
critical path; improving selected-output correctness can reduce coverage; and
additional computation can change several objectives at once.

**Limitations:** model correctness is assumed or controlled by a complete
synthetic oracle. No semantic task understanding, trained router, LLM critic,
actual token usage, provider billing, real concurrency, distributed recovery,
durable memory, human-review service or production outcome was evaluated.
Latency is simulated; rendering duration is not system latency. No scientific
or author endorsement follows from passing tests or producing an image.

## Verification and publication boundary

Validation uses the isolated repository runner:

```powershell
python scripts/validate_repo.py tests --scope 07-agents/95-multi-agent-systems
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
uv --no-cache --offline pip check --python .local/environments/n09-full-2026-11-13/Scripts/python.exe
git diff --check
```

The original 80 analytical cases are retained. Visual tests add formula
boundaries, complete shared outcomes, Monte Carlo uncertainty, retry limits,
undefined critic conditioning, normalized routing, dependency/capacity checks,
critical paths, termination, charged failures and Pareto dominance. Real
temporary PNG/GIF/HTML exports check the output path and offline page contract.
Tests are not browser rendering or a full curriculum/CI run.

An initial visual-model run passed 69 cases and exposed one Wilson endpoint
rounding failure. The endpoint is now handled exactly; a subsequent topic run
passed 157 cases. Two Matplotlib deprecation notices from that run led to use
of `with_extremes` for undefined heatmap cells.

Final validation passed **157 tests** across four isolated files: 41 analytical
orchestration, 39 analytical voting, 70 visual-model and seven export/CLI
cases. There were no skips or warnings in this final run. Syntax parsing passed
for 741 public Python files; the internal-link check passed for 2,901 links
across 438 Markdown files. Offline dependency compatibility passed for the
existing 103 packages. `git diff --check` found no whitespace errors, with Git's
LF-to-CRLF notices for the three indexes already modified before this visual
phase. No packages, historical analytical records or existing public previews
were changed.

The final gallery contains 47 files totaling 49,334,630 bytes. All 36 requested
filenames were verified, every recorded artifact and source hash matched its
manifest, all generated HTML link targets existed, and all 94 numerical
voting/correlation/pipeline rows were within six theoretical Monte Carlo
standard errors of their expectations. Six errors is a numerical diagnostic
tolerance, not a confidence guarantee for the model assumptions. PNGs and
representative initial/intermediate/final GIF frames were inspected, including
supervisor completion/escalation, architecture layout, rotating surface,
critic outcomes and Gantt completion. Later figure-spacing fixes are present
in the final run. The four recommended previews total 1,164,937 bytes and remain
ignored; their hashes and learning questions are recorded privately.

### Browser inspection

Codex exercised the eight scientific pages and their index from the first full
run in Chrome 158.0.8127.89 on Windows, with HTTP(S) requests blocked and the
browser context offline. The 32 completed checks covered native keyboard
controls, exact probability endpoints, undefined zero-coverage critic accuracy,
normalized routing, the selected schedule, the Pareto objective selector,
actual 3D camera rotation and zoom, and selected 430x900 mobile layout. Desktop
viewport was 1500x1080. No JavaScript/console errors or external page requests
were observed. Eight Canvas2D/WebGL readback-performance warnings were emitted
under software rendering (SwiftShader).
All nine HTML files in the final gallery were subsequently checked byte for
byte against those browser-audited files. Default-camera screenshots of the
final collective and critic surfaces were also inspected; an extreme zoom
can move a surface out of view, so use Plotly's camera reset when necessary.

The CLI was attempted first but its daemon/cache lifecycle did not remain
usable in the restricted workspace. The completed audit ran the cached
Playwright engine directly in a foreground process, with temporary cache
paths scoped to that process. No browser package or extension was installed.
Two audit attempts were corrected after inspecting actual DOM values and the
documented arithmetic: a select option was `0.0` rather than `0`, and perfect
rerouting's weighted diagonal reference is `.9475`. These were audit errors,
not changes to the simulated routing model. Failed attempts and the completed
audit are preserved as ignored local records.

This inspection is not native-GPU validation, cross-browser testing, a full
accessibility audit, Linux CI or GitHub rendering. Native labels and keyboard
operation do not establish complete assistive-technology support.

### Preview recommendation, pending author publication review

Recommended small candidates are `supervisor_worker.gif`,
`communication_complexity.png`, `correlated_errors.png` and
`critic_accuracy_heatmap.png`. They answer different questions: actual state
transitions, connectivity growth, lost voting gain and conditional acceptance.
Inspect the paired coverage image alongside the critic accuracy image. The
collective surface and trade-off HTML pages are more useful as regenerable
offline study tools than as duplicated runtime bundles in Git.

No generated asset is automatically copied into a public `assets/` directory
or deliberately unignored. Full galleries, manifests and any review contact
sheets remain ignored. Before future publication, select the exact files,
confirm their hashes and readability, deliberately unignore only that set and
verify links against Git candidates. The 1.67 MB rotating surface and 2.03 MB
topology animation from the first full run exceed the usual 1 MiB GIF curation
target; they remain local and are not recommended as inline public previews.

The [topic README](README.md) and [module index](../README.md) distinguish the
serial analytical baseline from the laboratory's virtual scheduling and
communication models. Neither simulation nor passing checks establishes a
distributed LLM deployment; interpretation candidates remain pending author review.
