# Planning agents: visual execution laboratory

The visual phase extends the [analytical study](README.md) with an event-driven
simulator. It uses **synthetic tools and observations**, assumed durations/costs,
handwritten planning policies, seeded failures and local SQLite. There is no LLM,
legal calculation, network access or external dataset. The administrative-case
scenario illustrates coordination; its outputs are fictional evidence flags and
quotes, not technical or legal opinions.

## Run locally

Dependencies already live in the repository's canonical `pyproject.toml`. From
the repository root, using a stable Python 3.11+ environment:

```powershell
python -m pip install -e ".[dev]"
python 07-agents/92-planning-agents/visualizations.py
python 07-agents/92-planning-agents/visualizations.py --scenario replanning
python 07-agents/92-planning-agents/visualizations.py --scenario reliability --trials 10000
python 07-agents/92-planning-agents/visualizations.py --all
```

The default generates four core groups: decomposition, scheduling, replanning and
reliability. `--all` runs nine groups. Individual choices additionally include
`architectures`, `surfaces`, `retries`, `checkpoints` and `tradeoffs`. `--quick`
reduces animation frames only; it does not silently change experiment populations.
Use `--policy-trials` and `--tradeoff-trials` explicitly to change those samples.
`--skip-gif` retains PNG/HTML/experiment output without animations.

Every ordinary invocation creates a new UTC-stamped folder under this topic's
ignored `outputs/`. `--output-dir` accepts a new or empty directory; historical
records and reviewed assets are not overwritten. An offline `index.html` links
the generated artifacts. `run.json` records hypotheses, configuration, results,
source hashes, versions, interpretation candidates and limitations. Open HTML
files directly in a browser. Plotly JavaScript is embedded; no CDN is needed.

Launch the optional dashboard **from this topic directory** so its local dark
theme and disabled usage telemetry configuration are loaded:

```powershell
Set-Location 07-agents/92-planning-agents
streamlit run dashboard.py
```

The dashboard has task-count/graph/duration/failure/worker/retry/replan/budget/seed
controls, live graph and timeline, counters and an event ledger. Run executes to
completion or the selected interruption point. Advance processes one scheduling
boundary, which may emit several simultaneous state records. Reset starts a new
job. Inject changes a task's failure state; valid downstream outputs are first
invalidated. Interrupt writes a local checkpoint. Resume restores it. Changing
settings does not mutate an in-flight job: Run or Reset applies the new settings.
The comparison control uses the selected configuration and the same seed for all
four policies. The download contains observable execution data, not reasoning text.
Automatic interruption is checked at event boundaries: parallel dispatch can pass
the selected invocation threshold before the next boundary. It is a pause trigger,
not the engine's hard invocation budget. In-flight outcomes are treated as uncertain
on restoration and require remaining attempts to replay.

## Shared engine and event contract

[`simulation.py`](simulation.py) owns validation, task state, scheduling,
failure/retry/replanning rules and persistence. [`visual_experiments.py`](visual_experiments.py)
owns experiment populations and analytical models. [`visualizations.py`](visualizations.py)
only renders those results. [`dashboard.py`](dashboard.py) controls the same engine.
The original `example.py`, `from_scratch.py`, `experiments.py` and historical
12-row analytical record remain a distinct experiment protocol.

Each task has an identifier/name, dependencies, duration, cost, transient and
permanent failure probabilities, maximum retries, expected evidence sufficiency,
status, attempts, plan version, revision, output and validity. Supported status
labels are pending, ready, running, succeeded, failed, retrying, waiting, skipped,
invalidated and cancelled. Labels accompany colors; failed attempts are hatched.
An output can be reusable and structurally valid while insufficient for the goal.

Events carry sequence number, simulation time, event kind, task ID, plan version,
detail, a complete task-state snapshot and resource counters. Start records expose
symbolic `#dependency` references. Attempt records include start/end, outcome,
attempt number, version and charged cost. These records reconstruct the task
timeline, including waits and planner/model intervals. Events are observable
application state, not an LLM's hidden chain of thought.

The scheduler validates predecessor IDs and rejects cycles and unsupported task
types. It dispatches ready tasks in a deterministic topological order, respecting
the worker cap. The clock jumps to the next completion or retry boundary. Costs
are charged at dispatch, including failed/cancelled calls; partial duration does
not refund a dispatched attempt. Global cost/call/duration limits can terminate a
job even if some tasks succeeded. A goal requires sufficient, valid output from
the designated terminal task. Default fixtures make all required work its ancestors.

## Visual questions and artifacts

| Group | Question | Generated filenames |
|---|---|---|
| Decomposition | How does purpose become executable precedence? | `task_decomposition.gif`, `task_dependency_graph.png` |
| Scheduling | Which tasks can overlap, and when must they synchronize? | `sequential_vs_parallel.gif`, `critical_path_analysis.png` |
| Replanning | What must be invalidated after changing the evidence source? | `dynamic_replanning.gif`, `replanning_strategy_comparison.png` |
| Architectures | Where do planning/model decisions occur under four control policies? | `agent_architecture_comparison.gif`, `agent_strategy_metrics.png` |
| Reliability | How does horizon length interact with independence and shared outages? | `long_horizon_reliability.gif`, `horizon_reliability.png`, `theoretical_vs_empirical_reliability.png`, `correlated_failure_analysis.png` |
| Surfaces | How do horizon, per-attempt reliability and total attempt allowance interact? | `reliability_surface.html`, `retry_reliability_surface.html`, two `_preview.png` slices |
| Retries | How do bounded attempts and delay policies change outcomes and resources? | `retry_execution.gif`, `retry_success_heatmap.png`, `retry_cost_heatmap.png`, `retry_latency_distribution.png` |
| Checkpoints | What survives interruption, and what requires receiver deduplication? | `checkpoint_recovery.gif`, `restart_vs_resume.png`, `idempotency_demonstration.gif` |
| Trade-offs | Which simulated configurations are efficient or infeasible? | `planning_tradeoff_surface.html`, `pareto_frontier.png` |

Full generation creates 8 GIFs, 14 PNGs and 3 interactive HTMLs, plus the local
index, structured run record and SQLite demonstration state. PNGs use the Agg
backend; GIFs use PillowWriter, with no FFmpeg. GIFs have bounded frame counts,
stable positions and a final pause. Layout coordinates express graph depth or
actual simulation quantities, not a model embedding.

### Hierarchy versus dependency graph

The decomposition tree groups tasks by purpose: gather, analyze, synthesize. A
parent-child edge means containment. The execution DAG instead means that a task
needs a predecessor's validated output. These are different edge semantics and
are displayed as separate representations. The DAG uses fixed topological layers.
The highlighted critical path is a duration-based execution property, not a path
through the goal hierarchy.

### Makespan and utilization

For fixed durations and no failures, sequential time is $\sum_v t_v$. With enough
workers and negligible overhead, the DAG lower bound is the longest source-to-sink
path. The four-task fixture gives $3+5+4+2=14$ sequential units and
$3+\max(5,4)+2=10$ parallel units. These are analytical references independently
checked against the scheduler, **not wall-clock benchmarks**. Three duration
configurations and worker caps 1/2/3 expose saturation.

Busy worker time sums actual attempt occupancy. Idle worker time is
$W T-\text{busy worker time}$; utilization divides busy time by $WT$ for $T>0$.
Model-decision overhead, where configured, occupies elapsed time rather than a
tool worker. Cancellation truncates attempt occupancy at the simulated deadline.
No storage, operating-system scheduling or network overhead is measured.

### State reuse and replan semantics

The recovery fixture extracts a case, obtains insufficient primary evidence,
drafts a response and rejects the goal. One rule introduces a new fallback task.
Changing the draft's dependency invalidates that output and the final validation
transitively. The old source is explicitly invalidated and retired as skipped.
Partial recovery retains extraction; full restart repeats it. Repeated-call counts
count extra invocations of the same task ID; a new fallback ID is a new operation.

Fingerprints bind the task specification, manual revision and upstream output
fingerprints/content. Global plan version is display metadata: an unchanged task
does not become stale simply because another branch changed. External resource
versions must be explicit inputs/revisions; cached data are not assumed fresh.
Reconciliation runs before further dispatch, even when no budget remains.

### Four architecture approximations

| Policy | Assumed model placement | Scheduling |
|---|---|---|
| ReAct-style | One decision call before each attempted tool; latest observation can trigger fallback | Sequential |
| Plan-and-execute | Initial planner plus per-tool executor decisions; replan on rejected goal | Sequential |
| ReWOO-inspired | One initial symbolic-reference plan; replan if observations invalidate it | Sequential reference resolution |
| LLMCompiler-inspired | Same initial reference plan, ready-task dispatch across workers | Dependency-aware concurrent simulation |

Every simulated model call costs 0.2 cost units and 0.4 time units. These are
declared teaching assumptions, not provider prices/timings. All strategies use
the same tools, observations, fallback capability and goal gate. A plan version
change is counted as a replan even for the reactive policy, where it means the
controller selecting an alternate source. A reactive model decision is not
counted as a global planner invocation. Paper implementations and reported
benchmarks are not reproduced. There is no evidence of a real-model advantage.

### Independent and correlated reliability

For $n$ required independent tasks and per-attempt success $p$:

$$
P(\text{all succeed})=p^n,\qquad
P(\text{all succeed within }k\text{ attempts})=[1-(1-p)^k]^n.
$$

Here $k$ is **total attempts**; retries are $k-1$. The model assumes independent
attempts/tasks, a correct plan/evaluator and sufficient global budgets. It excludes
permanent errors, alternate routes and external effects. Interactive surfaces show
meaningful axes $n$, $p$, and goal success, with a total-attempt slider. Static
previews are labeled $p=0.95$ slices, not screenshots of rendered 3D surfaces.

The Monte Carlo study draws complete sequences of 100 Bernoulli outcomes for
each trajectory and compares five $p$ values with theory. Pointwise 95% Wilson
intervals describe binomial uncertainty; they are not simultaneous bands, and
horizons share trajectories. The statistical test uses a Hoeffding bound with a
union bound across all 500 cells, limiting the nominal family false-rejection
probability to 0.001 under the modeled independent trials.

The correlated study draws one job-wide outage with probability $q=0.08$ and
uses conditional task success $p=0.98$ otherwise. Its all-success probability is
$(1-q)p^n$. The independence comparison uses the **same marginal task success**,
giving $[(1-q)p]^n$. Positive correlation can increase all-success probability
relative to that matched-marginal independent model while concentrating risk
into shared catastrophic failures. “Correlation always reduces reliability” is
not a valid general conclusion.

### Failure and retry studies

No retries, fixed delay, exponential delay, full jitter and replan-after-exhaustion
share seeded per-task attempt outcomes. Fixed delay is 1 unit; exponential delay
after failed attempt $a$ is $2^{a-1}$ units; full jitter multiplies it by a seeded
uniform draw. Maximum retries is 2 in the policy comparison. Backoff changes
timing, not independent attempt success probability.

Transient cases use failure probability 0.4. Permanent permission and invalid-
argument cases stop after one call and have no eligible alternate authorized
operation. They are not made successful by repeating requests or by inventing
permissions. Replanning can choose the fixture's sufficient fallback only for
the recoverable source failure. The demo forces two failed attempts (three for
the replan policy so exhaustion is visible).

Heatmaps simulate one required task for failure probabilities 0–0.9 and maximum
retries 0–4. Shared draws pair retry budgets. Success is the fraction of accepted
trials; mean cost counts **all** attempted calls at one unit each. Box plots include
failed jobs. An early failure's short duration is not a fast successful job.

### SQLite and observable effects

The checkpoint comparison interrupts after two completed calls in a sequential
four-task job. The resumed job retains charged cost/time/calls and valid results.
The restart total adds discarded pre-interruption work to a fresh execution.
Checkpoint frequency is applied at event boundaries; simultaneous completions
may pass a nominal threshold together. In-flight attempts remain charged and may
be retried only within the remaining allowance. SQLite commits make the local
ledger persistent, but no power-cut or operating-system crash test was performed.

A separate simulated receiver commits a report write, then the worker is
interrupted before saving completion. Replay repeats the write without a stable
key. A unique stable business-operation key in the receiver's SQLite transaction
deduplicates the second effect. **Checkpointing alone does not provide exactly-once
effects.** This fixture is not a distributed transaction or remote-service test.

### Utility, hard constraints and Pareto efficiency

Eighteen explicit configurations vary workers (1/2/3), retries (0/1/2), and
replan cap (0/1), with paired seeds and per-attempt failure probability 0.12.
Each candidate's metrics aggregate actual simulator trajectories, including
failures. Evidence-coverage “quality” is the fraction of active tasks holding
sufficient valid output; retired source tasks are excluded. “Risk” is the fraction
of jobs with at least one failed attempt. These are observable proxies, not
semantic quality or expected business harm.

The utility is:

$$
U=Q-\lambda_c(C/20)-\lambda_t(T/40)-\lambda_r R.
$$

Fixed scales convert assumed cost/time units into dimensionless quantities;
they do not depend on sample extrema. Nonnegative weights express a chosen
penalty per normalized unit, not calibrated economic preferences. The offline
HTML allows editing weights and maximum **mean** cost/time. Engine budgets
separately cap individual trajectories. No feasible candidate means no selection,
regardless of utility. The plotted Pareto set minimizes mean cost/time and maximizes
empirical goal success; it does not include every utility term. Sampling uncertainty
can change the estimated frontier. Wilson reliability intervals are retained in
the run record.

## Executed visual diagnostic — 2026-12-02 (America/Sao_Paulo)

**Hypothesis:** dependency-aware dispatch reaches the critical-path bound when
workers suffice; partial recovery and persisted state reduce repeated work;
bounded attempts change success and resource use under the declared failure model.

**Configuration:** Python 3.11.14; NumPy 2.4.6, Matplotlib 3.11.2, NetworkX 3.6.1,
Plotly 6.9.0, Pillow 12.3.0, Streamlit 1.67.0; seed 92. Horizon simulations use
5,000 trajectories per each of five probabilities plus 5,000 shared-outage
trajectories. Retry policies use 200 jobs per scenario/policy (3,000 jobs total),
with a separate 50-cell retry heatmap. Trade-offs use 100 paired jobs for each
of 18 configurations (1,800 jobs). No wall-clock benchmark was run.

**Observed simulation metrics:**

| Diagnostic | Observed result |
|---|---|
| Four-task scheduling, 1/2/3 workers | 14/10/10 time units; critical-path bound 10 |
| Full restart after insufficient evidence | Goal accepted; 8 calls, cost 8, time 16 |
| Partial replan after insufficient evidence | Goal accepted; 7 calls, cost 7, time 14; extraction reused |
| No replan | 4 calls, time 8; goal rejected |
| Interruption then restart / checkpoint resume | 6 / 4 total calls, 22 / 14 total time units |
| Receiver replay without / with stable-key deduplication | 2 / 1 observable effects |

At $n=20,p=0.95$, independent-task theory is 0.35849; the Monte Carlo estimate is
0.3524 with pointwise 95% Wilson interval [0.33928, 0.36575]. Maximum absolute
Monte Carlo/theory difference over all 500 independent-model cells is 0.01055.
For the correlated case at $n=20$, the shared-outage formula gives 0.61420 and
the simulation gives 0.6044; incorrectly assuming independence with matched
marginals gives 0.12597.

For recoverable transient failures, observed goal success is 0.675 without
retries, 0.95 under each bounded delay policy, and 1.0 with the fixture's guaranteed
fallback after exhaustion. Mean simulated times are 1.000, 1.910, 2.040, 1.771 and
2.090 for no retries, fixed delay, exponential delay, jitter and replan, respectively.
The fallback is constructed to succeed, so its 1.0 is not an estimate of reliable
real-world recovery. Permission and invalid-argument controls remain unsuccessful
after one call under every policy.

The four architecture approximations all execute 12 tools on the insufficient-
primary fixture. Assumed model-call counts are 12/14/2/2 and simulated times
39.8/40.6/35.8/27.8 for ReAct-style, plan-and-execute, ReWOO-inspired and compiler-
inspired execution. Those differences follow the declared model placement and
scheduling rules; they are not measured properties of research systems.

The 18 trade-off configurations have empirical goal success from 0.37 to 0.99;
12 are Pareto-efficient for the selected three objectives, including ties.
These are finite-sample estimates from the authored seven-task environment.

**Interpretation candidates — author review required:** reuse saves exactly the
valid extraction work in this fixture; more workers stop helping at the graph's
useful concurrency; retries cannot repair missing authority. The independence
assumption, fallback capability and objective definitions materially determine the
displayed results. A known conditional workflow can reproduce the rule planner.

**Limitations:** no LLM, legal reasoning, actual parallel workers, remote receiver,
wall-clock latency/cost benchmark, operating-system crash or power-loss test was
executed. Timing and cost are modeled. Evidence coverage and failed-attempt
exposure are proxies. Selected previews and interpretations require author review.
Earlier analytical and visual runs remain separate dated records in ignored output
directories; they are never overwritten by new runs.

## Tests, validation and review

```powershell
python scripts/validate_repo.py tests --scope 07-agents/92-planning-agents
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Tests use small deterministic graphs, independent analytical makespan references,
bounded retries, failed goals, provenance changes, SQLite restore and receiver
deduplication. Real rendering tests export to temporary paths, never to reviewed
assets. AppTest exercises stepping, interruption, resume, reset, injection and
comparison. Browser validation is separate from those Python checks.

The executed local topic suite passed **90 tests**: 49 original analytical tests,
38 visual-simulation tests and 3 real-export/dashboard tests, with no pytest skips
or warnings reported. Additional focused AppTest runs verified changed task/worker
settings, repeated reset and a second resume without additional tool calls;
resumed execution persists its final progress. A Windows file-release regression
guards explicit SQLite connection closing. The full rendered record is
`outputs/visual-2026-12-02-04/run.json`; earlier runs remain preserved.

Headless Chrome on Windows passed **14 browser checks**, covering the live panel,
three offline HTMLs, total-attempt slider, 3D rotation and utility/hard-constraint
controls. There were no JavaScript/console errors or external network requests.
Seven Canvas2D readback / software WebGL ReadPixels performance warnings occurred.
Nine local Streamlit agent-API interactions independently checked configuration,
run, reset, stepping, interruption, repeated resume and comparison. The five-task, three-
worker, zero-failure control finished in 8 simulated time units at cost 5; resume
preserved those totals. These checks do not establish cross-browser, mobile,
accessibility, hardware GPU, CI, scientific or production validity. The browser CLI
daemon failed to retain a session; the installed local Playwright API provided
the successful browser validation.

The final full generation command was:

```powershell
python 07-agents/92-planning-agents/visualizations.py --all --output-dir 07-agents/92-planning-agents/outputs/visual-2026-12-02-04
```

That directory is now historical: omit `--output-dir` or choose a fresh directory
for a new run. The focused topic test command above, `syntax`, `links`, offline
`uv --no-cache --offline pip check --python <chosen-interpreter>`, and
`git diff --check` also ran. Syntax covered 711 public Python files; links covered
2,770 links in 424 Markdown files; all 103 installed packages were compatible.
The EN/PT root READMEs and existing module index were hash-checked as unchanged
during this visual phase. No commit, push or publication was performed.

Four public preview candidates were inspected in sampled frames, deliberately
unignored and checked as Git candidates before the topic README linked them:
task decomposition, sequential/parallel execution, dynamic replanning and long-
horizon reliability. They total 2,115,586 bytes (2.02 MiB); each GIF is 1020×595.
The [preview manifest](assets/preview_manifest.json) records asset/render-source
hashes, inspected frame indices, current dashboard validation hash and limits. Full
HTMLs, SQLite files, Monte Carlo records and other exports stay local and ignored.
The three interactive HTMLs embed their runtime and are approximately 4.6–5.6 MiB
each; their size is the reason they are regenerated locally rather than selected
as public previews. No new dependency or optional extra was introduced.

Author review of interpretations and publication remains distinct from generation,
automated checks and technical preview inspection. Root README evidence updates
are deferred until the author reviews this visual implementation and its assets.
