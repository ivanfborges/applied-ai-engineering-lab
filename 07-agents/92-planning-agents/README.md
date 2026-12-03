# Day 92 — Planning Agents

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

How can a multi-step job change its plan without repeating valid work or reusing
stale results? Plan-and-execute separates task decomposition from execution.
This study makes the plan, dependency checks, completion gate and recovery
policy explicit using Python's standard library. The planner is **handwritten
and deterministic**, with one alternative source strategy; no LLM is executed.

## A small document job

The synthetic job extracts a document ID, retrieves a fictional handbook entry,
builds a draft and checks its evidence. Every task can complete while the final
check returns `False`: a missing source is a valid retrieval observation, not
successful completion of the user's goal. The controller can replace the source,
retain extraction and recompute the draft and check.

The executor rejects duplicate IDs, unknown tools, missing dependencies and
cycles before running any tool. Tasks receive only their declared dependencies.
Result fingerprints bind task arguments, revision and upstream records. A changed
source invalidates its descendants **before** execution resumes, including when
the remaining call budget is zero. Changes to tool code require a task revision
bump; hidden changes to an external resource would need explicit version inputs.

All documents, source text and failures are **synthetic**, defined in code.
There is no public dataset, network access, model download or credential use.
The evidence gate checks the fixture's exact quote, document ID and source name;
it is not a semantic or factual verifier. This pattern is useful for document
processing, research and analysis jobs with dependencies and recoverable branches.
A known process can use a deterministic conditional workflow directly.

## Files and execution

| File | Purpose |
|---|---|
| [example.py](example.py) | Sequential DAG executor, provenance-bound reuse, JSON checkpoint functions and synthetic tools |
| [from_scratch.py](from_scratch.py) | Bounded recovery controller and pause/resume CLI |
| [experiments.py](experiments.py) | Static, full-restart, partial-replan and resumed controls on three scenarios |
| [notes.md](notes.md) | Planning models, reliability assumptions, invalidation and persistence trade-offs |
| [tests/test_planning.py](tests/test_planning.py) | Dependency ordering, budgets, invalidation, retries, checkpoints and CLI tests |
| [interview_questions.md](interview_questions.md) | Questions tied to these execution contracts |
| [references.md](references.md) | Primary papers and official documentation |
| [simulation.py](simulation.py) | Shared event-driven visual simulator with scheduling, retries, replanning and SQLite state |
| [visual_experiments.py](visual_experiments.py) | Seeded reliability, retry, architecture, checkpoint and trade-off studies |
| [visualizations.py](visualizations.py) | Nine groups of offline GIF, PNG and interactive HTML exports |
| [dashboard.py](dashboard.py) | Local Streamlit controls for the shared simulation state |
| [VISUAL_LAB.md](VISUAL_LAB.md) | Visual questions, assumptions, equations, execution and validation evidence |
| [Simulation tests](tests/test_simulation.py) / [export and dashboard tests](tests/test_visual_exports.py) | Scheduling/recovery invariants, real temporary exports and stateful AppTest controls |

From the repository root, with Python 3.11+:

```powershell
python 07-agents/92-planning-agents/example.py
python 07-agents/92-planning-agents/example.py --primary-available
python 07-agents/92-planning-agents/from_scratch.py
python 07-agents/92-planning-agents/from_scratch.py --max-replans 0
python 07-agents/92-planning-agents/from_scratch.py --backup-unavailable
python 07-agents/92-planning-agents/from_scratch.py --max-calls 6
python 07-agents/92-planning-agents/from_scratch.py --primary-available --fail-first 1
python 07-agents/92-planning-agents/experiments.py
```

The baseline reports `completed` with `goal_achieved: false`. Default recovery
reports `succeeded` in seven calls. Failed goals and exhausted budgets are valid
simulation outcomes reported in JSON; invalid configuration fails the CLI.
`max_retries=1` allows **two total attempts** for a task signature. Failed calls
consume the same global call budget as successful calls. Only `TransientError`
is retried; `TaskError` is permanent and unexpected exceptions propagate.
The controller has at most one recovery strategy even with a larger replan cap.

Use a **new checkpoint filename** for a new job:

```powershell
python 07-agents/92-planning-agents/from_scratch.py --pause-after 1 --checkpoint 07-agents/92-planning-agents/outputs/my-job.json
python 07-agents/92-planning-agents/from_scratch.py --resume --checkpoint 07-agents/92-planning-agents/outputs/my-job.json
```

The second command updates that working checkpoint intentionally. Keep the same
scenario flags and budgets when resuming the same job; CLI configuration is not
stored in the checkpoint. Changed task inputs trigger invalidation and keep the
global consumed-call counter. A checkpoint is a trusted local, single-job artifact;
it contains task results, attempts, permanent failures and the active recovery
stage. It has schema checks but no authentication or multi-writer coordination.

For an append-only experiment record, choose a new output path; existing run
files are rejected rather than overwritten:

```powershell
python 07-agents/92-planning-agents/experiments.py --output 07-agents/92-planning-agents/outputs/my-new-run.json
```

Runtime uses the standard library only. Tests use the canonical `dev` extra:

```powershell
python -m pip install -e ".[dev]"
python scripts/validate_repo.py tests --scope 07-agents/92-planning-agents
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

## Executed synthetic diagnostic — 2026-12-02

**Hypothesis:** preserving valid extraction avoids one repeated operation during
source recovery; a saved checkpoint preserves call accounting after a pause.

**Configuration:** Python 3.11.14; standard library; three authored scenarios ×
four strategies = 12 rows; call cap 12, one retry and at most one replan for the
controller. No failures are injected in this comparison; the separate tests cover
transient/permanent errors and retry exhaustion. No randomness or seed is needed.
The resumed control pauses after one invocation, writes JSON, loads a new state
and continues. Full dated record: `outputs/2026-12-02-analytical-01.json` (ignored),
with UTC timestamp, Python version, source hashes, configuration and all rows.

**Observed calls / goal result:**

| Synthetic scenario | Static plan | Full restart on backup | Partial replan | Pause then partial replan |
|---|---|---|---|---|
| Primary source available | 4 / true | 4 / true | 4 / true | 4 / true |
| Primary missing, backup available | 4 / false | 8 / true | 7 / true | 7 / true |
| Both sources missing | 4 / false | 8 / false | 7 / false | 7 / false |

**Interpretation candidate — author review required:** one preserved extraction
saves one call in both recovery scenarios. Reusing that result does not supply
missing evidence: the unavailable case remains unsuccessful. A conditional
workflow can reproduce this deterministic recovery strategy.

**Limitations:** these authored cases measure operation counts, not general goal
success probabilities, latency, tokens, cost or model quality. The pause/resume
control is cooperative and uses pure tools. A unit test injects an exception
after a pre-invocation checkpoint; no operating-system crash or external
side-effect recovery experiment was performed. Interpretation review is pending.

## Takeaways and boundaries

- Structural plan validity, task completion and goal success are separate checks.
- Retrying repeats an operation; replanning changes the remaining strategy.
- Reuse requires input and dependency provenance, not merely a completed task ID.
- Persisted counters prevent a restart from silently replenishing call attempts.
- Checkpoints do not guarantee exactly-once effects. A crash between an external
  write and result persistence can cause replay; remote idempotency or transactions
  require a separate design.

The analytical entry points above remain first-principles educational executors,
not production frameworks. Their execution is sequential even when the DAG has
independent branches. They provide no
wall-clock timeout, cancellation of hanging tools, backoff, remote authorization,
distributed scheduler or power-loss durability guarantee. Call caps bound invocation
counts, not elapsed time. The separate visual lab below adds event-clock concurrency,
Monte Carlo comparisons and local SQLite recovery demonstrations. Real distributed
execution and an LLM planner evaluation remain **proposed, not executed**.

## Interactive visual execution laboratory

The [visual guide](VISUAL_LAB.md) connects nine reproducible groups: decomposition,
scheduling/critical path, dynamic replanning, four architecture approximations,
long-horizon reliability, 3D retry surfaces, retry policies, SQLite recovery and
Pareto/utility trade-offs. All plots consume shared simulation events or explicit
mathematical models. Costs and durations are assumed units; no wall-clock performance
or provider benchmark is reported. The administrative-case scenario is fictional
and performs no legal analysis.

From the repository root:

```powershell
python -m pip install -e ".[dev]"
python 07-agents/92-planning-agents/visualizations.py
python 07-agents/92-planning-agents/visualizations.py --scenario replanning
python 07-agents/92-planning-agents/visualizations.py --all
```

The default generates four core groups; `--all` includes all nine. New dated
folders under ignored `outputs/` retain complete results, traces, PNG/GIF/HTML
artifacts and an offline index. Interactive HTML embeds Plotly; no API credentials,
FFmpeg or network is needed. Full HTMLs are intentionally kept local because each
embeds the JavaScript runtime. SQLite state is a local teaching ledger, not a
distributed execution service or an exactly-once effects guarantee.

For the optional dashboard, change into this topic directory to load its local
dark theme, then run:

```powershell
streamlit run dashboard.py
```

The panel can step an event boundary, run, inject a failure, interrupt, resume,
reset and compare strategies. It preserves a live job across interactions and
shows declared dependencies, attempts, counters, budgets and event records.
Changing settings starts a new configuration only when Run or Reset is selected.

Interpretation and publication review remain **author review required**. The
original 12-row analytical study above remains separate from these visual studies.

The executed visual run uses seed 92, 5,000 trajectories per reliability setting,
200 jobs per retry-policy scenario and 100 jobs per each of 18 trade-off candidates.
The [visual guide](VISUAL_LAB.md#executed-visual-diagnostic--2026-12-02-americasao_paulo)
records actual results and assumptions. Full run: `outputs/visual-2026-12-02-04/`.
It contains 8 GIFs, 14 PNGs and 3 interactive HTMLs, plus an offline index and
structured evidence. The topic suite passed 90 tests. A local headless Chrome
review passed 14 checks with no JavaScript errors or external requests; seven
Canvas/WebGL software-rendering warnings remain a validation limitation.

Four technically inspected previews are intentionally unignored candidates for
author review, totaling 2.02 MiB. The [manifest](assets/preview_manifest.json)
records asset/source hashes, frame-inspection scope and validation limits. Full
HTMLs are roughly 4.6–5.6 MiB each and remain regenerable local artifacts.

**Decomposition:** containment in a goal hierarchy and precedence in a task DAG
have different meanings.

![Goal hierarchy followed by dependency-aware execution of a synthetic case](assets/task_decomposition.gif)

**Scheduling:** independent branches overlap; the final join waits for both.
Fourteen and ten are simulated time units, not measured wall-clock seconds.

![Sequential and two-worker event-driven Gantt timelines](assets/sequential_vs_parallel.gif)

**Replanning:** an insufficient source can finish successfully as a tool call.
Replacing it invalidates the dependent draft and validation while preserving
valid extraction.

![Partial source recovery with explicit stale-output invalidation and state reuse](assets/dynamic_replanning.gif)

**Reliability:** longer required trajectories reduce all-success probability under
the stated independence model. Empirical and correlated-failure comparisons are
available in the generated local plots and the guide.

![Analytical independent-task reliability as execution horizon increases](assets/long_horizon_reliability.gif)
