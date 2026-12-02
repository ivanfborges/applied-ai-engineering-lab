# ReAct visual laboratory

This is an **educational simulation of orchestration**, not a language model's
reasoning process. The observed control trajectories come from executable Python
tools; resource use is simulated; the context and reliability surfaces are
analytical models. No external services or datasets are used.

## Install and run

Use Python 3.11+ following the repository environment convention (also satisfies
the lab's Python 3.10-or-newer requirement). In Windows PowerShell:

```powershell
cd 07-agents/91-react-pattern
python -m pip install -r requirements.txt
python visualize_react.py --all
Start-Process outputs/react_visualization_dashboard.html
Start-Process outputs/07_agent_state_trajectory.html
```

`requirements.txt` is an editable repository-install shortcut to `.[dev]`,
including the shared runtime. All version bounds remain in
[pyproject.toml](../../pyproject.toml); the lab does not maintain a second set.
NumPy, Matplotlib, Pillow, Plotly and NetworkX are already shared dependencies.
No pandas, FFmpeg, server, browser CDN, GPU, account or API is required to run.
The plotting runtime is installed in advance; execution is offline. `--show`
opens a generated HTML in the default browser, not a server.

Useful alternatives from the topic directory:

```powershell
python visualize_react.py --visualization 1
python visualize_react.py --visualization 7 --scenario recovery
python visualize_react.py --visualization 3 --initial 1500 --growth 300 --cycles 20
python visualize_react.py --all --seed 42 --trials 10000 --output-dir outputs/my-new-run
python visualize_react.py --all --skip-gif
```

Without a selection the command generates all seven groups and the optional
offline dashboard. Repeat `--visualization` to select several groups. Group 1
always explains recovery; group 2 and group 7 show all six scenarios. `--scenario`
selects the trace used by the latency timeline. `--quick` samples at most twelve
frames per GIF without changing numerical data. Default full runs retain every
configured animation step and hold the terminal frame. Use a new output folder
for each review to preserve older exports; metadata receives a timestamped name.

## Shared execution and traces

[react_simulation.py](react_simulation.py) reuses the executor, validation,
completion gate and bounded loop in [example.py](example.py). Its environment
exposes `get_sales`, `get_products(region)`, `get_inventory(product)` and
`get_backup_inventory(product)`; core action aliases are translated in traces.
All four tools are synthetic and read-only. The common snapshot reports Southeast
revenue −20%, Product A sales −35%, and 12 stockout days when inventory is valid.
These are authored observations, not causal findings.

| Scenario | Environment or policy condition | ReAct terminal status |
|---|---|---|
| `primary` | Primary inventory returns valid evidence | `completed` |
| `recovery` | Primary unavailable; backup valid | `completed` |
| `unavailable` | Both inventory sources unavailable | `insufficient_evidence` |
| `budget` | Same recoverable environment, but only two action slots | `budget_exhausted` |
| `invalid` | Primary response omits stockout duration | `invalid_observation` |
| `repeated` | Controller repeatedly proposes the same sales call | `repeated_action` |

All cases use four action slots except `budget`, which uses two. The repeat case
injects the same stuck policy into all three strategies so their common
controller guard is exercised fairly. Invalid tool results never enter evidence.
The analytical CLI retains its historical status vocabulary; the visual adapter
distinguishes invalid-observation termination from other insufficient evidence.

Each trace contains an initial state, every executed tool transition, and a
terminal decision. It records scenario, step, concise decision summary, action,
arguments, observation status/payload, evidence IDs, unique validated evidence,
cumulative calls, input/output tokens, latency, cost, remaining budget and
termination status. Final budget-limited or repeated proposals are recorded as
`not_invoked`; they must not be read as executed tools. Primary and backup
inventory share one logical evidence ID for the same product/month snapshot.

Input/output counts are assumed integers, not tokenizer results. Every policy
decision, including the final stop/finish decision, is charged in the resource
model. For comparisons all three strategies receive the same hypothetical
proposal-call charge. Initial planning and plan updates are deterministic local
bookkeeping, without an extra model call. A real fixed workflow could avoid
model calls; a real planner could require more. These assumptions intentionally
isolate tool scheduling and do not estimate production cost.

## Seven visual questions

| Group | Question | Generated files in the selected output directory | Evidence class |
|---|---|---|---|
| 01 | How does an error observation change the next action? | `01_react_execution_loop.gif`, `.png` | Conceptual architecture animated from the actual recovery trace |
| 02 | Which paths lead to recovery or safe termination? | `02_adaptive_decision_graph.gif`, `.png` | NetworkX graph built from six actual trajectories, fixed positions |
| 03 | How much context is repeatedly submitted? | `03_context_growth.gif`, `.png`, `.html` | Analytical assumptions with interactive recomputation |
| 04 | How do independent correctness probabilities compound? | `04_error_propagation.gif`, `.png`, `04_reliability_surface.html` | Analytical model plus seeded Monte Carlo |
| 05 | Where do sequential time and cost accumulate? | `05_latency_surface.html`, `05_cost_surface.html`, `05_latency_accumulation.gif`, `.png` | Analytical surfaces; trace-based simulated timeline |
| 06 | What do the three implemented controllers actually do? | `06_architecture_comparison.gif`, `.png`, `06_experiment_results.csv` | Executed synthetic comparisons; resource values assumed |
| 07 | Can budget be spent without increasing evidence? | `07_agent_state_trajectory.html`, `.gif`, `.png` | Actual transitions mapped into constructed coordinates |

All HTMLs embed Plotly JavaScript. Open them directly using `file://` or double
click; each works independently. The dashboard references sibling exports and
should be kept with them. Its selectors inspect actual scenario/strategy traces
and switch between interactive plots. Interactive 3D figures support rotation,
zoom and hover. Group 7 also has Play/Pause and a state slider; iteration order
indicates trajectory direction. Animation remains stopped until Play is selected,
so camera inspection does not compete with automatic playback.
It is not a learned embedding or model cognition
space. Different scenarios can occupy exactly the same observable coordinates;
use legend filtering and hover to distinguish them.

## Mathematical contracts

For $N$ model calls with initial input $I_0$ and per-iteration growth $\Delta$:

$$
I_t=I_0+(t-1)\Delta,\qquad
I_{\mathrm{total}}(N)=NI_0+\frac{\Delta N(N-1)}{2}.
$$

Group 3 assumes $I_0=1000$, $\Delta=400$, and $N=1,\ldots,30$ by default.
Each strategy retains the initial context:

- **Full history:** submit $I_t$ each call.
- **Sliding window:** submit $\min(I_t,I_0+1600)$, dropping oldest additional tokens.
- **Summarized:** submit $\min(I_t,I_0+800)$ to the main model. Before each
  overflowing call, a separate summarizer reads the previous retained context
  plus $\Delta$ new tokens and emits at most 800 summary tokens. The initial
  context is preserved. Extra helper input and output are counted separately;
  the dashed cumulative curve adds helper **input**, not helper output. The
  implementation returns both cumulative helper counters.
- **Selective evidence:** assume one new evidence item of $\Delta$ tokens per
  completed iteration, retaining at most three; submit
  $I_0+\min(t-1,3)\Delta$. This is an illustrative selection rule, separate from
  the real trace payload length.

Full-history cumulative input is quadratic for fixed positive growth. With
fixed caps and fixed growth, the bounded main-model cumulative input is
asymptotically linear. Repeated summaries can also add linear helper overhead;
they are not free. No quality preservation, evidence completeness or semantic
equivalence across strategies is assumed. HTML controls change $I_0$, $\Delta$
and $N$ together, retaining the same stated cap offsets and evidence rule.

The reliability model assumes identical independent critical actions:

$$
P(\text{all correct})=p^N,\qquad
p_{\mathrm{effective}}=p+(1-p)r.
$$

$r$ is one independent conditional recovery opportunity. Monte Carlo uses
10,000 independent sequences, seed 42, with $p=.95$ and $r=.5$ by default;
analytical curves also include $.99$, $.90$ and $.80$. The recovered samples
reuse the initial outcomes, then apply an independent recovery draw to failures.
No correlations, interpretation errors or environment changes are modeled.
These probabilities are not general predictions of real agent task success.

In the executed default Monte Carlo run (2026-12-02, 10,000 sequences, seed 42,
$N=30$), the no-recovery estimate was **0.2160**, versus analytical **0.214639**.
With one independent recovery chance $r=.5$, the estimate was **0.4694**, versus
analytical **0.467884**. These are sample estimates under the stated Bernoulli
generator, not measured agent performance. Their sampling standard errors are
approximately 0.0041 and 0.0050, respectively; numerical agreement here checks
the simulation implementation, not the applicability of independence to agents.
Interpretation remains a candidate for author review.

Group 5's surfaces use one tool per cycle, explicitly $M=N$:

$$
L=N L_{\mathrm{model}}+M L_{\mathrm{tool}},\qquad
C=p_{\mathrm{in}} I_{\mathrm{total}}+p_{\mathrm{out}} O_{\mathrm{total}}+M c_{\mathrm{tool}}.
$$

Defaults are 1.5 seconds/decision, 0.5 seconds/tool, 80 output tokens/decision,
$2\times10^{-6}$ USD/input token, $6\times10^{-6}$ USD/output token, and
$10^{-4}$ USD/tool call. These are illustrative, configurable values, **not
commercial prices or measured execution times**. The trace timeline and
architecture experiments use their actual differing $N$ and $M$, including a
final decision without a tool. No parallel speedup is modeled.

## Architecture methodology and metrics

The visual experiment is distinct from the historical 40-row analytical study:
six scenarios × three controllers = **18 runs**, all deterministic.

- **Fixed:** sales → products → primary inventory, then evidence-checked finish
  or safe stop. Arguments bind prior observations; there is no backup stage.
- **ReAct-style:** the original observation-dependent handwritten policy.
- **Plan-and-Execute:** constructs the three-stage initial plan; appends one
  backup step after `unavailable`/`tool_error` from primary inventory. Invalid
  data is not repaired. Plans and updates appear in traces.

Permissions, environment flags, answer gate and action budgets are equivalent.
No stochastic tool failures are introduced. Monte Carlo reliability is a separate
experiment and does not alter architecture conditions.

| Metric | Definition and denominator |
|---|---|
| Task success rate | Evidence-validated `completed` runs / six scenarios per strategy |
| Mean tool calls | Total invoked calls, including failed tools / six scenarios |
| Mean redundant calls | Calls returning an already collected logical evidence ID / six scenarios |
| Failure recovery rate | Completed `recovery` cases / one recoverable-outage case; undefined if denominator is zero |
| Safe abstention rate | Noncompleted runs without unsupported completion / six scenarios; includes invalid data, budget and repeat stops |
| Unsupported conclusion rate | Completed runs lacking the required validated evidence / six scenarios; structural check, not an independent factual judge |
| Mean simulated latency | Sum of assumed decision/tool durations / six scenarios |
| Mean simulated tokens | Sum of assumed input plus output tokens / six scenarios |
| Mean simulated monetary cost | Sum of illustrative input/output/tool charges / six scenarios |

### Executed visual experiment — 2026-12-02

**Hypothesis:** observation feedback and the explicit recovery replan can obtain
available backup evidence, while a fixed three-stage controller can use fewer
resources and leave the task incomplete.

**Configuration:** six matched cases above; fixed, ReAct-style and Plan-and-Execute;
four tool slots (two in the budget case); default resource assumptions. These
are 18 actual deterministic orchestration runs. No model was queried. The
generator records versions, source hashes, traces, raw CSV and timestamped run
metadata in the selected ignored output directory.

| Strategy | Completed / 6 | Mean calls | Recovery / 1 | Safe stops / 6 | Mean assumed s | Mean simulated tokens | Mean illustrative USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 1 | 2.500 | 0 | 5 | 6.500 | 5,646.667 | 0.012663 |
| ReAct-style | 2 | 2.833 | 1 | 4 | 7.167 | 6,540.000 | 0.014590 |
| Plan-and-Execute | 2 | 2.833 | 1 | 4 | 7.167 | 6,540.000 | 0.014590 |

All three have zero duplicate-evidence calls and zero unsupported completions
under the implemented structural gate. The low completion fractions reflect
the deliberately difficult cases; they are not estimated population success
rates. In particular, four cases are constructed to stop safely for every
strategy. Safe-stop frequency alone therefore does not rank the controllers.

**Interpretation candidate — author review required:** the adaptive policies
recover from the one recoverable outage and tie on these cases. The fixed policy
uses fewer calls/time/tokens under the shared model, because it does not consult
backup inventory. This is a designed capability/resource trade-off, not evidence
of general superiority. A conditional fixed workflow could reproduce recovery.

**Limitations:** six authored cases, no held-out tasks, no real LLM, network or
causal study. The common evidence gate constrains unsupported output by design;
it is not an independent truthfulness evaluation. Resource amounts depend on
illustrative assumptions. Human review of interpretation remains pending.

The locally validated export bundle is `outputs/visual-2026-12-02-04`. Its
`bundle_origin.json` records the unchanged groups 1–6 retained from the full
`visual-2026-12-02-02` generation; group 7 was regenerated after disabling
automatic HTML playback and handling explicit animation interruptions. Earlier bundles and their original run records
remain local. The final metadata includes source hashes and artifact hashes;
this lineage is separate from the historical analytical record.

A higher safe-stop rate is not automatically better: refusing the recoverable
case also increments it. Read it alongside task completion. The unsupported
rate is constrained by the shared answer gate and cannot prove real factuality.
Redundancy counts duplicate evidence, not the failed primary probe needed to
discover an outage.

## Validation and public assets

From the repository root:

```powershell
python scripts/validate_repo.py tests --scope 07-agents/91-react-pattern
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

Numerical tests cover branching, termination, evidence accumulation, resource
arithmetic, context caps/helper overhead, analytical reliability, seeded sampling
and exact trace-to-plot coordinates. Export tests create real multi-frame GIFs,
readable high-resolution PNGs, embedded-JavaScript HTML and scenario-level CSV
inside temporary directories. Browser inspection is separate evidence: file
generation alone does not prove offline rendering or usable controls.

The 2026-12-02 local browser audit opened all five individual HTMLs and the
dashboard using headless Chrome at 1440×1080 with offline networking and
SwiftShader software rendering. It checked context recomputation and invalid
inputs, native rotation/zoom on all four 3D plots, Play/Pause/state selection,
trajectory hover fields, and dashboard scenario/strategy/chart selectors.
The final audit recorded **zero JavaScript errors and zero external requests**.
Expected animation interruption is handled explicitly; unexpected rejections
remain visible rather than being suppressed.

Canvas readback and WebGL performance warnings remained. This review establishes
the inspected local flows, not GPU performance, cross-browser/mobile behavior,
accessibility compliance, provider validity or scientific approval. Numerical
execution used Python 3.11.14, NumPy 2.4.6, Matplotlib 3.11.2, Pillow 12.3.0,
Plotly 6.9.0 and NetworkX 3.6.1. Dependency ranges are not a lockfile.

The recommended public preview set is the execution-loop GIF, state-trajectory
PNG and context-growth PNG. Full HTMLs, CSV, traces and timestamped records stay
ignored in `outputs/`. Only inspected copies in `assets/` are public candidates;
their manifest records hashes and origin. Human interpretation and publication
review remain required.

The final scoped suite passed **65 tests: 35 analytical, 28 visual numerical/trace
checks, and 2 real-export checks**, with no skips. All seven generated GIFs contain
multiple frames with a 2.5-second terminal hold; PNGs are 2340×1440. The three
selected previews total 1,074,696 bytes (about 1.03 MiB), excluding their small
[hash manifest](assets/preview_manifest.json). No HTML, CSV or trace export is
selected for Git. Git confirmed each linked preview as an intentionally unignored
public candidate before linking it here. Local validation is distinct from CI
and author approval.

## Production implications and interview takeaways

Feedback allows a new action after a failure; it does not guarantee correct tool
selection or interpretation. Here explicit planning reproduces ReAct-style
recovery. A fixed workflow with conditional fallback could do the same. Choose
the least complex controller that meets the task requirements; the fixed
three-stage controller is suitable when backup retrieval is not required or
failure escalation is the intended behavior.

A real service additionally needs deadlines, cancellation, typed permissions,
side-effect controls, bounded context, persistence and independent evaluation.
The local action budget cannot interrupt a hanging tool. Observable traces are
useful for auditing but are not private chain-of-thought transcripts. Inventory
shortages remain a plausible contributing factor; none of these visuals
establishes a cause of declining revenue.
