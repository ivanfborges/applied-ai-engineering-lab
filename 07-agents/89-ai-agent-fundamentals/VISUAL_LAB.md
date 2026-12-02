# Day 89 — Interactive AI Agent Learning Lab

This companion explores mechanisms with synthetic environments and explicit
mathematical assumptions. It runs locally without an LLM, network access,
credentials, GPU or FFmpeg. All costs are synthetic accounting units. Logical
steps and coordination rounds are not measured latency.

## Run and explore

Use Python 3.11+ to match the repository contract. The example itself remains
standard-library-only; the visual lab uses existing base dependencies NumPy,
Matplotlib, Pillow, Plotly and NetworkX. No new optional extra is required.
From the repository root:

```sh
python -m pip install -e ".[dev]"
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --all --headless --output-dir 07-agents/89-ai-agent-fundamentals/outputs/my-visual-run
```

On Windows/VS Code, select your isolated stable Python interpreter before
running. The generator uses `pathlib`, the Agg backend and PillowWriter, creates
its destination directory, and never opens a window. `--headless` is an explicit
compatibility option; generation is always headless. Reuse a destination only
when deliberately regenerating that run; use a new directory to preserve history.

Open `index.html` inside the chosen output directory. This is the unified
dashboard: select a learning module to load its self-contained HTML. Each page
also opens independently from disk. Plotly JavaScript and computed data are
embedded; no CDN or live Python server is needed. Three-dimensional plots can
be rotated and zoomed. Step controls reveal traces, and the execution pages
include Play, Pause and Restart. A separate Streamlit app is unnecessary here.

Individual commands use the same output option:

```sh
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization architecture
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization loop
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization action-selection
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization state-transitions
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization partial-observability
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization reliability
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization utility
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization execution
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization constraints
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization coordination
```

The default destination is the topic's ignored `outputs/visual-lab/`, independent
of the terminal working directory. `--output-dir` is relative to the current
working directory when a relative destination is supplied. Full HTML exports
are intentionally large because each embeds the offline Plotly runtime.
For a custom `local_outputs/day_89` destination, confirm it is ignored before
using it; the existing `outputs/` destination already has the repository's ignore
protection. No global ignore rules or dependency configuration are changed.

## Ten visual questions

| Group / command | Mechanism and interpretation | Main artifacts and adjustable parameters |
|---|---|---|
| 01 `architecture` | Which component controls the next operation? Five stable directed graphs trace conceptual request routes. Active nodes, solid executed edges and dashed pending/untaken paths distinguish execution. Chat is an interface; a multi-agent arrangement is not inherently more autonomous. | `01_architecture_comparison.gif`, `.svg`; architecture and route-step selectors in `01_architecture_control.html` |
| 02 `loop` | How do observations alter execution state? C reveals tracking, finds no carrier evidence and falls back to support; D ends unresolved. The GIF exposes observation, update, selection, validation and execution phases with current cost and state. A carrier miss models missing evidence rather than a transport exception. | `02_agent_execution_loop.gif`, `.html`; scenario, execution step, Play/Pause/Restart |
| 03 `action-selection` | How do information/cost ratios and prerequisites select a tool? The 3D surface shows the ratio, markers follow two tools, and the 2D regions show their decision boundary. | `03_action_selection.gif`, `03_action_score_surface.html`, `03_action_decision_regions.png`; dependency stage, both costs and heuristic information values |
| 04 `state-transitions` | Can a locally attractive action reduce cumulative return? A finite MDP compares immediate-reward greedy choice with exact future-return optimization. Transition labels show probabilities, net rewards and costs. | `04_state_transitions.gif`, `04_policy_comparison.png`, `04_mdp_explorer.html`, `04_mdp_results.json`; discount factor |
| 05 `partial-observability` | How does explicit evidence update a belief? A static hidden order state generates a probabilistic observation model. Selected positive signals update three-state beliefs; the simulator reveals the hidden state separately from the agent's belief. | `05_partial_observability.gif`, `05_belief_updates.png`, `05_belief_explorer.html`; observation index |
| 06 `reliability` | How do independent required decisions compound? Theory curves and a seeded Monte Carlo estimate distinguish formulas from simulation. | `06_reliability_decay.png`, `.gif`, `06_reliability_surface.html`, `06_monte_carlo_comparison.png`, results CSV; reliability and number of required decisions |
| 07 `utility` | How do preferences change an illustrative architecture choice? A fixed-quality/risk surface and architecture bars calculate utility; a separate Pareto view preserves the distinction between preference and dominance. | `07_utility_surface.html`, `07_architecture_utility_comparison.png`, `07_architecture_tradeoffs.gif`, `07_pareto_front.html`; surface quality/risk and three penalty weights; Pareto page cost preference |
| 08 `execution` | Do an adaptive loop and a known workflow need different trajectories? Baseline A–D reuse the analytical controllers; expanded E exposes a new valid route to the same objective. | `08_execution_comparison.gif`, `08_execution_dashboard.html`, `08_cost_comparison.png`, `08_execution_results.csv`; scenario and trace step |
| 09 `constraints` | When do retries, missing tools or tight limits prevent supported completion? Python generates bounded failure episodes and empirical heatmaps. Every retry costs units; unavailable or unaffordable tools are excluded before scoring. | `09_execution_constraints.html`, `09_success_heatmap.png`, `09_cost_heatmap.png`, `09_failure_recovery.gif`; budget 0–10, calls 0–6, failure probability 0/.25/.5/.75/1, primary/alternative availability, retries 0–2 |
| 10 `coordination` | How do local policies, messages and validation determine coordination overhead? Two actual Python queues implement supervisor and peer routing, including a missing-source rework cycle. | `10_multi_agent_coordination.gif`, `10_coordination_comparison.png`, `10_message_network.html`; topology and message index |

## Mathematical models and assumptions

### Action scoring and execution boundaries

For eligible action $a$ in state $z$, the policy computes
$\mathrm{score}(a,z)=I(a,z)/C(a)$, where $C(a)>0$ is execution cost and $I(a,z)$
is a nonnegative manually assigned information estimate. It is neither measured
information gain nor a calibrated success probability. Candidate order resolves
ties deterministically. A greedy ratio does not optimize all future consequences.

The visual runtime filters dependencies, permissions, availability, attempt
limits and remaining budget **before** scoring. The analytical `example.py`
retains its historical proposal-then-budget-check contract; its earlier dated
results are preserved. The baseline visual policy wraps that existing runtime.
Default A–D results match because no preferred action is unaffordable there.

Expanded E exposes `warehouse` at cost 2 with information estimate .95; support
estimate becomes .2. Chain, workflow and agent share the same tools, objective,
budget 9 and four-call limit. Chain/workflow retain an authored
order/carrier/support/warehouse sequence; the policy may choose warehouse earlier.
This is a design demonstration, not evidence of a general autonomy advantage.

### Finite MDP and return

The MDP has Start, Primary, Alternative, Verified, Success and Failure states.
Each action outcome specifies probability $P(s'\mid s,a)$, next state $s'$, gross
reward and nonnegative action cost. Net reward is gross reward minus cost. The
start's primary action pays net +1; the alternative pays −2. Primary verification
succeeds with probability .4, alternative verification with .95. Verification
costs 1; success gross rewards are 7 and 11 respectively, while failure gross
reward is −3. Verified evidence then permits a separate finish action paying +1.

$$
G=\sum_{t=0}^{T-1}\gamma^t r_t,\qquad
V(s)=\max_a\sum_{s'}P(s'\mid s,a)\,[r(s,a,s')+\gamma V(s')].
$$

$t$ counts transitions, $T$ is terminal trajectory length, $r_t$ is net reward,
and $\gamma\in[0,1]$ discounts future reward. Terminal values are zero. The
acyclic model permits exact backward evaluation. The greedy policy maximizes
immediate expected net reward and is then evaluated with the same full return.
Animations show a seeded sampled route, while bars show exact expectations.
Neither graph establishes that LLM agents solve MDPs or learn with RL.

### Beliefs under partial observability

States are Processing, In transit and Delivered with prior $(.4,.4,.2)$.
Positive dispatch-signal likelihoods are $(.1,.7,.4)$ and positive delivery-signal
likelihoods $(.05,.15,.8)$. Each signal is binary; its negative likelihood is the
complement. Hidden state is static; repeated observations are conditionally
independent given that state. The displayed positive sequence is deliberately
conditioned, not a random sample or evidence of real sensor calibration.

$$
b_{t+1}(s)=\frac{b_t(s)P(o_{t+1}\mid s)}{\sum_{s'}b_t(s')P(o_{t+1}\mid s')},
\qquad H(b)=-\sum_s b(s)\log_2 b(s).
$$

$b_t(s)$ is belief in hidden state $s$, $o$ is the received observation, and
$H$ is entropy in bits. The policy requests another observation until the
maximum belief reaches .9. Beliefs always sum to one; zero-probability evidence
raises an error. Entropy can increase for some observations. Real LLM state,
context and stored memories need not be Bayesian or calibrated.

### Reliability baseline

$P(\mathrm{success})=p^n$ assumes $n$ independent decisions, identical individual
correctness probability $p$, and that every decision must be correct. Curves use
$p\in\{.80,.85,.90,.95,.99\}$ and $n=1,\ldots,50$. The Monte Carlo experiment uses
100,000 trajectories of 50 uniform draws, seed 89, with common random numbers
across reliability levels. Standard error is
$\sqrt{p^n(1-p^n)/N}$ for $N$ trajectories. Related points across $n$ and $p$ are
correlated by construction. This is a formula verification, not agent evaluation.
Recovery and correlated errors fall outside this baseline; Group 09 is a separate
transport-failure model and must not be combined with these probabilities.

### Utility and Pareto dominance

$$
J=Q-\lambda_C C-\lambda_L L-\lambda_R R.
$$

$Q,C,L,R$ are normalized quality, cost, latency and operational risk; weights
$\lambda_C,\lambda_L,\lambda_R$ are nonnegative penalties that put them on a
shared utility scale. Architecture assumptions live in `ASSUMPTIONS` in
[lab_models.py](lab_models.py) and are exported with each run. They are not
measurements. Surface quality/risk controls hold those variables constant while
cost/latency vary; architecture bars use their own fixed rows and the same
weights. Forbidden actions remain excluded regardless of utility. Pareto
dominance considers greater quality and lower cost, latency and risk together;
the chart displays quality/cost with marker size encoding latency.

### Failures, trials and coordination

The failure model uses C with reliable initial order lookup. Each later attempt
independently fails with the selected probability; successes still require a
fixture evidence record. Only `transport_failure` permits retry; missing evidence
does not. Each tool gets at most one initial attempt plus the configured retries.
No action may spend beyond budget or execute after the call limit.

The interactive grid uses 64 seeded episodes per cell across 4,620 configurations.
The default panel (failure .5, both tools available, one retry) uses 1,000 episodes
per cell across 77 cells. Seeds start at 89 and are shared across configurations;
cell comparisons therefore use common random numbers. Heatmap frequency is
empirical fixture-supported resolution, not inferred production reliability.

Coordination uses sequential in-memory queues. Supervisor, Research, SQL and
Validation each have local inboxes, limited roles and fixed reactive policies.
SQL first omits provenance; Validation checks the reference total and both
source IDs, requests rework and only then approves. Supervisor mode forwards
through aggregation; peer mode sends worker evidence directly to validation.
Tool costs and coordination/validation costs are authored units; messages and
rounds are counted from actual queue traffic. This does not simulate concurrent
scheduling, network delay, security isolation or independent model errors.

## Implementation and verification

- [lab_models.py](lab_models.py): probabilities, MDP, synthetic execution and
  coordination policies; reuses [example.py](example.py) for baseline episodes.
- [lab_rendering.py](lab_rendering.py): stable scientific style, GIF/static
  rendering, offline HTML and reusable trace views.
- [visualization_lab.py](visualization_lab.py): ten generators, CSV/JSON outputs,
  gallery and source/package/artifact hashes in `run_manifest.json`.
- [tests/test_probability_models.py](tests/test_probability_models.py) and
  [tests/test_visual_simulation.py](tests/test_visual_simulation.py): numerical,
  execution, evidence, reproducibility and message contracts.

```sh
python scripts/validate_repo.py tests --scope 07-agents/89-ai-agent-fundamentals
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

See the execution record below for checks actually run. These commands do not
by themselves establish browser appearance, scientific validity, author approval
or production readiness.

## Publication checklist

- Reproduce a fresh run directory and retain source hashes, seed and package versions.
- Inspect numerical tests, real rendering checks and browser interactions separately.
- Review the actual CSVs/JSONs and interpretation candidates; preserve analytical records.
- Inspect recommended small previews for labels, readability and educational purpose.
- Before linking any preview publicly, copy only the selected files into a curated
  directory and deliberately unignore them; confirm Git sees each candidate.
- Keep full HTMLs, redundant GIFs, intermediate frames and run logs ignored.
- Check relative links and generated-artifact names after selection.
- Review optional root README integration manually. This visual task leaves the
  EN/PT root files unchanged and does not commit, push or publish anything.
- Author interpretation review and the final publication decision remain pending.

## Consulted rendering references

- [Matplotlib PillowWriter](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html)
  — GIF writer without FFmpeg; consulted 2026-12-02.
- [Plotly JavaScript function reference](https://plotly.com/javascript/plotlyjs-function-reference/)
  — offline chart updates with `Plotly.react`; consulted 2026-12-02.
- [NumPy Generator](https://numpy.org/doc/stable/reference/random/generator.html)
  — seeded local generators; consulted 2026-12-02. The consulted stable page
  currently documents 2.5; the actual run records installed NumPy 2.4.6.

## Executed visual record

**Date:** 2026-12-02, America/Sao_Paulo. Codex executed the full generator twice
in distinct ignored directories while refining presentation. The final working
run is `outputs/visual-2026-12-02-02/`; Group 02 was then regenerated in that
directory to correct the terminal frame's eligible-tools label. The earlier
`outputs/visual-2026-12-02-01/` is retained as an intermediate run. The analytical
record in `notes.md` was not replaced.

**Hypotheses:** an authored workflow can match the default policy on known
paths; an expanded tool set can change a score-based route; explicit resource
limits constrain supported completion; greedy immediate reward can differ from
future-return optimization. Probability simulations should agree with their
stated model rather than imply real-agent performance.

**Executed commands**, using the stable Python interpreter documented locally:

```sh
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --all --headless --output-dir 07-agents/89-ai-agent-fundamentals/outputs/visual-2026-12-02-01
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --all --headless --output-dir 07-agents/89-ai-agent-fundamentals/outputs/visual-2026-12-02-02
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --visualization loop --headless --output-dir 07-agents/89-ai-agent-fundamentals/outputs/visual-2026-12-02-02
python scripts/validate_repo.py tests --scope 07-agents/89-ai-agent-fundamentals
```

**Configuration and versions:** seed 89; Python 3.11.14 on Windows 10 build
19045; NumPy 2.4.6, pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0
and NetworkX 3.6.1. Costs, evidence fixtures, transition probabilities, priors,
likelihoods, utility assumptions and trial counts are specified above and in the
source. `run_manifest.json` inventories file sizes, hashes and source/package
versions. A scoped regeneration updates the manifest's selected-group field
while retaining the other artifacts already present in that destination.

**Observed results:**

- The final directory contains 42 files: 10 GIFs, 10 PNGs, one SVG, 12 HTMLs,
  two CSVs and seven JSONs including the manifest; total size about 56.4 MiB.
  HTMLs embed Plotly and account for most of that size.
- Group 08 exported 15 actual comparison records. A–D matched the original
  default statuses/costs and workflow/policy trajectories. All three controllers
  resolved E using warehouse evidence; the policy used two calls/cost 3, while
  the authored chain/workflow used four calls/cost 9 under the same limits.
- Exact MDP expected return at $\gamma=.9$ was 1.324 for immediate-reward greedy
  choice and 7.1395 for the future-return policy. These are calculated toy-MDP
  expectations, not estimated LLM performance.
- The selected Bayesian sequence ended with Delivered belief 0.977332 and
  entropy 0.157242 bits. At the preceding 0.888889 belief, the policy correctly
  requested another observation rather than stopping below its .9 threshold.
- At $p=.95,n=10$, theory gave 0.59873694 and Monte Carlo frequency was 0.59993
  over 100,000 trajectories, standard error 0.0015500. Maximum absolute
  theory/simulation difference across the 250 exported points was 0.00371963.
- In the 1,000-trial default failure panel, budget 7/call limit 3 gave supported
  resolution 0.268 and mean cost 6.02. Budget 10/call limit 6 gave 0.504 and
  mean cost 7.98. These paired seeded cells are not independent populations.
- Both coordination protocols completed after source-provenance rework.
  Supervisor routing sent 11 messages, used three tool calls, eight logical
  rounds and cost 10. Peer routing sent 14 messages, used three tool calls,
  six logical rounds and cost 14. No wall-clock speed comparison was run.

**Verification:** the focused suite passed 107 cases in four isolated files,
including two real temporary-export tests, with no skips or test warnings.
An initial Bayesian test exposed that the shorter observation sequence reached
only 8/9 belief; the scenario was extended with one more explicit observation,
and regression coverage retains the below-threshold intermediate decision.
All GIF frames decoded; source/artifact hashes and ignored-output status were
checked. The root EN/PT READMEs and private raw-source hash remained unchanged
during this visual task.
Repository checks also passed: syntax for 688 Python files, 2,668 internal links
across 410 Markdown files, compatibility of 103 installed packages via
`uv --no-cache --offline pip check`, and `git diff --check`.

The local Chrome 158.0.8127.89 review passed 58 checks across 12 pages, including
live controls, rapid-slider consistency, Play/Pause/Restart, 3D camera updates,
missing evidence, zero budget, unavailable tools and the gallery iframe. It
reported no JavaScript/console errors and no external HTTP requests. Software
WebGL/Canvas emitted performance/readback warnings. The CLI initially could not
write its external cache; review used the already installed Playwright API with
local review artifacts. Cross-browser, mobile, full accessibility, hardware GPU
performance and GitHub rendering were not validated.
The SVG was visually inspected as an embedded offline image after Chrome's
direct SVG-document screenshot timed out; the artifact itself was not altered.

**Interpretation candidates — author review required:** known paths can make a
workflow sufficient; a policy's apparent advantage in E comes from allowed
action ordering and the authored scores. More retry allowance can spend budget
needed for fallback. Peer communication reduced logical rounds in this protocol
while increasing messages and assumed cost; it does not establish a general
coordination winner. None of these synthetic studies establishes production
quality, causal business impact or author-approved conclusions.

**Recommended preview candidates**, inspected as local outputs and still ignored:

| Candidate | Educational reason | Approximate size |
|---|---|---:|
| `01_architecture_comparison.svg` | Inspectable control-flow distinctions without a large animation | 41 KiB |
| `02_agent_execution_loop.gif` | Observation, state, fallback and explicit unresolved termination | 781 KiB |
| `08_execution_comparison.gif` | Equivalent default paths and the expanded-tool counterexample | 249 KiB |
| `06_reliability_decay.png` | Compact mathematical baseline with clearly stated assumptions | 101 KiB |

No preview was copied into a public assets directory or unignored. Full runs,
HTMLs and intermediate review images remain local. Preview selection, root
README integration and the final publication decision remain with the author.
