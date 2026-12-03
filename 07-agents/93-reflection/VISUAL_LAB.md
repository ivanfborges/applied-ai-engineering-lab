# Reflection and self-correction: offline visual laboratory

[Topic overview](README.md) · [Theory](notes.md) · [Generator](visualizations.py)

The lab makes feedback, candidate revision, acceptance and termination observable.
It separates exact probability calculations, deterministic candidate traces and
seeded stochastic experiments. **No LLM is executed**, and no result establishes
real model reasoning quality, production reliability or current API pricing.
All tasks and errors are synthetic. Interpretations require author review.

## Run locally

Use stable Python 3.11+ and the canonical dependencies in
[pyproject.toml](../../pyproject.toml). No new dependency file or optional extra is
needed beyond the existing base runtime and `dev` for tests:

```powershell
python -m pip install -e ".[dev]"
python 07-agents/93-reflection/visualizations.py --all
python 07-agents/93-reflection/visualizations.py --only probability
python 07-agents/93-reflection/visualizations.py --only cycles
python 07-agents/93-reflection/visualizations.py --only cost
python 07-agents/93-reflection/visualizations.py --only evaluation
python 07-agents/93-reflection/visualizations.py --all --seed 42 --quick
python 07-agents/93-reflection/visualizations.py --only execution --show
python scripts/validate_repo.py tests --scope 07-agents/93-reflection
```

Without a selection the generator runs execution, quality, probability and cycles.
`--all` runs all eleven groups. `--quick` reduces stochastic replications to four
seeds × 60 tasks per seed and a 4×4 evaluator grid; full mode uses twelve seeds ×
250 tasks and a 6×6 grid. Both run Monte Carlo populations 100, 1,000 and 10,000.
Mathematical and deterministic teaching states stay intact in quick mode.
Monte Carlo population sizes and transition assumptions are parameters of the
reusable simulation functions in [lab_simulation.py](lab_simulation.py).

Each invocation creates a new timestamped `outputs/visual-…/` directory with
`animations/`, `figures/`, `interactive/`, `experiments/` and an offline `index.html`.
The run record contains versions, configuration, source hashes and artifact hashes.
Earlier analytical and visual records are never overwritten. Open the index or
an individual HTML directly in a browser. Plotly is bundled in every standalone
HTML; no CDN, server, cloud account, key or network access is required.

Saving always uses Matplotlib's Agg backend, with 1920×1120 PNGs and bounded
1020×595 GIFs at 1.5 frames/second. GIFs retain every discrete teaching state and
use Pillow, not FFmpeg. `--show` opens the saved stills in the OS image viewer;
it does not change the export backend. Normal generation opens no windows.

## Questions and output groups

| Group / CLI value | Question | Generated files (local, ignored unless selected below) |
|---|---|---|
| 1 / `execution` | Which component owns each transition and targeted repair? | `reflection_execution_loop.gif`, `.png` |
| 2 / `quality` | Is the latest candidate the best, and why did each loop stop? | `quality_trajectories.gif`, `.png`, `.csv` |
| 3 / `probability` | When do correction gains exceed regression losses? | `correctness_convergence.gif`, `.png` |
| 4 / `surfaces` | How do correction, regression, initial quality and horizon interact? | `correction_regression_surface.html`, `marginal_improvement_surface.html`, `fixed_point_heatmap.png`, `correction_regression_surface_preview.png` |
| 5 / `monte-carlo` | Do simultaneous random transitions reproduce the exact model? | `monte_carlo_reflection.gif`, `monte_carlo_validation.png`, `monte_carlo_results.csv` |
| 6 / `state` | Which validation dimensions improve or regress? | `agent_state_space_3d.html`, `agent_state_space.gif`, `.png` |
| 7 / `cycles` | How much repeated work does the cycle detector avoid? | `cycle_detection.gif`, `.png`, `controller_comparison.png`, `controller_execution_logs.csv` |
| 8 / `cost` | When does the estimated gain fail to justify another revision? | `cost_quality_tradeoff.gif`, `.png`, `marginal_utility.png`, `policy_pareto_frontier.png`, `cost_quality_results.csv`, `cost_policy_summary.csv` |
| 9 / `evaluation` | How do false accepts and false rejects change outcomes? | `evaluator_reliability_heatmaps.png`, `evaluator_reliability_dashboard.html`, `evaluator_reliability_results.csv` |
| 10 / `proxy` | Can an improving proxy hide deteriorating factual quality? | `proxy_score_vs_true_quality.gif`, `.png`, `proxy_optimization.png`, `proxy_optimization_results.csv` |
| 11 / `policies` | How do complete policies compare under a common allowance? | `reflection_policy_dashboard.html`, `reflection_policy_comparison.png`, `reflection_policy_results.csv`, `reflection_policy_summary.csv`, `policy_termination_distribution.csv` |

Blue denotes generation/candidates, purple evaluation/critique, orange revision
and stagnation, green acceptance/correction, red regression/failure and gray
baseline/inactive elements. Multi-policy charts use distinct line colors, labeled
markers and explicit status text; a policy color is an identity, not a truth label.

## Candidate states and controller contract

The authoritative invoice is quantity 3 × unit price 120.00 = total 360.00 BRL.
Amounts use integer cents. `Q=1-failed_checks/4`, with source checks for quantity,
unit price, total and currency. Guided repair changes one identified field.
Blind deterministic retry repeats the candidate. Oscillation repairs one defect
and reintroduces the other. Regression explicitly corrupts previously valid
fields; a metadata-only revision creates changing candidates with flat quality.
Five policy families plus a second bounded control make both stagnation and cycle
termination visible. Scores come from actual candidate transformations.

The visual controller reuses the original source validator, feedback type and
exact JSON fingerprint contract. The original analytical implementation stays
unchanged. Visual traces add error-signature tracking, a resource ledger, utility
decisions and explicit `disposition` (`accepted` / `escalated`). Escalation records
an unresolved local result; it does not contact anyone. Acceptance precedes cycle,
budget and stagnation termination; rejected runs return no accepted candidate.
Best score is diagnostic, and ties keep the earliest candidate. Patience counts
gains that fail to exceed the previous best by more than 0.01. Error-signature
repetition is shown but is not alone proof of a cycle.

The cycle comparison starts at state A=(360.00, null) and alternates with
B=(300.00, BRL), both Q=0.75. It uses cap 6 and enhanced patience 5 so cycle
detection fires before stagnation. A growing time graph shows repeated visits;
CSV stores full candidates, abbreviated fingerprint labels and error signatures.
Detection compares exact canonical JSON, not the abbreviated SHA-256 display labels.
Unlike the earlier analytical
run, it starts with one defect; revision counts must not be mixed across runs.

Validation-space axes are explicit checks: factual fidelity is the fraction of
quantity, price and currency matching the source; completeness is the fraction
of the four fields present; numerical consistency is the total matching the
source-derived total. Only the discrete point (1,1,1) is accepted. The translucent
HTML volume is a small display tolerance around that endpoint, not a relaxed gate.
Open circles indicate initial states, diamonds best states, x rejected/repeated
states and ordinary circles intermediate states. Markers may overlap when all
three derived dimensions coincide. This is not a learned embedding/activation space.

## Mathematical model and stochastic validation

Forced revision obeys

$$
p_{t+1}=a+(1-a-b)p_t,\qquad \Delta p_t=a(1-p_t)-bp_t.
$$

For $a+b>0$, $p^*=a/(a+b)$ and
$p_t=p^*+(1-a-b)^t(p_0-p^*)$. For $a=b=0$, the initial probability stays fixed
and the fixed-point ratio is undefined. For $a=b=1$, the process oscillates
unless $p_0=0.5$. Convergence requires $0<a+b<2$; a negative multiplier yields
damped oscillation. A fixed point is not automatically reached.

The finite-horizon surface recomputes the recurrence in the browser for every
grid point as initial probability and horizon change. The marginal surface uses
the actual one-step equation, with a zero plane. Both allow rotation, zoom and
hover. The heatmap masks the undefined origin. Camera movement changes the view,
not the model. No decorative data surface is used.

Monte Carlo starts with independent Bernoulli($p_0$) candidates. Each iteration
computes both transition types from an immutable previous state. Full runs use
12 seeds and three populations over twelve transitions, with $p_0=0.7$, $a=0.3$,
$b=0.1$. The animation shows one 100-particle population. Bands show across-seed
variability; they do not quantify real-world LLM uncertainty. These forced-revision
models are separate from controllers that stop on acceptance.

## Costs, utility and Pareto comparisons

| Operation | Synthetic cost | Sequential latency units | Assumed tokens |
|---|---:|---:|---:|
| Initial generation / Best-of-N sample | 2.0 | 2.0 | 120 |
| Evaluation | 0.5 | 0.4 | 40 |
| Revision proposal, including blind resampling | 1.5 | 1.3 | 90 |

These are configurable `CostModel` inputs, not observed provider measurements.
Totals include every actual call. A revision implies another evaluation.
Operation labels follow the controller interface: even a fresh blind resample
is a reviser invocation, while Best-of-N uses generator invocations. The assumed
cheaper revision calls therefore affect this cost comparison; equalizing prices,
tokens and durations for equivalent model requests would be a different scenario.
No economic advantage is inferred independently of these assumptions.
Utility continues only when $V\widehat{\Delta Q}>C_{R}+C_E+
\lambda(L_R+L_E)$. The experiment fixes $V=12$, $\lambda=0.2$. Its estimator uses
a declared initial gain prior 0.25, then the most recent positive observed gain;
it has no future-state access. That estimator can be wrong and is not calibrated.
Acceptance or another termination bypasses utility because no next revision is
considered. Missing utility points are not zero-valued decisions.

The cost study runs three policies × four caps × utility on/off = 24 traces.
The frontier minimizes cost and maximizes final diagnostic quality, not acceptance.
A high-quality rejected output remains rejected. Cost per successful task is
undefined when a policy has no successes; CSV uses an empty/NaN cell.

## Evaluator experiment: avoid oracle leakage

The noise channel samples FPR=P(predicted accept | incorrect) and
FNR=P(predicted reject | correct). Latent truth is needed to simulate the channel,
but the returned feedback contains only the noisy bit and generic `unverified`
error. It never includes field defects, reference values or true quality. The
uninformed reviser proposes a random field from a fixed public candidate
distribution, without consulting the audit. The deterministic validator audits
results after controller decisions are complete.

The reliability grid pairs tasks, proposal streams and budgets between noisy
and exact-bit gates; both use the same uninformed revision algorithm and enhanced
stopping. At FPR=FNR=0, their execution traces agree. The exact control deliberately
supplies a reliable verification bit, not reference-answer repair instructions.

Metric denominators are explicit in code, CSV and plots:

- True success: accepted and correct / all tasks.
- Correction: initially wrong, finally accepted and correct / initially wrong.
- Regression: initially correct, last candidate wrong / initially correct,
  regardless of whether that last candidate was accepted.
- False acceptance / all tasks; also / final incorrect candidates, and / accepted
  candidates. These are distinct rates and none is an estimate of the channel's FPR.
- Unnecessary revision: initially correct tasks with any revision / initially correct.
- Mean revision/evaluator/cost: all tasks; P95 latency: pooled task latencies.
- Cost per successful task: total cost of all attempts / accepted correct tasks.

Undefined ratios stay NaN. The noise probabilities represent no commercial model.

## Common-distribution policy comparison

Four fields are independently proposed correctly with probability 0.8, so initial
all-correct probability is $0.8^4=0.4096$. Each seed batch supplies identical
initial candidates across seven policies. Each gets an allowance of 12 total
generation + evaluation + revision calls. Single generation can leave allowance
unused. Best-of-N draws six independent candidates (including the paired initial
draw), evaluates each using a noisy binary judge, selects the first highest score
and reports selection acceptance. It has six generations/evaluations and no
revisions; selection samples are not mislabeled as revision calls.

Single, blind resampling, Best-of-N and noisy reflection use FPR=FNR=0.1. Stochastic
blind retry resamples independently; this differs from the deliberately repeated
candidate in the deterministic failure illustration. Guided and bounded policies
use source-bound defect feedback and a proposal rule that may spoil a field with
probability 0.15 (the sampled alternative can still be correct). Independent
validation in this dashboard uses exact source checks plus direct deterministic
repair. This is an explicitly privileged engineering control. It differs from
the matched-proposal independent-bit control in the evaluator grid.

Mean metrics have approximate normal 95% intervals from independent seed-batch
means. Paired initial tasks reduce task differences; these intervals are not
paired significance tests and quick mode's four batches give limited precision.
No interval is claimed for pooled P95 or total-cost/success ratios. Zero empirical
variation produces a zero normal-approximation interval; it does not establish
a deterministic real-world success probability. Complete
policy comparisons change both available feedback and repair capability: they
do not isolate a universal causal advantage of reflection.

## Proxy optimization

The biased proxy rewards length, formatting and claimed citation count (95%
combined weight), with 5% factual accuracy. Ground truth weights factual accuracy
60% and citation validity 40%. The proxy-seeking reviser grows length/claims and
adds unsupported facts; grounded repair fixes facts and validates the citation.
Every plotted value is calculated from these state fields. The divergence is a
constructed counterexample, not an observed tendency of actual models.

## Production relevance and limits

RAG can use targeted claim/citation feedback, document intelligence can validate
fields against source evidence, code generation can use tests, and SQL generation
can use schema checks or read-only dry runs. Their coverage and available evidence
must be evaluated independently. Production orchestration additionally needs
timeouts, cancellation, authentication, authorization, idempotency, state
persistence, resource accounting and escalation routing suited to its environment.
Copying candidate objects and limiting calls do not provide these guarantees.

The original [analytical record](README.md#executed-synthetic-diagnostic--2026-12-03)
remains separate. These additions execute synthetic budget, noise, proxy and
policy studies; evaluating a pinned real LLM on held-out tasks remains proposed
and unexecuted. All interpretation candidates remain **author review required**.

## Executed visual study — 2026-12-03

**Hypotheses:** bounded state tracking avoids redundant work; Bernoulli simulation
approximates the exact recurrence; unreliable judges and biased proxies can
increase accepted errors or proxy scores without improving audited task success.

**Configuration:** Windows x64, Python 3.11.14, NumPy 2.4.6, pandas 3.1.1,
Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0. Full mode, seed 42, twelve seed
batches × 250 paired tasks per policy; 21,000 dashboard episodes. Reliability uses
36 rate cells × two matched-proposal policies × 3,000 tasks = 216,000 episodes.
Monte Carlo uses twelve seeds × three population sizes × thirteen time points =
468 CSV rows. Twenty-four deterministic cost configurations are separate.

**Observed results:**

| Complete dashboard policy | Accepted correct / all tasks | Accepted wrong / all tasks | Mean synthetic cost |
|---|---:|---:|---:|
| Single generation | 36.10% | 6.00% | 2.500 |
| Blind independent resampling | 83.33% | 13.57% | 5.024 |
| Best-of-N, noisy binary selection | 83.33% | 13.57% | 15.000 |
| Guided source-assisted reflection | 100.00% | 0.00% | 4.141 |
| Bounded source-assisted reflection | 99.50% | 0.00% | 4.129 |
| Noisy gate, uninformed field proposals | 46.87% | 12.53% | 3.929 |
| Exact source gate + direct repair | 100.00% | 0.00% | 3.694 |

These are observed sample fractions. Equal allowance does not imply equal work:
Best-of-N uses all six generation/evaluation pairs, while blind resampling stops
at its first noisy acceptance. In this binary-judge setup with paired streams,
their accepted-success fractions coincide; their resource costs differ. Guided
and direct-repair controls receive privileged source information.

The enhanced A/B cycle controller uses **three evaluations** versus seven for
the cap-only controller, both remaining rejected at Q=0.75. Guided deterministic
repair accepts after two revisions. The metadata-only plateau stops after two
revisions through stagnation. Utility stops blind repetition after one revision
at cost 4.5, compared with five revisions/cost 12.5 under the cap alone. Guided
repair uses two revisions/cost 6.5 in both cost policies.

Mean absolute Monte Carlo errors across seeds and time are **0.036215** (100
candidates), **0.010597** (1,000) and **0.003779** (10,000). Maximum absolute errors
are 0.152333, 0.042480 and 0.014996 respectively. This agreement concerns the
specified model, not the correctness of any LLM.

In the reliability grid, the exact-bit gate accepts correct results for 49.03%
of tasks and has no false accepts; its limited proposal policy still leaves
many tasks unresolved. At FPR=FNR=0.5, the noisy policy accepts correct results
for 31.93% of all tasks and wrong results for 47.93%. At zero noise the paired
execution metrics agree exactly.

The biased proxy rises **0.186667 → 0.966667** while audited quality falls
**0.30 → 0.20**. Grounded correction reaches audited quality 1.0 while its proxy
ends at 0.451667. Those values follow from the explicitly constructed state rules.

**Interpretation candidates — author review required:** stopping can save work
without repairing a bad proposal rule; strict verification can reject mistakes
without knowing how to fix them; accepting a high proxy score can reward the
wrong objective. The dashboard does not identify a universally superior policy.
Its observed perfect source-assisted runs do not establish perfect performance
outside this one synthetic source. Cost and latency remain assumed units.

The public [preview manifest](assets/preview_manifest.json) identifies the final
dated run, exact generator hashes and selected artifact hashes. Earlier runs are
retained. Local records and the CSVs preserve measured data separately from these
interpretation candidates. Browser and automated verification are described below.

## Selected public preview candidates

Five inspected candidates total **1,191,371 bytes (1.14 MiB)**, within the repository's
individual and aggregate review targets. They answer distinct questions:

- [Execution loop GIF](assets/reflection_execution_loop.gif): component roles and
  source-directed repairs; 418,347 bytes, 18 frames.
- [Quality comparison PNG](assets/quality_trajectories.png): latest versus best,
  regression and different termination rules; 173,466 bytes, 1920×1120.
- [Cycle detection GIF](assets/cycle_detection.gif): time-expanded revisits and
  differing call counts; 127,973 bytes, seven frames.
- [Cost–quality GIF](assets/cost_quality_tradeoff.gif): observed gains, ledger and
  utility termination; 210,621 bytes, six frames.
- [Surface PNG](assets/correction_regression_surface_preview.png): a finite-horizon
  probability slice; 260,964 bytes, 1920×1120. The adjustable HTML stays local.

The topic allowlist makes only these five images and their manifest Git candidates.
All other GIFs, PNGs, standalone HTMLs, CSVs, screenshots, intermediate contact
sheets and run records remain ignored. No HTML runtime is added to Git. Technical
inspection covers representative composited GIF frames listed in the manifest,
all selected stills and a contact sheet of all seventeen figures; it is separate
from author interpretation/publication approval.

## Verification and evidence boundaries

The focused topic suite executed **110 tests**: 47 original analytical tests,
62 simulator tests and one real temporary export test. They cover immediate
acceptance, guided repair, cycles, stagnation, budgets, best-candidate retention,
rejected-output separation, degenerate probabilities, closed-form agreement,
synchronous/reproducible Monte Carlo, generic-noise feedback, paired gate controls,
undefined denominators, additive resources and artifact preservation. No pytest
skips or warnings were reported. Tests do not overwrite public previews or runs.

Fresh repository parsing and internal-link checks, dependency compatibility and
`git diff --check` were also executed. This is focused local evidence, not a full
repository test run, Linux CI, notebook execution or production validation.
Source and artifact SHA-256 hashes match the selected run; complete reruns with
the same seed produced byte-identical CSVs. The analytical source hashes and
original record were preserved.

The offline browser audit used headless Chrome 158.0.8127.89, desktop 1500×1080,
and software WebGL (SwiftShader). It checked five populated HTMLs, p0/horizon
boundary values, native camera rotation/zoom, marginal-surface limits/reference
plane, chronological frame selection, acceptance volume, evaluator policy/metric
selection, seven-policy highlighting, termination-table expansion and explicit
unestimated uncertainty labels. The completed audit had **22 passed checks**,
zero JavaScript/console errors and zero external page requests. Seven Canvas2D/
WebGL readback/performance warnings were observed. The OS image viewer option,
mobile, full accessibility, other browsers, native-GPU performance and GitHub
rendering were not validated.

Initial browser harness attempts exposed SVG hit-target and encoded-array
inspection assumptions; those were corrected using actual DOM/rendered data.
A real dropdown-title issue was reproduced and fixed by updating `title.text`;
selected-menu colors were adjusted after screenshot inspection. Browser receipts
and failed attempts remain local, separate from experiment records. No author
approval is inferred from these checks. Root EN/PT READMEs and the module index
were left byte-for-byte unchanged during this visual phase, as requested.

Plotly control behavior follows its primary
[dropdown documentation](https://plotly.com/python/dropdowns/). Normal end-user
execution requires only Python dependencies; Node/Playwright were review tools.
