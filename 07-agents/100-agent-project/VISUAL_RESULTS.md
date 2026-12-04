# Visual laboratory execution record

## 2026-12-04 — Paired synthetic evaluation and recorded runtime traces

**Executed by Codex. Author interpretation review remains required.** This is
a separate visual-phase record; the five-case analytical run and its 20-row
threshold diagnostic remain unchanged in [experiments.md](experiments.md).

### Hypotheses and configuration

1. Removing gates can increase accepted completion while increasing accepted
   errors; a schema/freshness gate still cannot detect every incorrect quantity.
2. Shared infrastructure outages reduce conditional fallback availability;
   substituting marginal availability overestimates redundancy.
3. Relaxing an age rule accepts both correct and incorrect older snapshots.
4. Failed calls, validation and escalation consume modeled resources; correct
   completion, cost and latency need not favor the same configuration.

The full run used Python **3.11.14**, NumPy **2.4.6**, pandas **3.1.1**,
Matplotlib **3.11.2**, Pillow **12.3.0**, Plotly **6.9.0**, NetworkX **3.6.1**
and Streamlit **1.67.0**, on Windows. Test tooling was pytest **9.2.0**.
No packages were installed or upgraded for this phase.
The canonical Streamlit minimum was raised from 1.60 to **1.65** because the
dashboard uses accessible `alt` labels introduced in that version; the already
installed 1.67.0 satisfies the revised range.

The full workload has **10,000 independent synthetic task draws, seed 100**.
All compared strategies share the same workload. Defaults and the independent
quantity oracle are defined in [VISUAL_LAB.md](VISUAL_LAB.md). Up-state source
availability is .82/.78, visible-invalid rates .12/.04, hidden live-error rate
.03, invalid-request rate .06, eligibility .95 and shared-outage probability
.08. Cache age is a .7/.3 mixture of integer uniforms 0–300 and 301–1,200 seconds;
quantity-change probability is $1-e^{-0.001a}$. Default maximum age is 300s,
with at most two read calls. These are chosen assumptions, not estimated business
parameters. No holdout production workload or parameter tuning was performed.

Commands executed with the validated local interpreter from the repository root:

```powershell
python 07-agents/100-agent-project/experiments.py --quick
python 07-agents/100-agent-project/visualize.py --quick --visual agent_architecture --output 07-agents/100-agent-project/outputs/quick-visual-check
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72 --output 07-agents/100-agent-project/outputs/visual
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --visual execution_trace_waterfall --no-gifs --output 07-agents/100-agent-project/outputs/visual-refinement
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --visual fallback_freshness_tradeoff --no-gifs --output 07-agents/100-agent-project/outputs/visual-refinement
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72 --visual agent_architecture --output 07-agents/100-agent-project/outputs/trace-refinement
python 07-agents/100-agent-project/visualize.py --tasks 10000 --seed 100 --frames 72 --visual agent_state_machine --output 07-agents/100-agent-project/outputs/trace-refinement
python 07-agents/100-agent-project/example.py --output 07-agents/100-agent-project/outputs/2026-12-04-instrumented-example.json
```

The quick experiment is a distinct 1,000-task run, not pooled into the table below.
The full run directory is `outputs/visual/run-20261204T104428Z-bd3464`.
The refined measured waterfall is from
`outputs/visual-refinement/run-20261204T105135Z-b62b61`; the slider/title/layout
refinement is from `outputs/visual-refinement/run-20261204T105542Z-d5c872`.
All are ignored. Refinements preserve source histories and use new local span
measurements; their synthetic workloads use the same seed/configuration.
The final architecture/FSM instrumentation refinements are from
`outputs/trace-refinement/run-20261204T111058Z-b3c976` and
`outputs/trace-refinement/run-20261204T111234Z-c46d9d`, respectively.

### Observed A–D results

Rates below use **all 10,000 attempted tasks** as denominator. Safe rejections
and escalation do not count as correct task completion. Confidence intervals
are 95% Wilson intervals for correctness, not paired strategy-difference tests.

| Strategy | Accepted responses | Correct tasks (95% CI) | Incorrect accepted | Cost / correct task | P95 modeled latency |
|---|---:|---:|---:|---:|---:|
| A: primary only | 70.24% | 59.80% (58.84–60.76%) | 10.44% | 2.042 units | 227.08ms |
| B: unconditional fallback | 88.33% | 69.15% (68.24–70.05%) | 19.18% | 1.918 units | 243.69ms |
| C: validated fallback | 79.71% | 73.43% (72.56–74.29%) | 6.28% | 1.970 units | 248.29ms |
| D: bounded safe fallback | 74.18% | 70.66% (69.76–71.54%) | 3.52% | 2.611 units | 248.29ms |

The four strategies are not single-factor ablations. D correctly rejected all
591 invalid requests, escalated 1,991 tasks, attempted 3,092 fallback reads and
returned 1,086 correct fallback answers. Its fallback recovery rate was therefore
**1,086 / 3,092 = 35.12%**. D's 352 incorrect accepted answers remain visible;
they are not hidden behind a `SUCCESS`/`DEGRADED` status. The runtime's real-world
semantic truth is not evaluated by this simulator.

### Observed validation, freshness and correlation diagnostics

In the five-strategy ablation, **no validation** accepted 87.60% of tasks with
68.67% correctness and 18.93% incorrect acceptance. **Input + output** validation
accepted 79.71%, with 73.43% correctness and 6.28% incorrect acceptance. Adding
the age gate reduced incorrect acceptance further to 3.52%, while rejecting
some older snapshots whose quantities were still correct.

Increasing the age limit from 300s to 1,000s increased correct completion from
70.66% to 73.00% and incorrect acceptance from 3.52% to 5.51%. It also accepted
cache older than the fixed 300s reference on 4.33% of tasks. All age limits used
the same attempted calls, so their P95 modeled latency stayed at 248.29ms.
This model charges no additional call for accepting versus rejecting a returned
cache result. It does not model human queue latency.

The separate binary availability experiment used up-state .8/.7 source
probabilities, seed 223 and the same 10,000 task draws across outage levels:

| Shared outage probability | Empirical availability | Exact model availability | Naive marginal substitution | Empirical fallback given primary failure |
|---:|---:|---:|---:|---:|
| 0 | 94.02% | 94.00% | 94.00% | 70.35% |
| .08 | 86.02% | 86.48% | 90.60% | 48.16% |
| .28 | 67.53% | 67.68% | 78.97% | 23.76% |
| .40 | 55.98% | 56.40% | 69.84% | 15.90% |

This table measures binary availability without the full simulator's result,
request and age gates. Its probabilities must not be mixed with A–D correctness.
Conditional fallback intervals and measured failure correlations are in
`correlation.csv`. The latent-outage strength is not a Pearson coefficient.

### Resource model and measured spans

All Monte Carlo latency values are modeled lognormal milliseconds. Mean values
for A–D were 115.53, 130.52, 129.58 and 129.58ms, versus exact model expectations
115.80, 130.82, 129.58 and 129.58ms. P50/P95/P99 and outcome-conditional values
are exported separately. Costs are arbitrary units, including failed calls and
modeled escalation work. No provider price, billing, measured service latency
or human response time is claimed.

Budgets 0/1/2 were evaluated for validated and age-gated/escalating policies.
With budget zero, correct completion was zero and cost per correct task was
undefined; 94.09% of tasks exhausted budget and 5.91% were correctly rejected.
Among the six configurations, both identical zero-call configurations and the
validated one-/two-call configurations were non-dominated under cost/P95/
correctness. Safety/error acceptance was not an optimization dimension; treating
that small Pareto set as a universal recommendation would be inappropriate.

Nine actual controller scenarios also generated trace/span trees. The initial
four animated histories had 9, 12, 14 and 4 events. The subsequent instrumentation
review added an explicit action-validation-start event and associated tool and
result events with their operation spans. Final histories contain 10, 13, 15
and 5 events. The refined architecture/FSM GIFs contain **43** distinct frames
at 1,080×630, replacing the initial 39-frame preview selection; Pillow merges
repeated sampled frames. The rotating surface and convergence GIFs contain
72 frames each. Sampled frames,
all four terminal paths and the selected static images were visually inspected.
The refined waterfall's recovered root lasted about **0.465ms locally**. This
single run, including Python/logging overhead and no sleeps, is not a performance
benchmark and must not be compared with the modeled 120/40ms service latencies.

### Artifacts and interpretation candidates

The full run generated **12 PNGs, four GIFs and four embedded-JavaScript HTMLs**,
plus CSVs, traces, package/configuration metadata and a SHA-256 artifact manifest.
Four inspected previews totaling **1,646,389 bytes** were deliberately unignored:
architecture GIF, reliability heatmap, measured waterfall and validation ablation.
Their individual hashes/source runs are in [assets/preview_manifest.json](assets/preview_manifest.json).
No standalone HTML or full task-level CSV was selected for versioning.

Candidates requiring author review:

- Acceptance is a poor substitute for task correctness in this workload.
- Input/output/freshness gates reduce different error classes; hidden semantic
  errors and inventory changes remain possible after every implemented gate.
- Strict freshness reduces accepted errors but can reject correct older snapshots.
- Shared infrastructure makes fallback performance on failed-primary tasks worse
  than marginal cache availability suggests.
- The chosen unit-cost model makes escalation expensive; changing costs or adding
  review queue latency can change the trade-off and Pareto membership.

No LLM, external dataset, real API, actual authentication, distributed tracing,
enforced network deadline, deployment or real human support was evaluated.
These runs do not select a production policy or approve the author's conclusions.

### Final verification

- Repository syntax validation passed for **794 Python files**, and internal-link
  validation passed for **3,125 links across 471 files**. Offline dependency
  compatibility passed for **106 installed packages**; all nine canonical direct
  dependency ranges also matched the installed versions. `git diff --check`
  reported no whitespace errors (only Git's Windows line-ending notices).
- All four preview hashes, byte sizes and equality with their recorded source
  runs were checked. The previews and manifest are deliberately unignored;
  complete runs remain ignored. The private source's SHA-256 remained unchanged.
- Topic suite: **118 tests passed** across three isolated files (57 runtime,
  37 model/span and 24 export/dashboard cases); no skips or warnings appeared in
  the inspected pytest output. Temporary rendering tests did not overwrite previews.
- The core example was rerun after instrumentation; the original analytical
  output files were retained. Mathematical tests cover probability boundaries,
  independent expected counts/denominators, zero-success costs and stochastic
  agreement with exact generator expectations using statistical tolerances.
  A final `python -S .../example.py` run also completed with site-packages
  disabled, confirming the core demonstration's standard-library-only path.
- Chrome **158.0.8127.108**, headless with software rendering: **30 browser checks
  passed** over the four standalone HTMLs and six dashboard views. Real controls
  exercised rotation, zoom, the freshness rail, point/span hover, all nine runtime
  scenarios, event replay, parameter submission and zero-budget behavior.
- The standalone Plotly PNG, strategy CSV and runtime JSON downloads completed;
  the downloaded PNG and dashboard screenshots were inspected. There were **zero
  JavaScript/page errors and zero external page requests** in the final audit.
  Seven Canvas2D/WebGL performance warnings were recorded (three readback notices
  and four software-driver GPU-stall notices).
- The export title/slider footer layout and download rerun behavior were corrected
  during review. Earlier failed browser-harness attempts are retained as ignored
  debugging evidence and are not counted as successful checks.

Browser screenshots, downloads and the detailed audit remain local and ignored.
No hardware-GPU, cross-browser, Linux/macOS, mobile, accessibility, CI or production
validation is implied by this local evidence. Interpretation candidates above
still require author review.
