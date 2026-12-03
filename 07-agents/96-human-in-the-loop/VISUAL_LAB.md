# Human-in-the-loop visual learning laboratory

[Study overview](README.md) · [Analytical notes and original execution](notes.md)

This separate phase explores ten questions using synthetic actions, actual local
SQLite checkpoints, discrete-event queues and offline Plotly pages. A control
mechanism, an analytical relationship and a Monte Carlo outcome provide
different evidence. None measures real human reviewers, an LLM or a deployed
agent. **Author interpretation review remains required.**

## Run and explore

Use stable Python 3.11+ from the repository root. The existing base dependencies
and pytest are sufficient; no new extra, service, model or credentials are
needed. A new environment uses the canonical
[pyproject.toml](../../pyproject.toml):

```powershell
python -m pip install -e ".[dev]"
python 07-agents/96-human-in-the-loop/visualize.py --all
python 07-agents/96-human-in-the-loop/visualize.py --all --quick
python 07-agents/96-human-in-the-loop/visualize.py --workflow
python 07-agents/96-human-in-the-loop/visualize.py --risk --coverage
python 07-agents/96-human-in-the-loop/visualize.py --cost
python 07-agents/96-human-in-the-loop/visualize.py --queue
python 07-agents/96-human-in-the-loop/visualize.py --state-machine
python 07-agents/96-human-in-the-loop/visualize.py --dashboard
python 07-agents/96-human-in-the-loop/visualize.py --reliability --policies --shift
```

Each invocation prints a new output directory under ignored `outputs/`. Open
its `index.html` directly in a browser. Every interactive page embeds Plotly
and its data; no server or internet connection is required. Native controls
update on release/change. The dashboard provides independent sliders and four
parameter presets, without precomputing an enormous Cartesian product.
The HTML surface supports mouse rotation, zoom and parameter changes.

Options include `--seed 42`, `--n-actions 10000`, `--fps 8`, `--quick` and
`--output-dir <new-or-empty-directory>`. Keep custom output under ignored
`outputs/`; a nonempty destination is refused to preserve previous runs.
Quick mode defaults to 2,000 actions, 4 fps and reduced raster resolution;
normal defaults are 10,000 actions and 8 fps. Both preserve all workflow and
audit scenarios. Population size is bounded at 200,000 actions. Normal GIFs
use 85 DPI and PNGs 150 DPI; quick uses 65/100 DPI. Most animations last about
10 seconds; the SQLite animation retains every audit event and its duration
depends on event count and fps. Static reviewer states intentionally hold
their frames to give time to read counts.

## Ten questions and generated artifacts

| Group / question | Artifacts | What to inspect |
|---|---|---|
| Workflow: where can autonomy stop? | `approval_workflow.gif` | Six illustrative token paths: auto, review, rejection, escalation, modification and mandatory override |
| Risk: how do two thresholds route actions? | `risk_threshold_animation.gif`, `interactive_risk_thresholds.html` | Hyperbolic boundaries, mandatory overrides and the auto/review/escalation fractions |
| Coverage: what changes when autonomy expands? | `risk_coverage_tradeoff.gif`, `risk_coverage_tradeoff.png` | Synchronized coverage, conditional loss, overall harm, workload and cost |
| Cost: when can review lower expected loss? | `approval_cost_surface.html`, `approval_cost_heatmap.png`, `approval_cost_surface_rotation.gif` | Analytical population-average cost, grid minimum, boundary solutions and reviewer assumptions |
| Reliability: what mistakes can humans make? | `reviewer_reliability_heatmap.png`, `reviewer_confusion_matrix.gif` | Residual harm, false rejection, four hypothetical reviewers and conditional miss probability |
| Queue: what happens near capacity? | `human_review_queue.gif`, `queue_capacity_dashboard.html` | Actual request tokens, busy workers, waiting, completions, expirations and unfinished work |
| State: what survives a simulated restart? | `approval_state_machine.gif`, `audit_event_timeline.html` | Eight SQLite scenarios, committed states, denied attempts and cached receipts |
| Policies: which objectives conflict? | `policy_comparison.png`, `policy_tradeoffs.html` | Four paired policies; cost/harm/workload and unsafe counterfactuals |
| Shift: what if estimated risk is wrong? | `risk_miscalibration.gif`, `distribution_shift_analysis.png` | Separate calibration/validation/test populations, reliability bins and frozen threshold under impact shift |
| Control panel: what changes when assumptions vary? | `hitl_interactive_dashboard.html` | Independent routing, reviewer, cost, impact, arrival, staffing, service-time and estimation-bias controls |

Blue denotes proposals, green permitted execution, orange review, purple
escalation/checkpoints and red refusal. Labels, symbols and annotations also
encode meaning. Conceptual workflow paths are deliberately chosen illustrations;
their frequencies do not estimate population routing proportions. SQLite
animations instead replay executed events, including invalid transition reasons.
Scatter plots sample points for legibility while numerical metrics use all rows.

## Shared synthetic population and policy

[hitl_simulation.py](hitl_simulation.py) generates nine equiprobable action
categories: retrieval, summarization, read-only SQL, communication, refunds,
database changes, financial transactions, infrastructure deletion and legal
publication. Each category has a base failure probability and impact defined
in code; individual probabilities and impacts are multiplied by uniform factors
between 0.3–1.7 and 0.5–1.5 respectively. Probabilities are clipped to $[0,1]$.
The default estimator adds independent normal noise with standard deviation
0.04. Bias, noise, impact scale and probability scale are configurable through
the generator function; the dashboard explores bias and impact scaling.

Last-five-category actions have mandatory approval and are marked irreversible.
Reversibility is descriptive metadata here; the explicit mandatory flag controls
the override. An independent 2.5% authorization refusal rate blocks actions in
every policy. These arbitrary rates are teaching assumptions, not empirical
estimates, legal rules or production controls.

True probabilities generate harmfulness. One uniform reviewer draw per action
is reused across policies and sensitivity assumptions. Default sensitivity is
0.90, false rejection 0.05, review cost 10 and safe-block opportunity cost 30,
all in arbitrary compatible loss units. Escalations are reviewed with the same
reviewer model and unit cost: no specialist benefit is assumed. Harmful actions
that are blocked incur no additional cost; safe actions blocked by authorization
or review incur the opportunity cost. There is no safe-action benefit, repair,
review delay penalty or external financial measurement.

Routing uses only estimates, impact, mandatory status and authorization.
Ground-truth harmfulness and true probabilities are supplied solely to outcome
evaluation. Default thresholds are 25 and 3,000 loss units. With
$R_i=\hat p_iL_i$, autonomous eligibility is $R_i<\tau_1$, ordinary review is
$\tau_1\le R_i<\tau_2$, and escalation is $R_i\ge\tau_2$.
Authorization blocks first; mandatory approval removes otherwise autonomous
cases from the guarded policy. At equal thresholds the middle numerical region
is empty, but mandatory low-risk cases still require review. For positive
probability, boundaries are $L=\tau/\hat p$; zero probability has no finite
positive-threshold impact boundary.

The first and third policy baselines intentionally ignore mandatory approval
and are labeled unsafe counterfactuals. They still obey the common authorization
mask. Full review reviews every eligible case. Guarded selective review enforces
both constraints. Mandatory autonomous violations are exported explicitly.

## Denominators and economics

Autonomous coverage, review rate (including escalation), blocked rate, execution
rate and `harmful_rate_all` use **all incoming actions** as denominator.
`harmful_rate_executed` uses only executed actions. `safe_rejection_rate_all`
counts safe reviewed cases rejected per incoming action; the conditional
`safe_rejection_given_safe` divides by all safe actions. Safe authorization
blocks are counted separately. Harm prevented compares with the eligible
autonomous baseline on the same harmfulness outcomes.

Selective risk averages realized loss among autonomous cases; its analytical
counterpart averages true expected loss over those cases. Both are undefined
at zero autonomous coverage and are exported as null/empty, not zero harm.
Residual loss, review cost, total cost and cost per incoming action are distinct.
The expected review-cost model is

$$
C_{\mathrm{auto}}=pL,\qquad
C_{\mathrm{review}}=c_h+p(1-s)L+(1-p)fc_b.
$$

The surface aggregates these expectations over the synthetic population,
including mandatory review and authorization blocks. It uses true synthetic
probabilities for evaluation. The browser also displays a realized cost from
the shared Monte Carlo outcomes; these are not interchangeable. The displayed
minimum is a finite-grid candidate and may lie on a boundary. Choosing a higher
reviewer sensitivity is a hypothetical scenario, not evidence that a staffing
team can achieve it. Even a cheaper counterfactual policy may violate mandatory
constraints and be inadmissible.

Pareto flags in `policy_comparison.csv` use three simultaneous objectives:
realized cost/action, harmful executions/all and number of reviews. The scatter
uses the first two as coordinates and review workload as marker size; no policy
is declared universally superior.

## Queue and SQLite interpretation

The queue is a real finite-horizon discrete-event simulation: Poisson incoming
arrivals, independent 80% review thinning, three FCFS workers, exponential
service with mean 0.15 hours and a deadline 0.75 hours after arrival. A labeled
15% escalation subset uses the same service pool. There is no specialist queue,
priority scheduling, fatigue model or real reviewer behavior. Low/near/overload
arrival scenarios are 10, 24 and 40 incoming requests/hour for eight hours.

Offered utilization is $\rho=\lambda q/(m\mu)$ with $\mu=1/0.15$ reviews/hour.
Expired waiting or active requests leave the system; deadline events precede
completions at exact ties. Consequently finite backlog under overload can
reflect expiry rather than adequate capacity. Simulated busy fraction counts
actual occupied service time. Completed mean latency excludes expired and
unfinished cases; those counts are shown separately. A single eight-hour
trajectory, including its warm-up, is not a stationary queue or SLA estimate.
The offline control panel computes offered utilization only; its planning
sliders do not silently regenerate the recorded queue trajectories.

[hitl_persistence.py](hitl_persistence.py) stores proposals, exact bindings,
reviewer decisions, resource versions, audit events and receipts in SQLite.
Approval records include workflow ID, action ID/hash, reviewer, policy version,
approval tick and deadline. An explicit transition table controls changes.
Decisions and denied attempts are committed. Context and authorization are
rechecked at execution; the balance update, receipt and completion/audit are
one local transaction. Completion replay after reconnect returns the original
receipt without another balance change.

The eight independent scenarios execute approval, rejection, an unauthorized
reviewer, payload modification, duplicate execution, expiry, reconnect/restoration
and context invalidation. A simulated restart closes a connection and creates
a new engine against the same file; it is not a power-loss test. `EXECUTING` is
an intra-transaction transition, not a partially committed external operation.
`FAILED` is an allowed illustrative transition but is not used to disguise
unexpected database exceptions: those propagate and roll back. Trusted host
identity, file access and clock remain outside this educational mechanism.
The SQLite file is not tamper-resistant, encrypted or a distributed audit log.
Different business operations with new IDs are not semantically deduplicated.

## Files, validation and preservation

The CLI [visualize.py](visualize.py) composes the shared
[simulation](hitl_simulation.py), [SQLite mechanism](hitl_persistence.py),
[raster rendering](hitl_rendering.py) and [offline pages](hitl_html.py).
Generated data include full synthetic actions and outcomes, threshold sweeps,
cost grids, policy comparisons, calibration diagnostics, queue jobs/snapshots,
SQLite files and audit traces. `results.json` summarizes a run;
`run_manifest.json` records configuration, versions, source hashes and generated
file hashes. Full runs remain ignored. Only deliberately inspected previews
should enter the public asset allowlist.

```powershell
python scripts/validate_repo.py tests --scope 07-agents/96-human-in-the-loop
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

[Model tests](tests/test_visual_models.py), [SQLite tests](tests/test_persistence.py)
and [temporary real-export tests](tests/test_visual_exports.py) extend the
original analytical tests. Browser evidence is separate from numerical checks.
The original [2026-12-03 analytical record](notes.md#local-execution-record--2026-12-03)
retains its nine rows and three seed pairs; the visual run uses a different
category distribution, hard overrides, queue mechanism and calibration split.
Do not compare those totals as if they were the same experiment.

## Visual execution record — 2026-12-03

**Hypotheses:** stronger review controls can lower harmful executions while
adding workload; expected and realized costs can differ; queue saturation and
approval integrity require evidence beyond an approval flag.

**Run 01 configuration:** all ten groups, seed 42, 10,000 actions, 8 fps, normal
resolution. Executed with the stable interpreter using
`visualize.py --all --seed 42 --n-actions 10000 --fps 8 --output-dir 07-agents/96-human-in-the-loop/outputs/visual-2026-12-03-full-01`.
The ignored run completed at 2026-12-03 20:50:55 UTC. Python 3.11.14, NumPy
2.4.6, pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0 were
recorded. It generated 42 files: eight GIFs, five PNGs, seven HTMLs, nine CSVs,
five JSON records and eight SQLite databases. Every image decoded successfully.

**Observed paired policies** at automatic/escalation thresholds 25/3,000:

| Policy | Autonomous coverage | Reviews | Harmful executions / 10,000 | Realized cost/action | Mandatory auto violations |
|---|---:|---:|---:|---:|---:|
| Autonomous counterfactual | 97.60% | 0 | 593 | 401.368 | 5,387 |
| Full review | 0% | 9,760 | 69 | 55.265 | 0 |
| Selective counterfactual | 43.77% | 5,383 | 226 | 87.700 | 832 |
| Guarded selective | 35.45% | 6,215 | 191 | 53.092 | 0 |

All share 240 authorization blocks. The guarded policy's harmful rate among
executed actions was 2.1049%, versus 1.91% across all incoming actions. Its
analytical expected cost was 47.1344 loss units/action, distinct from realized
53.0921. Every policy was non-dominated on the three exported objectives in
this finite comparison; that includes infeasible counterfactuals and does not
make them safe or admissible choices.

The displayed expected-cost grid minimum in Run 01 occurred at threshold zero,
assumed sensitivity one and expected cost 11.8152 loss units/action. The minimum
is a boundary scenario, not an achievable staffing claim or a universally
optimal risk policy.

| Queue scenario | Offered $\rho$ | Simulated busy fraction | Completed | Expired | Unfinished | Mean completed latency |
|---|---:|---:|---:|---:|---:|---:|
| Low load | 0.40 | 0.3417 | 61 | 0 | 1 | 8.13 min |
| Near capacity | 0.96 | 0.8213 | 134 | 0 | 8 | 13.65 min |
| Overloaded | 1.60 | 0.9796 | 155 | 76 | 20 | 34.01 min |

The runs received 62, 142 and 251 review requests respectively. Escalation
labels numbered 12, 22 and 44; they did not obtain dedicated specialist service.
The apparent bound on the overloaded queue accompanies substantial expiration.
These are single finite trajectories, not stationary waiting-time estimates.

SQLite success, duplicate replay and reconnect/restoration cases each recorded
one mock receipt. Rejection, unauthorized review, changed payload, expiry and
changed context recorded zero. The unauthorized attempt remained pending;
changed payload/context became invalidated; expiry became expired.

**Miscalibration experiment:** calibration, validation and test seeds were
2,042, 3,042 and 4,042. Thresholds selected on validation were respectively
10 (specified), 5 (underestimated), 25 (overestimated), 10 (noisy), and 10
(additively corrected underestimate). A sixth test-only impact-shift diagnostic
froze the specified threshold at 10 and multiplied mandatory-category impacts
by four. No threshold was selected on test data.

Specified probabilities had held-out Brier 0.054013 and ECE 0.002381. Under-
and overestimation produced ECE 0.036510 and 0.052381; noisy estimates 0.011598;
the calibration-fitted additive correction produced ECE 0.009990. These are
10 fixed equal-width bins, omitting empty bins and including probability one
in the final bin. Calibration is diagnostic under a known synthetic generator,
not evidence that a real estimator is calibrated.

The impact-shift case retained the same Brier/ECE, review fraction, autonomous
coverage and harmful count as the specified case, while expected cost rose
from 48.9315 to 165.4224 and realized cost from 35.0558 to 110.4741 loss units
per action. This isolates greater consequences rather than worse probability
calibration. It does not demonstrate that a different threshold would improve
the shifted policy; that would require a separately selected shifted candidate.

**Interpretation candidates — author review required:** mandatory overrides
closed the counterfactual approval bypasses in this fixture. Full review reduced
harm further while consuming more review capacity. The guarded policy had
slightly lower realized cost than full review here but more harmful executions;
there is no unconditional winner. Probability calibration alone cannot capture
an impact-distribution change. Queue planning needs outcomes for expired and
unfinished requests, not just completion latency.

**Limitations:** one visual seed, no confidence intervals or empirical reviewer
measurements, heavy heterogeneous impacts, known synthetic truth, unlimited
review capacity in the risk/cost model, and a separate queue model without
coupled financial outcomes. Queue specialist labels share the same pool.
The static surface and dashboard are exploration tools, not threshold-selection
evidence. SQLite checks do not establish cross-service idempotency, concurrent
approval behavior, file-tamper resistance or power-loss recovery. Fatigue and
shared reviewer errors were not simulated.

**Inspection-driven revision:** Run 01 was preserved. Its wide linear threshold
grid obscured low-threshold changes, and its audit GIF played for only 5.4
seconds. The second revision uses a denser 0–150 threshold sweep with additional
tail points, a 0–200 cost/risk exploration range, stable reviewer token slots,
visible workflow tokens and additional event-hold frames. These are presentation
and input-handling refinements, not a new claim of policy quality.

### Final Run 02 and selected previews

Run 02 executed the same full CLI configuration into the new ignored directory
`outputs/visual-2026-12-03-full-02` and completed at 2026-12-03 21:02:33 UTC.
It produced the same 42-file inventory with separate source/artifact hashes.
Seven module hashes and all 41 artifact hashes listed in the manifest were
verified. Regenerating the 10,000-action CSV produced identical bytes;
actions, policy comparisons, distribution-shift rows and confusion matrices
were also byte-identical between Run 01 and Run 02. The queue summaries and
eight SQLite outcomes were unchanged. Sweep/grid refinements change their
exported sampling configurations, so those CSVs are not claimed identical.

Every frame of all eight GIFs and all five PNGs decoded. Final GIF durations
range from 9.36 to 11.25 seconds; frames holding a static reviewer or calibration
scenario are combined by GIF encoding while retaining their reading duration.
The three selected previews were inspected at representative first/middle/last
states and deliberately allowlisted before linking:

| Public preview | Bytes | Learning question |
|---|---:|---|
| [Approval workflow](assets/approval_workflow.gif) | 975,679 | Where do consent, modification and escalation interrupt autonomy? |
| [Risk and coverage](assets/risk_coverage_tradeoff.png) | 169,534 | What changes in conditional loss, overall harm, workload and cost? |
| [SQLite state machine](assets/approval_state_machine.gif) | 936,772 | Which executed transitions and refusals survive reconnect? |

Their combined 2,081,985 bytes fit the repository's preview budgets. The
[preview manifest](assets/preview_manifest.json) records selection, source and
artifact hashes. No large HTML, alternate image, SQLite file, data table or
inspection screenshot is a public preview.

### Verification and remaining limits

The final focused suite passed **122 tests** across five isolated files:
39 original workflow, 36 original review-policy, 14 SQLite, 27 visual-model
and six export/configuration checks. No tests skipped or emitted warnings.
Real temporary exports were tested without overwriting curated assets.
One injected receipt-insert failure demonstrated transaction rollback of
balance, workflow state and audit. This is a local database property, not an
external-effect recovery experiment.

Chrome 158.0.8127.89 was exercised offline at 1500×1080 against each full run.
The final audit passed 76 checks, including all six interactive pages and the
index, independent slider endpoints, invalid threshold handling, reset/preset
controls, real pointer rotation of the 3D surface, queue scenario selection,
all eight audit scenarios, and 36 numeric comparisons against Python across
four configurations. There were no JavaScript errors or external HTTP requests.
Five Canvas/WebGL readback/performance warnings occurred during software
rendering. The CLI was attempted first; environment cache/registry permissions
prevented it from starting reliably. The existing Node Playwright API and
installed Chrome completed the audit without dependency installation.

The browser record establishes the inspected local desktop flows only.
Cross-browser, mobile, comprehensive accessibility, hardware GPU, deployed
services and scientific interpretation were not validated. No full curriculum
test run, remote CI, publication, commit or push is claimed. Concurrent approval
races, power-loss recovery, coupled queue economics, reviewer fatigue and
shared reviewer errors remain outside the executed work. Manual author review
of assumptions, interpretations and preview selection remains pending.

Final repository checks parsed 753 public Python files, resolved 2,953 local
links across 443 Markdown files, and found all 103 installed packages compatible
using offline `uv pip check` against the stable interpreter. `git diff --check`
passed, with Git line-ending conversion notices only. The existing EN/PT root
README contents were preserved during this visual phase; their counts remain
96 implemented studies and eight of twelve Agents topics. The related module
index now identifies the separate laboratory and its evidence.
