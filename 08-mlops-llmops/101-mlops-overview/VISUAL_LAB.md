# MLOps Visual Lab

[Topic overview](README.md) · [Analytical notes](notes.md)

This is a separately requested visual phase. It preserves the analytical
Day 101 protocol and its dated outputs. The six-model visual experiment uses
seed **101**, different configurations and a different interpretation scope.
Do not combine its metrics with the analytical seed-42 experiment.

## Questions and implementation

| Section | Mechanism and controls | Evidence boundary |
|---|---|---|
| Lifecycle | Step through pending/running/completed/failed states; accept/reject; artifact and evaluation availability; feedback proposes investigation | State replay, with a real tracked score when loaded; deployment is simulated |
| Tracking | Six actual fits, fixed splits, run IDs, parameters, dataset identity, artifact bytes, validation quality, local timing and brushable parallel coordinates | Measured synthetic results; test is evaluated only for the validation winner |
| Selection | Rotate quality/latency/cost scene; adjust three constraints; inspect every gate, Pareto membership and best feasible candidate | Quality/timing/bytes measured locally; costs hypothetical |
| Pipeline | Change worker slots, duration, failed attempts and gate result; inspect retries, skipped descendants, critical path and Gantt | Virtual-clock execution; no actual parallel workers |
| Registry | Register real artifacts, approve/reject in the simulation, assign aliases, explicitly load/deploy locally or roll back | Real MLflow/SQLite versions and aliases; simulated approval and serving state |
| Deployment | Direct, blue-green, canary, A/B and shadow routing, configurable allocations, error thresholds and rollback | Synthetic requests/errors/latencies; shadow never controls responses |
| Drift | Choose six joint distributions; change sample size, onset, shift, scale, boundary rotation, inspected feature, window and alert threshold | Actual synthetic samples, labels, fitted predictions and calculated statistics |
| Monitoring | Compare successful recovery, rejected candidate and release-time skew/rollback; change label delay and onset | Quality measured on generated labels; operational metrics and release state simulated |
| Gates | Change quality, incumbent, improvement, latency, cost and error constraints independently | Hypothetical inputs; all five Booleans must pass |
| CI/CD/CT/CM | Compare source/data/schedule/alert/approval triggers and delivery policies | Explicit transition rules; not a CI execution or maturity assessment |
| Dependencies | Select a component and highlight computed downstream rebuild/evaluation/release obligations | Illustrative architecture graph; actual descendant traversal, no LLM calls |

## Install and run

Dependencies remain centralized in [pyproject.toml](../../pyproject.toml).
Use Python 3.11+ in an isolated environment:

```sh
python -m pip install -e ".[dev,mlops]"
python 08-mlops-llmops/101-mlops-overview/visualizations.py --all --quick
streamlit run 08-mlops-llmops/101-mlops-overview/dashboard.py
```

The dashboard uses the repository's Streamlit >=1.65 contract. It has 11
sections, native widgets, a reset-controls button, accessible chart/table names
and bounded in-memory caching of repeated scientific calculations. Training
is explicit through the tracking button or CLI; unrelated widget changes do
not refit the six tracked candidates. UI registry names are unique per session.
Resetting simulation controls does not delete evidence or registry versions.

The environment used for this phase is
`.local/environments/day101-mlops-2026-12-10/Scripts/python.exe` (stable
Python 3.11.14). The original reference environment remains untouched.
PowerShell can invoke `& <interpreter> -m streamlit run <dashboard path>`.

Generate one mechanism:

```sh
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment lifecycle --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment tracking --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment selection --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment pipeline --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment registry --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment deployment --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment drift --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment monitoring --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment quality-gates --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment cicd --quick
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment dependencies --quick
```

`--all` generates all mechanisms. `--seed`, `--output-dir`, `--fps`, `--frames`,
`--dpi`, `--quick` and `--show` configure bounded generation. `--show` opens
generated HTML locally; it is never required. Without `--quick`, forests use
100 trees rather than 40, timing uses 50 rather than 12 repeats and drift/
recovery windows use 600/500 rather than 300 observations. Quick mode limits
the requested frame budget; essential state transitions are still retained.
Animations preserve at least one frame per computed state even when a smaller
`--frames` value is requested. No arbitrary sleep simulates measured fit time.
Repeat `--experiment` to render several selected groups without regenerating
unrelated animations. For a slower reading pace, use `--fps 1`.

Tracking/selection/registry generation fits six candidates unless an existing
`--tracking-report <path/to/tracking.json>` is supplied. Reusing that report
preserves original measured values and timestamps rather than claiming a new
fit. A new rendering run records its own source hashes and reuse path.

## Files and output locations

- [lab_statistics.py](lab_statistics.py): joint data generators, drift metrics and delayed-label recovery.
- [lab_workflows.py](lab_workflows.py): DAG scheduler, critical path, gates, Pareto dominance, request routing and dependency traversal.
- [lab_experiments.py](lab_experiments.py): actual MLflow fits, timing and local registry actions.
- [lab_rendering.py](lab_rendering.py): scientific figures, animations and self-contained offline HTML controls.
- [visualizations.py](visualizations.py): generation CLI and run evidence.
- [dashboard.py](dashboard.py): unified interactive application.
- [test_visual_models.py](tests/test_visual_models.py): scientific/workflow invariants.
- [test_visual_lab.py](tests/test_visual_lab.py): real tracking/registry, temporary exports and AppTest interactions.

Default output is `outputs/visual-<UTC timestamp>-<unique suffix>/` under this
topic. The CLI prints the exact absolute path. An explicit output directory
must not already exist; historical and partial runs are never overwritten.
All generated files remain ignored pending author review. The dashboard finds
the latest local `visual-*/tracking/tracking.json` or uses its own session's
explicitly generated tracking evidence.

| Group | Files directly inside the printed run directory |
|---|---|
| Lifecycle | `mlops_lifecycle.gif` |
| Tracking | `experiment_comparison.png`, `hyperparameter_landscape.html`, `experiment_runs.csv`; database/models/report under `tracking/` |
| Selection | `model_selection_3d.html`, `pareto_front.png` |
| Pipeline | `ml_pipeline_execution.gif`, `pipeline_gantt.html`, `pipeline_critical_path.png`, `pipeline_attempts.csv` |
| Registry | `model_registry_lifecycle.gif` |
| Deployment | `deployment_strategies.gif`, `canary_deployment.gif`, `deployment_simulator.html`, `deployment_requests.csv` |
| Drift | `data_drift_animation.gif`, `concept_drift_animation.gif`, `training_serving_skew.gif`, `drift_distribution_3d.html`, `drift_metrics_comparison.png`, `drift_windows.csv` |
| Recovery | `production_monitoring.gif`, `model_recovery_timeline.html`, `monitoring_dashboard.png`, `recovery_windows.csv` |
| Gates | `quality_gate_simulation.gif` |
| Automation | `continuous_ml_workflow.gif`, `mlops_maturity_comparison.png` |
| Dependencies | `devops_mlops_llmops_comparison.png`, `ai_system_dependencies.html` |
| Evidence | `visual_report.json` with hypotheses, configuration, source hashes, events, results, limitations and review status |

HTML files bundle Plotly and work offline. Open them directly in a browser.
The 3D selection export has native range controls, a live feasibility table,
constraint planes and camera controls. The dependency export has a component
selector and downstream highlights. Parallel coordinates support axis brushing;
the remaining Plotly exports support the usual hover, legend, pan/zoom and 3D
camera interactions. The dashboard supplies the richer simulation controls.

## Scientific protocol

### Real experiment comparison

Six fixed configurations: Logistic Regression `C ∈ {0.1,1}`, Random Forest
depth `{2,6}`, Gradient Boosting trees `{30,80}`. They share a seed-101 synthetic
dataset with 1,200/400/400 stratified train/validation/test rows. Only the LR
pipeline fits a scaler, using training rows. Family budgets and parameter
meanings differ; the parallel-coordinate parameter axis is not a common
complexity scale. Artifact bytes provide a measured additional size dimension.

Training duration measures only `fit`. Inference timing warms `predict_proba`
once, then measures sequential single-row calls with `perf_counter`; p95 and
median are calculated from those repeats. Serialization size is measured on
the saved local model directory. No load test, warm-service capacity or
production latency is measured.

Hypothetical operational cost per 1,000 predictions is

$$
C = 0.02 + 0.04 L_{95,\mathrm{local\;ms}} + 0.002 B_{\mathrm{artifact\;MiB}}.
$$

Coefficients are authored teaching assumptions, not provider prices. A
candidate dominates another only if no worse in quality, timing and cost,
and strictly better in at least one. Selection uses validation AUC within the
feasible set; an empty feasible set produces no selection. Timing noise can
alter the frontier, so a seed does not make elapsed times deterministic.

### Drift metrics

The reference defines common numerical bins, with infinite outer boundaries
capturing new out-of-range values. Each histogram count receives 0.5 before
normalization. This makes PSI and discretized JS finite even with empty bins;
the smoothing is count-based and sample-size dependent. PSI is
$\sum_i(q_i-p_i)\log(q_i/p_i)$. JS divergence is
$[KL(p\|m)+KL(q\|m)]/2$, $m=(p+q)/2$, in natural-log units. SciPy returns JS
**distance**; the implementation squares it to return divergence.

KS is the maximum empirical-CDF difference. Wasserstein is in feature units.
Mean shift is absolute mean difference divided by reference population SD.
Constant reference features return `None` for undefined standardized shift and
an explicit value-change flag. They are not silently replaced with zero or
an arbitrary epsilon. Identical samples give zero statistics; independent
same-distribution samples normally do not. These heuristic diagnostics do not
calibrate a false-alarm rate, account for seasonality or establish causality.
ROC-AUC is undefined when a target window contains one class; the dashboard
labels this explicitly and leaves gaps rather than inventing a zero score.

All six scenarios generate labels from
$Y\sim\mathrm{Bernoulli}(\sigma(3 X^\top w))$:

- No drift: independent windows from the same joint distribution.
- Harmless covariate shift: shift irrelevant $x_1$; keep $w=(1,0)$. Finite
  fitted nuisance coefficients can still cause small quality differences.
- Harder covariate shift: concentrate relevant $x_0$ near zero, where labels
  are more uncertain; preserve the same conditional generator.
- Concept drift: rotate $w$ while preserving the input generator.
- Prediction drift: shift $x_0$, changing scores/class mix while preserving
  the conditional generator; quality change must be measured separately.
- Training-serving skew: transform/reorder served features without changing
  the underlying logical features or labels.

Timeline statistics use $x_1$ for the harmless-shift scenario and $x_0$
otherwise; `metric_feature` records this choice. Maximum mean shift uses both
features. The dashboard can inspect either marginal. Scatter labels show
logical features and the nominal fitted boundary; serving skew changes the
mapping into that model. Confusion matrices and quality use actual served
inputs. Density surfaces are empirical histograms with common finite support
covering every plotted sample, not hardcoded Gaussian surfaces.

### Delayed labels and recovery

The controller records model version and probabilities at arrival. Quality
from window $t$ becomes available at $t+d$ for delay $d$. The plot separates
this available evidence from retrospective cohort quality, which is not used
early. An F1 threshold triggers investigation; the next response stage validates
finite features/binary labels, fits a new candidate and evaluates it against
the incumbent on disjoint generated changed-regime validation observations.
The configured changed-regime generator supplies the synthetic retraining
cohort; this is not inferred real-world diagnosis or a guarantee of data quality.

The gate requires validation AUC ≥0.75 and improvement ≥0.03. A corrupted-label
candidate is deliberately contrasted with a correctly labeled one. The third
scenario passes offline validation but introduces an explicit release-time
feature transformation defect. Delayed evidence can then trigger rollback to
the retained v1 model. Retraining need not improve quality; schema checks do
not prove labels are correct. Request volume and operational error/latency
fields are explicitly simulated. No network service is released or restored.

### Scheduling, routing and registry

The DAG uses positive node durations, dependency-ready scheduling, identical
finite worker slots, bounded retries and zero transfer/scheduler overhead.
Its ideal critical path is a no-failure unlimited-resource lower bound; serial
baseline Gantt rows also exclude failures. The dependency-aware rows include
actual simulated attempts, so failed/retried work can change comparisons.
Injected failures and optional seeded failure probabilities consume attempt
time; exhausted failures and rejected gates skip dependent tasks.

A/B assigns randomized users consistently while safety permits the release.
Canary assigns requests with a chosen fraction. Fractions are expectations;
realized finite-sample allocations differ. Direct and blue-green switch all
responses to a prepared candidate at the first simulated request; blue-green
has no modeled infrastructure warm-up. Shadow mirrors candidate calls but
keeps incumbent responses. The illustrative rollback rule uses candidate error
fraction only after at least 20 candidate calls. It is not a sequentially
calibrated test or an A/B causal analysis. Shadow stopping stops mirroring.

Actual registry versions retain run IDs, dataset fingerprints, timestamps,
source artifacts and tags. Approval/rejection is simulated session policy,
not the author's review or an authorization service. Aliases change registry
metadata; only explicit loading changes the separate local serving state.
The registry GIF may reuse an eligible artifact to create multiple versions
when needed: version count is not evidence of different fitted models.
Rejected-version aliases cannot be newly assigned; the analytical example's
stricter policy of never registering a rejected winner remains unchanged.

## Validation and review

```sh
python scripts/validate_repo.py tests --scope 08-mlops-llmops/101-mlops-overview
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
python -m pip check
git diff --check
```

Tests exercise mathematical identities, joint-distribution controls, delay
alignment, gating, DAG order/cycles/retries, traffic assignment, actual MLflow
lineage/registry, temporary exports and all dashboard sections. Browser
interaction, generated-frame inspection, exact results and warnings are
reported separately in [the visual execution record](VISUAL_RESULTS.md).
Passing tests do not certify cross-browser behavior, full accessibility,
scientific interpretation, cloud deployment or remote CI.

Recommended review candidates are the lifecycle GIF, 3D selection HTML,
pipeline GIF, concept-drift GIF and recovery GIF. They remain ignored, without
public asset links or root README edits, until author review. Full galleries,
models, databases, CSVs and intermediates should stay local. No commit or
publication is performed by the generator.

## Primary API references

- [SciPy Jensen–Shannon distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html): square the returned distance for the divergence used here.
- [SciPy two-sample KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html): the plotted quantity is the empirical-CDF statistic, not its p-value.
- [SciPy Wasserstein distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html): one-dimensional transport distance in feature units.
- [NetworkX DAG algorithms](https://networkx.org/documentation/stable/reference/algorithms/dag.html): dependency ordering and acyclicity; this lab calculates node-duration critical paths explicitly.
- [Plotly offline HTML export](https://plotly.com/python/interactive-html-export/): bundled runtime for local standalone viewing.
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing): reproducible headless UI checks, separate from browser rendering.
