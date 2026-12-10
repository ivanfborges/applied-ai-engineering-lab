# Visual execution record — December 10, 2026

The visual phase is separate from the analytical seed-42 study recorded in
[notes.md](notes.md). Interpretations remain **author review required**.

## Initial implementation checks

The first scientific/workflow test run found one compatibility defect:
pandas 3's copy-on-write exposed a read-only NumPy view in Pareto sign
conversion. The implementation now requests an explicit writable copy.
The subsequent focused run passed 31 cases. A separate integration/export/UI
run passed four cases, including real MLflow artifacts, registry/serving
separation, temporary exports and navigation through all 11 dashboard sections;
it emitted one SQLAlchemy `noload` deprecation warning inside MLflow.
Later refinements require the final checks recorded below.

The first `--all --quick` attempt fitted and tracked all six candidates, then
stopped at that same Pareto defect. Its partial rendering directory and
completed `tracking/tracking.json` remain local and unchanged. A successful
tracking run does not imply the attempted gallery completed.

## Executed runs and exact output locations

All paths below are relative to `08-mlops-llmops/101-mlops-overview/`.
They are deliberately shown as text rather than links to ignored artifacts.

| Run | Location | What actually ran |
|---|---|---|
| Real tracking, completed at 15:39:35 UTC | `outputs/visual-20261210T153839499067Z-80c3a3/tracking/` | Six fitted/tracked candidates, one final test evaluation; the enclosing first gallery attempt failed later in rendering |
| Complete quick gallery, slower playback | `outputs/visual-20261210T155906406902Z-6d7648/` | All 11 groups: 11 GIFs, seven PNGs, seven HTMLs, five CSVs and one JSON run record |
| Targeted visual refinement | `outputs/visual-20261210T163307788112Z-9baeb6/` | Tracking, selection and dependencies: three revised offline HTMLs, three accompanying PNGs, one CSV and one JSON record; no new model fit |

The complete gallery contains all files listed in [the visual guide](VISUAL_LAB.md).
Prefer the **targeted refinement directory** for `model_selection_3d.html`,
`hyperparameter_landscape.html`, `ai_system_dependencies.html` and
`pareto_front.png`. The other
four HTMLs and all GIFs come from the complete gallery. Earlier partial and
completed rendering directories were preserved as distinct historical runs.

Commands actually used for the complete gallery and refinements, with the
isolated Python interpreter described in the guide:

```sh
python 08-mlops-llmops/101-mlops-overview/visualizations.py --all --quick --fps 1 --frames 16 --dpi 85 --tracking-report 08-mlops-llmops/101-mlops-overview/outputs/visual-20261210T153839499067Z-80c3a3/tracking/tracking.json
python 08-mlops-llmops/101-mlops-overview/visualizations.py --experiment tracking --experiment selection --experiment dependencies --quick --dpi 85 --tracking-report 08-mlops-llmops/101-mlops-overview/outputs/visual-20261210T153839499067Z-80c3a3/tracking/tracking.json
```

These rendering runs reuse the original training record and timings. Their
own source hashes, configurations and reuse paths are stored separately.
The HTML refinement moved parallel-coordinate headings away from axis labels,
replaced the crowded spring dependency layout with stable DAG layers, updated
the dependency title on selection and replaced overlapping 3D point labels
with model-specific hover information. Unrelated GIFs were not regenerated
for that targeted refinement.
The final refinement also separated the nearby Logistic Regression labels in
the 2D Pareto PNG. Its three HTML files were verified byte-identical to the
browser-audited preceding refinement, preserving that browser evidence.

The Windows environment used stable Python 3.11.14, MLflow 3.18.1,
scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2,
Matplotlib 3.11.2, Plotly 6.9.0, NetworkX 3.6.1, Pillow 12.3.0,
Streamlit 1.68.0 and pytest 9.2.0. Package manifests in the actual run records
are the detailed version evidence; dependency ranges are not a lockfile.

## Experiment A — tracked synthetic candidates

**Hypothesis:** fixed split identity and run-to-artifact lineage make candidate
comparison auditable without consulting test scores during selection.

**Configuration:** seed 101, 2,000 synthetic rows, 1,200/400/400 stratified
train/validation/test split, two configurations per family. Quick-mode forests
have 40 trees; Gradient Boosting has depth 2. Timing uses one warm-up and 12
single-row `predict_proba` calls. Full parameter values are in the MLflow runs.
Dataset SHA-256:
`73d8c61a68e782ea09f14eddb6168ba7e145ab0e4f5809b36486d682e0f8f279`.

| Candidate | Validation AUC | Validation F1 | Fit seconds | Local single-row p95 ms |
|---|---:|---:|---:|---:|
| LR C=0.1 | 0.913300 | 0.846535 | 0.004929 | 0.498520 |
| LR C=1.0 | 0.912775 | 0.841584 | 0.004175 | 0.597315 |
| Forest depth=2 | 0.927187 | 0.853774 | 0.065733 | 4.305550 |
| Forest depth=6 | 0.973650 | 0.929095 | 0.086141 | 3.682860 |
| Boosting trees=30 | 0.956562 | 0.893204 | 0.097650 | 0.438595 |
| Boosting trees=80 | 0.964475 | 0.897059 | 0.202922 | 0.468920 |

**Result:** validation selected Forest depth 6. Only it received the held-out
test evaluation: AUC **0.963975**, F1 **0.912530**, confusion counts
`[[170,30],[7,193]]`. Artifact sizes ranged from 4,060 to 242,445 bytes.
Registry replay created actual local versions and demonstrated that assigning
a champion alias did not change the loaded serving version; explicit reload
and rollback did.

**Interpretation candidate — author review required:** lineage, validation
ranking, policy feasibility and explicit model loading answer different
questions. The locally faster depth-6 forest than depth-2 forest in this timing
sample is a reason to avoid inferring universal complexity/latency rankings.

**Limitations:** one synthetic seed, unequal family budgets, 12 noisy timing
repeats, no confidence intervals or load test. Costs use the guide's authored
formula and are not bills. Each fitted model emitted a cloudpickle trust
warning; only artifacts created locally by this example were loaded. Passing
tests and simulated approval are not author endorsement or deployment.

## Experiment B — six drift mechanisms

**Hypothesis:** input change, conditional change, prediction change and quality
change can occur separately; a mean-only rule cannot detect every important
failure.

**Configuration:** seed 101, a fitted reference classifier on 2,000 generated
rows, 12 windows with 300 labeled rows each, onset 4 and a three-window ramp.
Final mean shift is 2 raw units where relevant; harder covariate shift scales
the relevant feature by 0.2; concept rotation reaches 80 degrees. Identical
random streams are paired across scenarios, with explicit changes to the
joint data-generating mechanism rather than hardcoded quality trajectories.

| Final window | Measured AUC | Measured F1 | Maximum feature mean shift, SD |
|---|---:|---:|---:|
| No drift | 0.941955 | 0.847826 | 0.023650 |
| Harmless covariate shift | 0.941955 | 0.851986 | 2.012817 |
| Harder covariate shift | 0.707390 | 0.613636 | 0.023650 |
| Concept drift | 0.569123 | 0.546713 | 0.023650 |
| Prediction drift | 0.940817 | 0.984563 | 1.969569 |
| Training-serving skew | 0.521114 | 0.475524 | 0.040286 |

**Result:** the variance-based harder population and conditional rotation
reduced measured quality while mean shifts stayed small. Harder-population
feature KS was 0.355167; concept-drift KS was 0.038500, identical to the paired
no-drift input control. The irrelevant-feature mean shift was large while AUC
was unchanged in this paired case. Reordering served features degraded
quality while univariate mean changes stayed small.

**Interpretation candidate — author review required:** a statistical alarm can
be unrelated to measured model failure, and conditional or feature-contract
failure can escape marginal mean monitoring. The higher F1 under prediction
shift also reflects changed class composition; it does not establish higher
business value.

**Limitations:** constructed distributions, sampled label noise, one seed and
point estimates. Bin/smoothing choices affect PSI and JS. The reference and
current sample sizes differ. No false-alarm rate, detector power or causal
effect was estimated. Dashboard controls explore additional cases; moving a
slider is not a predeclared population-level experiment.

## Experiment C — delayed labels and recovery

**Hypothesis:** delayed evidence must be attributed to the model used at
arrival; a useful candidate, a corrupted-label candidate and a release defect
can lead to different response paths.

**Configuration:** seed 101, 16 windows of 300 labeled observations, an
80-degree conditional rotation at window 4, label delay 2. An F1 below 0.72
starts investigation. Candidate training uses 1,600 independent changed-regime
observations and evaluation uses 800 further observations. Eligibility requires
validation AUC ≥0.75 and improvement ≥0.03 over the incumbent.

**Results:** window 6 observed the degraded window-4 cohort. At window 7,
the correctly labeled candidate achieved validation AUC **0.915722** versus
incumbent **0.566254**, passed the gate and became active for arrivals at
window 8. The corrupted-label candidate achieved **0.084278**, failed its gate
and never became active. The release-defect scenario passed the same offline
gate, but incorrect serving transformations degraded new arrival predictions;
window 10 used mature window-8 evidence to roll back, with v1 active from
window 11. These are simulation events backed by actual fitted predictions,
not operations against a deployed endpoint.

**Interpretation candidate — author review required:** evaluation eligibility,
serving compatibility and delayed monitoring remain separate requirements.
Rollback restores a previous artifact/configuration choice, not necessarily
pre-drift predictive quality.

**Limitations:** the changed-regime retraining cohort is supplied by the
configured synthetic generator. Investigation does not infer a real root cause
or guarantee trustworthy labels. Operational latencies and errors are simulated.
No automatic retraining benefit or production recovery guarantee follows.

## Workflow and visual validation

The DAG's ideal no-failure unlimited-worker critical path was **20 simulated
seconds**, and its sequential no-failure baseline was **32**. With three worker
slots and one injected retry of `train_B`, the event simulator completed in
**29 simulated seconds**. These are calculated virtual durations, not measured
parallel speedups.

All 11 GIFs were decoded frame by frame to verify valid images and positive
frame durations; representative first/middle/final frames were extracted for
inspection. Scientific PNGs, the rejected lifecycle frame, registry states,
drift/recovery frames and selected HTML/dashboard screenshots were inspected.
The lifecycle's rejected descendants now explicitly show `skipped`.

The real Streamlit runtime completed **33 audited interactions across all 11
sections**, plus **four post-refinement responses** after restarting the
temporary server with the revised chart code. No application exceptions or
new warnings were found in those inspected logs. Checks included alias versus
loaded-version separation, explicit loading/rollback, empty feasibility,
undefined AUC, zero label delay and reset. Native media/data displays were
checked for useful `alt` descriptions; this is not an accessibility certification.

Chrome **158.0.8127.108**, desktop 1500×1050, completed **30 browser checks**:
all seven standalone HTMLs rendered populated data, constraint controls and
planes changed together, actual pointer/wheel input rotated/zoomed the 3D
scene, parallel coordinates accepted brushing, dependency selection updated
highlights/title, empirical density integrated to one and live keyboard/reset
actions changed gate eligibility. The completed audit had **zero JavaScript/
console errors and zero external page HTTP requests**, with **three Canvas2D
readback-performance warnings**. Software WebGL was used; no native-GPU,
cross-browser, mobile, full accessibility or production performance claim is made.

Earlier browser setup attempts were blocked by cache permissions. Initial
audit gestures assumed stale camera metadata, nominal Plotly axis margins and
a single-copy slider accessible name; the harness was corrected using the
actual rendered camera, axis label and labeled native widget group. An initial
generic HTTP-server favicon request returned 404; generated plot dependencies
loaded. Failed attempts and final audit evidence remain separate local records.

## Preview recommendation — author review required

Keep all generated outputs ignored for now. Recommended candidates:

| Candidate | Current bytes | Learning question |
|---|---:|---|
| Complete gallery: `mlops_lifecycle.gif` | 726,047 | Which states and evidence precede registration, and what gets skipped? |
| Refined gallery: `model_selection_3d.html` | 4,873,981 | How do constraints change feasible selection and the Pareto interpretation? |
| Complete gallery: `ml_pipeline_execution.gif` | 306,422 | How do dependencies, parallel slots and retries change execution? |
| Complete gallery: `concept_drift_animation.gif` | 675,721 | Can quality fall while feature marginals stay stable? |
| Complete gallery: `production_monitoring.gif` | 424,836 | When do labels make a response decision observable? |

Candidate hashes and inspection records are retained locally. No candidate was
unignored, embedded as a public asset, committed or published. Large galleries,
databases, models, CSVs, browser captures and intermediates remain local.
The root EN/PT READMEs were intentionally not updated in this visual phase,
pending the author's review. Thresholds, cost assumptions, scenario mechanisms
and every interpretation candidate above still require that review.

## Automated checks actually executed

The final complete-topic command was
`python scripts/validate_repo.py tests --scope 08-mlops-llmops/101-mlops-overview`.
It passed **70 cases across three isolated files**, with **no skips** and
**two SQLAlchemy `noload` deprecation warnings** inside MLflow: 33 analytical,
33 visual scientific/workflow and four visual integration/export/AppTest cases.
This includes the original analytical study, not the entire repository suite.
Temporary test fits are implementation checks and are not substituted into
the measured study table above.

`ty check` passed for all six new executable visual modules using the isolated
Python interpreter. Offline `uv pip check` verified compatibility of all
**110 installed packages** in that environment. The final Pareto annotation
adjustment was additionally exercised by targeted real PNG generation and
image inspection. Repository syntax, internal links and diff checks are part
of the final handoff: **805 public Python files parsed**, **3,224 internal
links checked in 478 Markdown files**, and `git diff --check` passed.
No remote CI execution is claimed. The temporary review browser and all three
localhost servers were stopped after inspection.

Suggested extensions remain unexecuted: multi-seed uncertainty, monitoring
false-alarm/power calibration, measured load/capacity, live cloud deployment,
real production rollback and LLM/RAG quality evaluation. Full-mode generation
with 100-tree forests and 50 timing repeats was not run as a study experiment.
