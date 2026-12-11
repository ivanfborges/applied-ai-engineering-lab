
# Day 106 visual lab · Classical ML monitoring

The lab scores synthetic populations with one frozen logistic regression and
asks which changes can be seen before the outcomes arrive. It is a separate
experiment from the [analytical comparison](README.md). The
[dated execution record](VISUAL_RESULTS.md) identifies the parameters actually run.

## Run locally

From the repository root, use Python 3.11+ with the
[shared runtime and test dependencies](../../pyproject.toml). In a fresh
environment install them with `python -m pip install -e ".[dev]"`.

```bash
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --list
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --all --quick
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --all
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --experiment concept_drift --frames 100 --fps 12
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --experiment performance_surface --format html
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --experiment production_dashboard --windows 84 --label-delay 5
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --experiment data_drift --show
python scripts/validate_repo.py tests --scope 08-mlops-llmops/106-monitoring-ml
```

Repeat `--experiment` to run several experiments. `--seed` controls the
independent random streams and `--sample-size` sets evaluation rows per
window (80–12,000). The model trains once per run with at least 5,000 rows
and uses an independent reference. By default the full run uses 5,000
evaluation rows, 72 frames and 84 production windows. Quick mode uses 640
rows, 12 frames, 60 production windows, coarser surfaces and smaller GIF
canvases. `--frames` sets trajectory lengths, `--fps` controls playback,
and the dashboard renders one frame per prediction window. The significance
animation uses up to 60 distinct sample sizes. `--show` opens completed
exports in the default browser.

Outputs go to a new UTC-stamped subdirectory in the topic's ignored
`outputs/` directory. Use `--output-dir` to choose a different parent.
`scenario_metrics.csv` contains measured scenario or cohort values when
the run generates tabular metrics. Blank cells include inapplicable metrics
and undefined outcomes. `experiment_metadata.json` records settings,
versions, frozen coefficients, sizes and SHA-256 hashes. Plotly is embedded
in each HTML export. Open those files directly. Browser WebGL support is
needed for the 3D scenes. [Plotly HTML export][plotly] ·
[Matplotlib PillowWriter][pillow]

## Experiments

| CLI experiment | Question, control and expected response | Local exports |
|---|---|---|
| `data_drift` | What moves when X1's mean and variance change? Shared draws and fixed reference cuts expose density, ECDF, bin contributions and drift statistics. The outcome formula stays fixed. | `01_data_drift_evolution.gif` |
| `concept_drift` | Which metrics can react when only the conditional slope changes from positive through zero to negative? Inputs and scores are exactly shared. Label-based metrics respond when newly generated outcomes disagree with the frozen model. | `02_concept_drift_evolution.gif` |
| `prediction_drift` | Can score drift identify its cause? Compare the same additive signal shift applied to the population or only to the serving input, then change the concept with inputs held fixed. Score, predicted-positive and actual-positive summaries have distinct meanings. | `03_prediction_drift.gif` |
| `irrelevant_drift` | How can a large shift have little predictive impact? Shift X2, which is absent from the label formula. The fitted X2 coefficient remains in the model, so small score changes can occur. | `04_irrelevant_feature_drift.gif` |
| `serving_skew` | What does ROC-AUC miss? Apply increasing offsets only to the served X1 and reuse the same raw observations and labels. A linear-logit offset preserves ordering subject to floating-point ties. Changes to probability estimates and threshold decisions appear in reliability, loss and confusion. | `05_training_serving_skew.gif` · `05_calibration_vs_discrimination.png` |
| `performance_surface` | How do feature mean and concept slope interact in one synthetic model? Each grid point uses common Gaussian and uniform draws. Select one of six metrics and rotate or zoom the scene. Hover shows the parameter pair and its measured result. The plotted answer depends on this generator. | `06_drift_performance_surface.html` · `06_drift_performance_surface.png` |
| `multivariate_drift` | Can normal marginals conceal a covariance change? The population correlation moves from +0.8 to −0.8. Sample ellipses and marginals sit beside held-out domain AUC. The domain detector uses an interaction and quadratic terms. The 3D view shows the corresponding theoretical Gaussian density. | `07_multivariate_drift.gif` · `07_joint_distribution_3d.html` |
| `metric_comparison` | Which statistics respond to location, variance, tails and mixture changes? Axes use independent scales. A separate sequence compares KS D and nominal p-values across repeated samples at the same population effect. | `08_drift_metric_comparison.png` · `08_sample_size_vs_significance.gif` |
| `label_shift` | What changes with class prior alone? The class-conditional feature pools come from the unchanged original population. One shared uniform draw per row chooses which pool supplies its feature pair. Ranking, precision, average precision and reliability can respond differently. | `09_label_drift.gif` |
| `production_dashboard` | When can a monitoring team confirm degradation? Replay stable activity, irrelevant and informative drift, concept reversal, a serving defect and recovery. Move the clock, examine missingness and parity, and select the reference used for distribution alerts. | `10_production_monitoring_dashboard.gif` · `10_production_monitoring_dashboard.html` · `10_production_monitoring_summary.png` |
| `temporal_patterns` | How does the same illustrative PSI trigger respond to a step, a changing mixture, a continuous location shift and recurring regimes? The animation reports the first threshold breach observed in each path. | `11_temporal_drift_patterns.gif` |
| `playground` | What happens when I move the shift, scale, concept, serving offset, correlation, expected prevalence or sample-size control? The browser recomputes model probabilities, distributions and metrics on the embedded paired draws. | `12_interactive_monitoring_playground.html` |

[visual_data.py](visual_data.py) defines the simulation and numerical metrics.
[visual_experiments.py](visual_experiments.py) runs controlled comparisons and
the label-release logic. [visual_render.py](visual_render.py) and
[visual_html.py](visual_html.py) render exports.
[visual_playground.js](visual_playground.js) recalculates the standalone playground.

## Reading the signals

The conditional generator is $\sigma(2.5cX_1+b)$ with a standard normal latent
pair, configurable location, scale and dependence, and a fixed threshold of
0.5. Gaussian correlation preserves both standard-normal marginals when
marginal parameters are unchanged. The score curves hold X2 at zero, while
sample scores use both features. Time sequences reuse random draws within an
experiment where a controlled comparison calls for pairing. The dashboard uses
new observations in each window. The analytical example has its own seed
stream and configuration.

The drift comparison uses requested decile cuts from the reference only and
merges ties. Tail bins are open-ended. PSI and directional KL in nats use
smoothed histogram probabilities. Jensen–Shannon divergence uses base 2 and
squares SciPy's Jensen–Shannon distance. A constant reference yields no
histogram divergence with those cuts. KS and Wasserstein-1 remain defined for
finite constant samples. KS p-values are nominal asymptotic values for an
individual two-sample comparison. Sample reuse across frames creates dependent
looks. The charts illustrate repeated comparisons and effect size. They
provide no production-calibrated significance rule. [SciPy KS][ks] ·
[SciPy Jensen–Shannon distance][js]

In the production replay, immediate distribution alerts use a PSI threshold of
0.25 for either feature or a score Wasserstein-1 threshold of 0.10. The
fixed baseline uses the independent reference. The rolling baseline uses up
to five preceding windows, and the seasonal baseline uses an independently
generated healthy reference indexed by a 12-window phase. The rolling
reference can absorb persistent changes. The confirmed alert uses a Brier
increase of 0.07 over the fixed reference and only appears when the cohort's
labels are released. The CSV columns prefixed with `latent_` contain simulator
truth. The replay masks these values until the configured availability time.
Missing outcomes, selective labels and operational data-access controls
require separate designs.

The playground varies expected prevalence by solving for the conditional
intercept over the selected sample. It is a conditional change and illustrates
a different mechanism from the pure label-shift experiment. Moving the
sample-size control compares equal-size prefixes of independent reference
and production draws. Results vary across seeds and sample sizes and do
not estimate a production effect or prescribe retraining.

[plotly]: https://plotly.com/python/interactive-html-export/
[pillow]: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
[ks]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
[js]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html
