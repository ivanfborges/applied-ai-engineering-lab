# Day 106 — Monitoring Classical ML Models

Can a frozen classifier lose predictive quality while its input and score
distributions look stable? This study compares label-free drift statistics
with realized ranking, probability and decision metrics across five
synthetic deployment scenarios. It also shows why a change in model inputs
can come from population movement or a serving transformation, with different
implications for diagnosis.

## Run the comparison

From the repository root with Python 3.11+ and the
[shared dependencies](../../pyproject.toml) installed:

```bash
python 08-mlops-llmops/106-monitoring-ml/example.py
python scripts/validate_repo.py tests --scope 08-mlops-llmops/106-monitoring-ml
```

Use `python -m pip install -e ".[dev]"` in a fresh environment to install
the shared runtime and test dependencies. The example uses NumPy, SciPy and
scikit-learn and prints both tables to stdout.

- [example.py](example.py) trains and freezes a logistic regression, then
  reports KS $D$, PSI and Wasserstein-1 for each input feature and the predicted
  probability. With labels, it reports prevalence, ROC-AUC, accuracy at 0.5,
  Brier score and log loss.
- [from_scratch.py](from_scratch.py) implements PSI with shared reference
  quantile cuts, open-ended bins and explicit smoothing.
- [notes.md](notes.md) explains shift assumptions, multivariate blind spots,
  training-serving parity, reference windows and delayed label evaluation.
- [tests/test_monitoring.py](tests/test_monitoring.py) checks PSI and the
  paired comparisons for concept reversal, covariate shift and serving skew.


## Interactive visual lab

The [visual lab guide](VISUAL_LAB.md) shows how to generate the animations,
offline Plotly surfaces, delayed-label dashboard and playground. The
[dated visual results](VISUAL_RESULTS.md) record a separate synthetic run.
The [export entry point](visualizations.py) and
[visual tests](tests/test_visual_monitoring.py) live alongside the analytical
example. Generated media and reports are local outputs under `outputs/`.

## Synthetic experiment · 2026-12-11

**Hypothesis.** Irrelevant-feature drift can leave predictive quality nearly
stable. Conditional reversal can degrade quality while leaving all input and
score drift statistics unchanged relative to the same reference. An additive
serving error can preserve ranking while changing probability quality and
decisions.

**Configuration.** The run used Windows, Python 3.11.14, NumPy 2.4.6, SciPy
1.17.1 and scikit-learn 1.9.1. Seed 42 generated independent training, reference
and stable windows of 5,000 rows each. Each row starts with independent
standard-normal signal and noise features. Labels are Bernoulli draws with
probability $\sigma(2.5x_{\mathrm{signal}})$, where $\sigma$ is the logistic
sigmoid. A logistic regression with L2 regularization (default $C=1$),
`lbfgs` and a 200-iteration limit is fitted only on training data. PSI uses
ten requested reference bins and smoothing of $10^{-6}$. The labeled
evaluation uses a fixed decision threshold of 0.5.

| Window | Change relative to the stable window |
|---|---|
| Stable | Independent draw from the reference distribution |
| Irrelevant drift | Add 2 to the noise feature. Keep the outcomes. |
| Covariate shift | Add 1.5 to the underlying signal. Compute outcomes from the shifted signal with the same uniform draws and conditional formula. |
| Concept reversal | Keep both inputs. Negate the signal in the outcome formula and reuse the same uniform draws. |
| Serving skew | Add 1.5 to the signal delivered to the model. Keep the underlying rows and outcomes. |

**Observed results.** The table reports selected columns from the stdout
output, rounded to four decimals. Distribution distances compare each window
with the independent reference. Quality metrics use the labels for the
corresponding row of the table.

| Window | Signal $W_1$ | Noise $W_1$ | Score $W_1$ | ROC-AUC | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Reference | — | — | — | 0.8926 | 0.8096 | 0.1329 |
| Stable | 0.0226 | 0.0646 | 0.0062 | 0.8997 | 0.8152 | 0.1278 |
| Irrelevant drift | 0.0226 | 1.9371 | 0.0033 | 0.8997 | 0.8148 | 0.1278 |
| Covariate shift | 1.4791 | 0.0646 | 0.3833 | 0.9216 | 0.9176 | 0.0604 |
| Concept reversal | 0.0226 | 0.0646 | 0.0062 | 0.1031 | 0.1880 | 0.6146 |
| Serving skew | 1.4791 | 0.0646 | 0.3833 | 0.8997 | 0.5684 | 0.3474 |

### Interpretation candidates for author review

- The noise offset moved its marginal distribution while accuracy changed
  from 0.8152 to 0.8148. The concept reversal reused exactly the same scored
  inputs as the stable window and moved ROC-AUC from 0.8997 to 0.1031.
  Distribution statistics measure change in their monitored signals.
- Covariate shift and serving skew produced identical features and scores at
  the model boundary. Paired feature parity and eventual outcomes support
  diagnosis. The covariate window had higher positive prevalence (0.8868
  versus 0.4996), so its accuracy describes a different population.
- The serving offset preserved score ranking and ROC-AUC on the same labeled
  rows. Accuracy fell to 0.5684, Brier loss rose to 0.3474 and log loss rose
  from 0.4005 to 1.2417. A monitoring policy needs metrics for probabilities
  and decisions alongside discrimination.

These results come from one synthetic seed with deliberately large
interventions, shared draws across scenarios and complete labels. They
provide no calibrated alert thresholds, production effect sizes or estimates
for delayed and selective outcomes. The local experiment is implemented and
executed. Interpretation review remains with the author.
