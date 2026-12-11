# Monitoring classical ML models

## Which distribution changed?

Let $X$ represent correctly defined features, $Y$ the outcome, $S=f(X)$ a
score from a frozen model and $\hat{Y}=\mathbf{1}\{S\ge\tau\}$ a binary
decision. Let $t$ index a prediction window.

$$
P_t(X,Y)=P_t(Y\mid X)P_t(X)=P_t(X\mid Y)P_t(Y).
$$

| Observation or assumption | What it describes |
|---|---|
| Data drift | $P_t(X)$ changes. Reweighting the population can change overall model quality even if conditional behavior is stable. |
| Covariate shift | $P_t(X)$ changes while $P_t(Y\mid X)$ stays fixed. |
| Concept drift | $P_t(Y\mid X)$ changes. A pure conditional change can leave $P_t(X)$ fixed. |
| Label drift | $P_t(Y)$ changes. Under the stronger label-shift assumption, $P_t(X\mid Y)$ stays fixed. |
| Prediction drift | The distribution of scores or decisions changes. Check model, calibration and threshold versions when comparing windows. |
| Training-serving skew | A serving feature or transformation differs from its training definition. Compare the same entity, timestamp, unit and feature version in both paths. |
| Performance decay | Expected loss or a task metric worsens. Compare equivalent cohorts and label definitions before attributing a change to the model. |

A frozen deterministic score is a function of its inputs. If $P_t(X)$ is
unchanged, $P_t(S)$ is unchanged even when the labels associated with those
inputs change. Also, identical marginals for each feature can conceal a change
in their dependence. With two standard normal marginals, correlations of
$+0.8$ and $-0.8$ produce different joint distributions. A held-out domain
classifier can help detect this. Its evaluation split should isolate entities
or time blocks when repeated rows or temporal structure are present. Domain
discrimination measures separability of windows. Predictive impact needs its
own evaluation. [Empirical study of dataset-shift detectors][dataset-shift]

In the example, covariate shift and serving skew deliver the same feature
values to the model. Their outcomes differ because one intervention changes
the latent population and the other changes only the model input. Paired
offline and serving feature values supply evidence about parity that an
aggregate drift dashboard cannot recover.

## Choosing a distribution statistic

| Statistic | What it measures | Monitoring considerations |
|---|---|---|
| Two-sample KS $D=\sup_x\lvert F_{\mathrm{ref}}(x)-F_t(x)\rvert$ | Largest empirical CDF gap for one feature or score | Report window sizes and effect magnitude. Standard p-values assume independent samples from continuous distributions under the null. Ties, temporal dependence, overlapping windows and repeated tests affect inference. |
| Wasserstein-1 $W_1=\int\lvert F_{\mathrm{ref}}(x)-F_t(x)\rvert\,dx$ | Integrated CDF gap in the original units | Interpret using domain units or an explicit scale. Tail values can matter even when the largest CDF gap is small. |
| PSI | Symmetric divergence of two histograms on shared bins | Depends on the cuts and treatment of sparse bins. Use comparable reference windows and version the binning and smoothing policy. |
| Jensen–Shannon divergence | Mean of two KL divergences to the midpoint distribution | Useful for shared categorical support. SciPy's function returns the square root of the divergence. |

API definitions are available in the SciPy references. [KS][ks] ·
[Wasserstein-1][wasserstein] · [Jensen–Shannon distance][js]

For bin proportions $p_i$ and $q_i$, the population stability index is the
Jeffreys divergence of the histograms.

$$
\mathrm{PSI}(p,q)=\sum_i(q_i-p_i)(\log q_i-\log p_i)
=D_{\mathrm{KL}}(p\parallel q)+D_{\mathrm{KL}}(q\parallel p).
$$

The [NumPy implementation](from_scratch.py) chooses upper order statistics at reference quantiles as cuts,
reuses them for the current window and puts values on a cut
in the upper bin. Open-ended outer bins count observations beyond the
reference range. It merges repeated cuts and discards cuts at the reference
minimum, which would leave a reference bin empty. With $k$ remaining bins it
adds $\epsilon$ to each empirical proportion and divides by $1+k\epsilon$ on
both sides. This produces normalized probabilities and makes one-sided zero
counts finite. The value can depend on smoothing, and swapping the raw
windows can change the cuts even though the divergence is symmetric for fixed
bins. A constant reference or quantiles without a usable cut raise an explicit
error. Use a domain-defined boundary or compare departures from the expected
value in that case. Monitor missingness and invalid values as distinct data
quality signals.

A difference inside one bin is invisible to PSI. Independent rebinning of
each window can hide changes altogether. Calibrate any alert policy on
comparable healthy windows with a minimum count, a practical effect size and
a rule for persistence. Standard PSI cutoffs and unadjusted per-feature
p-values provide weak evidence for intervention across many repeated checks.

## Evaluating the frozen model

Expected predictive risk weights conditional error by the current population.

$$
R_t(f)=\mathbb{E}_{X\sim P_t(X)}\left[\mathbb{E}_{Y\mid X,t}
  \left[L(Y,f(X))\right]\right].
$$

This explains why covariate shift alone can raise or lower a metric. A new
window may put more weight on profiles where the model already makes more,
or fewer, errors. Importance weighting can estimate current risk if
$P(Y\mid X)$ is stable and the reference covers current support. Estimated
ratios $p_t(X)/p_{\mathrm{ref}}(X)$ can be noisy, especially where support is
thin. Under label shift the invariance condition is instead $P(X\mid Y)$.
[Label-shift assumptions and correction][label-shift]

ROC-AUC describes ranking. Adding a constant to every logistic-regression
logit preserves ranking on the same labeled rows when score precision
preserves the ordering. The offset changes probabilities and can move scores
across a fixed threshold. Accuracy measures decisions at that threshold and
can hide minority-class or subgroup deterioration. Brier score
($n^{-1}\sum_i(y_i-s_i)^2$) and log loss evaluate probabilities. Use reliability
curves or calibration intercept and slope to diagnose calibration directly.
For a rare positive class, include precision, recall, average precision and
the current prevalence. For regression, analogous checks include MAE,
residual bias and interval coverage. [ROC-AUC][auc] · [Brier score][brier]

## From a changed statistic to an investigation

1. Check data quality and parity first. Validate types, units, missingness,
   freshness and feature versions. Compare point-in-time offline values with
   serving values for matching requests and inspect recent pipeline changes.
2. Compare like windows. Keep a fixed known-good baseline for cumulative
   changes and a separate seasonal or rolling baseline for recent changes.
   A rolling window can absorb a recurring defect. Record the baseline
   version, sampling scheme and affected cohorts.
3. Evaluate outcomes when the prediction cohort matures. Join by prediction ID
   and group by original prediction time and model version. Treat pending
   outcomes as unknown. Report eligible, labeled and evaluated counts by
   cohort. Even fully mature cohorts can have selective labels. For example,
   loans denied by the policy have no observed repayment outcome.
4. Choose the intervention from the evidence. Repair a transformation defect
   or roll back its version. Assess whether a new threshold or recalibration
   meets decision requirements. If predictive relationships have changed,
   evaluate a replacement on temporally held-out data before rollout.

The executable study has complete synthetic labels and one model version.
The production workflow above is a design discussion. Candidate extensions
include repeated-seed experiments with smaller shifts and a held-out domain
classifier for changes in dependence. Those experiments remain proposals.

[dataset-shift]: https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html
[label-shift]: https://proceedings.mlr.press/v80/lipton18a.html
[ks]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
[wasserstein]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html
[js]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html
[auc]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
[brier]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html
