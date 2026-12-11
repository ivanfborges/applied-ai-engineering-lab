
# Visual lab results · 2026-12-11

The AI assistant ran the [visual lab](VISUAL_LAB.md) on synthetic data.
Interpretation candidates await author review.

## Quick gallery

From the repository root, with Python 3.11.14 on Windows and one numeric
thread per BLAS/OpenMP pool:

```bash
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --all --quick
```

The run ID was `20261211T132216825928Z`. The seed was 42, with 5,000
training rows, 640 evaluation rows per window, 12 frames per standard
trajectory, 10 FPS, a 9 × 9 performance grid and 60 monitoring windows.
Labels arrive five windows after prediction. Package versions were NumPy
2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Matplotlib 3.11.2, Pillow 12.3.0
and Plotly 6.9.0.

All 12 experiments executed. The gallery contained 10 GIFs, four PNGs, four
standalone HTML files and 374 metric rows. The local artifact audit decoded
each GIF frame and PNG, checked the standalone HTML structure and matched
all 18 SHA-256 hashes to the run metadata.

### Measured comparisons and interpretation candidates

| Experiment and expected response | Observed in the quick run | Interpretation candidate |
|---|---|---|
| Mean and variance change should move marginal statistics. | X1 KS D rose from 0.0313 to 0.5828, and PSI rose from 0.0160 to 1.8654. | Both detect changes in the measured feature. Their magnitudes use distinct definitions. |
| Concept reversal should change outcome metrics with the same inputs and scores. | Score Wasserstein-1 against the independent reference remained 0.0117, while ROC-AUC fell from 0.8927 to 0.1216 and Brier rose from 0.1345 to 0.6029. | A label-free score monitor can be quiet even when ranking deteriorates. The small nonzero distance is a difference from the independent reference. |
| A noise-feature shift can coexist with stable quality. | X2 PSI rose from 0.0381 to 8.3092. Accuracy stayed at 0.8016 and Brier moved from 0.1345 to 0.1343. | The fitted noise coefficient was small, and the outcome formula did not use X2. |
| A paired additive serving defect should preserve ranking and change decisions. | At offset +2.5, ROC-AUC stayed at 0.8927. Accuracy fell from 0.8016 to 0.5172 and Brier rose from 0.1345 to 0.4573. | Ordering stayed the same on the paired rows. Inspect parity and probability reliability even if ROC-AUC holds. |
| The effect of mean shift depends on the target mechanism. | At mean shift 0, the surface gave Brier 0.1329 at concept +1 and 0.6032 at −1, with feature W1 at 0.0438 in both cells. At mean shift +2 and concept +1, feature W1 was 2.0222 and Brier was 0.0361. | The shifted population put more mass on cases with confident correct scores in this generator. The surface is specific to this model and sample. |
| A covariance change can escape marginal monitoring. | Empirical correlation moved from +0.7954 to −0.7882 and held-out domain AUC rose from 0.5149 to 0.8761. The end-window marginal KS statistics were 0.0297 and 0.0594. | The detector can separate joint distributions with little movement in the marginals. Domain AUC measures domain separation. |
| More observations can shrink a KS p-value at a fixed population difference. | With a mean difference of 0.18, the median nominal p-value was 0.2896 at 40 observations per side and $8.75\times10^{-9}$ at 2,560 across eight repeats. Median KS D fell from 0.2125 to 0.0865. | At small sample sizes the empirical maximum gap includes more sampling noise. Significance and effect magnitude inform different questions. |
| Label shift changes the mixture while preserving the class-conditional laws. | Realized prevalence rose from 0.0844 to 0.9172. Average precision rose from 0.5037 to 0.9839, and recall moved from 0.7963 to 0.7888. | Precision and average precision respond to the changed base rate. The finite-sample class draws also affect metrics. |
| A moving baseline and late labels affect alert timing. | The concept event at window 30 had Brier 0.5827, released at window 35. During the serving defect, rolling X1 PSI fell from 3.1088 at window 40 to 0.0241 at window 47. Parity error was still 1.7 and fixed X1 PSI was 1.8952 at window 47. | The rolling baseline adapted to the defect. Version and parity evidence can help diagnose that persistence. |
| Different trajectories can cross the same threshold on the same frame. | The fixed PSI rule first breached at frame 5 for sudden, mixture and incremental changes and at frame 3 for recurrence. | A first breach is a property of the specified sample, threshold and intervention timing. |

The study uses one seeded model, designed effects and finite synthetic
windows. Alert thresholds are illustrative and nominal p-values are for
individual comparisons. The replay uses a known constant label delay and
does not estimate the effect of unlabeled or selectively observed outcomes.


## Targeted replay

Run `20261211T133138873760Z` repeated the concept and prediction
trajectories and the performance surface with the same seed and sample sizes.
It includes an exact zero concept coefficient in the animation and has
more space for the 3D metric selector.

```bash
python 08-mlops-llmops/106-monitoring-ml/visualizations.py --quick --experiment concept_drift --experiment prediction_drift --experiment performance_surface
```

The zero-coefficient frame reached ROC-AUC 0.4873 and Brier 0.3821, with
the same score Wasserstein-1 of 0.0117 against the independent reference.
At offset +1.5, covariate shift and serving skew both reached score W1 of
0.3921. Accuracy was 0.9141 for covariate shift and 0.5734 for skew, with
realized prevalence 0.9031 and 0.5063 respectively. The measured score
shift leaves the cause ambiguous. The same feature values reached the
model through different mechanisms and had different outcomes.

The local artifact audit decoded the updated figures and confirmed the
hashes of all four updated exports. Use this run's concept GIF and surface
for preview review.


## Browser validation

The final offline audit used headless Chrome 159.0.8154.58 and software
WebGL. It passed 21 checks across the four HTML exports, including surface
selection, camera rotation and zoom, replay release at the original cohort
index, baseline selection and the seven playground controls. The playground
also fit a 480 px viewport after resize. The audit recorded zero page errors
and zero external HTTP requests. Chrome emitted six Canvas2D/WebGL
performance warnings.

Earlier audit attempts waited for a hidden Plotly container and sampled the
mobile width before the final plot had resized. Inspecting the rendered DOM
and measured chart widths resolved both checks. The browser evidence covers
the inspected Chrome flows and sample viewport. Native GPU performance,
cross-browser behavior and accessibility require separate validation.

## Preview candidates

Keep generation outputs under ignored `outputs/`. The concept reversal
GIF, the calibration and discrimination PNG and the final monitoring
summary PNG cover three distinct questions. The hidden multivariate drift
GIF and the performance surface PNG are alternatives for emphasizing joint
shift and the 3D grid. Each file's run metadata carries its hash. Preview
selection, interpretation and publication await author review.
