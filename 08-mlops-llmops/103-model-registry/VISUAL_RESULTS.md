# Visual lab execution record

[Gallery guide](VISUAL_LAB.md) · [Analytical execution record](notes.md)

## Full measurement on 2026-12-10

This run is separate from the two-model analytical study. Run
`run-9ad90b6afb49-20261210T214240Z-qe5tla8b` used seed 42, Python 3.11.14,
scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1 and joblib 1.6.0 on Windows
10 with an Intel Core i7-7700HQ and eight logical processors. The visual
runtime used Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0, NetworkX 3.6.1
and Streamlit 1.68.0. The local SQLite registry used SQLite 3.50.4.

### Seven versions and two training snapshots

**Hypothesis.** Controlled changes to the training recipe or data can produce
different validation results, payload sizes and timings. An operational
constraint may select a different model from the validation F1 leader.

**Configuration.** Of 2,400 synthetic rows, 1,440 form the training pool and
480 each form validation and holdout. Each training snapshot contains 1,007
rows. Snapshot A has 28.60% positives and B has 12.02%. All model comparisons
use identical validation rows. Timing uses the same 32-row batch, 10 warm-up
calls and 60 sequential repetitions under single-thread limits.

| Version | Changed training input | Snapshot | Validation F1 | ROC-AUC | Median ms | p95 ms | KiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Baseline, 48 trees at depth 6 | A | 0.7382 | 0.9257 | 3.666 | 4.454 | 283.43 |
| 2 | Depth 2 | A | 0.2738 | 0.8376 | 3.461 | 4.243 | 46.24 |
| 3 | Unbounded depth | A | 0.8197 | 0.9518 | 4.111 | 7.720 | 791.76 |
| 4 | 96 trees | A | 0.7426 | 0.9290 | 6.779 | 7.866 | 574.52 |
| 5 | Forest seed 43 | A | 0.7554 | 0.9239 | 3.603 | 4.536 | 292.49 |
| 6 | Lower training positive fraction | B | 0.4835 | 0.9226 | 3.450 | 4.420 | 241.40 |
| 7 | Scaled logistic regression | A | 0.7059 | 0.8472 | 0.479 | 0.551 | 1.69 |

Version 3 led in validation F1 and was the sole model scored on the
holdout. Its holdout F1 was 0.7627 and ROC-AUC was 0.9362. The default
promotion gates were F1 ≥ 0.6882, p95 ≤ 5.5677 ms and size ≤ 354.29 KiB.
Versions 1, 5 and 7 were eligible. The policy selected version 5. The
Pareto frontier was v1, v3, v5 and v7. Version 7 had the lowest measured
p95 and the smallest serialized payload. The optional MLflow 3.18.1 mirror
registered seven versions and resolved its `candidate` alias to
validation leader v3.

**Interpretation candidate for author review.** The example gives distinct
answers to a validation ranking and an eligibility question. The default
gates are baseline-derived teaching choices. The latency observations
come from one local run and workload shape. No service, deployment costs,
production population or uncertainty across hardware was measured.

### Recovery, repetition and byte integrity

**Hypothesis.** Artifact reload and repeated training can agree on
predictions. A controlled change to the fitting recipe can change
predictions independently of class decisions.

**Configuration.** Compare all scenarios against v1 on the same 480
validation inputs with absolute tolerance $10^{-12}$ and zero relative
tolerance. Use the SHA-256 of the exact serialized joblib payload.

| Scenario | Max absolute difference | Mean absolute difference | Class agreement | SHA-256 equal | Within tolerance |
|---|---:|---:|---:|---|---|
| A · Reload artifact | 0 | 0 | 100.00% | Yes | Yes |
| B · Repeat recipe | 0 | 0 | 100.00% | Yes | Yes |
| C · Change seed | 0.2056 | 0.0394 | 96.25% | No | No |
| D · Change training snapshot | 0.4800 | 0.1257 | 89.38% | No | No |
| E · Change depth | 0.3625 | 0.0732 | 94.79% | No | No |

The integrity demo flipped one bit in a copy of v1's artifact at byte
offset 145,116. The original digest verified and the copied artifact was
rejected. The two SHA-256 digests differed in 134 of 256 bits.

**Interpretation candidate for author review.** The repeat fit produced
identical bytes in this environment. The variation cases show that labels
can agree when probabilities differ. A single repeat cannot quantify
statistical reproducibility across runtimes. The one-byte check used a
trusted local reference and establishes neither artifact safety nor
authenticated provenance.

### Simulated rollout and measured retrieval

**Hypothesis.** A registry alias can diverge from an endpoint during rollout
and recovery. A prompt-only metadata change can leave retrieval intact
while a corpus change affects available evidence.

**Configuration and observations.** The simulated `champion` moved to v3
while `endpoint-v1-r7` still carried all traffic. During the canary, synthetic
p95 crossed the 180 ms gate at window 12. The timeline restored
`endpoint-v1-r7` and later reconciled the alias to v1. In the recovery
windows, only v1 served traffic and no synthetic p95 exceeded the gate.
For RAG, the same fixed question and TF-IDF retrieval returned identical
top-two results in A and B. Release C added a document and rebuilt the
index. `damaged_returns` ranked first at cosine similarity 0.745.

**Interpretation candidate for author review.** Version and endpoint
identities make the synthetic incident and recovery attributable. The
retrieval example measures evidence changes on one artificial query.
It provides no evidence on LLM generation, real incident recovery or
production guardrail performance.

## Local gallery export

The full gallery `gallery-z5wqk7b8` reused the verified measurement record
and generated six GIFs, four PNGs, six standalone Plotly files and a local
index. A separate `--quick --skip-gifs` run fitted seven versions on 900
synthetic rows and exported the PNGs and HTML pages. Its timings are kept
with that run.

Three previews were inspected and selected for Git. One animation follows
the construction of a model lineage. The other shows restoration of a
recorded serving revision. The still figure captures the 3D promotion
space and default gate outcomes. They total 590,785 bytes. [Preview manifest](assets/preview_manifest.json)

## Local browser verification

Headless Chrome 159.0.8154.58 on Windows completed 27 checks. The audit
opened all six interactive exports and the index, rotated the 3D camera,
changed the three eligibility gates, selected a reproducibility scenario
and switched RAG releases. It also exercised the nine Streamlit tabs, the
integrity display, the alias-only move, rollout, recorded rollback target
and reconciliation. The local Streamlit Agent API independently exercised
the promotion gate.

There were zero JavaScript errors and zero external requests during the
browser audit. Six Canvas/WebGL warnings were observed with software
rendering. This verification covers the inspected desktop flow. Mobile
layout, cross-browser behavior, hardware GPU performance and comprehensive
accessibility testing remain outside this run.
