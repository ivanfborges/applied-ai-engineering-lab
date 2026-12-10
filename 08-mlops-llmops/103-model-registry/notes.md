# Model registry, lineage and reproducibility

## Trace the decision from a version back to its inputs

| Record | What it identifies | Evidence in this study |
|---|---|---|
| Tracking run | One training and evaluation execution | Random-forest parameters, validation metrics and a shared lineage record. Only the selected run receives holdout metrics. |
| Dataset snapshot | The rows and their assigned roles | SHA-256 of one synthetic NumPy archive containing features, labels and the three index arrays. Both runs reference the same archived bytes. |
| Source and runtime | The implementation and environment used | Source files and byte digests, Git HEAD for context, Python/platform and relevant package versions. The archived files can identify worktree code ahead of HEAD. |
| Registered version | The artifact made available under a model name | Version number, linked run ID and a digest of the serialized estimator payload. |
| Alias | The version currently selected for a purpose | MLflow's `candidate` alias resolves to the validation selection. The separate SQLite example records each move of `champion`. |
| Serving revision | The bundle actually loaded by an endpoint | A deployment system would record its resolved model version, runtime image, input contract and traffic allocation. |

The same Git commit may produce multiple artifacts. Fitting depends on the
dataset $D$, code $C$, hyperparameters $\lambda$, seed $s$ and environment
$E$, which can be summarized as

$$
\theta = \operatorname{Train}(D, C, \lambda, s, E).
$$

The evaluation record also needs its population, label definition, split,
metric implementation and decision rule. In the example, F1 assigns equal
weight to precision and recall for label 1 and uses the classifier's
`predict` decisions. ROC-AUC uses positive-class probabilities and describes
ranking. The two hyperparameter configurations share one validation split.
An F1 tie goes to the first declared configuration. Holdout F1 and ROC-AUC
are computed after selection and never feed back into the rule. Using holdout
results to revise the rule would require fresh independent evidence.

## Recovery and repeated training

- **Artifact identity.** Compute SHA-256 on defined bytes and retain the expected
  digest in a trusted record. This study hashes the entire dataset archive and
  the MLflow `model.pkl` payload. Metadata such as the MLflow model signature
  and its environment files lie outside the latter digest. Matching digests
  support identity for the hashed bytes. Authentication and trusted provenance
  require controls over who can write the artifact and its reference digest.
- **Predictive equivalence.** For matched inputs, compare the same ordered
  probability outputs. The test here bounds the greatest absolute difference
  $\max_{i,k} |p_{ik}^{(a)}-p_{ik}^{(b)}|$ by $10^{-12}$ across validation rows
  $i$ and classes $k$, with zero relative tolerance. A real decision policy may
  also require exact agreement around a classification threshold.
- **Training reproduction.** Repeat fitting from the fixed inputs and
  configuration and compare on the same validation rows. Different seeds,
  library versions, hardware, parallel reductions and nondeterministic kernels
  can change outcomes. Byte equality of a retrained artifact and statistical
  agreement across repeated runs are separate targets.

The NumPy archive hash is sensitive to serialization and row order. Identical
tables can have different archive bytes. A data digest records identity for a
given representation and the snapshot provides recovery. For restricted
production data, retain a governed immutable reference with schema and
retention information. Preserve the preprocessing and feature order that
define the input contract.

## Aliases, promotion and serving rollback

The educational registry stores artifact bytes, digest and metadata in one
SQLite row. Each alias transition appends an event. Resolving an alias reads
its latest event. Updating an alias acquires a SQLite write transaction,
compares the current version with the expected version, verifies the target
digest and appends the transition. A conflict or digest failure leaves the
history intact. The check compares the target version only. Detecting a move
away and back would require comparing an event ID or revision counter.
The database has no access-control or signing layer. A process with direct
write access can change both the bytes and the digest.

In a deployment workflow, predictive improvement is one constraint alongside
latency, cost, fairness and approval requirements. Review uncertainty and
compatibility with the runtime and feature contract before directing traffic.
An operational rollback needs the previous artifact and compatible runtime,
configuration and input contract. Verify the version actually loaded and its
health after changing traffic. An alias history is evidence about registry
state. The model artifact and the corresponding serving revision need their own
retention policies.

For a RAG or agent release, record the provider model ID, generation settings,
prompt version, corpus snapshot, chunking and embedding revisions, index build,
retrieval and reranking settings, tool schemas, workflow and evaluation set.
Managed model IDs are observations of provider identity and availability at
release time. Behavioral regression tests help when weights and serving
changes are outside the application's control.

## Local execution on 2026-12-10

### MLflow and synthetic classification

**Hypothesis.** Two registered versions can share a data snapshot while
preserving distinct training evidence. The selected artifact can be recovered
and reproduce validation probabilities within the declared tolerance. A
repeat fit on the same configuration can be checked independently.

**Configuration.** The run generated 2,000 synthetic rows with 12 features
and nominal class weights 0.7 and 0.3. The generator, stratified split and
forests used seed 42. The train, validation and test sets contained 1,200, 400
and 400 rows, respectively. Both forests used one worker. The environment
was Windows, Python 3.11.14, MLflow 3.18.1, SQLAlchemy 2.1.10, scikit-learn
1.9.1, NumPy 2.4.6 and SciPy 1.17.1. The model runtime also recorded joblib
1.6.0, threadpoolctl 3.8.0 and cloudpickle 3.1.3.

**Observed at 21:34 UTC.** Both runs retained the same dataset digest and
different model payload digests. Version 2 resolved from the `candidate`
alias and its payload digest matched the logged estimator. Values below are
rounded to four decimal places.

| Version | Trees | Max depth | Validation F1 | Validation ROC-AUC | Holdout F1 | Holdout ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 3 | 0.3310 | 0.8480 | — | — |
| 2 | 100 | 8 | 0.6900 | 0.9243 | 0.7685 | 0.9439 |

On all 400 validation rows, the maximum absolute probability difference was
`0.0` for both the artifact reload and the fresh fit of version 2's
configuration, against a tolerance of `1e-12`.

**Interpretation candidate for author review.** The shared snapshot, run
metadata and pinned version are sufficient to explain and recover this
selection in the tested environment. Review the choice of F1 and tolerance
for the intended use. Depth and tree count changed together, so the result
cannot attribute the F1 difference to either parameter alone. A single
synthetic split gives no estimate of variation across datasets or runtimes.

### SQLite alias and integrity checks

**Hypothesis and configuration.** A registry with two mock payloads can
restore an earlier alias target without creating a new model version. A
changed payload with an unchanged digest should fail verification. The
standard-library example used Python 3.11.14 and SQLite 3.50.4.

**Observed.** The CLI created versions 1 and 2 and recorded the assignment,
move and restoration of `champion` (unset → 1 → 2 → 1). It read version 1
back successfully. In the focused tests, altering a payload directly in
SQLite caused both a read and a proposed alias update to fail. Two competing
requests with the same expected version produced one transition and one
conflict.

**Interpretation candidate for author review.** The transition history
explains which registered version the alias resolved to. The integrity check
covers changed bytes with a preserved digest reference. The evidence covers
the educational API, mock artifacts and local database transactions.

## Proposed follow-up

Change only the training population while freezing the validation and test
indices and rows. Compare the training snapshot identities and the two
validation prediction sets. Keep repeated training and artifact recovery as
separate comparisons. This changed-population experiment has not been run.

## References

- Model names, sequential versions and mutable aliases. [MLflow Model Registry](https://mlflow.org/docs/latest/registry/)
- Tracking and artifact stores, and the logged-model URI. [MLflow Tracking](https://mlflow.org/docs/latest/tracking/)
- Compatible runtimes and trusted deserialization. [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
