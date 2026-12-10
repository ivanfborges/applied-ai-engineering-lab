# Lifecycle decisions behind the example

## Reproducibility needs more than a seed

A useful model of training is

$$
M = \mathcal{T}(D,C,H,E,S),
$$

where $D$ is data, $C$ code, $H$ hyperparameters, $E$ the environment and $S$
the random state. Tracking only $H$ and $S$ leaves changes in the other inputs
unexplained. Hardware and nondeterministic kernels can still prevent bitwise
identity even with matching metadata.

The example records the generated array fingerprint, ordered split indices
and fingerprints, explicit estimator parameters, Git HEAD, worktree state,
hashes of both executable sources and installed distribution versions. Code
hashes distinguish uncommitted implementations sharing the same HEAD. The
environment manifest is an observation of a run, not a dependency lockfile.
Fingerprint headers contain shape and dtype; array order is preserved through
contiguous bytes. A different dtype or row order changes the fingerprint.

Real data needs a retained, access-controlled snapshot and its schema,
collection/label definitions and availability time. A hash cannot reconstruct
deleted data. Model lineage must also include the feature transformation and
decision policy. For time-dependent applications, an IID stratified split is
usually insufficient; evaluate label maturity, entity overlap and temporal order.

## Tracking, artifact storage and registry

MLflow runs group parameters, metrics and artifact references. SQLite stores
metadata; the explicitly configured local artifact directory stores model files
and JSON evidence. The model includes its fitted preprocessing and signature.
A signature describes an input/output contract; it does not validate feature
meaning, authorization or application risk.

Both candidates are logged, including a rejected winner. Registration happens
only after a fixed test gate. The `challenger` alias is a mutable registry
reference; `models:/day101_synthetic_classifier/1` identifies a particular
version within that registry. Version numbers from different databases are
not globally comparable. Each new example directory starts a fresh registry.

The program resolves the alias once and loads its explicit version. Changing
an alias later does not mutate an object already loaded into a process.
Registration and the `author_review_required` tag do not create human approval.
The tag is descriptive metadata, not an enforced authorization system.

The script runs serially and does not provide transactional orchestration or
automatic retries. An interruption after registration may leave a version
without the final report. Inspect the persisted run and registry before acting;
rerunning creates a new isolated directory, not an exactly-once operation.
Historical output directories are preserved. Concurrent alias promotion and
distributed side-effect recovery are outside this example.

## Selection and eligibility answer different questions

Candidate selection uses only validation quality:

$$
M^* = \operatorname*{arg\,max}_{M\in\mathcal{M}} Q_{\mathrm{validation}}(M).
$$

The declared candidate order breaks ties. The held-out gate then checks
$Q_{\mathrm{test}}(M^*) \geq 0.80$. The script never selects a runner-up using
test results and never fits preprocessing on validation or test observations.
It does not refit on train plus validation after selection: that would create
a different artifact requiring its own evaluation protocol.

The 0.80 threshold is an educational design choice, not a universal production
requirement. A single test set used to accept/reject many successive candidates
eventually becomes development data. A real release policy needs a predeclared
evaluation budget, uncertainty analysis and refreshed or reserved final data.
ROC-AUC measures ranking, not calibration, threshold-specific business utility
or fairness across subgroups. F1 uses the estimator's default decision rule and
is logged for context; it does not select candidates here.

An operational policy can require a conjunction:

$$
A = [Q\geq q_{\min}]\land[Q-Q_0\geq\Delta_{\min}]
    \land[L_{95}\leq L_{\max}]\land[C\leq C_{\max}].
$$

`evaluate_candidate` illustrates these four gates using authored AUC, p95
latency in milliseconds and cost per 1,000 predictions. These are hypothetical
fixtures, separate from the trained models. No timings or billing observations
are supplied by the main experiment. Invalid or missing numerical evidence
raises an error. Eligibility under this rule is not deployment authorization;
measured improvements also need uncertainty and comparable workloads.

## Pipeline automation and deployment

A scikit-learn `Pipeline` binds preprocessing to the estimator. An orchestrated
ML pipeline manages jobs and dependencies such as ingestion, training,
evaluation and delivery. This study uses ordinary sequential Python control
flow. It has no distributed scheduler, task cache or recovery service.

| Practice | Typical responsibility | Boundary |
|---|---|---|
| CI | Validate code, data contracts and evaluation logic | A passing code test is not model approval |
| Continuous delivery | Prepare a reproducible, eligible release | Release may still require approval |
| Continuous deployment | Release qualifying artifacts automatically | Requires enforced release and recovery policy |
| Continuous training | Train/evaluate candidates on new data or schedules | Does not imply automatic deployment |

Start with versioned code/data, a repeatable script and explicit release
ownership. Add scheduling, registries or distributed infrastructure when their
coordination benefit exceeds maintenance cost. Google Cloud's automation levels
are a reference for this progression, not a score assigned to this repository;
see the [primary references](references.md).

Serving architecture follows the workload. Batch scoring trades response
immediacy for throughput and operational simplicity. Online inference adds
availability, tail-latency and capacity requirements. Queued asynchronous
inference fits long-running requests but needs idempotency and status handling.

| Release strategy | What it exposes | What it cannot establish alone |
|---|---|---|
| Direct replacement | All new traffic uses the candidate | Safe performance under gradual load |
| Canary | Small initial traffic fraction, monitored rollout | Causal business impact without suitable assignment/design |
| Shadow | Mirrored inputs; candidate outputs do not control responses | Actual user response to the candidate's decisions |
| A/B experiment | Randomized units receive different policies | Safety without guardrails or valid causal design |

Rollback needs the earlier model, compatible code/dependencies, feature schema,
serving configuration and an owned recovery procedure. An alias change alone
does not restore a running service or undo decisions already taken. These
strategies and rollback are conceptual here; no service is deployed.

## What the mean-shift monitor measures

For each numerical feature $j$, the implemented statistic is

$$
d_j = \frac{|\overline{x}_{\mathrm{current},j}
              -\overline{x}_{\mathrm{reference},j}|}
             {s_{\mathrm{reference},j}}.
$$

The reference scale uses population SD (`ddof=0`). An alert occurs when
$d_j>0.5$, strictly. The threshold is a heuristic in reference-SD units, not a
p-value, a confidence interval or a calibrated false-alarm rate. Reference
windows need at least two rows; current windows need at least one. Both need
the same feature count and order and finite values. Constant reference
features raise an explicit error: a separate value-change or categorical rule
is preferable to hiding undefined scaling behind an arbitrary epsilon.

In the lifecycle diagnostic, the training split is the reference. The same
validation window is used before/after adding 1.5 training SD to feature 0.
This paired construction isolates a known perturbation; it is not sampled
production traffic. Labels are not evaluated after the perturbation, because
altering inputs without specifying a new joint data-generating process would
not establish real concept drift or performance decay.

The from-scratch example instead uses two independent 1,000-by-3 Gaussian
windows (seed 42), then shifts current feature 0 by 1.5 raw units. Its scales,
feature meanings and denominators differ from the lifecycle diagnostic.
Do not merge their reported scores into one experiment table.

Data drift concerns $P_t(X)\neq P_r(X)$; concept drift concerns
$P_t(Y\mid X)\neq P_r(Y\mid X)$. Label shift concerns $P_t(Y)$, with stable
$P(X\mid Y)$ in the classical label-shift assumption. Training-serving skew
concerns inconsistent features or preprocessing. None is synonymous with
predictive degradation.

A mean-only detector misses variance, tail, correlation and many multimodal
changes. The tests include an exact variance-only counterexample. Statistical
monitoring also needs missingness, schema/support checks and relevant joint or
categorical diagnostics. Alert thresholds should account for window size,
seasonality, many features/windows and the cost of investigation.

Predictive monitoring needs labels joined to logged prediction IDs, model and
policy versions, with maturity and censoring handled explicitly. Late labels
require comparing equally mature cohorts and reporting coverage. Unlabeled
drift is an investigation signal; healthy HTTP status and latency do not prove
useful predictions. Neither should automatically trigger retraining and release.

## Extension to LLMOps

For RAG and agents, the versioned unit expands to prompts, provider/model
versions, chunking, corpus snapshots, embedding/index versions, retrieval
filters, tool contracts and safety policies. Evaluate both component quality
and end-to-end behavior. A model registry alone cannot reproduce that system.
This study invokes no LLM, embedding service or agent framework.

## Suggested extensions — not executed as study experiments

- Compare forest depth using validation data and a fixed search budget.
- Repeat across independently generated seeds to study uncertainty; avoid
  turning the held-out gate into an adaptive model-selection score.
- Evaluate a range of shift intensities, variance-only and correlation shifts
  against a predeclared monitoring objective.
- Demonstrate two registry versions and alias reassignment, checking that an
  already loaded object remains unchanged until explicitly reloaded.

Integration tests repeat the fixed protocol for gate acceptance and rejection.
Those controls are implementation checks, not a hyperparameter sweep, seed
robustness study, deployed rollback or production benchmark.

## Execution record — December 10, 2026: first-principles diagnostic

Executed by Codex on Windows with Python 3.11.14 and NumPy 2.4.6, using
`python 08-mlops-llmops/101-mlops-overview/from_scratch.py` from the stable
reference environment. This is a new run; no historical study output was replaced.

**Hypothesis:** the fixed policy rejects a higher-AUC fixture that exceeds its
latency budget; adding a known feature-mean shift can cross the monitoring
threshold without establishing predictive degradation.

**Configuration:** seed 42, independent 1,000-by-3 standard-normal reference
and current windows, an additional 1.5 raw units on current feature 0 and a
strict alert threshold of 0.5 reference SD. Operational fixtures use
incumbent AUC 0.88, minimum AUC 0.85, minimum improvement 0.005, maximum
latency 100 ms and maximum cost 0.40 per 1,000 predictions.

| Control | Observed result |
|---|---|
| Feasible fixture: AUC 0.91, hypothetical latency 65 ms, cost 0.28 | All four gates passed |
| Slower fixture: AUC 0.94, hypothetical latency 180 ms, cost 0.28 | Rejected by latency gate |
| Unshifted current window | Scores [0.053522, 0.026955, 0.021521]; no alerts |
| Feature 0 shifted by 1.5 | Scores [1.533636, 0.026955, 0.021521]; only feature 0 alerted |

**Interpretation candidate — author review required:** the constructed cases
illustrate the difference between a quality ranking, conjunctive eligibility
and a feature-distribution alert.

**Limitation:** policy measurements are authored values, not measured costs or
latencies. One Gaussian seed does not calibrate false alarms or detection
power. No model performance, production traffic or business outcome was
evaluated by this diagnostic.

## Execution record — December 10, 2026: local MLflow lifecycle

Executed by Codex on Windows in a new isolated Python 3.11.14 environment:
MLflow 3.18.1, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1,
pandas 3.1.2 and cloudpickle 3.1.3. This focused environment contains the
example/test dependencies; it is not the full curriculum environment.

**Hypothesis:** a candidate chosen by validation can be logged independently
of registration; a fixed test gate controls whether a registered version is
created, and the loaded version preserves the fitted model's predictions.

**Configuration:** 2,000 synthetic rows, ten features (five informative, two
redundant), `flip_y=0.01`, `class_sep=1.0`, seed 42; stratified splits with
1,200/400/400 rows. Candidates: training-scaled Logistic Regression
(`C=1`, `max_iter=1000`) and Random Forest (100 trees, depth 6, `n_jobs=1`).
Remaining estimator parameters are logged in each run. No tuning sweep or
refitting on held-out observations was performed.

| Candidate | Validation ROC-AUC | Validation F1 | Selected-model test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.838825 | 0.789216 | Not evaluated |
| Random Forest | 0.965000 | 0.894349 | 0.974725 |

Commands, from the root using that environment's interpreter:

```sh
python 08-mlops-llmops/101-mlops-overview/example.py
python 08-mlops-llmops/101-mlops-overview/example.py --minimum-auc 1.0
```

The default-gate run completed at `2026-12-10T15:16:49Z`: minimum test
ROC-AUC 0.80 passed, version 1 was registered, `challenger` resolved to it,
and all two-class probabilities for five test rows matched the in-memory
model with `rtol=atol=1e-12`. The rejection control completed at
`2026-12-10T15:18:07Z`: the same selected candidate and test score failed the
1.0 threshold, and the report contained no registry version. These are two
separate fresh databases, not two versions in a shared registry. A completed
diagnostic returns normally even when eligibility is false; callers must
inspect the gate rather than treating process completion as model approval.

Both runs used dataset SHA-256
`662f3a7f052767d19c5b53f9ee2d67dbd89cecca9cc8eaf874c706c20e4b6c0a`.
Full reports, ordered split identities, package manifests, SQLite metadata and
model artifacts remain in separate dated ignored `outputs/` directories.
No generated artifact was selected for public versioning.

The training-versus-validation mean-shift baseline raised no alerts. Adding
1.5 training SD to validation feature 0 produced score 1.480764 for that
feature (baseline 0.019236), with only feature 0 alerted. Other features were
unchanged. This is distinct from the Gaussian-window experiment above.

**Interpretation candidate — author review required:** this fixture separates
validation ranking, test eligibility, registered artifact identity and a
statistical monitoring signal. The forest's advantage on this constructed
dataset is not evidence of a general model ranking.

**Limitations:** one synthetic seed, point estimates without uncertainty,
no incumbent comparison or business utility, no predictive evaluation of
the perturbed data and no deployed service. Each CLI run emitted two
cloudpickle trust warnings and two warnings about missing installed `pip`
metadata in the uv-created environment. Models were created and loaded
locally by this example. The generated Conda specification leaves `pip`
unversioned; neither that file nor declared dependency ranges are an exact
cross-platform environment lock. No claim of a clean full-curriculum install,
remote CI success or production readiness follows from these runs.

Local implementation validation on the same date ran
`python scripts/validate_repo.py tests --scope 08-mlops-llmops/101-mlops-overview`:
**33 passed, no skips, one SQLAlchemy `noload` deprecation warning** emitted
inside MLflow. The integration fixture used separate temporary acceptance and
rejection stores. These checks cover the stated implementation cases, not the
entire curriculum or interpretation approval.

A `uv pip install --dry-run -e ".[dev,mlops]"` resolution also succeeded for
108 packages. It would select Pillow 12.3.0 under the repository's `<13` bound
instead of the focused environment's Pillow 13.0.0. No packages were changed
by that dry run. This is dependency-resolution evidence, not an installation
or execution of the full repository dependency set.
