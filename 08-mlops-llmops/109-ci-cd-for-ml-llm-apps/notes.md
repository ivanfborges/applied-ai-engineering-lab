# Release checks for ML and LLM applications

## What goes through the pipeline

Continuous integration checks changes before they merge. Continuous delivery
keeps a validated release ready for promotion, which may require human
approval. Continuous deployment promotes automatically when its policy is
satisfied. Continuous training can trigger a new model build when data or
performance changes. Treat its output as a candidate subject to validation.
[Google Cloud MLOps architecture](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

Build once and promote the same evaluated artifact. Record a release manifest
with the application build and dependency digests, model version, and the
versions of inputs that affect serving. For classical ML this includes feature
schemas and fitted preprocessing. For LLM applications it includes prompts,
retrieval index snapshots and their embedding model, tool schemas and runtime
policies. Bind evaluation reports to that manifest and to the baseline,
dataset, scorer and gate-policy versions that produced the decision.

| Check | Evidence it provides | Example |
|---|---|---|
| Unit test | An isolated rule behaves under controlled inputs | A response schema rejects a non-string answer |
| Integration test | Components exchange the expected data and handle failures | Retrieved text reaches generation and the expected citation is returned |
| Smoke test | A small representative path responds on the target runtime | Invoke the staging revision through its real endpoint and check the response contract |
| End-to-end test | A user workflow completes across its real boundaries | Upload a document, retrieve it and read the persisted result |
| Evaluation gate | A candidate satisfies a versioned behavior policy on specified cases | Check correctness, critical slices, abstention and regression against a stable baseline |
| Runtime monitoring | The deployed revision stays within operational limits on observed traffic | Compare errors, tail latency and cost per accepted task with the stable revision |

Use fast deterministic checks on changes and reserve broader evaluation and
sandbox integrations for release candidates or riskier changes. A retrieval
index refresh can change outputs with the model and application code held
fixed. Evaluate the pairing of embedding model and index, retrieval recall
and document access controls alongside end-task quality. For predictive ML,
include preprocessing parity, holdout quality and important slices. Repeated
tuning on release cases makes those cases part of development. Keep a separate
holdout or rotate reviewed cases. [Day 108 — LLM Evaluation](../108-llm-evaluation/)

## Gate design

For matched cases, use the same scorer and the same denominator for baseline
and candidate. With scores $s_i\in[0,1]$, define $Q=N^{-1}\sum_{i=1}^{N}s_i$
and $\Delta=Q_c-Q_b$. The fixture requires candidate quality $Q_c\geq0.90$,
point non-regression $\Delta\geq-0.02$, valid response schemas on every
evaluated case and zero failures on the two required abstentions. Correctness
requires both the normalized expected answer and exact citation ID. Malformed
responses count as failures and block the contract gate. To pass a critical
case, the response must contain the required abstention with no citation.

A floor catches absolute underperformance. A relative rule catches a drop
from a stronger baseline even when the candidate clears the floor. Keep
mandatory constraints conjunctive. A critical policy failure can veto a
release regardless of the average. Apply the same principle to required
operational limits such as p95 latency or cost, measured under a specified
load and accounting policy. Treat missing observations, skipped cases or
insufficient slice coverage as reasons to withhold a decision. Avoid retrying
stochastic evals until they happen to pass. [Google Cloud evaluation metrics](https://docs.cloud.google.com/gemini/platform/models/evaluation/define-metrics)

### Paired non-regression

Let $d_i=s_i^{(c)}-s_i^{(b)}$ be the difference for one case. Sample $N$
differences with replacement per draw and compute each draw's mean. Resampling
the differences preserves the pairing. The implementation sorts the $B$
means and takes the value at zero-based index $\lfloor(B-1)(1-c)\rfloor$ for
confidence level $c$. For a one-sided 95% lower bound this is near the 5th
percentile. The gate passes when the bound is at least $-\epsilon$ for a
predeclared margin $\epsilon$. An improving point estimate can still yield a
bound below the margin. [SciPy bootstrap reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

The function assumes the input rows already align by case. Align real reports
by stable case ID and enforce coverage before computing differences. Case-level
resampling assumes independent sampling units. Shared users, documents or
conversations may require cluster-level resampling. Small, fixed fixtures and
rare outcomes can produce degenerate or poorly calibrated percentile bounds.
For independent representative trials with a constant failure probability,
zero failures in $N$ cases gives the exact one-sided 95% upper bound
$1-0.05^{1/N}$, approximately $3/N$. A curated set of two abstentions provides
coverage of two scenarios. It provides very little statistical evidence about
the failure rate in deployment.

## From a CI step to promotion

In an existing job with Python and the repository configured, a `run` step can
invoke `example.py --candidate healthy` to exercise the local success path.
The regressed fixture exercises the failure path. In an actual delivery job,
test the built candidate identity and make promotion depend on successful
validation. Preserve the exit status through the CI step and require that
step's success for promotion. The bootstrap example reports a diagnostic
result. The release CLI uses the point-based policy described above.
[GitHub Actions job dependencies](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idneeds)

Deploy the validated artifact to staging and smoke-test the actual endpoint,
dependencies, credentials and startup path. In a canary, route a limited cohort
to the candidate and compare it with a contemporaneous stable cohort. Choose
the exposure and evaluation window in advance. Require sufficient observations
and mature quality labels before increasing traffic. Hold at the current step
if evidence is incomplete. Abort on a confirmed critical failure or violated
stop rule. Under constant request rate $R$, traffic fraction $f$, duration $t$
and candidate failure probability $p_c$, expected candidate failures are
$Rftp_c$. Excess failures relative to an equivalent stable cohort with rate
$p_b$ are $Rft(p_c-p_b)$. A smaller fraction reduces exposure per minute and
slows evidence collection. Correlated failures can still arrive in bursts.
[Google SRE Workbook on canarying](https://sre.google/workbook/canarying-releases/)

Blue-green deployment keeps two environments available for traffic switching.
Shadowing mirrors selected requests while leaving the stable response in use.
Shadow traffic still needs data minimization and isolation of side effects such
as writes and notifications. Rollback needs a known-compatible artifact set
and a tested recovery path for state. Keep schema changes compatible during
the rollback window and check the restored revision after shifting traffic.
Restoring traffic cannot reverse a completed email or database mutation.

## Local synthetic runs — 2026-12-12

Codex ran the three commands in the [README](README.md#run-the-study) on
Windows with CPython 3.11.14. The data consists of constructed policies and
binary outcomes. The scripts use the standard library and print JSON to
stdout. Thresholds are illustrative.

### Functional checks versus behavioral gates

- **Hypothesis** — Both candidates pass the two local integration checks and
  the in-process smoke check. Only the healthy candidate satisfies all gates.
- **Configuration** — One stable baseline and two candidates on the same 10
  answerable and two unanswerable cases. Quality floor 90%, regression margin
  2 percentage points, valid schemas and zero critical failures.

| Candidate | Functional checks | Stable → candidate correct | Change | Critical failures | Failed gates | Exit |
|---|---:|---:|---:|---:|---|---:|
| `healthy` | 3/3 | 11/12 → 12/12 | +8.33 pp | 0/2 | None | 0 |
| `regressed` | 3/3 | 11/12 → 8/12 | −25.00 pp | 1/2 | Minimum quality, point non-regression, zero critical failures | 1 |

- **Interpretation candidate, author review required** — The sampled
  integration and smoke paths preserved their contract. The golden set covered
  an additional abstention case where `regressed` asserted `30 days` with a
  citation. A syntactically valid reply can therefore fail the behavior policy.
- **Limitation** — The golden answers share the same source fixture as the
  knowledge base. The deliberately injected regressions demonstrate gate
  mechanics. This run provides no independent model-quality, production safety,
  latency, cost, network integration or deployment evidence.

### Paired uncertainty check

- **Hypothesis** — A positive point estimate can fail a one-sided lower-bound
  gate when some paired cases regress.
- **Configuration** — A separate set of 20 binary pairs with 17 joint passes,
  two improvements and one regression. Seed 42, 5,000 resamples, 95% one-sided
  percentile lower bound and 2 percentage points of tolerance.
- **Result** — 18/20 to 19/20, a +5 pp observed change and a −10 pp lower
  bound. The bound fell below −2 pp, so `passes` was `false`. A second run
  produced identical JSON.
- **Interpretation candidate, author review required** — With this policy,
  the positive observed change clears the point margin, while the bootstrap
  provides insufficient evidence of non-regression.
- **Limitation** — These paired outcomes were constructed to exercise the
  decision. The bound describes resampling this small fixture under the stated
  procedure. Its coverage on future deployment traffic was not assessed.

## Interview prompts and study extensions

- **What does rollback restore after a prompt and index change?** A compatible
  application, model, prompt, embedding and index set. Include schema and
  policy dependencies and verify the restored endpoint before full traffic.
- **Why pair candidate and baseline evaluations?** Pairing compares behavior
  on the same inputs and uses within-case differences. Match the resampling
  unit to the independent unit in the evaluation design.
- **How would you handle an inconclusive canary?** Hold promotion while
  evidence matures. Use the predeclared traffic limit and stop conditions.
  Investigate missing feedback and uneven traffic before interpreting averages.

The visual lab explores point-based quality boundaries and a fixed canary
schedule with delayed labels. A threshold sweep on the same behavioral cases
with the critical gate held fixed, and a controlled comparison of different
canary schedules under delayed labels, remain proposed.
[Visual lab](VISUAL_LAB.md)
