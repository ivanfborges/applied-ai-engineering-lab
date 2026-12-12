# Golden datasets, regression evidence and evaluator calibration

## Design the measurement before tuning the application

A golden case specifies a task, evidence snapshot, required and forbidden
claims, expected behavior, rubric, criticality and stable ID. Keep development
and held-out cases separate by source document or task family when variants
share evidence. Store the rubric, source snapshot, prompt, retrieval settings,
judge version and scorer version with each run. Repeatedly adjusting a prompt
against the held-out cases turns them into development data.

Mix representative requests with a diagnostic set of severe failures. A
micro-average gives each case equal weight. A macro-average gives each
category equal weight, regardless of its size. Use the operational traffic
mix when an estimate is meant to represent traffic. Publish the denominator
and report critical slices separately.

| Dimension | Evidence to collect |
|---|---|
| Correctness | Comparison against independently verified facts |
| Faithfulness | Support for each factual claim in the supplied context |
| Completeness | Coverage of required facts |
| Citation validity | Identifier membership and separately adjudicated claim support |
| Abstention | Behavior when the answer is unavailable or evidence conflicts |
| Output contract | Schema validation and deterministic invariants |

A response can accurately paraphrase an outdated source and still be wrong.
A citation can resolve to a real document while its attached claim is
contradicted. A response with one supported claim may omit every other required
fact. For zero factual claims, claim faithfulness is undefined. Evaluate the
abstention decision separately.

## Interpret the paired comparison

For case $i$, let $b_i,c_i\in\{0,1\}$ denote baseline and candidate passes.
The change in pass rate is $\widehat{\Delta}=\frac{1}{n}\sum_i(c_i-b_i)$.
Each fail-to-pass contributes $+1$ and each pass-to-fail contributes $-1$.
Keep both counts because equal net changes can conceal different regressions.
Report differences in percentage points.

In the case bootstrap, draw $n$ indices with replacement and apply the same
indices to both versions. Percentiles of the resampled differences form an
illustrative interval. With a predeclared tolerable loss $m$, a lower bound
above $-m$ supports non-inferiority under the sampling assumptions. An upper
bound below $-m$ supports a degradation larger than the margin. An interval
crossing the margin leaves that decision inconclusive. In a formal test, choose
the confidence level and sidedness in advance.

Wilson intervals address a single binomial proportion. They do not estimate a
paired difference. Both case-based methods depend on the sampling design.
When multiple questions share a document, consider source-level resampling.
A hand-picked case suite supports regression diagnostics. Its bootstrap interval
has no validated population coverage.

## Calibrate the automated evaluator

Use deterministic checks for properties with explicit rules. Judge open-ended
criteria against anchored rubrics with evidence and a validated response
schema. On a separate calibration set, sample by task and risk, blind reviewers
to system identity, collect independent decisions and adjudicate disagreements
against evidence. Track both the agreement before adjudication and the final
reference. Include cases the automated reviewer accepted to estimate missed
failures. Sampling only flagged cases biases that estimate.

Define failure as the positive class. Precision is the share of flagged
responses that failed reference review, recall is the share of reference
failures that were flagged, and specificity is the share of reference successes
that were accepted. Accuracy can be high on mostly passing cases even when
failure recall is low. Report Cohen's $\kappa=(p_o-p_e)/(1-p_e)$ with the class
marginals. If the denominator is zero, report an undefined statistic.

Test order effects by judging the same pair in both orders. Check verbosity
conditional on quality, blind self-preference probes to the generating model,
and repeat judgments on unchanged inputs to measure inconsistency. The
published studies report results under their own rubrics and datasets.
[G-Eval](https://aclanthology.org/2023.emnlp-main.153/)
[MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)

Pairwise preference counts a tie as half a win for each version. Both answers
can be below the absolute acceptance threshold even when one is preferred.
Use a weighted score for compensable criteria and independent gates for
minimums the release must satisfy.

## Review prompts

- When can a response pass citation validation and still fail evidence review?
- How would you build a calibration sample that measures false acceptance in a
  high-criticality slice?
- Which release decision can you justify when the overall estimate improves
  but the critical slice regresses and the paired interval crosses the margin?

## Synthetic release check · 2026-12-11

**Hypothesis.** An aggregate improvement can coexist with a blocking critical
regression and a simulated judge can miss one of those regressions.

**Configuration.** Windows, Python 3.11.14, NumPy 2.4.6, 12 hand-authored paired cases and
4,000 case-bootstrap draws with seed 42. The example uses an overall pass-rate
floor of 70% and requires all four critical abstention cases to pass.

**Observed.** Baseline passed 7/12. Candidate passed 9/12, with four repairs
and two regressions. Critical passes dropped from 4/4 to 2/4. The paired
percentile interval for the difference was −25.0 to +58.3 percentage points.
With failure positive, the judge had two true positives, one false negative,
one false positive and eight true negatives. The critical gate blocked release.

**Interpretation candidate for author review.** The aggregate improvement
leaves two specific abstention regressions to investigate. Calibration on this
fixture reveals a false acceptance and the critical-case gate captures the
regression. The constructed labels and twelve fixed cases provide no estimate
of production prevalence, judge quality or release risk.

**Suggested follow-up.** Group golden cases by source and compare case versus
source bootstrap intervals. Collect blinded judgments on an independently
sampled calibration set before selecting an evaluator operating point.
