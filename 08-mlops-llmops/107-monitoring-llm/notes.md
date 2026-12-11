# Monitoring LLM applications

## Evidence and truth

An evidence-grounded answer is one whose factual claims are supported by the
context available to the application. Independent verification asks whether
those claims are correct for the time, scope and entity in the question. A
retrieved policy can support a now-obsolete entitlement. A correct entitlement
can also lack support in the retrieved passages. Store source versions and
effective dates so these two incidents can be investigated separately.
Autoregressive token probabilities describe the model's distribution over text.
Factual confidence requires its own validation.

This study assumes an upstream reviewer has identified claims and labeled each
one twice. Evidence judgments are **supported**, **contradicted** or
**insufficient**. Independent factual judgments are **correct**, **false** or
**unresolved**. Fabricated citations can be treated as separate false claims
when verified. A citation string alone is insufficient evidence of support.
Claim extraction and granularity also affect the denominator. FActScore is a
related example of breaking long-form text into atomic facts checked against a
knowledge source. [Min et al., FActScore](https://aclanthology.org/2023.emnlp-main.741/)

For each reviewed reply $i$ with $n_i>0$ claims, let $s_i$ be the supported
count. With $m$ such replies, the two groundedness summaries are

$$
G_{\mathrm{micro}}=\frac{\sum_i s_i}{\sum_i n_i},
\qquad
G_{\mathrm{macro}}=\frac{1}{m}\sum_i\frac{s_i}{n_i}.
$$

Micro weights each claim equally, and macro weights each reply equally.
Long replies can move micro further than macro. The contradiction and
insufficient-evidence rates use the same claim denominator as micro
groundedness. Claimless replies have no groundedness score. Evaluate an
abstention against task policy and track omissions or answer completeness
separately.

Let $f_i$ be the verified false claim count and $v_i$ the number of factually
resolved claims. Claim-level hallucination in the example is
$\sum_i f_i / \sum_i v_i$. A claim-bearing reply is a known positive as soon as
one false claim is verified. A known negative requires that every claim
be resolved as correct. The reply-level rate divides known positives by
all determinate replies. Both rates describe their evaluated populations.
The example reports three coverage measures to make the selection visible.

| Coverage | Denominator |
|---|---|
| Claim review | Delivered replies, including reviewed replies without claims |
| Factual claim resolution | All claims in the reviews |
| Reply-level factual determination | Reviewed replies containing at least one claim |

## Safety scores and evaluation coverage

At a fixed toxicity threshold $\tau$, score $p_i$ flags a delivered reply when
$p_i\geq\tau$. Report flag rate among scored replies and reference-positive rate
among labeled replies. Compute precision $TP/(TP+FP)$ and recall $TP/(TP+FN)$
only where both scores and reference labels are available. Empty denominators
are undefined. The threshold governs a trade-off between false positives and
missed violations that depends on the language, rubric and application.
Safety monitoring can separately count attempted violations, moderation action,
and harmful content delivered. A toxicity label covers a specific policy
category and leaves issues such as private-data disclosure to other checks.

A judge is itself a measurement system. Pin the judge, rubric and input
format, and check agreement with independently reviewed examples by task and
language. Pairwise LLM judges can exhibit position and verbosity biases.
When either the application or judge changes, rescore a frozen overlap set
to help attribute a metric shift. [Zheng et al., Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)

If an evaluator has sensitivity $Se$ and specificity $Sp$ for a binary
failure with true prevalence $p$, its expected flag rate is

$$
p_{\mathrm{flag}}=Se\,p+(1-Sp)(1-p).
$$

At hypothetical $p=0.02$, $Se=0.90$ and $Sp=0.95$, the expected flag rate
is $0.067$. False positives can dominate a rare-event measure even when
review volume grows. This arithmetic is an illustration of error propagation.

Track pending, failed, skipped and complete reviews by serving version and
cohort. Window by serving time and allow a fixed maturity lag before comparing
quality. If high-risk traffic is intentionally oversampled, report it as a
distinct cohort or use known, positive inclusion probabilities to estimate
population rates. When missingness depends on unknown outcomes, a complete-case
estimate can remain biased. A Wilson interval is useful for an independent,
representative binomial sample. It does not correct selective review,
evaluator errors or dependence between turns in one conversation.

## Timing and economics

End-to-end latency covers one incoming task through delivery or terminal
failure. The example takes P50, P95 and P99 from individual records using the
nearest rank $\lceil np\rceil$ for quantile fraction $p>0$. Keep failed and
timed-out tasks visible as outcomes alongside their observed elapsed times.
A timeout duration records elapsed time to failure. It cannot reveal how
long successful completion would have taken. For an SLO on completion
within a deadline, count terminal failures against the completion target.
Across instances, aggregate compatible histograms or observations before
estimating percentiles. Averaged instance P95s depend on traffic allocation
and have no pooled-percentile interpretation.

For a timed stream, $TTFT=t_{\mathrm{first}}-t_{\mathrm{start}}$ and
$TPOT=(t_{\mathrm{last}}-t_{\mathrm{first}})/(T_{\mathrm{delivered}}-1)$.
Use client-visible token timestamps when available. Chunk timestamps
measure chunk arrival, which may include several tokens. TPOT requires two
or more delivered tokens. Report sample counts and observation boundaries
for both stream metrics. Provider and application timings can have different
start and stop points. [OpenTelemetry GenAI metric conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)

With prices $P_{\mathrm{in}}$ and $P_{\mathrm{out}}$ in dollars per million
tokens, the fixture prices each task's billed tokens across all its
attempts as

$$
C_i = \frac{T_{i,\mathrm{in}}P_{\mathrm{in}}+
             T_{i,\mathrm{out}}P_{\mathrm{out}}}{10^6}.
$$

Use provider usage categories and the applicable versioned pricing in real
accounting. Cached input, reasoning tokens or modalities can have different
rates. Add retrieval, tools, evaluator, infrastructure and human review cost
if the metric is meant to describe total product cost. For the accepted-task
metric, divide $\sum_i C_i$ for all tasks by the number accepted under a
specified policy. The example returns an undefined value when no task is
accepted or acceptance coverage is incomplete. In real systems, deduplicate
billed attempts and count each logical task once.

## From signal to diagnosis

Use a trace or task ID to join serving telemetry, document versions and
asynchronous reviews. Keep IDs in logs or traces and bounded dimensions such
as task type, language and deployment version in aggregate metrics. Minimize
content capture and control access to samples that need human review.

| Signal | Follow-up evidence |
|---|---|
| Higher factual error with stable groundedness | Source validity, snapshot dates, citation checks and human review |
| Lower groundedness in one task class | Retrieval coverage, passage truncation, source IDs and prompt differences |
| Stable P50 and higher P95 | Retry and queue spans, output length, deadlines and client timing |
| Rising cost per accepted task | Token budget by component, attempt count, acceptance policy and outcome coverage |
| Quality shift after evaluator change | Matched responses rescored by both versions and independent adjudication |

Alert thresholds should specify cohort, time window, denominator and action.
For sampled quality monitors, predefine the required review coverage and
sample size. Check evaluator and traffic-mix changes before attributing an
alert to a release. The [agent observability study](../../07-agents/98-agent-observability/)
covers trace structure. The [classical monitoring study](../106-monitoring-ml/)
compares unlabeled distribution distances with delayed quality evidence.

An unrun follow-up is to compare random claim reviews with risk-stratified
reviews under the same annotation budget. Vary coverage and evaluator error
independently, and measure estimation error against the fixture's complete
audit. Repeat on independently generated cohorts if making comparisons
about estimator variability.
