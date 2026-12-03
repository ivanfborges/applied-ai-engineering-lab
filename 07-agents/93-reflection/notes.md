# Reflection: feedback quality, regression and stopping

## Responsibilities and evidence

Self-evaluation estimates quality. Critique localizes defects. Revision proposes
changes. Verification checks a criterion. The controller decides whether to accept,
revise or stop. These responsibilities can be ordinary functions; they do not
require five models or a multi-agent framework. At inference time, context,
candidate and execution state can change while model parameters remain fixed.

Intrinsic feedback comes from reconsidering a candidate with the model's existing
knowledge. A separately prompted or different model can provide another judgment,
but agreement is not independent evidence: models may share errors. Tool output,
source retrieval and deterministic constraints can supply checkable observations.
Human review remains useful for requirements that cannot be adequately formalized.
No feedback mechanism is automatically a complete truth oracle.

[Self-Refine](https://arxiv.org/abs/2303.17651v2) describes iterative feedback and
refinement with the same LLM, without additional model training.
[Reflexion](https://arxiv.org/abs/2303.11366v4) maintains linguistic feedback in an
episodic memory buffer for subsequent trials instead of updating weights.
[CRITIC](https://arxiv.org/abs/2305.11738v4) incorporates tool interaction when
verifying and revising outputs. These are related mechanisms with different
sources of information and state. This topic implements a rule-based controller,
not a reproduction of any of those papers.

[Huang et al.](https://arxiv.org/abs/2310.01798v2) examine intrinsic self-correction
in reasoning and report difficulty improving without external feedback, including
degradation in some settings. That is a result for their tested tasks and models,
not a timeless impossibility statement about every model or refinement task.
The paper findings should not be substituted for a current application evaluation.

## A score is a proxy; acceptance is a contract

Let a quality proxy combine $m$ dimensions:

$$
Q(y)=\sum_{i=1}^{m}w_iq_i(y),\qquad w_i\geq 0,\quad\sum_iw_i=1.
$$

Good clarity can compensate for poor correctness in a weighted average. Mandatory
constraints therefore need a separate gate:

$$
\operatorname{Accept}(y)=\mathbf{1}[Q(y)\geq\tau]
\prod_{j=1}^{k}\mathbf{1}[g_j(y)=1].
$$

The example uses four equally weighted field checks; all four are also mandatory.
This deliberately redundant score makes partial progress visible while a failed
field still blocks acceptance. Extra metadata fields are allowed and unscored;
the fixture is not a complete invoice schema. Strict integer checks reject
booleans and floating-point amounts. Negative or missing candidate fields fail
their source checks. The source contract permits positive integer quantities,
nonnegative integer unit prices and three toy currencies; no taxes or rounding
rules are modeled.

The weak-gate control checks only quantity × price = total. A forged quantity and
a matching total pass that rule. Source fidelity requires checking extracted
values against evidence. Supplying those source values to the reviser is
**known-source assisted repair**. It is realistic only when equally useful evidence
is available to the application; hidden benchmark answers must not leak through
feedback in a purported autonomous correction evaluation.

## The controller's stopping policy

`run_controller` receives a JSON object, evaluator and reviser. Feedback includes
a finite score in $[0,1]$, defect identifiers and a boolean mandatory gate. A
threshold and the mandatory gate determine acceptance independently of whether
the textual defect list is empty. Callers own feedback consistency and adequacy.
The controller rejects invalid configuration and non-JSON candidates rather than
silently coercing types. Callback exceptions propagate; they do not become
acceptance or infrastructure retries.

The order after each evaluation is:

1. Record the current candidate, score, defects and mandatory gate.
2. Update the best score on any strict increase; ties keep the earlier candidate.
3. Accept if the configured criteria pass, including at revision zero or the cap.
4. Otherwise stop for a repeated candidate, then budget exhaustion, then stagnation.
5. If none applies, call the reviser with copies of the candidate and feedback.

For $R$ allowed revisions, there are at most $R+1$ evaluations. Initial generation
is outside the controller and is not counted. Each repeated candidate is evaluated
before cycle termination. This choice keeps accounting simple, at the cost of an
extra evaluator invocation when the repeated state is already known.

Exact fingerprints sort dictionary keys while preserving array order and JSON
value representations. Differently worded answers, type changes or added metadata
can evade exact cycle detection. It assumes stable evidence and a deterministic
evaluator: the same candidate with newly retrieved evidence might deserve another
attempt. A richer state signature would need evidence/version identifiers.

Patience counts consecutive revisions whose score fails to exceed the **previous
best** by more than `min_delta`. Initial evaluation does not count. The best
candidate still updates on smaller increases; progress tracking and diagnostics
serve different purposes. Many small gains can therefore trigger this conservative
stopping rule. A useful intermediate step can also regress before later repair;
patience may stop it too early. Domain-specific progress, strategy changes and
resource budgets should determine a real application's policy.

The returned best candidate is based on a proxy score, not eligibility. With
`accepted=False`, `accepted_candidate=None` prevents accidental success signaling.
Stopping records an unresolved attempt; an application must explicitly decide
whether to abstain, retrieve new evidence, switch policy or request human review.

## Correction and regression model

Assume a binary correctness state with constant probabilities:

- $p_t$: probability of correctness before the next forced revision;
- $a$: probability of fixing an incorrect state;
- $b$: probability of corrupting a correct state.

Conditioning on the two states gives

$$
p_{t+1}=(1-p_t)a+p_t(1-b)=a+(1-a-b)p_t.
$$

Hence

$$
\Delta p_t=a(1-p_t)-bp_t.
$$

Expected correctness improves only if correction gains exceed regression losses.
For $a+b>0$, the fixed point and finite-time solution are

$$
p^*=\frac{a}{a+b},\qquad
p_t=p^*+(1-a-b)^t(p_0-p^*).
$$

For $0<a+b<2$, the multiplier has magnitude less than one and the sequence
converges. A negative multiplier gives damped oscillation. If $a=b=0$, every
initial value stays fixed and the ratio is undefined. If $a=b=1$, the sequence
alternates between $p_0$ and $1-p_0$; only $p_0=0.5$ stays fixed. At $a+b=1$,
one step reaches the fixed point. The unit tests check fixed, oscillating and
closed-form cases.

These are assumptions, not estimated LLM transition rates. An accept-and-stop
controller changes the dynamics: accepted states become terminal, and a noisy
gate introduces false acceptance and false rejection. The two-state forced
revision model cannot describe those mechanisms without additional states and
conditional probabilities. Do not infer a production optimum from its fixed point.

## Resources and evaluation design

With $T$ completed revisions, a simple accounting identity is

$$
C_{\mathrm{total}}=C_G+\sum_{t=0}^{T}C_{E,t}
+\sum_{t=0}^{T-1}C_{R,t}.
$$

This separates initial generation, evaluations and revisions. Invocation counts
are measured in the diagnostic; prices and durations are not. A cap on counts
cannot stop one hanging callback. Real integrations need timeout/cancellation and
consumed-resource accounting, including failures and interrupted attempts.

Compare policies on paired tasks with comparable budgets and independent outcome
audits. Useful metrics include initially wrong → finally correct (correction),
initially correct → finally wrong (regression), and accepted but wrong outcomes.
Specify denominators: false acceptance among all tasks differs from the fraction
of accepted tasks that are wrong. Cost per success is undefined when there are
no successes; confidence scores are not calibrated probabilities by default.

Model-judge optimization can reward longer or more polished outputs without
improving factual accuracy. Keep the critic that drives revision distinct from
the held-out outcome evaluation. Report feedback access and whether the judge
knows reference answers. Repeated seeds or uncertainty intervals would matter
for stochastic comparisons; the present trajectories contain no randomness.

## Choosing a mechanism

| Situation | Candidate approach | Boundary |
|---|---|---|
| Transient service failure | Bounded infrastructure retry/backoff | Repeating a side effect requires idempotency |
| Localizable content defect with evidence | Targeted revision and revalidation | Recheck dependencies and preserved fields |
| Arithmetic or format repair with a known rule | Direct deterministic repair | An LLM call adds no needed capability here |
| Diverse answers, reliable ranking, weak corrective feedback | Best-of-N | Selection quality depends on the evaluator; compare total work |
| Environment observations determine the next action | ReAct-style control | Reflection can diagnose an earlier action within that loop |
| Dependencies or source strategy must change | Replanning | Output editing alone cannot supply missing evidence |
| Repeated attempts benefit from remembered lessons | Episodic reflection/memory | Persistence raises freshness and provenance questions |

For generated SQL, validation might combine parsing, schema checks and a bounded
read-only execution. For RAG, citation existence and claim support are separate
checks. For code, passing available tests leaves untested behavior uncertain.
The invoice example captures only structured rule feedback, not these full tasks.

## Proposed experiments

The [visual laboratory](VISUAL_LAB.md) now executes synthetic budget/utility,
evaluator-noise, proxy and seven-policy comparisons plus exact/Monte Carlo
probability checks, with its own dated configuration and records. These do not
replace the original analytical run or evaluate a real model.

Further extensions remain **proposed, not executed**:

- Sweep revision budgets and patience on more invoices with predefined defects;
  compare correction, regression and unresolved outcomes under a frozen gate.
- Extend the visual noise model to field-specific judge errors on varied invoices,
  preserving a separate source audit and frozen feedback access across policies.
- Compare direct repair, Best-of-N and reflection under equal measured token budgets
  on new tasks; the visual lab currently uses a shared invocation allowance and
  assumed per-call tokens. Avoid tuning a generator to make one policy win.
- Evaluate a pinned LLM on held-out tasks, recording model/version, prompts,
  evidence access, actual latency, token usage and prices at the time of the run.

All resulting interpretations would require author review. The executed scope
and date remain in the [topic README](README.md); future runs must use new records.
