# Human judgment as an execution boundary

The state machine and execution record below describe the original process-local
analytical example. The separate [visual laboratory](VISUAL_LAB.md) adds finite
review queues and a SQLite prototype with transactional receipts, reconnect and
restoration. Those synthetic protocols have their own results; they do not turn
the RAM-only example into a durable service or establish real human behavior.

## Approval, authority and evidence

An agent can propose a well-formed action that remains impermissible. Separate
the proposal, hard authorization rules, risk routing, reviewer judgment and
execution. Human-on-the-loop supervision permits autonomous work with monitoring
and intervention; HITL requires a decision at designated checkpoints.
Human-in-command concerns the governance that defines those boundaries.
These arrangements can coexist within one application.

The consequential action is usually the useful approval unit. Reviewing every
retrieval step consumes capacity without necessarily inspecting what will
eventually be sent or changed. Reflection and multi-agent criticism can improve
a candidate, but do not confer independent human authority. Active learning
selects labels for training and need not gate execution.

A review package should identify the exact operation, affected resource,
arguments, evidence, consequences, alternatives, uncertainty and deadline.
Record observable decisions and reasons rather than private model reasoning.
Evidence and reasons need access control and retention rules. An identifier
alone, as used in this fixture, does not verify the content it names.

## The educational state machine

| Current condition | Permitted next step | Effect |
|---|---|---|
| Proposed, at most 10,000 cents | Await standard or senior review | None |
| Proposed, over 10,000 through 50,000 cents | Escalate to senior review | None |
| Proposed, over 50,000 cents | Block | None |
| Awaiting review | Approve, reject or escalate with a reason | None |
| Escalated | Senior approves or rejects | None |
| Approved and fresh | Revalidate and execute | One mock refund |
| Approved with material change | Invalidate | None |
| Pending or approved at/after deadline | Expire on the next operation | None |
| Completed | Return the cached receipt | None additional |

Every refund has mandatory review, including a one-cent refund. A senior
reviewer cannot override a hard block. Escalation can also be requested by a
standard reviewer when evidence is ambiguous. There are only two tiers; another
escalation from the highest tier is refused. No notification, assignment system,
evidence-request protocol or actual review queue is implemented.

The deadline covers the proposal and any approval; escalation never extends it.
Time is an injected nonnegative integer tick with monotone calls, making expiry
tests deterministic. There is no background timer: an untouched pending object
is marked expired only when a later decision or execution attempts to use it.
A production host must obtain time independently of an untrusted approval body.

The approval digest binds workflow ID, action (tenant, order, amount in integer
cents, resource version and evidence ID), complete policy and expiry. This is
integrity binding inside a trusted process, not a signature or credential.
The current reviewer roster is checked again before execution; removing or
changing the approving reviewer's authority invalidates unused consent.

The mock checks the live resource version and remaining refundable amount.
Those checks address a narrow time-of-check/time-of-use scenario under **serial
execution**. A real system needs an atomic conditional update or equivalent
concurrency mechanism; two separate reads do not provide that guarantee.

Immutable dataclasses prevent ordinary accidental edits, and audit snapshots
are tuples of immutable events. Python internals, roster, mock ledger and host
memory remain trusted and mutable by privileged code. There is no protection
against hostile code in the same process. Audit records omit the full payload;
reconstruction also requires a protected proposal/policy registry, not supplied
here. Free-text reasons are synthetic and are not automatically redacted.

## Pause, recovery and duplicate effects

Returning an awaiting state lets the caller stop work and later supply a
decision. This implementation preserves that state only in RAM. It does not
implement durable checkpointing, a workflow database or restart restoration.
Do not infer those capabilities from the presence of a workflow ID or JSON
printed on stdout.

For real resumable orchestration, persist the pending proposal and authority
record, end the request, then resume from an authenticated decision event.
Protect competing decisions with a version check or transaction. Place the
execution boundary after review. A stable operation ID and downstream
idempotency help reconcile retries and an unknown external outcome. A crash
between an external effect and recording its receipt needs explicit recovery;
an approval flag and an in-memory dictionary cannot make it exactly once.

The local mock stores a receipt by workflow ID. Same-ID/same-binding reuse
returns a receipt; same-ID/different-binding use is refused. Completed workflows
also cache their receipt. These checks prevent repeat effects in the same
trusted store, but do not deduplicate the same business action under a new
workflow ID and updated resource version. No cross-store or restart guarantee
is claimed. Unexpected programming errors propagate; only explicit gate
refusals are represented by `GateError`.

## Review economics and residual risk

Let $p$ be the probability an action is harmful, $L$ its loss if executed,
$s$ reviewer detection probability on harmful cases, $f$ false rejection
probability on safe cases, $c_h$ review cost and $c_b$ safe-rejection cost.
All costs must share a unit; these examples use arbitrary loss units.

$$
C_{\mathrm{auto}}=pL
$$

$$
C_{\mathrm{review}}=c_h+p(1-s)L+(1-p)fc_b
$$

Under this model, review has lower expected cost when

$$
psL > c_h+(1-p)fc_b.
$$

The model charges every reviewed case, charges impact only for a harmful action
that executes, and charges opportunity cost only for a safe action rejected.
Blocking harmful actions has no additional cost here. There is no partial
repair, delay penalty or benefit from safe execution. These are assumptions,
not measured properties of human reviewers. Even at high confidence, large
impact can justify review. Hard prohibitions take precedence over economics.

The simulation routes using estimated risk $\hat p_iL_i$, while outcomes use
latent $p_i$. At threshold $\tau$, review occurs when $\hat p_iL_i\geq\tau$.
Coverage is the fraction that bypasses review; it differs from the fraction
that eventually executes after review. If $g_i$ marks bypassing review and
$h_i$ is the harmfulness indicator, autonomous selective loss is

$$
\widehat R_{\mathrm{selective}}=
\frac{\sum_i g_i h_i L_i}{\sum_i g_i}.
$$

When the denominator is zero, the script reports JSON `null`, not zero loss.
Total harmful executions include missed harms after review as well as harms
among autonomous actions. Do not compare conditional selective loss across
policies without also reporting coverage and overall harm.

Threshold candidates are fixed before generation. Selection minimizes realized
validation cost; ties use the first candidate in the supplied order. The
selected threshold is then frozen for test evaluation. Test outcomes are
shared across all policies within a seed, reducing avoidable simulation noise.
Different seeds have different validation and test populations. This small
diagnostic reports no confidence interval or population-optimal threshold.

## Review capacity, human error and evaluation

If request arrivals average $\lambda$ per time unit, a fraction $q$ requires
review, and $m$ identical reviewers each process $\mu$ cases per time unit,
the offered utilization is

$$
\rho=\frac{\lambda q}{m\mu}.
$$

Under a stationary queue model, demand below service capacity is necessary
for stability. It does not ensure a latency SLA: bursts, heavy service-time
tails and specialist availability matter. The simulation has unlimited
instantaneous review capacity; it cannot estimate backlog or waiting time.
If reviewers are unavailable, pending work should remain pending or expire;
timeout is not consent.

Review quality can degrade with fatigue, misleading evidence and automation
bias. Model disagreement is an escalation signal, not an authority credential.
Evaluating only reviewed cases introduces selection bias. Sample autonomous
cases for outcome audits and separate reviewer detection, false rejection,
policy violations, end-to-end harmful executions, coverage, latency and cost.
Calibration must use observed outcomes for the actual deployment population;
the synthetic probabilities here do not establish calibration.

## Local execution record — 2026-12-03

**Hypothesis:** mandatory gates prevent the scripted unauthorized transitions;
selective review may trade review workload against residual harm and cost, but
an interior cost minimum is not guaranteed.

**Configuration:** Windows, Python 3.11.14, NumPy 2.4.6, pytest 9.2.0.
Executed `from_scratch.py` and `example.py` from the repository root with the
stable local interpreter. The workflow uses ticks 0–10 and the default policy.
Five independent stores start with 100,000 refundable cents and resource
version zero; reviewer identities and decisions are scripted.

| Workflow case | Observed final state | Mock effects |
|---|---|---:|
| Standard approval, then receipt replay | completed | 1 |
| Rejection, then execution attempt | rejected | 0 |
| Senior approval, then receipt replay | completed | 1 |
| Approval attempted at tick 10 | expired | 0 |
| Proposal over hard limit | blocked | 0 |

For each validation seed 42, 43 and 44, generate 10,000 validation actions and
10,000 independent test actions using seed + 1000. Latent $p$ is uniform on
$[0,0.30)$; impacts are equiprobable 100, 500 or 2000. Estimates add independent
normal noise with standard deviation 0.05 and clip to $[0,1]$. Harmful outcomes
are Bernoulli with probability $p$. Reviewer decisions use detection 0.90 and
false rejection 0.05, independently across cases conditional on harmfulness.
Review costs 10; falsely blocking a safe action costs 30. The candidate grid is
`(0, 10, 25, 50, 100, 200, 1000)` loss units, in that order.

**Observed:** each validation run selected threshold 0 (full review). Nine JSON
rows were emitted, three policies for each seed. The selected policy duplicates
full review, so the table combines their identical held-out results.

| Validation/test seed | Policy | Review rate | Harmful executions | Safe rejections | Cost/action |
|---|---|---:|---:|---:|---:|
| 42 / 1042 | autonomous | 0 | 1486 | 0 | 128.590 |
| 42 / 1042 | full = selected | 1 | 149 | 430 | 24.170 |
| 43 / 1043 | autonomous | 0 | 1482 | 0 | 126.110 |
| 43 / 1043 | full = selected | 1 | 163 | 428 | 24.014 |
| 44 / 1044 | autonomous | 0 | 1463 | 0 | 127.310 |
| 44 / 1044 | full = selected | 1 | 147 | 443 | 24.299 |

**Interpretation candidate — author review required:** with this noise, cost,
impact distribution and finite threshold grid, validation favored reviewing
every action. Selected review therefore provided no workload saving. Review
still left harmful executions and safe rejections. An optimal selective policy
cannot be assumed merely because HITL is described as risk-based routing.

**Limitations:** three synthetic seed pairs, fixed candidate grid, no uncertainty
interval, no queue limit, no real reviewer or external action, no operational
cost measurement. This does not establish that full review is generally best.
Workflow checks establish only the inspected serial mock behavior, not durable
authorization or real-world harm reduction. All interpretation remains pending
manual author review.

**Local verification:** the scoped repository runner passed 75 tests across two
isolated files (39 workflow, 36 review-policy), with no skips or warnings.
Repository syntax validation parsed 745 public Python files; internal-link
validation checked 2,919 links across 442 Markdown files. Both scripts also
executed successfully from a different working directory, producing five and
nine valid JSON rows respectively. Dependency checking through
`uv --no-cache --offline pip check --python <stable-interpreter>` found all
103 installed packages compatible; `python -m pip check` was unavailable because
that interpreter has no pip module. `git diff --check` passed; new topic sources
also passed a direct trailing-whitespace check. Git emitted line-ending
conversion notices for the three existing READMEs. These are local checks, not
a CI run, rendered GitHub math check, production validation or author review.

## Original extension proposals and the separate visual phase

- Vary estimation bias and noise while keeping paired outcomes fixed.
- Change reviewer detection and false rejection; add fatigue or shared errors.
- Add review capacity and deadline-aware queue simulation before choosing a policy.
- Build a durable transactional prototype and test crash/restart and concurrent decisions.

These were proposals at the end of the analytical execution recorded above.
The later, separately requested [visual laboratory](VISUAL_LAB.md) implements
estimation-bias comparisons, hypothetical reviewer-quality scenarios, finite
review capacity, SQLite reconnect/restoration and local transaction rollback
checks. Its configuration and results have a separate record in that guide.
Reviewer fatigue, shared reviewer errors, concurrent approval races and
process/power-loss crash recovery remain unexecuted extensions. The analytical
record above is preserved and makes no claim about the later implementation.
