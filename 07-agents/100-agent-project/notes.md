# Controlled inventory lookup: design notes

## The useful boundary is between proposal and execution

A policy can identify a useful action without being trusted to authorize it.
Here the only initial proposal allowed is `lookup_live` with one exact SKU.
The controller validates that proposal independently and chooses the recovery
path after observing a failure. Cache selection is application logic, not a
second instruction from an external response. Additional response fields are
rejected; a tool cannot inject an alternative tool name through its data.

This is intentionally a small deterministic workflow. A real model could replace
the policy function, but that integration and its evaluations are not implemented.
An LLM is unnecessary when the request is already an unambiguous SKU and the
recovery policy is fixed. The example exposes runtime mechanics without mixing
them with language-understanding quality.

## State and termination

The request begins in validation, then authorization and primary execution.
Primary acceptance terminates as `success`. Eligible primary failure selects
the cache. Cache acceptance terminates as `degraded`; cache failure terminates
as `escalated`. Denial terminates as `rejected`. A call limit reached before
dispatch terminates as `budget_exhausted`.

The finite two-source sequence makes repeated-action detection unnecessary.
The configurable call budget is an additional bound: 0 prevents dispatch,
1 permits only the primary, and 2 permits both. Every attempted invocation
consumes budget even if it raises. There are no automatic retries, waits or
side-effecting tools. Changing this to payments or stock reservations would
require a different recovery design with effect reconciliation.

Each trace records a start and one terminal event on ordinary return. A tool
return is distinct from result acceptance; malformed payloads remain visible as
rejections. Unexpected programming or configuration errors emit `failed` and
are re-raised. They must not be converted into reassuring cache answers. The
in-memory event list and optional process logging are not a durable audit trail.

The visual phase adds actual monotonic root/child spans and records these states
directly on events. It replays those events for the architecture/FSM animations;
see [the instrumentation guide](VISUAL_LAB.md). This does not add distributed
tracing, enforced deadlines or real service latency.

## Acceptance is a business policy

For dispatch time source $d$, requested SKU $s$ and observation timestamp $t_o$,
the result gate includes

$$
s_{result}=s,\qquad q\in\mathbb{Z}_{\geq 0},\qquad
0\leq t_{evaluation}-t_o\leq A_{max}.
$$

Python booleans are rejected explicitly even though they behave as integers in
many operations. Missing inventory differs from observed zero inventory. Naive
datetimes are rejected so the age comparison refers to an unambiguous instant;
see the [Python datetime reference](https://docs.python.org/3.11/library/datetime.html#aware-and-naive-objects).
The fixture clock is fixed in UTC. In a real service the age would be evaluated
using its trusted clock after the read, with an explicit clock-skew policy.

The controller binds `source` to the selected adapter. It cannot prove that the
adapter's timestamp or quantity is truthful. A perfectly schema-valid snapshot
can be wrong or become obsolete before a purchase. This project measures
acceptance under a declared policy, not real inventory correctness.

## Conditional fallback reliability

Let $S_p$ mean primary acceptance, $E$ mean primary failure is eligible for
fallback, and $S_f$ mean fallback acceptance. Define

$$
p=P(S_p),\quad r=P(E\mid\neg S_p),\quad
q=P(S_f\mid E,\neg S_p).
$$

With sufficient budget and permission already included in eligibility,

$$
P(\text{accepted})=p+(1-p)rq.
$$

The familiar $p+(1-p)q$ assumes every primary failure is eligible ($r=1$).
It does not require independent sources when $q$ is genuinely conditional on
primary failure. Substituting unconditional cache success for $q$ can greatly
overstate recovery when sources share a database or stale upstream feed.
Permission denials are not eligible failures in this implementation.

For sequential execution and additional fallback latency $L_f$,

$$
E[L]=E[L_p]+P(\neg S_p,E)E[L_f\mid\neg S_p,E].
$$

This identity assumes the fallback time includes its remaining overhead and
does not describe tail latency. No latency distribution or probability parameters
are estimated by the five designed cases. Any cost-per-accepted-task calculation
must include failed attempts in its numerator and is undefined with zero accepted
tasks. The core does not collect cost; the separate visual simulator assigns
explicit synthetic unit costs to policy, validation, attempted calls and escalation.

## Why freshness can increase completion without proving quality

The threshold diagnostic holds tools, requests, quantities and timestamps fixed.
Only $A_{max}$ changes. Accepting a 900-second-old snapshot at 1,000 seconds is
exactly what the policy permits. It says nothing about whether that quantity
still matches stock. Business validation would need representative historical
queries and later reconciliation with authoritative state.

Do not treat the five cases as a random sample. An acceptance fraction over them
is fixture coverage, not an availability estimate. Test success establishes
specified invariants on inspected inputs, not production readiness or author
approval of interpretations. Review candidates and exact runs belong in
[experiments.md](experiments.md).

## Proposed extensions — not executed

- Evaluate a disjoint set of inventory changes and estimate accepted-answer
  correctness against independent snapshot truth.
- Implement a real read adapter with enforced deadlines, then measure latency
  separately from synthetic outcome tests.
- Compare a real model policy with the deterministic baseline on ambiguous
  requests while retaining the same execution gates.

These still require additional implementation or data. The shared-outage,
validation-ablation and synthetic changing-inventory experiments were subsequently
implemented and executed in the [separate visual phase](VISUAL_RESULTS.md).
They do not evaluate a disjoint real inventory dataset, provider or deployment.
