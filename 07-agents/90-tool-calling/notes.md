# Tool calling: contracts, authority and failures

## From proposal to observation

The model receives descriptions of available capabilities and may propose a
function name and arguments. Application code owns execution. The result becomes
an observation for a later answer or tool request. Tool calling can appear in a
fixed workflow; repeated model-directed decisions are an additional orchestration
choice, discussed in [Day 89](../89-ai-agent-fundamentals/notes.md).

Structured output describes a response contract. A tool call proposes an action
with an execution consequence. Retrieval can implement a tool; RAG describes
how retrieved evidence informs generation. None of these terms implies that a
model has direct authority over external systems.

The minimal local contract is:

```json
{"call_id":"demo-1","name":"get_process_status","arguments":{"process_id":12345}}
```

`--schema` generates the argument contract from `ProcessArgs`, including a
required positive integer and `additionalProperties: false`. Strict validation
rejects a numeric string, float or Boolean instead of coercing it. A schema
constrains representation; it cannot establish user intent, freshness or truth.
The runtime also checks that the returned identifier equals the requested one.
That catches a structurally valid response for the wrong resource but cannot
prove that the API's status is factually correct.

Function descriptions should state scope and side effects clearly. Expose only
the capabilities appropriate to the current task. A larger ambiguous catalog
can make selection harder; no tool-selection accuracy is measured here.
Provider-specific modes may allow, require, force or disable calls. Their names
and schema subsets require provider documentation and integration tests.

## Application policy

A useful execution condition is

$$
E(t,a,u,s)=V_t(a)\land P(u,t,a)\land B(t,a,s),
$$

where $V$ checks arguments, $P$ checks permissions, and $B$ checks business
preconditions in state $s$. The example implements schema checks and trusted
tool/resource allowlists for a read. It does not implement a mutable business
state machine, identity verification or a policy service.

`AccessContext` is created by application code. Model arguments cannot set user
identity, permissions, HTTP method or destination. The registry resolves a name
to a known function without `eval`, dynamic import or arbitrary attribute lookup.
Redirect following is disabled. Downstream error bodies and validation inputs
are excluded from returned errors. A production system still needs authenticated
identity, tenant-aware backend enforcement, request limits and protected logs.

Tool results remain untrusted data. An allowlisted status field narrows this
example's output surface, but output validation alone does not prevent prompt
injection in arbitrary text results. Never promote retrieved instructions into
permissions or system policy. Sensitive writes additionally need policy checks,
appropriate human approval and a downstream idempotency/reconciliation contract.

## Failure policy in the executable example

| Condition | Local outcome | Further attempt? |
|---|---|---|
| Invalid envelope | `invalid_call`, no correlation ID | No HTTP request |
| Unknown registry name | `unknown_tool` | No HTTP request |
| Invalid arguments | `invalid_arguments` | No HTTP request |
| Tool or resource denied locally | `forbidden` | No HTTP request |
| HTTP 403 / 404 | `upstream_forbidden` / `not_found` | No |
| HTTP 429 | `rate_limited` | No; this demo does not schedule `Retry-After` |
| HTTP 502 / 503 / 504 | Retry, then `retry_exhausted` | Within budget |
| HTTPX timeout or network error | Retry, then `retry_exhausted` | Within budget |
| Other transport error | `transport_error` | No |
| Other non-200, including redirects | `http_error` | No |
| Malformed JSON, wrong schema or resource ID | `invalid_output` | No |

`max_attempts` includes the initial request and is restricted to integers 1–5.
Retries happen immediately because this is an offline fixture. A real service
needs delays, backoff with jitter, a total deadline and a policy specific to the
operation. For example, a timeout after a write may mean the operation succeeded
but its acknowledgment was lost. Blind retries can repeat side effects.
An idempotency key helps only when the downstream system enforces it for the
same logical operation. That behavior is neither implemented nor tested here.

The budget applies to one dispatch. A real loop also needs a task-level budget;
otherwise repeated proposals can evade a per-call limit. Correlation IDs identify
results, but this example neither deduplicates repeated IDs nor persists history.
Independent reads may run concurrently; dependent calls and writes require
coordination, policy evaluation and shared limits.

## Reliability: assumptions before arithmetic

Let $S$, $A$, $E$ and $R$ mean correct tool selection, correct arguments,
successful authorized execution and correct result interpretation. By the chain
rule,

$$
P(S,A,E,R)=P(S)P(A\mid S)P(E\mid S,A)P(R\mid S,A,E).
$$

This identity does not assume independence. Illustrative conditional rates
$0.98$, $0.95$, $0.99$ and $0.97$ give $0.8940393$, or approximately **89.40%**.
These are hypothetical inputs, not observed model performance. Correct rejection
of forbidden requests needs its own evaluation denominator rather than being
counted as failed permitted-task completion.

For independent attempts with a constant failure probability $p$, at most $n$
total attempts and stopping after success,

$$
P(\text{at least one success})=1-p^n,\qquad
\mathbb{E}[N]=\sum_{k=0}^{n-1}p^k.
$$

The second expression gives expected attempts, not latency. Real outages can
correlate failures and a changing load can invalidate constant $p$. The executed
study below uses a deterministic recovery schedule and does not estimate $p$ or
validate this probabilistic model.

## Executed synthetic study — 2026-12-02

**Hypothesis:** with a fixed recovery schedule, one extra permitted attempt can
recover a read only if recovery occurs within that larger budget. Rejected calls
should never reach the transport.

**Configuration:** Windows, stable Python 3.11.14, Pydantic 2.14.4, HTTPX 0.28.1,
pytest 9.2.0. Codex ran the default demo, `--schema` and `--experiment` from the
repository root. The experiment fixes process 12345, its `pending` response and
permission context, creates a fresh mock per row, and varies initial HTTP 503
failures from 0 through 3 with total attempt budgets 2 and 3. No random sampling,
sleep, model inference or network I/O occurs.

**Observed result:** the default demo succeeded on its second request, then
rejected the string argument, forbidden process and unknown tool with zero
attempts each. Its complete transport trace was `[12345, 12345]`.
The executed sweep printed these eight rows:

| Initial 503 failures | Budget 2: outcome / requests | Budget 3: outcome / requests |
|---:|---|---|
| 0 | success / 1 | success / 1 |
| 1 | success / 2 | success / 2 |
| 2 | retry_exhausted / 2 | success / 3 |
| 3 | retry_exhausted / 2 | retry_exhausted / 3 |

**Interpretation candidate — author review required:** the extra request changed
the outcome only for recovery after two initial failures. A larger budget also
spent another request without recovering the three-failure case. Validation and
permission rejection prevented all transport requests for the rejected demo calls.

**Limitation:** this is a constructed recovery schedule, not an availability
estimate, latency measurement or representative outage distribution. It measures
neither correct model selection nor end-to-end task completion. No advantage for
an agent or general production retry policy is established.

The focused isolated test command passed **54 cases**, with no skips or warnings
reported. Tests include injected timeout/network exceptions, terminal statuses,
wrong-resource results and a separate CLI/request-count oracle. Mock exception
injection verifies error paths, not real timeout enforcement. The command is
`python scripts/validate_repo.py tests --scope 07-agents/90-tool-calling`.
This is local software validation, not CI or author approval. Output stayed on
stdout; no generated run files or previews were selected for publication.

## Suggested extensions — not executed

- Compare strict and coercing validation on a labeled argument corpus, reporting
  accepted invalid values separately from rejected valid ones.
- Connect a provider adapter and score tool selection, semantic argument accuracy,
  unnecessary calls and task completion on authored cases. Keep permission
  violations separate from safe rejection outcomes.
- Add real local-server integration for timeout duration and redirect behavior;
  mock exception injection cannot establish network timing.
- Study a write with acknowledgment loss and downstream idempotency, including
  reconciliation of unknown operation state.

No model comparison, network-latency benchmark or production conclusion follows
from this implementation. **Author review required.**
