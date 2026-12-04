# Enterprise orchestration: authority, uncertainty and ownership

## Choose a source by the question it can answer

A document explains a cancellation policy; an order service reports the
current shipping state; an operational API attempts cancellation. None can
substitute for the others. A retrieved policy cannot establish that a specific
customer owns an order, and a conversation summary cannot establish that a
previously attempted transaction failed.

The example uses a single orchestrator with explicit methods because this
workflow needs no agent framework or independent worker coordination. Its
`AccessContext` stands for identity established outside the conversation.
Messages cannot set that context. Anyone who can construct contexts or modify
the database in this local Python process is trusted; this is not authentication.

| State | Authority in this example | Production design question |
|---|---|---|
| Public policy evidence | Three versioned synthetic document IDs | Who can read a document, and when does its policy take effect? |
| Current order | Scoped SQLite row | Which service owns state and permissions? |
| Pending consent | Confirmation row with identity, session and version | How is approval presented, authenticated, expired and revoked? |
| Operation outcome | Receipt committed with the order update | Can an operation be reconciled after a lost response? |
| Handoff | Stored ticket reason, session references and unresolved operation ID | Who owns the case, delivery and eventual resolution? |
| Request analytics | Body-free process-local event list | Which outcomes have independent labels and complete denominators? |

The fixed SQL templates bind values using placeholders. This prevents values
from becoming SQL syntax; it does not make arbitrary model-generated SQL safe.
The [Python SQLite documentation](https://docs.python.org/3.11/library/sqlite3.html)
describes placeholders and connection transaction contexts. A future read service
would also need restricted credentials, authorized views and execution limits.

## Understand the state transitions

The controller only recognizes a small grammar. It deliberately abstains on
paraphrases, negation, multiple operations and contextual `yes` responses.
Fallback does not establish that an intent was correctly understood. In a
real conversational UI, semantic interpretation would propose structured
arguments for the same authorization and transaction boundaries.

An order cancellation moves through these states:

1. A scoped read finds a pending order.
2. The application stores a confirmation for that order's current version.
3. A matching user and session explicitly confirm its ID.
4. The mock API performs an owner/status/version-conditioned update and writes
   an operation receipt in the same transaction.
5. The controller reports the receipt outcome, or reconciles it after a timeout.

If ownership, eligibility or version changes between steps 2 and 4, the operation
returns `state_changed` and performs no cancellation. Two confirmations for the
same pending version cannot produce two version increments in sequential use.
Reusing the same confirmation reads the existing receipt rather than calling
the API again. The operation key is the confirmation ID, not a hash of the text.

The `attempted` marker is committed before invoking the mock API. If the process
stops between those writes, recovery conservatively treats a missing receipt
as unknown and requires investigation; it does not automatically repeat the
mutation. This favors avoiding an uncontrolled replay over automatic progress.
The clean-reopen test verifies stored receipts, not arbitrary crash recovery.

Confirmation IDs are predictable, lack expiry and do not authenticate consent.
The synthetic channel assumes the user's confirmation is delivered by trusted
application logic. A deployed system needs authenticated, action-specific
consent, appropriate freshness/revocation controls and resistance to message
replay or cross-channel confusion. A local command is not evidence of human review.

## Why the timeout distinction matters

A timeout is a transport observation. It cannot by itself distinguish a request
that never reached a backend from one whose response was lost after execution.

The fixture injects failure before the synchronous transaction or after its
commit. Because the mock writes the receipt atomically with the business update,
a successful receipt lookup with no row proves no committed mock mutation.
Only within that model is the one additional attempt justified. In a remote
system, a negative lookup may reflect eventual consistency or an operation still
running. Stable idempotency keys, authoritative status and backend-specific
retry semantics are needed before retrying.

If receipt lookup fails after a timeout, the controller stores an
`outcome_unknown` handoff with the operation ID. Repeated confirmations only
reconcile that operation. They do not consume a fresh two-attempt budget.
When receipt lookup recovers, an existing receipt can be reported even while
the support case remains open. The controller does not infer case resolution
from that reconciliation.

The SQLite transaction makes cancellation and receipt insertion commit or roll
back together. The code does not implement a distributed transaction, outbox
protocol, replica consistency or concurrent request ownership. Business and
workflow data share a connection for inspectability, which would couple their
failure domains in an actual service. A workflow-store outage cannot be handled
by claiming a ticket was persisted to that same unavailable store.

## Retrieval is evidence selection

The code fits `TfidfVectorizer(stop_words="english")` on three documents and
compares each allowed policy query with their vectors. For nonzero vectors,

$$
\operatorname{sim}(q,d)=\frac{q^\top d}{\|q\|_2\|d\|_2}.
$$

It requires a positive score at least equal to the configured threshold, then
returns the selected document verbatim with its ID. This is an extractive
retrieval demonstration of a RAG component, without answer generation.
[scikit-learn documents the normalization and cosine calculation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
The strict grammar already narrows the domain, so this is a very easy retrieval
fixture. A passing result says little about realistic corpus search.

Similarity does not measure factual support, policy freshness, calibrated
correctness or permission to execute a transaction. Tenant filtering would have
to precede retrieval if these documents were private; all three here are shared
fictional policies. A generated answer would additionally need citation and
claim-support checks. Retrieved text must never grant permissions to tools.

## A separate expected-loss exercise

`from_scratch.py` assumes a calibrated probability $p$ of correct automated
resolution, zero loss for correct automation, loss $C_w>0$ for an incorrect
result and constant human escalation cost $C_h\geq0$:

$$
L_{\mathrm{auto}}=(1-p)C_w,\qquad L_{\mathrm{human}}=C_h.
$$

Automation minimizes this toy loss when

$$
p\geq 1-\frac{C_h}{C_w}.
$$

For $C_w=10$ and $C_h=1$, the threshold is $0.9$. Equality selects automation.
Decimal arithmetic preserves the intended decimal boundary in this exercise.
Authorization denial and mandatory human review are hard constraints applied
before choosing between the allowed actions. Validated probabilities cannot
override those constraints.

If $C_h=0$, only $p=1$ automates under the tie convention. If $C_h\geq C_w$,
every valid probability passes the economic threshold, unless a hard constraint
forbids automation. These endpoints expose the model's assumptions: it ignores
human errors, waiting, changing impact, capacity, heterogeneous cases and
uncertain calibration. Inputs are hypothetical; the policy is not connected to
the retriever or transaction controller.

## Support and analytics require explicit denominators

One handoff is stored per tenant/user/session. It contains a fixed reason code
and, when relevant, an unresolved operation reference. No raw transcript is
copied. A failed simulated support integration leaves `pending_delivery`; a
successful later `deliver_pending()` changes it to `queued`. Neither status
means a human accepted responsibility or resolved the customer's problem.

New session mutations pause once a handoff exists. Receipt reconciliation
remains read-only. There is no operator API or automatic resumption; releasing
a case would require a separately designed ownership transition. Deduplication
assumes one case per session; it is not suitable for indefinite multi-issue sessions.

Request outcomes live in a process-local event list containing only route and
outcome codes. Identity and operation references exist in workflow tables,
which would still require access, retention and deletion controls in a service.
Omitting bodies from this fixture is not a general PII redaction mechanism.
Events are not persisted across reopen and have no distributed trace hierarchy.
Only returned `handle` results create events; invalid inputs and uncaught database
errors are not counted by this small collector.

The example counts requests, API attempts and distinct tickets separately.
Repeated `Confirm 1` requests can yield the same receipt without new API work;
repeated support requests can refer to the same ticket. Neither delivered
responses nor `queued` outcomes establish business resolution. A future cost per
resolved case must count spending on failed and abandoned cases too:

$$
C_{\mathrm{resolved}}=\frac{C_{\mathrm{all\ attempts}}}{N_{\mathrm{verified\ resolved}}}.
$$

The denominator must be positive and cover the same measurement population
and period. It is undefined when no resolution is independently verified.
The original analytical fixture reports no cost, latency, satisfaction or
resolution rate. The separate [visual laboratory](VISUAL_LAB.md) adds explicitly
scripted costs, virtual timing and synthetic resolution models. Those quantities
are not observations of a deployed support service; its dated evidence belongs
to [VISUAL_RESULTS.md](VISUAL_RESULTS.md).

## Proposed follow-up work — not executed

Evaluate an intent classifier on held-out conversations containing negation,
paraphrases and mixed informational/transactional intent. Split by conversation
and customer, not individual turns, and penalize unsafe action proposals
separately from harmless routing errors.

Evaluate retrieval thresholds on independently labeled answerable and
unanswerable queries over a larger corpus. Report evidence correctness and
coverage with explicit denominators. Do not treat this fixture's exact grammar
or labels as an independent retrieval benchmark.

Test multiple workers, delayed/ambiguous backend status and interruption at each
workflow boundary with an actual integration contract. Add operator ownership,
confirmation expiry and case resolution before claiming end-to-end support.
These changes require new implementations and evidence; the current tests do
not cover them. No cloud deployment or live LLM evaluation was performed.
