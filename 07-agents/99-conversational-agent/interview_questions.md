# Design questions grounded in the example

### Why is RAG insufficient for cancelling an order?

Retrieval explains policy. Cancellation needs the current order state, trusted
identity, consent, business eligibility, controlled execution and outcome
verification. A plausible policy answer cannot stand in for those checks.

### Where would an LLM fit in this implementation?

It could propose an intent and structured arguments, or draft an answer from
authorized evidence. It would replace the small grammar or extractive response,
while application and backend checks continue to govern permissions and effects.
That proposal still needs evaluation on ambiguity and unsafe action errors.

### Is parameterized SQL enough to expose a database to a model?

No. Placeholders protect bound values, while the application here fixes the
entire query structure and owner/tenant predicates. Generated queries need
additional restrictions on credentials, datasets, operators, query cost and
row access. The example does not implement natural-language-to-SQL.

### Why bind confirmation to an order version?

Consent to cancel a pending order should not silently authorize an operation
after the relevant state changes. The backend update matches the confirmed
version, owner and status. A changed row produces `state_changed`, requiring
fresh consideration rather than treating an old confirmation as unrestricted.

### Why can a timeout require reconciliation instead of retry?

The business operation may already have committed. The mock's receipt is
atomic with its state update, so a lookup can establish its local outcome.
Remote services require an explicit idempotency/status contract; absence of
a receipt on a lagging replica does not prove that execution never happened.

### What happens if the agent restarts after marking an attempt but before execution?

The stored attempt has no receipt. The controller conservatively treats this
as unresolved and routes it for investigation, sacrificing automatic progress.
The example has no general crash-recovery or distributed exactly-once guarantee.

### When is human support successfully integrated?

A persisted request and queue acceptance are intermediate states. An actual
integration must track ownership, delivery, assignment and resolution, provide
appropriate evidence, and prevent conflicting automated/operator actions.
The mock stops at queue acceptance and pauses new session mutations.

### What would you evaluate before deployment?

Use representative held-out conversations, permission matrices, stale consent,
duplicate requests, ambiguous backend outcomes and failed support delivery.
Verify business effects independently from messages. Measure resolution and
repeat contact separately from tool completion, latency, spending and routing.
The 19 authored scenarios and 84 local tests establish only their stated scope.

### Would you start with multiple agents or a cloud service per component?

Only if domain ownership, workload or integration constraints justify the
coordination cost. This study has one controller and small explicit methods.
Separating authority and responsibility does not require distributing execution.
The current code provides no measured benefit for a more complex deployment.
