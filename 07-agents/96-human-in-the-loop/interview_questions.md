# Human-in-the-loop: interview questions

**What is the difference between approval and authorization?**

Approval records a decision about a specific proposal. Authorization determines
whether the reviewer may make that decision and the service may execute it.
An approval from the wrong tenant or review tier is insufficient. The example
also refuses self-approval and rechecks the reviewer roster before execution.

**Why not route by model confidence alone?**

Failure probability and consequence differ. Expected loss combines both, while
hard policy requirements can mandate review regardless of a score. A language
model's confidence needs independent validation before use as a probability.

**When is review economically preferable?**

Under the model in [notes](notes.md#review-economics-and-residual-risk), prevented
expected harm $psL$ must exceed review and safe-rejection costs
$c_h+(1-p)fc_b$. Mandatory controls still apply, and capacity or delay can change
the feasible policy. Real values require outcome data, not this synthetic run.

**What should happen when a reviewer edits an action?**

Create a new proposal, revalidate it and obtain consent for its new binding.
Retain the original proposal and decision for audit. The implementation detects
a different candidate and invalidates an unused approval; it has no edit UI.

**How does escalation differ from approval?**

Escalation moves decision authority or requests specialist handling. It grants
no execution permission. Here the second tier is a senior reviewer; hard limits
remain binding and escalation does not extend the deadline.

**How would a workflow wait for days and survive a restart?**

Persist proposal, policy, state and decisions, then end the request. Resume with
an authenticated event against a versioned workflow. Enforce expiry and current
permissions. The supplied example remains in memory and does not demonstrate
restart recovery. [LangGraph's interrupts](references.md) are one orchestration
option; authentication and application policy still need explicit design.

**Does hashing the action prevent fraudulent approval?**

No. A digest can bind records to exact content, but anyone able to write trusted
records can compute a hash. Protect identities, authority records and storage.
An in-memory object is not a boundary against arbitrary code in its process.

**How do you handle a timeout after an external effect?**

Treat the result as potentially unknown. Reconcile using a stable operation ID
and downstream receipt or idempotency support. Avoid blindly executing again.
The mock ledger handles serial duplicate IDs locally; it does not establish
exactly-once distributed execution or crash recovery.

**Does adding review eliminate harm?**

No. Reviewers miss harmful actions, reject safe ones and can be influenced by
automation bias or poor evidence. Monitor residual harm, review accuracy,
latency, backlog and cost. Audit autonomous samples to avoid learning only from
the selected population that was escalated.

**What did the executed comparison show?**

All three validation seeds selected full review from the fixed grid. Held-out
review cost was lower than autonomous cost in those synthetic populations,
with residual harm and false rejections. It provided no selective workload
saving, and does not establish a recommendation for real reviewer operations.
The interpretation candidate remains pending author review.
