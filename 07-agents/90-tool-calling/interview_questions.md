# Tool calling — interview questions

1. **Does the model execute a function?** It proposes a name and arguments. The
   application or SDK execution layer invokes the implementation after its
   policy checks. Automatic invocation changes the integration boundary, not
   the need to review permissions and side effects.
2. **Why validate a schema-constrained call again?** Provider constraints cover
   supported output structure. The application still checks business meaning,
   resource permissions and downstream response consistency. A valid ID can
   belong to a resource the user cannot access.
3. **Where should user identity come from?** Authenticated application context,
   with tool and resource permissions enforced outside model-generated fields.
   The demo's supplied allowlists illustrate that boundary without implementing
   authentication or tenant isolation.
4. **When is retry safe?** When the operation and downstream contract tolerate
   repetition, and the failure is eligible under a bounded policy. A read is
   simpler; an uncertain write requires idempotency or reconciliation. A timeout
   alone does not establish that a side effect did not occur.
5. **What does output validation add?** It rejects malformed results, unsupported
   values and wrong-resource responses. It does not establish factual truth or
   make free text safe to follow as instructions.
6. **How would you evaluate the system?** Separate selection, argument correctness,
   permitted-task completion, unnecessary calls and forbidden executions. Track
   total request counts, cost and latency with defined denominators. The local
   fixtures test execution contracts; they do not evaluate an LLM.
7. **Why preserve call IDs?** To bind a result to its proposal when several calls
   are pending. Correlation is different from duplicate suppression or a
   downstream idempotency key.
8. **When should tools run in parallel?** For independent operations with compatible
   policy, shared budgets and safe result handling. Dependencies and state changes
   require explicit ordering or concurrency control.
9. **Is a tool-using application an agent?** A fixed sequence can call tools without
   delegating repeated control decisions to a model. Tool calling is a capability;
   an agent loop adds state, action selection and termination policy.

Interview-ready explanation: tool calling connects language understanding to
external capabilities through structured proposals. I separate the proposal
from the execution authority, enforce input and resource contracts, use bounded
failure policies and return correlated observations. I evaluate task correctness
and policy compliance separately; valid JSON alone establishes neither.
