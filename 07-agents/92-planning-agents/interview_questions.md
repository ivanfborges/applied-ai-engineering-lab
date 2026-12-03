# Planning agents: interview questions

1. **What does plan-and-execute separate?** Task decomposition from tool execution.
   Scheduling, evaluation and limits remain explicit application responsibilities.
   A natural-language checklist alone is not an executable contract.

2. **Why use a DAG?** It captures prerequisites and enables topological validation,
   partial reuse and potentially parallel scheduling. Cycles are rejected within
   each plan; a bounded outer controller can still generate revised DAGs.

3. **Can every task complete while the goal fails?** Yes. The source tool here can
   return no evidence without raising an exception. The final evidence check
   returns false. Goal success needs its own acceptance criteria.

4. **Retry or replan?** Retry a classified transient error with a bounded allowance.
   Replan when the source or strategy must change. Repeating a successful empty
   retrieval is not necessarily useful recovery.

5. **When is a completed result reusable?** When its task specification, declared
   inputs, upstream provenance and versions remain valid. Reusing a task ID after
   changing its source can silently preserve an obsolete draft.

6. **Does a checkpoint guarantee exactly-once effects?** No. An external write can
   succeed before the result is persisted. Receiver-side idempotency, deduplication
   or transactions must close the relevant gap. This example uses pure tools.

7. **How does resume affect limits?** This ledger preserves calls, signature-specific
   attempts, permanent failures and recovery stage. Reloading does not grant a
   fresh retry allowance. A pre-invocation checkpoint can conservatively charge
   an operation whose outcome is unknown after interruption.

8. **What does $p^n$ assume?** All required tasks must succeed, task successes are
   independent and each has probability $p$. It does not cover correlated outages,
   incorrect plans, alternative branches or an imperfect goal evaluator.

9. **Are independent DAG branches always safe to run together?** No. Shared writes,
   receiver rate limits and resource contention may require extra coordination.
   This executor runs sequentially; it does not claim parallel speedups.

10. **What evidence would justify an LLM planner?** Compare unseen objectives with a
    capable conditional workflow under the same tools, permissions and budgets.
    Track goal success, invalid plans, duplicate effects, failed jobs, latency and
    cost per successful job. The authored diagnostic here cannot establish that.

11. **How would you run a job lasting hours?** Persist job/task state, return a job
    ID, schedule bounded workers and expose progress. Reconcile uncertain effects
    after failures. Add deadlines, cancellation, approval and observability where
    required. These are deployment design considerations, not implemented features.

12. **Does adding more agents solve planning?** No. Planning structure and worker
    count are independent choices. Introduce specialization only when its benefit
    exceeds communication, state consistency and coordination costs.

An interview-ready explanation: a planning agent decomposes an objective into
tasks and dependencies, executes them under application controls, evaluates the
goal and revises the remaining strategy when observations justify it. Reliable
execution requires bounded recovery and provenance-aware state reuse. An LLM may
propose the plan; deterministic validation, budgets and effect handling remain
engineering responsibilities.
