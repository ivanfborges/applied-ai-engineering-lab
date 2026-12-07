# Interview questions

1. **How does a router differ from a supervisor?**
   A router selects a specialist. A supervisor also tracks dependencies,
   accepted state, retries, aggregation and completion. In this example a
   calculation requires research evidence before the calculation worker runs.

2. **Do several roles using one model constitute independent expertise?**
   They may have distinct context, tools and policies, but independence must
   be evaluated. The same model and evidence can produce correlated mistakes.
   Roles alone do not demonstrate autonomy or a quality advantage.

3. **Why keep arithmetic deterministic?**
   An explicit policy and amount already specify the computation. Integer
   arithmetic with a documented rounding rule is inspectable and testable.
   An agent may retrieve or interpret a rule, but debate is unnecessary to
   multiply its validated numeric inputs.

4. **How can a critic make a system worse?**
   False acceptance permits wrong results; false rejection consumes budget
   or suppresses correct answers. Evaluate both rates, coverage and complete
   task success. Agreement with the generator is not independent evidence.
   This example's critic has a complete toy oracle and does not measure
   realistic judge reliability.

5. **When does majority voting improve accuracy?**
   For independent, identical binary correctness with $p>0.5$, an odd majority
   can improve correctness. Below chance it can worsen it; fully shared
   outcomes give no gain. Free-form answers also require an aggregation rule.
   Pairwise correlation alone does not determine a majority tail.

6. **What prevents runaway collaboration?**
   The example limits global worker invocations and per-role attempts and
   stops repeated rejected candidates. Real systems also need cancellation,
   deadlines, token/cost limits and external-effect controls. An invocation
   counter cannot interrupt one worker that never returns.

7. **How should parallel workers share state?**
   Prefer isolated, versioned results with an application-owned merge policy.
   Validate task and evidence bindings and detect stale/conflicting updates.
   Shared mutable conversation history is not a concurrency protocol.
   The analytical supervisor runs serially. The separate [visual lab](VISUAL_LAB.md)
   models dependency scheduling and worker concurrency on a virtual clock; it
   does not execute a real distributed or parallel LLM-worker service.

8. **How would you evaluate whether specialization helps?**
   Compare a deterministic workflow and a single-agent baseline on held-out
   tasks under comparable evidence and compute budgets. Include failed and
   escalated runs, routing correctness, critic errors, latency and cost per
   successful task. More calls alone can explain a quality difference.

9. **When would you avoid multiple agents?**
   When a direct function, fixed workflow or one tool-using agent meets the
   measured requirements. Add roles for an observed need such as independent
   subtasks, restricted tools or genuinely useful verification, then evaluate
   whether the benefit justifies coordination overhead.

10. **What does the example's failure status guarantee?**
    It guarantees no final output for the inspected failure paths and retains
    an immutable diagnostic history. It does not notify a person, persist a
    checkpoint, roll back an external operation or prove production isolation.

## One-minute explanation

A multi-agent system coordinates specialized decision-makers through explicit
communication and state. A supervisor may delegate research and calculation,
while a critic checks proposed results before completion. Benefits can include
narrower context and parallel independent work, but additional roles also add
messages, retries and failure paths. I would start with a simple baseline,
use structured evidence contracts and bounded execution, and measure complete
task success under comparable compute budgets. Several agreeing agents are
useful only if their information and error structure justify the extra work.
