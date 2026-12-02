# ReAct: feedback, state and evidence

## What changes between iterations?

In the [original method](https://arxiv.org/abs/2210.03629), a language model
interleaves reasoning text and actions. Here a rule policy exposes the control
mechanics without making a model call. The policy reads observation history,
selects a typed action, and receives the executor's result on the next iteration.
This is an illustration of ReAct-style orchestration, not a full implementation
of the paper's prompting method.

Let $g$ denote the goal and $h_t$ the observed history before decision $t$:

$$
h_t=(g,a_0,o_0,\ldots,a_{t-1},o_{t-1}),\qquad
a_t=\pi(h_t),\qquad o_t=E(a_t),\qquad
h_{t+1}=h_t\mathbin{\Vert}(a_t,o_t).
$$

$\pi$ is the decision policy, $E$ is the tool executor/environment, and
$\Vert$ appends a recorded action and observation. A real model policy can be
stochastic; this implementation is deterministic. No weights are updated during
execution. Sequential interaction alone does not make ReAct an RL training
algorithm. A POMDP is a useful analogy when observations reveal only part of
the environment, but this example does not solve a POMDP or learn a belief state.

The goal in this example is fixed. Region and product arguments come from prior
observations; the policy cannot inspect source-availability flags. A failed
primary request therefore changes the next action through an error observation.
The short summaries explain the selected branch for a reader. They are neither
hidden reasoning nor evidence about internal model computations.

## Separate proposal, execution and completion

An `Action` names a tool and provides arguments. `SyntheticTools.execute` checks
the small domain contract before invocation. An `Observation` records one of
`ok`, `unavailable`, `tool_error`, `invalid_observation`, `invalid_arguments` or
`unknown_tool`. Only successful observations enter the evidence map. Failed
invocations are still traceable and charged against the action budget.

The primary policy falls back after `unavailable` or `tool_error` from inventory.
It abstains after malformed observations or rejected requests. Unexpected tool
exceptions become a redacted `tool_error`; their raw message is not put in the
public trace. Real systems need private operational diagnostics and exception
classification rather than silently treating all bugs as outages.

The executor validates exact fields and types, matches region/product arguments,
and restricts stockout days to the fictional 30-day period. This is a small,
explicit contract for a fixed fixture. It is not a generic schema validator,
authorization service or prompt-injection defense. Treat any future retrieved
text as data; it must not grant permissions or redefine execution limits.

The policy requests `Finish`; application code constructs the final answer from
the evidence and checks required fields and cross-tool identifiers. Requesting
completion without sufficient evidence returns `invalid_finish`. `abstained`
is a deliberate inability to finish, while `budget_exhausted` means the controller
stopped further actions. These states should not be conflated with success.

The final message reports a possible stockout contribution only when stockout
days are positive. It never identifies a causal effect. Demand, pricing,
promotions and other causes are absent from the synthetic snapshot. Even
perfectly accurate stockout data would not identify causality by itself.

## Precise limits

The parameter `max_tool_calls` bounds action slots, including rejected proposals.
`Result.tool_calls` counts only actual invocations. Each failed invocation uses
one slot. A repeated identical tool/argument request terminates immediately
before another invocation. This no-progress rule is conservative: legitimate
polling or transient retries could need identical arguments, so a real system
would use a task-specific retry/progress policy.

After the last slot, one final policy decision may consume the last observation
and request completion or abstention. It may not invoke another tool. Thus
budget 3 can finish the primary path and budget 4 can finish fallback. There
are at most $B$ dispatch attempts and $B+1$ policy decisions for budget $B$.
Zero is a valid budget; booleans, negative values and non-integers are rejected.

This is a synchronous in-process loop. The bound does not preempt a hung tool
or policy. External operations would need deadlines, cancellation, output-size
limits and resource controls. State is in memory, the policy receives copied
history, and trace records preserve the observed data. There is no persistence,
concurrent dispatch, checkpoint recovery or side-effecting action.

## Context and reliability arithmetic

These are analytical models, **not measurements from the executed diagnostic**.
If each of $N$ model calls resubmits an initial $I_0$ tokens plus $\Delta$ new
tokens per earlier iteration, total input volume is

$$
I_{\mathrm{total}}=\sum_{t=1}^{N}[I_0+(t-1)\Delta]
=NI_0+\frac{\Delta N(N-1)}{2}.
$$

With fixed positive $\Delta$, cumulative input volume is quadratic in $N$;
the size of each individual prompt grows linearly. Summarization changes the
state representation and can discard necessary evidence. Caching may change
charged cost without changing submitted context volume. This example counts
neither tokens nor cost.

For sequential calls, a latency model is

$$
L_{\mathrm{total}}\approx\sum_t L_{\mathrm{policy},t}
+\sum_t L_{\mathrm{tool},t}+L_{\mathrm{orchestration}}.
$$

A failed remote call can consume substantial time even when it returns no
evidence. Tool count is a useful trace statistic, not a latency measurement.

If $N$ critical actions are independently correct with the same probability
$p$, then $P(\text{all correct})=p^N$. Actual errors can be correlated, action
counts depend on observations, and recovery changes the event of interest.
This expression is not a general agent-success predictor or an empirical
finding of this study.

## Choosing the smallest useful controller

| Approach | Useful property | Main qualification |
|---|---|---|
| Single tool call | Small, inspectable operation | No iterative investigation on its own |
| Fixed eager sequence | Predictable stages | May request information already available |
| Workflow with conditional fallback | Predictable branches and recovery | Branches must be designed explicitly |
| LLM-driven ReAct | Model selects subsequent actions from observations | Requires separate evaluation of selection, interpretation and termination |
| Plan-and-execute | Explicit initial task decomposition | Plans can become stale; replanning may still be necessary |

The implementation's adaptive policy is a conditional workflow written as a
policy function. Calling it through a generic loop does not confer open-ended
autonomy. The executed eager baseline is intentionally limited; a guarded
workflow can match these branches. Feedback is valuable where evidence changes
what should happen next, but a model is justified only if evaluated benefits
outweigh added uncertainty, latency and maintenance.

Potential applications include multi-step retrieval, schema exploration and
document investigation. Keep access decisions, contractual calculations and
mandatory business rules in application code. See the prior
[tool calling study](../90-tool-calling/) for interface gates and
[Day 87](../../06-rag-semantic-search/87-rag-chain-vs-rag-agent/) for a retrieval
comparison with stronger fixed baselines.

## Review and further experiments

The separately authorized [visual lab](VISUAL_LAB.md) now maps actual controller
transitions into an interpretable 3D space and implements an explicit replanning
comparison. Its 18 controller/scenario runs and assumed resource accounting are
separate from the analytical 40-row diagnostic below. Context/reliability plots
illustrate mathematical models; they do not measure real token consumption,
reasoning quality or service latency.

The [dated executed diagnostic](README.md#executed-synthetic-diagnostic--2026-12-02)
records the actual 40-row run. Its interpretation requires author review.
The following remain **proposed, not executed**:

- Add a separate guarded-workflow implementation as an equivalence control.
- Introduce stale or contradictory inventory and require evidence reconciliation.
- Replace the policy with a pinned LLM and evaluate previously unseen tasks,
  argument selection, recovery, grounded completion and premature stopping.
- Measure real latency, token usage and cost under explicit deadlines and budgets.

Do not tune on these four authored cases and call them held-out evaluation.
Assess final outcomes and trajectories separately: a correctly shaped call is
not necessarily useful, a completed trace is not necessarily a correct answer,
and an abstention may be the appropriate outcome when evidence is unavailable.
