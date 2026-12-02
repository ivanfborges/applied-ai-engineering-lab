# ReAct interview questions

**What makes a loop ReAct-like rather than merely a series of tool calls?**

Observations affect later decisions, including which information to request
and when to stop. The original ReAct method interleaves model-generated
reasoning and actions. Here a handwritten policy demonstrates the feedback
mechanism without evaluating model reasoning.

**How does function calling relate to ReAct?**

It supplies the action interface. The application still validates and executes
the request, updates state and decides whether another model turn is permitted.
One function call alone does not establish adaptive control.

**Does changing behavior after an observation require reinforcement learning?**

No. A frozen model can condition its next decision on new context. Policy
training and state-dependent inference are different operations.

**What stops this implementation, and what does its budget omit?**

An evidence-checked finish, abstention, repeated action or exhausted action
budget. It allows a final decision after the last call. It has no wall-clock,
token or monetary budget and cannot interrupt a hung function.

**What does the original analytical comparison establish?**

At sufficient budget, primary success takes three calls with the adaptive
policy and four with the eager baseline. Fallback needs four for both. This
shows the designed branch behavior. A workflow with conditional fallback can
match it; there is no established general ReAct performance advantage.
The separate [visual experiment](VISUAL_LAB.md#architecture-methodology-and-metrics)
uses a fixed three-stage workflow without backup, and an explicit replanning
controller. Keep these configurations separate when interpreting results.

**What does the Plan-and-Execute comparison add?**

Its initial plan contains sales, products and primary inventory. A primary
outage appends one backup step, and the update is recorded in state. It matches
the ReAct-style policy on these six authored cases. Planning is deterministic
bookkeeping here; the resource model does not measure an LLM planner's overhead.

**Why is evidence validation insufficient to establish truth?**

Schema and identifier checks detect malformed or mismatched observations.
They cannot establish that a source is current, honest or causally informative.
The sample completion gate does not prove factual entailment.

**Would 12 stockout days explain the revenue decline?**

They motivate a hypothesis. A causal explanation needs an identification
strategy and information about other revenue drivers. The sample answer keeps
that distinction explicit, and zero stockout days do not support this hypothesis.

**What would change before using a real model and remote tools?**

Use structured requests with explicit permissions, validated responses,
deadlines, bounded retries, provenance and completion evaluation. Add held-out
tasks and compare against a guarded workflow. Consequential actions may require
approval and idempotency. None of those operational properties is established
by this local demonstration.

**Do auditors need private chain-of-thought text?**

Action requests, observations, permissions, stopping reasons and final evidence
can be audited directly. Concise decision summaries can support debugging;
they should not be presented as faithful access to a model's internal computation.
