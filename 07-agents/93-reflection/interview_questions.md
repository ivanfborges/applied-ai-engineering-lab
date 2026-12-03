# Reflection and self-correction: interview questions

**What makes reflection different from retry?**

A retry repeats an attempt. Reflection evaluates an earlier output or action and
uses a critique to guide what changes next. In the example, guided repair uses
field-specific defects; the blind policy ignores them and repeats the same state.

**Why can another revision reduce correctness?**

It may fix a wrong output or corrupt a correct one. In the simplified model,
the expected change is $a(1-p)-bp$. A high initial correctness probability can
leave little correction opportunity while regression remains possible. The
probabilities must be estimated for the actual task; they are assumed here.

**How do you prevent an unproductive loop?**

Make acceptance and revision budgets application-owned. Track repeated candidate
states and lack of progress. In this implementation acceptance comes first, then
cycles, the cap and stagnation. Stop with an explicit unresolved status rather
than labeling the best rejected candidate as successful. Count limits alone
cannot bound elapsed time or cancel a hanging model request.

**Why keep both best and accepted candidates?**

The best score is useful for diagnostics but may violate a mandatory requirement.
The controller returns a separate accepted candidate only when its gate passes.
Even that gate is only as complete as its checks: the arithmetic-only control
accepts a wrong source quantity with a self-consistent total.

**Can two different models provide independent verification?**

They can offer different judgments, but their errors may be correlated. A useful
evaluation checks accepted answers against independent task evidence and held-out
outcomes. Agreement and uncalibrated confidence are not correctness guarantees.

**How would you compare reflection and Best-of-N?**

Use the same task set, initial information and comparable resource budgets.
Best-of-N explores separate candidates and relies on ranking; reflection relies
on actionable sequential feedback. Measure audited task success, correction,
regression, false acceptance, latency and cost per success. None of those real
LLM comparisons was performed in this study.

**Is Reflexion equivalent to fine-tuning?**

The cited Reflexion mechanism stores verbal feedback in episodic memory to inform
later attempts. It does not update model weights. Fine-tuning changes parameters;
inference-time reflection can change context and state while parameters stay fixed.
See the primary papers in [the notes](notes.md).

**Where can evaluation leakage enter a correction loop?**

A critic can reveal reference answers that would be unavailable during ordinary
execution. That measures privileged-answer-assisted repair. Here the synthetic
source is intentionally available to both gate and guided repair; the result
does not establish autonomous error discovery or extraction ability.

**When would ordinary software repair be preferable?**

When a known rule determines the correction, apply it directly and revalidate.
The invoice total is such a case. Reflection is more relevant when selecting the
repair requires judgment and the feedback supplies evidence the reviser can use.

**How does reflection interact with external effects?**

Revise proposed actions before execution and enforce authorization at dispatch.
If execution must be retried, use the service's idempotency/transaction contract.
Copying Python candidate objects prevents local mutation leaks but provides no
guarantee about writes, messages or payments outside the process.
