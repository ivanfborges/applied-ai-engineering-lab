# Interview questions — AI agent fundamentals

**What changes when an LLM application becomes agentic?**

The application allows a policy to select subsequent actions using task state
and tool observations. A model call or a function call alone does not prove this.
Explain which choices the model controls and which constraints software enforces.

**Can a chatbot be a workflow and an agent at the same time?**

Yes. Chat describes the interface. A fixed workflow can host a bounded agent
node, then require validation or approval before proceeding.

**Is this example's deterministic policy an LLM agent?**

No LLM is executed. It demonstrates the classical observation/action loop.
The finite policy can be encoded as a workflow, and the default traces match.
It provides no evidence that relocating branching logic creates more autonomy.

**What must be present, and what is optional?**

An observation/action mechanism, policy and environment establish the core agent
abstraction. A practical runtime needs explicit termination and execution limits.
An LLM, persistent memory, explicit planner, many tools and multiple agents are
optional. Storing memory does not update model weights.

**Where should authorization live?**

In the application and the tool's access controls. A model proposes actions;
schemas and permissions restrict execution. Retrieved content supplies evidence,
not authority to expand permissions. This fixture only demonstrates a local tool
allowlist and limits; it has no real authorization service.

**Why might the fixed workflow be sufficient here?**

The small environment has a known set of useful paths. The workflow already
stops after finding evidence and handles missing carrier records. Compare an
appropriate conditional baseline before claiming that an agent saves calls.

**Do multiple LLM calls establish multiple agents?**

No. Extraction, summarization and formatting calls may form a chain. A
multi-agent design assigns meaningful decision-making responsibilities and
coordinates them. Specialization, independent permissions or distributed work
can motivate it, but coordination overhead and shared errors need evaluation.

**Why inspect the trace as well as the final answer?**

Equal answers can have different costs, unsupported intermediate claims or
permission violations. Here, the naive chain can resolve an order and still
stop because its remaining sequence exceeds the budget. Report both resolution
and termination instead of calling every bounded stop a task failure.

**Does adding verification always improve reliability?**

No. It can enable recovery but also introduce errors and expense. The expression
$p^n$ assumes all required decisions are independent with identical reliability;
it cannot predict a real agent's success without those assumptions and data.

**How would you extend this into a real evaluation?**

Define task correctness separately from tool execution, retain held-out cases,
include insufficient evidence and failures, and measure trajectories, actual
cost and latency. Pin provider/model configuration and repeat stochastic runs.
This repository's synthetic fixture does not supply that evidence.
