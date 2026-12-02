# Agents and Agentic Workflows

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 7 spans global Days 89–100. **2 of 12 studies are implemented.**
Implementation and automated validation remain separate from author review of
interpretations. Days 91–100 are planned in the roadmap.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 89 | [What Is an AI Agent?](89-ai-agent-fundamentals/) | Standard-library chain/workflow/policy comparison on fictional order tools; shared limits, evidence traces and tests; no LLM or multi-agent execution; author interpretation review required |
| 90 | [Tool Calling](90-tool-calling/) | Strict contracts and scoped dispatch; eight analytical retry-budget rows plus a separate [12-group offline visual lab](90-tool-calling/VISUAL_LAB.md) with actual traces, seeded retry/traffic/routing simulations, idempotent mock state and sampled policy trade-offs; 97 topic tests; no LLM or real network execution; author interpretation review required |

Start with the distinction between interface and control flow. The
[technical notes](89-ai-agent-fundamentals/notes.md) explain why a deterministic
agent demonstration can reproduce a known workflow and why that does not
establish an autonomy or performance advantage. [Tool calling](90-tool-calling/)
then examines the boundary between generated proposals and application-controlled
execution. Future studies introduce ReAct, planning, memory, coordination,
approval, safety and observability.

The separate [Day 89 visual learning lab](89-ai-agent-fundamentals/VISUAL_LAB.md)
adds an offline interactive gallery, finite-MDP and Bayesian models, seeded
reliability/failure studies and synthetic worker messages. Full generated runs
remain local and ignored; author interpretation review is required.
