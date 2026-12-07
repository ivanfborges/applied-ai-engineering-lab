# Agents and Agentic Workflows

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 7 spans global Days 89–100. **12 of 12 studies are implemented.**
Implementation and automated validation remain separate from author review of
interpretations. All roadmap topics in this module have an implementation;
this does not imply production validation or author approval of conclusions.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 89 | [What Is an AI Agent?](89-ai-agent-fundamentals/) | Standard-library chain/workflow/policy comparison on fictional order tools; separate [visual lab](89-ai-agent-fundamentals/VISUAL_LAB.md) with finite-MDP/Bayesian controls and synthetic worker messages; no LLM or autonomous collaboration benchmark; author interpretation review required |
| 90 | [Tool Calling](90-tool-calling/) | Strict Pydantic contracts, trusted permissions, bounded HTTPX MockTransport retries and response binding; separate [visual lab](90-tool-calling/VISUAL_LAB.md) with execution traces, retry/traffic models and idempotent mock state; no LLM or real network execution; author interpretation review required |
| 91 | [ReAct Pattern](91-react-pattern/) | Observation-dependent rule policy, bounded execution, fallback, abstention and evidence-checked completion; separate [visual lab](91-react-pattern/VISUAL_LAB.md) with matched controller/scenario runs, context/reliability models and constructed state trajectories; no LLM reasoning or causal benchmark; author interpretation review required |
| 92 | [Planning Agents](92-planning-agents/) | Sequential DAG executor with provenance-bound invalidation and JSON resume; separate [visual lab](92-planning-agents/VISUAL_LAB.md) adds event-clock scheduling, SQLite checkpoints and simulated effect deduplication; no real parallel-worker benchmark, LLM or distributed-effect guarantee; author interpretation review required |
| 93 | [Reflection and Self-Correction](93-reflection/) | Bounded revision with hard acceptance, cycle/stagnation controls and diagnostic best-candidate tracking; separate [visual lab](93-reflection/VISUAL_LAB.md) compares candidate trajectories, correction/regression, evaluator noise and proxy failures; no LLM quality or service benchmark; author interpretation review required |
| 94 | [Agent Memory](94-agent-memory/) | Scope/temporal filtering before TF-IDF, versioned profiles, abstention and user deletion; separate [visual lab](94-agent-memory/VISUAL_LAB.md) adds candidate consolidation, original-space retrieval, exact context packing and synthetic evaluation; process-local storage, no LLM benchmark; author interpretation review required |
| 95 | [Multi-Agent Systems](95-multi-agent-systems/) | Serial supervisor, approved-evidence handoffs, deterministic critic and bounded repair; separate [visual lab](95-multi-agent-systems/VISUAL_LAB.md) explores voting dependence, routing, DAG scheduling and assumed resource trade-offs; no LLM or autonomous multi-agent benchmark; author interpretation review required |
| 96 | [Human-in-the-Loop](96-human-in-the-loop/) | Action-bound approval, reviewer authority, expiry and mock receipts; separate [visual lab](96-human-in-the-loop/VISUAL_LAB.md) adds imperfect-review/queue models and local SQLite transactions with reconnect/restoration; no actual human review or distributed execution guarantee; author interpretation review required |
| 97 | [Agent Safety and Guardrails](97-agents-safety/) | Independent tool/task/role, tenant/ACL and disclosure checks, including a forced detector miss; separate [visual lab](97-agents-safety/VISUAL_LAB.md) models detector thresholds, authorization, privacy and constrained policy trade-offs; no LLM attack benchmark or production security guarantee; author interpretation review required |
| 98 | [Agent Observability](98-agent-observability/) | Standard-library tracer separates errors, direct costs and evaluated outcomes; separate [visual lab](98-agent-observability/VISUAL_LAB.md) adds virtual-time diagnostics and real local OpenTelemetry SDK spans with in-memory export and W3C carrier propagation; no deployed distributed service or LLM benchmark; author interpretation review required |
| 99 | [Enterprise Conversational Agent Architecture](99-conversational-agent/) | TF-IDF evidence, scoped SQLite reads, action/state-bound consent, atomic mock receipts and timeout reconciliation; separate [visual lab](99-conversational-agent/VISUAL_LAB.md) replays transaction traces and models routing, retrieval, queues and resource trade-offs; no LLM, remote API or production validation; author interpretation review required |
| 100 | [Practical Agent Project](100-agent-project/) | Standard-library inventory controller and a separate [interactive visual lab](100-agent-project/VISUAL_LAB.md): measured local spans, nine runtime scenarios, paired 10,000-task synthetic evaluation, validation/freshness/shared-outage and modeled cost/latency studies, Streamlit explorer and four inspected previews; 118 topic tests; no LLM, remote API or production validation; author interpretation review required |

Start with the distinction between interface and control flow. The
[technical notes](89-ai-agent-fundamentals/notes.md) explain why a deterministic
agent demonstration can reproduce a known workflow and why that does not
establish an autonomy or performance advantage. [Tool calling](90-tool-calling/)
then examines the boundary between generated proposals and application-controlled
execution. [ReAct](91-react-pattern/) makes the observation/action feedback loop
explicit and compares it with an eager fixed sequence. [Planning](92-planning-agents/)
adds explicit task dependencies, partial recovery and checkpointed state.
[Reflection](93-reflection/) adds actionable critique, targeted revision and
stopping while exposing incomplete acceptance criteria. [Memory](94-agent-memory/)
adds scoped recall, temporal corrections, selective context and forgetting.
[Multi-agent systems](95-multi-agent-systems/) adds role coordination and
evidence handoffs, with a separate model of dependent voting errors.
[Human-in-the-loop](96-human-in-the-loop/) adds explicit human decision points,
escalation and action-bound consent, alongside a separate review-cost model.
[Safety and guardrails](97-agents-safety/) adds independent authorization and
disclosure checks even when a scripted detector misses an unsafe proposal.
[Observability](98-agent-observability/) connects task outcomes to trace hierarchy,
tool errors, token usage, latency and cost without treating operational completion
as evaluated success. [Enterprise conversational architecture](99-conversational-agent/)
integrates retrieval, structured reads, controlled mutations, reconciliation,
fallback and support state in one bounded controller. The [practical project](100-agent-project/)
consolidates validation, logging and fallback in a smaller read-only inventory
controller, making freshness acceptance and safe termination directly inspectable.

The separate [Day 89 visual learning lab](89-ai-agent-fundamentals/VISUAL_LAB.md)
adds an offline interactive gallery, finite-MDP and Bayesian models, seeded
reliability/failure studies and synthetic worker messages. Full generated runs
remain local and ignored; author interpretation review is required.
