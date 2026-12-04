# Agents and Agentic Workflows

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 7 spans global Days 89–100. **12 of 12 studies are implemented.**
Implementation and automated validation remain separate from author review of
interpretations. All roadmap topics in this module have an implementation;
this does not imply production validation or author approval of conclusions.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 89 | [What Is an AI Agent?](89-ai-agent-fundamentals/) | Standard-library chain/workflow/policy comparison on fictional order tools; shared limits, evidence traces and tests; no LLM or multi-agent execution; author interpretation review required |
| 90 | [Tool Calling](90-tool-calling/) | Strict contracts and scoped dispatch; eight analytical retry-budget rows plus a separate [12-group offline visual lab](90-tool-calling/VISUAL_LAB.md) with actual traces, seeded retry/traffic/routing simulations, idempotent mock state and sampled policy trade-offs; 97 topic tests; no LLM or real network execution; author interpretation review required |
| 91 | [ReAct Pattern](91-react-pattern/) | Observation-dependent rule policy, bounded execution, fallback, abstention and evidence-checked completion; original 40-row analytical diagnostic plus a separate [seven-group offline visual lab](91-react-pattern/VISUAL_LAB.md) with 18 matched controller/scenario runs, mathematical context/reliability models and constructed 3D state trajectories; 65 topic tests; no LLM reasoning or causal benchmark; author interpretation review required |
| 92 | [Planning Agents](92-planning-agents/) | Sequential DAG executor, provenance-bound reuse/invalidation, bounded retries and source replanning, persisted counters and JSON resume; 12 synthetic comparison rows and 49 tests; no LLM, parallel benchmark or external-effect guarantee; author interpretation review required |
| 93 | [Reflection and Self-Correction](93-reflection/) | Bounded revision with hard acceptance, cycle/stagnation controls and diagnostic best-candidate tracking; 12 synthetic comparisons, two evaluator controls, exact correction/regression model and 47 tests; no LLM benchmark or measured latency/cost; author interpretation review required |
| 94 | [Agent Memory](94-agent-memory/) | Five analytical retrieval cases plus a separate [ten-section visual lab](94-agent-memory/VISUAL_LAB.md): availability-aware versions, candidate consolidation, original-space vector retrieval, exact context packing and six-policy evaluation; 288 synthetic query/policy/size rows, local timing, 130 tests and four inspected previews; process-local storage, no LLM or production benchmark; author interpretation review required |
| 95 | [Multi-Agent Systems](95-multi-agent-systems/) | Serial supervisor, lexical router, approved-evidence handoffs, deterministic critic, bounded repair and failure statuses; six synthetic control cases, nine seeded binary-voting configurations and 80 tests; no LLM or autonomous collaboration benchmark; author interpretation review required |
| 96 | [Human-in-the-Loop](96-human-in-the-loop/) | Original action-bound approval study plus a separate [ten-group offline visual lab](96-human-in-the-loop/VISUAL_LAB.md): paired risk/cost policies, imperfect reviewers, finite queues, calibration/impact shift, eight SQLite audit scenarios and three inspected previews; 122 topic tests; local transactional mock receipts and checkpoint restoration, no real human review or distributed execution guarantee; author interpretation review required |
| 97 | [Agent Safety and Guardrails](97-agents-safety/) | Standard-library gateway with strict arguments, tool/task/role checks, tenant/reader isolation, classification/destination gates, limited email redaction and pending export review; 14 synthetic scenarios, forced detector miss and 73 tests; no LLM, real authentication, network egress enforcement or production safety proof; author interpretation review required |
| 98 | [Agent Observability](98-agent-observability/) | Standard-library context-local tracing, retained errors, bounded retries, token usage, direct-cost accounting, independent outcome labels and root-latency quantiles; five synthetic scenarios and 47 tests including async context/cancellation and overlapping intervals; no SDK, distributed export or production benchmark; author interpretation review required |
| 99 | [Enterprise Conversational Agent Architecture](99-conversational-agent/) | TF-IDF policy evidence, tenant/owner-scoped SQLite reads, session/action/version-bound confirmation, atomic mock cancellation receipts, bounded retries, reconciliation and pending human-support delivery; 19 synthetic scenarios and 84 tests; no LLM, remote API or production validation; author interpretation review required |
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
