# Day 91 — ReAct Pattern

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

How does a tool result change the next action? ReAct interleaves decisions,
actions and observations so that an investigation can adapt to evidence.
The [original ReAct paper](https://arxiv.org/abs/2210.03629) studies language
models that interleave textual reasoning with environment actions. This study
implements the **control loop with a handwritten deterministic policy**. It
does not reproduce the paper's model experiments or measure LLM reasoning.

## A bounded investigation

The example investigates a fictional monthly revenue decline:

1. Get the affected region from a sales tool.
2. Use that observed region to request product performance.
3. Use the observed product to request inventory.
4. If the primary source fails, consult a backup; otherwise finish directly.

All data are **synthetic**, defined in code: a 30-day snapshot, regional revenue
change of −20%, product sales change of −35%, and either 12 or zero stockout days.
These are authored observations, not computed aggregates or a causal dataset.
Both inventory tools represent the same fictional snapshot. There are no external
datasets, model downloads, credentials or network requests. The analytical example
requires only Python 3.11+; the separate visual lab uses shared plotting dependencies.

The executor checks registered tool names, exact argument keys, resource values
and result shapes. Every invoked tool, including a failed one, consumes an
action slot. Rejected proposals also consume a slot but do not count as invoked
tool calls. The loop stops repeated identical actions and rejects completion
without sales, product and matching inventory evidence. Decision summaries are
authored labels, not a model's private chain of thought.

## Files and execution

| File | Purpose |
|---|---|
| [example.py](example.py) | Tools, contracts, policy, executor, bounded loop and JSON trace CLI |
| [experiments.py](experiments.py) | Paired adaptive/eager-fixed comparison over four scenarios and five budgets |
| [notes.md](notes.md) | State transitions, termination semantics, context arithmetic and trade-offs |
| [tests/test_react.py](tests/test_react.py) | Branching, budgets, completion gates, malformed results and CLI checks |
| [interview_questions.md](interview_questions.md) | Questions connecting the pattern to engineering decisions |
| [react_simulation.py](react_simulation.py) | Visual-lab adapter reusing the analytical engine; six scenarios, three controllers and explicit mathematical models |
| [visualize_react.py](visualize_react.py) | Seven groups of GIF/PNG/offline HTML visualizations and an optional dashboard |
| [VISUAL_LAB.md](VISUAL_LAB.md) | Visual questions, assumptions, metric denominators, execution and review evidence |
| [requirements.txt](requirements.txt) | Shortcut to the canonical repository runtime and `dev` extra |
| [Visual numerical tests](tests/test_visual_simulation.py) / [export tests](tests/test_visual_exports.py) | Resource accounting, actual trajectory coordinates and temporary real exports |

From the repository root, with a stable Python interpreter:

```powershell
python 07-agents/91-react-pattern/example.py
python 07-agents/91-react-pattern/example.py --scenario primary --max-tool-calls 3
python 07-agents/91-react-pattern/example.py --scenario unavailable
python 07-agents/91-react-pattern/example.py --max-tool-calls 2
python 07-agents/91-react-pattern/example.py --scenario no_stockout
python 07-agents/91-react-pattern/experiments.py
```

The default scenario exercises fallback. An incomplete investigation is reported
through the JSON `status`; it is a valid simulation result, not a CLI failure.
Invalid CLI arguments fail explicitly. To retain a new dated run, choose a new
filename; existing records are never overwritten:

```powershell
python 07-agents/91-react-pattern/experiments.py --output 07-agents/91-react-pattern/outputs/my-new-run.json
```

Generated JSON stays in ignored `outputs/`. The compact observed table below
records the analytical study; the separately authorized visual lab has its own
configuration and [methodology](VISUAL_LAB.md). For tests, use the repository's canonical `dev` extra:

```powershell
python -m pip install -e ".[dev]"
python scripts/validate_repo.py tests --scope 07-agents/91-react-pattern
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

## Executed synthetic diagnostic — 2026-12-02

**Hypothesis:** observation-dependent stopping avoids the eager backup call when
primary inventory already suffices; an insufficient budget prevents completion.

**Configuration:** Python 3.11.14, standard library only; four authored scenarios
× budgets `{0, 2, 3, 4, 6}` × two deterministic policies = 40 rows. No random
generator or seed is needed. Full local record: `outputs/2026-12-02-analytical-01.json`
(ignored). The run includes actions, observations, statuses and answers, not
measured latency, tokens or monetary cost.

**Observed result at budget 4:**

| Scenario | Adaptive calls / status | Eager fixed calls / status |
|---|---|---|
| Primary available, 12 stockout days | 3 / finished | 4 / finished |
| Primary unavailable, backup available | 4 / finished | 4 / finished |
| Both inventory sources unavailable | 4 / abstained | 4 / abstained |
| Primary available, zero stockout days | 3 / finished | 4 / finished |

At budget 3, the adaptive policy finishes the primary and zero-stockout cases;
the eager baseline reports budget exhaustion because it requires its fourth
stage. Both policies exhaust budgets 0 and 2. At budgets 4 and 6, outcomes are
identical across policies; the adaptive policy skips the backup after primary
success. The zero-stockout answer explicitly reports no stockout evidence.

**Interpretation candidate — author review required:** feedback can avoid an
unnecessary call in this constructed comparison. A deterministic workflow with
an explicit conditional fallback can reproduce the adaptive policy. The eager
baseline is deliberately simple; these cases establish no general agent advantage.

**Limitation:** this small authored scenario set is a diagnostic, not an unseen
evaluation set, provider benchmark or real business investigation. Completion
means the required fictional evidence was obtained; it does not mean the cause
of a revenue decline was identified. The stockout explanation remains a hypothesis.

## Takeaways and scope

Function calling defines an operation interface; ReAct describes feedback-driven
sequencing. The executor controls execution and stopping. An observation can be
validly shaped and still be false, stale or misleading. The completion gate here
checks the fixture's required evidence and identifiers, not truth or entailment.

This first-principles implementation is educational. It has no LLM, durable
state, wall-clock timeout, token/cost budget, real authorization system or remote
tool isolation. The action limit bounds calls, not a hanging tool's duration.
Further evaluation with an LLM, contradictory sources and a guarded workflow
baseline is **proposed, not executed**. Interpretation review remains pending.

## Interactive visual laboratory

The [visual guide](VISUAL_LAB.md) explains seven linked views: the closed execution
loop, adaptive graph, context growth, independent reliability, assumed latency
and cost, three-controller comparison, and observable 3D state trajectories.
Plots consume shared execution traces rather than independent hardcoded outcomes.
All titles, data and annotations distinguish conceptual, analytical and simulated
evidence. The 3D coordinates are iteration, validated evidence count and consumed
call budget; they are not a model embedding or hidden reasoning representation.

From this topic directory:

```powershell
python -m pip install -r requirements.txt
python visualize_react.py --all
Start-Process outputs/react_visualization_dashboard.html
```

The standalone HTMLs embed their JavaScript and open offline. No web server or
FFmpeg is needed. The guide defines every context cap, summarizer overhead,
probability assumption and metric denominator. The original analytical record
above remains separate from the six-scenario, three-controller visual experiment.

The locally validated visual experiment contains 18 runs: fixed workflow completes
1/6 cases with 2.500 mean tool calls; ReAct-style and Plan-and-Execute each complete
2/6 with 2.833 calls. The fixed workflow has no backup stage; a guarded workflow
could match recovery. These are authored capability/resource diagnostics, not
population estimates or evidence of real-model superiority. Interpretations
remain **author review required**. The full topic suite passed 65 tests; all five
independent HTMLs and the dashboard were inspected offline. Canvas/WebGL software
rendering warnings remain; see the [validation limits](VISUAL_LAB.md#validation-and-public-assets).

Three inspected public preview candidates are intentionally unignored. All full
exports stay local; the [preview manifest](assets/preview_manifest.json) records
source and asset hashes. To inspect interactive versions, generate the standalone
HTMLs using the command above.

**The loop:** an unavailable primary observation changes the next decision.

![ReAct recovery loop driven by actual synthetic tool observations](assets/01_react_execution_loop.gif)

**The observable state space:** failures consume budget without adding evidence.
These are constructed coordinates, not an LLM latent space.

![Six synthetic trajectories in iteration, validated evidence and consumed call budget](assets/07_agent_state_trajectory.png)

**The context model:** bounding retained context changes token accounting;
summarization introduces additional input/output overhead and may lose evidence.

![Analytical per-call and cumulative context volumes under four explicit retention rules](assets/03_context_growth.png)

## Primary reading

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), initially released in 2022; ICLR 2023. Original method and experiments.
- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents), 2024. Engineering discussion of workflows, agents and feedback. Used for conceptual guidance, not current provider API instructions.
