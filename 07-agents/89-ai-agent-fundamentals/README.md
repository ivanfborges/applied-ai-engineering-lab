# Day 89 — What Is an AI Agent?

[Module 7](../README.md) · [Roadmap](../../ROADMAP.md)

An agent selects actions toward an objective and uses observations to decide
what to do next. An LLM can implement that policy; tools, state and an executor
make its proposals actionable. Neither an LLM nor long-term memory is required
by the broader classical agent definition.

The architectural question is **who determines the next operation?** Choosing
the right amount of autonomy affects how a system can be tested and operated.

| Term | What it describes | Control over execution |
|---|---|---|
| Chatbot | A conversational interface | Can front a chain, workflow, agent or multi-agent system |
| Chain | A fixed composition of operations | Developer specifies the sequence |
| Workflow | A graph with authored branches, loops or parallel stages | Developer specifies transitions; a model may classify a route |
| Agent | A goal-directed observation/action loop | A policy selects the next permitted action from current information |
| Multi-agent system | Multiple interacting decision-making entities | Policies coordinate, delegate or exchange results |

These are overlapping descriptions. A chain is a simple workflow, and a
workflow can contain an agent. Several LLM calls do not establish a multi-agent
system. See [the terminology caveat](notes.md#definitions-and-control).

## Inspect the same task under three controllers

The objective is to report an order status supported by available records, or
leave it unresolved. Four fictional orders share the same read-only tools:
order lookup, carrier lookup and support lookup. All data are authored in code;
there is no public dataset, external API or language model.

- **Chain:** requests all three lookups in a fixed sequence, including a charged
  `not_applicable` carrier lookup when there is no tracking number. This is an
  intentionally naive baseline, not a required property of every chain.
- **Workflow:** checks the order, conditionally queries the carrier and falls
  back to support if evidence is missing.
- **Agent demonstration:** repeatedly selects an untried, eligible tool using
  hand-authored information scores divided by tool cost. Feedback changes the
  available actions; the executor checks prerequisites, repetitions and limits.

The default workflow and policy encode equivalent choices. This small finite
example can itself be written as a workflow. It demonstrates the policy/runtime
separation and classical agent loop, without establishing model-directed
autonomy or an advantage over a workflow. In this analytical example, chatbot
and multi-agent comparisons are conceptual. The separate visual companion below
adds a synthetic worker-message simulation.

## Run from the repository root

Python 3.11+, standard library only for the example:

```sh
python 07-agents/89-ai-agent-fundamentals/example.py
python 07-agents/89-ai-agent-fundamentals/example.py --budget 3
python 07-agents/89-ai-agent-fundamentals/example.py --max-steps 1
```

Each command prints JSON containing 12 episodes, with observations, accepted
status/source, number of calls, synthetic cost and termination reason. Costs
`1/2/4` are arbitrary accounting units, not currency, tokens or measured latency.
Missing carrier records model absence of evidence, not an exception or timeout.
`resolved` means a supported status exists in this fixture; `no_evidence` leaves
the status null. A limit can stop the naive chain after it has found a status,
so resolution and termination reason are reported separately.

For tests, use the existing `.[dev]` extra and the repository runner:

```sh
python scripts/validate_repo.py tests --scope 07-agents/89-ai-agent-fundamentals
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

## Reading and implementation

| File | Purpose |
|---|---|
| [example.py](example.py) | Synthetic tools, state, shared executor, three controllers and JSON CLI |
| [tests/test_execution.py](tests/test_execution.py) | Evidence, feedback, accounting, runtime limits, invalid proposals and CLI |
| [notes.md](notes.md) | Formal model, trade-offs, assumptions and dated execution evidence |
| [interview_questions.md](interview_questions.md) | Questions about autonomy, state, evaluation and architecture choice |
| [references.md](references.md) | Primary sources and their scope |

The example already implements the loop from first principles; a separate
`from_scratch.py`, notebook or orchestration framework would duplicate it.
Optional analytical stdout captures belong under ignored `outputs/`; the
analytical commands themselves create no report files.

## Offline interactive visual companion

The [visual learning guide](VISUAL_LAB.md) explains ten groups covering architecture,
state feedback, action scoring, an exact finite MDP, Bayesian beliefs, independent
decision reliability, utility/Pareto trade-offs, execution comparison, bounded
failure recovery and actual in-memory multi-agent messages. A generated HTML
gallery provides one local dashboard with selectors, sliders, trace stepping,
Play/Pause/Restart and rotatable 3D surfaces.

```sh
python 07-agents/89-ai-agent-fundamentals/visualization_lab.py --all --headless --output-dir 07-agents/89-ai-agent-fundamentals/outputs/my-visual-run
```

Open the generated `index.html` locally. No server or Streamlit app is needed.
The generator uses the repository's existing base packages; tests additionally
use `.[dev]`. Simulation logic lives in [lab_models.py](lab_models.py), scientific
rendering in [lab_rendering.py](lab_rendering.py), and generation/export commands
in [visualization_lab.py](visualization_lab.py). Numerical and execution tests
are in [test_probability_models.py](tests/test_probability_models.py) and
[test_visual_simulation.py](tests/test_visual_simulation.py); real temporary
GIF/PNG/SVG/HTML/CSV export checks are in [test_visual_exports.py](tests/test_visual_exports.py).

Full runs stay ignored under `outputs/`. The guide recommends a small preview
set for the author's publication decision; no generated asset is yet selected
for tracking or linked as a public preview. The analytical dated record remains
separate from the visual record and its expanded scenarios.

## What this study can establish

Inspect the [dated diagnostic record](notes.md#executed-diagnostic) for actual
observations and interpretation candidates. Implementation, passing tests and
author interpretation approval are separate: **author review required**.

The practical takeaway is to inspect both the outcome and the trajectory.
Observation feedback, explicit termination and application-enforced constraints
matter more than framework labels. A familiar finite procedure may fit an
authored workflow even when a policy loop reproduces it.

The analytical example is educational code. Sources are assumed consistent and fresh; first
supported status wins. There is no conflict resolution, real tool failure
recovery, calibrated information gain, learned policy, persistent memory,
wall-clock deadline, authentication or production isolation. The in-process
Python policy is trusted code. The separate companion models transport failures,
bounded retries and synthetic message passing; it adds no real service access,
learned policy or production isolation. Tests do not make either implementation
a sandbox for untrusted code or a production agent runtime.
