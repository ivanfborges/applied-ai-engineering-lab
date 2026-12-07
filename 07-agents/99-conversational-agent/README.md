# Day 99 — Enterprise Conversational Agent Architecture

**How does a conversational interface coordinate knowledge, live records,
business actions and human support without treating a proposed action as
permission to execute it?** This study integrates those responsibilities in a
small customer-support controller. It is useful for reasoning about the software
around a language model: data authority, consent, transaction outcomes and fallback.

All documents, customers, orders, failures and evaluation labels are **synthetic**.
The example runs locally without credentials or network calls. It uses a bounded
English command grammar, TF-IDF retrieval, SQLite and a Python mock API. It does
not execute an LLM or claim production readiness.

## Responsibilities and boundaries

| Component | Implemented behavior | Boundary |
|---|---|---|
| Router | Accepts a small explicit grammar; unsupported language goes to support | No intent classifier or general language understanding |
| Knowledge | Retrieves one of three fictional policy documents with a source ID | Retrieval stage of RAG; no generated answer or calibrated confidence |
| Structured reads | Fixed, parameterized order lookup scoped by tenant and owner | No generated SQL; application context is assumed authenticated |
| Workflow | Stores confirmation bound to tenant, user, session, order and version | Predictable local IDs; no secure token issuance or expiration |
| Business API | Rechecks ownership, pending status and version; writes a receipt with the mutation | One local SQLite transaction, not a remote transaction protocol |
| Fallback | Records a handoff and pauses new session mutations | No operator assignment, SLA or resolution integration |
| Analytics | Counts requests, routes, outcomes, attempts and distinct handoffs | Queue acceptance and response delivery are not verified resolution |

For example, `Cancellation policy?` retrieves information. `Cancel order 101`
creates a pending confirmation. Only `Confirm 1`, from the matching context,
can execute that operation. `Do not cancel order 101` and compound requests
fall outside the grammar and cannot create a cancellation confirmation.

A timeout after commit is reconciled through the operation receipt. A timeout
before commit can receive one retry after a receipt lookup. If reconciliation
is unavailable, the controller records an unknown-outcome handoff and does not
blindly issue another mutation. These guarantees depend on the synchronous mock
backend and its atomic receipt; they do not transfer automatically to remote APIs.

## Run from the repository root

Python 3.11+ with scikit-learn from the repository's base dependencies. Tests
use pytest from the canonical `dev` extra. When setup is needed:

```powershell
python -m pip install -e ".[dev]"
```

```powershell
python 07-agents/99-conversational-agent/example.py
python 07-agents/99-conversational-agent/from_scratch.py
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent/tests/test_conversational_agent.py
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent/tests/test_decision_policy.py
```

Those two files check the analytical application and expected-loss policy.
For the **complete topic suite**, also put **Node.js on PATH** for the visual
Python/JavaScript parity test; Python extras do not install Node:

```powershell
node --version
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent
```

The directory scope includes visual models and temporary real exports. See the
[daily validation map](../../docs/validation.md#daily-agents-checks); a focused
analytical run must not be reported as complete visual or browser validation.

`example.py` prints JSON and exits unsuccessfully if a scenario check fails.
The evaluator queries business storage separately from the returned messages.
`from_scratch.py` demonstrates a separate expected-loss policy using hypothetical
probabilities and costs; retrieval similarity is never used as its probability.
Both commands print to stdout and create no output files. Default storage is
in memory; tests exercise optional file storage inside temporary directories.

The [dated execution record](experiments.md) reports **19 passing scenario
checks, 28 requests, five mock API attempts and eight distinct handoffs**.
The original analytical suite's **84 tests passed** locally. These are constructed diagnostic
results, not estimates of intent accuracy, availability or customer resolution.
**Interpretation review by the author remains pending.**

## Interactive visual laboratory

The separate [visual lab guide](VISUAL_LAB.md) connects twelve groups to local
SQLite traces and explicitly defined numerical models: architecture and state
replay, routing errors, retrieval/fallback, risk, reliability, dependency latency,
selective automation, human queues, Pareto trade-offs and an event dashboard.

```powershell
python 07-agents/99-conversational-agent/visualizations.py --all --quick --frames 48 --fps 4
python 07-agents/99-conversational-agent/visualizations.py --only transactions --quick
python 07-agents/99-conversational-agent/visualizations.py --only risk --quick
```

[visualizations.py](visualizations.py) creates a new ignored dated run with a
guided `index.html` gallery, 37 visual artifacts when all groups are selected,
simulation data and a hash manifest. PNGs and GIFs use Matplotlib/Pillow;
standalone HTMLs embed Plotly and work offline. The explorer exposes evidence,
tool/policy observations, database snapshots and outcome labels alongside the
execution path. No preview is automatically selected for Git.

[lab_simulation.py](lab_simulation.py) reuses the application controller;
[lab_analysis.py](lab_analysis.py) defines the separate stochastic and analytical
models; [lab_interactions.js](lab_interactions.js) implements the offline controls.
[Model tests](tests/test_lab_models.py) and [export tests](tests/test_lab_exports.py)
extend the original suite. See [the visual execution record](VISUAL_RESULTS.md)
for actual generated scope, validations and remaining limitations. Simulation
results do not establish architecture rankings or the effectiveness of a real LLM.

## Files and reading path

- [conversational_agent.py](conversational_agent.py): routing, scoped reads, retrieval, confirmation, mock transaction, reconciliation and support state.
- [example.py](example.py): independent scenario labels and business-state evaluation.
- [from_scratch.py](from_scratch.py): finite-input expected-loss policy with hard constraints.
- [notes.md](notes.md): authority boundaries, state transitions, decision equations and deployment trade-offs.
- [experiments.md](experiments.md): executed configuration, results and pending interpretation candidates.
- [tests/test_conversational_agent.py](tests/test_conversational_agent.py) and [tests/test_decision_policy.py](tests/test_decision_policy.py): application invariants, failure injection and decision boundaries.
- [interview_questions.md](interview_questions.md) and [references.md](references.md): focused design questions and primary sources.

## What to carry forward

Policy retrieval describes a rule; authoritative state determines whether an
operation is eligible now. Consent must identify the action and state it
approves. A retry must account for the possibility that the first attempt
committed. Human support is a tracked workflow with unresolved work, not a
success message appended to a failed task.

This educational controller shares business and workflow storage, assumes a
trusted caller, and runs sequentially on one connection. It has no real
authentication, remote APIs, distributed workers, approval expiry, operator
resolution, retention controls or full-database outage recovery. Raw SQLite
errors propagate; the demonstrated read-service outage leaves workflow storage
available. Tests do not establish security, concurrency safety or production
reliability. See [the notes](notes.md) before adapting its boundaries.

Related studies cover [tool execution](../90-tool-calling/),
[human review](../96-human-in-the-loop/), [guardrails](../97-agents-safety/)
and [observability](../98-agent-observability/).
