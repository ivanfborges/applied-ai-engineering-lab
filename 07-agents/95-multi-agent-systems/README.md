# Day 95 — Multi-Agent Systems

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

**What must a supervisor control when specialized workers exchange evidence,
and when does adding votes actually help?**

Multi-agent systems coordinate decision-makers with distinct responsibilities,
contexts, tools or objectives. They can use the same underlying model. The
engineering question is whether specialization justifies additional messages,
failure paths and computation for a particular task.

This study separates two educational mechanisms: a **deterministic role
workflow** with a supervisor and critic, and a **synthetic binary voting model**.
Neither executes an LLM or autonomous agents. All requests, policies and
correctness outcomes are synthetic; no external dataset or service is used.
Implementation and local validation are separate from **author interpretation
review, which remains pending**.

## Collaboration structures

| Structure | Control decision | Main trade-off |
|---|---|---|
| Router | Choose a specialist for one request | A wrong route can prevent useful work before it starts |
| Supervisor–worker | Delegate, enforce dependencies and combine accepted results | Central coordination simplifies control but can become a bottleneck |
| Generator–critic | Accept a candidate or provide feedback for revision | Evaluator mistakes and repeated revisions consume budget |
| Parallel collaboration | Fan out independent subtasks or alternative answers, then aggregate | Lower ideal latency can require more total computation |
| Decentralized collaboration | Peers negotiate or hand off control | Ownership, conflicting state and termination require explicit protocols |

These patterns can coexist. Parallel and decentralized structures are discussed
in [notes](notes.md) and animated in the separate [visual laboratory](VISUAL_LAB.md).
The analytical supervisor is serial and follows a fixed dependency structure.
The visual scheduler models concurrency without launching concurrent workers.
Dynamic decomposition is outside their scope. The
[primary references](references.md) explain workflow patterns and empirical
failure analysis in real LLM systems.

## Executable question 1: who can declare completion?

[example.py](example.py) contains a narrow lexical router, a policy-research
worker, a calculation worker, a deterministic critic and a supervisor. Research
requests use only the first worker. Calculation requests require an approved
policy artifact before delegation to the second worker.

The calculation worker deliberately uses 15% on its first attempt. Feedback
causes it to use the fictional policy's 10% rate. The critic checks task and
role binding, source ID, rate, input amount and independently recomputed integer
arithmetic. Integer cents and basis points use an explicit half-up rule; the
policy is an invented arithmetic fixture, with no real legal or financial use.

Only accepted artifacts cross role boundaries. Global worker-call limits,
per-role attempt limits and repeated rejected candidates stop execution.
`WorkerUnavailable` is counted as a failed call and can be retried within those
limits. Unexpected programming errors propagate. Every nonaccepted run has
`output=None`; a partial research result cannot masquerade as a completed
calculation. Stop statuses indicate a need for caller handling; there is no
implemented human-review queue or external escalation action.

The request's declared `kind` is an application-supplied contract. The router
recognizes `calculate`, `research` and `policy`, with `calculate` taking
precedence. It intentionally misses `compute`. A mismatch between its choice
and the declared kind stops before dispatch. This is a toy routing diagnostic,
not semantic intent recognition or production authorization.

## Executable question 2: are extra votes independent information?

[from_scratch.py](from_scratch.py) implements the exact binomial majority tail
for odd ensembles and samples correctness indicators with NumPy. Each task
either has independent outcomes or one outcome shared by every voter. The
parameter `shared_probability` is the probability of selecting the latter
branch. Homogeneous marginal correctness is fixed at 0.8 in the example.

The script reports a single voter and the majority on the **same tasks**, exact
expected majority accuracy, Monte Carlo standard error, and paired gain with
its standard error. It does not model semantic answers, communication,
heterogeneous expertise, critic decisions or learned error dependence. More
voters consume more synthetic worker outcomes; there is no equal-compute LLM
comparison.

## Files and execution

| File | Purpose |
|---|---|
| [example.py](example.py) | Typed artifacts, approved evidence, bounded supervisor and six diagnostic cases |
| [from_scratch.py](from_scratch.py) | Exact voting probabilities and nine seeded Monte Carlo configurations |
| [tests/test_orchestration.py](tests/test_orchestration.py) | Delegation, rejection, recovery, binding, rounding, budgets and isolation |
| [tests/test_voting.py](tests/test_voting.py) | Exhaustive small-state agreement, formula boundaries and sampling checks |
| [notes.md](notes.md) | Mathematical assumptions, state design, evaluation and dated execution record |
| [interview_questions.md](interview_questions.md) | Architecture, critic and evaluation questions |
| [references.md](references.md) | Primary architectural and research sources |

From the repository root, with Python 3.11+:

```powershell
python 07-agents/95-multi-agent-systems/example.py
python 07-agents/95-multi-agent-systems/from_scratch.py
python scripts/validate_repo.py tests --scope 07-agents/95-multi-agent-systems
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The supervisor needs only the standard library. Voting uses the repository's
NumPy dependency; tests use pytest. Dependencies are defined in the root
[pyproject.toml](../../pyproject.toml). If preparing a new environment, install
with `python -m pip install -e ".[dev]"`. No specialized agent framework or
additional extra is needed. Both scripts print JSON lines to stdout, work
independently of the current directory, make no network calls and create no
output files.

The [2026-12-03 local execution record](notes.md#local-execution-record--2026-12-03)
contains the observed six supervisor outcomes and nine voting rows. The repair
case used three worker calls; unknown and mismatched routes used zero. With
three independent voters the observed majority correctness was 0.89608 against
the exact 0.896. Fully shared outcomes gave zero paired gain for every tested
ensemble size. **80 topic tests passed** across two isolated files.

## Offline visual learning laboratory

The separately requested [visual guide](VISUAL_LAB.md) introduces eight groups
covering role/message flow, state and termination, topology, majority voting,
shared errors, pipeline recovery, critic selection, routing, DAG scheduling and
synthetic cost/latency/success trade-offs. The generator creates 13 GIFs, 13
PNGs, eight self-contained Plotly scientific pages, an index and numerical
records. All generated galleries stay ignored; recommended public previews
await author selection and approval.

```powershell
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --quick
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --all
python 07-agents/95-multi-agent-systems/visualize_multi_agent_systems.py --only correlation --seed 42
```

Open `index.html` in the printed output directory. Native controls cover voter
count, individual correctness, shared probability, mandatory stages, retries,
generator/critic errors and worker concurrency. Three-dimensional surfaces have
meaningful axes and complementary 2D views. No server, API key, external model
or runtime network connection is required.

[visualize_multi_agent_systems.py](visualize_multi_agent_systems.py) is the CLI;
[mathematical models](multi_agent_math.py), [simulation engines](multi_agent_simulation.py),
[Matplotlib rendering](multi_agent_visuals.py) and [offline pages](multi_agent_html.py)
separate behavior from presentation. [Model tests](tests/test_visual_models.py)
and [real temporary export tests](tests/test_visual_exports.py) extend the
original analytical suite. The guide preserves separate dated runs,
configurations, observed results, assumptions and limitations. Critic animation
examples are deliberately selected to show all four outcomes; their frequencies
are not the quantitative simulation rates.
The final combined suite passed **157 tests**, with no skips or warnings;
the [validation record](VISUAL_LAB.md#verification-and-publication-boundary)
also separates browser checks, generated-file checks and scientific review.

## Takeaways and limits

Role labels do not prove autonomy, independent knowledge or useful diversity.
A critic needs evidence and its own evaluation; agreement alone does not
establish truth. Routing errors, rejected artifacts, retries and incomplete
tasks belong in end-to-end evaluation alongside accepted answers.

The analytical supervisor is process-local and serial, with immutable run artifacts and no
durable checkpoints, concurrent state merging, model inference, token/cost
metering, deadlines, sandboxing or external effects. The visual engine adds
virtual resource scheduling, probabilistic models and hypothetical accounting;
it does not add actual distributed execution or measured model usage. Call limits cannot
interrupt a hung worker. Both workers and critic know the same tiny fixture;
the critic's deterministic correctness does not estimate LLM-judge reliability.
These implementations explain control and statistical assumptions, without
establishing production readiness or that multi-agent systems outperform a
simpler workflow.
