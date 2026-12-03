# Day 93 — Reflection and Self-Correction

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

When does another revision help, and when should an agent stop? Reflection
examines an earlier output or action; critique identifies defects;
self-correction changes the candidate. A retry can repeat generation without
using either. This study makes evaluation, targeted revision, verification and
stopping explicit in a small Python controller.

The example is **deterministic and synthetic**: a fictional invoice has quantity
3, unit price 12,000 cents, total 36,000 cents and currency BRL. The initial
extraction contains total 30,000 and no currency. Four source-bound field checks
produce actionable defect names and a score equal to the fraction passing.
Integer cents avoid floating-point currency comparisons. No public dataset,
LLM, API, model download or credential is used.

## What the loop controls

Three handwritten policies use the same initial extraction and validator:

- **Guided:** repair one defective field using the known synthetic source.
- **Blind:** repeat the same candidate.
- **Oscillating:** repair one field and deliberately corrupt the other.

The basic loop has a revision cap. The enhanced controller additionally detects
exact repeated JSON candidates and score stagnation. Both accept an initially
valid extraction immediately. `max_revisions=5` means at most five reviser calls
and six evaluator calls, including the initial evaluation. Every produced
candidate is evaluated, including a repeated one.

Acceptance requires both the configured score threshold and `mandatory_ok`.
On failure, `accepted_candidate` is `null`; `best_candidate` and `last_candidate`
remain diagnostics. The highest score is not permission to release an output.
This distinction matters in document extraction, generated code, SQL and RAG:
the controller can enforce a gate, but the gate must cover the actual task.

## Files and execution

| File | Purpose |
|---|---|
| [example.py](example.py) | Fictional invoice, source checks and three policies; basic-loop CLI |
| [from_scratch.py](from_scratch.py) | Reusable bounded controller, candidate isolation and exact binary probability model; enhanced-loop CLI |
| [experiments.py](experiments.py) | Twelve policy comparisons, two acceptance-gate controls and a probability recurrence |
| [notes.md](notes.md) | Feedback sources, equations, stopping assumptions, applications and primary references |
| [tests/test_reflection.py](tests/test_reflection.py) | Acceptance, budgets, cycles, stagnation, regression, callback isolation, CLI and record preservation |
| [interview_questions.md](interview_questions.md) | Questions about feedback, verification and evaluation design |
| [visualizations.py](visualizations.py) | Eleven groups of bounded GIF/PNG, offline Plotly and CSV exports |
| [lab_simulation.py](lab_simulation.py) | Reusable probability, Monte Carlo, noisy-gate, proxy, utility and policy models |
| [VISUAL_LAB.md](VISUAL_LAB.md) | Visual questions, assumptions, denominators, reproduction and executed-run evidence |
| [Simulation tests](tests/test_lab_simulation.py) / [export tests](tests/test_visual_exports.py) | Numerical/controller invariants, information boundaries and real temporary GIF/PNG/HTML exports |

From the repository root, using stable Python 3.11+:

```powershell
python 07-agents/93-reflection/example.py
python 07-agents/93-reflection/from_scratch.py
python 07-agents/93-reflection/experiments.py --output 07-agents/93-reflection/outputs/my-new-run.json
```

Runtime uses the standard library. JSON output includes candidates, defect
names, scores, status and actual invocation counts. Expected simulation failures
are data in that JSON, with process exit zero; invalid inputs and callback
exceptions fail execution. Choose a fresh record filename: the experiment CLI
only writes inside this topic's ignored `outputs/` and refuses to overwrite a run.
Omit `--output` to print the record instead.

Tests use the repository's canonical `dev` extra, with bounds in
[pyproject.toml](../../pyproject.toml):

```powershell
python -m pip install -e ".[dev]"
python scripts/validate_repo.py tests --scope 07-agents/93-reflection
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

## Executed synthetic diagnostic — 2026-12-03

**Hypothesis:** targeted repair can resolve the fixture; stopping controls can
avoid redundant revisions, while acceptance still depends on evaluator coverage.

**Configuration:** Windows, Python 3.11.14, standard library; two initial states
(two defects / valid) × three policies × two controllers = 12 comparisons.
Revision cap 5, enhanced patience 2, minimum improvement 0.01 and acceptance
threshold 1.0. No randomness or seed is required. Two separate controls use a
wrong but internally consistent extraction, with zero revisions. A final exact
binary-state calculation assumes $p_0=0.9$, correction $a=0.2$, regression
$b=0.3$, and five forced revisions. These are assumed probabilities.

The new run was executed by Codex at 12:04 UTC / 09:04 America/Sao_Paulo.
Its complete record, `outputs/2026-12-03-analytical-01.json`, remains local and
ignored; it stores configuration, platform, Python version, source SHA-256 hashes,
full traces, interpretation candidate and limitations. No historical run was
replaced. The results below are a deliberately curated textual summary.

For the **two-defect initial extraction**:

| Policy | Basic: revisions / evaluations / status | Enhanced: revisions / evaluations / status | Best score, both |
|---|---|---|---:|
| Guided | 2 / 3 / accepted | 2 / 3 / accepted | 1.00 |
| Blind | 5 / 6 / budget exhausted | 1 / 2 / cycle detected | 0.50 |
| Oscillating | 5 / 6 / budget exhausted | 3 / 4 / cycle detected | 0.75 |

All six runs starting from the valid extraction accepted it with zero revisions
and one evaluation. A separate regression test uses unique candidates with equal
scores to exercise stagnation; the oscillating fixture terminates by cycle first.
The original analytical scope's 47 automated tests passed locally, with no skips
or warnings; the visual laboratory has additional, separately reported checks.

**Evaluator blind spot:** the wrong extraction uses quantity 99 and total
1,188,000 cents. An arithmetic-only gate accepts it; the source-bound gate rejects
it. The source audit checks privileged fixture values, demonstrating a missing
criterion rather than estimating a false-acceptance rate over real tasks.

**Exact model calculation:** the correctness probabilities are 0.9, 0.65, 0.525,
0.4625, 0.43125 and 0.415625. This calculation forces revision even after a correct
state; it is separate from the controller, which stops when its gate passes.

**Interpretation candidate — author review required:** the controls save four
revisions for blind repetition and two for oscillation in these authored cases.
They do not improve either policy's extraction. An incomplete gate can accept a
wrong extraction even with bounded execution. More revision can reduce expected
correctness under the stated transition assumptions.

**Limitations:** one invoice, known source fields, handwritten revision rules
and deliberately constructed failures. The score and source audit are not
independent semantic judges. No learned self-critique, held-out benchmark,
observed correction probabilities, latency, token count or monetary cost was
measured. Passing tests does not approve interpretations on the author's behalf.

## Takeaways and boundaries

- Feedback must identify useful changes; iteration alone provides no improvement.
- A hard gate protects only the requirements it actually checks.
- Cycle detection needs candidate state; a flat score can hide changing defects.
- Track the best observed candidate while keeping acceptance explicit.
- Stop after acceptance; forced revision can introduce regression.

These first-principles routines teach orchestration and are not production
framework replacements. Exact JSON matching does not detect semantic repetition.
The evaluator and reviser are assumed pure, synchronous and based on fixed
evidence; copies isolate input mutation but cannot contain external effects.
Invocation caps do not impose timeouts, cancellation, token budgets or cost caps.
There is no persisted resume, infrastructure retry or human escalation service.
For this invoice, a direct deterministic repair is sufficient; the loop exists
to expose feedback and termination behavior. The separately authorized
[visual laboratory](VISUAL_LAB.md) executes synthetic probability, evaluator-noise,
proxy, cost and policy studies. Real LLM evaluation remains proposed and unexecuted.

## Interactive visualization laboratory

The [visual guide](VISUAL_LAB.md) explains eleven groups spanning execution,
quality trajectories, correction/regression dynamics, adjustable 3D surfaces,
Monte Carlo, validation-space paths, cycle control, marginal utility, evaluator
reliability, proxy optimization and seven-policy comparisons. Plots consume
actual candidate logs, specified probability equations or seeded simulation rows.
Model assumptions and information access are explicit; no LLM benchmark is claimed.

```powershell
python 07-agents/93-reflection/visualizations.py --all --seed 42
python 07-agents/93-reflection/visualizations.py --all --quick
python 07-agents/93-reflection/visualizations.py --only cycles
```

Full runs, CSVs, bundled HTMLs and the local offline gallery remain ignored under
new dated `outputs/` folders. Interpretation and preview publication review remain
**author review required**. Existing analytical commands and their original dated
record stay separate from these visual experiments.

![Controlled reflection with targeted invoice repairs](assets/reflection_execution_loop.gif)

![Actual candidate quality and termination across revision policies](assets/quality_trajectories.png)

Secondary previews: [cycle control](assets/cycle_detection.gif),
[cost and marginal gain](assets/cost_quality_tradeoff.gif) and
[correction–regression surface](assets/correction_regression_surface_preview.png).
The [manifest](assets/preview_manifest.json) records sizes, hashes and inspection
scope. These five candidates total 1.14 MiB; complete galleries remain local.
The [executed visual study](VISUAL_LAB.md#executed-visual-study--2026-12-03) records
assumptions, measured synthetic results and interpretation-review requirements.
