# Day 94 — Agent Memory

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

**How can an agent recall useful information without reviving an obsolete
preference, using a future report, or mixing users' histories?**

Agent memory is an application-managed information lifecycle: select what to
write, preserve provenance, retrieve eligible information, handle corrections,
and forget it when required. External memory changes the context supplied to
a model; it does not update model weights.

The analytical example implements a deterministic, process-local memory store using NumPy
and scikit-learn TF-IDF. All people, incidents, preferences and metadata are
**synthetic**. No LLM, API, neural embedding model or external dataset is used.
Implementation and local validation are separate from **author interpretation
review, which remains pending**.

## Two dimensions of memory

| Dimension | Category | Meaning and example |
|---|---|---|
| Recall scope | Short-term | Current conversation/task state; a database investigation waiting for logs |
| Recall scope | Long-term | Information reusable across conversations; the service's database configuration |
| Content | Episodic | A particular timeout incident, its attempted mitigation and outcome |
| Content | Semantic | A recorded fact such as the database technology in use |
| Content | User profile | A keyed preference such as the current editor |

These are overlapping dimensions: an episodic record can be thread-scoped or
shared across threads. Short-term state can also be persisted. Here a
`thread_id` restricts a record to one conversation; `None` permits cross-thread
recall within the same tenant/user. **Both scopes disappear when the process
ends.** The example models long-term recall scope without implementing durable
long-term storage. Procedural memory is discussed in [notes](notes.md). The
separate visual engine adds procedural records with a synthetic approval gate;
stored content cannot silently become privileged instructions.

This distinction matters for support continuity, incident investigation and
personalization. Stateless requests that already contain all necessary facts
may gain little from an additional memory lifecycle.

## What the code does

1. Explicit writes create immutable records with source, ownership, effective
   date, availability date and optional exclusive validity end.
2. Tenant/user, thread, availability and validity filters determine eligibility
   **before** fitting the TF-IDF vocabulary and IDF values.
3. Positive lexical relevance and a configurable minimum gate candidates.
4. Composite scoring combines relevance, half-life recency, importance and
   uncalibrated confidence. Stable ID ordering resolves ties.
5. Greedy selection respects `top_k` and a **whitespace-word budget**. Words are
   an educational proxy, not model tokens or a complete prompt budget.

Profiles also support exact-key lookup: the current editor should not depend on
winning a similarity search. A correction closes the old version at the new
version's effective date. Failed updates leave the store unchanged. This toy
model accepts only immediate, strictly later profile corrections; it rejects
backdated corrections rather than claiming full bitemporal history support.
User removal deletes that tenant/user's records across threads from the live
store, including historical and not-yet-available records.

## Files and execution

| File | Purpose |
|---|---|
| [example.py](example.py) | Typed store, filters, profile history, deletion and five synthetic retrieval cases |
| [from_scratch.py](from_scratch.py) | Stable cosine normalization, half-life decay and validated composite scoring |
| [tests/test_memory.py](tests/test_memory.py) | Library agreement, temporal boundaries, isolation, corrections, abstention and budgets |
| [notes.md](notes.md) | Equations, design trade-offs, evaluation and dated local execution record |
| [interview_questions.md](interview_questions.md) | Memory lifecycle and senior engineering questions |
| [references.md](references.md) | Primary papers and official library documentation |

From the repository root, using Python 3.11+ and the canonical dependencies in
[pyproject.toml](../../pyproject.toml):

```powershell
python -m pip install -e ".[dev]"
python 07-agents/94-agent-memory/example.py
python 07-agents/94-agent-memory/from_scratch.py
python scripts/validate_repo.py tests --scope 07-agents/94-agent-memory
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

An existing environment with NumPy/scikit-learn/pytest needs no installation.
The scripts use paths independent of the working directory, make no network
calls and print to stdout without creating output files.

The [2026-12-03 local run](notes.md#local-execution-record--2026-12-03) returned
the database incident, thread-local task and database fact for the current
thread; another thread received only the incident and fact. The historical
editor was Vim, the current editor was VS Code, and an unrelated query returned
no records. Six owner records were removed, leaving zero retrievable owner
records. These are constructed control cases, not retrieval or agent-quality
benchmarks. The original analytical validation passed **67 tests**.

## Interactive visual learning lab

The separately authorized [visual lab](VISUAL_LAB.md) adds ten selectable
experiments: paired session recall, lifecycle/write visibility, decay,
original-space vector retrieval with PCA display, composite ranking, temporal
versions/deletion, candidate consolidation, context packing, isolation/source
reliability, and measured synthetic evaluation.

```powershell
python -m streamlit run 07-agents/94-agent-memory/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
python 07-agents/94-agent-memory/generate_visualizations.py --all
python 07-agents/94-agent-memory/generate_visualizations.py --experiment ranking --quick
```

[app.py](app.py) is the interactive entry point. The
[reusable engine](memory_engine.py), [synthetic scenarios](simulation_data.py),
[evaluation](evaluation.py), [renderers](visualizations.py) and
[generator](generate_visualizations.py) separate behavior from display.
[Engine tests](tests/test_memory_engine.py) and
[dashboard/export tests](tests/test_visual_lab.py) extend the analytical suite.
The visual engine also models when a version's end becomes known, so a late
correction does not silently rewrite earlier knowledge. The analytical example
retains its simpler no-backdating contract.

Controls expose query/topic, identity/type, time, weights, half-life, thresholds,
K and context allocation, with play/pause/step/reset for staged scenes. Expensive
evaluation runs on explicit submission. All generated HTMLs embed Plotly for
offline rotation, zoom, hover and parameter changes. Full galleries, synthetic
datasets and measured CSVs stay ignored under `outputs/`; see the guide for
their reproduction and interpretation boundaries.
The complete topic suite now passes **130 tests**, including real temporary
Pillow export and dashboard interactions. The ten dashboard sections and three
standalone HTMLs were exercised in local Chrome; the
[validation record](VISUAL_LAB.md#validation-and-publication-handoff) states the
browser/software-rendering limits.

Four deliberately selected previews total about 744 KiB; complete runs remain
ignored. The [preview manifest](assets/preview_manifest.json) records generation
sources, hashes and inspected states. These are public Git candidates awaiting
the author's review, not automatically published assets.

![Composite ranking changes while hard exclusions remain ineligible](assets/05_memory_ranking_animation.gif)

![Preference versions change over time, followed by explicit deletion](assets/06_memory_versioning.gif)

The [context-utility comparison](assets/08_token_budget_optimization.png) shows
why exact additive packing can beat greedy selection; the
[lifecycle diagram](assets/02_memory_lifecycle.png) locates validation,
retrieval, correction and forgetting. These are synthetic models, not measured
improvements in LLM answer quality.

## Takeaways and boundaries

Eligibility is a hard constraint, not a scoring feature. Recency is not truth,
and similarity is not authorization. Versioned facts and exact-key profiles
answer different questions from similarity retrieval. Expiration, supersession
and deletion are distinct operations.

The analytical implementation is educational: identity is supplied by the caller,
metadata is manually assigned, writes are process-local and not concurrency
safe, and TF-IDF is refitted for every eligible corpus. No automatic extraction,
consolidation, semantic contradiction detection, summaries, durable checkpoints,
production authentication, secure erasure, latency measurement or downstream
answer evaluation is provided there. The visual lab adds deterministic candidate
consolidation and source-policy controls, synthetic retrieval metrics and local
timing; it still has no automatic LLM extraction or answer evaluation.
Tests establish the inspected synthetic logic;
they do not establish production isolation or that memory improves LLM answers.
