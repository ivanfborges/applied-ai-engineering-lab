# Day 88 — RAG in Production

How can a RAG service reduce repeated work while preserving evidence, freshness
and a bounded response time? This study connects caching, deadlines, fallback,
cost accounting, request traces and repeated evaluation. These controls matter
when a document, permission set or dependency changes after a prototype works.

## Analytical study

[example.py](example.py) replays one **synthetic fictional-shop workload** across
four configurations: no cache without/with fallback, versioned exact response
cache with fallback, and an intentionally unversioned cache control. Each request
contains the same potential dependency failures, durations and planted answer
errors for every configuration. Two knowledge snapshots change refund and
shipping policies halfway through the workload.

The simulator charges attempted work, limits primary generation time, spends
fallback time only from the remaining deadline and abstains without evidence.
It records stage durations, cost units, cache reuse, provenance and outcomes.
Evaluation runs **after serving** against the request's synthetic snapshot:
an answered request can be incorrect, and a cache hit can repeat that error.
Per-snapshot summaries and paired gains/losses support regression inspection;
they do not run a monitoring service or an online release process.

[from_scratch.py](from_scratch.py) implements an educational bounded FIFO cache
with absolute TTL, stable exact keys and an exhaustive cosine search over
eligible entries. Its separate **hand-constructed-vector** control accepts a
wrong-intent neighbor. No embedding model is executed, and semantic search is
not used by the analytical serving comparison. Scope equality demonstrates partitioning;
the caller must already authenticate and supply current effective permissions.

## Run from the repository root

Python 3.11+, standard library for the analytical scripts. Tests and the optional
visual laboratory use the canonical [pyproject.toml](../../pyproject.toml) extras.

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/88-rag-in-production/example.py
python 06-rag-semantic-search/88-rag-in-production/example.py --requests 500 --seed 88 --save
python 06-rag-semantic-search/88-rag-in-production/from_scratch.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/88-rag-in-production
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

`--save` creates a new dated JSON in ignored `outputs/`, relative to the script.
It includes fixtures, configurations, source hashes, environment, charges,
request traces, per-snapshot metrics and paired correctness transitions. Ordinary
execution prints summaries without writing a record. These analytical records
remain separate from the visual laboratory's generated galleries.

## Interactive production lab

[VISUAL_LAB.md](VISUAL_LAB.md) explains thirteen visual groups, their equations,
controls, metric populations and an executed synthetic experiment record.
The shared [production simulator](production_rag_simulator.py) compares cache,
deadline, retry, fallback and circuit-breaker policies on identical pre-generated
request events. It records technical delivery separately from correctness,
support, freshness and useful outcomes. Model behavior, service latency and
prices are assumptions; local Python execution timing is measured separately.

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/88-rag-in-production/visualize.py --all --quick
python 06-rag-semantic-search/88-rag-in-production/visualize.py --all --seed 42 --requests 1500
python 06-rag-semantic-search/88-rag-in-production/visualize.py --visualization cache --visualization fallback --no-gif
python -m streamlit run 06-rag-semantic-search/88-rag-in-production/playground.py --server.address=127.0.0.1 --server.fileWatcherType=none --browser.gatherUsageStats=false
```

Open the printed `outputs/<run>/index.html` for all animations, self-contained
Plotly pages, CSVs, sampled traces and provenance. All full runs remain ignored;
the index links the remaining assets locally. Default generation covers all
groups; `--show` opens one index, and `--out` selects a new output directory.
No APIs, credentials, model downloads, FFmpeg or GPU are required. The optional
[playground](playground.py) recomputes arbitrary combinations with the same core.

[visualize.py](visualize.py) orchestrates [paired experiments](visual_experiments.py)
and [rendering](visual_rendering.py); [Pareto controls](pareto_controls.js) enforce
hard constraints before recomputing dominance. Focused [numerical tests](tests/test_visual_core.py),
[real export tests](tests/test_visual_exports.py) and [AppTest](tests/test_playground.py)
cover the reusable visual logic. No dependency file is duplicated in this topic.

In the 1,500-request seed-42 run, versioned exact caching produced 70.33% useful
outcomes versus 61.47% for semantic caching, despite the latter's higher hit rate
and technical availability. A separate short-context golden version retained
95.42% technical availability with 0% useful answers. These are designed synthetic
controls, not production benchmarks. Configurations, denominators, costs,
limitations and interpretation candidates appear in the guide. **Author review
required** before interpreting or publishing the previews.

## Selected preview candidates

These four inspected GIFs total approximately 2.9 MB. Their
[manifest](assets/preview_manifest.json) records hashes, versions and reproduction
commands. Other assets stay in the local gallery. Technical inspection does not
constitute author approval of the interpretations.

**Request lifecycle:** five actual controlled traces show cache bypass, fallback,
retrieval failure and an intentionally unsafe deadline overrun.

![Five trace-driven synthetic production RAG request paths](assets/01_rag_request_lifecycle.gif)

**Cache hit rate:** the valid-hit mixture lowers the mean before it eliminates
the miss-path tail. This construction excludes queue feedback and stale hits.

![Mean and full-distribution latency percentiles as valid cache reuse increases](assets/02_cache_hit_rate_tradeoff.gif)

**Freshness:** an unversioned no-expiry cache retains obsolete provenance after
the source update. The controlled versioned comparison assumes immediate ingestion.

![Stale-answer fractions under five paired cache freshness policies](assets/04_cache_invalidation.gif)

**Continuous evaluation:** shortening context destroys useful outcomes while
technical availability stays high. The gates and Wilson intervals are illustrative.

![Five simulated versions evaluated against the same independent golden workload](assets/12_continuous_evaluation.gif)

## Read and inspect

- [Technical notes and dated execution record](notes.md): equations, simulated
  time, cost assumptions, monitoring, continuous evaluation and limitations.
- [Serving simulator](example.py) and [cache mechanism](from_scratch.py).
- [Tests](tests/test_production.py): TTL boundaries, scope isolation, similarity,
  deadline/fallback behavior, error reuse, version changes, costs and CLI use.
- [Interview questions](interview_questions.md) and [primary references](references.md).

## Takeaways and limits

Cache hit rate measures reuse; it does not establish correctness. TTL bounds
age, while version keys partition incompatible snapshots. A fallback must have
both evidence and remaining time. Monitor request completion separately from
answer coverage, supported correctness and cost per useful outcome.

Service latencies and charges here are **modeled inputs and arithmetic**.
The visual lab's local Python timing is separate. The fixed answer lookup and planted
errors do not implement retrieval, LLM generation, semantic validation, network
cancellation, authentication, concurrent serving or a distributed cache.
Tests establish these educational mechanisms only. **Author review required**
for fixture labels, assumptions and interpretation candidates.

[Module index](../README.md) · [Previous: RAG Chain vs RAG Agent](../87-rag-chain-vs-rag-agent/)
