# Day 82 — RAG Chunking Strategies

**Can a retrievable fragment preserve the rule, its condition and its exception?**
Chunking defines the unit represented in an index. It also affects what can fit
in a generation context: a precise child hit can lead to a larger parent, while
overlapping hits can spend the budget repeating the same source words.

This study separates retrieval granularity, context granularity and evidence
coverage. The analytical example uses **four authored synthetic documents about fictional policies**,
five answerable diagnostic questions and one unsupported question. There is no
external dataset, dense model, LLM, network call or managed retrieval service in
that analytical path.

## Analytical implementation

| Strategy | Indexed unit | Context unit and trade-off |
|---|---|---|
| Fixed windows | 8, 16 or 32 whitespace words | Same window; size controls fragmentation and distractors |
| Sliding windows | 8 words / 4 overlap; 16 words / 4 overlap | Same windows; redundancy consumes the body-word budget |
| Structure-aware | Paragraphs with a hard word cap | Same units; depends on correct source structure |
| Parent-child | 8-word children within paragraphs | Unique full paragraphs, ranked by first child hit; expansion can exceed the budget |
| Similarity boundaries | Adjacent sentence TF-IDF distance, two thresholds, hard size caps | Lexical approximation of the semantic-chunking mechanism; no learned semantics |

Recursive splitting, dense semantic boundaries, metadata enrichment of embedding
inputs, layout parsing and cross-reference resolution are explained in the
[notes](notes.md); they are not framework integrations in this example.
The implementation is educational, not a production splitter replacement.

TF-IDF is fitted **once on the original documents**, then reused for every
sentence, chunk and query. Vocabulary and IDF therefore stay constant across
strategies. Search uses exact cosine, positive scores, deterministic ties and
the same top-k. The context packer deduplicates identical units, skips units
that do not fit and admits later units in rank order. Partial overlaps remain
and are charged in full. All strategies receive the same maximum context
budget, although actual utilization can differ.

Chunks carry source URI, document ID, version, half-open source **word** offsets,
content-sensitive IDs and parent references when applicable. These enable
provenance and expansion checks; they do not implement access control or
establish factual support. Words are not model tokens. Headers, instructions,
special tokens and the response reserve are outside this teaching budget.

## Run from the repository root

Use Python 3.11+ and the canonical dependencies in
[pyproject.toml](../../pyproject.toml). In a new isolated environment, install
`python -m pip install -e ".[dev]"`. No extra framework is required.

```powershell
python 06-rag-semantic-search/82-rag-chunking-strategies/example.py
python 06-rag-semantic-search/82-rag-chunking-strategies/example.py --top-k 1
python 06-rag-semantic-search/82-rag-chunking-strategies/example.py --context-words 24
python 06-rag-semantic-search/82-rag-chunking-strategies/from_scratch.py
```

Preserve a fresh full record with a unique filename:

```powershell
python 06-rag-semantic-search/82-rag-chunking-strategies/example.py --output 06-rag-semantic-search/82-rag-chunking-strategies/outputs/my-run.json
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/82-rag-chunking-strategies
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The JSON includes configuration, versions, source hashes, corpus, questions,
gold positions, scored hits, selected context, budget exclusions and per-stage
metrics. Existing files are never overwritten. Generated JSON stays ignored;
the small intentional public evidence summary is in the dated notes.

## Reading and inspecting the study

- [example.py](example.py): controlled comparison and source-position evaluation.
- [from_scratch.py](from_scratch.py): stopping-safe windows and adjacent-vector boundary grouping, with an authored-vector demo.
- [tests/test_chunking.py](tests/test_chunking.py): coverage, arithmetic, cosine agreement, provenance, expansion, budget and CLI checks.
- [notes.md](notes.md): derivations, semantic/structural distinctions, metadata decisions, dated execution evidence and limitations.
- [interview_questions.md](interview_questions.md): diagnosis and design trade-offs.
- [references.md](references.md): original research and supplier documentation.

## Interactive visual learning laboratory

The separate [visual lab guide](VISUAL_LAB.md) adds thirteen connected experiment
groups, a larger **nine-document synthetic corpus**, metadata/authorization
simulations and optional pinned CPU dense encoding. Its 8,550 source words and
ten questions are distinct from the original analytical experiment below.
The default visual run works offline with document-fitted TF-IDF. GIFs, PNGs,
self-contained Plotly HTMLs and CSV measurements come from shared calculations.

```powershell
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --all --quick
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --animation parent-child
python -m streamlit run 06-rag-semantic-search/82-rag-chunking-strategies/chunking_dashboard.py --server.address=127.0.0.1 --server.fileWatcherType=none --browser.gatherUsageStats=false
```

- [visualize_chunking.py](visualize_chunking.py): standalone generator with bounded quick/full rendering and individual groups.
- [chunking_lab.py](chunking_lab.py): shared corpus, recursive/structural/similarity splitting, metadata, retrieval, expansion and measurement core; reuses the analytical position metrics and packer.
- [chunking_dashboard.py](chunking_dashboard.py): optional local controls for chunking, queries, eligibility, representation and context.
- [Visual numerical tests](tests/test_visual_core.py), [temporary export tests](tests/test_visual_exports.py) and [dashboard tests](tests/test_visual_app.py).

Full generated galleries and CSV/JSON records remain ignored. The guide
documents actual executions, selected previews and browser-validation scope.
Dense long texts use checked token subwindows and mean pooling; they are not
silently truncated. Their results do not establish real-world relevance,
answer quality or production behavior. Interpretation review remains pending.

Three inspected preview candidates (full galleries stay local):

![Actual sliding windows, overlap and source-word indexing overhead](assets/01_sliding_window.gif)

![Child-only evidence compared with deduplicated parent-expanded context](assets/07_parent_child_retrieval.gif)

![Executed size-overlap sweep with a shared 160-word context cap](assets/10_chunking_heatmaps.png)

The [preview manifest](assets/preview_manifest.json) records source run, sizes
and SHA-256 hashes. These technical inspections do not approve interpretations
on the author's behalf.

At the initial 40-word budget and top-k 3, every strategy covers all five
answerable gold annotations. This is a saturated synthetic diagnostic, not
evidence of equivalent retrieval quality on real documents. The notes preserve
the initial run and separate the subsequent top-k and budget controls.
**Author review required** for gold annotations, fairness, interpretation
candidates and any broader conclusion. No answer-quality or latency benchmark
was executed.

Retrieval and context units can differ, but expansion cannot guarantee that the
needed exception survives the budget. Compare evidence positions independently
of chunk IDs, count repeated context, and inspect omissions before changing an
LLM. Continue from [Day 81](../81-rag-architecture/) or return to the
[module index](../README.md).
