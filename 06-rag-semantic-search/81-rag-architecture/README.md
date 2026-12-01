# Day 81 — RAG Architecture I

How does a document become evidence in an answer, and where can that evidence
be lost? This study connects ingestion, chunking, representation, indexing,
retrieval, context assembly and the generation boundary. Each stage has an
inspectable responsibility, so a fluent answer cannot conceal a retrieval failure.

The executable baseline uses **four synthetic documents about fictional
services**, corpus-fitted sparse TF-IDF and exact cosine search. It prepares an
augmented prompt offline. An optional deterministic **extractive demo** quotes
the selected passages with their IDs; it performs no language-model generation
or semantic answer validation. No credentials, downloads or new dependencies
are needed beyond the repository runtime.

## Responsibilities and implementation

| Stage | Implemented behavior | Boundary |
|---|---|---|
| Ingestion | Validated in-memory documents with ID, source and version | No PDF parsing or OCR |
| Chunking | Sliding whitespace-word windows, final partial window, source offsets and content-sensitive IDs | Words are not model tokens; document structure is ignored |
| Representation | TF-IDF fitted on chunks; queries transformed with the same vocabulary | Sparse lexical vectors, not learned dense embeddings |
| Indexing | Fixed in-memory sparse matrix and ordered chunk records | No database, ANN index or persistence |
| Retrieval | Exact cosine, positive scores, stable ties and top-k chunks | Positive overlap does not establish relevance |
| Context | Exact text deduplication and whole-chunk packing under a body-word budget | Partial overlaps remain; headers and instructions need a separate real token budget |
| Generation boundary | Inspectable JSON evidence payload and cited extractive substitute | No executed LLM, provider integration or hallucination evaluation |

Offline preparation runs when the corpus changes; online search transforms the
question against that prepared representation. The example creates its small
index at process startup and reuses it across evaluation queries. A real system
would also need versioned snapshots, updates, deletion and access enforcement.

## Run from the repository root

Use stable Python 3.11+ and the canonical dependencies in
[pyproject.toml](../../pyproject.toml). For a new isolated environment:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/81-rag-architecture/example.py
python 06-rag-semantic-search/81-rag-architecture/example.py --extractive-demo
python 06-rag-semantic-search/81-rag-architecture/example.py --query "zebras gallop across savannahs" --extractive-demo
python 06-rag-semantic-search/81-rag-architecture/from_scratch.py
```

Configure chunking, retrieval and context selection independently:

```powershell
python 06-rag-semantic-search/81-rag-architecture/example.py --chunk-size 8 --overlap 4 --top-k 3 --context-words 48
python 06-rag-semantic-search/81-rag-architecture/example.py --evaluate --chunk-size 18 --overlap 4 --top-k 3 --context-words 48 --output 06-rag-semantic-search/81-rag-architecture/outputs/my-run.json
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/81-rag-architecture
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

`--evaluate` evaluates the chosen configuration on six authored diagnostic
queries: four answerable, one with unseen vocabulary, and one unsupported
question that shares a corpus term. Output JSON includes configuration, versions,
scores, source IDs, required evidence spans and per-stage coverage. It refuses
to overwrite an existing record. `outputs/` remains ignored; choose a new run
name for each execution. Blank queries and invalid parameters fail explicitly.

## Files and evidence

- [example.py](example.py): document-to-prompt pipeline, extractive substitute and diagnostic evaluation.
- [from_scratch.py](from_scratch.py): exact cosine ranking on authored vectors, with explicit zero-vector behavior.
- [tests/test_rag_architecture.py](tests/test_rag_architecture.py): coverage/offset invariants, independent cosine agreement, context selection, provenance and CLI checks.
- [notes.md](notes.md): mathematical assumptions, architectural choices, limitations, dated execution record and proposed extensions.
- [interview_questions.md](interview_questions.md): diagnosis and system-design questions.
- [references.md](references.md): original research and implementation documentation.

The dated record in the notes distinguishes finding the right source from
preserving an exact evidence span. These probes are **synthetic diagnostics**,
not a relevance benchmark, answer-quality score or production result.
**Author review required** for interpretation candidates and conclusions.

## What to carry forward

The separately requested [local visual laboratory](VISUAL_LAB.md) adds a shared
16-document corpus, eight-section dashboard and reproducible visual/experiment
generator. Its source files are prepared for author review; generated artifacts
remain ignored and publication has not been approved. Its annotation-aware
simulator and evidence-word coverage are distinct from this analytical baseline.
See the guide for commands, test scope and executed visual-run records.
The entry points are [rag_architecture_visualizations.py](rag_architecture_visualizations.py)
and [app.py](app.py), with separate [computational tests](tests/test_visual_core.py),
[temporary export/CSV tests](tests/test_visual_exports.py) and
[dashboard tests](tests/test_visual_app.py).

RAG uses retrieval to supply external evidence to generation; a vector database
is optional infrastructure. A correct source ID can still point to an incomplete
passage, and a retrieved passage can still be dropped during context assembly.
Diagnose those stages independently before attributing a failure to the LLM.

An emitted citation ID establishes provenance only. Supporting the question,
entailing a claim and being current and authorized require separate checks.
The extractive substitute can quote irrelevant evidence when lexical overlap
is misleading. Dense retrieval, actual LLM generation and oracle-context answer
evaluation remain proposed extensions; see the earlier
[embedding study](../78-modern-embeddings/) for an executed dense representation
example with its own scope and evidence.
