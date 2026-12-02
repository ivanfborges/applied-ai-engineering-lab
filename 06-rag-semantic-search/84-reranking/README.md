# Day 84 — Reranking

When useful evidence reaches the candidate pool, what determines whether it
survives into the final context? This study separates relevance scoring with
a cross-encoder, diversity selection with Maximal Marginal Relevance (MMR),
and query-dependent extractive compression. These stages solve different
problems; none guarantees factual correctness or a better generated answer.

The executable pipeline uses eight **synthetic English documents** about
fictional administrative procedures and two queries with explicit fixture grades. The
procedural deadlines are invented, not legal rules. TF-IDF supplies a small,
exact first-stage baseline so the second-stage behavior is easy to inspect.
No legal corpus, commercial API, GPU or LLM is used.

## What runs

1. Retrieve candidates with TF-IDF cosine, using stable corpus-order ties.
2. Jointly score each query/passage with the pinned CPU
   `cross-encoder/ms-marco-MiniLM-L6-v2`; retain raw, uncalibrated logits.
3. Compare the initial and reranked order at a common final cutoff. Recall
   uses the full relevant-document set; nDCG uses the full judged universe.
4. Select context using greedy MMR, with within-pool min-max logits for
   relevance and TF-IDF cosine for redundancy. This scaling is a demonstration
   policy, not calibration; changing the pool changes its scale.
5. Retain whole sentences by lexical overlap within a shared whitespace-word
   budget. Preserve document IDs and exact character offsets, and measure
   retention of designated source intervals, including a qualification.

The diagnostic grid covers candidate depths 2/5/8, final cutoff 3, MMR weights
0/0.5/1 and word budgets 25/60: 36 configurations. At depth 2 the output has at
most two documents. Duplicate passages deliberately expose the distinction
between document-level relevance and distinct evidence. Source-interval
coverage tracks designated sources; it does not recognize equivalent wording
in another source or assess entailment.

## Run from the repository root

Use stable Python 3.11+ and the canonical dependency extra:

```powershell
python -m pip install -e ".[dev,embeddings]"
# Explicit network preparation: the full topic suite needs both pinned models.
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/84-reranking/example.py --prepare-model
# Ordinary inference is local-only and never downloads missing files.
python 06-rag-semantic-search/84-reranking/example.py
python 06-rag-semantic-search/84-reranking/from_scratch.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/84-reranking
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The model revision is `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
For analytical-only iteration, select
`tests --scope 06-rag-semantic-search/84-reranking/tests/test_reranking.py`;
that file needs the reranker, not the additional Day 78 bi-encoder used by visual
integration tests. Preparing resources is an explicit online step; routine tests
are local-only. Preparing Day 78 alone does not prepare the cross-encoder.
The default cache is shared with Day 78 under
`06-rag-semantic-search/78-modern-embeddings/outputs/model-cache`.
Use the same `--model-cache PATH` on preparation and execution to isolate it.
Missing or incomplete snapshots raise an explicit error. The model is loaded
from the resolved local snapshot with remote code disabled and no auth token.
Pairs over 512 tokenizer tokens, including special tokens, are rejected before
inference rather than silently truncated. No model training occurs.

Execution prints a short summary and writes a new timestamped JSON record under
`outputs/`; `--output-dir PATH` changes that directory. Records contain the
input hash, inputs/qrels, versions, settings, candidate scores, rankings,
selected source spans, hypotheses and interpretation status. Outputs and model
weights remain ignored; no asset preview is selected for this analytical study.

## Files and reading path

- [example.py](example.py): actual pretrained reranker and stage diagnostics.
- [from_scratch.py](from_scratch.py): incremental MMR, graded metrics and
  provenance-preserving lexical extraction. Educational implementations,
  not replacements for search or NLP libraries.
- [tests/test_reranking.py](tests/test_reranking.py): independent numerical
  oracles, budget/source checks, length guard and real cached CPU integration.
  The model must be prepared explicitly; integration is required and does not skip.
- [notes.md](notes.md): equations, assumptions, failure modes and dated evidence.
- [interview_questions.md](interview_questions.md): candidate ceilings,
  diversity, score scales and evidence preservation.
- [references.md](references.md): primary papers and official API/model sources.

## Interactive visual laboratory

The separate [visual guide](VISUAL_LAB.md) connects twelve learning surfaces:
embedding geometry, independent/joint encoders, token attention, moving ranks,
3D MMR traces, lambda sweeps, candidate ceilings, metrics, evidence compression,
hard negatives, local timing and final context admission. Its **60-document,
four-query synthetic fixture** is distinct from the eight-document analytical
experiment above; the earlier dated record remains unchanged.

```powershell
# No neural downloads or paid APIs:
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode synthetic --all
# Optional pinned, locally cached CPU models, including dense retrieval:
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode model --all --device cpu --dense
```

Open `index.html` in the new timestamped directory under `outputs/visual-lab/`.
It bundles Plotly and works locally without a server. Controls change query,
candidate depth, final k, lambda, context budget, selection step, attention
layer/head/direction and document. Individual PNG/GIF/HTML/CSV artifacts are
regenerable outputs, not automatically public assets.

The implementation separates [fixture data](lab_data.py),
[calculations and real inference](lab_core.py), [rendering](lab_render.py),
[offline controls](lab_controls.js) and the [single entry point](visualization_lab.py).
[Numerical/model tests](tests/test_visual_lab.py) and
[temporary export tests](tests/test_visual_exports.py) protect these paths.
Model attention, when available, is explicitly distinguished from synthetic
interaction schematics. Synthetic scores are designed fixture values, not
learned relevance. Measured local stage latency does not establish service SLAs.

Preview selection and executed visual results are documented separately in the
[visual guide](VISUAL_LAB.md); author interpretation review remains pending.

Five [preview candidates and their hashes](assets/preview_manifest.json) were
selected deliberately. The ranking animation below uses **actual pinned CPU
dense/cross-encoder inference on fictional text**; hard negatives are allowed
to remain near the top. The compression animation uses **offline TF-IDF sentence
scoring** to expose missing conditions. Neither is generated-answer evaluation.

![Actual model reranking with stable IDs and computed rank changes](assets/04_reranking_animation.gif)

![Synthetic sentence extraction can remove a required qualification](assets/09_contextual_compression.gif)

Explore the [offline interactive MMR geometry](assets/05_mmr_3d_interactive.html)
by downloading the HTML and opening it in a browser; GitHub displays HTML source.
It includes Plotly, controls for K/k/lambda and stepwise candidate objectives.
The [101-lambda relevance/diversity sweep](assets/06_mmr_relevance_diversity.png)
and [fixed-k recall ceiling animation](assets/07_candidate_recall_ceiling.gif)
answer complementary questions. Full galleries, raw timing tables and intermediate
exports remain ignored. These selected previews still require author review.

## Boundaries and takeaways

A reranker can raise recall at a smaller final cutoff; reordering cannot raise
recall over its entire candidate set. MMR may prefer an irrelevant but novel
passage, especially at low relevance weight. Lexical extraction can remove a
negation or exception with little query-word overlap even when the budget is
large. Compression rate alone is therefore insufficient.

The AI-assisted fixture grades require author review; they are not independently
human-annotated judgments. The two queries are diagnostic cases, not a held-out benchmark. No
ranking parameters are selected from their outcomes. There is no production
latency measurement, answer-generation evaluation, multilingual comparison,
factual verification or evaluation of legal applicability. The English MS MARCO
model is an educational choice, not a validated Brazilian legal reranker.

**Implementation, local validation and author interpretation review are separate.**
All interpretation candidates in the [dated record](notes.md#executed-diagnostic-record)
require author review.

[Previous: Retrieval Strategies](../83-retrieval-strategies/) ·
[Module index](../README.md) · [Roadmap](../../ROADMAP.md)
