# Day 86 — RAG Evaluation

How can an answer be fully grounded and still fail the user? This study separates
retrieval coverage, ranking, generated-claim support, answer relevance and
completeness. These distinctions help diagnose whether to inspect retrieval,
context construction, generation or the evaluator itself.

**Implementation:** deterministic offline replay of synthetic annotated cases.
**Interpretations and annotations:** author review required. No LLM, automatic
entailment model, measured RAG system or production benchmark is included.

| Dimension | Implemented measurement | Boundary |
|---|---|---|
| Context precision | AP-style precision at relevant ranks, normalized by relevant items retrieved | Can equal 1 while required evidence is missing; differs from full-gold AP |
| Context recall | Relevant-ID recall and required-claim evidence coverage | Redundant sources make the two denominators disagree |
| Faithfulness | Fraction of supplied answer claims supported by supplied context annotations | Source support does not establish current factual correctness |
| Answer relevance | TF-IDF similarity to manually authored reverse questions | Lexical diagnostic, not semantic relevance, Ragas or a calibrated score |
| Completeness | Fraction of normalized required claim IDs appearing in the answer | Does not penalize extra false claims; not a correctness metric |
| Abstention | Declared abstention matches the fixture's answerability policy | Does not inspect refusal wording or prove safe behavior |

The [golden dataset](data/golden_dataset.jsonl) contains three fictional questions:
a policy requiring two facts, a warranty contradiction and an unanswerable bonus
question. Twelve [response scenarios](data/responses.jsonl) isolate ranking,
missing evidence, omitted answer facts, unrelated but supported content,
unsupported additions, stale sources, equivalent evidence and abstention errors.
These AI-assisted fixtures are inspectable teaching labels, not expert-validated
ground truth or held-out evaluation data.

## Run from the repository root

Python 3.11+ and the repository's base scikit-learn dependency are sufficient
for the analytical example. The full topic suite also requires **Node.js on
PATH** for Python/JavaScript numerical parity; it is not supplied by pip.
Use the root dependency contract; no new Python extra or framework is required.

```powershell
python -m pip install -e ".[dev]"
node --version  # Required for the full topic suite below.
python 06-rag-semantic-search/86-rag-evaluation/from_scratch.py
python 06-rag-semantic-search/86-rag-evaluation/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/86-rag-evaluation
```

For lightweight analytical-only checks without Node, use
`python scripts/validate_repo.py tests --scope 06-rag-semantic-search/86-rag-evaluation/tests/test_evaluation.py`.
That is a partial validation, not a substitute for visual parity/export checks.

The example resolves data relative to its own file and writes a new UTC-dated
JSON report under ignored `outputs/`; `--output-dir PATH` selects another
destination. Each record includes input/code hashes, versions, per-claim labels,
per-scenario metrics, defined counts, hypothesis, configuration, interpretation
candidate and limitations. Existing records are preserved. JSON `null` denotes
undefined metrics; the printed output calls them `undefined`.

## Inspect the implementation

- [from_scratch.py](from_scratch.py): small metric functions, explicit denominator
  policies, input validation and support/contradiction/insufficient labels.
- [example.py](example.py): fixture validation, source-fitted lexical proxy,
  scenario replay and dated reports.
- [data/corpus.json](data/corpus.json): fictional source texts, normalized claims
  and explicit evidence annotations; no downloaded dataset.
- [notes.md](notes.md): formulas, golden-set design, evaluation pitfalls,
  interview prompts and dated execution evidence.
- [tests/test_evaluation.py](tests/test_evaluation.py): manual oracles, ranking
  permutations, nested-recall invariants, scenario controls and actual CLI checks.
- [references.md](references.md): primary definitions and the Ragas paper.

Read the [dated results](notes.md#executed-synthetic-diagnostic) separately from
the proposed extensions. A high context precision score can coexist with missing
facts; faithfulness can coexist with stale or irrelevant answers. Neither tests
nor these deliberately constructed scenarios approve the author's conclusions.

## Separate visual learning laboratory

The [visual laboratory guide](VISUAL_LAB.md) connects thirteen experiment groups:
stage-by-stage pipeline traces, claim grounding, controlled/lexical 3D relevance,
rank contributions, redundant evidence, K/token trade-offs, answer completeness,
failure diagnosis, custom aggregate surfaces, golden-set coverage, paired
uncertainty, evaluator calibration simulation and illustrative release gates.

```powershell
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --all
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --experiment retrieval
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --list-experiments
```

Open the printed local gallery path. It includes standalone offline HTML controls,
GIF mechanism animations and PNG figures; nothing opens automatically. The visual
dataset has 168 synthetic cases with whole-domain splits and fixed annotated A/B
outputs. Geometry, measured lexical similarities, annotation-derived metrics and
simulated judge errors are labeled separately. No LLM or semantic judge ran.

The implementation is split across [visual_core.py](visual_core.py),
[visual_render.py](visual_render.py), [visual_controls.js](visual_controls.js)
and [visualize.py](visualize.py), with [numerical/parity tests](tests/test_visual_core.py)
and [temporary real-export tests](tests/test_visual_exports.py). The analytical
and visual records remain separate; annotation and interpretation review remain
pending. Full galleries and datasets are regenerable ignored outputs.

### Selected preview candidates

These five deliberately allowlisted files received technical inspection;
annotation and interpretation approval remain pending. The
[preview manifest](assets/preview_manifest.json) records their exact hashes,
sizes and provenance. The [guide](VISUAL_LAB.md#outputs-and-publication-boundary)
explains the selection and pipeline GIF size exception.

![Scripted RAG pipeline revealing evidence, answers and claim labels at each stage](assets/rag_evaluation_pipeline.gif)

![Annotation-derived metric profiles showing independent failure dimensions](assets/rag_failure_diagnosis_heatmap.png)

Explore the focused animations for [atomic claim grounding](assets/faithfulness_claim_grounding.gif),
[rank contributions during reranking](assets/context_precision_reranking.gif)
and [nested retrieval depth versus evidence and tokens](assets/top_k_tradeoff.gif).
