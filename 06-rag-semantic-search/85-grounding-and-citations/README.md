# Day 85 — Grounding and Citations

Can a response cite real sources and still make unsupported claims? This study
separates **grounding** (support from available evidence), **attribution**
(claim-to-source links), **citation validity** (an ID resolves in the supplied
context), and **traceability** (reconstructing the exact source snapshot).
Factual correctness also depends on whether the source is accurate, current
and applicable. A faithful quotation can reproduce an incorrect source.

These distinctions matter when a reader needs to inspect the evidence behind
an answer. Retrieval and reranking identify potentially useful passages;
neither establishes that a particular statement follows from them.

## What the executable example does

The fixture contains three **synthetic English passages** from a fictional HR
policy and four hand-written candidate claims. The rules and deadlines are
invented; they are not employment guidance or a public dataset.

| Claim | Synthetic annotation | Citation behavior |
|---|---|---|
| C1: carry over at most five days | Supported by S1 | Cites S1 |
| C2: carry over at most fifteen days | Contradicted by S1 | Cites S1 anyway |
| C3: probation lasts 90 days | Supported by S2 | No citation |
| C4: remote work two days a week | Supported by S3 | Cites S3, irrelevant S1, unavailable S404 |

The example scores claim texts against source-only TF-IDF, aggregates **explicit
AI-assisted synthetic annotations**, adds irrelevant citations as a control,
and removes S2 as a separate control. An independent quote-integrity check
binds exact character spans to source metadata and text with SHA-256.

The metric evaluator receives annotations; the retriever does not. There is
no automatic claim extraction, entailment classifier, LLM generation, model
download, API call or production benchmark. `from_scratch.py` is an educational
metric implementation, not a replacement for a semantic evaluation system.

## Run from the repository root

Use stable Python 3.11+ and the existing base dependencies plus the test extra:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/85-grounding-and-citations/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/85-grounding-and-citations
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Installation is needed only if dependencies are missing. Ordinary execution is
offline. The example works from other working directories when invoked by its
absolute path. `--output-dir PATH` changes the destination for its dated JSON
record; the default is the topic's ignored `outputs/` directory.

Records preserve source snapshots, claims, labels, metric counts, settings,
rankings, provenance checks, package versions, fixture/code hashes, hypotheses,
interpretation candidates and limitations. Each run creates a new file.
Analytical records remain separate from the visual runs and preview candidates below.

## Observed diagnostic, 2026-12-01

The baseline execution produced faithfulness **3/4**, citation completeness
**2/4**, citation precision **2/5**, and citation validity **4/5**. The contradictory
C2 still ranked S1 first with TF-IDF cosine **0.9394**. This score measures lexical
overlap, not the probability of support. These are fixture diagnostics, not
measured hallucination rates of an LLM.

Adding three citations to C1 reduced precision to **2/8**, with support unchanged.
Removing S2 reduced faithfulness to **2/4**; citation completeness stayed at
**2/4** because the probation claim was already uncited. The full hypotheses,
configuration, results and limits are in the [dated record](notes.md#executed-diagnostic-record).
All annotations and interpretation candidates require **author review**.

## Files and reading path

- [notes.md](notes.md): metric definitions, assumptions, joint-evidence limits,
  provenance, abstention and executed versus proposed experiments.
- [example.py](example.py): actual offline TF-IDF scoring and controlled diagnostics.
- [from_scratch.py](from_scratch.py): annotation-based metrics, source snapshots
  and exact quote audits using only the Python standard library.
- [tests/test_grounding.py](tests/test_grounding.py): independent count/subset
  oracles, invalid inputs, Unicode spans, real retrieval and temporary CLI records.
- [interview_questions.md](interview_questions.md): support, citation quality,
  source conflicts and verifier evaluation.
- [references.md](references.md): primary research and official documentation.

## Interactive visual learning laboratory

The separate [visual guide](VISUAL_LAB.md) explains nine connected experiments:
measured 3D representations, similarity/support heatmaps, ten-step attribution,
metric interventions, verifier thresholds, temporal conflicts, a twelve-stage
RAG simulation, evidence removal and configurable business-risk weights.
Each HTML bundles Plotly and works directly from disk.

```powershell
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --smoke-test
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment threshold --no-gif
```

Open `index.html` in the new timestamped directory under `outputs/visual-lab/`.
Use category filters, claim/intervention selectors, step/threshold sliders,
reference-date/scope controls, answer policies and editable risk weights.
Outputs include seven Pillow GIFs, nine 160-DPI PNGs, ten local HTMLs, two CSV
diagnostics, a complete run record and a manifest. The core needs no downloaded
model, paid service or API key. Optional local-only MiniLM/NLI flags and their
explicit missing-model behavior are documented in the guide.

The visual baseline follows the new request: C4 cites S3/S2/S9. It does not
modify the analytical S3/S1/S404 fixture above. Both produce the baseline
metrics, but context removal affects their ID-validity counts differently.
The expanded fixture contains seven sources and fourteen claims with explicit
AI-assisted annotations. Simulated confidence scores are labeled separately
from actual TF-IDF measurements and optional pretrained model inference.

The visual metric engine reuses the first-principles definitions in
[notes.md](notes.md#metric-contract). The guide defines weighted faithfulness,
coverage, selective risk, false acceptance and authoritative-KB versus
available-context ID validity. A positive support score does not resolve
source conflicts or establish source authority.

Four deliberately selected preview candidates show different mechanisms:

![Measured lexical similarity can be high for contradictory claims](assets/02_similarity_heatmap.png)

![Scripted citation validation, repair and withholding with stable node positions](assets/03_claim_evidence_graph.gif)

![Calculated metrics change under independent citation and evidence interventions](assets/04_grounding_metrics_evolution.gif)

![Synthetic verifier scores produce a non-monotone empirical risk-coverage curve](assets/05_risk_coverage_curve.png)

All full galleries, intermediate exports and raw run records remain ignored.
The [preview manifest](assets/preview_manifest.json) records the selected files'
hashes and origins. See the [visual guide](VISUAL_LAB.md) for executed observations,
reproducibility details, browser-validation boundaries and limitations.
Preview selection and passing checks do not approve interpretations for the author.

The implementation separates [shared fixtures](synthetic_data.py),
[calculations](visual_core.py), [rendering](visual_render.py),
[offline controls](visual_controls.js), [optional local inference](local_inference.py)
and the [entry point](visualize.py). [Numerical tests](tests/test_visual_core.py)
and [real temporary exports](tests/test_visual_exports.py) cover those paths.

## Takeaways and boundaries

Resolving an ID, matching a quotation and establishing semantic support answer
different questions. Missing support is not proof that a claim is false.
An exact quotation can omit an exception, and a valid snapshot hash establishes
neither source authenticity nor applicability.

These metrics assume pre-decomposed claims and individually sufficient sources.
Repeated citations are deduplicated per claim; unavailable citations remain in
the denominator. Zero-denominator metrics are `None` (not applicable). Conflicting
sources remain visible in audit rows but are not resolved by the averages.
The analytical scripts have no freshness/permission policy, joint-evidence
inference, calibrated verifier or automated release decision. The visual lab
adds synthetic temporal filtering and explicitly scripted policies; it does
not validate these for a deployed system. Implementation and local validation
remain separate from author interpretation review and production evidence.

[Previous: Reranking](../84-reranking/) · [Module index](../README.md) ·
[Roadmap](../../ROADMAP.md)
