# Grounding, attribution and traceability

## Evidence support is a separate question

RAG supplies non-parametric evidence alongside the model's learned parameters.
That can help generation, but conditioning a token distribution on context is
not a logical support guarantee:

$$
P_\theta(y\mid q,D)=\prod_{t=1}^{T}P_\theta(y_t\mid q,D,y_{<t}).
$$

High probability under this distribution does not imply $D\models y$.
Retrieval relevance, faithfulness to context, attribution and external factual
correctness require separate evaluation. See the original
[RAG paper](https://arxiv.org/abs/2005.11401) for the parametric/non-parametric
formulation; this lab does not reproduce its models or experiments.

An answer can be faithful but incomplete, or faithful to a false policy.
A correctly named source can contradict the attached statement. Here, C2's
fifteen-day limit conflicts with S1's five-day maximum. The bonus query has
insufficient evidence; the sources do not establish either its truth or falsity.
These relations are annotations, not outputs of TF-IDF.

Before verification, split conjunctions into independently assessable claims.
For example, a start date and a salary need separate evidence. Decomposition
changes the metric denominator and must be reviewed: splitting easy facts into
many claims can conceal a single critical unsupported assertion.

## Metric contract

Let $D$ be exactly the source passages supplied to this evaluation as available
context, $C=\{c_1,\ldots,c_n\}$ the pre-decomposed claims, $A_i$ the **set** of
IDs cited for claim $i$, and $G_i$ its annotated individually sufficient
supporting source IDs. The catalog in the fixture is also the complete baseline
context; the removal control changes $D$. This example does not estimate what
a real retriever supplied to a real generator.

Define $g_i(B)=\mathbb{1}[G_i\cap B\ne\varnothing]$. Then:

$$
F=\frac{1}{n}\sum_{i=1}^{n}g_i(D),\qquad
R_{\mathrm{cite}}=\frac{1}{n}\sum_{i=1}^{n}g_i(A_i\cap D).
$$

The first is faithfulness to available context; the second is claim-level
citation completeness. The broad claim-support formulation follows the
[Ragas faithfulness documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/).
Here support comes from an explicit label table, whereas a semantic evaluator
would need to judge it. Ragas is not installed or called for this study.

With $L=\sum_i |A_i|$, link-level precision and ID validity are:

$$
P_{\mathrm{cite}}=\frac{\sum_i |A_i\cap G_i\cap D|}{L},\qquad
V_{\mathrm{cite}}=\frac{\sum_i |A_i\cap D|}{L}.
$$

Validity means the ID resolves in this **available context**, not that an URL
works, a source is authoritative or a cited sentence entails the claim.
An unavailable but real corpus ID is invalid under this local metric contract.
The metrics are simplified operational definitions, not a reproduction of
[ALCE's evaluation algorithm](https://aclanthology.org/2023.emnlp-main.398/).
ALCE evaluates citation quality alongside answer correctness and fluency;
this lab evaluates neither generated answer correctness nor fluency.

Implementation policies:

- Deduplicate IDs within a claim. The same source cited for two different
  claims counts as two links. Repeating a marker cannot inflate precision.
- Keep unavailable IDs in $L$; dropping them would hide fabricated citations.
- Return `None` for all metrics when there are no claims. With claims but no
  citations, faithfulness still applies and completeness is zero; link precision
  and validity are `None`. Empty context with claims gives zero support.
- Require unique source/claim IDs and exactly one judgment for every claim.
  Reject blank strings, malformed ID containers and contradictory labels for
  the same source/claim pair rather than silently repairing inputs.
- Permit a judgment to name a source absent from $D$: this is how evidence
  removal changes available support without rewriting the annotation.

These assumptions imply $R_{\mathrm{cite}}\le F$ and
$P_{\mathrm{cite}}\le V_{\mathrm{cite}}$ whenever defined. The audit returns
supporting, contradicting and unavailable IDs for inspection. A source without
a positive/negative annotation is unestablished by this fixture, not
automatically a semantically neutral fact in a real domain.

## Individually sufficient versus joint evidence

If one passage names an employee's role and another defines eligibility for
that role, neither may independently establish the final eligibility claim.
The implemented intersection rule cannot score that inference faithfully.
Adding both IDs to $G_i$ would incorrectly mark either passage sufficient.

An extension needs annotated sufficient evidence sets $\mathcal{G}_i$:

$$
g_i(B)=\mathbb{1}[\exists E\in\mathcal{G}_i:E\subseteq B].
$$

Citation precision then needs a separate contribution/redundancy policy. Two
individually neutral citations may be necessary together; a singleton-entailment
rule would penalize both. This extension is conceptual and unimplemented.

Conflict handling is also separate. If one available source supports and
another contradicts a claim, this lab reports support under its existential
rule **and** exposes the conflicting IDs. The mean alone does not establish a
safe answer. A real policy must establish the relevant date, authority, scope
and source permissions, then abstain or escalate unresolved conflicts.

## Traceability and exact quotation

`Source` preserves document ID, version, section and text. Its snapshot hash
binds all those fields using sorted JSON with UTF-8 encoding. `Reference` stores
the source ID, snapshot hash, quote and half-open offsets $[a,b)$ measured in
Python Unicode code points. It is not a byte-offset, UTF-16 or PDF-coordinate
contract; external consumers must translate offsets explicitly.

`audit_reference` checks source resolution, snapshot identity, span bounds and
exact quotation. Altering the quote is detectable even when the source ID and
hash are copied correctly. Changing metadata also invalidates the snapshot.
Hashing evidence that was already forged does not authenticate it. A hash is
an integrity/reproducibility aid, not proof of trustworthy origin.

These checks are separate from citation metrics, which use IDs and labels only.
The example audits full-passage references and an intentionally tampered quote;
it does not parse citations or quotes out of generated prose. Real extraction
can lose negations, footnotes, tables or exceptions. Even a byte-perfect excerpt
needs enough surrounding context to support an assertion.

For a deployed system, retain ingestion/extraction versions, the effective
date, retrieved passage snapshots, prompt/model versions and claim decisions
under appropriate permissions and retention rules. Treat retrieved text as data.
Do not turn source content into executable instructions. This lab has no model
or action boundary and does not implement an access-control system.

## Verification, abstention and risk

Use deterministic checks for IDs, quotes and arithmetic. Reserve language
models, NLI classifiers or human reviewers for semantic questions the checks
cannot resolve. A similarity score is not a calibrated entailment probability.
An NLI model's labels still need domain-specific human evaluation, especially
for quantities, negation, document versions and conflicting sources.

If a verifier releases a subset of claims, evaluate both:

$$
\mathrm{Coverage}=\frac{N_{\mathrm{released}}}{N_{\mathrm{candidate}}},\qquad
\mathrm{SelectiveRisk}=\frac{N_{\mathrm{unsupported,released}}}{N_{\mathrm{released}}}.
$$

No released claims means selective risk is not applicable, not zero. Raising
a support threshold reduces coverage for fixed scores; risk need not decrease
monotonically. Choose a threshold on representative validation labels and
business error costs, then report reserved-test performance. Reject or escalate
critical unsupported claims individually; an average can conceal them. This
analytical lab implements no verifier scores, threshold tuning or release policy.

## Executed diagnostic record

**Execution:** 2026-12-01 at 21:12:38 UTC (18:12:38 America/Sao_Paulo).
The example created local record `grounding-20261201T211238965401Z.json` in
ignored `outputs/`. The public summary below preserves the result without
linking a private generated artifact. New executions create separate records.

**Configuration:** Python 3.11.14, scikit-learn 1.9.1, NumPy 2.4.6.
Three synthetic passages, four prewritten claims,
AI-assisted support/contradiction labels, no random sampling. Source-only default
`TfidfVectorizer`, cosine scores, stable source-order ties; no score threshold.
Fixture SHA-256:
`36ade387bc1b22617b30b83c71bd8cd63f80d04b8a0f60aa28dca0abb60bd014`.
The JSON also contains complete inputs and SHA-256 hashes of both Python modules.

| Control | Faithfulness | Citation completeness | Citation precision | Citation validity |
|---|---:|---:|---:|---:|
| Baseline | 3/4 = 0.75 | 2/4 = 0.50 | 2/5 = 0.40 | 4/5 = 0.80 |
| Add S2, S3, S404 to C1 | 3/4 = 0.75 | 2/4 = 0.50 | 2/8 = 0.25 | 6/8 = 0.75 |
| Remove S2, keep claims/citations | 2/4 = 0.50 | 2/4 = 0.50 | 2/5 = 0.40 | 4/5 = 0.80 |

1. **Hypothesis:** resolving citation IDs can overstate support. **Result:**
   baseline validity is 0.80 versus precision 0.40; C2 cites a real but
   contradicting source and C4 includes an irrelevant real source.
   **Interpretation candidate — author review required:** source existence and
   annotated support are measurably different here. **Limitation:** labels were
   designed with the fixture; no empirical semantic-verifier accuracy is measured.
2. **Hypothesis:** unrelated/unavailable citations dilute useful links.
   **Result:** three additions to C1 lower precision to 0.25 while support and
   completeness stay fixed. **Interpretation candidate — author review required:**
   citation quantity cannot substitute for attribution quality in this control.
   **Limitation:** a deterministic intervention, not observed model behavior.
3. **Hypothesis:** removing required context reduces support. **Result:**
   removing S2 makes C3 unsupported in the available context; faithfulness
   falls to 0.50. Completeness stays 0.50 because C3 was uncited already.
   **Interpretation candidate — author review required:** context support and
   citation completeness react differently to evidence removal.
   **Limitation:** available context is changed explicitly, without retriever failure.
4. **Hypothesis:** contradiction can retain high lexical similarity.
   **Result:** S1 ranks first for the exact five-day claim (1.0000), contradictory
   fifteen-day claim (0.9394), and unestablished bonus query (0.5866).
   **Interpretation candidate — author review required:** top lexical overlap is
   insufficient to distinguish support, contradiction and missing evidence here.
   **Limitation:** three designed English queries; no dense, NLI or LLM comparison.
   The word `fifteen` is absent from the source-fitted vocabulary and is ignored
   at query transformation; the score also reflects that lexical limitation.
5. **Hypothesis:** deterministic quote audits detect tampering. **Result:**
   three original references pass; replacing S1's quote with C2 yields
   `quote_mismatch`. **Interpretation candidate — author review required:** exact
   integrity checks catch this mutation. **Limitation:** the audit does not
   establish authenticity, entailment, temporal applicability or complete context.

These are new executed diagnostics. The source material's analytical expectations
were not historical executions, and no earlier experiment record was overwritten.
No author conclusions, hallucination reduction, model calibration or service
performance are inferred from these synthetic results.

**Local validation on 2026-12-01:** the scoped repository runner passed 28 tests
in one isolated test file (pytest 9.2.0), including the real offline CLI and
temporary records. Repository syntax parsing passed for 646 Python files;
internal-link checks passed for 2,472 links across 389 Markdown files after
navigation updates. Offline dependency checking reported 103 compatible
installed packages, and `git diff --check` passed. These checks do not execute
the full curriculum, render Markdown on GitHub or review the interpretations.

## Proposed extensions — not executed

- Add human-annotated paraphrases, negations and number/date changes; measure a
  real semantic verifier on reserved examples independently of similarity scores.
- Add complementary evidence sets and label necessary versus redundant citations.
- Introduce dated conflicting policies and evaluate explicit as-of filtering.
- Compare verifier thresholds using coverage, selective risk and critical-claim
  failures on separate validation/test sets.

These require additional implementation and review. No outcomes are claimed.

## Separately authorized visual follow-up

The [visual learning laboratory](VISUAL_LAB.md) now implements synthetic temporal
metadata, simulated verifier scores, threshold/coverage/risk exploration and
scripted answer policies. These are new experiments with separate timestamped
records and a different visual baseline; the dated analytical record above
remains unchanged. Real NLI calibration and joint-evidence inference remain
unexecuted extensions. Consult the visual guide for measured versus simulated
values, current optional-inference status and author-review requirements.
