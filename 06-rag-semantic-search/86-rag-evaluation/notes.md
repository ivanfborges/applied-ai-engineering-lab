# RAG evaluation: denominators, evidence and diagnosis

## Separate the questions

For a question $q$, retrieval supplies an ordered context $C_K$ and generation
produces an answer $a$. Evaluate the actual context supplied to generation after
filtering, truncation and compression, as well as retrieval candidates when
diagnosing losses between stages. A correct answer from parametric knowledge can
be unsupported by $C_K$. A faithful answer can reproduce an obsolete document.

This implementation replays fixed IDs and answer annotations. It does not run
retrieval, compression, answer generation, claim extraction or semantic inference.
The answer text is retained for inspection; scores use the supplied normalized
claim IDs. Text/claim alignment is an annotation responsibility, not a computed
guarantee. Document relevance is judged against the current reference question,
not against whatever the hypothetical answer happened to say.

## Ranking and evidence coverage

With binary relevance $v_i$ at rank $i$:

$$
P@K = \frac{\sum_{i=1}^{K} v_i}{K},\qquad
CP@K = \frac{\sum_{i=1}^{K} v_i(P@i)}{\sum_{i=1}^{K}v_i}.
$$

This AP-style context precision uses **relevant items actually retrieved** in
its denominator, following the [Ragas definition](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/).
It is not full-reference average precision at K, whose denominator must be
specified separately. For `[1,0,1,0,1]`, $P@5=3/5$ and $CP@5=34/45$.
For `[0,0,0,1,1]`, $CP@5=(1/4+2/5)/2=0.325$.
Moving the same relevant IDs earlier changes CP but leaves ID recall and P@K
unchanged. Appending irrelevant results after all hits can leave CP unchanged
while ordinary precision falls. CP is not a context-consumption metric.

For retrieved unique IDs $D_K$ and reference relevant IDs $D^*$:

$$
CR_{ID} = \frac{|D_K \cap D^*|}{|D^*|}.
$$

Let $R$ be the required reference claims and $s(r,C_K)$ the supplied binary
support judgment:

$$
CR_{claim} = \frac{\sum_{r\in R}s(r,C_K)}{|R|}.
$$

These [recall variants](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/)
answer different questions. The fixture labels two current policy documents and
a redundant summary as relevant. Retrieving the two original documents gives
ID recall $2/3$ but claim recall 1. Retrieving only the summary gives ID recall
$1/3$ but claim recall 1. Avoid requiring every redundant source when the
application needs sufficient evidence rather than source enumeration.

Nested prefixes have nondecreasing recall only with fixed relevance labels,
fixed reference sets and no context removal. Larger retrieval K need not increase
the evidence actually admitted under a context budget. Generation quality, cost
and latency are not measured by the prefix-recall identity.

## Generated claims, completeness and relevance

For generated atomic claims $A$:

$$
F = \frac{\sum_{c\in A}s(c,C_K)}{|A|},\qquad
Completeness = \frac{|A\cap R|}{|R|}.
$$

[Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
asks whether what was said is supported; claim recall asks whether evidence for
what should be said was available. Completeness here asks whether required
normalized facts appear in the supplied answer annotation. A complete answer
with an unsupported extra fact can still have completeness 1. A one-fact answer
can have faithfulness 1 and completeness $1/2$.

The corpus explicitly distinguishes supported, contradicted and insufficient
claims. Both latter labels contribute zero to faithfulness but remain visible
in the report. Missing evidence is not proof of contradiction. Conflicting
support and contradiction for a scored claim raises an error: authority and
temporal precedence must be resolved before applying this simple evaluator.
This model unions individually sufficient claim labels across documents; it
does not model multi-hop entailment, evidence conjunctions or degrees of support.

Ragas [answer relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/)
uses generated reverse questions and vector similarity. This example uses
**manually supplied reverse questions** and sparse TF-IDF vectors instead:

$$
AR_{proxy} = \frac{1}{N}\sum_{j=1}^{N}\cos(t(q),t(\tilde q_j)).
$$

Vocabulary and IDF are fitted once on all six source texts, including the archive,
with lowercase unigrams, the sklearn default token pattern, smooth IDF and L2
normalization. No candidate answers or reverse questions influence that fit.
The comparison is lexical and conditional on these annotations; wording changes
can dominate it. Nonnegative TF-IDF produces scores in $[0,1]$, whereas general
embedding cosine has range $[-1,1]$. Empty reverse questions or any zero-vector
comparison return undefined. This proxy applies no noncommittal penalty and
does not verify that reverse questions accurately reflect the answer.

The warranty contradiction uses the original question as its reverse question,
so its proxy is 1 by construction even though faithfulness is 0. This exposes
the distinction between matching intent/wording and verifying the numerical fact;
it is not a measured failure rate for a semantic evaluator.

## Undefined values and aggregation

| Situation | Policy |
|---|---|
| No retrieved items | P@K undefined; CP 0 by explicit convention |
| Retrieved items but zero relevant items | P@K and CP 0 |
| Empty reference ID/claim set | Corresponding recall/completeness undefined |
| No generated factual claims | Faithfulness undefined, never automatically 1 |
| Empty/OOV reverse-question comparison | Relevance proxy undefined |
| Duplicate/unknown IDs, invalid labels or mismatched versions | Explicit error |

An unanswerable question has no required factual claim in this fixture and an
explicit expected abstention. The separate policy-match indicator checks the
declared abstention flag against answerability. Inspect correct abstentions,
unsupported answers and false refusals separately. A true flag does not validate
the refusal text. Claims within a declared abstention are rejected here.

The report's descriptive mean excludes undefined scores and records defined/total
counts for each metric. The twelve scenarios repeat questions unevenly; their
mean is not a query-weighted estimate of any deployed system. Use paired
per-question differences for real system comparisons, then group-aware bootstrap
intervals where questions share sources or templates. No interval is estimated
from this tiny fixture.

## Building a golden set that deserves the name

The three JSONL rows provide stable IDs, dataset/corpus versions, reference
answers and claims, relevant IDs, answerability, category, split and annotation
notes. They are explicitly `educational_fixture`, with AI-assisted labels pending
author review. They are not a human-validated golden set or a train/test split.

For an applied evaluation, sample representative permitted queries and add
targeted multi-document, numerical, ambiguous, temporal, unanswerable and
adversarial cases. Record annotation provenance, reviewer, rubric, dates and
adjudication of disagreements. Preserve valid alternative evidence and answers;
define the evaluation unit when chunking changes. Version source authority,
snapshot, document IDs and evidence spans so stale references are detectable.

Group related questions before splitting development, validation and held-out
evaluation. Indexing legitimate source documents is expected in RAG; allowing
held-out questions, answer keys or judgments to guide tuning inflates estimates.
Keep evaluator artifacts out of the retrieval corpus. Select prompts, K and
thresholds on development/validation only, then freeze the system and evaluator
for held-out comparison. Synthetic coverage does not establish query realism.

A model-based judge additionally needs a pinned model, prompt/rubric, claim
decomposition policy and repeatability record. Compare with expert judgments;
inspect false acceptance of unsupported claims, false rejection and disagreement
by category. Check order, verbosity, correlated generator/judge errors and
instructions embedded in context. Deterministic aggregation cannot repair
incorrect annotations. No LLM judge or human agreement study was run here.

Keep critical-case gates alongside metric distributions. A weighted mean can
hide unacceptable unsupported claims or mandatory omissions; no universal
release thresholds are proposed by this study.

## Executed synthetic diagnostic

Run on **2026-12-01 at 22:09:41 UTC (19:09:41 America/Sao_Paulo)** by Codex,
using stable Python 3.11.14 and scikit-learn 1.9.1 on Windows CPU. The separate
focused validation used pytest 9.2.0: 26 tests passed, no skips or warnings
reported. No random sampling, training or model download occurred.

**Hypothesis:** reordering, evidence omission and answer-claim changes affect
different metrics, so no single metric can diagnose all fixture failures.

**Configuration:** `synthetic-v1`, `fictional-policy-v1`, six documents, three
questions and twelve fixed response scenarios; source-fitted TF-IDF as defined
above. No threshold selection or held-out model comparison. Commands from root:

```powershell
python 06-rag-semantic-search/86-rag-evaluation/from_scratch.py
python 06-rag-semantic-search/86-rag-evaluation/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/86-rag-evaluation
```

The local run used the explicit stable interpreter configured for this workspace.
The first-principles script printed P@5 0.600000, CP 0.755556, ID recall 0.750000
and faithfulness 0.750000 for its independent arithmetic illustration.
The replay report is retained locally as
`outputs/evaluation-20261201T220941056790Z.json` (ignored; not a public asset).
It records complete precision values, input/code hashes and environment versions.

| Scenario | CP | ID recall | Claim recall | Faithfulness | Completeness | Lexical proxy | Abstention match |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.833 | 0.667 | 1 | 1 | 1 | 0.678 | 1 |
| reranked | 1 | 0.667 | 1 | 1 | 1 | 0.678 | 1 |
| missing_evidence | 1 | 0.333 | 0.5 | 1 | 0.5 | 0.828 | 1 |
| incomplete_answer | 1 | 0.667 | 1 | 1 | 0.5 | 0.828 | 1 |
| irrelevant_but_supported | 1 | 0.667 | 1 | 1 | 0 | 0.241 | 1 |
| unsupported_addition | 1 | 0.667 | 1 | 0.667 | 1 | 0.357 | 1 |
| faithful_to_archive | 0 | 0 | 0 | 1 | 0 | 1 | 1 |
| equivalent_evidence | 1 | 0.333 | 1 | 1 | 1 | 1 | 1 |
| relevant_contradiction | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| correct_abstention | 0 | undefined | undefined | undefined | undefined | undefined | 1 |
| unsupported_bonus | 0 | undefined | undefined | 0 | undefined | 1 | 0 |
| false_refusal | 1 | 1 | 1 | undefined | 0 | undefined | 0 |

Values are rounded for reading. Baseline and reranked both have P@3 $2/3$.
Faithfulness, ID recall, claim recall, completeness and proxy each have 10 defined
scenarios out of 12; P@K has 11; CP and abstention match have all 12. Defined
counts refer to scenarios, not independent sampled questions.

Input SHA-256 values for this run:

```text
corpus.json         60360ba514e780d00fb7cd4677c753bef679abc2ffea41303d3a73397d76f344
golden_dataset.jsonl 92aed5325fcea94423155b2f878284cfc1b728c36bd348a5a770c5c3e090543c
responses.jsonl     90142578b8514da3c73b46b019b7880874e81bc928dd7c86943233ec47498c05
```

**Interpretation candidates — author review required:** in these constructed
pairs, reordering changes CP without changing evidence coverage; complete context
does not ensure a complete answer; source-conditional support can reward a stale
or unrelated answer; a high lexical proxy does not verify facts. The equal proxy
for missing-evidence and incomplete-answer scenarios is expected because their
manually supplied reverse questions are identical.

**Limitations:** cases were designed to expose these distinctions. Results
confirm the supplied annotations and formulas, not empirical behavior of an LLM,
real retriever or judge. Three synthetic questions do not estimate generalization,
human agreement, statistical significance, latency or cost. The bonus query
contains out-of-vocabulary words: its nonempty proxy still compares the remaining
in-vocabulary tokens. Exact question reuse makes its score 1 by construction.
Annotations, reverse-question fidelity, source authority and interpretation
candidates remain pending personal author review. No selected visual preview or
separate visual phase belonged to this analytical run. The subsequent
[visual laboratory](VISUAL_LAB.md) has its own dataset, configuration and dated
execution evidence; it does not replace this historical record.

## Extensions proposed, not executed

- Collect permitted representative queries, obtain expert annotations and freeze
  a grouped held-out set before comparing two real RAG configurations.
- Calibrate an NLI or LLM judge against adjudicated supported/contradicted/
  insufficient labels, recording per-category disagreement and repeated runs.
- Measure retrieval depth under an actual context budget, then generation
  correctness, refusal behavior, latency and cost. This replay measures none of them.

## Interview prompts

**Why can CP be 1 with low recall?** Its denominator counts retrieved relevant
items. A relevant first item can yield CP 1 while many required facts are absent.

**High context recall, low faithfulness: what next?** Confirm that the evidence
was actually supplied after truncation, inspect generated claims and grounding,
then verify the evaluator's support judgments before changing the model.

**Why can faithful output be wrong?** Faithfulness is conditional on sources.
An archived policy can support the answer while conflicting with the current
authoritative reference. Source freshness and correctness need separate checks.

**How would you compare systems?** Freeze a representative reference set and
judge, compare the same questions, inspect critical categories and paired
uncertainty, and record actual latency/cost separately. The current fixture is
an educational metric diagnostic, not that experiment.
