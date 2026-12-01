# Reranking, selection and evidence retention

## Candidate discovery is a different objective

A bi-encoder computes representations independently, so document vectors can
be indexed before a query arrives. A conventional BERT cross-encoder instead
processes `[CLS] query [SEP] passage [SEP]` jointly. A learned head can score
the contextualized classification token:

$$s_\theta(q,d)=w^\top h_{\mathrm{CLS}}(q,d)+b.$$

Query and passage tokens can interact directly. That capability does not
establish truth, current applicability, negation competence or legal reasoning.
The example supplies an actual pretrained cross-encoder, not a hand-coded
lexical scorer presented as a neural model. Its logits are explicitly requested
with an identity activation, consistent with the
[official cross-encoder guidance](https://sbert.net/docs/cross_encoder/usage/usage.html).

A pointwise inference API can come from pointwise, pairwise or listwise training.
For example, pairwise logistic loss encourages a preferred passage to score
higher without making the resulting pointwise scores calibrated probabilities:

$$\mathcal L=\log(1+\exp(-(s(q,d^+)-s(q,d^-)))).$$

Training is not implemented here. Hard negatives should come from realistic
retriever errors and be checked for false-negative relevance labels. Splits by
source, time or query family can be necessary to prevent leakage.

## What the candidate ceiling means

Let $C_K$ contain the first-stage candidates, $G$ all relevant documents, and
$S_k\subseteq C_K$ the selected output. Then

$$\operatorname{Recall}(S_k)=\frac{|S_k\cap G|}{|G|}
\leq\frac{|C_K\cap G|}{|G|}.$$

Reordering the complete candidate set preserves its recall. It can change
recall at a smaller cutoff, reciprocal rank and nDCG. With grades $r_i$:

$$\operatorname{DCG}@k=\sum_{i=1}^{k}\frac{2^{r_i}-1}{\log_2(i+1)},
\qquad \operatorname{nDCG}@k=\frac{\operatorname{DCG}@k}{\operatorname{IDCG}@k}.$$

IDCG is built from **all qrels**, including relevant documents missing from
the pool. Candidate-conditioned IDCG could hide retrieval failures. Grades
are integers 0–3; any positive grade counts as relevant for recall and RR.
Unjudged IDs and duplicate output IDs are errors in this small closed-world
contract. Queries with no positive qrels return undefined metrics (`None`),
not fabricated zeros or ones. RR is per query; its mean across queries is MRR.

The AI-assisted synthetic grades assign 3 to direct answers, 2 to the exception passage,
and 1 to complementary procedural material. They encode an authored fixture
policy requiring author review; they are not independently human-reviewed or expert annotations. The duplicate direct
answer counts as another relevant document for recall, exposing how document
recall may overcount repeated evidence.

## MMR makes novelty conditional on what is selected

After seeding $S$ with the highest-relevance candidate, select greedily:

$$d^*=\arg\max_{d\in C_K\setminus S}
\left[\lambda r(q,d)-(1-\lambda)\max_{x\in S}\cos(v_d,v_x)\right].$$

This implementation uses corpus-order ties, including the first pick at
$\lambda=0$. At $\lambda=1$, selection is relevance order. At $\lambda=0$,
later choices optimize novelty only and may be irrelevant. Signed cosine is
preserved; negative similarity can reward an opposite direction. Initializing
the running maximum redundancy to zero would incorrectly clip such values.

The executable pipeline uses nonnegative TF-IDF vectors for redundancy, so
their cosine values lie in $[0,1]$. The separate numerical demo includes signed
vectors to expose the general contract. MMR uses incremental matrix-vector
updates: approximately $O(kKh)$ work and $O(Kh+K)$ storage for $K$ candidates,
$h$ features and $k$ picks. A full $K\times K$ matrix is unnecessary.

The pipeline aligns relevance using
$r_i=(s_i-\min s)/(\max s-\min s)$ within each pool; a constant pool maps to
zeros. This preserves nonconstant logit order but changes the meaning of
$\lambda$ when the candidate pool or score distribution changes. Equal weights
are not equal usefulness, and min-max is not probability calibration. There
is no tuned universal lambda. The implementation follows the greedy objective
from [Carbonell and Goldstein](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf).

## Compression can remove precisely the condition we need

Chunking is normally an indexing-time, query-independent decision. Contextual
compression is performed after retrieval for the current query. Filtering drops
documents, extractive compression retains source spans, and abstractive
compression creates new text with additional faithfulness risks. These are
complementary to scoring and MMR, rather than model architectures themselves.

Here, extraction ranks sentences by distinct query-term overlap after a small
explicit stop list. It keeps at most two positive-overlap sentences per selected
document, skips sentences that do not fit, and restores their source order.
Documents consume a shared budget in selection order. Punctuation segmentation
is intentionally simplistic; abbreviations, tables and complex syntax need a
proper segmenter. No stemming, learned salience or semantic entailment is used.

Budget units are whitespace-separated words, **not model tokens**. Source spans
use Python string character offsets `[start, end)`, not byte offsets. Every
returned span is a verbatim source substring. This preserves provenance but
does not prove that omitted neighboring text was unnecessary.

Required spans designate the direct answer, exception condition and the
sentence “An extension is not automatic.” The latter has little query overlap.
Coverage is the fraction of these source intervals wholly retained. An
equivalent duplicate from another source is deliberately not credited by this
source-position diagnostic; it is not a semantic evidence metric. Compression
cannot create coverage that the selected documents did not have. A production
evaluation should additionally annotate equivalent evidence, dependencies,
contradictions and complete claim support.

## Operating trade-offs

Cross-encoder pair count grows with candidate depth; attention cost also
depends strongly on pair length. Batching and hardware affect wall-clock cost.
The example checks tokenizer lengths before inference and rejects inputs over
512 tokens, including pair special tokens. Long passages should be explicitly
segmented and aggregated under a documented policy; silent truncation can hide
the only answer-bearing sentence.

Eligibility rules such as tenant, date, jurisdiction and document version must
be enforced before candidate admission. This fixture assumes all eight documents
are eligible; it does not implement a serving authorization layer. Reranking
must not bring back ineligible records. A fallback ranking, timeouts and measured
quality/latency budgets are deployment design choices, not demonstrated results.

Late interaction retains token representations for precomputation and fine-grained
matching, while joint cross-encoder states depend on both texts. LLM reranking
can impose richer criteria but adds prompt, ordering, cost and reliability
questions. Neither alternative is implemented or benchmarked here.

## Executed diagnostic record

### 2026-12-01, 19:15 UTC — local CPU, analytical diagnostic

**Hypothesis.** Changing candidate depth may improve available-document recall;
reranking may improve order inside that pool. Neither MMR nor compression is
guaranteed to retain the exception and its qualification.

**Configuration.** Eight synthetic documents, two fixed queries, manual grades
0–3 and explicit required source intervals; no development/test split. TF-IDF
uses scikit-learn defaults with English stop words, L2 normalization and
corpus-order ties. CPU cross-encoder revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`, seed 84, one PyTorch thread, batch 8,
identity activation and 512-token pair limit. Depths 2/5/8, requested final k=3,
lambdas 0/0.5/1, shared word budgets 25/60, up to two positive-overlap sentences
per selected document: **36 configurations**. All were run; the following table
is a labeled subset at lambda 0.5 and budget 60. At depth 2 there are two outputs.

**Versions.** Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1,
PyTorch 2.15.0+cpu, sentence-transformers 5.7.0, Transformers 5.15.1,
huggingface-hub 1.33.0. The existing pinned cache was used for local-only
inference; no download or training was needed for this execution.

**Result.** nDCG uses exponential gains and a full-universe ideal ranking.
Source coverage counts the direct-answer interval and two exception intervals
for `deadline`, and one required attachment interval for `requirements`.

| Query | Candidate K | Candidate recall | Initial nDCG@3 | Reranked nDCG@3 | Whole selected source coverage | Compressed source coverage | Words before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| deadline | 2 | 0.400 | 0.574 | 0.688 | 1.000 | 0.667 | 46 → 30 |
| deadline | 5 | 0.800 | 0.845 | 0.884 | 0.333 | 0.333 | 55 → 44 |
| deadline | 8 | 1.000 | 0.845 | 0.884 | 0.333 | 0.333 | 53 → 47 |
| requirements | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 39 → 33 |
| requirements | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 63 → 48 |
| requirements | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 63 → 48 |

For `deadline`, the reranker at K=5 orders `filing`, `duplicate`, `payment`,
`attachments`, `exception`. MMR at lambda 0.5 selects `filing`, `payment`,
`duplicate`, omitting the exception. At K=8 it selects `filing`, `payment`,
`attachments`. At K=2 both necessary documents fit, but extraction drops
“An extension is not automatic.” despite a 60-word budget. The original
selected text totals only 46 words: the omission follows the lexical overlap
policy rather than a budget shortage.

In separate rows of the same executed grid, lambda 0 at K=5 selects `filing`,
`exception`, `attachments`, giving whole/compressed source coverage 1.000/0.667
at budget 60. At K=8 the same lambda selects `filing`, `archive`, `attachments`
and coverage is 0.333/0.333. Novelty-only selection can admit irrelevant text;
neither coverage nor usefulness is monotone in pool depth or lambda.

**Interpretation candidate — author review required.** These cases illustrate
why candidate recall, graded ranking, diversity and preservation of conditions
need separate checks. The higher document-level nDCG coexists with missing
exception evidence. Relevance scores do not guarantee that a downstream context
is complete; a larger lexical compression budget cannot fix a zero-overlap
qualification rule. These are interpretations of fixture behavior, not the
author's conclusions or an estimate of real legal-search quality.

**Limitations.** Two hand-designed queries and selected grades may favor or
disfavor specific behaviors; no statistical inference, held-out result, language
comparison, latency/cost measurement or generated-answer evaluation was run.
Source-specific coverage does not credit alternate equivalent sources. The
36 rows are controlled configurations over the same inputs, not independent
samples or 36 query evaluations.

**Reproduction and artifact.** Run `python 06-rag-semantic-search/84-reranking/example.py`
from the root. The inspected local record is named
`reranking-20261201T191508027205Z.json` under the ignored `outputs/` directory.
Its input SHA-256 is
`122563a30a26ba166e6fef46852de41b9108539407e40cbc0523923882685e6f`.
The timestamped writer preserves earlier records. The JSON and weights are not
public assets; the table above is the intentional textual evidence excerpt.

**Local software verification (same date).** Both executable scripts ran.
`python scripts/validate_repo.py tests --scope 06-rag-semantic-search/84-reranking`
passed 37 cases with no skips, including actual cached CPU inference. Independent
checks cover the incremental/full-matrix MMR agreement, hand-computed metrics,
scikit-learn nDCG agreement after converting grades to exponential gains,
source offsets and shared budgets. Repository syntax parsed 637 Python files;
the internal-link check inspected 2,430 links in 384 Markdown files. Offline
dependency checking with `uv --no-cache --offline pip check --python` against the
stable interpreter found 103 compatible packages. These are local results;
the modified CI model-preparation step and the full repository suite were not
executed remotely. Markdown math was checked as source, not rendered on GitHub.

## Suggested extensions — not executed in the analytical diagnostic

The separate [visual laboratory](VISUAL_LAB.md) adds local warm timing and
an adjacent-sentence preservation policy on a different fixture. Its executed
records remain separate from the analytical record above. The following
broader evaluations are still suggestions, not established results.

- Evaluate an independently judged, reserved query set; choose depth/lambda only
  on development cases, then freeze the policy before evaluating reserved cases.
- Compare English and Portuguese or multilingual rerankers on representative
  domain queries; review applicability and annotation consistency separately.
- Extend local warm microbenchmarks with cold-start latency, serving throughput
  and full pipeline cost under controlled lengths, batches and hardware.
- Extend adjacent-sentence preservation with claim-level support evaluation,
  including equivalent sources and negation dependencies.
- Test actual generated answers with the same candidate/context policies and
  separately assess faithfulness, correctness and abstention.
