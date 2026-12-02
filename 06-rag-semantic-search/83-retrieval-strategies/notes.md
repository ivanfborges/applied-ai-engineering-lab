# Retrieval as constrained ranking

## Separate four decisions

Let $\mathcal D$ be the indexed corpus, $E(d)$ an eligibility predicate derived
from application policy, and $s(q,d)$ a relevance signal. Ranking operates over
$\mathcal D_E=\{d\in\mathcal D:E(d)\}$. It cannot infer eligibility from similarity.
Here the policy requires exact tenant, jurisdiction and status matches.

The experiment uses ten synthetic English documents, seven eligible under the
default policy. D8 has a different tenant, D9 a different jurisdiction and D10
is retired. Their strong lexical overlap must not admit them to either branch's
candidate list. Documents are short retrieval units; segmentation stays fixed.

Four synthetic queries have assistant-authored binary relevance labels: Q1 and
Q3 use D1/D2, Q2 uses D4, Q4 uses D6. Q5 is unsupported. These are fixture
assumptions pending author review, not independently judged ground truth.
D3 deliberately mentions an appeal without providing its procedure, illustrating
the difference between term overlap and sufficient evidence.

The policy values are fixed test inputs, not an authentication layer. A real
service must derive access constraints from trusted identity, enforce them in
retrieval and downstream context/citation/cache paths, and handle policy changes.
This local process encodes all synthetic documents and computes full-corpus
statistics before masking; it is not an isolation or side-channel test.

## Dense and sparse signals

For nonzero embeddings, cosine is

$$
s_{\mathrm{dense}}(q,d)=\frac{q^\top d}{\lVert q\rVert_2\lVert d\rVert_2}.
$$

Unit normalization makes cosine a dot product and gives
$\lVert q-d\rVert_2^2=2-2q^\top d$. The exact rankings agree under these
assumptions. ANN approximation introduces a separate source of candidate loss.
The example renormalizes defensively in its numerical cosine function and rejects
zero/nonfinite vectors.

The pinned `sentence-transformers/all-MiniLM-L6-v2` revision is
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`: English, 384 dimensions, 256-token
maximum. The tokenizer checks lengths including special tokens before encoding;
long texts are rejected instead of silently truncated. CPU inference uses eager
attention, one PyTorch thread, seed 83, evaluation mode and deterministic
algorithms. Package/hardware changes can still introduce floating-point variation.
`encode` is used for this symmetric shared encoder without retrieval-specific
prompts. Other models may require separate query/document prompts or routing;
follow their training contract rather than assuming universal behavior.
See the [model card and encoder documentation](references.md).

The educational BM25 variant uses the following positive IDF:

$$
\operatorname{IDF}(t)=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),
$$

$$
s_{\mathrm{BM25}}(q,d)=\sum_{t\in\operatorname{unique}(q)}
\operatorname{IDF}(t)\,
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/\overline L)}.
$$

$N$ counts all documents, $n_t$ is document frequency, $f(t,d)$ is term count,
and $\overline L$ is mean document length including empty documents. Here
$k_1=1.5$, $b=0.75$. At average length, the TF factor tends to $k_1+1$ as frequency
increases. With $b=0$, length normalization disappears. IDF variants, query term
weighting and analyzers differ across engines; numerical scores are not universal.

The tokenizer lowercases Unicode `\w+` matches, without stemming, stopword
removal, phrase matching or language analysis. `ERR-417` becomes `err`, `417`:
it can distinguish the numeric token in this fixture but does not enforce exact
whole-identifier matching. Unknown terms give zero scores. Empty corpora and
all-empty documents return zero arrays; an empty document contributes zero even
at $b=1$. Empty/OOV queries admit no BM25 candidates instead of arbitrary zero-score
documents that could gain artificial RRF support.

BM25 statistics are fitted on the full fixed synthetic corpus, then scores are
masked by eligibility. Recomputing IDF over each filtered subset would change
the scoring function as well as the population. Full-corpus statistics would
need a separate privacy and tenant design in a real system.

## Fusion and candidate budgets

For branch candidate lists $L_j$ with one-based ranks $r_j(d)$,

$$
s_{\mathrm{RRF}}(d)=\sum_{j:d\in L_j}\frac{1}{c+r_j(d)},\qquad c=60.
$$

Absence contributes zero. The same document may contribute once per branch;
the fused output contains its ID once. Duplicate IDs within a branch are rejected.
All scores sort descending, then by ID ascending for deterministic ties.
The [original RRF paper](references.md) motivates the rank-based combination;
its empirical findings do not establish a winner on this fixture.

RRF discards score magnitudes and depends on candidate truncation. A larger
constant makes rank contributions more similar, which can favor cross-branch
agreement. A low-quality branch can promote irrelevant documents. A consensus
score is neither confidence nor evidence sufficiency.

Weighted fusion such as $\alpha\widehat s_{\mathrm{dense}}+
(1-\alpha)\widehat s_{\mathrm{sparse}}$ retains score magnitudes but needs explicit
normalization, missing-score and constant-score policies. Per-query min-max
normalization changes with the candidate population and is not probability
calibration. Weighted fusion and learned fusion are conceptual extensions of
this analytical baseline, not alternatives evaluated in its dated record below.
The separate [visual laboratory](VISUAL_LAB.md) implements and evaluates weighted
fusion on a larger synthetic fixture; learned fusion remains unexecuted.

Branch depth $L$ controls discovery. Final $k$ controls result admission. The
hybrid candidate set is the union of the two depth-limited lists. RRF cannot
recover a relevant ID absent from that union. Increasing $L$ can raise union
recall while decreasing final recall by adding competing consensus candidates.
The example sweeps depths 1, 3 and 6 with final $k=2$, without selecting a best
configuration or treating these queries as a held-out test set.

## Why filter order matters

In general,

$$
\operatorname{TopK}_{s}(\mathcal D_E)\ne
\operatorname{Filter}_{E}(\operatorname{TopK}_{s}(\mathcal D)).
$$

The standalone control assigns fixed scores 0.99, 0.98, 0.80 and 0.70 to two
ineligible then two eligible IDs. With $k=2$, pre-filtering returns both eligible
IDs; post-filtering the unrestricted top two returns none. This isolates set
ordering with constructed scores; it measures neither relevance nor ANN behavior.

If eligibility were independent of rank with probability $p$, a depth $L$ list
would have expected eligible count $Lp$. Rank and eligibility can be correlated;
$L=k/p$ would be an expectation, not a guarantee. Real ANN engines have physical
filtering plans: a logical metadata predicate need not imply pre-filtered index
traversal. pgvector's [filtering documentation](references.md) explains approximate
index candidate filtering and iterative scans; no database is run in this study.

## Evaluate the right population

For final IDs $S_k$ and relevant IDs $R\subseteq\mathcal D_E$,

$$
P@k=\frac{|S_k\cap R|}{k},\qquad
R@k=\frac{|S_k\cap R|}{|R|},\qquad
RR@k=\begin{cases}1/r_* & r_*\le k\\0 & \text{otherwise}.\end{cases}
$$

$r_*$ is the first relevant rank. Precision uses requested k, so short result
lists have unfilled nonrelevant positions. Candidate recall replaces $S_k$ with
the full branch list or fused union. Relevant and returned IDs must belong to
the eligible universe; duplicates and unknown IDs are errors. These denominator
checks prevent silently evaluating only whatever a retriever happened to find.

For Q5, $R$ is empty: recall and RR are undefined and serialized as JSON null.
Its precision is zero. It stays in per-query records but is excluded from means
over the four answerable queries. Dense search still returns neighbors and RRF
can still return candidates; neither implements an abstention policy. A no-answer
detector requires separate validation. MRR@k in the tables is the mean RR@k of
answerable queries. ANN recall instead compares approximate and exact neighbors;
it does not use these relevance labels. Answer groundedness requires separate
generation/evidence evaluation, which is not performed.

## Cost, use cases and failure analysis

The sparse function re-tokenizes documents and scans them for every query:
roughly $O(\text{corpus tokens}+N|q|)$ before sorting. Exact cosine is $O(Nm)$
for dimension $m$. The educational top-k sorts all scored candidates rather
than using a heap. Fusion accumulates at most $2L$ contributions and sorts the
union. These routines explain mechanics; inverted indexes and ANN engines solve
different scaling problems. No latency or cost claims are measured here.

For product identifiers, inspect analyzer behavior and exact fields. For
paraphrases, evaluate the encoder and query/document training setup. For versioned
knowledge, model status, applicability dates and policy explicitly. When fusion
fails, inspect each branch's relevant candidates, truncation, disagreement and
final ordering before adding a reranker. Reranking is the next roadmap topic;
it cannot fix evidence missing from its input.

Common mistakes include adding raw BM25 to cosine, reading cosine as probability,
trusting ANN recall as relevance recall, fusing zero-score lexical filler,
applying policy to only one branch, using candidate-conditioned recall, tuning on
final evaluation queries, or calling the synthetic labels human-reviewed.

## Further experiments — proposed, not executed

- Collect independent relevance judgments and separate development/test queries
  by intent and source, including hard negatives and unsupported requests.
- Evaluate analyzer choices for exact identifiers and Portuguese, keeping dense
  representations fixed for the tokenizer comparison.
- Compare calibrated score fusion and RRF on development queries, freeze the
  policy and report held-out query-type results and uncertainty.
- Add a reranker over a frozen candidate union; measure final ordering separately
  from candidate recall and context evidence coverage.

The execution record below covers only the named synthetic run, not these studies.

## Executed diagnostic — December 1, 2026

**Executor:** Codex, local Windows CPU execution. **Author review required** for
all interpretation candidates and assistant-authored relevance judgments.

**Hypothesis:** lexical and semantic candidates may be complementary, while
increasing candidate depth need not improve the final ranking. Filtering after
a restricted top-k can discard eligible evidence.

**Command, from the repository root:**

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe 06-rag-semantic-search/83-retrieval-strategies/example.py
```

**Configuration:** ten fixed synthetic documents, seven eligible, four answerable
queries and one unsupported diagnostic. Exact dense cosine; BM25 $k_1=1.5$,
$b=0.75$, full-corpus statistics and positive-score lexical candidates. RRF
$c=60$; branch depths 1/3/6; final $k=2$; identical eligibility in both branches.
Pinned MiniLM revision and inference settings are described above; the existing
Day 78 cache was loaded locally, with no model download performed.

**Environment:** Python 3.11.14, NumPy 2.4.6, PyTorch 2.15.0+cpu,
Sentence Transformers 5.7.0, Transformers 5.15.1 and huggingface-hub 1.33.0;
Windows 10 x64. The run records the exact platform and source hashes.

**Results:** means over the four answerable queries only. MRR@2 averages their
RR@2; the union column refers to candidates before the final top-two truncation.

| Branch depth | Strategy | Mean P@2 | Mean R@2 | MRR@2 | Mean candidate/union recall |
|---:|---|---:|---:|---:|---:|
| 1 | Dense | 0.500 | 0.750 | 1.000 | 0.750 |
| 1 | BM25 | 0.375 | 0.500 | 0.750 | 0.500 |
| 1 | RRF | 0.500 | 0.750 | 0.875 | 0.750 |
| 3 | Dense | 0.625 | 0.875 | 1.000 | 1.000 |
| 3 | BM25 | 0.500 | 0.625 | 0.750 | 0.625 |
| 3 | RRF | 0.750 | 1.000 | 0.875 | 1.000 |
| 6 | Dense | 0.625 | 0.875 | 1.000 | 1.000 |
| 6 | BM25 | 0.500 | 0.625 | 0.750 | 0.625 |
| 6 | RRF | 0.625 | 0.875 | 0.875 | 1.000 |

Per-query details prevent these means from hiding the failure mechanism:

- Q1 (sanction paraphrase): at depth 3, dense and RRF returned D1/D2; BM25
  returned D1/D7. At depth 6, RRF returned D1/D7 even though D2 remained in its
  candidate union. Additional cross-branch support displaced relevant evidence.
- Q2 (`ERR-417`): all three strategies returned D4/D5 at depths 3 and 6. D4
  is labeled relevant; D5 is a different code. This demonstrates ordering on a
  tokenized identifier, not guaranteed exact-identifier semantics.
- Q3 (environmental appeal): at depths 3 and 6, dense returned D2/D3, while
  BM25 and RRF returned D2/D1. Under the fixture's labels, the statistics passage
  D3 is topical but does not supply the required procedure.
- Q4 (biodiversity): dense ranked D6 first. BM25's sole positive candidate
  was D1 from generic overlap, and RRF put D1 before D6 at every depth. Final
  recall remained 1 but RR@2 fell from 1 to 0.5 compared with dense.
- Q5 (unsupported): at depths 3 and 6, dense returned D3/D4, BM25 D4/D2,
  and RRF D4/D7. All are irrelevant by construction. Recall/RR are undefined,
  and these outputs demonstrate that the pipeline does not abstain.
- D8/D9/D10 were absent from every eligible candidate list. The separate fixed-score
  filtering control returned two eligible IDs before truncation versus zero
  after unrestricted top-two truncation, as its construction predicts.

**Interpretation candidate — author review required:** lexical and dense
rankings complemented each other on Q3, while lexical noise worsened Q4's
ordering and the deeper union worsened Q1's final recall. The depth-3 aggregate
is a diagnostic observation; it does not select a generally preferable
configuration. Candidate coverage, final ranking and no-answer behavior require
separate evaluation.

**Limitations:** one small English fixture with assistant-authored labels, no
independent judgments, held-out query population, parameter tuning, confidence
intervals, ANN, reranker, generation, production policy or latency/cost benchmark.
No conclusion about Portuguese retrieval or real administrative procedures is
supported. Fixed-score filtering is an algebraic control, not measured search
quality. The generic-word matches reflect this deliberately simple analyzer.

**Provenance:** the ignored local record is
`outputs/run_20261201T154328943632Z.json`, created at
`2026-12-01T15:43:14.867671+00:00`. It stores all branch scores and candidate IDs.
The fixture SHA-256 is
`e5967cf3f91c79cac512c507832a1c4ba2b26fb94ca6510bd1e28a1d43dfd72e`.
The record is identified as a local artifact, not linked as a public asset.
Fresh runs create distinct timestamped records; they do not update this dated
table automatically or overwrite historical evidence.
