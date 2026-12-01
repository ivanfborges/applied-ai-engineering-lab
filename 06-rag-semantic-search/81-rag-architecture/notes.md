# From documents to usable evidence

## Two lifecycles with different failure modes

Knowledge preparation ingests sources, preserves metadata, chunks their content,
encodes the chunks and builds a searchable snapshot. Serving transforms a query,
retrieves candidates, selects context and invokes a generator. Keeping these
responsibilities separate permits corpus updates without training the generator
and makes failures diagnosable.

Ingestion quality bounds everything downstream. Lost table headers, OCR errors
and incorrect reading order can remove a needed fact before any retrieval runs.
Preserve source locations, document versions and the access attributes required
by the application. The in-memory documents here contain invented text only;
the source paths are provenance labels, not external files or dataset downloads.

For evolving corpora, build a new compatible snapshot, validate it, then switch
serving to that snapshot. Update and deletion must remove superseded chunks;
appending every revision indefinitely can retrieve contradictory facts. Query
and document encoders, tokenizer, chunking policy and index metric belong to
the version contract. The example rebuilds a fixed snapshot and implements
neither incremental updates nor durable storage.

## Chunking preserves coverage, not meaning

For a nonempty document of $L$ whitespace words, window $w$ and overlap $o$,
with $0 \leq o < w$, the implemented count is

$$
N = \max\left(1, 1 + \left\lceil\frac{L-w}{w-o}\right\rceil\right).
$$

The final partial chunk is retained and the loop stops as soon as the document
end is covered. It does not emit additional redundant suffix windows. Chunk
offsets are half-open word positions $[a,b)$ into `text.split()`; they are not
character, page or model-token offsets. Chunk text normalizes whitespace.
IDs combine document ID, a shortened SHA-256 of version/content and positions.
They are deterministic provenance aids, not cryptographic integrity guarantees.

Word coverage does not imply preservation of a meaningful assertion. A short
window can split a qualification or negation. Overlap helps only for spans
short enough and suitably positioned to fit a window. Larger windows preserve
more local context but can mix topics; overlap increases indexed word copies
and duplicate retrieval. Section-aware and parent-child alternatives should
be selected using representative evidence requirements, not a universal size.

## Representation and search contracts

The baseline uses scikit-learn TF-IDF with English stop words, smoothed IDF,
raw term counts, unigram features and L2 normalization. For $N$ indexed chunks,
the default smoothed inverse document frequency is

$$
\operatorname{idf}(t) = \log\frac{1+N}{1+\operatorname{df}(t)} + 1.
$$

The vocabulary and IDF are fitted on chunks once. Query transformation reuses
them without refitting. Changing chunk size changes both the retrieval units
and the fitted IDF distribution; this diagnostic does not isolate those effects.
Default tokenization discards punctuation and one-character terms; English stop
words can remove useful domain terms. Those choices are part of this baseline,
not general prescriptions for multilingual or identifier-heavy search.

For nonzero query and chunk vectors,

$$
s(q,c) = \frac{q^\top c}{\lVert q\rVert_2\lVert c\rVert_2}.
$$

The manual implementation normalizes after rescaling to avoid overflow. Zero
vectors have no mathematical cosine direction; search assigns them score zero
as an explicit convention consistent with the library used here. The numerical
example returns all top-k rows, including zero or negative scores. The TF-IDF
pipeline filters scores $\leq 0$; a query with no vocabulary terms returns no
hits. Neither policy is calibrated abstention.

Ties use corpus row order, and k larger than the corpus returns all eligible
rows. Exact dense scoring costs roughly $O(Nm)$ for dimension $m$, before
selection; this baseline uses sparse operations and sorts all chunk scores.
It is suitable for inspection, not a scalable search engine. Learned dense
encoders can capture paraphrases but require compatible query/document spaces,
model/input-limit contracts and relevance evaluation. ANN search trades neighbor
recall against resources; neighbor recall and evidence relevance are different.

## Retrieval is followed by a second evidence selection

Top-k is a chunk budget. Several chunks can come from the same source, so k
does not mean k distinct documents. Context assembly removes exact normalized
text duplicates, then admits whole chunks greedily in rank order. Oversized
chunks are skipped so that later smaller candidates can still fit. It neither
truncates passages nor merges partially overlapping windows. Duplicate text from
different sources keeps the first provenance only, another educational limit.

The implemented limit counts **body whitespace words only**. A model request
requires the selected tokenizer and all message, metadata and output overhead:

$$
B_{\mathrm{instructions}} + B_{\mathrm{query}} + B_{\mathrm{metadata}}
+ \sum_i B_{\mathrm{passage},i} + B_{\mathrm{output}} \leq W.
$$

A higher k need not improve evidence in the assembled context. Whole chunks
can be rejected under the body budget, and earlier irrelevant chunks can consume
space. A large window does not establish that a generator attends to the right
evidence. Test ranking and context selection separately.

## The generation boundary and its evidence limits

The prompt serializes question and evidence as JSON with stable provenance.
Instructions request supported answers and citation IDs, and identify strings
as untrusted data. Serialization and instructions do not enforce authorization,
prevent prompt injection or establish grounding. Eligibility belongs before
evidence disclosure, with identity, tenant and time constraints enforced outside
the LLM. This baseline implements no authentication or permission system.

`extractive_demo` quotes admitted chunk text and cites the same chunk ID.
It says “Insufficient evidence” only when no context was admitted. It does not
decide whether a nonempty context answers the question. It can faithfully quote
an irrelevant or negated statement. Its exact quotes permit a structural
provenance check; no claim of semantic citation validation follows.

The original RAG-Sequence work marginalizes over latent retrieved passages,
approximately

$$
p(y\mid q) \approx \sum_{z\in R_k(q)}
p_\eta(z\mid q)\,p_\theta(y\mid q,z).
$$

This differs from concatenating passages into one prompt and conditioning
an independently deployed model on that context. Our cosine scores are not
$p_\eta(z\mid q)$, and the extractive substitute implements no probabilistic
generator or training objective. See the [original paper](https://arxiv.org/abs/2005.11401).

## Diagnosing failures and measuring the right unit

Inspect these questions in order: does the indexed corpus contain the needed
fact, is it preserved in a chunk, does retrieval select that chunk, does context
assembly retain it, and does generation use it correctly? An oracle-context run
with manually supplied evidence can help isolate generation failure, but no such
LLM run was executed here.

The evaluator reports four-query counts for source retrieval, complete required
span retrieval and complete span inclusion in context. Each answerable query
has one authored source and one exact required span. Span matching is case-folded
word matching ignoring punctuation within a **single** chunk. It does not stitch
adjacent chunks or establish entailment. No labels are derived from scores.
The two unsupported queries are inspected separately, outside that denominator.

For general Precision@K/Recall@K, define whether labels refer to chunks,
documents or evidence spans, how duplicates are collapsed, what k means when
fewer results return, and how unanswerable queries are scored. Chunk IDs change
with segmentation; comparing unmodified chunk labels across chunk sizes would
be invalid. Document-level success alone can hide fragmented evidence, as the
separate span probe illustrates. The authored queries here are diagnostic
fixtures, not a held-out test set or exhaustive relevance judgments.

## Executed diagnostic record — December 1, 2026

**Executor:** Codex, local Windows CPU. This is a new analytical run, not a
rerun or replacement of earlier module records. **Author review required**
for all interpretation candidates below.

**Hypothesis recorded with execution:** retrieving a source does not guarantee
that a required span survives chunking and context selection; positive lexical
overlap can also select evidence for an unsupported question.

**Configuration:** four fictional-service documents from `DOCUMENTS`, six
authored queries from `QUERIES`, English-stop-word unigram TF-IDF, exact cosine,
stable ties, positive-score filter and exact-text deduplication. Six serial
configurations crossed window sizes 8/18/40 with top-k 1/3, fixed overlap 4 and
context **body** budget 24 words. Python 3.11.14, NumPy 2.4.6,
scikit-learn 1.9.1; no random sampling, model, API or latency measurement.

The evaluator was invoked as `evaluate(size, 4, k, 24)` for each pair. A CLI
equivalent for a single cell, from the repository root, is:

```powershell
python 06-rag-semantic-search/81-rag-architecture/example.py --evaluate --chunk-size 18 --overlap 4 --top-k 3 --context-words 24 --output 06-rag-semantic-search/81-rag-architecture/outputs/new-18-k3.json
```

**Observed counts:** each coverage column has denominator **four answerable
queries**. Unsupported probes are excluded from that denominator. Indexed chunks
are counted before any per-query selection.

| Window words | Overlap | k | Indexed chunks | Source retrieved | Required span retrieved | Required span in context |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 1 | 23 | 4/4 | 4/4 | 4/4 |
| 8 | 4 | 3 | 23 | 4/4 | 4/4 | 4/4 |
| 18 | 4 | 1 | 8 | 3/4 | 3/4 | 3/4 |
| 18 | 4 | 3 | 8 | 4/4 | 4/4 | 3/4 |
| 40 | 4 | 1 | 4 | 3/4 | 3/4 | 1/4 |
| 40 | 4 | 3 | 4 | 4/4 | 4/4 | 1/4 |

The unseen-vocabulary query admitted no context in all six cells. The unsupported
submarine query admitted context for windows 8 and 18 at both k values; it still
retrieved positive-scoring chunks at window 40, but those chunks exceeded the
body budget. A lack of admitted context there reflects budget selection, not a
semantic answerability decision.

**Interpretation candidate — author review required:** the 18-word window at
k=3 recovered all labeled sources, but context packing preserved only three of
the four required spans. The 40-word setting illustrates whole-chunk rejection
under the chosen small budget. These are stage-specific failure examples, not
evidence that small chunks are generally superior. The lexical-trap probe
illustrates why a positive score cannot establish support.

**Limitations:** queries, short evidence spans and corpus were authored together.
There is no held-out relevance population, significance estimate, generator
evaluation, prompt-token budget or deployed service. Exact span matching does
not measure synthesis, entailment, factuality or citation usefulness. Chunk-size
changes also refit IDF. The apparent success of the 8-word setting should not
be generalized to longer facts, qualifications or real documents.

Full per-query scores, provenance, selected IDs, versions, source-code hashes
and UTC timestamps are retained in ignored local
`outputs/diagnostic-grid-20261201T110124921608Z.json`. That file is a local run
record, not a public asset or relative Markdown link. The table above is the
intentional small textual evidence selection; no visual previews were created.

## Proposed extensions — not executed

- Compare pinned dense and sparse encoders on lexical matches and paraphrases,
  with separate development and held-out queries and refreshed relevance labels.
- Evaluate section-aware chunking, overlap and parent-child context against
  complete evidence requirements, including exceptions, negations and tables.
- Add an explicitly configured LLM adapter with tokenizer-aware budgets and
  independent correctness, citation-support and abstention judgments. Compare
  retrieved context with oracle context before interpreting failure causes.
- Study stale revisions, permission-aware retrieval and deletions in a suitable
  storage system. Measure latency and cost only in a recorded environment.

Fine-tuning can change behavior; retrieval supplies external knowledge. Known
documents that fit a context window may support a simpler long-context approach.
Structured aggregations and exact calculations often need SQL or deterministic
tools. These are architectural choices to evaluate against actual requirements.
