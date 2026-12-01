# Chunk boundaries are part of the retrieval contract

## Granularity and source structure

A chunk should contain enough information to interpret its evidence, yet remain
specific enough to retrieve. An isolated percentage can lose its condition or
exception. A complete document can preserve that relationship while adding
distractors and consuming context. Neither outcome follows from size alone:
the encoder, query, source structure and context selection all matter.

Fixed windows impose a hard length bound. Recursive splitting tries coarser
separators before finer ones, falling back to words or characters when needed.
It does not infer meaning. Structure-aware splitting uses actual document
entities: articles, clauses, headings, tables, functions or conversation turns.
The example uses authored blank-line paragraphs as parents, with word windows
only inside oversized parents. It is not a general recursive splitter or PDF
layout parser. Tables, code and OCR require their own parsing contracts.

## Exact overlap arithmetic

Let $L$ be source length, $C>0$ the window cap, $0\leq O<C$ the overlap and
$S=C-O$ the stride, all measured in the same discrete units. Stop immediately
when a window reaches the end. For $L>0$:

$$
N=\max\left(1,1+\left\lceil\frac{L-C}{C-O}\right\rceil\right).
$$

For $L=0$, $N=0$. This follows from $C+(N-1)S\geq L$.
A `range(0, L, S)` loop without an end-coverage stop can add redundant trailing
windows when overlap is nonzero. The tests exhaustively check small lengths,
caps and overlaps against the count formula and source-position coverage.

With these windows, the exact indexed length is $L+(N-1)O$ for nonempty sources.
The long-source approximation is:

$$
A=\frac{\text{indexed units}}{L}\approx\frac{C}{C-O}=\frac{1}{1-O/C}.
$$

For $L=1600,C=400,O=100$, five windows index 2000 units: amplification 1.25.
The long-source approximation is $4/3$; it is not the exact finite result.
Overlap repeats text, and storing one float32 vector of dimension $d$ per chunk
would require $4Nd$ raw vector bytes. This excludes index structures, metadata,
text, parent storage and replication; the example uses sparse TF-IDF, so it does
not measure dense vector storage or billing.

## Semantic boundaries and the lexical teaching approximation

Represent consecutive sentences or sentence windows by $e_i$ and compute:

$$
\delta_i=1-\frac{e_i^\top e_{i+1}}{\|e_i\|_2\|e_{i+1}\|_2}.
$$

A boundary candidate occurs when $\delta_i>\tau$. A percentile threshold can
adapt to a document's distance distribution, but it can also force boundaries
in homogeneous material. Thresholds, sentence windows and minimum sizes must
be validated for the encoder, language and task. Coherence is not relevance.
Qu, Tu and Bao report inconsistent benefits relative to computational cost in
their evaluated tasks; that motivates a baseline comparison, not a universal
rejection of semantic splitting. See the [paper](https://arxiv.org/abs/2410.13070).

`boundary_ranges` accepts arbitrary finite sentence vectors. It normalizes
them, clips cosine roundoff, uses a strict threshold, applies a hard maximum
number of units and permits a short last group. A zero-vector pair has cosine
zero by explicit convention, hence distance one; it is not proof of a topic
change. The standalone demo uses authored two-dimensional vectors, not fitted
embeddings.

The integrated example instead transforms sentences with frozen document-fitted
TF-IDF. It identifies sentence ends from whitespace words ending in `.`, `!`
or `?`; abbreviations, decimals, multilingual punctuation and OCR can break this
heuristic. Groups have at most three sentences. The subsequent 32-word hard cap
can split a sentence; it takes priority over coherence. There is no overlap in
this branch. This is **lexical similarity boundary detection**, not a dense
semantic-chunking benchmark. Genuine semantic segmentation would require a
documented encoder, tokenizer, truncation policy and extra boundary-encoding
cost measurement. None was run here.

## Metadata and parent-child resolution

The retrieval unit can be a child while the context unit is a parent. In the
example, a parent is one paragraph; its children never cross that paragraph.
Parent lookup verifies document ID, version, source and contained word offsets.
Returned parents are deduplicated. The first hit determines parent order,
equivalent to maximum retrieved-child score because children arrive sorted.
The top-k cutoff applies to children **before** parent deduplication. Repeated
siblings can therefore reduce the number of distinct parent candidates.
Searching all children and aggregating all parent scores would be a different
experiment. More children also give a parent more opportunities for a high
maximum score.

The `children-8-0` control and `parent-child-8-0` configuration have identical
child indexes, scores and hits. Only expansion changes. The context packer
accepts whole units in order, skips units that do not fit, and continues to later
candidates. An oversized parent can be lost even when its matching child fits.
Neighbor expansion, compression or reranking are possible remedies, not
implemented outcomes. Distant definitions and cross-references require more
than local parent expansion.

Production records may additionally need section titles, page/character
offsets, language, effective dates, tenant IDs and authorization groups.
Filtering eligibility and adding titles to embedding inputs are separate
operations. Enrichment changes both representation and token usage, so it
should be evaluated independently. Here source metadata is retained for
provenance and is not prepended to TF-IDF text. There is no authentication,
tenant filtering, temporal selection, atomic index update or deletion service.
Real child search and parent fetch both need eligibility/version enforcement;
putting an ACL in a prompt is insufficient. Word offsets are positions in
`text.split()`, not PDF coordinates or exact character slices.

## Evidence metrics that survive boundary changes

Define $E$ as gold source positions and $U$ as the union of selected positions,
keyed by document ID, version and word index. For nonempty denominators:

$$
\operatorname{EvidenceRecall}=\frac{|E\cap U|}{|E|},\qquad
\operatorname{ContextPrecision}=\frac{|E\cap U|}{|U|}.
$$

Repeated positions are counted once in both metrics. The serialized body length
still counts repeated words, and `repeated_words` is body length minus unique
positions. Deduplicating exact IDs does not merge partially overlapping windows.
The fixed cap charges the actual repeated body words. Headers and model tokens
are excluded; this is a controlled word-budget comparison, not a real context
window guarantee.

Gold annotations are exact unique source quotes defined before segmentation.
They identify required words, not every potentially useful explanatory word.
Consequently, low context precision need not mean harmful content and complete
evidence coverage does not prove an answer is correct. Retrieval and selected
context are scored separately. Empty context has undefined precision (`null`);
the report's mean context precision treats such answerable cases as zero.
Recall and completeness are undefined (`null`) for the unsupported query, which
is excluded from answerable means. Its returned text is still inspected:
positive lexical similarity is not an answerability or abstention policy.

## Comparison contract and limits

All ten configurations share four original documents, one corpus-fitted
vocabulary/IDF, the same query transforms, exact cosine, positive-score filter,
stable chunk-ID ties and whole-unit context packing. TF-IDF uses English
stopwords, smoothed IDF, ordinary term counts and L2 normalization, as described
in the [supplier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
Re-fitting TF-IDF on each strategy's chunks would confound segmentation with
changing term weights. Freezing IDF removes that confound but does not model
the behavior of dense representations or eliminate fragment-length effects.

The corpus and labels are authored together and intentionally simple. There
is no independent test set, confidence interval, statistical comparison,
production traffic, LLM generation, hallucination rate, latency measurement or
managed-service cost experiment. The runs are diagnostic demonstrations and
must not be used to select a generally optimal size or threshold.

## Dated execution records

Three local CPU runs executed on **2026-12-01**, using Python 3.11.14,
NumPy 2.4.6 and scikit-learn 1.9.1. No randomized step or seed is involved.
There are 138 source words across four documents and eight paragraph parents.
Each run evaluates all ten configurations on the same six questions. Macro
means below include the five answerable questions only, rounded to three
decimals. Exact positions, scores and selected text remain in ignored JSON.

1. **Initial hypothesis:** segmentation and overlap change redundancy and evidence admission under a fixed cap. Configuration: top-k 3, 40 body words; record `2026-12-01-analytical-01.json`, created 13:54:46 UTC.
2. **Follow-up hypothesis:** reducing candidate depth exposes missing evidence in small children, and parent expansion can recover it. Only top-k changes to 1; cap stays 40. Record `2026-12-01-analytical-02-top1.json`, created 13:57:04 UTC. This was added after observing saturation in run 1, not a preregistered or held-out comparison.
3. **Follow-up hypothesis:** a tighter cap can discard a correct hit because the entire unit must fit. Only cap changes from run 1 to 24; top-k stays 3. Record `2026-12-01-analytical-03-budget24.json`, created 13:57:15 UTC. Also a diagnostic follow-up, not a test-set evaluation.

| Configuration | Index chunks | Indexed words | Run 1 precision | Run 2 recall | Run 3 recall |
|---|---:|---:|---:|---:|---:|
| fixed-8-0 | 20 | 138 | 0.667 | 0.625 | 1.000 |
| fixed-8-4 | 32 | 250 | 0.735 | 0.625 | 1.000 |
| fixed-16-0 | 11 | 138 | 0.450 | 0.889 | 0.889 |
| fixed-16-4 | 12 | 170 | 0.430 | 0.933 | 0.933 |
| fixed-32-0 | 7 | 138 | 0.357 | 1.000 | 0.000 |
| structure-32 | 8 | 138 | 0.494 | 1.000 | 1.000 |
| children-8-0 | 20 | 138 | 0.639 | 0.625 | 1.000 |
| parent-child-8-0 | 20 | 138 | 0.494 | 1.000 | 1.000 |
| lexical-0.5 | 19 | 138 | 0.736 | 0.689 | 1.000 |
| lexical-0.9 | 13 | 138 | 0.736 | 0.800 | 1.000 |

**Observed results:** run 1 has recall 1.000 and complete evidence in 5/5
answerable cases for every configuration. Overlap at size 8 increases indexed
words from 138 to 250 (amplification 1.812), and repeats 24 body words summed
over the five answerable contexts, versus zero without overlap. At size 16,
overlap raises indexed words to 170 and repeats 12 context words. This is word
work, not a measured embedding bill.

Run 2's matched child-only and parent-child paths have the same retrieved hits.
Expansion changes mean recall from 0.624603 to 1.000, complete evidence from
2/5 to 5/5, and mean precision from 0.800 to 0.551048. This comparison isolates
expansion on these questions. It does not establish that expansion always helps.

Run 3's `fixed-32-0` loses all gold evidence after context packing (0/5 complete,
mean recall 0.000); six candidate units are skipped across the five answerable
cases. Its matching large windows cannot fit the 24-word cap. This is a packing
effect, not proof of failed source indexing. The unsupported inspection-fee
question retrieves positive lexical hits under every configuration in all
three runs; it has no annotated answer and is excluded from recall means.

**Interpretation candidates — author review required:** overlap's extra work
does not improve recall in the saturated initial configuration. Parent
expansion can repair fragmented evidence when depth is constrained, while
spending more context on words outside the gold spans. Whole-unit admission
can dominate the effect of retrieval. Threshold differences affect lexical
segmentation, but these runs do not evaluate dense semantic boundaries or
establish a preferred threshold. Review annotation completeness, meaningfulness
of precision, parent structure and comparison fairness before adopting any
conclusion. Tiny authored queries, follow-up selection and absent held-out data
limit every interpretation.

JSON SHA-256 fingerprints, in run order (full records remain ignored):

```text
01 70770591e5b65c507fe8fba258dc5cc888edf80f1c358ae4ec1a14a12567d45d
02 a9bc0d57f08a156a96a55a4d4bdd0f3cda58dc5a7a26360bd084632ead81d55e
03 a8f0a7c15af02ca3ec1b94cbc23d8b78d16c9787133a006670d89863fa02f28f
```

The separate `from_scratch.py` demonstration also executed: five windows,
2000 indexed units, adjacent distances approximately `[0, 1, 0, 0.292893]`,
and authored-vector groups `[0, 2)` and `[2, 5)`. This is deterministic arithmetic
and a vector-mechanism demonstration, not sentence-embedding evidence.

## Proposed extensions at the analytical handoff — historical status

These were unexecuted when the analytical record above was written. The later
[visual laboratory](VISUAL_LAB.md) separately executes synthetic recursive,
similarity-boundary, metadata and dense retrieval diagnostics. Its nine-document
corpus and word caps are different. Held-out evaluation, complete model-token
prompt budgeting, layout-aware tables and generated-answer evaluation below
remain proposals; the visual phase does not establish those outcomes.

- Separate development and held-out document families and query types; include paraphrases, cross-references and parsing failures.
- Replace word caps with encoder-compatible token accounting, reserving headers, special tokens, instructions and answer space.
- Compare dense semantic boundaries and a recursive baseline while holding the retrieval encoder fixed; measure boundary-encoding work separately.
- Test layout-aware table handling, metadata enrichment and eligibility filtering independently of segmentation.
- Evaluate generated answers against oracle and retrieved contexts only after a generator and evaluation contract exist.
