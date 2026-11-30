# Modern embeddings: representation before retrieval

## What a dense vector represents

A text embedding function $f_\theta:\mathcal X\to\mathbb R^d$ learns coordinates
that serve a training objective. The coordinates are generally distributed
features; individual axes need not have human-readable meanings. A TF-IDF vector
has explicit lexical coordinates, while a dense encoder can generalize across
wording. Neither representation universally dominates the other. Exact IDs,
rare terms and numeric constraints can favor lexical or structured retrieval.

Static embeddings associate a word type with a fixed vector. Contextual encoders
condition token states on surrounding text, so the two senses of “bank” can
differ. A contextual token model still needs suitable aggregation and training
to produce useful sentence embeddings. Mean pooling arbitrary language-model
states is not automatically a retrieval model.

A common encoder path is tokenization, contextual token states, pooling, optional
projection and normalization. Bi-encoders compute document vectors once and
query vectors independently; cross-encoders jointly score query/document pairs.
Cross-encoders can examine finer interactions but usually rerank a retrieved
subset. They cannot recover evidence missing from that subset. Multi-vector
methods retain finer representations with greater index and scoring costs.
This implementation uses one vector per input and exact exhaustive scoring.

## Pooling and contrastive training

For states $H\in\mathbb R^{n\times h}$ and inclusion mask $m_i\in\{0,1\}$:

$$
p=\frac{\sum_{i=1}^{n}m_i h_i}{\sum_{i=1}^{n}m_i}.
$$

The mask excludes padding from both numerator and denominator. Which special
tokens or prompt tokens participate is model-specific. All-padding sequences
are rejected by the educational implementation; inventing a denominator does
not give an empty sequence meaning. Included states can cancel to a zero vector,
which then cannot be normalized. CLS, max, last-token and learned pooling are
alternatives whose suitability depends on architecture and training.

One common contrastive objective for query $q_i$, positive $p_i$ and a batch of
candidate documents is:

$$
\mathcal L_i=-\log\frac{\exp(s(q_i,p_i)/\tau)}{\sum_{j=1}^{B}\exp(s(q_i,p_j)/\tau)},
\qquad \tau>0.
$$

Training rewards the positive relative to the candidates. Lower temperature
sharpens the candidate distribution; it is not a generation sampling setting
here. In-batch negatives can contain false negatives. Hard negatives should
distinguish answering the question from sharing its topic. Poor labels can teach
the wrong neighborhood. This study performs inference only; it does not train
an encoder or implement this loss.

Sentence similarity and short-query/long-document retrieval have different
roles. Some retrieval models require query/document prefixes, prompts or routes.
The chosen MiniLM sentence encoder uses the same encoding path for both in
this example. Do not generalize that configuration to other models.

## Geometry and metric contracts

For finite nonzero vectors $a,b$ in the same coordinate system:

$$
a^\top b=\|a\|_2\|b\|_2\cos\theta,
\qquad s_{\cos}(a,b)=\frac{a^\top b}{\|a\|_2\|b\|_2}.
$$

Cosine ranges from $-1$ to $1$. Negative alignment is not linguistic
contradiction, and zero alignment is not statistical independence. Cosine
distance $1-s_{\cos}$ ranges from $0$ to $2$ and must be minimized. Dot products
must be maximized and include norm information. Euclidean distance
$\sqrt{\sum_j(a_j-b_j)^2}$ must be minimized and includes magnitude effects.

Cosine distance is not a metric on arbitrary nonzero vectors: different positive
scalings have distance zero. Even on the unit sphere it can violate triangle
inequality. For unit vectors at angles $0^\circ,60^\circ,120^\circ$, the end-point
cosine distance is $1.5$, while the two intermediate distances sum to $1$.
Angular distance $\arccos(s_{\cos})$ and Euclidean chord distance are metrics on
the unit sphere. Their directional interpretation identifies positive scalings.

Writing $\hat a=a/\|a\|_2$ and $\hat b=b/\|b\|_2$:

$$
\|\hat a-\hat b\|_2^2
=\|\hat a\|_2^2+\|\hat b\|_2^2-2\hat a^\top\hat b
=2(1-s_{\cos}(a,b)).
$$

Thus normalized dot, cosine and normalized Euclidean distance give equivalent
exact rankings in real arithmetic. Their scores are not equal. Approximate
indexes, near ties, quantization and floating-point arithmetic may change
candidates or ordering. The ranking helper resolves **exact** ties by original
document order; it does not group numerically close scores into invented ties.

For a fixed nonzero query, equal nonzero document norms suffice for ranking
equivalence: the query norm is constant across candidates. Normalizing only
documents can therefore preserve that ranking, although score identities and
comparability across queries still require care. Normalizing both roles makes
the unit-vector identity explicit. Removing magnitude can harm a model trained
to use norms; choose the metric according to the model and evaluated task.

The reference uses float64, scales rows before normalizing to support very small
and large finite values, clips roundoff in cosine and rejects unrepresentable
raw scores. Direct Euclidean differences avoid the cancellation of the expanded
norm formula for nearby points, at the cost of a large intermediate. This is
educational batch logic, not a substitute for an optimized retrieval library.

## Geometry does not validate semantic quality

Unit-normalized embeddings can remain anisotropic, concentrating in preferred
directions. Some documents become frequent neighbors (hubness). For independent
uniform unit vectors in $d$ dimensions, the dot product has mean $0$ and variance
$1/d$. Those assumptions do not describe every trained embedding distribution;
the analytical scripts do not run a random-dimension concentration experiment.
The separate [visual laboratory](VISUAL_LAB.md) later executes that experiment
with its own configuration and evidence record.

A similarity of $0.9$ is not 90% confidence. Calibrate a decision threshold with
representative labeled data and the costs of errors. Domain, language, document
length and model revision can shift score distributions. Topical similarity can
survive a negation or an incorrect article number. A generative answer needs
relevant evidence and factual checks beyond nearest-neighbor retrieval.

For a real application, construct query/document judgments with hard negatives,
use source/document/temporal splits as appropriate, and keep model selection and
threshold calibration separate from the held-out test. Recall@K concerns missed
evidence; MRR and nDCG concern ranking; generation quality and faithfulness need
their own evaluation. This topic deliberately does not assign approved judgments
or report retrieval effectiveness metrics on its tiny authored fixture.

Version the encoder revision, tokenizer, role prompts, pooling, normalization,
dimension, dtype, preprocessing and chunking alongside document IDs. Vectors
from different revisions can be incompatible even with equal dimensionality.
Re-embed into a separate index for evaluation before switching a real system.
Normalization does not align unrelated coordinate systems.

Raw storage is $Ndb$ bytes for $N$ vectors, $d$ dimensions and $b$ bytes/component.
One million 768D float32 vectors require 3.072 GB (about 2.86 GiB) before index,
metadata and replication overhead. This is arithmetic, not an executed storage
or latency benchmark. Greater dimension does not establish greater quality;
arbitrary truncation is not a justified dimension reduction strategy.

## Execution record — 2026-11-30

These are new local CPU executions by Codex, with interpretation candidates
marked **author review required**. They are not the author's conclusions.

**Environment.** Windows; Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1,
Torch 2.15.0+cpu, Sentence Transformers 5.7.0, Transformers 5.15.1, tokenizers
0.22.2 and huggingface-hub 1.33.0. The bounded `embeddings` extra is declared in
the root project. Nine packages were added to the existing stable environment;
no installed package was replaced. `uv --no-cache --offline pip check --python
.local/environments/n09-full-2026-11-13/Scripts/python.exe` reported 102 compatible
installed packages. Model acquisition was an explicit online preparation step;
default inference and integration tests ran with local files.

### Synthetic geometric control

**Hypothesis:** raw metric rankings can differ with magnitude, while normalizing
both roles yields equivalent exact rankings.

**Configuration:** `from_scratch.py`; float64 query $(1,0)$ and documents
$A=(2,0.2)$, $B=(0.9,0.4)$, $C=(-1,0)$, $D=(1,1)$; positive scale control 10.
No random sampling, learned encoder or text relevance labels participate.

**Observed result:**

| Metric | Raw best-to-worst order | Unit-normalized order |
|---|---|---|
| Cosine, descending | A, B, D, C | A, B, D, C |
| Dot, descending | A, D, B, C | A, B, D, C |
| Euclidean, ascending | B, D, A, C | A, B, D, C |

The maximum absolute unit-distance identity residual was
$2.5847379792054426\times10^{-16}$. Multiplying all document vectors by 10
changed cosine by a maximum absolute value of 0 in this run.

**Interpretation candidate — author review required:** this fixture illustrates
how direction and magnitude answer different geometric questions and why the
unit-vector identity changes raw metric comparisons. **Limitation:** four
chosen vectors establish no semantic retrieval or floating-point guarantee for
arbitrary data.

### Pinned pretrained encoder versus TF-IDF

**Hypothesis:** learned dense and lexical representations can rank paraphrases
and topical distractors differently.

**Configuration:** seven authored English documents D1–D7 and three queries
Q1–Q3 in `example.py`; corpus SHA-256
`a5dc47a73c40e551b82b5fd5ac69038fcd536874c4f03ec78813884dc215c23e`.
MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU, seed 78,
one Torch thread, eager attention and batch size 8. The encoder outputs float32
vectors, promoted to float64 for scoring. The model's own Normalize module
already produces near-unit vectors; explicit NumPy normalization makes the
scoring contract visible. All inputs fit the 256-token limit including special
tokens. TF-IDF uses default word unigrams, lowercasing and L2 normalization, with
vocabulary/IDF fitted on documents only. No stemming or relevance judgments are used.

**Run provenance:** the lexical-only record is
`outputs/run-20261130T221230526720Z.json`. Initial dense execution began at
22:14:11 UTC and wrote `outputs/run-20261130T221607527608Z.json`.
After replacing a deprecated dimension accessor and clarifying normalization
metadata, a separate execution began at 22:17:20 UTC and wrote
`outputs/run-20261130T221733244906Z.json`. Both dense score matrices were
identical in these local runs. The initial record remains unchanged, including
its older `raw_document_norms` field name; those were encoder output norms,
already normalized by the model. The newer record calls them
`encoder_document_norms`. These ignored records are local reproduction evidence,
not linked public assets or a general determinism guarantee.

**Observed result:** document embeddings had shape $(7,384)$ and queries
$(3,384)$. Each score matrix had shape $(3,7)$.

| Query | Dense top three (cosine, rounded) | TF-IDF top three (rounded) |
|---|---|---|
| Q1: spend less on cloud computing | D1 0.674862; D4 0.522262; D3 0.383255 | D3 0.302450; D1 0.285127; D4 0.285127 |
| Q2: store semantic vectors | D5 0.551142; D7 0.176250; D1 0.080079 | D1, D2, D3: all 0; every document tied |
| Q3: improve physical fitness | D6 0.525346; D7 0.116708; D1 0.043363 | D6 0.408248; D1 0; D2 0 |

D1 discusses cost reduction, D4 increasing infrastructure capacity, D3 Cloud Run
deployment, D5 vector storage, D6 exercise and D7 general model learning. Read
the exact text in the script before assigning relevance. Q2 is entirely out of
the fitted TF-IDF vocabulary (for example, `store`/`stores` and `vectors`/`vector`
are different tokens). Its ordering is the documented tie policy, not a preference.
For Q3 the zero-score tail is also a tie, not positive retrieval evidence.

Encoder document norms ranged from 0.9999999591 to 1.0000000478.
Normalized cosine/dot had maximum absolute difference 0. The maximum absolute
unit-distance identity residual was $6.661338147750939\times10^{-16}$, and all
three normalized full rankings agreed for these queries.

**Interpretation candidate — author review required:** the learned representation
connected the storage paraphrase to D5 despite the lexical OOV case. It also
ranked capacity-increase D4 second for the cost-reduction query, illustrating
why topical proximity needs relevance review. **Limitations:** seven authored
documents, three queries, one English encoder and no approved labels, held-out
evaluation, multilingual assessment, latency benchmark or production evidence.
These scores establish no general winner between dense and lexical retrieval.

### Validation boundary

The numerical and integration checks cover metric identities, sklearn agreement,
scale invariance, finite extremes, invalid inputs, zero-vector rules, triangle
inequality counterexample, exact ties, masked pooling, document-only TF-IDF
fitting and actual cached CPU encoder behavior. The full topic test includes
the real model and does not silently skip missing resources. Repository-wide
syntax and internal-link checks are separate from the focused numerical suite.
No GitHub math render, browser, full-curriculum CI or scientific author review
is implied by these local checks.

The final focused command was `python scripts/validate_repo.py tests --scope
06-rag-semantic-search/78-modern-embeddings`: **36 passed**, no skips,
deselections or pytest warnings, using the stable interpreter above. An earlier
deliberately partial run passed 35 with the neural test deselected; the first
full run passed 36 with one dimension-accessor deprecation warning, subsequently
removed by using the current API. These are topic-scoped results, not a
full-curriculum test run or an executed GitHub Actions workflow.

## Suggested follow-ups — status at the end of the analytical phase

- Label paraphrases, negations, identifiers and topical distractors, then evaluate
  dense and TF-IDF retrieval on a separate held-out query set.
- Compare a multilingual retrieval encoder on Portuguese examples with its
  documented query/document configuration.
- Measure similarity concentration on seeded random unit vectors and compare
  it to an actual learned embedding distribution.

These suggestions are separate from the synthetic geometry and retrieval runs
recorded above. They have no measured outcomes here.

The subsequent [visual phase](VISUAL_LAB.md) implements concentration and a
48-document dense/lexical comparison with newly authored provisional judgments.
Its records do not replace this historical analytical status. A held-out
relevance study and a Portuguese multilingual-encoder comparison remain unexecuted.
