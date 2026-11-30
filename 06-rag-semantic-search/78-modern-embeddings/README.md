# Day 78 — Modern Embeddings

[Module 6](../README.md) · [Roadmap](../../ROADMAP.md)

An embedding maps an input into a learned vector space. Text encoders can put
paraphrases near one another, but the meaning of a neighborhood depends on the
training objective, pooling, language and task. Similarity is neither a
probability nor proof that a document answers a question.

This study asks **when direction and magnitude change retrieval, and what
normalization does to exact rankings**. It connects a NumPy geometry reference
to a small, real pretrained sentence encoder and a TF-IDF baseline. Both text
and geometric fixtures are hand-authored **synthetic data**. No external
evaluation dataset, paid API, GPU, vector database or LLM generation is used.

## Read and run

| File | Purpose |
|---|---|
| [notes.md](notes.md) | Representation, pooling, contrastive objectives, metric derivation, trade-offs and dated execution evidence |
| [from_scratch.py](from_scratch.py) | Validated batch normalization, cosine/distance/dot, exact ranking and masked mean pooling |
| [example.py](example.py) | Pinned CPU encoder, truncation guard, corpus-fitted TF-IDF and dated JSON records |
| [tests/test_embeddings.py](tests/test_embeddings.py) | Numerical contracts, sklearn agreement and required cached-model integration |
| [interview_questions.md](interview_questions.md) | Questions connecting geometry to retrieval decisions |
| [references.md](references.md) | Primary sources, model provenance and license |

From the repository root, use stable Python 3.11+ and the canonical dependencies
in [pyproject.toml](../../pyproject.toml). For the geometry and lexical paths:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/78-modern-embeddings/from_scratch.py
python 06-rag-semantic-search/78-modern-embeddings/example.py --lexical-only
```

For real embeddings, install the optional extra and explicitly prepare the
public model while online. The download is roughly 90 MB of weights plus small
configuration/tokenizer files, under this topic's ignored `outputs/model-cache/`.
The model weights use Apache-2.0; repository code retains its own license.

```powershell
python -m pip install -e ".[dev,nlp,embeddings]"
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/78-modern-embeddings/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/78-modern-embeddings
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The default run and tests use local model files, CPU inference, one Torch
thread, seed 78 and eager attention; they do not download resources. Missing
dependencies or an incomplete model cache fail explicitly. `--prepare-model`
downloads only the pinned inference files and exits without running an experiment.
The full topic test requires that preparation and does not skip neural integration.
For a deliberately partial check without model resources, select
`python -m pytest -q 06-rag-semantic-search/78-modern-embeddings/tests/test_embeddings.py -k "not real_pinned_cpu_encoder"`.

The encoder is `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`: 384 dimensions and a 256-token
sequence limit. This is an English educational choice, not a recommendation for
Portuguese retrieval. The script checks token lengths, including special tokens,
and rejects inputs that would be truncated. It uses the model's sentence encoding
for both roles, without inventing query/document prefixes. Other retrieval
models may require role-specific instructions or encoding routes.

The pinned model already contains a normalization module. Explicit NumPy
normalization makes the comparison contract visible and removes small norm
roundoff; it does not create a second representation model. The magnitude
control is the separate four-vector synthetic experiment.

## What to inspect

- The four-vector control gives cosine, dot-product and Euclidean rankings
  different answers before normalization. Positive rescaling preserves cosine.
- On unit vectors, $\|\hat q-\hat d\|_2^2=2(1-\cos(q,d))$.
  Maximizing cosine/dot and minimizing Euclidean distance yield equivalent
  exact rankings, subject to ties and numerical precision.
- The text example prints all three queries' dense and TF-IDF top-three results,
  full score matrices and identity errors. TF-IDF fits only on documents.
  An all-zero lexical query means no vocabulary overlap; its tied ordering is
  document order and carries no relevance evidence.

Every text run writes a new timestamped `outputs/run-*.json` containing the
fixture, model revision, configuration, versions, observations and pending
interpretation candidate. These records and model files remain ignored; the
small public analytical evidence summary lives in [notes.md](notes.md). The
separate visual phase and its newly executed experiments are documented below.

## Interactive visual laboratory

The [visual guide](VISUAL_LAB.md) explains 15 experiments: analytical 2D/3D
geometry and metric surfaces, radial normalization, exact rankings, real
48-sentence embeddings and PCA, negation/identifier probes, actual contextual
pooling, CPU contrastive SGD at three temperatures, high-dimensional random
directions, anisotropy/hubness, live semantic search, dense/TF-IDF/RRF retrieval,
real cross-encoder reranking and theoretical storage/search work.

- [visualizations.py](visualizations.py): one CLI for listing, individual demos,
  full/quick runs and explicit model preparation.
- [visual_core.py](visual_core.py) and [visual_data.py](visual_data.py): reusable
  calculations, synthetic fixtures and provisional relevance judgments.
- [visual_html.py](visual_html.py) and [visual_render.py](visual_render.py):
  offline HTMLs and calculated GIF/PNG exports.
- [app.py](app.py): arbitrary local query inference with cached documents and
  document-fitted PCA; static HTML supports precomputed queries only.
- [Numerical/integration tests](tests/test_visual_core.py),
  [real temporary exports](tests/test_visual_rendering.py) and
  [live-query AppTest](tests/test_visual_app.py): separate software evidence.

```powershell
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --prepare-model
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --all --quick
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --all --skip-model
python -m streamlit run 06-rag-semantic-search/78-modern-embeddings/app.py --server.address=127.0.0.1 --server.fileWatcherType=none
```

Six inspected files are **preview candidates for author review**, deliberately
unignored; copying them here is not publication approval. Full HTMLs, supplementary
images, caches and records stay ignored. These three inline previews total
997,933 bytes; the linked animations keep initial page weight bounded.

![Analytical angle, magnitude and normalization controls](assets/01_cosine_similarity_geometry.gif)

![Real encoder vectors projected into two PCA components; manual categories and lossy geometry](assets/06_semantic_embedding_space_2d.png)

![Measured original-space cosine for paraphrases, negation, bank senses and identifiers](assets/07_semantic_similarity_heatmap.png)

Additional candidates: [radial L2 normalization](assets/04_l2_normalization.gif),
[actual synthetic contrastive optimization](assets/09_contrastive_learning.gif)
and [random-direction concentration](assets/10_similarity_concentration.gif).
The guide records actual file sizes, budget exceptions, run configurations and
limits. Public root README visual descriptions await author approval.

## Boundaries and takeaways

The NumPy functions explain geometry; they are not an embedding training system
or a scalable search engine. Exact pairwise distances allocate a query-by-document-
by-dimension intermediate. Zero vectors are valid for dot/Euclidean calculations
but have undefined cosine. Shapes and nonfinite values fail explicitly.

Normalization removes norm information, not anisotropy or semantic errors.
Equal dimensions do not make vectors from different models compatible.
Negation, identifiers and topical distractors require evaluation beyond a
similarity score. This seven-document example has no approved relevance labels
and establishes no retrieval winner, generalization result or production claim.
**Author review required** for the recorded interpretation candidates and any
relevance judgments; automated validation is separate from that review.
