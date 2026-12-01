# Primary references

- Cormack, Clarke and Büttcher (2009),
  [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf).
  [DOI: 10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114).
  Rank-based combination and the original constant-60 investigation. The paper's
  findings do not imply that hybrid retrieval always wins.
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval*,
  [Okapi BM25](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html).
  Probabilistic retrieval, TF saturation and length normalization. This study
  explicitly uses a positive log1p IDF variant and unique query terms.
- Apache Lucene,
  [BM25Similarity IDF documentation, version 10.3.1](https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html).
  Primary implementation documentation for the positive log1p IDF variant.
  This example does not reproduce Lucene's analyzer, field statistics or norm
  encoding and does not assert score equality with Lucene.
- Sentence Transformers,
  [Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html).
  Independent encoding, similarity search and query/document encoding contracts.
- Sentence Transformers,
  [all-MiniLM-L6-v2 model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md).
  English shared encoder, 384 dimensions and default 256-wordpiece truncation;
  this example rejects overlong input. The public model is Apache-2.0 licensed.
  Its training-data description is model provenance, not a dataset evaluated here.
- pgvector,
  [Filtering](https://github.com/pgvector/pgvector#filtering) and
  [Hybrid search](https://github.com/pgvector/pgvector#hybrid-search).
  Approximate-index filtering, iterative scans and lexical/dense combination.
  These are architectural references; no PostgreSQL instance or SQL was executed.

All retrieval documents, queries, metadata and relevance labels in
[example.py](example.py) are synthetic and assistant-authored for this study.
No external evaluation dataset is downloaded. Author review of these judgments
and the interpretation candidates remains pending.

## Visual-laboratory implementation references

- Plotly, [JavaScript function reference](https://plotly.com/javascript/plotlyjs-function-reference/).
  `Plotly.react` updates the offline charts from shared controls; the generated
  gallery bundles the runtime rather than relying on a CDN.
- SciPy, [binomial distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html).
  The filtering model uses `binom.sf(K-1, L, p)` for independent candidate
  eligibility. The rank-correlated simulation has a different count distribution.
- Sentence Transformers, [model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html).
  Local-only loading, immutable revision selection, CPU configuration and
  normalized encoding. Alternative-model support is not evidence of execution
  or suitability of another encoder.
