# Primary sources and provenance

- Reimers and Gurevych (2019), [Sentence-BERT](https://aclanthology.org/D19-1410/):
  independent sentence representations using Siamese/triplet architectures;
  background for the distinction between sentence encoders and joint pair scoring.
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41):
  pinned public model files, Apache-2.0 license, 384D sentence vectors, mean pooling,
  contrastive training and default 256-word-piece limit. The English model is an
  educational example; no claim of Portuguese/domain adequacy is made.
- [SentenceTransformer API](https://sbert.net/docs/package_reference/sentence_transformer/model.html):
  revision, local file loading, CPU selection and encoding options. Consult the
  installed version as well as this evolving reference.
- [Sentence Transformers installation](https://sbert.net/docs/installation.html):
  upstream dependencies and supported inference options. This repository declares
  its bounded `embeddings` extra centrally rather than maintaining a topic requirements file.
- [Scikit-learn TF-IDF API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
  and [cosine API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html):
  document-fitted lexical baseline and independent numerical comparison.

Primary model/API sources checked on 2026-11-30. The model revision is
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; package ranges are not a lockfile.
Actual versions belong in each execution record. The corpus and four-vector
fixture are synthetic and defined in the scripts; no external evaluation
dataset is used. Downloaded weights/configuration remain ignored, with upstream
license and provenance recorded here; they are not redistributed in Git.

## Additional sources consulted for the visual laboratory

- [Scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html):
  fit/transform behavior and explained variance. Document PCA is fitted once;
  query vectors are transformed with that same basis.
- [Plotly standalone HTML exports](https://plotly.com/python/interactive-html-export/):
  embedding Plotly.js to support offline interactive files. The runtime and its
  license remain in the generated files; replacing it with a CDN would change
  their offline contract.
- [Cross-encoder MiniLM model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
  and [CrossEncoder API](https://sbert.net/docs/package_reference/cross_encoder/model.html):
  pairwise scoring, local loading and activation configuration. Reranker revision
  `233902d25c440f23af6f7d6e94d2946bac0bee0a`, Apache-2.0 weights. This lab reports
  its own tiny synthetic-corpus results, not upstream performance tables.
- Van den Oord, Li and Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748):
  primary contrastive representation-learning background. The visual experiment
  directly optimizes a few synthetic vectors and does not reproduce that paper's
  model or reported evaluations.
- The installed Sentence Transformers 5.7.0 implementation was inspected for
  `preprocess`, actual contextual token states, the model's pooling/Normalize
  chain and raw cross-encoder logits. The installed Streamlit package supplied
  version-matched documentation for caching, charts, widgets, agent API and AppTest.

These additions were consulted on 2026-11-30. The visual phase uses newly
authored fixtures and separate run records; it does not replace analytical evidence.
