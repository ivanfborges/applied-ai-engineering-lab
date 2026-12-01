# References and scope

- Lewis et al., **Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks** (NeurIPS 2020): [paper](https://arxiv.org/abs/2005.11401).
  Original latent-document RAG formulations; distinguish them from the
  independent retriever plus concatenated prompt discussed in this study.
- scikit-learn, [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
  Corpus-fitted vocabulary, smoothed IDF, tokenization, stop words and L2
  normalization used by the sparse baseline. The local execution record gives
  the installed version; the stable documentation can evolve.
- scikit-learn, [cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
  Normalized dot product and zero-vector library behavior used for the
  independent numerical comparison.
- Repository studies: [Modern Embeddings](../78-modern-embeddings/),
  [Vector Databases](../79-vector-databases/) and
  [Approximate Nearest Neighbors](../80-approximate-nearest-neighbors/).
  Representation, lifecycle and approximation details are developed there;
  their executed records do not establish an executed dense or LLM comparison
  for this topic.

Data are authored, synthetic descriptions of four fictional services. Source
strings such as `synthetic/harbor.txt` are labels, not downloaded documents or
commercial service specifications. Six authored queries and their evidence
requirements are defined beside the corpus in [example.py](example.py).
No public dataset, private document content, cloud SDK or LLM service is used.
