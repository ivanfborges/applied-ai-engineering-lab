# References and provenance

Primary documentation consulted on **2026-11-30**. Product names, APIs and hosting
options can change; these links support architectural discussion, not an executed
comparison of services.

- [FAISS index families](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes): Flat, HNSW, IVF and PQ storage/search distinctions.
- [FAISS metrics and distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances): normalized inner product for cosine and squared L2 semantics.
- [FAISS getting started](https://github.com/facebookresearch/faiss/wiki/Getting-started): float32 matrices, training, adding and searching.
- [FAISS CPU package](https://pypi.org/project/faiss-cpu/): CPU wheel distribution, supported platforms and MIT license metadata. The locally executed version is recorded with the experiment; declared ranges are not a lock.
- [pgvector documentation](https://github.com/pgvector/pgvector): SQL operators, HNSW/IVFFlat, filtering and iterative scans (introduced in 0.8.0).
- [Pinecone data modeling](https://docs.pinecone.io/guides/indexes/data-modeling): record IDs, vector values and metadata.
- [Weaviate hybrid search](https://docs.weaviate.io/weaviate/concepts/search/hybrid-search): vector and BM25 retrieval with fusion.
- [Google Cloud Vector Search overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/vector-search/overview): managed index/endpoint search and ScaNN. The historical Vertex AI documentation link currently redirects to Gemini Enterprise Agent Platform documentation; this study retains the roadmap's name and does not assume all Google retrieval products have the same resource model.
- [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html): centroid training used by the teaching IVF implementation.
- [FAISS index IO and tuning](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning): index serialization and search-parameter controls; serialized bytes are kept distinct from runtime RAM.
- [Plotly offline HTML export](https://plotly.com/python/interactive-html-export/): bundling the runtime for standalone local exploration. The visual lab embeds JavaScript rather than requiring a CDN.

## Data and implementation provenance

All executed vectors and queries are generated locally from NumPy's seeded
Gaussian generator. The six-row filtering counterexample is constructed in code.
Neither is a public document dataset, learned embedding benchmark or relevance
annotation set. No external dataset or pretrained model is downloaded by either
example. The code was developed for this educational study; it does not reproduce
the complete FAISS or database implementations.
