# References and implementation boundaries

Consulted on 2026-12-01. No external dataset is used; the full fictional corpus
and exact evidence annotations are authored in [example.py](example.py).

- Renyi Qu, Ruixuan Tu and Forrest Bao, [Is Semantic Chunking Worth the Computational Cost?](https://arxiv.org/abs/2410.13070), 2024. Evaluates semantic chunking across retrieval-related tasks. Its findings concern those tasks and configurations; this study does not reproduce the paper's benchmarks.
- scikit-learn, [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) and [text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html). Primary references for frozen vocabulary/IDF transforms, normalization and tokenization. The executed version is recorded in the notes and JSON.
- LangChain, [recursive text splitting](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter). Ordered separator fallback and character-based defaults. The framework is not installed or used by this topic, and this example's lengths are words.
- LangChain source, [ParentDocumentRetriever](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/retrievers/parent_document_retriever.py). A concrete implementation of separate child indexing and parent storage. Linked for architectural context; this study implements its small teaching path directly and does not claim API compatibility.

Repository context: [Day 78 embeddings](../78-modern-embeddings/),
[Day 79 vector databases](../79-vector-databases/),
[Day 80 ANN](../80-approximate-nearest-neighbors/) and
[Day 81 RAG architecture](../81-rag-architecture/).

Visual implementation references, also consulted on 2026-12-01:

- Sentence Transformers, [SentenceTransformer API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html): CPU selection, local-only loading, normalization and the model constructor. The lab's long-input mean-of-subwindows policy is its own educational choice.
- scikit-learn, [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html): full-SVD shared projection and explained variance. Projection coordinates are not used for retrieval.
- Plotly, [3D scatter plots](https://plotly.com/python/3d-scatter-plots/) and [JavaScript axes](https://plotly.com/javascript/axes/): original-space hover information, camera interaction and current `title.text` configuration.
