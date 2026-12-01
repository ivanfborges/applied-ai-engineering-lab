# Primary references and implementation sources

- Carbonell and Goldstein (1998),
  [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf).
  Original relevance/novelty objective. The educational implementation fixes
  initialization, signed cosine and stable ties explicitly.
- Sentence Transformers,
  [Cross-encoder usage](https://sbert.net/docs/cross_encoder/usage/usage.html)
  and [CrossEncoder API](https://sbert.net/docs/package_reference/cross_encoder/model.html).
  Joint pair scoring, identity versus sigmoid activation and local model loading.
- [Pinned MS MARCO MiniLM-L6-v2 model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
  English pretrained reranker, Apache-2.0 model license. Pinning identifies the
  weights; it does not validate the fixture's domain or freeze dependencies.
  Published model-card benchmark numbers are not this study's results.
- scikit-learn,
  [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
  and [ndcg_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html).
  TF-IDF baseline and independent metric agreement in tests.

The eight documents, two queries and all relevance/evidence labels are
code-defined synthetic fixtures. No public evaluation dataset is downloaded.
The cross-encoder's pretraining/fine-tuning corpus is separate from this
diagnostic collection. Primary API/model/MMR sources were checked on 2026-12-01;
execution uses the versions recorded with each run, not a claim that ranges
are a reproducible lockfile.

The separate visual laboratory also uses the official
[Transformers model-output contract](https://huggingface.co/docs/transformers/main_classes/output)
for actual per-layer/head self-attention, and
[PyTorch CUDA synchronization](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html)
for its optional GPU timing branch. Attention is a measured internal quantity,
not an automatically faithful explanation. CPU evidence and unexecuted CUDA
paths remain distinct in the visual guide.
