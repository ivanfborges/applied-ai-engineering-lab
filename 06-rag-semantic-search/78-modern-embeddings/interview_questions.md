# Modern embeddings: interview questions

1. **What is learned when text becomes an embedding?** A coordinate system that
   serves relationships in training data and objectives. It is not a lossless
   compressed document or a universally meaningful semantic space.
2. **Why does pooling matter after a Transformer?** Token states need aggregation
   for single-vector retrieval. Padding must not influence a mean; special-token
   inclusion and the pooling strategy must match the model's training.
3. **When are cosine, dot and Euclidean rankings equivalent?** For unit vectors,
   normalized dot equals cosine and squared Euclidean distance equals twice
   cosine distance. Equal document norms also suffice for a fixed query's
   ranking. Exact ties and floating-point near ties require an ordering policy.
4. **Is cosine distance a mathematical metric?** Not generally. Positive rescalings
   have zero cosine distance, and $1-\cos$ can violate triangle inequality even
   on the sphere. Angular distance is a metric on unit directions.
5. **Should every embedding be normalized?** Follow the training objective and
   intended scoring function, then evaluate. Unit normalization makes inner
   products useful for cosine search but discards norm information.
6. **Can equally sized embeddings from different models be compared?** Equal
   dimensionality does not align coordinates. Use compatible encoders or an
   explicitly learned and evaluated alignment. Version and rebuild indexes when
   the representation changes.
7. **Does 0.85 similarity mean 85% relevance?** No. It is an uncalibrated geometric
   score. Thresholds depend on the corpus, model, task and error costs; calibrate
   with labels without using the final test set for selection.
8. **Why can dense retrieval miss an exact identifier?** Training may emphasize
   topical meaning over small lexical differences. A larger embedding does not
   guarantee exact matching. Evaluate lexical, metadata and reranking strategies
   against representative cases rather than assuming a winner.
9. **How do bi-encoders and cross-encoders divide retrieval work?** Bi-encoders
   allow document precomputation and candidate search. Cross-encoders jointly
   score a smaller candidate set and cannot retrieve omitted documents.
10. **What would make the example a real evaluation?** Approved relevance
    judgments, representative and held-out queries, consistent candidate scope,
    error analysis and separate quality/latency/cost measurements. Three authored
    queries with no approved labels do not establish a dense-versus-lexical winner.

For a short spoken answer: connect the representation objective, aggregation,
scoring assumptions and downstream evaluation. Use the tested unit-vector
identity as a concrete example; keep semantic relevance separate from geometry.
