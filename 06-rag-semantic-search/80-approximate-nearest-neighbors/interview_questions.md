# Interview questions: approximate nearest neighbors

1. **Why preserve an exact baseline?** It isolates approximation loss under a
   fixed metric and tests whether indexing is necessary at all. Exact neighbors
   still do not establish semantic relevance.

2. **Which HNSW settings require rebuilding?** `M` and `efConstruction` influence
   graph construction. Sweep `efSearch` on a frozen graph to isolate query effort.
   Keep $k$ fixed; requesting more outputs is a separate intervention.

3. **Why is IVF-Flat approximate when its scores are exact?** It can omit lists
   containing true neighbors. Exact scoring cannot select an omitted item.
   All-list uncapped probing removes partition omission, subject to ties and
   numerical behavior; it does not remove PQ scoring error in IVF-PQ.

4. **Does HNSW guarantee logarithmic latency?** Sparse upper layers support
   efficient navigation, but hierarchy population alone proves no unconditional
   worst-case query bound or latency target. Measure representative geometry
   and construction/search settings.

5. **Why can list imbalance matter more than mean list size?** Queries visiting
   dense lists may score many more vectors and affect tail latency. Record actual
   candidate counts and the coarse-routing cost instead of assuming $Np/C$.

6. **What does a recall/latency Pareto frontier omit?** Build cost, memory,
   freshness, updates, availability and uncertainty unless explicitly included.
   The frontier in this study uses mean neighbor recall and observed warm p95;
   it is not an application deployment decision.

7. **How does anisotropic quantization differ from ordinary reconstruction?**
   It emphasizes errors that damage high inner-product retrieval under its
   assumptions. Since score error is $q^\top(x-\hat x)$, error direction matters.
   The paper's parallel/orthogonal decomposition is relative to the database
   vector, not simply the current query direction.

8. **Can rescoring fix poor recall?** It can improve ranking within its shortlist.
   It cannot discover missing candidates. ScaNN numerical rescoring and a
   semantic cross-encoder reranker also use different scoring functions.

9. **How should filtering enter evaluation?** Define eligibility first and compute
   the exact reference on that eligible corpus. Post-filtered global top-$k$
   can underfill. Enforce access rules regardless of the approximation strategy.

10. **What is misleading about a single synthetic p95?** It measures this input
    geometry, hardware and protocol, with correlated repeat calls. It says
    nothing about concurrent service latency, real query relevance or a robust
    production tail without further evidence.

11. **How would you migrate embeddings?** Version the model, preprocessing,
    dimensions, metric and index together. Build a compatible replacement,
    compare recall/freshness and serving behavior, then use a controlled cutover
    and rollback. This repository does not execute such an operational migration.

For a short explanation: ANN reduces search work through candidate routing,
graph exploration or approximate scoring. Evaluate approximation against exact
neighbors, then evaluate relevance and serving requirements separately. Select
an operating point under measured constraints rather than naming a universal
best algorithm.
