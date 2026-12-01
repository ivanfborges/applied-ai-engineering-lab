# Retrieval strategy questions

1. **Why does an excellent ANN recall score coexist with poor answers?**
   ANN recall compares approximate neighbors with exact embedding neighbors.
   Neither establishes relevance, complete evidence, applicable versions or
   generation quality. Start with exact retrieval relevance, then isolate
   approximation, candidate admission, reranking and generation.

2. **Why keep BM25 with an embedding model?**
   Lexical rarity and semantic similarity can make complementary errors. Exact
   identifiers need analyzer-aware matching; an embedding need not preserve a
   one-character code distinction. Hybrid overhead needs representative evidence,
   not an assumption that combining models improves every query.

3. **What does RRF solve, and what does it discard?**
   It combines rank positions without adding incompatible score scales. Each
   branch contributes $1/(c+r)$ for present IDs. It discards score margins,
   depends on depth and can promote noisy agreement. Its score is not confidence.

4. **Why can a deeper hybrid candidate list hurt final Recall@2?**
   The union can contain more relevant IDs while new cross-branch competitors
   gain enough rank contributions to displace them from the top two. Evaluate
   candidate recall and final recall separately at a fixed final budget.

5. **Does a metadata predicate guarantee pre-filtered ANN search?**
   No. Logical eligibility and the index's physical execution plan differ.
   Inspect engine behavior and result underfill. In the exact control here,
   filtering the unrestricted top two loses both eligible documents.

6. **Where should BM25 collection statistics come from?**
   Declare the population: global corpus, tenant partition or eligible subset.
   This example keeps full synthetic corpus statistics fixed and masks candidate
   IDs afterward. Refitting IDF per policy changes ranking as well as membership;
   sharing real tenant statistics also requires a privacy decision.

7. **What is the no-evidence behavior?**
   BM25 can return no positive matches; a dense retriever still has nearest
   neighbors. Fusion does not create an abstention rule. Here no-positive queries
   have undefined recall/RR and remain visible separately. A production no-answer
   policy needs independently labeled negatives and threshold validation.

8. **How would you enforce access restrictions?**
   Derive mandatory constraints from trusted identity and policy, apply them to
   every retrieval branch, and preserve them through context, citations and
   caches. The fixed local predicate in this example tests set membership only;
   it does not authenticate users or certify production isolation.

9. **What would you require before choosing a production strategy?**
   Representative and independently judged queries, development/test separation,
   query-type breakdowns, candidate and final metrics, evidence sufficiency,
   no-answer behavior, and measured latency/cost under realistic load. This tiny
   assistant-authored diagnostic provides none of that external validity.
