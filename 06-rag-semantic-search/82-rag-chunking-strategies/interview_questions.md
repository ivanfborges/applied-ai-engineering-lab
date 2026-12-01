# Questions to defend a chunking design

**Why can the best retrieval unit differ from the best generation unit?**
A small child can match a specific fact while omitting a condition or exception.
Retrieve children, resolve eligible parents, deduplicate and budget the expanded
context. Expansion adds context, but can also add distractors or overflow the
budget. In this study the child-only control isolates that expansion step.

**How would you choose size and overlap?**
Start from source structure, evidence needs and the encoder/tokenizer limits.
Compare a few prespecified settings on development queries, measuring evidence
coverage, actual context usage, redundancy, indexing work and downstream quality.
Confirm on held-out document families. A percentage overlap is a hypothesis,
not an optimum, and this tiny synthetic study cannot establish one.

**What is the cost of 50% overlap?**
For long sources the indexed-text amplification approaches two. Finite-source
behavior depends on the stopping rule and final partial window. Vector count,
parent storage, ANN structures, duplicate retrieval and prompt repetition have
distinct costs; text amplification alone is not a bill or latency measurement.

**Is recursive splitting semantic?**
Recursive splitting follows a separator hierarchy. Semantic boundary detection
compares learned sentence/window representations; structural splitting uses
document entities. The implemented TF-IDF boundary detector teaches the vector
mechanism using lexical features. It does not demonstrate semantic understanding.

**How can overlap make an evaluation misleading?**
Chunk-level labels change with segmentation, and overlapping windows can count
the same evidence repeatedly. Define gold source spans independently, use the
union of covered positions and enforce an equal final-context cap. Also report
repetition and actual utilization: identical caps do not mean equal used context.

**What happens when a retrieved parent exceeds the context budget?**
This packer skips it and considers later candidates, without truncating it.
That policy is deterministic but may discard the best evidence. Neighbor
windows, selective compression or reranking would change the contract and need
their own checks. A good child score does not guarantee parent admission.

**What metadata belongs in an embedding?**
A title or section path may clarify context, while irrelevant metadata adds
noise and consumes tokens. Keep source IDs, versions and offsets for provenance;
enforce tenant and temporal eligibility in search and parent access. Enrichment
is not authorization. The example retains provenance but implements no ACL.

**How would you diagnose a wrong answer that cites the right document?**
Check parsing, exact indexed span, retrieved child, expanded context and budget
exclusions before generation. Source-ID success can hide a missing exception.
Even complete annotated evidence does not prove that a model used it correctly.
No generated-answer evaluation is implemented here.

**Why does the unsupported query still retrieve text?**
It shares `inspection` with the corpus. A positive cosine is lexical overlap,
not calibrated answerability. Thresholding, refusal and generation evaluation
need separate data and policies; unsupported cases do not have a meaningful
evidence-recall denominator.
