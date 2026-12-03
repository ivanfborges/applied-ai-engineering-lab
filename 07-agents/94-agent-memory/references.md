# References

Primary sources checked on 2026-12-03. No benchmark dataset or model was
downloaded. The executable fixture is entirely synthetic.

- [LangChain — Memory overview](https://docs.langchain.com/oss/python/concepts/memory).
  Recall scope, persisted thread state and semantic/episodic/procedural memory.
  Conceptual reference only; LangChain and LangGraph are not dependencies here.
- [Park et al. — Generative Agents: Interactive Simulacra of Human Behavior (2023)](https://arxiv.org/abs/2304.03442).
  Experience storage, reflection and retrieval. Inspiration for the discussion
  of relevance, recency and importance; this study does not reproduce its agent
  simulation or evaluation.
- [Wu et al. — LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory (ICLR 2025)](https://arxiv.org/abs/2410.10813).
  Memory evaluation across extraction, multi-session reasoning, temporal
  reasoning, updates and abstention. Proposed evaluation direction; not run.
- [scikit-learn — TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
  Official API for the fitted lexical representation. Local validation used
  scikit-learn 1.9.1, within the repository's canonical dependency range.
