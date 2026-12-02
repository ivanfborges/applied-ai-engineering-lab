# References and scope

Primary sources checked on 2026-12-02. Definitions differ across classical AI
and LLM application guides; the study states which convention it uses.

- [Russell and Norvig — Artificial Intelligence: A Modern Approach, contents](https://aima.cs.berkeley.edu/contents.html).
  Chapter 2 covers intelligent agents; Chapters 16–17 cover decisions and
  sequential decisions. The public contents establish the relevant chapters;
  they are not a substitute for reading the full textbook. The executable
  policy is an authored educational heuristic, not a textbook algorithm.
- [Anthropic — Building effective agents](https://www.anthropic.com/research/building-effective-agents).
  Published 2024-12-19. Useful distinction between authored workflows and
  LLM-directed execution, plus simplicity and framework trade-offs. Its current
  page notes that tooling has changed; this study uses the conceptual distinction
  and does not reproduce an SDK integration.
- [Google Cloud — Choose a design pattern for your agentic AI system](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system).
  Requirements, single-agent baseline and coordination patterns. Service-specific
  implementation guidance is outside this standard-library example.

Related local study: [Day 87 — RAG Chain vs RAG Agent](../../06-rag-semantic-search/87-rag-chain-vs-rag-agent/)
compares retrieval orchestration and separates coverage from factual correctness.
Day 89 instead isolates action selection, evidence feedback and runtime limits.

No external dataset is used. Orders, tool responses, information scores and
accounting costs are synthetic, defined in [example.py](example.py).
