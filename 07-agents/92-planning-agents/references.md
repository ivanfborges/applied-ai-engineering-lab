# Primary references

- Python 3.11, [graphlib](https://docs.python.org/3.11/library/graphlib.html).
  Predecessor graphs, topological ordering, cycle detection and readiness APIs.
  The example uses `static_order()` and performs its own missing-node checks.
- Python 3.11, [sqlite3 connection context manager](https://docs.python.org/3.11/library/sqlite3.html#how-to-use-the-connection-context-manager).
  Transaction commit/rollback is separate from closing the connection. The visual
  simulator uses `contextlib.closing` so reset can release SQLite files on Windows.
- Kim et al., [An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511),
  ICML 2024; first preprint 2023. Planner, task fetching and parallel execution.
  Paper benchmarks are not reproduced here.
- Xu et al., [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented
  Language Models](https://arxiv.org/abs/2305.18323), 2023. Decoupled planning and
  tool observations; not implemented as a model method in this study.
- LangChain, [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence).
  Official discussion of persisted graph state and recovery. This topic uses
  a local JSON checkpoint rather than importing LangGraph.

Links and relevant descriptions were checked on 2026-12-02. The examples use
synthetic data defined in code; no external dataset or provider experiment is used.
