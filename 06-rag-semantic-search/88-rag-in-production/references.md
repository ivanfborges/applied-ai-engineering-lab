# Primary references

Consulted on 2026-12-02. These support the engineering discussion; the examples
do not execute these providers, services or evaluation frameworks.

- [Google SRE — Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/):
  operational signals and actionable monitoring. The study extends the
  discussion with separate synthetic answer-quality metrics.
- [Microsoft Azure Architecture Center — Cache-Aside pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/cache-aside):
  cache lifecycle, expiration and consistency limitations. The educational
  cache is in process, not a distributed implementation of the pattern.
- [AWS Builders' Library — Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/):
  dependency budgets, load amplification and retry considerations. Retry and
  jitter remain conceptual in the analytical baseline; the separate visual
  simulator models them on synthetic requests, without real dependency calls.
- [Es et al. — Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217):
  separate retrieval and generation evaluation dimensions. This study uses
  exact synthetic references and does not install Ragas or execute an LLM judge.

No public dataset is consumed. Fictional policies, request outcomes and the
semantic-control vectors are defined directly in the scripts. They are not
customer records, learned representations or measurements from a RAG service.
