# MLOps and LLMOps

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 8 covers global Days 101–114. **1 of 14 studies is implemented.**
Days 102–114 remain planned. Implementation and local automated checks are
separate from author review of interpretations and from production evidence.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 101 | [MLOps Overview](101-mlops-overview/) | Synthetic classification, real local MLflow/SQLite tracking and registry, validation-only selection, test gate, version-pinned inference and mean-shift diagnostics; no deployment; author interpretation review required |

Start with the lifecycle distinction: tracking explains how an artifact was
produced, a registry identifies available versions, and deployment makes a
chosen version operational. Monitoring provides evidence for investigation.
Neither an alias change nor an alert automatically authorizes a release.

Future studies expand feature stores, versioning, serving, APIs, classical ML
and LLM monitoring, evaluation, CI/CD, cost, latency, observability, security
and cloud architecture. Their sequence is in the roadmap; they are not
implemented features of Day 101.
