# MLOps and LLMOps

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 8 covers global Days 101–114. **10 of 14 studies are implemented.**
Days 111–114 remain planned. Implementation and local automated checks are
separate from author review of interpretations and from production evidence.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 101 | [MLOps Overview](101-mlops-overview/) | Synthetic classification, real local MLflow/SQLite tracking and registry, validation-only selection, test gate, version-pinned inference and mean-shift diagnostics; no deployment; author interpretation review required |
| 102 | [Feature Stores](102-feature-stores/) | Synthetic point-in-time lookup, availability, TTL and materialization. The separate [visual lab](102-feature-stores/VISUAL_LAB.md) replays delayed availability and refresh, compares paired feature parity and plots a chronological model evaluation. Author interpretation review required. |
| 103 | [Model Registry and Versioning](103-model-registry/) | Shared synthetic dataset and code lineage across two MLflow versions. Validation-only selection, pinned artifact recovery and same-runtime training repeat. A SQLite example exercises alias history and integrity. Author interpretation review required. |
| 104 | [Model Serving Patterns](104-model-serving-patterns/) | Shared synthetic scoring across offline batch, online-style calls, incremental records and deferred jobs. Seeded single-worker queue simulation with a stationary M/M/1 reference. Author interpretation review required. |
| 105 | [APIs for ML and AI Systems](105-api-for-ml-ai-systems/) | FastAPI serves synthetic scores over HTTP with strict validation, typed errors, health probes and tested OpenAPI. The notes compare a gRPC schema. Author interpretation review required. |
| 106 | [Monitoring Classical ML Models](106-monitoring-ml/) | Frozen logistic regression across five paired synthetic scenarios. Compares KS, PSI and Wasserstein-1 with labeled model quality. The separate [visual lab](106-monitoring-ml/VISUAL_LAB.md) adds offline drift experiments and delayed-label replay. Author interpretation review required. |
| 107 | [Monitoring LLM Applications](107-monitoring-llm/) | Paired synthetic telemetry with a claim audit of the same candidate replies. The [visual lab](107-monitoring-llm/VISUAL_LAB.md) explores evaluator error, tail latency, cost, discrete Pareto trade-offs and a request-level incident replay with asynchronous reviews. Author interpretation review required. |
| 108 | [LLM Evaluation](108-llm-evaluation/) | Synthetic golden-case pairs expose a critical regression, quantify uncertainty and calibrate a simulated judge against fixture labels. Author interpretation review required. |
| 109 | [CI/CD for ML and LLM Apps](109-ci-cd-for-ml-llm-apps/) | Synthetic release checks enforce behavioral gates with process exit codes. A paired bootstrap illustrates uncertainty about non-regression. Author interpretation review required. |
| 110 | [Cost Optimization in GenAI](110-cost-optimization/) | Eight policies on one synthetic workload compare token budgets, prefix caching, routing, batch tariffs and fallback. Outcomes include hard-slice success and spend-cap blocks. Author interpretation review required. |

Start with the lifecycle distinction: tracking explains how an artifact was
produced, a registry identifies available versions, and deployment makes a
chosen version operational. Monitoring provides evidence for investigation.
Neither an alias change nor an alert automatically authorizes a release.

Day 102 follows the data that feeds a model. Historical retrieval accounts for
when an update became available, and online reads depend on when that update
was materialized.

Future studies cover latency optimization, observability, security and cloud
architecture.
