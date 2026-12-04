# References and related studies

Primary Python documentation consulted on 2026-12-04:

- [Python 3.11 datetime: aware and naive objects](https://docs.python.org/3.11/library/datetime.html#aware-and-naive-objects): observation instants and explicit timezone information.
- [Python 3.11 logging](https://docs.python.org/3.11/library/logging.html): module loggers and application-owned configuration. The controller encodes its own JSON event messages; it is not a distributed tracing implementation.
- [Python 3.11 uuid](https://docs.python.org/3.11/library/uuid.html): `uuid4` trace identifiers. Business outputs are deterministic; identifiers are intentionally variable.

Visual-phase primary references consulted on the same date:

- [NIST: confidence intervals for a binomial proportion](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm): Wilson score interval used for per-strategy correctness and conditional recovery estimates.
- [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html): seeded `default_rng` workloads and explicit distribution sampling. Executed package versions are recorded separately; a seed is not a cross-version reproducibility guarantee.
- [Plotly: interactive HTML export](https://plotly.com/python/interactive-html-export/): self-contained exports with embedded Plotly.js.
- Streamlit 1.67.0's installed skill/reference docs and `python -m streamlit docs st.plotly_chart`: version-matched guidance for cached computation, forms, session state and scientific plots.
- [Streamlit 2026 release notes, version 1.65](https://docs.streamlit.io/develop/quick-reference/release-notes/2026#version-1650): introduction of accessible `alt` labels for charts and dataframes; this establishes the dashboard's minimum dependency version.

Connections within this module:

- [Day 90 — Tool Calling](../90-tool-calling/): arguments, dispatch and permission gates.
- [Day 97 — Agent Safety and Guardrails](../97-agents-safety/): broader trusted-context authorization and disclosure boundaries.
- [Day 98 — Agent Observability](../98-agent-observability/): trace hierarchy, costs and independent task outcomes beyond these flat events.
- [Day 99 — Enterprise Conversational Agent Architecture](../99-conversational-agent/): state-bound mutation confirmation and reconciliation, which this read-only project does not need.

No public dataset is used. The analytical fixtures are constructed in
[example.py](example.py); the additional visual-phase workload and quantity oracle
are defined in [lab_models.py](lab_models.py). The notes' probability identities
are analytical models, not fitted results from these fixtures.
