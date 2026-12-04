# Primary references

Consulted on 2026-12-04. The executable design is a local educational example;
these sources do not validate its security, reliability or task performance.

- [Google Cloud: choose agentic AI architecture components](https://docs.cloud.google.com/architecture/choose-agentic-ai-architecture-components).
  Context for separating runtime, orchestration, models and integrations.
  No Google Cloud service, framework or deployment is required by this study.
- [Python 3.11: sqlite3](https://docs.python.org/3.11/library/sqlite3.html).
  Bound query parameters, connection context managers and transaction handling.
  The example uses the Python 3.11-compatible interface and closes connections
  explicitly; a transaction context does not close them.
- [scikit-learn: TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
  Document vocabulary, TF-IDF construction, stop words and normalization.
- [scikit-learn: cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
  The normalized dot-product similarity used for the small retrieval component.
- [OWASP: LLM06:2025 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/).
  Context for scoped tools, independent downstream authorization and human
  control over consequential actions. The fixture is not an attack benchmark.

The analytical example's orders and policy documents are authored synthetic fixtures embedded in
[conversational_agent.py](conversational_agent.py); there is no public dataset
download. Tested package versions are recorded in [experiments.md](experiments.md).
Dependency ranges remain in the repository's canonical
[pyproject.toml](../../pyproject.toml).

## Visual laboratory references

- [Plotly: interactive HTML export](https://plotly.com/python/interactive-html-export/).
  Offline exports deliberately embed the runtime rather than depending on a CDN.
- [Matplotlib: animations](https://matplotlib.org/stable/users/explain/animations/animations.html).
  The renderer uses `FuncAnimation` and Pillow for headless GIF export.
- [Plotly.js: layout reference](https://plotly.com/javascript/reference/layout/).
  Direct JavaScript layouts use title objects, including descriptive 3D axis
  titles, which were checked in the actual browser rendering.

The separate visual adapter adds two fictional policies; their source remains
the authored fixture in [lab_simulation.py](lab_simulation.py). Mathematical
assumptions, computed outputs and interpretation boundaries are documented in
[VISUAL_LAB.md](VISUAL_LAB.md) and [VISUAL_RESULTS.md](VISUAL_RESULTS.md).
