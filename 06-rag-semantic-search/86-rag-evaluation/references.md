# References

Primary sources consulted for definitions on 2026-12-01. No Ragas package or
model is required, installed or executed by this study; no API compatibility
with that framework is claimed.

- Es et al., [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
  Research context for evaluating retrieval-augmented generation components.
- Ragas, [Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/).
  AP-style rank weighting and retrieved-relevant normalization. Framework variants
  use different relevance judgments; always state which one is evaluated.
- Ragas, [Context Recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/).
  Reference-claim coverage and reference-context/ID alternatives.
- Ragas, [Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/).
  Claim support against retrieved context.
- Ragas, [Answer Relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/).
  Reverse-question generation and embedding similarity. Our manually annotated
  sparse lexical diagnostic is explicitly a substitute for teaching.

All source texts, questions, answers, reverse questions and claim annotations in
`data/` are synthetic fictional teaching fixtures created for this study. There
is no public dataset download, company policy source or measured user traffic.
AI-assisted annotations require author review and do not imply domain expertise.

For the separate visual laboratory, also consulted on 2026-12-01:

- Plotly, [Title, legend and axis labels](https://plotly.com/javascript/figure-labels/)
  and [layout title reference](https://plotly.com/javascript/reference/layout/).
  The browser renderer supplies explicit title objects with `text`, including
  axis and colorbar titles. The browser audit checks visible SVG titles rather
  than accepting a default placeholder from the layout object.
