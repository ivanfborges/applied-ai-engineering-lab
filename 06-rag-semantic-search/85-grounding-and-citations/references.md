# References

Primary sources checked on 2026-12-01. The example needs no external dataset,
specialized evaluation framework or downloaded model.

- Patrick Lewis et al. (2020),
  [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
  Parametric/non-parametric memory and retrieval-conditioned generation. The
  educational example does not reproduce the paper's architecture or results.
- Tianyu Gao, Howard Yen, Jiatong Yu and Danqi Chen (EMNLP 2023),
  [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/).
  ALCE's joint consideration of fluency, correctness and citation quality. The
  local single-source annotation metrics are not an implementation of ALCE.
- Ragas, [Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/).
  Claim-level consistency with retrieved context. This lab supplies labels
  explicitly and does not invoke Ragas or an LLM judge.
- scikit-learn,
  [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
  Official reference for the sparse lexical representation used in the example;
  the execution record preserves the installed version and score configuration.

All policy text and claims in [example.py](example.py) are synthetic fictional
fixtures authored for this study with AI assistance. Support/contradiction
annotations require author review; they are not independently human-annotated
judgments, real HR policy or a held-out benchmark.
