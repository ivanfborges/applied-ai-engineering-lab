# References

Primary sources consulted on 2026-12-01. Public source code and documentation can
evolve; the executed environment is recorded separately in [notes.md](notes.md).

- [Malkov and Yashunin — Efficient and robust approximate nearest neighbor search
  using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320).
  Original HNSW construction, hierarchy and navigation. Empirical scaling is not
  an unconditional workload latency guarantee.
- [FAISS — Index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes).
  Flat, IVF, HNSW and PQ representations, parameters and operation restrictions.
- [FAISS — FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ).
  Missing IDs, exhaustive IVF probing, numerical issues and memory caveats.
- [FAISS — Performance guidance](https://github.com/facebookresearch/faiss/wiki/How-to-make-Faiss-run-faster).
  Construction/search budgets, training settings and batching. Library defaults
  are not silently assumed in the executable experiment.
- [FAISS — HNSW source declarations](https://github.com/facebookresearch/faiss/blob/main/faiss/impl/HNSW.h).
  Implementation-level graph and search controls; the script explicitly seeds
  the available HNSW random generator.
- [Guo et al. — Accelerating Large-Scale Inference with Anisotropic Vector
  Quantization](https://arxiv.org/abs/1908.10396).
  Retrieval-sensitive quantization loss and its assumptions for inner-product
  search. This study does not reproduce the paper's benchmarks.
- [ScaNN — Algorithms and configuration](https://github.com/google-research/google-research/blob/master/scann/docs/algorithms.md).
  Optional partitioning, scoring and optional rescoring, with tuning controls.
  Source guidance does not constitute a local ScaNN execution.
- [Plotly — Offline HTML export](https://plotly.com/python/interactive-html-export/),
  [dropdowns](https://plotly.com/python/dropdowns/) and
  [sliders](https://plotly.com/python/sliders/). Primary guidance for the visual
  lab's bundled offline explorers and native state controls; browser evidence
  is recorded separately in the visual guide.

The executable inputs are generated Gaussian mixtures, not a public embedding
dataset. No external corpus or learned encoder is used. This topic's observations
must not be compared directly with the separate [Day 79](../79-vector-databases/)
experiments, whose metrics and configurations differ.
