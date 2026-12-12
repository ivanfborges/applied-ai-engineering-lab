# Applied AI Engineering Lab

**English** | [Português](README.pt-BR.md)

A public, AI-assisted study curriculum and technical portfolio connecting
theory, executable code, visual experiments, interview preparation, and
production-oriented reasoning across Data Science and Applied AI Engineering.

[![Repository quality](https://github.com/ivanfborges/applied-ai-engineering-lab/actions/workflows/quality.yml/badge.svg)](https://github.com/ivanfborges/applied-ai-engineering-lab/actions/workflows/quality.yml)

## Current Status

**110 implemented studies: 15 foundations, 20 classical ML topics, 9 unsupervised learning/recommender topics, 8 experimentation topics, 10 deep learning topics, 15 NLP/Transformers/LLMs topics, 11 embeddings/semantic search/RAG topics, 12 agents topics and 10 MLOps/LLMOps topics.** The 140-topic roadmap is a learning plan, not 140 delivered projects. Numerical implementations, reported observations and author-reviewed conclusions have different evidence requirements; see the [curation record](docs/CURATION.md).

Explore [Foundations](00-foundations/) for mathematical and statistical building
blocks, and [Classical ML](01-classical-machine-learning/) for leakage-aware
model development, evaluation and explanations.

[Unsupervised learning and recommenders](02-unsupervised-recommender-systems/)
connect representation choices, clustering, anomaly calibration and ranking.
[Experimentation and causal reasoning](03-statistics-experimentation/) connect
randomization, guardrails, multiplicity, identification assumptions and
incremental targeting. Studies include tested educational implementations and
bounded experiments, not production deployments.

[Deep Learning](04-deep-learning/) begins with perceptrons, nonlinear hidden
representations and explicit backpropagation, separating capacity, gradients,
fitting and generalization. [NLP, Transformers and LLMs](05-transformers-llms/)
connects text representations, attention and training objectives to decoding,
prompt evaluation and structured-output contracts, with bounded synthetic studies.

- Latest topic: [Day 110 — Cost Optimization in GenAI](08-mlops-llmops/110-cost-optimization/)
- Latest module with implemented studies: [MLOps and LLMOps](08-mlops-llmops/) — 10 of 14 topics implemented, with interpretation review pending
- Modules with implemented studies: [Foundations](00-foundations/), [Classical Machine Learning](01-classical-machine-learning/), [Unsupervised Learning and Recommender Systems](02-unsupervised-recommender-systems/), [Experimentation, Causality and Product Thinking](03-statistics-experimentation/), [Deep Learning](04-deep-learning/), [NLP, Transformers and LLMs](05-transformers-llms/), [Embeddings, Semantic Search and RAG](06-rag-semantic-search/), [Agents and Agentic Workflows](07-agents/) and [MLOps and LLMOps](08-mlops-llmops/)
- Full plan: [140-day study roadmap](ROADMAP.md)

Planned modules are not presented as completed work. A module directory is
published when it contains an implemented study; interpretation-review status
is documented separately.

## Start with a technical question

| Question | Selected study | Evidence and boundary |
|---|---|---|
| How do data, validation and inference fit together? | [End-to-end ML pipeline](01-classical-machine-learning/16-end-to-end-ml-pipeline/) | Synthetic churn, fold-local preprocessing, threshold policy, artifact round-trip and tests. No live retention deployment. |
| Could the score be inflated by leakage? | [Validation and leakage](01-classical-machine-learning/17-validation-and-leakage/) | Random-label control, group boundaries and temporal label timing. Single-seed demonstrations, not general effect sizes. |
| What does a fitted linear model actually establish? | [Linear regression theory](01-classical-machine-learning/18-linear-regression-theory/) | OLS geometry, residual diagnostics and tests. Training identities do not establish generalization or causality. |
| Can I inspect the optimizer itself? | [Gradient descent from scratch](00-foundations/06-gradient-descent-from-scratch/) | NumPy implementation and convergence diagnostics on synthetic data. Educational implementation; no dedicated test suite yet. |
| Why is association insufficient for intervention? | [Correlation vs causation](00-foundations/13-correlation-causation/) | Known synthetic generators for confounding and selection. No causal identification on business data. |
| Does preserving variance preserve predictive information? | [PCA in practice](02-unsupervised-recommender-systems/39-pca-in-practice/) | Fold-local Wine comparison and a low-variance-signal counterexample. Variance retention is not predictive validation. |
| What does a ranking score leave out? | [Ranking metrics](02-unsupervised-recommender-systems/44-ranking-metrics/) | Tested item-ID metrics, denominator policies and candidate-universe controls. Candidate-conditioned NDCG does not measure retrieval recall. |
| Can adjustment repair weak overlap? | [Propensity score and matching](03-statistics-experimentation/50-causal-inference-ii-propensity-score-matching/) | Matching, weighting, balance, retention and ESS on synthetic data. Algebraic correctness does not establish causal identification. |
| What turns a batch into an update and a held-out score? | [PyTorch training loop](04-deep-learning/62-pytorch-training-loop/) | Explicit gradients, weighted batch losses, copied checkpoints and validation-only selection. One synthetic configuration, not a model ranking; interpretation review pending. |
| Does teacher-forced accuracy describe free-running generation? | [Transformer architecture I](05-transformers-llms/67-transformer-architecture-i/) | Disjoint synthetic reversal sequences, shifted targets and separate evaluation modes. Token accuracy and sequence exact match answer different questions; no translation benchmark; interpretation review pending. |
| Did a timed-out action actually commit? | [Conversational agent](07-agents/99-conversational-agent/) | Scoped reads, consent and SQLite receipts separate committed effects from delivered responses. Unavailable reconciliation remains an unknown-outcome handoff, not a blind retry. Local mock, not remote exactly-once execution; interpretation review pending. |
| Does less redundant context preserve required evidence? | [Reranking](06-rag-semantic-search/84-reranking/) | Pinned CPU reranking, MMR and source-span accounting. On the synthetic visual fixture, lower redundancy also lowers nDCG; more extraction budget cannot recover excluded sources. Not LLM answer quality; interpretation review pending. |
| Can more cache hits mean fewer useful answers? | [RAG in production](06-rag-semantic-search/88-rag-in-production/) | Paired synthetic serving policies separate delivery, useful answers, freshness and hypothetical cost. More semantic hits need not improve useful outcomes; no deployed service or measured capacity; interpretation review pending. |

For a short visit, read the selected study's question and limitations, then
inspect its code and tests. For the full curriculum, use the inventory below.
Interpretations explicitly marked for author review remain pending across the
[ML module](01-classical-machine-learning/). Implementation and passing tests
do not approve them on the author's behalf.
The same distinction applies to the unsupervised, experimentation, deep learning, NLP, embeddings, agents and MLOps/LLMOps modules:
explicitly pending items remain pending; scoped technical reviews are identified
separately in the [curation record](docs/CURATION.md).

For applied studies using external datasets, see the separate
[TopVistos classification study](https://github.com/ivanfborges/ML_olympiad_for_students-topvistos_EUA)
and [Rio Airbnb geospatial ML study](https://github.com/ivanfborges/eng_dados-analytics_engineering).

## Implemented studies

| Day | Topic | Main evidence |
|---:|---|---|
| 1 | [AI/ML/GenAI landscape](00-foundations/01-ai-ml-genai-landscape/) | Executable routing and retrieval example |
| 2 | [Vectors and matrices](00-foundations/02-linear-algebra-vectors-matrices/) | Visual explorer, GIFs, and unit tests |
| 3 | [Vector spaces, bases, and projections](00-foundations/03-vector-spaces-bases-projections/) | Projection implementations and visualization generators |
| 4 | [Eigenvalues, eigenvectors, PCA, and SVD](00-foundations/04-eigenvalues-eigenvectors-pca-svd/) | Visual laboratory, notebook, and numerical tests |
| 5 | [Calculus for ML](00-foundations/05-calculus-for-ml/) | Gradient checks and guided visual exploration |
| 6 | [Gradient descent from scratch](00-foundations/06-gradient-descent-from-scratch/) | NumPy optimizer and convergence diagnostics |
| 7 | [Probability essentials](00-foundations/07-probability-essentials/) | Streamlit laboratory, curated assets, and tests |
| 8 | [Probability distributions](00-foundations/08-probability-distributions/) | Dashboard, simulations, estimators, and visual assets |
| 9 | [Exploratory data analysis with statistical rigor](00-foundations/09-exploratory-data-analysis/) | Controlled synthetic experiment and tested descriptive-statistics core |
| 10 | [Sampling, bias, and variance](00-foundations/10-sampling-bias-variance/) | Repeated-sampling experiment and tested estimator diagnostics |
| 11 | [Central Limit Theorem and confidence intervals](00-foundations/11-clt-confidence-intervals/) | CLT and interval-coverage simulations with tested numerical helpers |
| 12 | [Hypothesis testing](00-foundations/12-hypothesis-testing/) | Interactive statistical lab, paired inference, GIF generators, and tested simulations |
| 13 | [Correlation vs causation](00-foundations/13-correlation-causation/) | Visual causality lab with tested confounding, Simpson reversal, collider, and intervention simulations |
| 14 | [Maximum likelihood estimation and MAP](00-foundations/14-maximum-likelihood-map/) | Tested Beta-Bernoulli estimators and from-scratch logistic MLE/MAP optimization |
| 15 | [Entropy, cross-entropy, and KL divergence](00-foundations/15-entropy-cross-entropy-kl-divergence/) | Visual lab, tested information measures, stable logit loss, and masked next-token NLL |
| 16 | [End-to-end ML pipeline](01-classical-machine-learning/16-end-to-end-ml-pipeline/) | Interactive lifecycle lab, leakage-safe training, validation policy, drift simulations, persisted inference bundle, and tests |
| 17 | [Train/validation/test split, cross-validation and leakage](01-classical-machine-learning/17-validation-and-leakage/) | Tested K-fold indices, development-only tuning, synthetic leakage controls, group boundaries, and temporal gaps |
| 18 | [Linear regression theory](01-classical-machine-learning/18-linear-regression-theory/) | 20-view visual lab, OLS geometry, animated optimization, residual diagnostics, Ridge bias-variance experiments, and numerical/app tests |
| 19 | [Linear regression from scratch](01-classical-machine-learning/19-linear-regression-from-scratch/) | Tested OLS and batch gradient descent, scikit-learn comparison, and a synthetic feature-scaling experiment |
| 20 | [Regularization: Ridge, Lasso and ElasticNet](01-classical-machine-learning/20-regularization/) | Fold-local tuning, tested proximal optimization, and synthetic shrinkage and sparsity comparisons |
| 21 | [Logistic Regression](01-classical-machine-learning/21-logistic-regression/) | Tested numerical core and 14-view visual lab with threshold/learning animations, offline 3D surfaces, and measured synthetic experiments |
| 22 | [Classification Metrics I](01-classical-machine-learning/22-classification-metrics/) | Tested metrics, synthetic baseline and threshold experiments, and a nine-view visual lab |
| 23 | [Classification Metrics II](01-classical-machine-learning/23-classification-metrics-ii/) | Tested pairwise ROC-AUC and validation threshold policy; synthetic AP and calibration distortion experiment |
| 24 | [K-Nearest Neighbors](01-classical-machine-learning/24-k-nearest-neighbors/) | Tested educational KNN, train-fitted scaling, and a fixed-k synthetic comparison |
| 25 | [Naive Bayes](01-classical-machine-learning/25-naive-bayes/) | Tested Multinomial NB count implementation, synthetic text-routing check, and 11-view visual companion |
| 26 | [Decision Trees](01-classical-machine-learning/26-decision-trees/) | Tested Gini split logic and a synthetic comparison of tree growth controls |
| 27 | [Random Forest](01-classical-machine-learning/27-random-forest/) | Synthetic OOB and importance example; tested bootstrap and randomized-stump voting |
| 28 | [ExtraTrees](01-classical-machine-learning/28-extratrees/) | Synthetic threshold and bootstrap comparison; tested recursive random splits and tree disagreement |
| 29 | [Gradient Boosting Intuition](01-classical-machine-learning/29-gradient-boosting/) | Tested residual-fitting stumps and a synthetic learning-rate/stage experiment with validation-only selection |
| 30 | [XGBoost, LightGBM and CatBoost](01-classical-machine-learning/30-xgboost-lightgbm-catboost/) | Numeric and mixed synthetic workflows with validation early stopping; tested Newton split objective and controlled XGBoost agreement |
| 31 | [Support Vector Machines](01-classical-machine-learning/31-support-vector-machine/) | Tested mean-hinge subgradients and educational linear optimizer; fold-local joint C/gamma search on synthetic moons |
| 32 | [Feature Engineering for Tabular Data](01-classical-machine-learning/32-feature-engineering/) | Tested transforms and point-in-time aggregation; synthetic representation comparison and a 13-view visual companion |
| 33 | [Imbalanced Data](01-classical-machine-learning/33-imbalanced-data/) | Tested educational SMOTE and resampling; synthetic comparison with validation-only cost threshold selection |
| 34 | [Missing Data](01-classical-machine-learning/34-missing-data/) | Tested training-median imputation and indicators; synthetic workflow comparison with validation selection and frozen-model missingness stress checks |
| 35 | [Explainability for Classical ML](01-classical-machine-learning/35-explainability-classical-ml/) | Eight-tab interactive lab, three educational GIF exporters, tested permutation/PDP/ICE and probability SHAP; correlated-feature, support and leakage demonstrations |
| 36 | [K-Means Clustering](02-unsupervised-recommender-systems/36-k-means-clustering/) | Tested NumPy Lloyd loop, synthetic raw/standardized K sweeps, matched-initialization comparison and frozen-pipeline inference |
| 37 | [DBSCAN and Density-Based Clustering](02-unsupervised-recommender-systems/37-dbscan-density-based-clustering/) | Tested NumPy core expansion and ambiguous borders; synthetic density sweeps, self-inclusive neighbor diagnostics and K-Means comparison |
| 38 | [Hierarchical Clustering](02-unsupervised-recommender-systems/38-hierarchical-clustering/) | Tested NumPy average linkage, full-tree conversion, Ward height units and tied cuts; synthetic four-linkage comparison and nested K sweep |
| 39 | [PCA in Practice](02-unsupervised-recommender-systems/39-pca-in-practice/) | Tested NumPy covariance PCA, SVD subspace agreement and reconstruction identities; fold-local public Wine comparison and synthetic low-variance-signal counterexample |
| 40 | [t-SNE and UMAP](02-unsupervised-recommender-systems/40-t-sne-umap/) | Public digits neighborhood fidelity, tested KL gradient and ten-module offline lab: real 3D fits, adaptive affinities, recorded t-SNE optimization, fuzzy graphs and interpretation traps |
| 41 | [Anomaly Detection](02-unsupervised-recommender-systems/41-anomaly-detection/) | Synthetic normal-only MAD/Isolation Forest/One-Class SVM comparison, separate calibration and frozen-score threshold policies; tested educational isolation forest and robust statistics |
| 42 | [Recommender Systems I](02-unsupervised-recommender-systems/42-recommender-systems-i/) | Tested overlap Pearson, cold-start fallbacks and temporal rating holdout; ten-scene offline lab with traced recommendations, masked 3D factors, onboarding, ranking and exposure simulations |
| 43 | [Recommender Systems II](02-unsupervised-recommender-systems/43-recommender-systems-ii/) | Tested BPR gradients/SGD and ranking helpers; synthetic global-round SVD/BPR/content/popularity comparison, validation-selected fusion, candidate budgets and metadata-only item admission |
| 44 | [Ranking Metrics](02-unsupervised-recommender-systems/44-ranking-metrics/) | Tested ID-based metrics and scikit-learn agreement; eight-section Streamlit lab with editable rankings, AP/RR/NDCG animations, exact 3D permutations, synthetic RAG/context budgets and four GIF exporters |
| 45 | [A/B Testing from Scratch](03-statistics-experimentation/45-ab-testing/) | Synthetic user-randomized ITT experiment; tested pooled Z-test and unpooled interval, exact SRM, SciPy agreement, repeated A/A calibration and fixed-horizon power checks; interpretation review pending |
| 46 | [Power Analysis and Sample Size](03-statistics-experimentation/46-power-analysis/) | Tested sizing and statsmodels agreement; eight-module Streamlit lab, offline 3D surface, seeded Monte Carlo with uncertainty, three GIFs and traffic/maturity planning; interpretation review pending |
| 47 | [Product Metrics and Guardrails](03-statistics-experimentation/47-product-metrics-guardrails/) | Nine-section Streamlit lab, coherent/censored retention, latency animations, break-even economics, exact safety bounds, feasible 3D Pareto set, conservative rollout policy, aggregation traps and two on-demand GIFs; interpretation review pending |
| 48 | [Multiple Testing and False Positives](03-statistics-experimentation/48-multiple-testing/) | Tested Bonferroni/Holm/BH adjustments, statsmodels/SciPy agreement, synthetic FWER/FDR/power with Monte Carlo uncertainty and nested-look peeking comparison; interpretation review pending |
| 49 | [Causal Inference I: DAGs and Confounders](03-statistics-experimentation/49-causal-inference-i-dags-confounders/) | Tested d-separation/backdoor rules, FWL/OLS agreement and standardization; repeated synthetic confounder/mediator/collider comparison with known intervention truth; interpretation review pending |
| 50 | [Causal Inference II: Propensity Score and Matching](03-statistics-experimentation/50-causal-inference-ii-propensity-score-matching/) | Tested matching, ATE/ATT weighting, balance and ESS; nine-chapter Matplotlib lab, native sliders, 3D assignment surface, six Pillow GIFs, repeated estimation and hidden confounding; interpretation review pending |
| 51 | [Difference-in-Differences](03-statistics-experimentation/51-difference-in-differences/) | Tested manual/TWFE agreement, team-clustered intervals and synthetic differential-trend/pre-placebo diagnostics; interpretation review pending |
| 52 | [Uplift Modeling](03-statistics-experimentation/52-uplift-modeling/) | Tested T-Learner, strata and IPW; nine-module offline lab with synchronized 3D CATE, S/T comparisons, four GIFs, subgroup intervals, cost/capacity policies and overlap diagnostics; interpretation review pending |
| 53 | [Perceptron and MLPs](04-deep-learning/53-perceptron-mlps/) | Tested perceptron, constructive XOR and NumPy gradients; synthetic logistic/identity/ReLU holdout comparison; interpretation review pending |
| 54 | [Backpropagation](04-deep-learning/54-backpropagation/) | Tested shared-path chain rule, all-parameter finite differences, simultaneous updates and weighted microbatch gradients; synthetic regression fitting; interpretation review pending |
| 55 | [Activation Functions](04-deep-learning/55-activation-functions/) | Tested derivatives/autograd, two slider explorers, four teaching GIFs, offline softmax simplex and matched CPU MLP surfaces with an affine control; interpretation review pending |
| 56 | [Optimizers](04-deep-learning/56-optimizers/) | Tested NumPy/PyTorch updates; eight-scene offline lab with seven GIFs, interactive 3D steps, bias correction and decay decomposition; matched synthetic CPU MLP configurations with explicit tuning limits; interpretation review pending |
| 57 | [Regularization in Deep Learning](04-deep-learning/57-regularization/) | Tested dropout/BatchNorm/SGD mechanisms and complete checkpoint restoration; six synthetic CPU MLP configurations, validation selection and one selected-model test evaluation; unequal checkpoint policies and budgets; interpretation review pending |
| 58 | [Weight Initialization and Training Stability](04-deep-learning/58-weight-initialization/) | Tested initialization/gradients; offline selectable dashboard, measured 3D propagation surface, five GIFs, BN/LN mechanisms, multi-seed synthetic training and optional Jacobian SVDs, distinct from the zero-update analytical study; interpretation review pending |
| 59 | [CNNs](04-deep-learning/59-cnns/) | Tested operators and spatial support; Streamlit lab, six GIFs, offline RGB/tensor 3D and paired synthetic CNN/MLP training with real checkpoints and stress/failure analysis; distinct from the 16×16 analytical study; interpretation review pending |
| 60 | [RNNs, LSTMs and GRUs](04-deep-learning/60-rnn-lstm-gru/) | Tested cells, chunked states and checkpoints; offline gate controls, five GIFs, actual autograd, PCA state trajectories in 3D and three-seed synthetic comparison with an optional parameter-budget control; analytical/visual protocols separate; interpretation review pending |
| 61 | [Autoencoders](04-deep-learning/61-autoencoders/) | Tested linear gradients/autograd and PCA reconstruction bound; synthetic normal-only PyTorch/PCA/Isolation Forest comparison with independent calibration and two anomaly mechanisms; interpretation review pending |
| 62 | [PyTorch Training Loop](04-deep-learning/62-pytorch-training-loop/) | Tested gradients, weighted losses and checkpoints; ten-part visual lab with four GIFs, offline 3D objective, optimizer controls and synchronized update replay; separate analytical/visual protocols; interpretation review pending |
| 63 | [Classical NLP](05-transformers-llms/63-classical-nlp/) | Tested Unicode analyzer and n-gram counts against scikit-learn; synthetic sparse lexical diagnostics, negation-loss and OOV controls; limited morphology demonstrations; interpretation review pending |
| 64 | [Bag of Words, TF-IDF and Text Similarity](05-transformers-llms/64-bow-tfidf-text-similarity/) | Tested NumPy TF-IDF and cosine against scikit-learn; sparse synthetic count/TF-IDF retrieval, independent repetition/normalization controls and corpus-dependent IDF; interpretation review pending |
| 65 | [Word2Vec, GloVe and Static Embeddings](05-transformers-llms/65-static-embeddings/) | Tested NumPy CBOW/Skip-gram full-softmax and GloVe gradients; synthetic fitting, cosine neighbors and unsuccessful/successful analogy diagnostics; interpretation review pending |
| 66 | [Attention Mechanism](05-transformers-llms/66-attention-mechanism/) | Tested NumPy Q/K/V attention and CPU PyTorch SDPA agreement; synthetic value-only/causal controls and seeded score-scaling experiment; interpretation review pending |
| 67 | [Transformer Architecture I](05-transformers-llms/67-transformer-architecture-i/) | Tested fixed-parameter NumPy encoder-decoder composition and CPU PyTorch reversal training; shifted targets, causal invariance and disjoint-sequence autoregressive evaluation; interpretation review pending |
| 68 | [Transformer Architecture II: Multi-Head Attention](05-transformers-llms/68-transformer-architecture-ii/) | Tested NumPy/PyTorch per-head parity; offline lab with 3D projection/QKV controls, ten GIFs, maps/graphs, causal and identical-map controls, theoretical KV/complexity explorers and CPU online softmax; interpretation review pending |
| 69 | [Positional Encoding](05-transformers-llms/69-positional-encoding/) | Tested positional identities and cache offsets; offline lab with 13 demonstrations, 12 GIFs, exact/PCA geometry, rotary planes, ALiBi, matched attention and measured float32/64 precision; interpretation review pending |
| 70 | [Feed-Forward Networks, Residual Connections and Layer Normalization](05-transformers-llms/70-transformer-ffn-residual-norm/) | Tested FFN/LayerNorm forward and VJP; separate eleven-group offline lab with actual forward/backward traces, nine GIFs, twelve interactive HTMLs, normalization/gating controls and paired CPU depth diagnostics; no training; interpretation review pending |
| 71 | [Encoder-only, Decoder-only and Encoder-Decoder Models](05-transformers-llms/71-encoder-decoder-models/) | Tested NumPy attention and shifted inputs; paired CPU PyTorch causal/bidirectional controls, source-conditioned targets and padding isolation; random synthetic blocks, no training or language benchmark; interpretation review pending |
| 72 | [Tokenization for LLMs](05-transformers-llms/72-tokenization/) | Tested educational BPE ranks, real byte-BPE IDs/Unicode round trips and context/cost arithmetic; eight synthetic probes across two explicit encodings, no language-quality or billing benchmark; interpretation review pending |
| 73 | [LLM Pretraining](05-transformers-llms/73-llm-pretraining/) | Tested CLM/MLM and NumPy gradients; separate CPU visual lab with 9 GIFs, 10 PNGs, 12 offline HTMLs, measured training/embeddings/attention, prefix-only leakage controls and analytical scale/compute; interpretation review pending |
| 74 | [Fine-Tuning, Instruction Tuning and Alignment](05-transformers-llms/74-fine-tuning-alignment/) | Tested DPO gradients, response masks, frozen reference and LoRA merge; separate CPU visual lab with reward/KL controls, adapters, quantization simulation, forgetting and proxy failures; no LLM or human-feedback evaluation; interpretation review pending |
| 75 | [LLM Inference and Decoding](05-transformers-llms/75-llm-inference-decoding/) | Tested NumPy sampling and termination contracts; separate offline lab with synthetic probabilities, greedy/beam enumeration and theoretical cache controls; selected previews, no real-model quality or serving benchmark; interpretation review pending |
| 76 | [Prompt Engineering with Rigor](05-transformers-llms/76-prompt-engineering/) | Three inspectable prompts; tested strict validation, reference scoring and retries on authored responses; separate synthetic visual lab, offline replay and opt-in provider adapter; no executed LLM comparison claimed; interpretation review pending |
| 77 | [Structured Outputs](05-transformers-llms/77-structured-outputs/) | Tested strict contracts and validation gates; 13-demo CPU visual lab with 6 GIFs, 4 PNGs and 8 offline HTMLs: toy grammar, masking, coercion, actual funnels, retry Monte Carlo and permission controls; no provider evaluation; interpretation review pending |
| 78 | [Modern Embeddings](06-rag-semantic-search/78-modern-embeddings/) | Tested NumPy metric identities, stable exact ranking and masked pooling; pinned CPU MiniLM and document-fitted TF-IDF on seven synthetic documents and three queries; no relevance benchmark or production claim; interpretation review pending |
| 79 | [Vector Databases](06-rag-semantic-search/79-vector-databases/) | Tested exact/IVF search and real FAISS; separate 13-group offline visual lab with HNSW-inspired traces, PQ, filters, RRF, storage and 88 measured synthetic FAISS configurations; four inspected previews, no semantic relevance or cloud-service benchmark; interpretation review pending |
| 80 | [Approximate Nearest Neighbors](06-rag-semantic-search/80-approximate-nearest-neighbors/) | Tested NumPy IVF and real CPU FAISS fixed-index search-effort sweeps; separate visual IVF-PQ experiments; actual ScaNN unexecuted, no production or relevance benchmark; interpretation review pending |
| 81 | [RAG Architecture I](06-rag-semantic-search/81-rag-architecture/) | Tested document/chunk provenance, sparse TF-IDF retrieval, whole-chunk context budgets and cited extractive substitute; six synthetic diagnostic configurations separate source and evidence-span coverage; no LLM execution or answer-quality benchmark; interpretation review pending |
| 82 | [RAG Chunking Strategies](06-rag-semantic-search/82-rag-chunking-strategies/) | Tested source-position metrics, recursive/structural/similarity chunks, metadata and parent expansion; separate 13-group visual lab, optional local dashboard and executed synthetic TF-IDF/pinned CPU dense sweeps; no LLM or production benchmark; interpretation review pending |
| 83 | [Retrieval Strategies](06-rag-semantic-search/83-retrieval-strategies/) | Tested BM25, exact pinned CPU dense retrieval, fusion and eligibility; separate ten-group offline visual lab with 100 synthetic documents, measured reserved-query diagnostics, Monte Carlo filtering and six inspected previews; no ANN, reranker, LLM or production benchmark; interpretation review pending |
| 84 | [Reranking](06-rag-semantic-search/84-reranking/) | Analytical TF-IDF/cross-encoder/MMR/compression diagnostic with 36 synthetic configurations; separate twelve-group offline visual lab on 60 fictional documents with real pinned CPU dense/reranker inference, measured attention and 45 warm timing rows; no LLM or production benchmark; interpretation review pending |
| 85 | [Grounding and Citations](06-rag-semantic-search/85-grounding-and-citations/) | Tested annotation-based claim/citation metrics, actual TF-IDF contradiction diagnostic and snapshot/quote integrity checks; synthetic citation-inflation and evidence-removal controls; no semantic verifier or LLM evaluation; interpretation review pending |
| 86 | [RAG Evaluation](06-rag-semantic-search/86-rag-evaluation/) | Tested context precision, ID/claim recall, faithfulness, completeness and abstention over three synthetic questions/twelve fixed scenarios; manual reverse-question TF-IDF proxy and dated records; no LLM judge or system benchmark; interpretation review pending |
| 87 | [RAG Chain vs RAG Agent](06-rag-semantic-search/87-rag-chain-vs-rag-agent/) | Tested shared TF-IDF retrieval, wider fixed/routed baselines and bounded deterministic adaptive control; 35 synthetic comparison rows and contradiction counterexample; no LLM agent or cost/latency benchmark; interpretation review pending |
| 88 | [RAG in Production](06-rag-semantic-search/88-rag-in-production/) | Tested scoped TTL cache, bounded fallback, charged failures and paired replay across a synthetic KB update; separate constructed-vector false-hit control; modeled latency/cost, no LLM or production benchmark; interpretation review pending |
| 89 | [What Is an AI Agent?](07-agents/89-ai-agent-fundamentals/) | Standard-library chain/workflow/policy comparison on fictional order tools; separate [visual lab](07-agents/89-ai-agent-fundamentals/VISUAL_LAB.md) with finite-MDP/Bayesian controls and synthetic worker messages; no LLM or autonomous collaboration benchmark; author interpretation review required |
| 90 | [Tool Calling](07-agents/90-tool-calling/) | Strict Pydantic contracts, trusted permissions, bounded HTTPX MockTransport retries and response binding; separate [visual lab](07-agents/90-tool-calling/VISUAL_LAB.md) with execution traces, retry/traffic models and idempotent mock state; no LLM or real network execution; author interpretation review required |
| 91 | [ReAct Pattern](07-agents/91-react-pattern/) | Observation-dependent rule policy, bounded execution, fallback, abstention and evidence-checked completion; separate [visual lab](07-agents/91-react-pattern/VISUAL_LAB.md) with matched controller/scenario runs, context/reliability models and constructed state trajectories; no LLM reasoning or causal benchmark; author interpretation review required |
| 92 | [Planning Agents](07-agents/92-planning-agents/) | Sequential DAG executor with provenance-bound invalidation and JSON resume; separate [visual lab](07-agents/92-planning-agents/VISUAL_LAB.md) adds event-clock scheduling, SQLite checkpoints and simulated effect deduplication; no real parallel-worker benchmark, LLM or distributed-effect guarantee; author interpretation review required |
| 93 | [Reflection and Self-Correction](07-agents/93-reflection/) | Bounded revision with hard acceptance, cycle/stagnation controls and diagnostic best-candidate tracking; separate [visual lab](07-agents/93-reflection/VISUAL_LAB.md) compares candidate trajectories, correction/regression, evaluator noise and proxy failures; no LLM quality or service benchmark; author interpretation review required |
| 94 | [Agent Memory](07-agents/94-agent-memory/) | Scope/temporal filtering before TF-IDF, versioned profiles, abstention and user deletion; separate [visual lab](07-agents/94-agent-memory/VISUAL_LAB.md) adds candidate consolidation, original-space retrieval, exact context packing and synthetic evaluation; process-local storage, no LLM benchmark; author interpretation review required |
| 95 | [Multi-Agent Systems](07-agents/95-multi-agent-systems/) | Serial supervisor, approved-evidence handoffs, deterministic critic and bounded repair; separate [visual lab](07-agents/95-multi-agent-systems/VISUAL_LAB.md) explores voting dependence, routing, DAG scheduling and assumed resource trade-offs; no LLM or autonomous multi-agent benchmark; author interpretation review required |
| 96 | [Human-in-the-Loop](07-agents/96-human-in-the-loop/) | Action-bound approval, reviewer authority, expiry and mock receipts; separate [visual lab](07-agents/96-human-in-the-loop/VISUAL_LAB.md) adds imperfect-review/queue models and local SQLite transactions with reconnect/restoration; no actual human review or distributed execution guarantee; author interpretation review required |
| 97 | [Agent Safety and Guardrails](07-agents/97-agents-safety/) | Independent tool/task/role, tenant/ACL and disclosure checks, including a forced detector miss; separate [visual lab](07-agents/97-agents-safety/VISUAL_LAB.md) models detector thresholds, authorization, privacy and constrained policy trade-offs; no LLM attack benchmark or production security guarantee; author interpretation review required |
| 98 | [Agent Observability](07-agents/98-agent-observability/) | Standard-library tracer separates errors, direct costs and evaluated outcomes; separate [visual lab](07-agents/98-agent-observability/VISUAL_LAB.md) adds virtual-time diagnostics and real local OpenTelemetry SDK spans with in-memory export and W3C carrier propagation; no deployed distributed service or LLM benchmark; author interpretation review required |
| 99 | [Enterprise Conversational Agent Architecture](07-agents/99-conversational-agent/) | TF-IDF evidence, scoped SQLite reads, action/state-bound consent, atomic mock receipts and timeout reconciliation; separate [visual lab](07-agents/99-conversational-agent/VISUAL_LAB.md) replays transaction traces and models routing, retrieval, queues and resource trade-offs; no LLM, remote API or production validation; author interpretation review required |
| 100 | [Practical Agent Project](07-agents/100-agent-project/) | Standard-library inventory controller plus a separate [interactive visual lab](07-agents/100-agent-project/VISUAL_LAB.md): measured local spans, nine runtime scenarios, paired 10,000-task synthetic evaluation, validation/freshness/outage and cost/latency studies, Streamlit explorer and four inspected previews; 118 topic tests; no LLM, remote API or production validation; interpretation review pending |
| 101 | [MLOps Overview](08-mlops-llmops/101-mlops-overview/) | Synthetic classification with real local MLflow/SQLite tracking and registry, validation-only selection, test eligibility, version-pinned inference and mean-shift diagnostics; 33 topic tests; no deployment; interpretation review pending |
| 102 | [Feature Stores](08-mlops-llmops/102-feature-stores/) | Synthetic point-in-time lookup with delayed availability, TTL and online snapshots. Compared aligned reads and refresh lag in memory. Interpretation review pending. |
| 103 | [Model Registry and Versioning](08-mlops-llmops/103-model-registry/) | Two synthetic MLflow model versions with data and code lineage, validation-only selection, pinned recovery and prediction checks. Local SQLite alias history and integrity tests. Interpretation review pending. |
| 104 | [Model Serving Patterns](08-mlops-llmops/104-model-serving-patterns/) | Shared synthetic scoring across batch, online-style, streamed and deferred delivery. Seeded single-worker queue simulation with analytical comparison. Interpretation review pending. |
| 105 | [APIs for ML and AI Systems](08-mlops-llmops/105-api-for-ml-ai-systems/) | FastAPI contract for synthetic scoring, with strict validation, structured errors, readiness and OpenAPI checks. gRPC contract comparison in the notes. Interpretation review pending. |
| 106 | [Monitoring Classical ML Models](08-mlops-llmops/106-monitoring-ml/) | Five paired synthetic scenarios compare input and score drift, serving skew and labeled model quality. Tested educational PSI and frozen-model controls. Interpretation review pending. |
| 107 | [Monitoring LLM Applications](08-mlops-llmops/107-monitoring-llm/) | Paired synthetic windows track claim review coverage, hallucination, groundedness, toxicity, tail latency and inference cost per accepted task. Interpretation review pending. |
| 108 | [LLM Evaluation](08-mlops-llmops/108-llm-evaluation/) | Paired golden-case regression, critical-case gate, bootstrap and simulated judge calibration. Interpretation review pending. |
| 109 | [CI/CD for ML and LLM Apps](08-mlops-llmops/109-ci-cd-for-ml-llm-apps/) | Synthetic release CLI with integration and smoke checks, hard behavioral gates and verified exit codes. Separate paired bootstrap. Interpretation review pending. |
| 110 | [Cost Optimization in GenAI](08-mlops-llmops/110-cost-optimization/) | Paired synthetic policies compare token budgets, prefix caching, routing, batch tariffs and fallback by spend and task success. Interpretation review pending. |

## Roadmap

| Sequence | Module | Days | Status |
|---:|---|---:|---|
| 0 | Foundations | 1–15 | **15/15 studies implemented** |
| 1 | Classical Machine Learning | 16–35 | **20/20 studies implemented; interpretation review tracked separately** |
| 2 | Unsupervised Learning and Recommender Systems | 36–44 | **9/9 studies implemented; interpretation review pending** |
| 3 | Experimentation, Causality, and Product Thinking | 45–52 | **8/8 studies implemented; interpretation review pending** |
| 4 | [Deep Learning](04-deep-learning/) | 53–62 | **10/10 studies implemented; interpretation review pending** |
| 5 | [NLP, Transformers, and LLMs](05-transformers-llms/) | 63–77 | **15/15 studies implemented; interpretation review pending** |
| 6 | [Embeddings, Semantic Search, and RAG](06-rag-semantic-search/) | 78–88 | **11/11 studies implemented; interpretation review pending** |
| 7 | [Agents and Agentic Workflows](07-agents/) | 89–100 | **12/12 studies implemented; interpretation review pending** |
| 8 | [MLOps and LLMOps](08-mlops-llmops/) | 101–114 | **10/14 studies implemented, with interpretation review pending** |
| 9 | AI System Design | 115–122 | Planned |
| 10 | Interview Preparation | 123–132 | Planned |
| 11 | Portfolio Projects | 133–140 | Planned |

See [ROADMAP.md](ROADMAP.md) for the complete day-by-day plan.

## Quick Start

Create and activate a virtual environment from the repository root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install the shared runtime, test, and notebook dependencies from the canonical
`pyproject.toml`:

```bash
python -m pip install -e ".[dev,notebooks]"
```

`requirements.txt` remains as a compatibility shortcut for the same command.

Run a lightweight example:

```bash
python 00-foundations/01-ai-ml-genai-landscape/example.py
```

Run a first-principles implementation:

```bash
python 00-foundations/06-gradient-descent-from-scratch/from_scratch.py
```

Run all repository quality checks:

```bash
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,imbalance,explainability,boosting,manifold,experimentation,deep-learning,nlp,embeddings,vector-search,agents,mlops]"
python -m nltk.downloader -d .local/nltk_data wordnet
python -c "import tiktoken; [tiktoken.get_encoding(n) for n in ('cl100k_base', 'o200k_base')]"
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/84-reranking/example.py --prepare-model
python scripts/validate_repo.py all
```

The syntax, internal-link, test, and Streamlit smoke-test checks can also be
run separately with `syntax`, `links`, `tests`, or `apps` in place of `all`.
The complete check needs the optional libraries above. Plain `python -m pytest`
is not repository-wide; see the [validation contract](docs/validation.md) for
isolated topic tests, coverage and limitations. For everyday edits, use
[focused checks and resource limits](docs/validation.md#focused-iteration-and-resource-limits)
instead of rerunning the whole curriculum.

Start a local visual laboratory:

```bash
streamlit run 00-foundations/07-probability-essentials/visual_lab.py
```

Dependencies and version bounds are centralized in `pyproject.toml`. Topic
READMEs document execution commands but do not maintain independent dependency
lists.

## Study Format

Published topics are curated from a broader study session. Depending on the
subject, a topic may contain:

```text
README.md
notes.md
example.py
from_scratch.py
notebook.ipynb
interview_questions.md
references.md
tests/
visualizations/
```

Not every topic needs every file. The structure should follow the technical
question rather than force a template.

The intended evidence is:

- theory connected to executable behavior;
- first-principles implementations where they clarify internals;
- comparisons, failure modes, assumptions, and trade-offs;
- deterministic synthetic experiments without invented benchmarks;
- tests for reusable numerical logic;
- selected visual assets when they materially improve understanding;
- interview questions linked back to the underlying implementation;
- observations and conclusions from experiments that were actually run.

## Repository Layout

```text
applied-ai-engineering-lab/
├── 00-foundations/
├── 01-classical-machine-learning/          # Days 16–35 implemented
├── 02-unsupervised-recommender-systems/    # Days 36–44 implemented
├── 03-statistics-experimentation/          # Days 45–52 implemented
├── 04-deep-learning/                       # Days 53–62 implemented
├── 05-transformers-llms/                   # Days 63–77 implemented
├── 06-rag-semantic-search/                 # Days 78–88 implemented
├── 07-agents/                              # Days 89–100 implemented; interpretation review pending
├── 08-mlops-llmops/                        # Days 101–110 implemented, with interpretation review pending
├── 09-ai-system-design/                    # published when started
├── 10-interview-preparation/               # published when started
└── portfolio-projects/                     # Days 133–140
```

The public Git tree may contain only the modules that already have content.
Future directories remain part of the roadmap without being presented as
finished work.

## Scope and Reproducibility

- Examples run locally and do not require paid services or credentials.
- Current studies use synthetic or code-defined data, plus bundled public
  [Wine](02-unsupervised-recommender-systems/39-pca-in-practice/references.md)
  and [handwritten digits](02-unsupervised-recommender-systems/40-t-sne-umap/references.md)
  datasets with source attribution.
- Generated outputs are ignored by default; only selected documentation
  previews are versioned.
- Visual and educational scripts are not production-grade library
  replacements.
- Reported values are demonstrations, not benchmark claims.
- Deployment will be considered only when it adds technical evidence without
  requiring unnecessary ongoing cost.

## AI-Assisted Workflow

AI tools were used as copilots for research, drafting, code suggestions, and
editorial refinement. Automated checks validate specific software behavior; they do not establish
that every interpretation has been personally reviewed by the author. Items
explicitly marked for author review remain pending. The author remains
responsible for technical decisions and published conclusions.

See [Study and Publication Methodology](docs/methodology.md) for the public
workflow and curation principles.

## License

This repository is available under the [MIT License](LICENSE). The examples and
study material may be reused with attribution and without warranty.
