# Applied AI Engineering Lab

[English](README.md) | **Português**

Laboratório público de estudos de Ciência de Dados e IA aplicada, com apoio de
IA na pesquisa, implementação e edição. Conecta teoria, código executável,
experimentos sintéticos, visualizações e testes.

**110 estudos implementados: 15 de fundamentos, 20 de ML clássico, 9 de aprendizado não supervisionado/recomendação, 8 de experimentação, 10 de deep learning, 15 de NLP/Transformers/LLMs, 11 de embeddings/busca semântica/RAG, 12 de agentes e 10 de MLOps/LLMOps.** O roteiro
de 140 tópicos é um plano de aprendizado. As próximas áreas não são projetos
já entregues. [Inventário completo em inglês](README.md#implemented-studies)
e [roteiro](ROADMAP.md).

São oito módulos com todos os tópicos implementados:
[Fundamentos](00-foundations/) (15/15),
[ML clássico](01-classical-machine-learning/) (20/20),
[Aprendizado não supervisionado e recomendação](02-unsupervised-recommender-systems/) (9/9),
[Experimentação, causalidade e produto](03-statistics-experimentation/) (8/8),
[Deep Learning](04-deep-learning/) (10/10),
[NLP, Transformers e LLMs](05-transformers-llms/) (15/15),
[Embeddings, busca semântica e RAG](06-rag-semantic-search/) (11/11, Dias 78–88)
e [Agentes e workflows agênticos](07-agents/) (**12/12**, Dias 89–100).
O nono módulo, [MLOps e LLMOps](08-mlops-llmops/), tem **10/14** estudos
implementados. Os Dias 111–114 permanecem planejados.
A revisão das interpretações permanece separada da implementação.

Os estudos conectam implementação numérica, avaliação sem vazamento,
representações, ranking e decisões sob incerteza. Incluem experimentos
delimitados e código didático testado, não implantações em produção.
O módulo de [NLP, Transformers e LLMs](05-transformers-llms/) conecta
representações de texto, atenção e objetivos de treino a decodificação,
avaliação de prompts e contratos de saída estruturada. Os laboratórios separados
dos Dias 74–75 incluem adaptação sintética, controles de preferências,
decodificação e cache teórico; não medem qualidade de LLM ou serving real.
O [guia visual do Dia 76](05-transformers-llms/76-prompt-engineering/VISUAL_LAB.md)
distingue simulação, replay e adaptador opcional de provedor: implementação não
é evidência de comparação executada com um modelo.

O tópico mais recente é o Dia 110 — Cost Optimization in GenAI. A simulação
pareada compara orçamento de tokens, cache de prefixo, roteamento, tarifa em lote
e fallback pelo custo e pelo sucesso das tarefas. A interpretação aguarda
revisão do autor. [Estudo do Dia 110](08-mlops-llmops/110-cost-optimization/)

No Dia 109 — CI/CD for ML and LLM Apps, dois candidatos
sintéticos passam pelas mesmas verificações funcionais. O gate de avaliação
bloqueia o candidato regredido. A interpretação aguarda revisão do autor.
[Estudo do Dia 109](08-mlops-llmops/109-ci-cd-for-ml-llm-apps/)

No Dia 108 — LLM Evaluation, casos dourados
sintéticos pareados mostram regressões em um recorte crítico, incerteza do
delta e falhas de um juiz simulado. A interpretação aguarda revisão do autor.
[Estudo do Dia 108](08-mlops-llmops/108-llm-evaluation/)

No Dia 107 — Monitoring LLM Applications, duas
janelas sintéticas pareadas comparam cobertura da avaliação, erros factuais,
apoio nas fontes, toxicidade, latência de cauda e custo de inferência por
tarefa aceita. A interpretação aguarda revisão do autor.
[Estudo do Dia 107](08-mlops-llmops/107-monitoring-llm/)

No Dia 106 — Monitoring Classical ML Models, cinco
cenários sintéticos com regressão logística congelada comparam drift de
entradas e escores, skew de serving e qualidade medida com rótulos. A
interpretação aguarda revisão do autor.
[Estudo do Dia 106](08-mlops-llmops/106-monitoring-ml/)

No Dia 105 — APIs for ML and AI Systems, o exemplo
expõe um escore sintético via FastAPI com validação estrita, erros estruturados,
checagem de prontidão e contrato OpenAPI testado. As notas comparam HTTP e
gRPC. A interpretação aguarda revisão do autor.
[Estudo do Dia 105](08-mlops-llmops/105-api-for-ml-ai-systems/)

O Dia 104 — Model Serving Patterns compara
entrega em lote, síncrona, incremental e por jobs com o mesmo classificador
sintético. A simulação de fila compara a latência sob diferentes níveis de
utilização com valores teóricos. A interpretação aguarda revisão do autor.
[Estudo do Dia 104](08-mlops-llmops/104-model-serving-patterns/)

O Dia 103 — Model Registry and Versioning
registra dois modelos sintéticos em MLflow/SQLite, preserva a linhagem de dados
e código e verifica a recuperação da versão selecionada na validação. Um
exemplo didático em SQLite registra o histórico de aliases e a restauração de
uma versão. As interpretações aguardam revisão do autor. [Estudo do Dia 103](08-mlops-llmops/103-model-registry/)

O Dia 102 — Feature Stores usa dados
sintéticos para comparar a consulta histórica com duas junções que admitem
dados futuros e com snapshots online em memória. As interpretações e as políticas
de disponibilidade e expiração aguardam revisão do autor. [Estudo do Dia 102](08-mlops-llmops/102-feature-stores/)

O Dia 101 — MLOps Overview usa classificação sintética com tracking e registry reais em
MLflow/SQLite local, seleção pela validação, gate no teste e inferência com
versão explícita. A suíte do tópico passou em 33 testes locais. O diagnóstico
de mudança de média é separado de degradação preditiva; não há serviço
implantado. Limiares e interpretações permanecem pendentes de revisão do autor. [Estudo do Dia 101](08-mlops-llmops/101-mlops-overview/)

O [Dia 100 — Practical Agent Project](07-agents/100-agent-project/) mantém seu estudo de agente.
O controlador de estoque usa propostas estritas, permissões de leitura,
validação de evidência e idade, eventos JSON e fallback limitado. O estudo analítico
mantém cinco casos sintéticos e vinte combinações de limite de idade. O
[laboratório visual separado](07-agents/100-agent-project/VISUAL_LAB.md) acrescenta
spans locais medidos, nove cenários de execução, avaliação pareada de 10.000 tarefas
sintéticas, estudos de validação/frescor/falhas compartilhadas e custo/latência,
dashboard Streamlit e quatro previews inspecionados. A suíte atual tem 118 testes
locais aprovados. Não há LLM, API remota ou validação de produção; as interpretações
permanecem pendentes de revisão do autor.

O [Dia 99 — Enterprise Conversational Agent Architecture](07-agents/99-conversational-agent/) mantém seu estudo de arquitetura conversacional.
O estudo integra evidência de políticas via TF-IDF, consultas SQLite com escopo,
confirmação vinculada à ação e ao estado, API simulada de cancelamento,
reconciliação de timeout e entrega pendente para suporte. Passaram 19 cenários
sintéticos na fase analítica. O [laboratório separado](07-agents/99-conversational-agent/VISUAL_LAB.md)
acrescenta replay de transações e modelos de roteamento, retrieval, filas e
recursos. Não há execução de LLM, API remota ou validação de produção; as
interpretações permanecem pendentes de revisão do autor.

O [Dia 98 — Agent Observability](07-agents/98-agent-observability/) mantém seu estudo de observabilidade.
O estudo usa tracing local, erros preservados, retries limitados e contabilização
de tokens e custos em cinco cenários analíticos determinísticos, separando
conclusão operacional de sucesso avaliado. O [laboratório separado](07-agents/98-agent-observability/VISUAL_LAB.md)
inclui simulação temporal e spans reais do SDK OpenTelemetry com exportação em
memória e propagação local de carrier W3C. Tempos do simulador e preços são
hipotéticos; isso não é serviço distribuído implantado nem benchmark de LLM ou
produção. As interpretações permanecem pendentes de revisão do autor.

O [Dia 97 — Agent Safety and Guardrails](07-agents/97-agents-safety/) mantém seu estudo de segurança.
O gateway didático verifica ferramenta, tarefa, papel, tenant, ACL, classificação
e destino antes de retornar conteúdo. Foram executados 14 cenários sintéticos
na fase analítica. Houve duas leituras autorizadas, onze negativas e uma
revisão pendente; nenhum caso negado ou em revisão chamou a ferramenta de
conteúdo. Um falso negativo forçado do detector continuou bloqueado pela
autorização. O [laboratório separado](07-agents/97-agents-safety/VISUAL_LAB.md)
modela limiares do detector, autorização, privacidade e trade-offs entre políticas.
Não há autenticação real, benchmark de ataques com LLM ou proteção
completa de PII; as interpretações e escolhas de política requerem revisão do autor.

O [Dia 96 — Human-in-the-Loop](07-agents/96-human-in-the-loop/)
implementa aprovação vinculada à ação, níveis de revisão, expiração,
revalidação, auditoria e recibos simulados locais ao processo. Foram executados
cinco fluxos e nove comparações sintéticas de custo na fase analítica. Os três
seeds selecionaram revisão integral, sem economia de trabalho por revisão
seletiva nessa configuração. O [laboratório separado](07-agents/96-human-in-the-loop/VISUAL_LAB.md)
acrescenta revisão imperfeita, filas e um protótipo SQLite com transação local,
recibos e restauração após reconexão. Não há revisão humana real, execução de
LLM ou garantia de efeitos distribuídos. As interpretações requerem revisão do autor.

O [Dia 94 — Agent Memory](07-agents/94-agent-memory/) mantém seu estudo de memória.
O exemplo usa NumPy e TF-IDF para recuperar memórias sintéticas após filtrar
tenant, usuário, conversa e validade/disponibilidade temporal. Perfis têm
consulta por chave e correções versionadas; o exemplo também aplica abstenção,
orçamento em palavras e remoção dos registros de um usuário. Foram executados
cinco casos de recuperação e 67 testes passaram na fase analítica. A consulta histórica retornou
Vim, a atual retornou VS Code e a pergunta sem relação retornou zero registros.
O [laboratório separado](07-agents/94-agent-memory/VISUAL_LAB.md) acrescenta
consolidação candidata, retrieval no espaço original, packing exato de contexto
e avaliação sintética. O armazenamento existe apenas no processo; não há persistência durável,
execução de LLM ou benchmark de qualidade. As interpretações requerem revisão
do autor.

O [Dia 89 — What Is an AI Agent?](07-agents/89-ai-agent-fundamentals/)
compara chain, workflow e uma política determinística sobre ferramentas fictícias
de pedidos em 36 episódios analíticos sintéticos. O [laboratório separado](07-agents/89-ai-agent-fundamentals/VISUAL_LAB.md)
acrescenta controles de MDP/Bayes e mensagens entre workers simulados, não
colaboração autônoma ou benchmark de LLM. As interpretações permanecem pendentes.

O [Dia 88 — RAG in Production](06-rag-semantic-search/88-rag-in-production/)
mantém seu estudo de operação de RAG.
O replay sintético compara cache com TTL e versionamento, fallback limitado por
deadline e custos de tentativas com falha. A avaliação pareada distingue resposta
entregue, correta e com proveniência antiga; um controle separado usa vetores
construídos para expor falso hit semântico. Latências e custos são modelados,
sem LLM ou benchmark de produção. Interpretações requerem revisão do autor.

O [Dia 87 — RAG Chain vs RAG Agent](06-rag-semantic-search/87-rag-chain-vs-rag-agent/)
mantém seu diagnóstico de orquestração.
O diagnóstico compartilha TF-IDF e respostas extrativas entre fluxos fixos,
roteamento e um controlador adaptativo determinístico. Compara 35 configurações
de pergunta/estratégia e expõe cobertura por rótulos com fatos contraditórios.
Não executa um agente com LLM nem mede custo ou latência. Rótulos e
interpretações continuam pendentes de revisão do autor.

O [Dia 86 — RAG Evaluation](06-rag-semantic-search/86-rag-evaluation/)
mantém seus diagnósticos de context precision, recall por IDs e afirmações,
faithfulness, completude e abstinência sobre três perguntas e doze cenários
sintéticos fixos, sem juiz LLM ou benchmark de sistema.

O [Dia 85 — Grounding and Citations](06-rag-semantic-search/85-grounding-and-citations/)
mantém seus diagnósticos de suporte e atribuição.
Ele separa suporte por afirmação, completude e precisão das citações, resolução
de IDs e integridade de trechos com hashes e offsets. O diagnóstico TF-IDF e os
controles de excesso de citações e remoção de evidência usam uma política de RH
fictícia com rótulos sintéticos explícitos. Não há classificador de entailment,
execução de LLM ou benchmark de produção; rótulos e interpretações requerem
revisão do autor.

O [laboratório visual do Dia 84](06-rag-semantic-search/84-reranking/VISUAL_LAB.md)
conecta doze grupos, 60 documentos fictícios e quatro consultas em uma galeria
HTML offline. Inclui geometria/MMR interativos, teto de recall, métricas,
preservação de evidências, atenção real por camada/cabeça e 45 linhas de
microbenchmarks aquecidos em CPU com modelos fixados. As simulações, a inferência
real e os registros analíticos anteriores permanecem separados. Não há execução
de LLM, SLA de produção ou aprovação das interpretações pelo autor.

O [Dia 83 — Retrieval Strategies](06-rag-semantic-search/83-retrieval-strategies/)
compara BM25, embeddings MiniLM fixados em CPU e fusão RRF sobre dez documentos
sintéticos. Filtros comuns de tenant, jurisdição e status restringem ambos os rankings.
O diagnóstico executado separa recall de candidatos, ranking final e consulta sem
evidência; não há ANN, reranker, execução de LLM ou benchmark de produção.
Os rótulos sintéticos e as interpretações requerem revisão do autor.

O [laboratório visual do Dia 83](06-rag-semantic-search/83-retrieval-strategies/VISUAL_LAB.md)
acrescenta dez grupos, 100 documentos fictícios, doze consultas, embeddings reais
MiniLM em CPU e uma galeria HTML offline com controles funcionais. As medições
separam consultas de desenvolvimento e reservadas, cobertura de candidatos,
ranking final e simulações de filtragem. Seis previews foram tecnicamente
inspecionados; não há reranker, LLM ou evidência de produção, e as interpretações
continuam pendentes de revisão do autor. Os registros analíticos anteriores
permanecem separados.

O [Dia 82 — RAG Chunking Strategies](06-rag-semantic-search/82-rag-chunking-strategies/)
mantém seus diagnósticos de segmentação e registros anteriores.
O exemplo analítico compara tamanho, overlap, estrutura, expansão parent-child e fronteiras
por similaridade lexical em quatro documentos sintéticos. TF-IDF com vocabulário
e IDF fixos e evidências por posição permitem três execuções diagnósticas com
limites comuns de contexto. Não há benchmark de embeddings semânticos densos,
execução de LLM ou avaliação de qualidade de respostas geradas.
As interpretações permanecem pendentes de revisão do autor.

O [laboratório visual do Dia 82](06-rag-semantic-search/82-rag-chunking-strategies/VISUAL_LAB.md)
acrescenta 13 grupos conectados, nove documentos sintéticos, filtros de metadados,
um painel local opcional e varreduras efetivamente executadas com TF-IDF e MiniLM
fixado em CPU. Cada representação tem CSV e registro próprios; o exemplo analítico
anterior mantém seus resultados separados. Não há execução ou avaliação de LLM,
e a revisão das interpretações pelo autor permanece pendente.

O [Dia 81 — RAG Architecture I](06-rag-semantic-search/81-rag-architecture/)
conecta ingestão sintética, chunks com origem e versão, TF-IDF, busca exata,
orçamento de contexto e um substituto extrativo com citações. Seus diagnósticos
distinguem recuperação da fonte e preservação do trecho exigido, sem execução de LLM.

O [Dia 80 — Approximate Nearest Neighbors](06-rag-semantic-search/80-approximate-nearest-neighbors/)
inclui IVF em NumPy e varreduras de esforço de consulta sobre índices FAISS
fixos, com recall, latências aquecidas p50/p95, candidatos IVF, construção e
tamanho serializado registrados em dados sintéticos. O laboratório visual
separado executa experimentos IVF-PQ; ScaNN real continua não executado.
Esses registros não são evidência de produção nem benchmark de relevância.
As interpretações permanecem pendentes de revisão do autor.

O [Dia 79](06-rag-semantic-search/79-vector-databases/) conecta busca exata e IVF didático à integração real com FAISS Flat, HNSW
e IVFFlat em CPU, usando vetores sintéticos e configuração registrada.
Os testes cobrem distâncias, empates, IDs ausentes, sondagem completa,
persistência local do índice e um controle de perda de resultados após filtragem.
As notas comparam responsabilidades de FAISS, pgvector, Pinecone, Weaviate
e Vertex AI Vector Search; o SQL de pgvector permanece ilustrativo e não executado.
O estudo não estabelece relevância semântica, vencedor entre serviços ou
resultado em produção.
O [laboratório visual separado](06-rag-semantic-search/79-vector-databases/VISUAL_LAB.md)
implementa 13 grupos offline, com traços HNSW-inspired, IVF, PQ, filtros, RRF,
arquitetura e armazenamento teórico, além de 88 configurações FAISS sintéticas
efetivamente medidas. Quatro previews foram inspecionados; simulações e medições
permanecem distintas, sem comparação executada entre serviços gerenciados.
A revisão das interpretações pelo autor está pendente.
Os módulos 8–11 continuam planejados; o inventário em inglês detalha cada estudo.

Implementação, verificação automatizada e revisão de interpretações são estados
distintos. Itens explicitamente pendentes continuam pendentes; revisões técnicas
de escopo limitado estão identificadas no [registro de curadoria](docs/CURATION.pt-BR.md).

## Por onde começar

| Pergunta | Estudo | Evidência e limite |
|---|---|---|
| Como conectar dados, validação e inferência? | [Pipeline de ML](01-classical-machine-learning/16-end-to-end-ml-pipeline/) | Churn sintético, pré-processamento dentro dos folds, limiar e persistência testada. Sem implantação real de retenção. |
| O resultado pode estar inflado por vazamento? | [Validação e leakage](01-classical-machine-learning/17-validation-and-leakage/) | Controles com rótulos aleatórios, grupos e disponibilidade temporal. Uma semente não define o tamanho geral do efeito. |
| O que uma regressão ajustada demonstra? | [Regressão linear](01-classical-machine-learning/18-linear-regression-theory/) | Geometria de OLS, resíduos e testes. Identidades no treino não provam generalização ou causalidade. |
| Como funciona o otimizador? | [Gradiente do zero](00-foundations/06-gradient-descent-from-scratch/) | Implementação NumPy e diagnóstico de convergência com dados sintéticos. Finalidade didática; sem suíte própria de testes. |
| Por que associação não basta para intervir? | [Correlação e causalidade](00-foundations/13-correlation-causation/) | Geradores conhecidos para confundimento e seleção. Sem identificação causal em dados empresariais. |
| Preservar variância preserva informação preditiva? | [PCA na prática](02-unsupervised-recommender-systems/39-pca-in-practice/) | Comparação Wine dentro dos folds e contraexemplo com sinal de baixa variância. Variância retida não valida previsão. |
| O que uma métrica de ranking deixa de fora? | [Métricas de ranking](02-unsupervised-recommender-systems/44-ranking-metrics/) | Métricas por ID testadas, denominadores e universo de candidatos explícitos. NDCG condicionado aos candidatos não mede recall de recuperação. |
| Ajustar resolve sobreposição fraca? | [Propensity score e matching](03-statistics-experimentation/50-causal-inference-ii-propensity-score-matching/) | Matching, pesos, balanceamento, retenção e ESS em dados sintéticos. Correção algébrica não estabelece identificação causal. |
| Como um lote vira atualização e resultado fora do treino? | [Loop de treino PyTorch](04-deep-learning/62-pytorch-training-loop/) | Gradientes explícitos, médias ponderadas, checkpoints copiados e seleção só por validação. Uma configuração sintética, não um ranking; interpretação pendente. |
| Acurácia com teacher forcing descreve geração livre? | [Arquitetura Transformer I](05-transformers-llms/67-transformer-architecture-i/) | Sequências sintéticas de inversão distintas, alvos deslocados e avaliação por modo. Acurácia de tokens e exact match de sequência respondem perguntas diferentes; sem benchmark de tradução; interpretação pendente. |
| Uma ação com timeout chegou a ser efetivada? | [Agente conversacional](07-agents/99-conversational-agent/) | Leituras com escopo, consentimento e recibos SQLite separam efeitos efetivados de respostas entregues. Sem reconciliação, mantém handoff de resultado desconhecido em vez de retry cego. Mock local, não execução remota exatamente uma vez; interpretação pendente. |
| Contexto menos redundante preserva a evidência necessária? | [Reranking](06-rag-semantic-search/84-reranking/) | Reranking CPU com revisão fixada, MMR e controle de intervalos da fonte. Na fixture visual sintética, menor redundância também reduz nDCG; mais orçamento de extração não recupera fontes excluídas. Não mede qualidade de resposta de LLM; interpretação pendente. |
| Mais cache hits podem significar menos respostas úteis? | [RAG em produção](06-rag-semantic-search/88-rag-in-production/) | Políticas sintéticas pareadas separam entrega, utilidade, frescor e custo hipotético. Mais hits semânticos não garantem maior utilidade; sem serviço implantado ou capacidade medida; interpretação pendente. |

Em uma visita curta, leia a pergunta e os limites do estudo e examine seu código
e seus testes. Os materiais técnicos detalhados permanecem em inglês.
Interpretações do módulo de ML marcadas como pendentes de revisão do autor
continuam pendentes; implementação e testes não aprovam conclusões em seu nome.
Veja o [registro de curadoria](docs/CURATION.pt-BR.md).

Estudos aplicados com fontes externas estão em repositórios próprios:
[TopVistos](https://github.com/ivanfborges/ML_olympiad_for_students-topvistos_EUA)
e [Airbnb Rio](https://github.com/ivanfborges/eng_dados-analytics_engineering).

## Executar localmente

Python 3.11 ou superior. Na raiz do repositório:

```sh
python -m venv .venv
```

Ative com `.venv/Scripts/Activate.ps1` no PowerShell ou
`source .venv/bin/activate` no Linux/macOS. Instale as dependências declaradas:

```sh
python -m pip install -e ".[dev]"
python 00-foundations/01-ai-ml-genai-landscape/example.py
```

Para a suíte integral, inclua as bibliotecas opcionais utilizadas pelos estudos:

```sh
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,imbalance,explainability,boosting,manifold,experimentation,deep-learning,nlp,embeddings,vector-search,agents,mlops]"
python -m nltk.downloader -d .local/nltk_data wordnet
python -c "import tiktoken; [tiktoken.get_encoding(n) for n in ('cl100k_base', 'o200k_base')]"
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/84-reranking/example.py --prepare-model
python scripts/validate_repo.py all
```

O último comando verifica sintaxe, links, testes isolados por arquivo e abertura
dos aplicativos selecionados via AppTest, sem servidor. Para notebooks, use o
extra `.[dev,notebooks]`. As faixas de dependências em `pyproject.toml` não são
um lock: versões numéricas podem variar entre instalações.
O `python -m pytest` padrão cobre Foundations, não todo o repositório.
Veja o [contrato de validação](docs/validation.md) para comandos, cobertura,
isolamento e limites. Notebooks e aparência no navegador exigem revisão separada.
Para alterações cotidianas, prefira [checks por tópico e limites de recursos](docs/validation.md#focused-iteration-and-resource-limits)
em vez de executar todo o currículo novamente.

Para explorar a interface do pipeline localmente:

```sh
streamlit run 01-classical-machine-learning/16-end-to-end-ml-pipeline/streamlit_app.py
```

## Autoria, evidências e limites

ChatGPT e Codex participam como ferramentas de estudo, programação e edição.
Testes verificam comportamentos específicos; não comprovam revisão pessoal de
todas as interpretações. O autor mantém a responsabilidade pelas decisões e
conclusões. [Metodologia](docs/methodology.pt-BR.md).

Os exemplos usam dados sintéticos ou definidos em código, além do
[Wine](02-unsupervised-recommender-systems/39-pca-in-practice/references.md) e dos
[dígitos manuscritos](02-unsupervised-recommender-systems/40-t-sne-umap/references.md)
públicos distribuídos com scikit-learn, com fontes documentadas. Valores observados
não representam ganhos em produção. Código didático não substitui bibliotecas
validadas; roteiros futuros não indicam experiência de implantação nessas áreas.
Os créditos e referências de cada estudo estão preservados. [Licença MIT](LICENSE).
