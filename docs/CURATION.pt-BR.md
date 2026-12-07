# Registro de curadoria e evidências

[English](CURATION.md) · [Entrada do laboratório](../README.pt-BR.md)

Curadoria de 18/09/2026, a partir da revisão `b369445`. Escopo: selecionar entradas,
corrigir navegação e caminhos de execução e explicitar o estado da revisão.
Não substitui os registros históricos, nem certifica todas as afirmações científicas
ou altera autoria. Nenhum experimento histórico foi reexecutado para a edição.

Atualização de navegação em 08/10/2026: o [índice de ML](../01-classical-machine-learning/)
cobre os tópicos 16–35 implementados, e a entrada da raiz inclui perguntas dos
dias 32, 33 e 35. A seleção e os testes datados abaixo continuam históricos,
não representam o escopo ou os resultados da validação atual. Veja o
[contrato de validação](validation.md).

Uma [validação de referência estável em 08/10/2026](validation.md#stable-reference-check--october-8-2026)
cobre o estado atual da revisão. Ela não substitui o registro de setembro
nem aprova interpretações pendentes.

## Revisão técnica delegada — 08/10/2026

O autor delegou explicitamente a curadoria técnica ao assistente de IA. O
assistente revisou nove itens de interpretação confrontando código local,
definições das métricas e registros públicos existentes, e adotou redações
delimitadas para os escopos abaixo. **A revisão foi feita pelo assistente sob
delegação, não é uma análise pessoal realizada pelo autor.** A responsabilidade
editorial continua com o autor, sem alterar quem realizou esta revisão.

| Estudo / itens | Escopo revisado | Decisão e limite preservado |
|---|---|---|
| 32 · 32-A/B | [Comparação de representações e demonstração aritmética](../01-classical-machine-learning/32-feature-engineering/notes.md#executed-experiments) | Restringir ranking ao gerador favorável e split registrado; distinguir nova história de mudanças na representação e regularização. Manter reutilização de parâmetros de treino como controle aritmético, não ganho preditivo. |
| 33 · 33-A/B/C | [Estratégias de treino e políticas de limiar registradas](../01-classical-machine-learning/33-imbalanced-data/notes.md#executed-experiment) | Manter o trade-off de limiar com scores fixos. Restringir balanceamento a AP/ROC-AUC/recall medidos, preservando confundimento por tamanhos/pesos e ausência de vencedor escolhido no teste. Brier maior não identifica má calibração nem seu mecanismo. |
| 35 · 35-A/B/C/D | [Registro da floresta](../01-classical-machine-learning/35-explainability-classical-ml/notes.md#executed-forest-experiment) e [controle linear](../01-classical-machine-learning/35-explainability-classical-ml/notes.md#executed-linear-control) | Restringir reliance conjunta ao protocolo de perturbação; distinguir quantidades de importância e gap de teste formal de suporte. Manter reconstrução/acordo e controle conhecido como verificações numéricas, não validação causal, de estabilidade ou deploy. |

Nenhum experimento foi reexecutado nesta revisão editorial. Tabelas numéricas,
configurações e ambientes permanecem históricos. Os visuais separados de
32/33/35 e candidatos de outros tópicos ficaram fora do lote e continuam pendentes.
Relatórios de futuras execuções começam pendentes: revisar uma interpretação
pública datada não aprova novas medições, configurações ou explicações.

## Revisão técnica delimitada — 13/11/2026

Sob autorização do autor para executar o plano, o assistente de IA revisou nove
itens de interpretação dos registros históricos abaixo, confrontando fonte local,
fronteiras de avaliação, definições de métricas e observações registradas. A
redação foi adotada/restringida somente nesses itens. **Esta é revisão técnica
realizada pelo assistente, não análise pessoal ou aprovação humana do autor.**
Nenhum experimento histórico foi reexecutado para a revisão editorial; suas
configurações e tabelas de medições foram preservadas.

| Estudo / itens | Registro revisado | Decisão e limite preservado |
|---|---|---|
| 39 · 39-A/B | [Comparação Wine (A) e contraexemplo sintético (C)](../02-unsupervised-recommender-systems/39-pca-in-practice/notes.md#executed-experiments--2026-10-29) | Distinguir seleção por CV de comparação inexistente com baseline no teste. Preservar o contraexemplo em unidades brutas sem atribuir toda a diferença ao número de componentes ou generalizar desempenho abaixo do acaso. |
| 43 · 43-A/B | [Fusão selecionada, candidatos e admissão por metadados](../02-unsupervised-recommender-systems/43-recommender-systems-ii/README.md#executed-record--november-6-2026) | Peso zero significa conteúdo puro, não ganho de fusão. Separar recall de candidatos, métricas agregadas e rankings; admissão não mede relevância de item novo. |
| 50 · 50-A/B | [Ajuste, overlap, retenção por caliper e reutilização](../03-statistics-experimentation/50-causal-inference-ii-propensity-score-matching/notes.md#executed-synthetic-study--2026-11-12) | Restringir menor erro ao gerador e às dez repetições. Preservar mudança de população e distinguir frequências de reutilização de pesos IPW. Balanceamento/ESS não estabelecem identificação. |
| 52 · 52-A/B/C | [Comparador, controle homogêneo e políticas fixas](../03-statistics-experimentation/52-uplift-modeling/notes.md#executed-synthetic-study--2026-11-12) | Não afirmar superioridade do T-Learner. A economia do efeito constante implica valor incremental verdadeiro zero; estimativas não nulas não identificam subgrupos lucrativos. Capacidade fixa não otimiza a fração tratada. |

Interpretações visuais separadas, registros B/D do PCA, outros estudos e relatórios
futuros estão fora do escopo e mantêm suas pendências. Testes automatizados são
registrados separadamente; sua aprovação não amplia esta revisão.

A navegação agora usa oito perguntas complementares, acrescentando PCA (39),
ranking (44) e ajuste por propensão (50) às cinco entradas originais. Os antigos
destaques 32/33/35 permanecem no inventário e índice de ML. A revisão de outubro
e as validações datadas continuam históricas.

## Fila de revisão de Deep Learning — 19/11/2026

Sob autorização para executar o plano, o assistente de IA confrontou as
implementações locais e os registros analíticos datados abaixo e preparou esta
fila. **É curadoria técnica do assistente, não análise pessoal ou aprovação
do autor.** Medições, tabelas e estados históricos de interpretação foram
preservados. Testes automatizados são uma forma separada de evidência.

| Estudo | Pergunta e registro | Limite técnico preservado | Responsável / estado |
|---|---|---|---|
| 54 | [O que diferenças finitas e microbatches demonstram?](../04-deep-learning/54-backpropagation/notes.md#executed-study--2026-11-18) | Acordo sustenta derivadas nos parâmetros testados. Reduzir loss na mesma curva sintética não estabelece generalização ou convergência garantida. | Autor: adotar, restringir ou reescrever; pendente. |
| 58 | [Preservar escala forward implica gradientes estáveis?](../04-deep-learning/58-weight-initialization/notes.md#executed-study--2026-11-18) | Distinguir segundo momento de variância, gradiente da loss de adjunto de saída fixo e inicialização de treinamento supervisionado. Uma direção não define o espectro do Jacobiano. | Autor: confirmar o alcance da explicação; pendente. |
| 60 | [O que concluir do sucesso deste RNN e falha dos modelos com gates?](../04-deep-learning/60-rnn-lstm-gru/notes.md#executed-study--2026-11-19) | Preservar a hipótese não sustentada nesta seed/orçamento. Acurácia não identifica causa de vanishing gradients nem estabelece ranking geral. | Autor: revisar hipótese rejeitada e explicações alternativas; pendente. |
| 61 | [Erro de reconstrução mede raridade?](../04-deep-learning/61-autoencoders/notes.md#executed-study--2026-11-19) | Preservar falhas por mecanismo e calibração normal independente. Ranking, política de alerta e prevalência operacional diferem; o limite PCA refere-se ao objetivo centrado de treino. | Autor: revisar premissas de anomalia e limite prático; pendente. |
| 62 | [O que o score do modelo selecionado estabelece?](../04-deep-learning/62-pytorch-training-loop/notes.md#executed-study--2026-11-19) | Validação escolhe época e arquitetura antes do teste único do selecionado. Protocolos NumPy, PyTorch analítico e visual são exercícios sintéticos distintos. | Autor: revisar evidência e limite de generalização; pendente. |

São cinco itens selecionados, não revisão científica integral dos Dias 53–62.
Resultados visuais separados, estudos não listados e novas execuções ficam
fora desta fila. A raiz acrescenta o Dia 62 como nona pergunta de entrada,
preservando inventário e roadmap. Autorização para editar e testes aprovados
não promovem candidatos a conclusões pessoais.

## Fila de revisão de NLP, Transformers e LLMs — 26/11/2026

Sob autorização para concluir o plano de revisão do módulo, o assistente de IA
confrontou as implementações analíticas locais e os registros datados abaixo.
**Esta é curadoria técnica do assistente, não análise pessoal ou aprovação do
autor.** Medições, configurações e estados de interpretação históricos foram
preservados. Os testes automatizados são evidência separada; os treinamentos
históricos não foram repetidos para esta atualização documental.

| Estudo | Pergunta e registro | Limite técnico preservado | Responsável / estado |
|---|---|---|---|
| 67 | [Acurácia com teacher forcing descreve geração livre?](../05-transformers-llms/67-transformer-architecture-i/notes.md#execution-record--2026-11-25) | A execução fixa de inversão sintética tem acurácia de tokens diferente, mas exact match de sequência igual nos dois modos. Sequências distintas não estabelecem tradução, generalização de comprimento ou ranking; a causa dos erros individuais não foi investigada. | Autor: adotar, restringir ou reescrever a interpretação das duas métricas; pendente. |
| 73 | [Loss de CLM e MLM permite ranquear objetivos de pré-treino?](../05-transformers-llms/73-llm-pretraining/notes.md#execution-record--2026-11-25) | Visibilidade, posições avaliadas e referências de entropia diferem. O split por combinações excluídas muda o suporte empírico; o gap treino/validação não identifica memorização por si só. Não houve teste independente ou avaliação em texto real. | Autor: revisar interpretação da referência entrópica e generalização; pendente. |
| 77 | [O que uma saída estruturada válida ainda não garante?](../05-transformers-llms/77-structured-outputs/notes.md#execution-record--2026-11-26) | Fixtures separam parsing, tipos, aritmética e referência exata; a referência sintética conhecida é um oracle excepcionalmente forte. O [registro visual separado](../05-transformers-llms/77-structured-outputs/VISUAL_LAB.md#execution-record--2026-11-26) acrescenta controles didáticos de permissão e modelos assumidos de retry, não garantia operacional de autorização ou confiabilidade. | Autor: revisar a fronteira entre contrato, evidência factual, retries e permissão; pendente. |

A raiz acrescenta os Dias 67 e 77 como duas perguntas complementares. O Dia 73
permanece nesta fila e no inventário completo. Seleção não é endosso pessoal;
outros estudos, interpretações visuais separadas e novas medições conservam
seus próprios estados de revisão. Testes aprovados e autorização para editar
não promovem esses candidatos em lote a conclusões pessoais.

## Fila de revisão de embeddings, busca semântica e RAG — 02/12/2026

Sob autorização para concluir o plano de revisão do módulo, o assistente
confrontou implementações, definições das métricas e os registros datados abaixo.
**É curadoria técnica realizada pelo assistente, não análise pessoal ou aprovação
do autor.** Os resultados são históricos; nenhum benchmark foi reexecutado para
esta seleção editorial. Testes de regressão numérica são evidência separada.

| Estudo | Pergunta, configuração e registro datado | Resultado observado e interpretação proposta | Limite / responsável pela decisão |
|---|---|---|---|
| 83 | [Por que a fusão não venceu?](../06-rag-semantic-search/83-retrieval-strategies/VISUAL_LAB.md#executed-records--december-1-2026) 01/12: 100 documentos fictícios, cinco consultas reservadas respondíveis; K=5, profundidade 15; alpha=.75 e c=10 escolhidos em seis consultas de desenvolvimento. | Recall@5 médio: dense .900, weighted .867, RRF .727; nDCG .927/.892/.782. Cobertura total dos candidatos não preservou o ranking final do dense; a pergunta sem resposta continuou recebendo documentos. | Uma fixture construída, não ranking geral de dense versus híbrido nem qualidade da resposta. Autor: revisar mecanismos de falha e julgamentos sintéticos; pendente. |
| 84 | [Menor redundância preserva a evidência necessária?](../06-rag-semantic-search/84-reranking/VISUAL_LAB.md#executed-local-records--2026-12-01) 01/12: 60 documentos fictícios, quatro consultas, encoders CPU fixados; K=10, k=3, lambda=.5. | Cross-encoder + MMR reduziu redundância média .72132→.64090 e também nDCG .90814→.82100 frente ao cross-encoder. Na seleção padrão de deadline, mais orçamento de extração não recuperou os quatro intervalos designados já excluídos a montante. | Perda da fonte designada não prova ausência de todo fato semanticamente equivalente. Médias das quatro consultas não são o grid de tempo de uma consulta; sem resultado de qualidade de LLM. Autor: revisar trade-off entre relevância, diversidade e evidência; pendente. |
| 86 | [Uma resposta fiel ainda pode falhar?](../06-rag-semantic-search/86-rag-evaluation/notes.md#executed-synthetic-diagnostic) 01/12: três perguntas fictícias e doze cenários anotados fixos. | Evidência ausente tem CP=1, claim recall=.5 e faithfulness=1; contexto completo com resposta incompleta também tem faithfulness=1 e completude=.5. A resposta de arquivo é fiel ao contexto fornecido, mas não à referência atual. | Rótulos e fórmulas expõem dimensões distintas, não acurácia empírica de LLM/juiz. Doze cenários não são doze perguntas independentes; o visual usa outra fixture. Autor: revisar autoridade das fontes, rótulos e interpretação; pendente. |
| 88 | [Mais cache hits podem significar menos respostas úteis?](../06-rag-semantic-search/88-rag-in-production/VISUAL_LAB.md#executed-record--2026-12-02) 02/12: seed 42, 1.500 requisições sintéticas pareadas; exact versionado + fallback versus cache semântico a .97. | Hits exatos 11,73% versus semânticos 34,07%, mas úteis/requisição 70,33% versus 61,47%. No golden separado de 240 requisições, contexto curto manteve disponibilidade técnica 95,42% com utilidade zero. | Tempos/custos modelados e qualidade plantada, não desempenho medido de serviço. Golden separado da comparação com 1.500 requisições; intervalos nominais ignoram dependência por família. Autor: revisar frescor, utilidade e premissas de cache/release; pendente. |

Os Dias 84 e 88 são duas perguntas complementares na raiz, não endosso das
configurações. As quatro interpretações e os julgamentos sintéticos continuam
pendentes de revisão pessoal. Outros estudos, fases separadas e novas execuções
mantêm seus estados; testes aprovados não significam aprovação em lote.

## Fila de revisão de agentes — 07/12/2026

Sob autorização para concluir o plano de revisão do módulo, o assistente de IA
confrontou implementações e os registros datados existentes abaixo. **É curadoria
técnica realizada pelo assistente, não análise pessoal ou aprovação do autor.**
Configurações, medições e estados históricos de interpretação foram preservados;
nenhum experimento foi reexecutado para esta seleção editorial.

| Estudo | Pergunta, configuração e registro datado | Resultado observado e interpretação proposta | Limite / responsável pela decisão |
|---|---|---|---|
| 96 | [Revisão seletiva necessariamente reduz trabalho?](../07-agents/96-human-in-the-loop/notes.md#local-execution-record--2026-12-03) 03/12: três pares de seeds, cada um com 10.000 ações de validação e 10.000 de teste; sete limiares fixos, detecção assumida .90 e falsa rejeição .05. | As três populações de validação selecionaram limiar zero, duplicando revisão integral. No teste, restaram 149/163/147 execuções prejudiciais; a política selecionada não economizou trabalho nesta configuração. | Custos, impactos e comportamento humano construídos, capacidade instantânea ilimitada; não demonstra que revisão integral é geralmente melhor. O laboratório posterior de SQLite/filas usa outro protocolo. Autor: revisar premissas da política e dano residual; pendente. |
| 98 | [Um trace concluído pode esconder falha da tarefa?](../07-agents/98-agent-observability/experiments.md) 03/12: cinco tarefas roteirizadas, tokens/preços declarados e durações lógicas. | Conclusão operacional foi 3/5; sucesso avaliado, 2/5. O gasto total foi USD .0608: .0304 por sucesso avaliado contra .01216 por tarefa tentada. Tentativas malsucedidas também consomem recursos. | Rótulos semânticos fornecidos, cobrança hipotética e tempo sintético, não uso de provedor ou P95 de serviço. O demo posterior de OpenTelemetry local não transforma essas quantidades em medições de serviço. Autor: revisar rótulos e escopo contábil; pendente. |
| 99 | [Uma ação com timeout chegou a ser efetivada?](../07-agents/99-conversational-agent/experiments.md#e1-integrated-support-scenario-fixture) 04/12: 19 cenários autorados, 28 requisições, cinco tentativas de API mock e oito handoffs distintos; fixture SQLite nova por cenário. | Timeout pós-commit reconciliou o recibo com uma tentativa de API. Sem consulta de recibo disponível, o cancelamento permaneceu efetivado enquanto a resposta sinalizou resultado desconhecido e handoff; confirmação repetida não gerou nova chamada. | Transações locais síncronas e gramática construída, não execução remota exatamente uma vez, avaliação linguística independente ou resolução humana. Autor: revisar incerteza e fronteiras de autoridade; pendente. |
| 100 | [Mais aceitação significa mais conclusões corretas?](../07-agents/100-agent-project/VISUAL_RESULTS.md#2026-12-04--paired-synthetic-evaluation-and-recorded-runtime-traces) 04/12: 10.000 tarefas sintéticas pareadas, seed 100, estratégias A–D. | B aceitou 88,33% com 19,18% de aceitação incorreta; D aceitou 74,18% com 3,52% de aceitação incorreta. Ampliar o limite de idade de D de 300→1.000s elevou conclusão correta de 70,66→73,00% e aceitação incorreta de 3,52→5,51%. | A–D não isolam um único fator. A simulação vetorizada é separada dos nove cenários registrados do controlador; tempo/custo são modelados, não 10.000 execuções medidas do controlador ou cobrança real. Autor: revisar frescor, correção e custo; pendente. |

O Dia 99 substitui a pergunta sobreposta do Dia 77 na seleção da raiz, que
continua com treze perguntas. O Dia 77 permanece no inventário completo e no
registro de curadoria datado; não foi removido ou rebaixado. Esta fila selecionada
não aprova em lote os Dias 89–100, interpretações visuais separadas ou novas
execuções. Testes aprovados não resolvem conclusões pessoais.

## Seleção

As cinco entradas cobrem ciclo de ML (16), fronteiras de avaliação (17), premissas
do modelo (18), implementação numérica (6) e raciocínio causal (13). Todas têm código executável e explicações. Os tópicos 13 e 16–18 têm
testes públicos; o tópico 6 não possui arquivo próprio de testes automatizados
nesta revisão e foi selecionado para inspeção do código, sem igualar sua cobertura. Os demais estudos continuam no inventário;
nenhum foi removido por ser didático. O currículo mantém sua finalidade de formação.

## Revisão pessoal ainda pendente

| Estudo | Registro das interpretações propostas | Decisão do autor que falta |
|---|---|---|
| 16 · Pipeline | [README](../01-classical-machine-learning/16-end-to-end-ml-pipeline/README.md) e [notas](../01-classical-machine-learning/16-end-to-end-ml-pipeline/notes.md) | Adotar, restringir ou reescrever as explicações das simulações de churn, leakage, busca e drift, preservando limites sintéticos e da configuração. |
| 17 · Validação | [Notas](../01-classical-machine-learning/17-validation-and-leakage/notes.md) e [guia visual](../01-classical-machine-learning/17-validation-and-leakage/VISUAL_GUIDE.md) | Revisar otimismo da seleção de atributos, reconhecimento de entidades repetidas e desenho de validação; decidir novas prévias públicas separadamente. |
| 18 · Regressão | [Notas](../01-classical-machine-learning/18-linear-regression-theory/notes.md) e [guia visual](../01-classical-machine-learning/18-linear-regression-theory/VISUAL_GUIDE.md) | Revisar recuperação de coeficientes, ortogonalidade dos resíduos sob má especificação, compromissos de Ridge e imagens propostas. |

Essas pendências já estavam identificadas nos estudos. Testes aprovados e
permissão para editar o portfólio não equivalem a aprovação pessoal das conclusões.
Para promover uma interpretação, registrar a decisão do autor, escopo e ajustes.
Os tópicos não listados não recebem certificação de revisão científica integral.

## Correções e alcance da verificação

- O diretório do pipeline passou a `16-end-to-end-ml-pipeline`, mas comandos,
  cadastro do smoke test, regras de prévias no Git e links do perfil mantinham
  o nome antigo. As referências agora apontam ao diretório implementado.
- Seis links de imagens apontavam a arquivos ausentes. O README explica como
  gerar prévias localmente, sem exibi-las como publicadas. Figuras e métricas
  experimentais não foram regeneradas nesta correção editorial.
- Entrada, metodologia e curadoria disponíveis em inglês e português. Os textos
  técnicos individuais preservam seu idioma.
- `python scripts/validate_repo.py all` verifica sintaxe, links locais, testes
  isolados por arquivo e abertura de aplicativos Streamlit cadastrados sem servidor.
  Isso não certifica todos os controles, layout no navegador ou notebooks.
- As dependências em `pyproject.toml` usam faixas, sem congelamento numérico.
  Os registros históricos preservam suas configurações e não são apresentados
  como medições desta sessão.

A entrega não adiciona benchmark real, serviço em produção, impacto empresarial
ou aprovação humana de novas interpretações.

Verificado em 18/09/2026: sintaxe de 133 arquivos Python, 218 links locais em
85 arquivos Markdown, 276 testes em 25 arquivos isolados e os seis smoke tests
Streamlit aprovados no Windows com Python 3.11.14 e Streamlit 1.64.0.
Esses controles não aprovam as interpretações pendentes acima.
