"""Run with streamlit run app.py --server.fileWatcherType=none."""

from dataclasses import asdict, replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import rag_visual_core as core
from rag_architecture_visualizations import chunking_figure, pipeline_figure, ranking_figure, PALETTE
from visual_corpus import CORPUS, QUESTIONS


st.set_page_config(page_title="RAG architecture laboratory", layout="wide")
st.title("RAG architecture laboratory")
st.caption("Synthetic technical scenarios · exact retrieval · inspect every stage · CPU and offline baseline")


@st.cache_resource(max_entries=12)
def build_index(size, overlap, strategy, backend):
    return core.Index(core.Config(size=size, overlap=overlap, strategy=strategy, backend=backend))


@st.cache_data(max_entries=12)
def dataset_metrics(config):
    return core.evaluate_index(core.Index(config), repetitions=3)


sections = ("RAG architecture", "Ingestion and chunking", "Embedding space", "Indexing and retrieval",
            "Context assembly", "Generation", "Evaluation", "Failure analysis")
with st.sidebar:
    st.header("Experiment controls")
    preset = st.selectbox("Annotated query", [q.query_id + " · " + q.kind for q in QUESTIONS], key="preset")
    preset_index = int(preset[1:3]) - 1
    if st.session_state.get("last_preset") != preset:
        st.session_state.query = QUESTIONS[preset_index].text
        st.session_state.last_preset = preset
    query = st.text_input("Query", key="query")
    size = st.slider("Chunk size (words)", 6, 80, 24, key="size")
    overlap = st.slider("Overlap (words)", 0, size - 1, min(6, size - 1), key="overlap")
    strategy = st.selectbox("Chunking strategy", core.STRATEGIES, index=1, key="strategy")
    k = st.slider("Top-k", 1, 15, 4, key="k")
    threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.0, .05, key="threshold")
    backend = st.selectbox("Retrieval backend", ("tfidf", "dense"), key="backend")
    category = st.selectbox("Document category", ("All",) + tuple(PALETTE), key="category")
    budget = st.slider("Total prompt and output budget (words)", 80, 600, 220, 10, key="budget")
    reserve = st.slider("Reserved output (words)", 0, 60, 30, 5, key="reserve")
    max_chunk = st.slider("Maximum included chunk length (words)", 4, 80, 80, key="max_chunk")
    context_strategy = st.selectbox("Context strategy", core.CONTEXT_STRATEGIES, index=2, key="context_strategy")
    scenario = st.selectbox("Failure scenario", core.FAILURES, key="scenario")
    st.caption("All budgets are whitespace words, not model tokens. Dense runs only from an explicitly prepared cache.")

section = st.selectbox("Laboratory section", sections, key="section")
if not query.strip():
    st.info("Enter a nonempty query to inspect the pipeline.")
    st.stop()
question = next((q for q in QUESTIONS if q.text == query), None)
config = core.Config(size, overlap, k, strategy, backend, threshold, budget, reserve, max_chunk, context_strategy, category)
try:
    cached = build_index(size, overlap, strategy, backend)
    # Do not mutate cached resources when controls change across sessions.
    ranking = cached.rank(query, category=category, threshold=threshold)
    selected = [cached.chunks[i] for i, _ in ranking[:k]]
    context = core.context_assemble(selected, query, config)
except (ValueError, RuntimeError, ImportError, OSError) as exc:
    st.error(str(exc))
    st.stop()

with st.container(horizontal=True):
    st.metric("Indexed chunks", len(cached.chunks), border=True)
    st.metric("Selected chunks", len(selected), border=True)
    st.metric("Prompt + reserve words", f"{context['used_words'] + reserve} / {budget}", border=True)
    value = core.coverage(question, context["passages"])
    st.metric("Annotated evidence coverage", "unlabeled" if value is None else f"{value:.1%}", border=True)
st.caption("Implementation and automated checks are separate from author interpretation review. Similarity is not probability.")


def table(data, label):
    st.dataframe(pd.DataFrame(data), hide_index=True, alt=label)


def response_view(passages, q=question, unsupported=False):
    result = core.simulate(q, passages, unsupported)
    st.warning(result["mode"])
    st.write(result["status"])
    if result["claims"]:
        table(result["claims"], "Supported and explicitly injected unsupported simulator claims")
    else:
        st.info("No supported annotated claim extracted. Arbitrary queries have no answer oracle.")


if section == "RAG architecture":
    active = st.slider("Active pipeline stage", 0, 10, 0)
    st.plotly_chart(pipeline_figure(cached, query, active), width="stretch", alt="Offline and online RAG component responsibilities")
    st.subheader("Actual intermediate records")
    st.json({"document": asdict(CORPUS[2]), "first_chunk": asdict(cached.chunks[0]),
             "vector_dimensions": cached.vectors.shape[1], "query_vector_head": cached.query_vector(query)[:16].tolist(),
             "retrieval": [{"id": cached.chunks[i].chunk_id, "score": score} for i, score in ranking[:k]]})
    st.code(context["prompt"], language="text")
    response_view(context["passages"])

elif section == "Ingestion and chunking":
    stages, metadata = core.preprocess()
    stage = st.slider("Preprocessing stage", 0, len(stages) - 1, 0)
    left, right = st.columns(2)
    left.code(stages[0][1], language="text")
    right.code(stages[stage][1], language="text")
    st.json(metadata)
    st.warning("Removing repeated headings can destroy table context. Uncertain ART-I7 is preserved; no OCR correction is inferred.")
    figure, stats = chunking_figure(size, overlap, strategy)
    st.plotly_chart(figure, width="stretch", alt="Actual word intervals for JOB-42 evidence")
    st.json(stats)
    st.latex(r"N=\max(1,1+\lceil(L-w)/(w-o)\rceil),\quad 0\leq o<w")
    st.caption("Window-count formula applies to nonempty fixed/sliding word windows; sentence and document grouping use their actual boundaries.")
    for policy in core.STRATEGIES:
        chunks = core.chunks_for([CORPUS[2]], size, overlap, policy)
        st.write(policy, core.chunk_statistics(chunks, [CORPUS[2]]))
        table([{**asdict(c), "text": c.text} for c in chunks], f"{policy} word boundaries and text")

elif section == "Embedding space":
    mode = st.radio("Embedding mode", ("Corpus PCA", "Synthetic geometry"), horizontal=True)
    if mode == "Synthetic geometry":
        qv = np.array([st.slider("Query x", -2.0, 2.0, 1.0, .1), st.slider("Query y", -2.0, 2.0, .2, .1), st.slider("Query z", -2.0, 2.0, 0.0, .1)])
        vectors = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [-1, 0, 1]])
        from sklearn.metrics.pairwise import cosine_similarity
        scores = cosine_similarity([qv], vectors)[0]
        normalized = st.checkbox("Normalize displayed vectors")
        if normalized:
            vectors = vectors / np.linalg.norm(vectors, axis=1)[:, None]
            qv = qv / np.linalg.norm(qv) if np.linalg.norm(qv) else qv
        figure = go.Figure(go.Scatter3d(x=vectors[:, 0], y=vectors[:, 1], z=vectors[:, 2], mode="markers+text", text=[f"v{i}" for i in range(5)]))
        figure.add_trace(go.Scatter3d(x=[qv[0]], y=[qv[1]], z=[qv[2]], name="Query", marker=dict(color="red", size=9)))
        st.plotly_chart(figure, width="stretch", alt="Authored three dimensional geometry with movable query")
        table([{"vector": i, "cosine": score, "Euclidean displayed": np.linalg.norm(qv - vectors[i]), "displayed magnitude": np.linalg.norm(vectors[i])} for i, score in enumerate(scores)], "Synthetic cosine and geometric distances")
    else:
        points, query_point, variance = cached.projection(query)
        scores = cached.scores(query)
        rank_map = {i: r + 1 for r, (i, _) in enumerate(ranking)}
        fig = go.Figure()
        for cat, color in PALETTE.items():
            ids = [i for i, c in enumerate(cached.chunks) if c.category == cat and category in ("All", cat)]
            fig.add_trace(go.Scatter3d(x=points[ids, 0], y=points[ids, 1], z=points[ids, 2], mode="markers", name=cat, marker=dict(color=color, size=5), text=[f"{cached.chunks[i].chunk_id}<br>{cached.chunks[i].text}<br>score {scores[i]:.4f} · rank {rank_map.get(i, 'filtered')}" for i in ids], hovertemplate="%{text}<extra></extra>"))
        fig.add_trace(go.Scatter3d(x=[query_point[0]], y=[query_point[1]], z=[query_point[2]], mode="markers", name="Query", marker=dict(color="red", size=10)))
        for i, _ in ranking[:k]:
            fig.add_trace(go.Scatter3d(x=[query_point[0], points[i, 0]], y=[query_point[1], points[i, 1]], z=[query_point[2], points[i, 2]], mode="lines", showlegend=False))
        fig.update_layout(height=620, scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"))
        st.plotly_chart(fig, width="stretch", alt="Corpus PCA projection with original representation space neighbors")
        st.info(f"Rankings use {cached.vectors.shape[1]} original features; PCA retains {variance:.1%} of variance and can distort neighborhoods. TF-IDF is lexical.")

elif section == "Indexing and retrieval":
    st.plotly_chart(ranking_figure(cached, query, question, config), width="stretch", alt="Exact ranked cosine scores and annotated evidence overlap")
    table([{"rank": r + 1, "selected": r < k, "score": score, "source": cached.chunks[i].document_id,
            "relevance": "unlabeled" if question is None else "unanswerable" if not question.evidence else i in core.relevant_indices(question, cached.chunks),
            "text": cached.chunks[i].text} for r, (i, score) in enumerate(ranking)], "Retrieval scores, provenance and evidence-overlap labels")
    if question and question.evidence:
        st.json(core.metrics(question, cached.chunks, [i for i, _ in ranking], k))
        st.caption("Precision divides by requested k; recall uses all canonical evidence-overlapping chunks. RR is truncated at k. Partial overlap is not complete support.")
    else:
        st.info("No positive relevance metrics for arbitrary or unanswerable questions; these metrics are NA.")
    score_matrix = np.array([cached.scores(q.text) for q in QUESTIONS])
    st.plotly_chart(go.Figure(go.Heatmap(z=score_matrix, y=[q.query_id for q in QUESTIONS], x=[c.chunk_id for c in cached.chunks], colorscale="Cividis")), width="stretch", alt="Inspectable query to chunk cosine matrix")
    if st.button("Evaluate labeled dataset hit rate"):
        stats = dataset_metrics(config)
        st.metric("Hit rate on 10 answerable questions", f"{stats.hit.mean():.1%}")
        table(stats, "Per question retrieval metrics; unanswerable metrics are missing")

elif section == "Context assembly":
    for policy in core.CONTEXT_STRATEGIES:
        result = core.context_assemble(selected, query, replace(config, context_strategy=policy))
        st.subheader(policy)
        table(result["decisions"], "Included, duplicated, truncated and excluded passages")
        st.write("Evidence-word coverage:", core.coverage(question, result["passages"]))
        values = [result["base_words"], result["metadata_words"], result["evidence_words"], reserve]
        fig = go.Figure()
        for name, value in zip(("Instructions and query", "Metadata", "Evidence", "Output reserve"), values):
            fig.add_trace(go.Bar(x=[value], y=["word budget"], orientation="h", name=name))
        fig.update_layout(barmode="stack", xaxis=dict(range=[0, budget], title="Approximate words"), height=220)
        st.plotly_chart(fig, width="stretch", alt=f"{policy} serialized word budget", key=policy)
    st.code(context["prompt"], language="text")
    st.info("Offset-aware overlap deduplication preserves provenance. Model token budgets need the actual tokenizer and message format.")

elif section == "Generation":
    from rag_architecture_visualizations import generation_scenarios
    cases = generation_scenarios()
    label = st.selectbox("Generation scenario", [case[0] for case in cases])
    _, q, passages = next(case for case in cases if case[0] == label)
    st.write(q.text)
    table([{"source": p.chunk.source, "text": p.text} for p in passages], "Scenario evidence")
    supplied_prompt = core.SYSTEM + "\nQuestion: " + q.text + "\nEvidence:\n" + "\n".join(core.metadata_text(p.chunk) + "\n" + p.text for p in passages)
    st.code(supplied_prompt, language="text")
    response_view(passages, q)
    st.caption("The simulator has access to authored evidence requirements and is an oracle teaching aid, not general question answering. No LLM integration is enabled.")

elif section == "Evaluation":
    if st.button("Measure current configuration", key="evaluate"):
        detail = dataset_metrics(config)
        table(detail, "Measured per question diagnostics and repeated warm retrieval timing")
        st.json({name: float(detail[name].mean()) for name in ("precision", "recall", "rr", "hit", "coverage_before", "coverage_after")})
    files = sorted((Path(__file__).parent / "outputs").glob("*/09_experiment_results.csv"))
    if files:
        selected_file = st.selectbox("Recorded experiment", files, format_func=lambda path: path.parent.name)
        data = pd.read_csv(selected_file)
        table(data, "Recorded synthetic configuration measurements")
        metric = st.selectbox("Trade-off metric", ("recall", "precision", "rr", "context_words", "coverage_after", "redundancy_pct"))
        filtered = data[(data.backend == backend) & (data.k == min((1, 3, 6), key=lambda value: abs(value - k))) & (data.strategy == strategy)]
        st.caption("Recorded grid view uses nearest measured k among 1/3/6; live controls do not alter historical CSV values.")
        fig = go.Figure(go.Scatter3d(x=filtered["size"], y=filtered.overlap, z=filtered[metric], mode="markers", text=filtered.apply(lambda r: f"size={r['size']} overlap={r['overlap']} k={r['k']}", axis=1)))
        fig.update_layout(scene=dict(xaxis_title="Chunk words", yaxis_title="Overlap words", zaxis_title=metric))
        st.plotly_chart(fig, width="stretch", alt="Discrete measured configuration trade-offs without interpolation")
    else:
        st.info("Generate an experiment CSV with --experiments; no benchmark curves are fabricated here.")

else:
    result = core.failure_run(scenario, config=replace(config, category="All"))
    st.warning(result["explanation"])
    stage_map = {"Ingestion": 1, "Preprocessing": 2, "Chunking": 3, "Indexing": 5, "Query representation": 7, "Retrieval": 8, "Context": 9, "Generation": 10}
    st.plotly_chart(pipeline_figure(result["index"], result["question"].text, stage_map.get(result["origin"], 0)), width="stretch", alt="Failure origin and downstream RAG components")
    st.write("Controlled failure query:", result["question"].text)
    table([{"expected_source": doc_id, "expected_span": text} for doc_id, text in result["question"].evidence], "Expected canonical evidence")
    table([{**asdict(c), "text": c.text} for c in result["index"].chunks], "Actual indexed representation")
    table([{"source": c.source, "text": c.text} for c in result["retrieved"]], "Actual retrieved passages")
    st.code(result["context"]["prompt"], language="text")
    st.json(result["response"])
    st.subheader("Oracle-context control")
    st.json(result["oracle"])
    st.caption("The oracle supplies exact annotated evidence. An injected unsupported-generation claim persists; this does not estimate real LLM behavior.")
