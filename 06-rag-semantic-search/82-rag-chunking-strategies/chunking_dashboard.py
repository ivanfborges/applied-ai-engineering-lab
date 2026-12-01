"""Optional local Streamlit explorer; all retrieval uses the shared laboratory core."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import chunking_lab as core


st.set_page_config(page_title="RAG chunking laboratory", layout="wide")
st.title("RAG chunking laboratory")
st.caption("Synthetic educational documents and annotations. Original-space retrieval; word budgets; no LLM execution.")


@st.cache_resource(max_entries=2)
def laboratory(mode):
    return core.Laboratory(mode)


with st.sidebar:
    st.header("Experiment controls")
    view = st.selectbox("View", ["Evidence and chunks", "Embedding space", "Similarity boundaries", "Parent relationships"], key="view")
    mode = st.selectbox("Embedding representation", ["tfidf", "dense"], key="representation")
    strategy = st.selectbox("Chunking strategy", core.STRATEGIES, key="strategy")
    size = st.slider("Chunk size (words)", 8, 256, 32, 8, key="size")
    ratio = st.slider("Overlap ratio", 0.0, .75, .25, .05, key="overlap")
    cutoff_mode = st.selectbox("Boundary threshold mode", ["fixed", "percentile"], key="cutoff_mode")
    cutoff = st.slider("Boundary threshold", 0.0, 2.0, .65, .05, key="threshold") if cutoff_mode == "fixed" else st.slider("Boundary percentile", 0, 100, 75, key="percentile")
    window = st.slider("Sentence window", 1, 3, 1, key="window")
    minimum = st.slider("Minimum boundary size (words; soft)", 1, size, min(8, size), key="minimum")
    parent_size = st.slider("Parent size (words)", size, 512, max(160, size), 8, key="parent_size")
    child_size = st.slider("Child size (words)", 4, min(128,parent_size), min(16,parent_size), 4, key="child_size")
    top_k = st.slider("Retrieval depth", 1, 12, 3, key="top_k")
    budget = st.slider("Context budget (body words)", 8, 512, 160, 8, key="budget")
    version = st.selectbox("Document version", ["v2", "All", "v1"], key="version")
    access = st.selectbox("Access group", ["public", "All", "restricted"], key="access")
    department = st.selectbox("Department", ["All", "legal", "environment", "platform", "research", "data", "finance", "investigations"], key="department")
    effective = st.selectbox("Effective on", ["2026-12-01", "2025-01-01", "All"], key="effective")
    enrich = st.checkbox("Enrich with section headings", key="enrich")

try:
    lab = laboratory(mode)
except (RuntimeError, ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

query_id = st.selectbox("Query", [q.query_id for q in lab.queries],
                        format_func=lambda value: next(q.text for q in lab.queries if q.query_id == value),
                        index=2, key="query")
query = next(q for q in lab.queries if q.query_id == query_id)
filters = {k:v for k,v in {"version":version, "access_group":access,
                          "department":department,"effective_on":effective}.items() if v != "All"}
active_size = child_size if strategy == "parent-child" else size
overlap = int(active_size*ratio) if strategy in ("overlap", "parent-child") else 0
result = lab.evaluate(strategy, size=active_size, overlap=overlap, top_k=top_k, budget=budget,
                      filters=filters, enrich=enrich, query=query, parent_size=parent_size,
                      threshold=cutoff, threshold_mode=cutoff_mode, minimum=min(minimum,active_size), window=window)
metrics = result["metrics"]
st.session_state["last_metrics"] = metrics
st.session_state["last_ids"] = [c.chunk_id for c in result["hits"]]
st.session_state["last_candidate_count"] = result["candidate_count"]
columns = st.columns(4)
columns[0].metric("Evidence recall", "undefined" if metrics["evidence_recall"] is None else f"{metrics['evidence_recall']:.3f}")
columns[1].metric("Context precision", "undefined" if metrics["context_precision"] is None else f"{metrics['context_precision']:.3f}")
columns[2].metric("Context body words", metrics["body_words"])
columns[3].metric("Repeated body words", metrics["repeated_words"])
indexed = sum(c.end-c.start for c in result["chunks"])
source = sum(len(d.text.split()) for d in lab.documents)
st.caption(f"{len(result['chunks'])} indexed chunks · {result['candidate_count']} eligible candidates · "
           f"{indexed/source:.3f} indexing amplification · {len(result['skipped'])} budget exclusions · "
           f"overlap {overlap} words · query kind: {query.kind}")
if not result["gold"]:
    st.info("This query has no annotated answer. Recall is undefined; inspect irrelevant retrieval and context length separately.")
st.caption("Metadata eligibility is an educational simulation. Parent access is rechecked; this is not a production authorization implementation.")

if view == "Evidence and chunks":
    source_id = st.selectbox("Source document", list(lab.by_id), key="source")
    document = lab.by_id[source_id]
    st.text_area("Original document", document.text, height=260, disabled=True)
    local = [c for c in result["chunks"] if c.document_id == source_id]
    chart = go.Figure()
    for i,c in enumerate(local[:100]):
        chart.add_trace(go.Scatter(x=[c.start,c.end], y=[i,i], mode="lines",showlegend=False,
                                   line=dict(width=6,color="#8064A2" if c.parent_id else "#0072B2"),
                                   text=[c.text[:180]]*2,hovertemplate="%{text}<extra></extra>"))
    gold_indices = sorted(i for d,v,i in result["gold"] if d == source_id and v == document.version)
    if gold_indices:
        chart.add_trace(go.Scatter(x=gold_indices,y=[-2]*len(gold_indices),mode="markers",name="Gold positions",marker_color="#008978"))
    chart.update_layout(title="Actual source intervals (first 100 chunks); overlap appears horizontally",xaxis_title="Source word position",yaxis_title="Chunk index",height=380)
    st.plotly_chart(chart,width="stretch",alt="Generated source intervals and independent gold word positions")
    st.dataframe(pd.DataFrame([dict(chunk_id=c.chunk_id, heading=c.section_heading, start=c.start,end=c.end,
                                   words=c.end-c.start,parent=c.parent_id,reason=c.boundary_reason,text=c.text)
                              for c in local]),alt="Chunks with source offsets and boundary reasons")
elif view == "Embedding space":
    chunks=result["chunks"]
    vectors=lab.representation.encode([core.embedding_text(c,enrich) for c in chunks])
    q=lab.representation.encode([query.text])[0]
    coords,variance=core.projection(np.vstack([vectors,q]))
    scores=vectors@q
    hits={c.chunk_id for c in result["hits"]}
    chart=go.Figure(go.Scatter3d(x=coords[:-1,0],y=coords[:-1,1],z=coords[:-1,2],mode="markers",
                                 marker=dict(size=[7 if c.chunk_id in hits else 3 for c in chunks],color=scores,colorscale="Viridis"),
                                 text=[c.chunk_id+"<br>"+c.text[:150] for c in chunks],hovertemplate="%{text}<extra></extra>"))
    chart.add_trace(go.Scatter3d(x=[coords[-1,0]],y=[coords[-1,1]],z=[coords[-1,2]],mode="markers",name="Query",marker=dict(size=10,color="#C23B43",symbol="diamond")))
    chart.update_layout(height=650,scene=dict(xaxis_title="PC 1",yaxis_title="PC 2",zaxis_title="PC 3"))
    st.plotly_chart(chart,width="stretch",alt="Current chunks and query in a shared three component PCA projection")
    st.caption(f"PCA explained variance {sum(variance):.1%}. Projection refits for this current view; coordinates distort distances and are not comparable across reruns. Rankings use original-space cosine.")
elif view == "Similarity boundaries":
    doc=lab.documents[0]
    ranges,info=core.semantic_ranges(doc,lab.representation,size,minimum,cutoff,cutoff_mode,window)
    chart=go.Figure(go.Bar(x=list(range(len(info["distances"]))),y=info["distances"],name="Measured adjacent distance"))
    chart.add_hline(y=info["threshold"],line_color="#C23B43")
    chart.update_layout(title="Lexical boundaries (TF-IDF) or dense boundaries: actual vectors",xaxis_title="Sentence boundary",yaxis_title="1 - cosine similarity")
    st.plotly_chart(chart,width="stretch",alt="Actual adjacent sentence-window distances and selected boundary threshold")
    st.dataframe(pd.DataFrame(ranges,columns=["Start word","End word","Boundary reason"]),alt="Distance-triggered versus size-forced chunk boundaries")
else:
    parents=[dict(parent_id=c.chunk_id,document=c.document_id,version=c.version,start=c.start,end=c.end,text=c.text)
             for c in result["parents"].values()]
    if parents:
        st.dataframe(pd.DataFrame(parents),alt="Bounded parents with source offsets and text")
        st.write(f"Raw parent references: {len(result['candidates'])}; unique candidates: {len(result['unique'])}")
    else:st.info("Choose parent-child to inspect the parent store and resolved references.")

st.subheader("Retrieved evidence and final context")
st.dataframe(pd.DataFrame([dict(rank=i+1,document=c.document_id,version=c.version,score=s,
                               start=c.start,end=c.end,parent=c.parent_id,text=c.text)
                          for i,(c,s) in enumerate(zip(result["hits"],result["scores"]))]),
             alt="Original-space cosine hits after eligibility filtering")
context="\n\n".join(f"[{c.chunk_id}] {c.text}" for c in result["selected"])
st.code(context or "No context fits this budget.",language=None)
st.caption("Citation headers above are outside the body-word cap. Use a model tokenizer and a complete prompt budget for real generation.")
st.download_button("Download current metrics",data=pd.DataFrame([metrics]).to_csv(index=False),
                   file_name="chunking_metrics.csv",mime="text/csv")
