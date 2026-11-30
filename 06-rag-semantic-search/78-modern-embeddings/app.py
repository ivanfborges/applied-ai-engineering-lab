"""Local live semantic search; original-dimensional retrieval, fixed document PCA."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from example import TOPIC, encode_texts, load_encoder
from visual_core import search, semantic_experiment
from visual_data import CATEGORY_COLORS, CORPUS, JUDGED_QUERIES

st.set_page_config(page_title="Modern embeddings: live semantic search", layout="wide")
st.title("Modern embeddings: live semantic search")
st.caption("Real local CPU inference on 48 synthetic English sentences. Rankings use original 384D cosine; PCA is a lossy display. Author interpretation review required.")


@st.cache_resource(max_entries=1)
def encoder_resource():
    return load_encoder()


@st.cache_resource(max_entries=1)
def document_resource():
    return semantic_experiment(encoder_resource(), TOPIC / "outputs" / "embedding-cache")


@st.cache_data(max_entries=32)
def query_embedding(text):
    return encode_texts(encoder_resource(), [text])


with st.form("query_form"):
    text = st.text_input("Natural-language query", value=JUDGED_QUERIES[0]["text"], key="query_text")
    submitted = st.form_submit_button("Encode and search", key="search", type="primary")

top_k = st.slider("Top K", min_value=1, max_value=48, value=5, key="top_k")
threshold = st.slider("Minimum original-space cosine", min_value=-1.0, max_value=1.0, value=-1.0, step=0.05, key="threshold")
category = st.selectbox("Semantic category (manual labels)", ["All", *CATEGORY_COLORS], key="category")
st.caption("Submit to encode new query text. Filters reuse the last submitted query and its cached vector. Labels are manually assigned; no relevance threshold has been calibrated.")

if submitted:
    query_text = (text or "").strip()
    if not query_text:
        st.error("Enter a nonempty query.")
    else:
        try:
            with st.spinner("Encoding with the prepared local model"):
                st.session_state["active_query_vector"] = query_embedding(query_text)
                st.session_state["active_query"] = query_text
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))

if "active_query_vector" not in st.session_state:
    st.info("Submit a query to run real local inference. Prepare model files with example.py --prepare-model before launch.")
else:
    try:
        data = document_resource()
        vector = st.session_state["active_query_vector"]
        result = search(data["vectors"], vector, data["pca"], k=top_k, threshold=threshold, category=category)
        st.session_state["result_ids"] = [CORPUS[i]["id"] for i in result["indices"]]
        st.caption("Current result query: " + st.session_state["active_query"])
        st.metric("Retrieved documents", len(result["indices"]))
        if not result["indices"]:
            st.warning("No documents satisfy the category and cosine threshold.")
        table = pd.DataFrame([{"Rank": rank+1, "Document": CORPUS[i]["id"], "Original cosine": float(result["scores"][i]),
                               "Category": CORPUS[i]["category"], "Text": CORPUS[i]["text"]}
                              for rank, i in enumerate(result["indices"])],
                             columns=["Rank", "Document", "Original cosine", "Category", "Text"])
        st.dataframe(table, hide_index=True, alt="Retrieved document ranking with original-space cosine and full text")
        xyz = data["coordinates"]
        query_xyz = result["query_coordinates"]
        selected = result["indices"]
        fig = go.Figure(go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode="markers", name="Documents",
                                    text=[f"{row['id']}: {row['text']} | cosine={result['scores'][i]:.5f}" for i,row in enumerate(CORPUS)], hoverinfo="text",
                                    marker=dict(size=[8 if i in selected else 4 for i in range(len(CORPUS))],
                                                color=["#D55E00" if i in selected else "#aab8c5" for i in range(len(CORPUS))])))
        fig.add_trace(go.Scatter3d(x=[query_xyz[0]], y=[query_xyz[1]], z=[query_xyz[2]], mode="markers", name="Query",
                                  marker=dict(size=10,color="#0072B2",symbol="diamond")))
        for i in selected:
            points = np.vstack([query_xyz, xyz[i]])
            fig.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode="lines",name=f"{CORPUS[i]['id']} cosine={result['scores'][i]:.3f}"))
        ratio = data["explained_variance_ratio"]
        fig.update_layout(title=f"Document-fitted PCA retains {ratio.sum():.1%} variance; retrieval uses 384D",
                          scene=dict(xaxis_title="PC1",yaxis_title="PC2",zaxis_title="PC3",aspectmode="data"),height=650,
                          template="plotly_white",uirevision="document-pca")
        st.plotly_chart(fig, width="stretch", alt="Lossy PCA projection of corpus, query and original-space retrieved documents", key="search_projection")
        projected = np.linalg.norm(xyz-query_xyz,axis=1)
        pca_nearest = np.argsort(projected,kind="stable")[:top_k]
        original = np.argsort(-result["scores"],kind="stable")[:top_k]
        st.caption(f"Unfiltered diagnostic: original top K={[CORPUS[i]['id'] for i in original]}; projected Euclidean top K={[CORPUS[i]['id'] for i in pca_nearest]}. Agreement is not assumed; filtering above is separate.")
    except (ValueError, RuntimeError, OSError) as error:
        st.error(str(error))
