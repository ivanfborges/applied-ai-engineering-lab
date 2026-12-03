"""Agent Memory — Interactive Visual Learning Lab (offline, synthetic, process-local)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib import pyplot as plt

from evaluation import STRATEGIES, evaluate, summary
from from_scratch import recency_scores
from memory_engine import Access, MemoryEngine, Record, TYPES, normalize_weights, select_context
from simulation_data import ACCESS, NOW, TOPICS, consolidation, context_candidates, fixture, session_story, timeline, write_schedule
import visualizations as viz

SECTIONS = ("Agent memory overview", "Memory taxonomy and lifecycle", "Memory decay", "Embedding space",
            "Composite ranking", "Temporal validity", "Memory consolidation", "Context budget optimization",
            "Isolation and reliability", "Evaluation dashboard")

st.set_page_config(page_title="Agent Memory Lab", layout="wide")
st.session_state.setdefault("position", 0)
st.session_state.setdefault("playing", False)
st.session_state.setdefault("reset_epoch", 0)


def control_key(name: str) -> str:
    epoch = st.session_state.reset_epoch
    return name if epoch == 0 else f"{name}_reset_{epoch}"


def reset_controls() -> None:
    # New widget identities remount browser inputs; deleting server state alone
    # can leave a dirty text field visually showing its previous value.
    epoch = st.session_state.reset_epoch + 1
    for key in list(st.session_state):
        if key not in ("section", "seed", "speed"):
            del st.session_state[key]
    st.session_state.update(position=0, playing=False, reset_epoch=epoch)


def advance(delta: int) -> None:
    st.session_state.position = (st.session_state.position + delta) % 24
    key = control_key("story_step")
    if key in st.session_state:
        st.session_state[key] = st.session_state.position % 7 + 1


@st.cache_data(max_entries=6)
def cached_evaluation(seed: int, size: int, k: int, budget: int) -> pd.DataFrame:
    return evaluate(size, seed, k, budget)


@st.cache_data(max_entries=8)
def cached_fixture(seed: int) -> pd.DataFrame:
    return fixture(seed=seed).table()


def display_figure(fig) -> None:
    st.pyplot(fig, width="stretch", alt=fig._suptitle.get_text() if fig._suptitle else "Synthetic memory experiment")
    plt.close(fig)


def chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, alt=str(fig.layout.title.text or "Synthetic memory chart"))


with st.sidebar:
    st.title("Agent Memory")
    section = st.selectbox("Experiment", SECTIONS, key="section")
    seed = st.number_input("Synthetic seed", min_value=0, max_value=100000, value=94, step=1, key="seed")
    st.caption("Local, reproducible synthetic data. No LLM or external service.")
    st.button("Reset section defaults", on_click=reset_controls, icon=":material/restart_alt:", width="stretch")

st.title("Agent Memory — Interactive Visual Learning Lab")
st.caption("Inspect what is stored, when it becomes available, why it is retrieved, and how it competes for context.")
with st.container(horizontal=True):
    st.button("Step backward", on_click=advance, args=(-1,), icon=":material/skip_previous:")
    st.button("Step forward", on_click=advance, args=(1,), icon=":material/skip_next:")
    st.toggle("Play", key="playing", help="Turn off to pause. Only the selected experiment rerenders.")
    speed = st.select_slider("Animation speed (steps/second)", options=[0.5, 1.0, 2.0], value=1.0, key="speed")


@st.fragment(run_every=(1.0 / speed) if st.session_state.playing else None)
def experiment_panel() -> None:
    if st.session_state.playing:
        advance(1)
    position = st.session_state.position
    st.subheader(section)
    st.caption(f"Animation position {position+1}/24. Step controls affect the active scene; sliders change its assumptions.")
    if section == SECTIONS[0]:
        st.write("Memory is external context reconstruction. Both agents see the same request; only one reuses eligible records.")
        st.session_state.setdefault(control_key("story_step"), position % 7 + 1)
        step = st.slider("Conversation step", min_value=1, max_value=7, key=control_key("story_step"))
        display_figure(viz.comparison_plot((position % 7) if st.session_state.playing else step-1))
        st.dataframe(session_story().head(step), hide_index=True, alt="Synthetic session requests and exact memory IDs used")
        st.info("Interview insight: cross-session recall does not imply that model weights changed. Responses here are deterministic templates.")
    elif section == SECTIONS[1]:
        st.write("Scope (short/long term) and content type are independent. Long-term scope here still uses a process-local store.")
        display_figure(viz.lifecycle_plot(position % 9))
        display_figure(viz.taxonomy_plot())
        mode = st.segmented_control("Write mode", ["Synchronous", "Asynchronous"], default="Synchronous", key=control_key("write_mode"))
        data = write_schedule(mode == "Asynchronous")
        st.dataframe(data, hide_index=True, alt="Constructed write-stage timings in milliseconds")
        display_figure(viz.write_plot((position+1)/24))
        source = st.selectbox("Observation source", ["verified-tool", "unverified"], key=control_key("write_source"))
        authorized = st.checkbox("Actor owns namespace", value=True, key=control_key("write_owner"))
        record = Record("write-demo", "Fictional task observation", source=source,
                        confidence=1.0 if source == "verified-tool" else .2,
                        user_id="user-a" if authorized else "user-b")
        try:
            MemoryEngine().add(record, actor=ACCESS, validate_write=True)
            st.success("Synthetic write policy accepts this observation.")
        except ValueError as error:
            st.warning(str(error))
        st.info("Interview insight: async writing trades response-path work for delayed visibility; these delays are simulated, not measured.")
    elif section == SECTIONS[2]:
        kind = st.selectbox("Memory type", TYPES, key=control_key("decay_type"))
        age = st.slider("Memory age (days)", 0, 365, 30, key=control_key("decay_age"))
        parameterization = st.segmented_control("Decay parameterization", ["Half-life", "Lambda"], default="Half-life", key=control_key("decay_mode"))
        if parameterization == "Half-life":
            half = st.slider("Half-life (days)", 1, 365, 30, key=control_key("decay_half"))
            rate = np.log(2)/half
        else:
            rate = st.slider("Decay rate lambda (per day)", .002, .7, .023, .001, key=control_key("decay_lambda"))
            half = np.log(2)/rate
        with st.container(horizontal=True):
            st.metric("Recency weight", f"{recency_scores([age], half)[0]:.4f}", border=True)
            st.metric("Half-life (days)", f"{half:.2f}", border=True)
            st.metric("Lambda / day", f"{rate:.4f}", border=True)
        st.latex(r"R(a)=e^{-\lambda a}=2^{-a/h},\quad \lambda=\ln(2)/h")
        display_figure(viz.decay_plot(age))
        display_figure(viz.decay_strategy_plot())
        chart(viz.decay_surface(), "decay_surface")
        st.info(f"Interview insight: a {kind} record's recency and its validity are distinct. The type selector does not silently assign a retention policy.")
    elif section == SECTIONS[3]:
        st.write("These are generated 8D vectors, not neural embeddings. PCA only changes display coordinates; retrieval remains in 8D.")
        topic = st.selectbox("Query topic", TOPICS, key=control_key("geo_topic"))
        count = st.slider("Dataset size", 24, 600, 120, 24, key=control_key("geo_size"))
        noise = st.slider("Vector noise", 0.0, .6, .18, .02, key=control_key("geo_noise"))
        user = st.selectbox("User identity", ["user-a", "user-b"], key=control_key("geo_user"))
        kind = st.selectbox("Memory type", ["all", *TYPES], key=control_key("geo_type"))
        k = st.slider("Top-K", 0, 20, 5, key=control_key("geo_k"))
        threshold = st.slider("Signed cosine threshold", -1.0, 1.0, .1, .05, key=control_key("geo_threshold"))
        offset = st.slider("Query coordinate 8", -2.0, 2.0, 0.0, .1, key=control_key("geo_offset"))
        fig, table = viz.embedding_figure(count, noise, int(seed), TOPICS.index(topic), k, threshold,
                                          replace(ACCESS, user_id=user), kind, offset)
        chart(fig, "embedding")
        st.dataframe(table.sort_values("cosine", ascending=False), hide_index=True,
                     alt="Synthetic vectors scored in their original 8D space, with selection and authorization flags")
        angle = st.slider("Angle for cosine explanation (degrees)", 0, 180, 60, key=control_key("cosine_angle"))
        display_figure(viz.cosine_plot(angle))
        st.info("Interview insight: cosine compares direction; a PCA neighborhood and Euclidean distance can imply different rankings.")
    elif section == SECTIONS[4]:
        st.write("Normalize the four slider weights; ownership and temporal validity remain hard gates.")
        raw = [st.slider(label, 0.0, 1.0, default, .05, key=control_key("weight_"+name))
               for label, default, name in [("Similarity weight", .6, "similarity"), ("Recency weight", .2, "recency"),
                                            ("Importance weight", .1, "importance"), ("Confidence weight", .1, "confidence")]]
        try:
            weights = normalize_weights(raw)
        except ValueError as error:
            st.warning(str(error))
            return
        half = st.slider("Half-life (days)", 1, 365, 30, key=control_key("rank_half"))
        threshold = st.slider("Minimum lexical relevance", 0.0, 1.0, .05, .05, key=control_key("rank_threshold"))
        k = st.slider("Top-K", 0, 12, 3, key=control_key("rank_k"))
        query = st.text_input("Current query", "database connection timeout", key=control_key("rank_query"))
        st.write("Effective weights:", dict(zip(("relevance", "recency", "importance", "confidence"), weights.round(3))))
        if not query.strip():
            st.warning("Enter a nonempty query.")
            return
        table = fixture(seed=int(seed)).rank(query, ACCESS, NOW, weights=weights, half_life=half, threshold=threshold)
        selected = select_context(table, 160, top_k=k)
        eligible = selected[selected.eligible].head(12)
        fig = go.Figure()
        for col, name, color in [("similarity_part", "Relevance", "#38a877"), ("recency_part", "Recency", "#e58b35"),
                                  ("importance_part", "Importance", "#9f7aea"), ("confidence_part", "Confidence", "#29b6cf")]:
            fig.add_trace(go.Bar(x=eligible[col], y=eligible.memory_id, orientation="h", name=name, marker_color=color))
        fig.update_layout(barmode="stack", xaxis_title="Weighted heuristic score", yaxis_title="Eligible memory ID")
        chart(viz.plotly_style(fig, "Candidate score contributions"), "ranking")
        st.dataframe(selected, hide_index=True, alt="Raw features, weighted contributions, rank and explicit rejection reason")
        display_figure(viz.decision_plot())
        importance = st.slider("Surface importance", 0.0, 1.0, .5, .05, key=control_key("surface_importance"))
        confidence = st.slider("Surface confidence", 0.0, 1.0, .8, .05, key=control_key("surface_confidence"))
        chart(viz.score_surface(weights, half, importance, confidence), "score_surface")
        st.info("Interview insight: a recent irrelevant memory can have a composite score, but the relevance gate can still exclude it.")
    elif section == SECTIONS[5]:
        day = st.slider("Historical query day", 1, 60, 40, key=control_key("temporal_day"))
        deleted = st.toggle("Explicitly delete all editor versions", key=control_key("temporal_deleted"))
        display_figure(viz.temporal_plot(day, deleted))
        data = timeline(day, deleted)
        st.dataframe(data, hide_index=True, alt="Versioned preferences and their eligibility at the selected historical day")
        versioned = "No retained preference" if data.empty else "; ".join(data.loc[data.reason == "eligible", "content"])
        st.table(pd.DataFrame({"strategy": ["Append-only (no validity)", "Latest overwrite", "Version-aware"],
                               "historical_lookup": ["All retained versions conflict" if not data.empty else "Deleted",
                                                      "Only last stored value; earlier history lost" if not data.empty else "Deleted", versioned]}),
                 alt="Conceptual historical lookup comparison; version-aware result is computed from the selected day")
        late = st.slider("Backdated report query day", 1, 60, 40, key=control_key("late_day"))
        engine = fixture()
        st.write("Late report event=10, available=50; reason:", engine.reason(engine.records["late"], ACCESS, late))
        display_figure(viz.leakage_plot())
        st.info("Interview insight: event, effective and availability time answer different questions. Deleted history cannot be reconstructed by this live store.")
    elif section == SECTIONS[6]:
        approved = st.checkbox("Simulate explicit human approval", key=control_key("consolidate_approved"))
        support = st.slider("Minimum supporting episodes", 1, 5, 3, key=control_key("consolidate_support"))
        candidate, evidence = consolidation(approved, support)
        display_figure(viz.consolidation_plot(approved and support <= 3, min(5, position+1)))
        st.dataframe(evidence, hide_index=True, alt="Episode provenance with supporting and contradictory roles")
        st.write("Candidate:", candidate.content)
        st.write("Heuristic confidence:", candidate.confidence, "Status:", candidate.status)
        st.warning("The approval control is part of the simulation. It does not approve this study on the author's behalf.")
        st.info("Interview insight: consolidation can improve reuse, but exceptions constrain a hypothesis and do not establish causality.")
    elif section == SECTIONS[7]:
        st.latex(r"\max \sum_i z_i S_i\quad\mathrm{s.t.}\quad\sum_i z_i L_i\le B,\ z_i\in\{0,1\}")
        total = st.slider("Total context tokens (synthetic)", 300, 1600, 800, 50, key=control_key("context_total"))
        reserve = st.slider("Reserved generation tokens", 0, 400, 180, 20, key=control_key("context_reserve"))
        count = st.slider("Candidate memories", 1, 20, 10, key=control_key("context_count"))
        length = st.slider("Memory length multiplier", 0.5, 2.0, 1.0, .1, key=control_key("context_length"))
        redundant = st.slider("Redundancy level", 0.0, 1.0, .3, .1, key=control_key("context_redundancy"))
        strategy = st.selectbox("Selection strategy", ["score", "density", "exact", "diversity"], key=control_key("context_strategy"))
        overhead = {"System instructions": 100, "Current query": 40, "Short-term history": 120, "Tool outputs": 80,
                    "Reserved generation": reserve}
        memory_budget = max(0, total-sum(overhead.values()))
        if total < sum(overhead.values()):
            st.warning("Fixed prompt parts plus generation reserve exceed total context; no memories fit.")
        candidates = context_candidates(count, redundant, int(seed))
        candidates.token_count = np.maximum(1, np.ceil(candidates.token_count*length)).astype(int)
        selected = select_context(candidates, memory_budget, strategy, redundancy=redundant)
        chosen = selected[selected.selected]
        with st.container(horizontal=True):
            st.metric("Memory budget", memory_budget, border=True)
            st.metric("Selected utility", f"{chosen.score.sum():.3f}", border=True)
            st.metric("Unused memory tokens", memory_budget-int(chosen.token_count.sum()), border=True)
            st.metric("Duplicate content groups", len(chosen)-chosen.group.nunique(), border=True)
        st.dataframe(pd.DataFrame([{"part": name, "synthetic_tokens": value} for name, value in overhead.items()]
                                  + [{"part": "Retrieved memories", "synthetic_tokens": int(chosen.token_count.sum())}]),
                     hide_index=True, alt="Synthetic allocation across all prompt parts and generation reserve")
        st.dataframe(selected, hide_index=True, alt="Candidate utility, synthetic token costs, overlap groups and selection decisions")
        display_figure(viz.context_plot(memory_budget, count, redundant, candidates))
        display_figure(viz.utility_curve_plot(candidates))
        st.info("Interview insight: exact additive knapsack bounds greedy additive utility, not a separately defined diversity objective or answer quality.")
    elif section == SECTIONS[8]:
        strict = st.toggle("Strict namespace filtering", value=True, key=control_key("isolation_strict"))
        display_figure(viz.isolation_plot(strict))
        display_figure(viz.poisoning_plot(position % 5))
        validate = st.toggle("Validate provenance on write", value=True, key=control_key("poison_validate"))
        engine = MemoryEngine()
        incorrect = Record("wrong", "Fictional routing queue label is red.", "semantic", source="unverified", confidence=.2)
        try:
            engine.add(incorrect, actor=ACCESS, validate_write=validate)
            st.warning("Unsafe path stored red; future retrieval can repeat the incorrect label.")
        except ValueError as error:
            st.success("Write blocked: " + str(error))
        if "wrong" in engine.records:
            engine.invalidate("wrong", ACCESS, 2)
        engine.add(Record("correct", "Fictional routing queue label is blue.", "semantic", source="verified-tool",
                          event_timestamp=2, available_at=2, valid_from=2), actor=ACCESS, validate_write=True)
        st.dataframe(engine.rank("routing queue label", ACCESS, 3), hide_index=True,
                     alt="Actual synthetic correction invalidates the unreliable record and retains verified evidence")
        st.info("Interview insight: source labels here are trusted simulation inputs. A real application must authenticate sources and enforce write authorization.")
    elif section == SECTIONS[9]:
        st.write("A–D are deliberately unsafe baselines. E applies hard filters; F adds exact small-set context packing. Labels are manually specified synthetic relevance.")
        with st.form("evaluation_controls"):
            size = st.selectbox("Collection size", [32, 100, 1000, 10000], key=control_key("eval_size"))
            k = st.slider("Top-K", 1, 8, 3, key=control_key("eval_k"))
            budget = st.slider("Memory token budget", 20, 240, 80, 10, key=control_key("eval_budget"))
            run = st.form_submit_button("Run evaluation", icon=":material/play_arrow:")
        if run:
            st.session_state.evaluation_result = cached_evaluation(int(seed), size, k, budget)
        if "evaluation_result" in st.session_state:
            data = st.session_state.evaluation_result
            aggregated = summary(data)
            display_figure(viz.metric_plot(aggregated))
            display_figure(viz.metric_plot(aggregated, True))
            st.dataframe(aggregated, hide_index=True, alt="Mean synthetic retrieval and boundary-failure metrics")
            st.dataframe(data, hide_index=True, alt="Per-query actual returned IDs, labels and measured synthetic metrics")
            st.download_button("Download evaluation CSV", data.to_csv(index=False).encode(), "memory_evaluation.csv", "text/csv")
        else:
            st.info("Use Run evaluation to compute the selected collection. Slider changes do not launch experiments.")
        st.info("Interview insight: empty gold sets have undefined recall/nDCG; evaluate abstention separately. Precision uses the actual number returned. No LLM response correctness is measured.")
    with st.expander("Inspect synthetic fixture metadata"):
        st.dataframe(cached_fixture(int(seed)).drop(columns=["embedding"], errors="ignore"), hide_index=True,
                     alt="Fictional memory records including ownership, scope, timestamps, provenance and status")


experiment_panel()
