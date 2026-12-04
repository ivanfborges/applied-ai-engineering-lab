"""Streamlit entry point for the local, offline Day 100 laboratory."""

from dataclasses import asdict
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_models import Config, Strategy, build_experiments, evaluate, reliability, summarize
from scenarios import SCENARIOS, run_scenario
from visualize import cost_surface, draw_execution, freshness_interactive, reliability_surface, static_plot, waterfall_interactive


st.set_page_config(page_title="Day 100 · Controlled agent laboratory", layout="wide")
st.title("Controlled agent laboratory")
st.caption("Day 100 · deterministic runtime + paired synthetic evaluation · author interpretation review required")
st.info("All records, outages, latency distributions and cost units are synthetic. Local span durations are measured separately. No LLM, remote service or human-support delivery is used.")


@st.cache_data(max_entries=2, show_spinner="Evaluating shared synthetic tasks…")
def compute(config, validation, fallback):
    lab = build_experiments(config)
    inputs = validation in ("Input only", "Input + output", "Input + output + age")
    outputs = validation in ("Output only", "Input + output", "Input + output + age")
    focused = Strategy("Selected policy", inputs, outputs, validation == "Input + output + age", fallback, True, config.budget)
    focused_rows = evaluate(lab["workload"], config, focused)
    return lab, summarize(focused_rows)


with st.sidebar:
    st.header("Experiment controls")
    st.caption("Submit to apply all parameters together. Ablations affect only the isolated read-only simulator.")
    with st.form("simulation_controls"):
        primary = st.slider("Primary availability when infrastructure is up", 0.0, 1.0, .82, .01)
        fallback_probability = st.slider("Fallback availability when infrastructure is up", 0.0, 1.0, .78, .01)
        correlation = st.slider("Shared dependency strength", 0.0, 1.0, .2, .05,
                                help="Latent outage probability = 0.4 × strength. This control is not a Pearson correlation coefficient.")
        invalid_result = st.slider("Invalid live-result probability", 0.0, 1.0, .12, .01)
        age = st.slider("Maximum cache age (seconds)", 0, 1200, 300, 10)
        budget = st.selectbox("Maximum tool-call budget", (0, 1, 2), index=2)
        fallback_enabled = st.checkbox("Enable fallback", value=True)
        validation = st.selectbox("Validation strategy", ("Input + output + age", "Input + output", "Input only", "Output only", "None"))
        with st.expander("Latency and synthetic unit costs"):
            live_ms = st.number_input("Mean live latency (simulated ms)", min_value=0.0, max_value=10000.0, value=120.0, step=10.0)
            cache_ms = st.number_input("Mean cache latency (simulated ms)", min_value=0.0, max_value=10000.0, value=40.0, step=10.0)
            policy_cost = st.number_input("Policy cost (units)", min_value=0.0, max_value=100.0, value=.2, step=.1)
            live_cost = st.number_input("Live-call cost (units)", min_value=0.0, max_value=100.0, value=1.0, step=.1)
            cache_cost = st.number_input("Cache-call cost (units)", min_value=0.0, max_value=100.0, value=.5, step=.1)
            validation_cost = st.number_input("Validation cost (units)", min_value=0.0, max_value=100.0, value=.08, step=.01)
            escalation_cost = st.number_input("Escalation cost (units)", min_value=0.0, max_value=100.0, value=2.0, step=.1)
        tasks = st.number_input("Monte Carlo tasks", min_value=100, max_value=200000, value=10000, step=100)
        seed = st.number_input("Random seed", min_value=0, max_value=1000000, value=100, step=1)
        submitted = st.form_submit_button("Run simulation", type="primary")

config = Config(tasks=tasks, seed=seed, primary_success=primary, fallback_success=fallback_probability,
                correlation=correlation, invalid_result=invalid_result, max_age=age, budget=budget,
                live_latency=live_ms, cache_latency=cache_ms, policy_cost=policy_cost, live_cost=live_cost,
                cache_cost=cache_cost, validation_cost=validation_cost, escalation_cost=escalation_cost)
if submitted or "simulation" not in st.session_state:
    lab, focused = compute(config, validation, fallback_enabled)
    st.session_state.simulation = (asdict(config), validation, fallback_enabled, lab, focused)
applied, applied_validation, applied_fallback, lab, focused = st.session_state.simulation
config = Config(**applied)
st.caption(f"Applied workload: {config.tasks:,} tasks · seed {config.seed} · {applied_validation} · fallback {'enabled' if applied_fallback else 'disabled'} · call budget {config.budget}")

with st.container(horizontal=True):
    st.metric("Correct tasks / all tasks", f"{focused['correct_rate']:.1%}", border=True)
    st.metric("Accepted responses / tasks", f"{focused['accepted_rate']:.1%}", border=True)
    st.metric("Safe escalation / tasks", f"{focused['escalation_rate']:.1%}", border=True)
    st.metric("Simulated cost / correct task", "Undefined" if focused["cost_per_success"] is None else f"{focused['cost_per_success']:.2f} units", border=True)

view = st.selectbox("Lab view", ("Agent architecture", "Scenario explorer", "Reliability analysis", "Validation and safety", "Latency and cost", "Observability"))
scenario_name = st.selectbox("Runtime scenario", [s.name for s in SCENARIOS], index=1)
scenario = next(s for s in SCENARIOS if s.name == scenario_name)
trace_key = (scenario.name, config.max_age, min(scenario.budget, config.budget))
if st.session_state.get("trace_key") != trace_key:
    st.session_state.trace = run_scenario(scenario, max_age=config.max_age, budget=trace_key[-1])
    st.session_state.trace_key = trace_key
trace = st.session_state.trace


def show_static(name):
    figure = static_plot(name, lab, trace)
    try:
        st.pyplot(figure, width="stretch")
    finally:
        plt.close(figure)


if view in ("Agent architecture", "Scenario explorer"):
    st.subheader("Recorded execution — replay does not invoke tools")
    step = st.slider("Execution event", 1, len(trace["events"]), len(trace["events"]), key=f"event_{trace_key}")
    figure = draw_execution(trace, step-1, fsm=view == "Scenario explorer")
    try:
        st.pyplot(figure, width="stretch")
    finally:
        plt.close(figure)
    st.write(f"**Terminal outcome:** {trace['status'].upper()} · **tool calls:** {trace['calls']} · **reason:** {trace['reason']}")
    st.caption("Runtime controls always remain enabled. Simulation validation/fallback switches affect the selected-policy metrics, not this runtime trace. The scenario's own budget may further restrict the global budget.")
    st.json({"proposal": trace["proposal"], "accepted_evidence": trace["data"]})
    st.dataframe(pd.DataFrame(trace["events"]), hide_index=True, alt="Ordered actual runtime events, including validation and failure categories")
elif view == "Reliability analysis":
    st.subheader("Analytical acceptance and empirical correctness answer different questions")
    st.write(f"Illustrative acceptance identity with current source parameters, all failures eligible and no other gates: **{float(reliability(config.primary_success, config.fallback_success)):.2%}**.")
    st.caption("This illustrative value excludes outages, invalid requests/results, hidden errors, age rules and budgets. The summary's analytical_correct column includes the full declared generator model. Wilson intervals describe per-strategy correctness on independent synthetic tasks.")
    st.dataframe(lab["summary"], hide_index=True, alt="Four paired strategies with confidence intervals, fallback rates and model expectations")
    show_static("reliability_heatmap")
    st.plotly_chart(reliability_surface(), alt="Analytical reliability surface over primary and conditional fallback acceptance probabilities")
    st.download_button("Download strategy summary", lab["summary"].to_csv(index=False), file_name="day100-summary.csv", mime="text/csv", on_click="ignore")
elif view == "Validation and safety":
    st.subheader("Ablations are confined to synthetic read-only evaluation")
    st.dataframe(lab["ablation"], hide_index=True, alt="Validation ablations and explicit rejection and acceptance rates")
    show_static("validation_ablation")
    st.plotly_chart(freshness_interactive(lab), alt="Freshness thresholds versus correctness, stale acceptance and escalation")
    st.caption("Inventory change probability is 1 − exp(−0.001 × age in seconds). Age >300s is a diagnostic reference label, not an oracle for wrong quantity. Latent hidden live errors can pass structural validation.")
elif view == "Latency and cost":
    st.subheader("Simulated latency distributions and unit costs")
    with st.container(horizontal=True):
        for key, label in (("mean_latency", "Mean"), ("p50_latency", "P50"), ("p95_latency", "P95"), ("p99_latency", "P99")):
            st.metric(f"{label} simulated latency", f"{focused[key]:.1f} ms", border=True)
    st.caption("Live/cache durations are lognormal draws (CV implied by log-scale σ=0.45); policy overhead is 1ms, each enabled validation adds 2ms. No sleep is used. Cost includes every attempted call and modeled escalation work.")
    show_static("latency_distribution")
    st.plotly_chart(cost_surface(lab), alt="Pareto trade-off between average synthetic cost, P95 modeled latency and correct completion")
    st.dataframe(lab["budgets"], hide_index=True, alt="Budget 0, 1 and 2 configurations with Pareto membership")
    st.dataframe(lab["latency_by_outcome"], hide_index=True, alt="Simulated latency mean and percentiles conditional on outcome")
else:
    st.subheader("Actual local monotonic spans")
    st.plotly_chart(waterfall_interactive(trace), alt="Actual measured local root and child spans with statuses and parent identifiers")
    st.dataframe(pd.DataFrame(trace["spans"]), hide_index=True, alt="Span identifiers, parent identifiers and local monotonic start and end times")
    st.json(trace["events"])
    st.download_button("Download runtime trace", json.dumps(trace, indent=2, default=lambda value: value.isoformat()), file_name="day100-trace.json", mime="application/json", on_click="ignore")

with st.expander("Which controls affect which results?"):
    st.markdown("Source availability, shared dependency and invalid-result controls regenerate the common workload. Cache age, validation, fallback and budget change selected-policy acceptance. Latency and cost controls change modeled resources. Task count and seed change sampling. The four A–D comparison rows retain their documented strategy definitions. Only maximum age and budget affect deterministic runtime scenarios; event replay never executes tools. Safe escalation is a terminal simulation label, not delivery to a person.")
