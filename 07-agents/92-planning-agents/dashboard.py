"""Local event-boundary controller for the shared synthetic planning engine."""

from dataclasses import asdict
from collections import Counter
import json
from pathlib import Path
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulation import (COLORS, STRATEGIES, Config, Simulator, Status, critical_path,
                        generated_plan, stable_hash)
from visual_experiments import reliability, summarize
from visualizations import graph_positions


st.set_page_config(page_title="Planning agents · Day 92", layout="wide")
st.title("Planning agents: execution under constraints")
st.caption("Synthetic tools, event-driven time and assumed cost units. No LLM or external API. Interpretation review required.")

with st.sidebar:
    st.header("Plan configuration")
    count = st.slider("Number of tasks", 2, 16, 7)
    structure = st.selectbox("Dependency graph", ("diamond", "chain", "fanout"))
    duration = st.slider("Duration per task [time units]", 0.5, 8.0, 2.0, 0.5)
    failure = st.slider("Transient failure probability", 0.0, 0.9, 0.1, 0.05)
    permanent = st.slider("Permanent task failure probability", 0.0, 0.5, 0.0, 0.05)
    workers = st.slider("Workers", 1, 6, 2)
    retries = st.slider("Maximum retries", 0, 4, 1)
    replans = st.slider("Maximum replans", 0, 3, 1)
    cost_budget = st.number_input("Cost budget [units]", min_value=0.0, value=100.0)
    max_time = st.number_input("Maximum duration [time units]", min_value=0.0, value=100.0)
    checkpoint_every = st.slider("Checkpoint every N completions", 1, 8, 1)
    interruption = st.slider("Interrupt after N tool invocations (0 disables)", 0, 30, 0)
    strategy = st.selectbox("Planning strategy", STRATEGIES, index=1)
    seed = st.number_input("Random seed", min_value=0, max_value=1000000, value=92, step=1)
    retry_policy = st.selectbox("Retry timing", ("fixed", "exponential", "jitter", "none"))

settings = dict(count=count, structure=structure, duration=duration, failure=failure,
                permanent=permanent, retries=retries)
configuration = Config(workers=workers, strategy=strategy, retry_policy=retry_policy,
    max_replans=replans, cost_budget=cost_budget, max_time=max_time, seed=int(seed),
    checkpoint_every=checkpoint_every)
key = stable_hash({"tasks": settings, "config": asdict(configuration)})


def new_simulation():
    st.session_state.sim = Simulator(generated_plan(**settings), configuration)
    st.session_state.applied = key
    st.session_state.active_settings = settings.copy()
    st.session_state.last_saved_count = 0
    st.session_state.pop("comparison", None)


if "sim" not in st.session_state:
    new_simulation()
if "checkpoint_path" not in st.session_state:
    st.session_state.checkpoint_path = str(Path(__file__).parent / "outputs" / "dashboard" /
                                         uuid.uuid4().hex / "checkpoint.sqlite")
checkpoint = Path(st.session_state.checkpoint_path)
if st.session_state.applied != key:
    st.info("Settings changed. Run or Reset applies them to a new job; event stepping keeps the current job configuration.")

with st.container(horizontal=True):
    run = st.button("Run simulation", type="primary")
    advance = st.button("Advance one execution event")
    reset = st.button("Reset")
    interrupt = st.button("Interrupt")
    resume = st.button("Resume checkpoint", disabled=not checkpoint.exists())
    compare = st.button("Compare strategies")

if reset:
    new_simulation()
    if checkpoint.exists():
        checkpoint.unlink()
if run:
    if st.session_state.applied != key:
        new_simulation()
    st.session_state.sim.run(interrupt_after=interruption or None, checkpoint=checkpoint)
if advance:
    current = st.session_state.sim
    if current.status == "active":
        current.step()
        if current.completed_count-st.session_state.last_saved_count >= current.config.checkpoint_every:
            current.save(checkpoint)
            st.session_state.last_saved_count = current.completed_count
if interrupt:
    current = st.session_state.sim
    if current.status == "active":
        current.save(checkpoint)
        current.status = "interrupted"
        current.emit("interruption", detail={"source": "dashboard control"})
if resume and checkpoint.exists():
    st.session_state.sim = Simulator.restore(checkpoint)
    st.session_state.sim.run(checkpoint=checkpoint)

sim = st.session_state.sim
with st.container(horizontal=True, vertical_alignment="bottom"):
    target = st.selectbox("Failure target", list(sim.tasks), key="failure_target")
    permanent_injection = st.checkbox("Permanent injected failure")
    if st.button("Inject a failure"):
        sim.inject_failure(target, permanent=permanent_injection)

st.caption("Advance processes one scheduler event boundary; simultaneous completions can emit several records. Controls act on this live state. Injecting a failure into a completed task invalidates its dependent outputs.")
metrics = sim.metrics()
with st.container(horizontal=True):
    for label, value in (("Status", sim.status), ("Simulated time", f"{sim.time:.2f}"),
                         ("Cost units", f"{sim.cost:.2f}"), ("Goal accepted", str(bool(sim.goal_valid())))):
        st.metric(label, value, border=True)

bound, path = critical_path(sim.tasks)
st.write(f"Critical-path reference: **{bound:g} time units** ({' → '.join(path)}). After replanning this is the current graph's remaining-plan structure, not a lower bound on the already consumed total runtime.")
st.dataframe(pd.DataFrame([{"completed": metrics["succeeded"], "failed": metrics["failed"],
    "retries": metrics["retries"], "replans": sim.replans, "reused": sim.reused,
    "tool invocations": sim.calls, "model invocations": sim.model_calls,
    "plan version": sim.plan_version}]), hide_index=True,
    alt="Current job task and execution counters")

positions = graph_positions(sim.tasks)
layer_size = max(Counter(position[0] for position in positions.values()).values())
graph = go.Figure()
for name, task in sim.tasks.items():
    for dep in task.dependencies:
        graph.add_trace(go.Scatter(x=[positions[dep][0], positions[name][0]],
            y=[positions[dep][1], positions[name][1]], mode="lines", line=dict(color="#8194a8", width=2),
            hoverinfo="skip", showlegend=False))
for name, task in sim.tasks.items():
    graph.add_trace(go.Scatter(x=[positions[name][0]], y=[positions[name][1]], mode="markers+text",
        text=[f"{name}<br>{task.status}"], textposition="top center", name=name,
        marker=dict(size=26, color=COLORS[task.status]),
        hovertemplate=f"{name}<br>attempts={task.attempts}<br>valid={task.output_valid}<extra></extra>"))
graph.update_layout(title="Current dependency graph (labels show state)", showlegend=False,
    xaxis=dict(visible=False, range=[min(p[0] for p in positions.values())-1,
                                    max(p[0] for p in positions.values())+1]),
    yaxis=dict(visible=False, range=[min(p[1] for p in positions.values())-1.8,
                                    max(p[1] for p in positions.values())+1.8]),
    height=max(430, 180+70*layer_size))
st.plotly_chart(graph, width="stretch", alt="Current task dependency graph with labeled execution statuses")

timeline = go.Figure()
for attempt in sim.attempt_log:
    outcome = attempt["outcome"]
    color = COLORS["running"] if outcome == "running" else COLORS["succeeded"] if outcome == "succeeded" else COLORS["failed"]
    timeline.add_trace(go.Bar(y=[attempt["task"]], x=[attempt["end"]-attempt["start"]],
        base=[attempt["start"]], orientation="h", marker_color=color, showlegend=False,
        text=[f"#{attempt['attempt']} {outcome}"], name=attempt["task"]))
timeline.update_layout(title="Attempt timeline (running bars include scheduled future duration)",
    barmode="overlay", xaxis_title="Simulated time [units]", yaxis_title="Task", height=350)
st.plotly_chart(timeline, width="stretch", alt="Attempt start and end times with failed and successful outcomes")

active = st.session_state.active_settings
st.caption(f"Analytical reference only: if {active['count']} tasks each independently succeed with p={1-active['failure']:.2f} and {active['retries']+1} total attempts, P(all)={float(reliability(1-active['failure'],active['count'],active['retries']+1)):.3f}. This reference excludes permanent failures, resource caps, recovery and this job's observations.")

if compare:
    st.session_state.comparison = [summarize(Simulator(generated_plan(**settings),
        Config(**{**asdict(configuration), "strategy": name})).run(), name)
        for name in ("react", "plan_execute", "rewoo", "compiler")]
if "comparison" in st.session_state:
    st.subheader("Paired deterministic strategy comparison")
    st.dataframe(pd.DataFrame(st.session_state.comparison), hide_index=True,
                 alt="Four strategy results under the same selected seed and task configuration")
    st.caption("Educational approximations. Model calls use assumed time/cost; these are not provider benchmarks.")

st.subheader("Execution event log")
st.dataframe(pd.DataFrame([{"sequence": e.sequence, "time": e.time, "event": e.kind,
    "task": e.task_id or "controller", "plan version": e.plan_version,
    "detail": str(e.detail)} for e in sim.events]), hide_index=True,
    alt="Chronological execution event ledger")
st.download_button("Download current simulation JSON", data=json.dumps(sim.snapshot(), indent=2),
                   file_name="day92-simulation.json", mime="application/json")
