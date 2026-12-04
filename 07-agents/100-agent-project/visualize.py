"""Bounded scientific PNG/GIF and standalone Plotly exports for Day 100."""

from __future__ import annotations

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image
import plotly.graph_objects as go

from experiments import new_run, save_experiments
from lab_models import Config, build_experiments, reliability
from scenarios import SCENARIOS, run_scenario


COLORS = {"active": "#0072B2", "decision": "#7851A9", "success": "#16866B",
          "fallback": "#D58A00", "failure": "#CB4B4B", "inactive": "#DCE2E8"}
STRATEGY_COLORS = [COLORS["active"], COLORS["failure"], COLORS["decision"], COLORS["success"]]
STATIC = (
    "execution_trace_waterfall", "reliability_heatmap", "monte_carlo_evaluation",
    "outcome_distribution", "correlated_failures_analysis", "validation_ablation",
    "fallback_freshness_tradeoff", "latency_distribution", "latency_percentiles",
    "reliability_latency_tradeoff", "cost_reliability_tradeoff", "execution_budget_analysis",
)
ANIMATED = ("agent_architecture", "agent_state_machine", "reliability_surface_3d", "reliability_convergence")
INTERACTIVE = ("reliability_surface_3d", "fallback_freshness_tradeoff", "cost_latency_reliability_3d", "execution_trace_waterfall")
CATEGORIES = ("Correct primary", "Correct fallback", "Incorrect accepted", "Correct rejection", "Safe escalation", "Unresolved failure")
CATEGORY_COLORS = (COLORS["success"], COLORS["fallback"], COLORS["failure"], COLORS["decision"], "#6B879B", "#3D4650")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 16, "axes.titleweight": "bold",
                         "figure.facecolor": "#F7F9FC", "axes.facecolor": "white",
                         "savefig.facecolor": "#F7F9FC", "axes.grid": True,
                         "grid.alpha": .18})


def finish_figure(fig, title, subtitle):
    fig.suptitle(title, fontsize=18, weight="bold", x=.07, ha="left")
    fig.text(.07, .91, subtitle, fontsize=10, color="#46576A")
    fig.text(.07, .025, "DAY 100  /  SYNTHETIC EDUCATIONAL LAB  /  Author interpretation review required", fontsize=8, color="#46576A")
    fig.tight_layout(rect=(.03, .06, .98, .88))
    return fig


def waterfall(trace):
    fig, ax = plt.subplots(figsize=(12, 7))
    spans = sorted(trace["spans"], key=lambda span: (span["parent_span_id"] is not None, span["start_seconds"]))
    for i, span in enumerate(spans):
        start = span["start_seconds"]*1000
        duration = (span["end_seconds"]-span["start_seconds"])*1000
        color = COLORS["failure"] if span["status"] in ("failed", "rejected") else COLORS["fallback"] if "fallback" in span["operation"] or span["status"] == "degraded" else COLORS["success"]
        ax.barh(i, duration, left=start, color=color, height=.65)
        ax.text(start + duration, i, f"  {duration:.3f} ms", va="center", fontsize=8)
    ax.set_yticks(range(len(spans)), [span["operation"].replace("_", " ") for span in spans])
    ax.invert_yaxis()
    ax.set_xlabel("Locally measured monotonic elapsed time (ms); no injected sleeps")
    ax.margins(x=.25)
    return finish_figure(fig, "What happened inside this request?", f"{trace['scenario']} · {trace['status'].upper()} · root/child spans from the real Python controller")


def static_plot(name, lab, trace):
    style()
    if name == "execution_trace_waterfall":
        return waterfall(trace)
    summary = lab["summary"]
    labels = [name.split(" · ")[0] for name in summary.strategy]
    fig, ax = plt.subplots(figsize=(12, 7))
    subtitle = f"Paired synthetic workload · n={lab['config']['tasks']:,} · seed={lab['config']['seed']} · modeled latency and unit costs"
    if name == "reliability_heatmap":
        fig.clear()
        axes = fig.subplots(1, 2)
        p, q = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
        result = reliability(p, q)
        for axis, values, title in zip(axes, (result, result-p), ("Overall acceptance R", "Absolute gain R − p")):
            plot = axis.pcolormesh(p, q, values, vmin=0, vmax=1, cmap="viridis", shading="auto")
            axis.set(xlabel="Primary acceptance probability p", ylabel="Fallback acceptance q | primary failure", title=title)
            fig.colorbar(plot, ax=axis, shrink=.8)
        contours = axes[0].contour(p, q, result, levels=[.8, .9, .95, .99], colors="white", linewidths=.8)
        axes[0].clabel(contours, fmt="%.2f", fontsize=8)
        axes[0].plot(.8, .7, "o", color="#E69F00", markeredgecolor="black")
        axes[0].annotate("p=.8, q=.7\nR=.94", (.8, .7), xytext=(.4, .4), arrowprops={"arrowstyle": "->"})
        return finish_figure(fig, "Fallback has less absolute room when the primary is strong", "Analytical identity R = p + (1 − p)q · every primary failure eligible · q is conditional, not independent")
    if name == "monte_carlo_evaluation":
        x = np.arange(4)
        ax.bar(x-.18, summary.accepted_rate, .34, label="Response accepted", color="#A9BBCB")
        ax.bar(x+.18, summary.correct_rate, .34, label="Correct against independent truth", color=STRATEGY_COLORS)
        ax.errorbar(x+.18, summary.correct_rate, yerr=[summary.correct_rate-summary.correct_low, summary.correct_high-summary.correct_rate], fmt="none", ecolor="black", capsize=4)
        ax.plot(x+.18, summary.analytical_correct, "_", color="black", markersize=16, label="Model expectation")
        ax.set(xticks=x, xticklabels=labels, ylabel="Fraction of all attempted tasks", ylim=(0, 1.05))
        title = "An answer can complete without being correct"
    elif name == "outcome_distribution":
        counts = lab["outcomes"].reindex(columns=CATEGORIES, fill_value=0)
        bottom = np.zeros(4)
        for category, color in zip(CATEGORIES, CATEGORY_COLORS):
            values = counts[category].to_numpy()/lab["config"]["tasks"]
            ax.bar(labels, values, bottom=bottom, label=category, color=color)
            bottom += values
        ax.set(ylabel="Fraction of all attempted tasks", ylim=(0, 1.02))
        title = "Safe rejection is separate from task completion"
    elif name == "correlated_failures_analysis":
        table = lab["correlation"]
        x = np.arange(4)
        ax.plot(x, table.naive_marginal, "o--", color=COLORS["failure"], label="Naive marginal substitution")
        ax.plot(x, table.analytical, "-", color=COLORS["active"], label="Latent-outage analytical result")
        ax.scatter(x, table.empirical, color=COLORS["success"], s=70, label="Empirical accepted result")
        ax.plot(x, table.conditional_fallback, "s:", color=COLORS["fallback"], label="Empirical fallback | primary failure")
        ax.set(xticks=x, xticklabels=["Independent", "Moderate", "Strong", "Shared outage"], ylabel="Probability", ylim=(0, 1))
        title = "Shared infrastructure erodes the benefit of redundancy"
        subtitle = "Binary availability subexperiment · p=.8, q=.7 when infrastructure is up · outage probabilities 0, .08, .28, .40"
    elif name == "validation_ablation":
        table = lab["ablation"]
        x = np.arange(len(table))
        for offset, column, label, color in (
            (-.27, "accepted_rate", "Response accepted / tasks", "#A9BBCB"),
            (-.09, "correct_rate", "Correct / tasks", COLORS["success"]),
            (.09, "incorrect_accepted_rate", "Incorrect accepted / tasks", COLORS["failure"]),
            (.27, "escalation_rate", "Escalated / tasks", COLORS["fallback"]),
        ):
            ax.bar(x+offset, table[column], .18, label=label, color=color)
        ax.set(xticks=x, xticklabels=["None", "Input", "Output", "Input + output", "+ age"], ylabel="Fraction of all attempted tasks", ylim=(0, 1.08))
        title = "Validation changes apparent completion and error acceptance"
    elif name == "fallback_freshness_tradeoff":
        table = lab["freshness"]
        for column, label, color in (
            ("cache_age_eligible", "Age-eligible cache snapshots / tasks", "#6B879B"),
            ("correct_rate", "Correct tasks / tasks", COLORS["success"]),
            ("fallback_recovery", "Correct fallback / fallback calls", COLORS["active"]),
            ("stale_acceptance_rate", "Accepted cache older than 300 s / tasks", COLORS["failure"]),
            ("escalation_rate", "Escalated / tasks", COLORS["fallback"]),
        ):
            ax.plot(table.max_age, table[column], "o-", label=label, color=color)
        ax.set(xlabel="Inclusive maximum cache age (seconds)", ylabel="Rate (denominators in legend)", ylim=(0, 1))
        title = "Older snapshots can be correct — or silently obsolete"
    elif name == "latency_distribution":
        for strategy, color in zip(summary.strategy, STRATEGY_COLORS):
            values = np.sort(lab["rows"].loc[lab["rows"].strategy == strategy, "simulated_latency_ms"])
            ax.plot(values, np.arange(1, len(values)+1)/len(values), label=strategy, color=color)
        ax.set(xlabel="Simulated latency (ms)", ylabel="Empirical cumulative probability", ylim=(0, 1))
        title = "Sequential recovery changes the latency distribution"
    elif name == "latency_percentiles":
        x = np.arange(4)
        for i, (column, label) in enumerate((("mean_latency", "Mean"), ("p50_latency", "P50"), ("p95_latency", "P95"), ("p99_latency", "P99"))):
            ax.bar(x+(i-1.5)*.18, summary[column], .18, label=label, color=STRATEGY_COLORS[i])
        ax.plot(x-.27, summary.analytical_mean_latency, "_", color="black", markersize=14, label="Analytical mean, full model")
        ax.set(xticks=x, xticklabels=labels, ylabel="Simulated latency (ms)")
        title = "Mean latency does not describe the slow tail"
    elif name in ("reliability_latency_tradeoff", "cost_reliability_tradeoff"):
        table = lab["budgets"]
        column = "p95_latency" if name.startswith("reliability") else "cost_per_task"
        for family, color in zip(table.family.unique(), (COLORS["decision"], COLORS["success"])):
            subset = table[table.family == family]
            ax.plot(subset[column], subset.correct_rate, "o-", color=color, label=family)
            for _, row in subset.iterrows():
                ax.annotate(f"  budget {row.budget}", (row[column], row.correct_rate), fontsize=9)
        ax.set(xlabel="P95 simulated latency (ms)" if column == "p95_latency" else "Average simulated cost (units/task)", ylabel="Correct tasks / all tasks", ylim=(0, 1))
        title = "Execution budgets express a trade-off, not a universal optimum"
    elif name == "execution_budget_analysis":
        table = lab["budgets"]
        table = table[table.family == "Safe + age"]
        for column, label, color in (("correct_rate", "Correct completion", COLORS["success"]), ("escalation_rate", "Safe escalation", COLORS["fallback"]), ("budget_exhaustion_rate", "Budget exhausted", COLORS["failure"])):
            ax.plot(table.budget, table[column], "o-", label=label, color=color)
        ax.set(xlabel="Maximum read calls (no retry independence assumed)", ylabel="Fraction of all tasks", xticks=[0, 1, 2], ylim=(0, 1))
        title = "A hard budget bounds execution, including failed calls"
    else:
        plt.close(fig)
        raise ValueError(f"unknown static plot: {name}")
    ax.legend(fontsize=9, loc="best")
    return finish_figure(fig, title, subtitle)


def reliability_surface():
    p, q = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 41))
    fig = go.Figure(go.Surface(x=p, y=q, z=reliability(p, q), colorscale="Viridis", cmin=0, cmax=1,
                              contours={"z": {"show": True, "project_z": True}},
                              hovertemplate="Primary p=%{x:.2f}<br>Conditional fallback q=%{y:.2f}<br>R=%{z:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[.8], y=[.7], z=[.94], mode="markers+text", text=["R=.94"], marker={"color": "#E69F00", "size": 7}, name="Illustrative .8/.7"))
    fig.update_layout(title="Analytical reliability · all failures eligible · q is conditional", scene={"xaxis_title": "Primary acceptance p", "yaxis_title": "Fallback acceptance q | failure", "zaxis_title": "Overall acceptance R", "zaxis": {"range": [0, 1]}})
    return fig


def freshness_interactive(lab):
    table = lab["freshness"]
    fig = go.Figure()
    for column, label in (("correct_rate", "Correct / tasks"), ("stale_acceptance_rate", "Accepted age >300s / tasks"), ("escalation_rate", "Escalated / tasks"), ("fallback_recovery", "Correct fallback / fallback calls")):
        fig.add_trace(go.Scatter(x=table.max_age, y=table[column], mode="lines+markers", name=label))
    for index, row in table.iterrows():
        fig.add_trace(go.Scatter(x=[row.max_age, row.max_age], y=[0, 1], mode="lines", line={"color": "#D58A00", "dash": "dot"}, visible=index == 3, showlegend=False, name=f"Threshold {row.max_age}s"))
    steps = []
    for index, row in table.iterrows():
        steps.append({"label": str(int(row.max_age)), "method": "update", "args": [{"visible": [True]*4 + [i == index for i in range(len(table))]}, {"title.text": f"Synthetic freshness policy · selected limit {int(row.max_age)} s"}]})
    fig.update_layout(title="Synthetic freshness policy · selected limit 300 s", xaxis_title="Maximum age (seconds)", yaxis={"title": "Rate — denominators in legend", "range": [0, 1]}, sliders=[{"active": 3, "currentvalue": {"prefix": "Maximum age (s): "}, "steps": steps}])
    return fig


def cost_surface(lab):
    table = lab["budgets"]
    fig = go.Figure()
    for family, color in zip(table.family.unique(), (COLORS["decision"], COLORS["success"])):
        data = table[table.family == family]
        fig.add_trace(go.Scatter3d(x=data.cost_per_task, y=data.p95_latency, z=data.correct_rate, mode="markers+text", text=[f"B{r.budget}{' · Pareto' if r.pareto else ''}" for r in data.itertuples()], marker={"size": 8, "color": color}, name=family,
                                  customdata=data[["budget", "pareto"]].to_numpy(), hovertemplate="Cost=%{x:.3f} units/task<br>P95=%{y:.1f} ms<br>Correct=%{z:.3f}<br>Budget=%{customdata[0]}<br>Pareto=%{customdata[1]}<extra>%{fullData.name}</extra>"))
    fig.update_layout(title="Synthetic cost / latency / correctness · minimize x,y; maximize z", scene={"xaxis_title": "Average cost (units/task)", "yaxis_title": "P95 simulated latency (ms)", "zaxis_title": "Correct tasks / all tasks"})
    return fig


def waterfall_interactive(trace):
    fig = go.Figure()
    for span in trace["spans"]:
        fig.add_trace(go.Bar(y=[span["operation"]], x=[(span["end_seconds"]-span["start_seconds"])*1000], base=[span["start_seconds"]*1000], orientation="h", name=span["status"], showlegend=False,
                             marker_color=COLORS["failure"] if span["status"] in ("failed", "rejected") else COLORS["fallback"] if "fallback" in span["operation"] or span["status"] == "degraded" else COLORS["success"],
                             customdata=[[span["span_id"], span["parent_span_id"], span["status"]]], hovertemplate="Duration=%{x:.4f} ms<br>Span=%{customdata[0]}<br>Parent=%{customdata[1]}<br>Status=%{customdata[2]}<extra></extra>"))
    fig.update_layout(title=f"Local monotonic spans · {trace['scenario']} · no injected delays", barmode="overlay", xaxis_title="Elapsed ms (locally measured)", yaxis={"autorange": "reversed"})
    return fig


ARCH_POS = {"User request": (0, 2), "Policy": (1.7, 2), "Proposal": (3.4, 2),
            "Validation": (5.1, 2), "Executor": (6.8, 2), "Result gate": (8.5, 2), "Final response": (10.2, 2),
            "Rejected": (5.1, .5), "Fallback": (6.8, .5), "Fallback gate": (8.5, .5),
            "Escalated": (10.2, .5), "Budget exhausted": (6.8, -1)}
ARCH_EDGES = [("User request", "Policy"), ("Policy", "Proposal"), ("Proposal", "Validation"),
              ("Validation", "Executor"), ("Executor", "Result gate"), ("Result gate", "Final response"),
              ("Validation", "Rejected"), ("Executor", "Fallback"), ("Result gate", "Fallback"),
              ("Fallback", "Fallback gate"), ("Fallback gate", "Final response"),
              ("Fallback gate", "Escalated"), ("Executor", "Budget exhausted"), ("Fallback", "Budget exhausted")]
STATE_POS = {"START": (0, 2), "PROPOSING_ACTION": (2, 2), "VALIDATING_ACTION": (4, 2),
             "EXECUTING_PRIMARY": (6, 2), "VALIDATING_RESULT": (8, 2), "SUCCESS": (10, 2),
             "REJECTED": (4, .3), "EXECUTING_FALLBACK": (6, .3), "VALIDATING_FALLBACK": (8, .3),
             "DEGRADED": (10, .3), "ESCALATED": (10, -1.3), "BUDGET_EXHAUSTED": (6, -1.3)}


def architecture_node(event):
    if event["event"] == "proposal_created":
        return "Proposal"
    return {"START": "User request", "PROPOSING_ACTION": "Policy", "VALIDATING_ACTION": "Validation",
            "EXECUTING_PRIMARY": "Executor", "VALIDATING_RESULT": "Result gate",
            "EXECUTING_FALLBACK": "Fallback", "VALIDATING_FALLBACK": "Fallback gate",
            "SUCCESS": "Final response", "DEGRADED": "Final response", "REJECTED": "Rejected",
            "ESCALATED": "Escalated", "BUDGET_EXHAUSTED": "Budget exhausted"}[event["state"]]


def draw_execution(trace, index, *, fsm=False):
    style()
    event = trace["events"][index]
    history = trace["events"][:index+1]
    positions = STATE_POS if fsm else ARCH_POS
    path = [item["state"] if fsm else architecture_node(item) for item in history]
    transitions = list(dict.fromkeys((a, b) for a, b in zip(path, path[1:]) if a != b))
    edges = list(zip(list(STATE_POS)[:6], list(STATE_POS)[1:6])) if fsm else ARCH_EDGES
    if fsm:
        edges += [("VALIDATING_ACTION", "REJECTED"), ("EXECUTING_PRIMARY", "EXECUTING_FALLBACK"),
                  ("VALIDATING_RESULT", "EXECUTING_FALLBACK"), ("EXECUTING_FALLBACK", "VALIDATING_FALLBACK"),
                  ("VALIDATING_FALLBACK", "DEGRADED"), ("VALIDATING_FALLBACK", "ESCALATED"),
                  ("EXECUTING_PRIMARY", "BUDGET_EXHAUSTED")]
    graph = nx.DiGraph()
    graph.add_nodes_from(positions)
    graph.add_edges_from(edges + transitions)
    fig, ax = plt.subplots(figsize=(12, 7))
    active = path[-1]
    terminal_color = {"SUCCESS": "success", "DEGRADED": "fallback", "REJECTED": "failure", "ESCALATED": "failure", "BUDGET_EXHAUSTED": "failure", "EXECUTING_FALLBACK": "fallback", "VALIDATING_FALLBACK": "decision", "VALIDATING_ACTION": "decision", "VALIDATING_RESULT": "decision", "PROPOSING_ACTION": "decision"}.get(event["state"], "active")
    colors = [COLORS[terminal_color] if node == active else "#E9E1F0" if ("VALIDAT" in node or node in ("Policy", "Proposal", "Validation", "Result gate", "Fallback gate")) else COLORS["inactive"] for node in graph]
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#B8C4D0", arrowsize=12, node_size=2200, connectionstyle="arc3,rad=0.06")
    if transitions:
        nx.draw_networkx_edges(graph, positions, ax=ax, edgelist=transitions[-1:], edge_color=COLORS["active"], width=3, arrowsize=18, node_size=2200, connectionstyle="arc3,rad=0.06")
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_color=colors, node_size=2200, node_shape="s", edgecolors="white")
    display_labels = {node: node.replace("_", "\n").replace(" ", "\n") for node in graph}
    nx.draw_networkx_labels(graph, positions, ax=ax, labels=display_labels, font_size=8, font_weight="bold")
    ax.set(xlim=(-1, 11.3), ylim=(-2, 3))
    ax.axis("off")
    fig.text(.07, .17, f"Step {index+1}/{len(trace['events'])} · {event['event']} · tool={event['tool'] or '—'} · calls={event['attempt']} · remaining={event['budget_remaining']}", fontsize=10)
    fig.text(.07, .12, f"State: {event['state']} | validation/failure: {event['reason'] or 'no rejection recorded'} | terminal: {event['status'] or 'pending'}", fontsize=10)
    return finish_figure(fig, "Finite-state execution" if fsm else "A request moving through application controls", f"{trace['scenario']} · actual recorded events · terminal states have no outgoing tool calls")


def animation_frame(name, lab, traces, progress):
    if name in ("agent_architecture", "agent_state_machine"):
        frames = [(trace, i) for trace in traces for i in range(len(trace["events"]))]
        trace, index = frames[min(int(progress*len(frames)), len(frames)-1)]
        return draw_execution(trace, index, fsm=name == "agent_state_machine")
    if name == "reliability_surface_3d":
        fig = plt.figure(figsize=(12, 7))
        ax = fig.add_subplot(111, projection="3d")
        p, q = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 31))
        ax.plot_surface(p, q, reliability(p, q), cmap="viridis", vmin=0, vmax=1, alpha=.9)
        ax.scatter(.8, .7, .94, color="#E69F00", s=60)
        ax.set(xlabel="Primary p", ylabel="Conditional fallback q", zlabel="Overall R", zlim=(0, 1))
        ax.view_init(elev=27, azim=30+progress*300)
        return finish_figure(fig, "The marginal gain of fallback is (1 − p)q", "Analytical surface · all primary failures eligible · marker: p=.8, q=.7, R=.94")
    fig, ax = plt.subplots(figsize=(12, 7))
    strategies = lab["summary"].strategy
    n = lab["config"]["tasks"]
    stop = max(10, min(n, int(10+(n-10)*progress)))
    sample_points = np.unique(np.linspace(1, stop, min(160, stop)).astype(int))
    for index, strategy in enumerate(strategies):
        values = lab["rows"].loc[lab["rows"].strategy == strategy, "correct"].to_numpy()
        mean = values.cumsum()[sample_points-1]/sample_points
        ax.plot(sample_points, mean, color=STRATEGY_COLORS[index], label=strategy)
        ax.axhline(lab["summary"].iloc[index].analytical_correct, color=STRATEGY_COLORS[index], linestyle="--", alpha=.6)
    ax.set(xlabel="Attempted synthetic tasks", ylabel="Correct tasks / attempted tasks", xlim=(1, n), ylim=(0, 1))
    ax.legend(fontsize=9)
    return finish_figure(fig, "Empirical correctness approaches its matching model expectation", f"n shown={stop:,}/{n:,} · shared random workload · dashed lines: exact generator expectations, not p+(1−p)q blindly applied")


def export_gif(path, name, lab, traces, frames=64, dpi=90):
    if type(frames) is not int or not 2 <= frames <= 160:
        raise ValueError("frames must be 2..160")
    images = []
    try:
        for index in range(frames):
            fig = animation_frame(name, lab, traces, index/(frames-1))
            try:
                buffer = BytesIO()
                fig.savefig(buffer, format="png", dpi=dpi)
                buffer.seek(0)
                with Image.open(buffer) as raster:
                    images.append(raster.convert("RGB").quantize(colors=160))
            finally:
                plt.close(fig)
        images[0].save(path, save_all=True, append_images=images[1:], duration=400, loop=0, optimize=False)
    finally:
        for frame in images:
            frame.close()


def export_html(path, figure):
    has_slider = bool(figure.layout.sliders)
    figure.update_layout(template="plotly_white", margin={"l": 70, "r": 40, "t": 90, "b": 190 if has_slider else 100}, height=820 if has_slider else 720,
                         annotations=[{"text": "Synthetic educational lab · author interpretation review required", "xref": "paper", "yref": "paper", "x": 0, "y": -.32 if has_slider else -.14, "showarrow": False}])
    figure.write_html(path, include_plotlyjs=True, full_html=True,
                      config={"responsive": True, "displaylogo": False, "scrollZoom": True})


def generate(output, config=Config(), *, selected=None, scenario=None, gifs=True, frames=64, dpi=140):
    if selected is not None and selected not in set(STATIC + ANIMATED + INTERACTIVE):
        raise ValueError("unknown visualization")
    if not 50 <= dpi <= 200:
        raise ValueError("dpi must be 50..200")
    lab = build_experiments(config)
    path = new_run(output)
    traces = save_experiments(lab, path, scenario=scenario)
    trace = next((item for item in traces if item["scenario"] == "Timeout recovery"), traces[0])
    animation_traces = [item for item in traces if item["scenario"] in ("Primary success", "Timeout recovery", "Invalid live and stale cache", "Mismatched argument")]
    if not animation_traces:
        animation_traces = traces
    for name in STATIC:
        if selected is None or name == selected:
            fig = static_plot(name, lab, trace)
            try:
                fig.savefig(path / f"{name}.png", dpi=dpi)
            finally:
                plt.close(fig)
    builders = {"reliability_surface_3d": reliability_surface,
                "fallback_freshness_tradeoff": lambda: freshness_interactive(lab),
                "cost_latency_reliability_3d": lambda: cost_surface(lab),
                "execution_trace_waterfall": lambda: waterfall_interactive(trace)}
    for name, builder in builders.items():
        if selected is None or name == selected:
            export_html(path / f"{name}.html", builder())
    if gifs:
        for name in ANIMATED:
            if selected is None or name == selected:
                export_gif(path / f"{name}.gif", name, lab, animation_traces, frames, min(dpi, 90))
    artifacts = [{"path": file.name, "bytes": file.stat().st_size,
                  "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
                 for file in sorted(path.iterdir()) if file.suffix in (".png", ".gif", ".html")]
    (path / "manifest.json").write_text(json.dumps({"config": lab["config"], "frames": frames, "dpi": dpi, "artifacts": artifacts}, indent=2)+"\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--visual", choices=sorted(set(STATIC + ANIMATED + INTERACTIVE)))
    parser.add_argument("--scenario", choices=[s.name for s in SCENARIOS])
    parser.add_argument("--gifs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--quick", action="store_true", help="1000 tasks, 12 GIF frames, 90 dpi")
    args = parser.parse_args()
    config = Config(tasks=1000 if args.quick else args.tasks, seed=args.seed)
    result = generate(args.output, config, selected=args.visual, scenario=args.scenario, gifs=args.gifs,
                      frames=12 if args.quick else args.frames, dpi=90 if args.quick else 140)
    print(f"Generated visual lab: {result}")


if __name__ == "__main__":
    main()
