"""Generate the twelve-group offline enterprise agent learning laboratory."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import platform
import sqlite3
import textwrap
from typing import Any
import webbrowser

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import networkx as nx
import numpy as np
import pandas as pd
import PIL
import plotly
from plotly.offline import get_plotlyjs
import sklearn

from lab_analysis import (
    architecture_analysis, coverage_analysis, coverage_metrics, latency_analysis,
    population, queue_analysis, reliability_analysis, retrieval_analysis, risk_threshold,
    routing_analysis,
)
from lab_simulation import COMPONENTS, EDGES, POSITIONS, STATES, demonstration_traces, validate_trace


BASE = Path(__file__).resolve().parent
COLORS = {"blue": "#3869b1", "purple": "#7954ad", "teal": "#008c91", "green": "#23845b",
          "amber": "#c48616", "red": "#c2444b", "gray": "#c1c8d1", "ink": "#23344b"}
GROUPS = {
    "architecture": (1, "Architecture follows the request", "Actual instrumented SQLite paths; virtual sequential time"),
    "routing": (2, "Routing errors have different consequences", "30 authored labels; rule predictions, no learned model or LLM"),
    "retrieval": (3, "Evidence acceptance is not correctness", "Five synthetic documents, eight labeled queries, cosine is not probability"),
    "transactions": (4, "Committed state can differ from known state", "Conditional local updates and atomic receipts; no remote exactly-once guarantee"),
    "risk": (5, "Impact changes the automation boundary", "Hypothetical calibrated probability and costs; hard constraints override the comparison"),
    "reliability": (6, "Dependence changes the reliability model", "Independent components versus specified shared outages; seeded Monte Carlo"),
    "latency": (7, "Dependencies determine the critical path", "Paired lognormal virtual durations; only independent read-only work overlaps"),
    "coverage": (8, "Confidence quality changes selective risk", "Beta(5,2) truth, Bernoulli labels; calibrated and inflated estimates"),
    "queue": (9, "Escalation creates unfinished work", "Finite-horizon FCFS queue; synthetic service, no real operators"),
    "tradeoffs": (10, "Architecture is a constrained choice", "Paired synthetic task families; assumed abilities, prices and first-response latencies"),
    "dashboard": (11, "Observe execution and evaluate outcomes separately", "Instrumented scenario events; denominators follow selected traces"),
    "end-to-end": (12, "Inspect the complete execution", "Synchronized event replay; database snapshots are actual local SQLite state"),
}
OUTPUTS = {
    "architecture": [("static", "01_enterprise_architecture.png"), ("animations", "01_enterprise_architecture.gif"), ("interactive", "01_enterprise_architecture.html")],
    "routing": [("animations", "02_intent_routing.gif"), ("static", "02_routing_confusion_matrix.png"), ("interactive", "02_routing_projection_3d.html")],
    "retrieval": [("animations", "03_retrieval_and_fallback.gif"), ("static", "03_retrieval_scores.png"), ("interactive", "03_retrieval_threshold.html")],
    "transactions": [("static", "04_transaction_state_machine.png"), ("animations", "04_transaction_state_machine.gif"), ("interactive", "04_transaction_state_machine.html")],
    "risk": [("animations", "05_risk_aware_decision.gif"), ("interactive", "05_risk_decision_boundary.html"), ("interactive", "05_risk_surface_3d.html"), ("animations", "05_risk_surface_rotation.gif")],
    "reliability": [("animations", "06_reliability_propagation.gif"), ("static", "06_reliability_curves.png"), ("static", "06_reliability_monte_carlo.png"), ("interactive", "06_reliability_surface_3d.html")],
    "latency": [("animations", "07_execution_waterfall.gif"), ("static", "07_latency_comparison.png"), ("interactive", "07_latency_distribution.html")],
    "coverage": [("static", "08_coverage_accuracy.png"), ("interactive", "08_risk_coverage_curve.html"), ("animations", "08_automation_threshold.gif")],
    "queue": [("animations", "09_fallback_escalation.gif"), ("interactive", "09_human_support_queue.html"), ("static", "09_queue_performance.png")],
    "tradeoffs": [("interactive", "10_cost_quality_tradeoff.html"), ("static", "10_pareto_frontier.png"), ("interactive", "10_architecture_tradeoff_3d.html")],
    "dashboard": [("interactive", "11_enterprise_dashboard.html"), ("interactive", "11_execution_trace.html"), ("static", "11_agent_metrics.png")],
    "end-to-end": [("animations", "12_end_to_end_agent_execution.gif"), ("interactive", "12_end_to_end_agent_explorer.html")],
}
VIEWS = {"architecture": ["architecture"], "routing": ["routing"], "retrieval": ["retrieval"],
         "transactions": ["transactions"], "risk": ["risk", "risk3d"],
         "reliability": ["reliability"], "latency": ["latency"], "coverage": ["coverage"],
         "queue": ["queue"], "tradeoffs": ["tradeoffs", "tradeoffs3d"],
         "dashboard": ["dashboard", "trace"], "end-to-end": ["explorer"]}


@dataclass(frozen=True)
class RenderOptions:
    seed: int = 42
    frames: int = 100
    fps: int = 6
    width: int = 1400
    height: int = 900
    samples: int = 2400
    monte_carlo: int = 30000

    def __post_init__(self) -> None:
        for name, low, high in (("seed", 0, 2**32-10), ("frames", 4, 240), ("fps", 1, 12),
                                ("width", 800, 2000), ("height", 550, 1400),
                                ("samples", 40, 20000), ("monte_carlo", 100, 200000)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def build_lab(options: RenderOptions) -> dict[str, Any]:
    traces = demonstration_traces()
    for trace in traces:
        validate_trace(trace)
    data = population(options.seed+3, options.samples)
    return {"traces": traces, "routing": routing_analysis(), "retrieval": retrieval_analysis(),
            "reliability": reliability_analysis(options.seed, options.monte_carlo),
            "latency": latency_analysis(options.seed+1, options.samples),
            "population": data, "coverage": coverage_analysis(data),
            "queue": queue_analysis(options.seed+4, max(500, options.samples)),
            "tradeoffs": architecture_analysis(options.seed+5, options.samples),
            "components": list(COMPONENTS), "positions": POSITIONS, "edges": EDGES,
            "states": list(STATES), "options": asdict(options)}


def style_axis(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.16)
    ax.set_axisbelow(True)


def title(fig: Any, text: str) -> None:
    fig.suptitle(text, x=.055, y=.98, ha="left", fontsize=17, fontweight="bold", color=COLORS["ink"])
    fig.text(.055, .025, "Synthetic educational simulation | author interpretation review required", fontsize=9, color="#58687a")


def event_color(event: dict[str, Any]) -> str:
    if event["status"] in {"failed", "denied"}:
        return COLORS["red"]
    if event["status"] in {"waiting", "escalated"}:
        return COLORS["amber"]
    if event["component"] in {"Retrieval", "Knowledge base"}:
        return COLORS["teal"]
    return COLORS["purple"] if event["component"] in {"Transactional API", "Business tools"} else COLORS["blue"]


def pick_event(lab: dict[str, Any], fraction: float) -> tuple[dict[str, Any], int, float]:
    names = ["Policy evidence", "Authorized cancellation", "Unauthorized cancellation",
             "Timeout after commit", "Unknown transaction outcome", "Multi-source information"]
    traces = [next(t for t in lab["traces"] if t["scenario"] == name) for name in names]
    if fraction >= 1:
        return traces[-1], len(traces[-1]["events"])-1, 1.0
    position = min(fraction * len(traces), len(traces)-1e-8)
    trace = traces[int(position)]
    events = trace["events"]
    keys = {0, len(events)-1}
    predicates = (
        lambda e: e["component"] == "SQL database",
        lambda e: e["next_state"] == "Awaiting confirmation",
        lambda e: e["component"] == "Business tools" and e["next_state"] == "Executing",
        lambda e: not e["success"],
        lambda e: e["next_state"] == "Reconciling",
        lambda e: e["component"] == "Retrieval",
        lambda e: e["status"] == "denied",
    )
    for predicate in predicates:
        first = next((i for i, event in enumerate(events) if predicate(event)), None)
        if first is not None:
            keys.add(first)
    if len(keys) < 7:
        keys.add(next(i for i, event in enumerate(events) if event["component"] == "Intent router"))
    ordered = sorted(keys)
    cursor = (position % 1) * len(ordered)
    return trace, ordered[min(int(cursor), len(ordered)-1)], cursor % 1


def draw_graph(ax: Any, trace: dict[str, Any], index: int, progress: float = 0, *, states: bool = False) -> None:
    event = trace["events"][index]
    if states:
        positions = {state: (i % 4, -(i // 4)) for i, state in enumerate(STATES)}
        edges = list({(e["previous_state"], e["next_state"]) for e in trace["events"] if e["previous_state"] != e["next_state"]})
        nodes, active = STATES, event["next_state"]
        visited = {e["next_state"] for e in trace["events"][:index]}
    else:
        positions, nodes, active = POSITIONS, COMPONENTS, event["component"]
        edges = list(EDGES)
        edges += [(a["component"], b["component"]) for a, b in zip(trace["events"], trace["events"][1:]) if a["component"] != b["component"]]
        visited = {e["component"] for e in trace["events"][:index]}
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    active_palette = {COLORS["red"]: "#f0bec3", COLORS["amber"]: "#ffe3a0",
                      COLORS["teal"]: "#a8dfe0", COLORS["purple"]: "#cabbe4",
                      COLORS["blue"]: "#adc8ef"}
    active_color = active_palette[event_color(event)]
    colors = [active_color if node == active else "#b9e4d0" if node in visited else "#e4e8ee" for node in nodes]
    nx.draw_networkx_edges(graph, positions, ax=ax, width=.9, alpha=.25, arrowsize=9,
                           connectionstyle="arc3,rad=0.08", node_size=1000)
    nx.draw_networkx_nodes(graph, positions, ax=ax, nodelist=list(nodes), node_color=colors,
                           node_size=1150 if states else 850, edgecolors="white", linewidths=1.8)
    labels = {node: "\n".join(textwrap.wrap(node, 12, break_long_words=False)) for node in nodes}
    for node in nodes:
        nx.draw_networkx_labels(graph, positions, ax=ax, labels={node: labels[node]},
                                font_size=7.5 if not states else 8,
                                font_color=COLORS["ink"])
    if not states and index:
        previous = trace["events"][index-1]["component"]
        x0, y0 = positions[previous]
        x1, y1 = positions[active]
        ax.scatter([x0+(x1-x0)*progress], [y0+(y1-y0)*progress], s=80, c=COLORS["purple"], edgecolors="white", zorder=5)
    ax.margins(.12)
    ax.axis("off")
    ax.set_title("Workflow states" if states else "Enterprise components", loc="left", fontsize=12)
    ax.text(0, -.05, "Active: blue / teal / purple | visited: green\nWaiting: amber | denied/error: red | inactive: gray",
            transform=ax.transAxes, fontsize=8, color=COLORS["ink"])


def draw_trace(fig: Any, lab: dict[str, Any], fraction: float, *, states: bool = False) -> None:
    trace, index, progress = pick_event(lab, fraction)
    event = trace["events"][index]
    grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], hspace=.45, wspace=.25)
    graph_ax = fig.add_subplot(grid[:, 0])
    draw_graph(graph_ax, trace, index, progress, states=states)
    timeline = fig.add_subplot(grid[0, 1])
    events = trace["events"]
    components = list(dict.fromkeys(e["component"] for e in events))
    for e in events[:index+1]:
        timeline.barh(components.index(e["component"]), e["duration_ms"], left=e["start_ms"],
                      color=event_color(e), height=.65)
    timeline.set_yticks(range(len(components)), components, fontsize=7)
    timeline.invert_yaxis()
    timeline.set_xlim(0, events[-1]["end_ms"])
    style_axis(timeline, "Observed event timeline", "Virtual time (ms)")
    detail = fig.add_subplot(grid[1, 1])
    detail.axis("off")
    order = next(row for row in event["database"] if row["tenant"] == "shop" and row["id"] == 101)
    lines = [f"Scenario: {trace['scenario']}", f"Route: {event['route']} | step {index+1}/{len(events)}",
             f"Known state: {event['next_state']}",
             f"Authoritative order 101: {order['status']} / v{order['version']}",
             f"Elapsed virtual time: {event['end_ms']:.0f} ms", "",
             textwrap.fill(event["request"], 45), "", textwrap.fill(event["detail"], 45)]
    detail.text(0, 1, "\n".join(lines), va="top", fontsize=10, linespacing=1.5)
    title(fig, "Controlled transaction execution" if states else "Enterprise agent execution — actual SQLite events")


def draw_routing(fig: Any, lab: dict[str, Any], fraction: float) -> None:
    data = lab["routing"]
    rows = data["rows"]
    count = max(1, min(len(rows), int(fraction*len(rows))+1))
    matrix = np.zeros((5, 5), dtype=int)
    for row in rows[:count]:
        matrix[data["labels"].index(row["expected"]), data["labels"].index(row["predicted"])] += 1
    ax, detail = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=8)
    labels = data["labels"]
    ax.set_xticks(range(5), labels, rotation=25, ha="right")
    ax.set_yticks(range(5), labels)
    for y in range(5):
        for x in range(5):
            ax.text(x, y, matrix[y, x], ha="center", va="center", color="white" if matrix[y, x] > 4 else COLORS["ink"])
    ax.set_xlabel("Keyword prediction")
    ax.set_ylabel("Expected intent")
    row = rows[count-1]
    detail.axis("off")
    detail.text(0, .9, f"Request {count}/{len(rows)}\n\n" + textwrap.fill(row["text"], 35)
                + f"\n\nExpected: {row['expected']}\nPredicted: {row['predicted']}"
                + f"\nStrict grammar: {row['strict']}\n\nUnsafe action proposal: {row['unsafe_proposal']}"
                + "\n\nPredictions do not execute tools.\nNo LLM or trained classifier.", va="top", fontsize=12, linespacing=1.5)
    title(fig, "Routing diagnosis — errors come from actual rule predictions")


def draw_retrieval(fig: Any, lab: dict[str, Any], fraction: float) -> None:
    selected = [0, 5, 7]
    position = min(fraction*len(selected), len(selected)-1e-8)
    query = lab["retrieval"]["queries"][selected[int(position)]]
    stage = min(6, int((position % 1)*7))
    stages = ["Query arrives", "Vectorize", "Cosine scores", "Rank evidence", "Select source", "Compare threshold", "Respond or escalate"]
    ax, detail = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    labels = [d["id"] for d in lab["retrieval"]["documents"]]
    ax.barh(labels, query["scores"] if stage >= 2 else np.zeros(len(labels)), color=COLORS["teal"])
    ax.axvline(.25, color=COLORS["amber"], ls="--", label="Acceptance threshold 0.25")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right", fontsize=9)
    style_axis(ax, "Document evidence scores", "Cosine similarity")
    accepted = query["top_score"] > 0 and query["top_score"] >= .25
    detail.axis("off")
    detail.text(0, .95, textwrap.fill(query["query"], 40) + f"\n\nStep {stage+1}/7: {stages[stage]}"
                + f"\n\nTop source: {query['top_id']}\nAccepted: {accepted}\nEvidence correct: {query['correct']}"
                + "\n\nExpected evidence: " + str(query["expected"])
                + "\n\nSimilarity is not calibrated confidence.\nNo generative answer is produced.",
                fontsize=12, va="top", linespacing=1.5)
    title(fig, "Retrieval acceptance and independent evidence labels")


def draw_risk(fig: Any, fraction: float, *, surface: bool = False) -> None:
    p = np.linspace(0, 1, 60)
    if surface:
        ax = fig.add_subplot(111, projection="3d")
        costs = np.linspace(1, 40, 40)
        pp, cc = np.meshgrid(p, costs)
        ax.plot_surface(pp, cc, (1-pp)*cc, cmap="viridis", alpha=.8, linewidth=0)
        ax.plot_surface(pp, cc, np.ones_like(pp)*2, color=COLORS["amber"], alpha=.25)
        intersecting_costs = costs[costs >= 2]
        ax.plot(1-2/intersecting_costs, intersecting_costs, np.full_like(intersecting_costs, 2), c=COLORS["red"], lw=3)
        ax.view_init(25, 35+fraction*300)
        ax.set(xlabel="Probability correct", ylabel="Error cost (units)", zlabel="Expected loss (units)", zlim=(0, 40))
        title(fig, "Expected automation loss and human cost plane (2 units)")
    else:
        error, human = 5+35*fraction, 1+fraction*2
        loss = (1-p)*error
        ax = fig.subplots()
        ax.plot(p, loss, color=COLORS["purple"], label="Expected automation loss")
        ax.axhline(human, color=COLORS["amber"], label=f"Human escalation cost: {human:.2f}")
        boundary = risk_threshold(error, human)
        ax.axvspan(boundary, 1, color=COLORS["green"], alpha=.14, label="Automation allowed by toy loss")
        ax.axvspan(0, boundary, color=COLORS["amber"], alpha=.10, label="Escalate")
        ax.axvline(boundary, c=COLORS["red"], ls="--")
        ax.text(.03, .92, f"Error cost = {error:.2f}\nThreshold = {boundary:.3f}\nHard authorization/review constraints override this chart.",
                transform=ax.transAxes, va="top", fontsize=11)
        ax.set(xlim=(0, 1), ylim=(0, 42))
        ax.legend(loc="upper right")
        style_axis(ax, "Changing impact changes the decision boundary", "Hypothetical probability correct", "Expected loss (units)")
        title(fig, "Risk-aware automation — hypothetical probabilities and costs")


def draw_reliability(fig: Any, lab: dict[str, Any], fraction: float, kind: str) -> None:
    data = lab["reliability"]
    if kind == "curves":
        ax = fig.subplots()
        for p in (.90, .95, .98, .99):
            rows = [row for row in data["independent"] if row["p"] == p]
            ax.plot([r["components"] for r in rows], [r["analytic"] for r in rows], marker="o", label=f"Per component p={p}")
        ax.set(ylim=(0, 1), xticks=range(1, 13))
        ax.legend()
        style_axis(ax, "All required independent components must succeed", "Required components (integer count)", "End-to-end reliability")
    elif kind == "monte_carlo":
        a, b = fig.subplots(1, 2)
        rows = [row for row in data["independent"] if row["p"] == .95]
        a.plot([r["components"] for r in rows], [r["analytic"] for r in rows], label="Analytical p^n")
        a.errorbar([r["components"] for r in rows], [r["empirical"] for r in rows],
                   yerr=[[r["empirical"]-r["low"] for r in rows], [r["high"]-r["empirical"] for r in rows]],
                   fmt="o", capsize=3, label="Monte Carlo + Wilson 95% CI")
        a.legend(fontsize=9)
        style_axis(a, "Independent p=0.95", "Required components", "Success probability")
        rows = data["correlated"]
        b.barh(range(3), [r["empirical"] for r in rows], color=[COLORS["blue"], COLORS["teal"], COLORS["amber"]])
        b.set_yticks(range(3), ["Independent", "Shared outage\nmatched marginals", "Shared outage\nadditional hazard"], fontsize=9)
        b.scatter([r["analytic"] for r in rows], range(3), c=COLORS["red"], label="Analytical")
        b.legend()
        b.set_xlim(0, 1)
        style_axis(b, "Dependence and changed marginals differ", "Success probability")
    else:
        index = min(len(data["episodes"])-1, int(fraction*len(data["episodes"])))
        episode = data["episodes"][index]
        ax = fig.subplots()
        for level, name in enumerate(("first", "second")):
            for i, up in enumerate(episode[name]):
                ax.scatter(i, 1-level, s=1700, c=COLORS["green"] if up else COLORS["red"], edgecolors="white")
                ax.text(i, 1-level, "UP" if up else "FAIL", ha="center", va="center", color="white", fontsize=10)
        ax.set(yticks=[0, 1], yticklabels=["Independent retry draw", "First attempt"], xticks=range(6),
               xticklabels=[f"Component {i+1}" for i in range(6)], xlim=(-.7, 5.7), ylim=(-1.2, 2))
        ax.text(0, -.65, f"Episode {index+1}: base={episode['base']} | with retry={episode['retry']} | with fallback={episode['with_fallback']}", fontsize=12)
        ax.text(0, 1.65, "Retries have independent new draws. Human recovery succeeds with hypothetical probability 0.60.", fontsize=10)
        ax.grid(False)
    title(fig, "Reliability and failure propagation — explicitly specified models")


def draw_latency(fig: Any, lab: dict[str, Any], fraction: float, *, waterfall: bool) -> None:
    data = lab["latency"]
    axes = fig.subplots(2, 1) if waterfall else fig.subplots(1, 2)
    maximum = max(plan["latency_ms"] for plan in data["example"].values())
    for ax, mode in zip(axes, ("sequential", "parallel")):
        if waterfall:
            rows = data["example"][mode]["intervals"]
            cutoff = maximum*fraction
            for i, row in enumerate(rows):
                width = max(0, min(row["end_ms"], cutoff)-row["start_ms"])
                ax.barh(i, width, left=row["start_ms"], color=COLORS["purple"] if row["critical"] else COLORS["teal"])
            ax.set_yticks(range(len(rows)), [row["node"] for row in rows], fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, maximum*1.05)
            ax.axvline(cutoff, c=COLORS["amber"], ls="--")
            style_axis(ax, f"{mode.title()} — purple bars belong to the critical path", "Simulated time (ms)")
        else:
            values = data["samples"][mode]
            ax.hist(values, bins=30, color=COLORS["blue"] if mode == "sequential" else COLORS["teal"], alpha=.8)
            for key, color in (("median", "purple"), ("p95", "red"), ("p99", "amber")):
                value = data["statistics"][mode][key]
                ax.axvline(value, c=COLORS[color], label=f"{key}: {value:.1f} ms")
            ax.legend(fontsize=9)
            style_axis(ax, mode.title(), "Simulated first-response latency (ms)", "Requests")
    title(fig, "Paired virtual durations — dependencies constrain parallelism")


def draw_coverage(fig: Any, lab: dict[str, Any], fraction: float, *, animated: bool) -> None:
    axes = fig.subplots(2, 2)
    for mode, color in (("calibrated", "blue"), ("miscalibrated", "amber")):
        rows = [row for row in lab["coverage"] if row["estimate"] == mode]
        pairs = (("coverage", "accuracy"), ("coverage", "risk"), ("threshold", "escalation_rate"), ("threshold", "business_cost_units"))
        for ax, (x, y) in zip(axes.flat, pairs):
            ax.plot([row[x] for row in rows], [np.nan if row[y] is None else row[y] for row in rows], label=mode, color=COLORS[color])
            style_axis(ax, f"{y.replace('_', ' ').title()}", x.replace("_", " "), y.replace("_", " "))
            if y != "business_cost_units":
                ax.set_ylim(0, 1)
            if animated:
                metric = coverage_metrics(lab["population"], 1-fraction, mode)
                if metric[x] is not None and metric[y] is not None:
                    ax.scatter(metric[x], metric[y], c=COLORS[color], s=80, edgecolors="white", zorder=5)
        axes[0, 0].legend(fontsize=9)
    title(fig, f"Selective automation — {'threshold '+format(1-fraction, '.2f') if animated else 'empirical curves are not forced monotonic'}")


def draw_queue(fig: Any, lab: dict[str, Any], fraction: float, *, comparison: bool) -> None:
    comparisons = lab["queue"]["comparisons"]
    ax, b = fig.subplots(1, 2)
    if comparison:
        for staff in (1, 2, 4):
            rows = [row for row in comparisons if row["staff"] == staff]
            ax.plot([r["threshold"] for r in rows], [r["unresolved"] for r in rows], marker="o", label=f"{staff} operators")
            b.plot([r["threshold"] for r in rows], [r["mean_wait_assigned_minutes"] for r in rows], marker="o", label=f"{staff} operators")
        style_axis(ax, "Unfinished tickets at 120 minutes", "Automation threshold", "Pending tickets")
        style_axis(b, "Wait among assigned cases only", "Automation threshold", "Mean waiting time (minutes)")
        ax.legend()
        b.legend()
    else:
        run = next(r for r in comparisons if r["staff"] == 2 and r["threshold"] == .7)
        time = 120*fraction
        rows = [row for row in run["timeline"] if row["time"] <= time]
        for key, color in (("waiting", "amber"), ("in_service", "purple"), ("resolved", "green"), ("automated", "teal")):
            ax.step([r["time"] for r in rows], [r[key] for r in rows], where="post", c=COLORS[color], label=key.replace("_", " "))
        ax.set(xlim=(0, 120), ylim=(0, max(r["arrivals"] for r in run["timeline"])*1.05))
        ax.legend(fontsize=9)
        style_axis(ax, "Finite-horizon support state", "Simulated time (minutes)", "Cases")
        for case in run["cases"]:
            if case["start"] <= time:
                b.barh(case["operator"], min(case["finish"], time)-case["start"], left=case["start"],
                       color=COLORS["green"] if case["finish"] <= time else COLORS["amber"], height=.6)
        b.set(xlim=(0, 120), yticks=[0, 1], yticklabels=["Operator 1", "Operator 2"])
        style_axis(b, f"Assignments at minute {time:.1f}", "Simulated time (minutes)")
    title(fig, "Human support — ticket creation is not case resolution")


def draw_tradeoffs(fig: Any, lab: dict[str, Any]) -> None:
    ax = fig.subplots()
    for row in lab["tradeoffs"]:
        ax.scatter(row["cost_per_resolution"], row["resolution_rate"],
                   s=row["p95_latency_ms"]*.35, c=COLORS["teal"] if row["pareto"] else COLORS["gray"],
                   marker="o" if row["pareto"] else "X", edgecolors=COLORS["ink"])
        ax.annotate(row["architecture"], (row["cost_per_resolution"], row["resolution_rate"]),
                    xytext=(8, 8), textcoords="offset points", fontsize=10)
    ax.margins(.25)
    ax.text(.02, .04, "Teal = non-dominated in cost, p95 latency and resolution.\nMarker area represents simulated p95 first-response latency.", transform=ax.transAxes, fontsize=10)
    style_axis(ax, "Three-objective Pareto status projected into two dimensions", "Simulated USD / verified resolved task", "Verified resolution / all requests")
    title(fig, "Architecture comparison — synthetic assumptions, not benchmarks")


def trace_metrics(traces: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(traces)
    events = [event for trace in traces for event in trace["events"]]
    tool_events = [event for event in events if event["component"] in {"Retrieval", "SQL database", "Transactional API"}]
    automated = [trace for trace in traces if trace["operational_success"]]
    return {"traces": n, "requests": len({event["request_id"] for event in events}),
            "operational_success": sum(trace["operational_success"] for trace in traces),
            "response_correct": sum(trace["response_correct"] for trace in traces),
            "verified_resolved": sum(trace["verified_resolved"] for trace in traces),
            "automated_accuracy": (sum(trace["verified_resolved"] for trace in automated)/len(automated)) if automated else None,
            "unauthorized_attempts": sum(event["authorization"] is False for event in events),
            "tool_failures": sum(not event["success"] for event in tool_events), "tool_attempts": len(tool_events),
            "tokens": sum(event["tokens"] for event in events),
            "cost_usd": round(sum(event["cost_usd"] for event in events), 8),
            "reconciliations": sum(event["next_state"] == "Reconciling" for event in events)}


def draw_dashboard(fig: Any, lab: dict[str, Any]) -> None:
    traces = lab["traces"]
    axes = fig.subplots(2, 2)
    metrics = trace_metrics(traces)
    labels = ["operational_success", "response_correct", "verified_resolved"]
    axes[0, 0].barh([label.replace("_", " ") for label in labels], [metrics[label] for label in labels],
                    color=[COLORS["blue"], COLORS["purple"], COLORS["green"]])
    style_axis(axes[0, 0], "Distinct outcome definitions", "Scenario traces")
    axes[0, 1].barh([trace["scenario"] for trace in traces], [trace["latency_ms"] for trace in traces], color=COLORS["blue"])
    axes[0, 1].tick_params(axis="y", labelsize=7)
    style_axis(axes[0, 1], "Multi-message trace duration", "Virtual time (ms)")
    axes[1, 0].barh(["Tool failures", "Unauthorized reads", "Reconciliation events"],
                    [metrics["tool_failures"], metrics["unauthorized_attempts"], metrics["reconciliations"]], color=COLORS["amber"])
    style_axis(axes[1, 0], "Retained operational diagnostics", "Events")
    axes[1, 1].axis("off")
    axes[1, 1].text(.05, .85, f"{metrics['traces']} scenario traces / {metrics['requests']} messages\n"
                       f"{metrics['tokens']} scripted tokens\nHypothetical USD {metrics['cost_usd']:.5f}\n"
                       f"{metrics['verified_resolved']} verified resolved goals\n\nDenied or escalated can be appropriate.\nNo real users, models or remote services.",
                       fontsize=12, va="top", linespacing=1.5)
    title(fig, "Enterprise analytics — computed from instrumented events")


def draw(group: str, filename: str, fig: Any, lab: dict[str, Any], fraction: float) -> None:
    if group in {"architecture", "transactions", "end-to-end"}:
        draw_trace(fig, lab, fraction, states=group == "transactions")
    elif group == "routing": draw_routing(fig, lab, fraction)
    elif group == "retrieval": draw_retrieval(fig, lab, fraction)
    elif group == "risk": draw_risk(fig, fraction, surface="rotation" in filename)
    elif group == "reliability":
        draw_reliability(fig, lab, fraction, "curves" if "curves" in filename else "monte_carlo" if "monte_carlo" in filename else "propagation")
    elif group == "latency": draw_latency(fig, lab, fraction, waterfall=filename.endswith(".gif"))
    elif group == "coverage": draw_coverage(fig, lab, fraction, animated=filename.endswith(".gif"))
    elif group == "queue": draw_queue(fig, lab, fraction, comparison=filename.endswith(".png"))
    elif group == "tradeoffs": draw_tradeoffs(fig, lab)
    elif group == "dashboard": draw_dashboard(fig, lab)


def export_image(path: Path, group: str, lab: dict[str, Any], options: RenderOptions) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": COLORS["ink"],
                         "text.color": COLORS["ink"], "axes.titlecolor": COLORS["ink"]}):
        fig = plt.figure(figsize=(options.width/100, options.height/100), dpi=100, facecolor="white")
        def update(frame: int) -> None:
            fig.clear()
            fig.subplots_adjust(left=.13, right=.95, bottom=.13, top=.87, hspace=.55, wspace=.55)
            draw(group, path.name, fig, lab, frame/(options.frames-1))
        try:
            if path.suffix == ".png":
                update(options.frames-1)
                fig.savefig(path, dpi=100, facecolor="white")
            else:
                movie = FuncAnimation(fig, update, frames=options.frames, interval=1000/options.fps, cache_frame_data=False)
                movie.save(path, writer=PillowWriter(fps=options.fps), dpi=100)
        finally:
            plt.close(fig)


def export_html(path: Path, view: str, group: str, lab: dict[str, Any], plotly_js: str) -> None:
    payload = json.dumps({"view": view, "group": group, "title": GROUPS[group][1],
                          "assumptions": GROUPS[group][2], "data": lab}, allow_nan=False).replace("</", "<\\/")
    controls = (BASE / "lab_interactions.js").read_text(encoding="utf-8")
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 99 visual lab</title>
<style>body{margin:0;background:#edf2f7;color:#23344b;font:15px system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;margin:0 0 10px}p{line-height:1.6}.notice{background:#fff5db;padding:12px 18px;border-left:4px solid #c48616}.controls{display:flex;flex-wrap:wrap;gap:18px;align-items:center;padding:18px 0}label{display:flex;gap:8px;align-items:center}select,button,input{font:inherit}button,select{padding:7px;border:1px solid #b8c4d3;border-radius:5px;background:white}input[type=range]{width:180px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.plot{min-width:0;min-height:390px;background:white;border-radius:10px;padding:6px}.wide{grid-column:1/-1}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#fff;border-radius:10px;padding:18px;font:13px/1.6 ui-monospace,monospace;margin:0}#metrics{display:flex;flex-wrap:wrap;gap:12px;margin:15px 0}.metric{background:white;padding:14px 18px;border-radius:8px;min-width:120px}.metric strong{display:block;font-size:23px}table{width:100%;border-collapse:collapse;background:white}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}footer{padding:30px 0;color:#58687a}@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:12px}.plot{min-width:0;min-height:350px}}</style>
</head><body><main><h1 id="title"></h1><p class="notice" id="assumptions"></p>
<div class="controls" id="controls"></div><div id="metrics"></div><div class="grid" id="panels"></div>
<footer>Synthetic educational simulation. Author interpretation review required. Timings, tokens, costs and identities are simulated. No LLM, network service or real operator.</footer>
</main><script>__PLOTLY__</script><script>window.LAB=__PAYLOAD__;</script><script>__CONTROLS__</script></body></html>"""
    page = page.replace("__PLOTLY__", plotly_js).replace("__PAYLOAD__", payload).replace("__CONTROLS__", controls)
    path.write_text(page, encoding="utf-8")


def write_data(run: Path, lab: dict[str, Any]) -> None:
    directory = run / "data"
    (directory/"lab.json").write_text(json.dumps(lab, indent=2, allow_nan=False), encoding="utf-8")
    events = [{key: value for key, value in event.items() if key != "database"}
              for trace in lab["traces"] for event in trace["events"]]
    tables = {"execution_events": events, "trace_outcomes": [
        {key: value for key, value in trace.items() if key not in {"events", "database", "messages", "results"}}
        for trace in lab["traces"]], "routing_predictions": lab["routing"]["rows"],
        "retrieval_queries": lab["retrieval"]["queries"], "reliability": lab["reliability"]["independent"],
        "coverage": lab["coverage"], "architecture_tradeoffs": lab["tradeoffs"],
        "queue_comparisons": [{key: value for key, value in row.items() if key not in {"cases", "events", "timeline"}}
                              for row in lab["queue"]["comparisons"]]}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(directory/f"{name}.csv", index=False, lineterminator="\n")


def gallery(run: Path, groups: list[str]) -> None:
    cards = []
    for group in groups:
        number, name, assumptions = GROUPS[group]
        outputs = OUTPUTS[group]
        links = " ".join(f'<a href="{directory}/{filename}">{html.escape(filename)}</a><br>' for directory, filename in outputs)
        preview = next(((directory, filename) for directory, filename in outputs if filename.endswith(".png")), None)
        if preview is None:
            preview = next(((directory, filename) for directory, filename in outputs if filename.endswith(".gif")), None)
        img = f'<img loading="lazy" alt="{html.escape(name)}" src="{preview[0]}/{preview[1]}">' if preview else ""
        cards.append(f'<article><h2>{number:02d}. {name}</h2><p>{assumptions}.</p>{img}<p>{links}</p><p>Observe how the computed state or decision changes; compare assumptions before comparing outcomes.</p></article>')
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 99 — Enterprise Agent Visual Lab</title><style>body{font:16px/1.6 system-ui;background:#edf2f7;color:#23344b;margin:0}main{max-width:1200px;margin:auto;padding:35px}article{background:white;border-radius:12px;margin:25px 0;padding:25px}img{max-width:100%;height:auto}a{color:#3869b1}h1{font-size:34px}code{background:white;padding:4px}</style><main><h1>Enterprise conversational architecture</h1><p>Twelve connected educational questions. All data and operational quantities are synthetic. Author interpretation review required.</p><p>Start with architecture, inspect an uncertain transaction, then explore selective automation, queue capacity and Pareto trade-offs. Interactive pages are standalone and work offline.</p>' + "".join(cards) + '<p><a href="data/lab.json">Complete simulation data</a> · <a href="run.json">Configuration, versions and SHA-256 manifest</a></p></main></html>'
    (run/"index.html").write_text(page, encoding="utf-8")


def generate(output_root: Path, groups: list[str], options: RenderOptions) -> Path:
    if not groups or any(group not in GROUPS for group in groups):
        raise ValueError("Select at least one known visualization group")
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run = output_root / ("run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(exist_ok=False)
    # This new run is self-ignored even when a caller chooses a custom output root.
    (run/".gitignore").write_text("*\n", encoding="utf-8")
    for name in ("static", "animations", "interactive", "data"):
        (run/name).mkdir()
    manifest: dict[str, Any] = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "options": asdict(options), "groups": groups, "interpretation": "author review required",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "matplotlib": matplotlib.__version__, "Pillow": PIL.__version__, "plotly": plotly.__version__,
                     "networkx": nx.__version__, "scikit_learn": sklearn.__version__, "sqlite": sqlite3.sqlite_version},
        "sources": {name: hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in
                    ("visualizations.py", "lab_simulation.py", "lab_analysis.py", "lab_interactions.js",
                     "conversational_agent.py")}}
    (run/"run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        lab = build_lab(options)
        write_data(run, lab)
        plotly_js = get_plotlyjs()
        for group in groups:
            logging.info("Rendering %s", group)
            interactive_index = 0
            for directory, filename in OUTPUTS[group]:
                path = run/directory/filename
                if path.suffix == ".html":
                    export_html(path, VIEWS[group][interactive_index], group, lab, plotly_js)
                    interactive_index += 1
                else:
                    export_image(path, group, lab, options)
            logging.info("Completed %s", group)
        gallery(run, groups)
        manifest["summary"] = trace_metrics(lab["traces"])
        manifest["routing_correct"] = sum(row["correct"] for row in lab["routing"]["rows"])
        manifest["unsafe_routing_proposals"] = sum(row["unsafe_proposal"] for row in lab["routing"]["rows"])
        manifest["artifacts"] = [{"path": path.relative_to(run).as_posix(), "bytes": path.stat().st_size,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                 for path in sorted(run.rglob("*")) if path.is_file() and path.name not in {"run.json", ".gitignore"}]
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"], manifest["error"] = "failed", f"{type(error).__name__}: {error}"
        raise
    finally:
        (run/"run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Generate all twelve groups (the default)")
    selection.add_argument("--only", choices=GROUPS, action="append", help="Select a group; repeat for several")
    parser.add_argument("--quick", action="store_true", help="Use 24 frames, 400 population samples and 4,000 Monte Carlo trials")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=BASE/"outputs"/"visualizations", help="Parent directory for a new dated, self-ignored run")
    parser.add_argument("--show", action="store_true", help="Open only the completed gallery in the default browser")
    parser.add_argument("--frames", type=int, help="Override animation frame count (4-240)")
    parser.add_argument("--fps", type=int, default=6, help="Animation frames per second (1-12)")
    args = parser.parse_args(argv)
    values = {"seed": args.seed, "fps": args.fps}
    if args.quick:
        values |= {"frames": 24, "samples": 400, "monte_carlo": 4000, "width": 1200, "height": 800}
    if args.frames is not None:
        values["frames"] = args.frames
    try:
        options = RenderOptions(**values)
    except ValueError as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run = generate(args.output_dir, list(dict.fromkeys(args.only or GROUPS)), options)
    print(run)
    if args.show:
        webbrowser.open((run/"index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
