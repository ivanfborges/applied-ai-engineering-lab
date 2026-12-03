"""Offline scientific visual lab. Default: four core groups; --all: ten groups."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import plotly.graph_objects as go

from simulation import COLORS, Config, Simulator, Status, case_plan, critical_path, diamond
from visual_experiments import (architecture_study, checkpoint_study, horizon_study,
                                reliability, replanning_study, retry_study, scheduling_study,
                                tradeoff_study, utility, write_record)

BG, PANEL, FG, MUTED = "#101722", "#182230", "#eef4fa", "#b3c2d2"
PALETTE = ["#46b5ff", "#b292ff", "#52da9a", "#ffae57", "#f6dc76"]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": MUTED, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#3c4b5a",
    "font.size": 10, "axes.titleweight": "bold", "savefig.facecolor": BG})


@dataclass
class RenderConfig:
    output: Path
    quick: bool = False
    trials: int = 5000
    policy_trials: int = 200
    tradeoff_trials: int = 100
    seed: int = 92
    skip_gif: bool = False


def figure(title: str, subtitle: str, *, columns: int = 1):
    fig, axes = plt.subplots(1, columns, figsize=(12, 7), squeeze=False)
    fig.suptitle(title, x=0.06, y=0.98, ha="left", fontsize=18)
    fig.text(0.06, 0.91, subtitle, fontsize=10, color=MUTED)
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.09, right=0.97, wspace=0.3)
    return fig, axes[0]


def footer(fig, text: str) -> None:
    fig.text(0.06, 0.035, textwrap.fill(text, 155), fontsize=9, color=MUTED)


def png(fig, config: RenderConfig, name: str) -> None:
    config.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.output / name, dpi=180)


def gif(fig, draw, frames: list, config: RenderConfig, name: str) -> None:
    if config.skip_gif:
        return
    # Bound both frame count and raster dimensions; repeat the final teaching state.
    limit = 16 if config.quick else 36
    if len(frames) > limit:
        indices = np.linspace(0, len(frames)-1, limit).round().astype(int)
        frames = [frames[i] for i in indices]
    frames = frames + [frames[-1]] * 4
    movie = animation.FuncAnimation(fig, draw, frames=frames, interval=550, repeat=True)
    movie.save(config.output / name, writer=animation.PillowWriter(fps=2), dpi=85)


def legend(ax, statuses=("pending", "ready", "running", "succeeded", "failed", "retrying", "waiting")):
    ax.legend(handles=[Patch(color=COLORS[s], label=s) for s in statuses],
              loc="upper center", bbox_to_anchor=(0.5, -0.025), ncol=4, fontsize=8)


def graph_positions(tasks: dict) -> dict:
    graph = nx.DiGraph()
    for name, task in tasks.items():
        graph.add_node(name)
        dependencies = task.dependencies if hasattr(task, "dependencies") else task["dependencies"]
        graph.add_edges_from((d, name) for d in dependencies)
    # Stable topological layers avoid overlapping nodes and make precedence left-to-right.
    positions = {}
    for depth, generation in enumerate(nx.topological_generations(graph)):
        names = sorted(generation)
        for index, name in enumerate(names):
            positions[name] = np.array([3.0*depth, 2.4*(index-(len(names)-1)/2)])
    return positions


def graph_frame(ax, tasks: dict, positions: dict, *, critical: tuple = ()) -> None:
    ax.clear()
    graph = nx.DiGraph()
    graph.add_nodes_from(tasks)
    for name, task in tasks.items():
        graph.add_edges_from((dep, name) for dep in task["dependencies"] if dep in tasks)
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color=MUTED, arrowsize=17,
                           node_size=2300, connectionstyle="arc3,rad=0.03")
    cp_edges = list(zip(critical, critical[1:]))
    nx.draw_networkx_edges(graph, positions, edgelist=[edge for edge in cp_edges if edge in graph.edges],
                           ax=ax, edge_color="#f6dc76", width=3, node_size=2300, arrowsize=18)
    for name in graph:
        task = tasks[name]
        label = textwrap.fill(task["name"], 16) + f"\n[{task['status']}]\n{task['duration']:g} time units"
        insufficient = task["output_valid"] and task["output"] is not None and not task["output"]["sufficient"]
        if insufficient:
            label += "\n(! insufficient)"
        ax.text(*positions[name], label, ha="center", va="center", fontsize=8.5, color=BG,
                bbox=dict(boxstyle="round,pad=0.6", facecolor=COLORS[task["status"]],
                          edgecolor=COLORS["failed"] if insufficient else FG))
    values = np.array(list(positions.values()))
    ax.set_xlim(values[:, 0].min()-1.2, values[:, 0].max()+1.2)
    ax.set_ylim(values[:, 1].min()-1.5, values[:, 1].max()+1.5)
    ax.set_axis_off()


def timeline(ax, sim: Simulator, time: float, *, title: str = "", horizon: float | None = None) -> None:
    ax.clear()
    names = list(sim.tasks)
    for y, name in enumerate(names):
        ax.barh(y, horizon or sim.time or 1, color="#314051", alpha=0.25, height=0.5)
    for attempt in sim.attempt_log:
        if attempt["start"] > time:
            continue
        y = names.index(attempt["task"])
        end = min(attempt["end"], time)
        outcome = attempt["outcome"]
        color = COLORS["running"] if time < attempt["end"] else COLORS["succeeded"] if outcome == "succeeded" else COLORS["failed"]
        ax.barh(y, max(0.03, end-attempt["start"]), left=attempt["start"],
                color=color, height=0.55, edgecolor=FG, hatch="//" if outcome in {"transient", "permanent"} else None)
        ax.text(attempt["start"]+0.08, y, f"#{attempt['attempt']}", va="center", color=BG, fontsize=8)
    event = next((e for e in reversed(sim.events) if e.time <= time), sim.events[0])
    labels = [f"{name} · {event.tasks.get(name, {}).get('status', 'not planned')}" for name in names]
    ax.set_yticks(range(len(names)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(horizon or sim.time, 1)*1.04)
    ax.axvline(time, color=FG, lw=1.2, linestyle="--")
    ax.set_xlabel("Simulated time [units]")
    ax.set_title(title, fontsize=12)
    ax.grid(axis="x", alpha=0.3)


def visualize_decomposition(config: RenderConfig) -> dict:
    sim = Simulator(case_plan(), Config(workers=3)).run()
    _, cp = critical_path(sim.tasks)
    positions = graph_positions(sim.tasks)
    fig, axes = figure("From an objective to an executable plan", "Hierarchy expresses purpose; dependency edges express execution prerequisites.")
    ax = axes[0]
    hierarchy = nx.DiGraph()
    hierarchy.add_edges_from([("Goal", s) for s in ("Gather", "Analyze", "Synthesize")])
    children = {"Gather": ["extract", "law", "defense"], "Analyze": ["penalty", "evaluate"],
                "Synthesize": ["evidence", "draft"]}
    for parent, names in children.items():
        hierarchy.add_edges_from((parent, name) for name in names)
    hp = {"Goal": (0, 2), "Gather": (-3, 1), "Analyze": (0, 1), "Synthesize": (3, 1)}
    for parent, names in children.items():
        for offset, name in enumerate(names):
            hp[name] = (hp[parent][0]+(offset-(len(names)-1)/2)*1.25, 0)
    frames = [(-3, None), (-2, None), (-1, None)] + [(i, e) for i, e in enumerate(sim.events)
                   if e.kind in {"plan", "start", "succeeded", "goal_validated"}]
    def draw(frame):
        stage, event = frame
        ax.clear()
        if stage < 0:
            visible = ["Goal"] if stage == -3 else ["Goal", "Gather", "Analyze", "Synthesize"] if stage == -2 else list(hierarchy)
            graph = hierarchy.subgraph(visible)
            nx.draw_networkx(graph, hp, ax=ax, node_color=PALETTE[0], node_size=3600,
                             font_color=BG, font_size=9, edge_color=MUTED, arrowsize=18)
            ax.set_title({-3: "Objective: a grounded technical opinion", -2: "Decompose into subgoals", -1: "Hierarchy: why each task exists"}[stage])
            ax.set_xlim(-5.5, 5.5); ax.set_ylim(-0.6, 2.6); ax.set_axis_off()
        else:
            graph_frame(ax, event.tasks, positions, critical=cp)
            ax.set_title(f"Execution DAG · t={event.time:g} · {event.kind} · goal={event.metrics['status']}")
        legend(ax)
    footer(fig, "Synthetic case, no legal advice. Fixed task durations and costs; unlimited source validity within this fixture. Yellow edges: critical path. Layout is fixed within each representation.")
    draw(frames[-1]); png(fig, config, "task_dependency_graph.png")
    gif(fig, draw, frames, config, "task_decomposition.gif")
    plt.close(fig)
    return {"summary": sim.metrics(), "critical_path": cp, "events": [asdict(e) for e in sim.events]}


def visualize_scheduling(config: RenderConfig) -> dict:
    simulations, rows = scheduling_study()
    seq, parallel = simulations[0], simulations[1]
    fig, axes = figure("Dependencies determine the useful concurrency", "A=3, B=5, C=4, D=2; B,C need A; D waits for both. Analytical references: 14 and 10 units.", columns=2)
    def draw(time):
        for ax, sim, label in zip(axes, (seq, parallel), ("Sequential · 1 worker", "Parallel · 2 workers")):
            timeline(ax, sim, min(time, sim.time), title=label, horizon=14)
            busy = sum(max(0, min(time, a["end"])-a["start"]) for a in sim.attempt_log if a["start"] <= time)
            current = min(time, sim.time)
            utilization = busy/(sim.workers*current) if current else 0
            ax.text(0.02, 0.96, f"t={current:.1f} · utilization={utilization:.0%} · idle={max(0,sim.workers*current-busy):.1f}",
                    transform=ax.transAxes, fontsize=9, va="top", bbox=dict(facecolor=PANEL, edgecolor="none", alpha=0.85))
    footer(fig, "Synthetic event clock; no wall-clock benchmark. B and C overlap; D synchronizes. Critical path A→B→D = 10 units; final speedup = 14/10 = 1.40×. Idle time is summed across workers.")
    gif(fig, draw, list(np.linspace(0, 14, 29)), config, "sequential_vs_parallel.gif")
    plt.close(fig)
    fig, axes = figure("The critical path is a scheduling lower bound", "Three duration configurations × worker limits 1, 2, 3; zero failures and negligible dispatch overhead.")
    ax = axes[0]
    ax.barh(range(9), [r["time"] for r in rows], color=[PALETTE[(r["workers"]-1)] for r in rows], label="Simulated makespan")
    ax.scatter([r["critical_path"] for r in rows], range(9), color="#f6dc76", marker="|", s=400, label="Critical-path bound")
    ax.set_yticks(range(9), [f"{r['durations']} · W={r['workers']}" for r in rows], fontsize=9)
    ax.set_xlabel("Simulated time [units]"); ax.invert_yaxis(); ax.legend()
    footer(fig, "No real threads or sleeping tools. Increasing workers above the graph's useful parallelism cannot shorten the longest required path.")
    png(fig, config, "critical_path_analysis.png"); plt.close(fig)
    return {"rows": rows, "traces": [[asdict(e) for e in sim.events] for sim in simulations[:3]]}


def comparison_plot(rows: list[dict], config: RenderConfig, name: str, title: str,
                    metrics=("tool_calls", "repeated_calls", "cost", "time")) -> None:
    columns = min(3, len(metrics))
    fig, axes = plt.subplots(int(np.ceil(len(metrics)/columns)), columns, figsize=(12, 7), squeeze=False)
    fig.suptitle(title, fontsize=17)
    fig.subplots_adjust(top=0.85, bottom=0.2, hspace=0.8, wspace=0.35)
    for i, metric in enumerate(metrics):
        ax = axes.flat[i]
        bars = ax.bar(range(len(rows)), [r[metric] for r in rows], color=PALETTE[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set_xticks(range(len(rows)), [r["label"] for r in rows], rotation=18, fontsize=8)
        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("Cost units" if "cost" in metric else "Time units" if "time" in metric else "Count")
        ax.margins(y=0.22)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    footer(fig, "Actual event-simulation outputs; costs and durations are assumed units. Each panel has its own units and axis scale. Failed goals are included; operation completion is not goal success.")
    png(fig, config, name); plt.close(fig)


def visualize_replanning(config: RenderConfig) -> dict:
    runs, rows = replanning_study()
    sim = runs[-1]
    positions = graph_positions(sim.tasks)
    fig, axes = figure("Replan the affected branch; preserve valid work", "A primary source returns insufficient evidence. The draft completes, but the goal check rejects it.")
    ax = axes[0]
    frames = [e for e in sim.events if e.kind in {"plan", "start", "succeeded", "invalidated", "reused", "replan", "goal_rejected", "goal_validated"}]
    def draw(event):
        graph_frame(ax, event.tasks, positions)
        label = event.task_id or "controller"
        ax.set_title(f"t={event.time:g} · plan v{event.plan_version} · replans={event.metrics['replans']}\n{event.kind}: {label} · calls={event.metrics['tool_calls']} · cost={event.metrics['cost']:.1f}")
        legend(ax, ("pending", "running", "succeeded", "invalidated", "skipped", "waiting"))
    footer(fig, "Synthetic exact-match evidence gate. Green task completion may still produce insufficient evidence. Orange [invalidated] is stale output; [reused] extraction remains dependency-valid. Layout includes fallback from the start.")
    gif(fig, draw, frames, config, "dynamic_replanning.gif"); plt.close(fig)
    comparison_plot(rows, config, "replanning_strategy_comparison.png", "Recovery strategies consume different amounts of work")
    return {"rows": rows, "partial_events": [asdict(e) for e in sim.events]}


def visualize_architectures(config: RenderConfig) -> dict:
    runs, rows = architecture_study(insufficient=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Four educational orchestration approximations", fontsize=17)
    fig.subplots_adjust(top=0.88, bottom=0.2, hspace=0.7, wspace=0.35)
    horizon = max(run.time for run in runs)
    def draw(time):
        for ax, run, row in zip(axes.flat, runs, rows):
            timeline(ax, run, min(time, run.time), title=row["label"], horizon=horizon)
            for event in run.events:
                if event.kind == "model_start" and event.time <= time:
                    ax.axvspan(event.time, min(time, event.time+run.config.model_duration), color=PALETTE[0], alpha=0.5)
                if event.kind == "replan" and event.time <= time:
                    ax.axvline(event.time, color=PALETTE[3], linestyle=":")
    footer(fig, "Same seven tools, insufficient primary observation, fallback and goal criterion. Blue bands: assumed model calls (0.4 time / 0.2 cost units); orange dotted lines: source replan. #dependency references appear in event data. Not original-system implementations or benchmarks.")
    gif(fig, draw, list(np.linspace(0, horizon, 30)), config, "agent_architecture_comparison.gif"); plt.close(fig)
    comparison_plot(rows, config, "agent_strategy_metrics.png", "Assumed model placement changes synthetic resource use",
                    ("planner_calls", "model_calls", "tool_calls", "replans", "cost"))
    return {"rows": rows, "traces": [[asdict(e) for e in run.events] for run in runs]}


def visualize_reliability(config: RenderConfig) -> dict:
    data = horizon_study(config.trials, config.seed)
    n = np.array(data["n"])
    theoretical = np.array(data["theoretical"])
    fig, axes = figure("Long horizons accumulate failure opportunities", "Analytical model: all required tasks succeed independently with identical per-task probability p; no retries.")
    ax = axes[0]
    def draw(horizon):
        ax.clear()
        for p, curve, color in zip(data["p"], theoretical, PALETTE):
            ax.plot(n, curve, color=color, alpha=0.25)
            ax.plot(n[:horizon], curve[:horizon], color=color, label=f"p={p:g}")
            ax.scatter([horizon], [curve[horizon-1]], color=color)
        ax.set(xlim=(1, 100), ylim=(0, 1.03), xlabel="Required tasks n", ylabel="End-to-end probability pⁿ")
        ax.set_title(f"Horizon n={horizon} · p=0.95 ⇒ {0.95**horizon:.2%}")
        ax.legend(ncol=3, loc="upper right"); ax.grid(alpha=0.3)
    footer(fig, "Theoretical probabilities, not measured reliability. Correct plans, perfect validation and independent outcomes are assumed. Checkpointing alone does not increase a task's probability of success.")
    draw(100); png(fig, config, "horizon_reliability.png")
    gif(fig, draw, list(range(1, 101, 4))+[100], config, "long_horizon_reliability.gif"); plt.close(fig)
    fig, axes = figure("Monte Carlo outcomes versus the analytical model", f"{config.trials:,} independent trajectories per p; seed={config.seed}. Shading: pointwise 95% Wilson intervals.")
    ax = axes[0]
    for i, p in enumerate(data["p"]):
        color = PALETTE[i]
        ax.plot(n, theoretical[i], color=color, label=f"theory p={p:g}")
        ax.plot(n[::5], np.array(data["empirical"])[i, ::5], ".", color=color)
        ax.fill_between(n, data["lower"][i], data["upper"][i], color=color, alpha=0.15)
    ax.set(xlabel="Required tasks n", ylabel="End-to-end success probability", ylim=(0, 1.03)); ax.legend(ncol=2)
    footer(fig, "Dots: empirical sequence estimates; lines: pⁿ. Each simulated trial draws 100 task outcomes. Intervals are not a simultaneous band and neighboring horizons reuse trajectories.")
    png(fig, config, "theoretical_vs_empirical_reliability.png"); plt.close(fig)
    corr = data["correlated"]
    fig, axes = figure("A shared environment breaks task independence", "One job-wide outage draw (q=0.08); conditional task reliability p=0.98 when the environment is available.")
    ax = axes[0]
    ax.plot(n, corr["naive_independent"], "--", color=PALETTE[3], label="Incorrect independence: [(1−q)p]ⁿ")
    ax.plot(n, corr["theoretical"], color=PALETTE[0], label="Shared-outage model: (1−q)pⁿ")
    ax.plot(n[::5], np.array(corr["empirical"])[::5], ".", color=PALETTE[2], label="Monte Carlo")
    ax.fill_between(n, corr["lower"], corr["upper"], color=PALETTE[2], alpha=0.2)
    ax.set(xlabel="Required tasks n", ylabel="End-to-end success probability", ylim=(0, 1)); ax.legend()
    footer(fig, "Both models have the same marginal task success probability. Positive correlation can increase all-success probability relative to an independent model with matched marginals, while producing shared catastrophic failures. This is not a production estimate.")
    png(fig, config, "correlated_failure_analysis.png"); plt.close(fig)
    return data


def write_html(fig: go.Figure, path: Path, description: str, *, controls: str = "", script: str = "") -> None:
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, margin=dict(l=25, r=25, t=100, b=50))
    chart = fig.to_html(full_html=False, include_plotlyjs=True, div_id="planning-plot",
                        config={"responsive": True, "displaylogo": False})
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Day 92 Planning Agents</title><style>body{margin:20px;background:'+BG+';color:'+FG+';font:16px system-ui}label{display:inline-block;margin:8px}input{width:80px}button{padding:8px}#planning-plot{height:78vh;min-height:550px}</style></head><body>'
                '<h1>Planning agents: mathematical and simulated models</h1><p>'+html.escape(description)+'</p>'+controls+chart+
                ('<script>'+script+'</script>' if script else '')+'</body></html>')
    path.write_text(document, encoding="utf-8")


def visualize_surfaces(config: RenderConfig) -> dict:
    n, p = np.meshgrid(np.arange(1, 101), np.linspace(0.8, 0.999, 65))
    for retry in (False, True):
        attempts = (1, 2, 3, 4, 5) if retry else (1,)
        traces = []
        for k in attempts:
            traces.append(go.Surface(x=n, y=p, z=reliability(p, n, k), visible=k == 1,
                colorscale="Viridis", cmin=0, cmax=1, colorbar=dict(title="P(goal)"),
                hovertemplate=f"n=%{{x}}<br>p=%{{y:.4f}}<br>total attempts k={k}<br>P(goal)=%{{z:.6f}}<extra></extra>"))
        fig = go.Figure(traces)
        fig.update_layout(title="Bounded attempts and end-to-end reliability" if retry else "Independent-task reliability surface",
                          scene=dict(xaxis_title="Required tasks n", yaxis_title="Per-attempt success p", zaxis_title="P(goal success)"))
        if retry:
            fig.update_layout(sliders=[dict(active=0, currentvalue=dict(prefix="Total attempts k (retries = k−1): "),
                steps=[dict(label=str(k), method="update", args=[{"visible": [j == k for j in attempts]}]) for k in attempts])])
        filename = "retry_reliability_surface" if retry else "reliability_surface"
        write_html(fig, config.output / f"{filename}.html",
                   "Analytical model only. Independent tasks and attempts; all tasks required; no shared outages, global budget shortfall or semantic errors. Total attempts k includes the first call.")
        static, axes = figure("Retry allowance changes the theoretical surface", "Static slice preview; rotate and inspect the full grid in the offline HTML." if retry else "Independent per-task success over a 100-task horizon.")
        ax = axes[0]
        for k in attempts:
            ax.plot(np.arange(1, 101), reliability(0.95, np.arange(1, 101), k), label=f"k={k} total attempts")
        ax.set(xlabel="Required tasks", ylabel="P(goal), per-attempt p=0.95", ylim=(0, 1.03)); ax.legend()
        footer(static, "The static preview is a p=0.95 slice, not a browser screenshot of the 3D surface. No static Plotly renderer or network service is required.")
        png(static, config, f"{filename}_preview.png"); plt.close(static)
    return {"attempt_budgets": [1, 2, 3, 4, 5], "grid": [65, 100], "evidence": "analytical"}


def visualize_retries(config: RenderConfig) -> dict:
    data = retry_study(config.policy_trials, config.seed)
    fig, axes = plt.subplots(5, 1, figsize=(12, 10))
    fig.suptitle("Failure, waiting and bounded retries", fontsize=18)
    fig.subplots_adjust(top=0.91, bottom=0.15, hspace=1.1, left=0.16)
    horizon = max(sim.time for sim in data["demos"])
    def draw(time):
        for ax, sim, policy in zip(axes, data["demos"], ("none", "fixed", "exponential", "jitter", "replan")):
            timeline(ax, sim, min(time, sim.time), title=policy, horizon=horizon)
            for event in sim.events:
                if event.kind == "retry_scheduled" and event.time <= time:
                    ax.axvspan(event.time, min(time, event.detail["retry_at"]), color=COLORS["waiting"], alpha=0.25)
    footer(fig, "Demonstration forces the first two attempts to fail. Red hatch: failed attempt; yellow: simulated waiting. Policies have the same retry cap. No real waiting or remote calls occur.")
    gif(fig, draw, list(np.linspace(0, horizon, 22)), config, "retry_execution.gif"); plt.close(fig)
    for field, name, title, unit in (("success_heatmap", "retry_success_heatmap.png", "Retry budgets change empirical success", "Empirical P(success)"),
                                   ("cost_heatmap", "retry_cost_heatmap.png", "More attempts consume additional cost", "Mean cost [units]")):
        fig, axes = figure(title, f"One required task; independent attempts; {config.policy_trials} trials per failure probability; cost=1 per attempted call.")
        ax = axes[0]
        image = ax.imshow(data[field], origin="lower", aspect="auto", cmap="viridis")
        for i, row in enumerate(data[field]):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value < np.max(data[field])*0.7 else BG, fontsize=8)
        ax.set_xticks(range(5), data["retry_budgets"])
        ax.set_yticks(range(10), [f"{v:.1f}" for v in data["failure_probabilities"]])
        ax.set(xlabel="Maximum retries (total attempts = retries + 1)", ylabel="Per-attempt transient failure probability")
        fig.colorbar(image, ax=ax, label=unit)
        footer(fig, "Shared seeded outcomes across retry budgets. These grids exclude permanent failures and replan branches. Cost is charged on failed attempts too; no monetary units are implied.")
        png(fig, config, name); plt.close(fig)
    fig, axes = figure("Retry delays trade elapsed time for reduced request pressure", "Paired seeds; independent per-attempt transient failure p=0.4; fixed/exponential/jitter allow 2 retries.")
    ax = axes[0]
    policies = ("none", "fixed", "exponential", "jitter", "replan")
    samples = [[row["time"] for row in data["rows"] if row["policy"] == policy and row["scenario"] == "transient"] for policy in policies]
    boxes = ax.boxplot(samples, patch_artist=True, boxprops=dict(edgecolor=FG),
                       whiskerprops=dict(color=FG), capprops=dict(color=FG),
                       medianprops=dict(color=FG), flierprops=dict(markeredgecolor=MUTED))
    ax.set_xticks(range(1, len(policies)+1), policies)
    for box, color in zip(boxes["boxes"], PALETTE): box.set_facecolor(color)
    ax.set_ylabel("Simulated elapsed time [units]")
    for i, policy in enumerate(policies):
        rows = [r for r in data["rows"] if r["policy"] == policy and r["scenario"] == "transient"]
        ax.text(i+1, max(row["time"] for row in rows)+0.3,
                f"success={np.mean([r['success'] for r in rows]):.0%}\nmean cost={np.mean([r['cost'] for r in rows]):.2f}", ha="center", fontsize=8)
    ax.margins(y=0.3)
    footer(fig, "Includes failed jobs; shorter failed jobs are not faster successful jobs. Permanent permission and invalid-argument controls execute one call and never recover; no alternate authorized strategy exists for those errors. Backoff changes timing, not independent success draws.")
    png(fig, config, "retry_latency_distribution.png"); plt.close(fig)
    return {key: value for key, value in data.items() if key != "demos"}


def visualize_checkpoints(config: RenderConfig) -> dict:
    runs, rows, effects = checkpoint_study(config.output / "state")
    before, resumed, restarted = runs
    fig, axes = figure("Resume the persisted execution ledger", "SQLite snapshot after two completed tasks; application restart restores valid outputs and consumed resource counters.")
    ax = axes[0]
    events = [e for e in resumed.events if e.kind in {"start", "succeeded", "checkpoint", "restored", "goal_validated"}]
    def draw(event):
        timeline(ax, resumed, event.time, title=f"{event.kind} · t={event.time:g} · calls={event.metrics['tool_calls']} · reused={event.metrics['reused']}")
        ax.axvline(before.time, color=PALETTE[3], linestyle=":", label="Interruption / restart")
        ax.legend()
    footer(fig, "Synthetic cooperative interruption, no OS kill. Checkpoints persist at the configured completion frequency; receiver effects need independent deduplication. Restore time and storage overhead are excluded from simulated latency.")
    gif(fig, draw, events, config, "checkpoint_recovery.gif"); plt.close(fig)
    comparison_plot(rows, config, "restart_vs_resume.png", "Repeated work after interruption", ("total_calls", "total_cost", "total_time"))
    fig, axes = figure("Checkpointing alone cannot deduplicate an external effect", "The simulated receiving system commits before the worker can save completion.", columns=2)
    phases = [(mode, event) for mode, demo in enumerate(effects) for event in demo["events"]]
    def draw(index):
        for mode, (ax, demo) in enumerate(zip(axes, effects)):
            available = [event for m, event in phases[:index+1] if m == mode]
            event = available[-1] if available else {"effects": 0, "phase": "not started", "worker_completion_saved": False}
            ax.clear(); ax.bar(["Observable report writes"], [event["effects"]], color=PALETTE[mode*2]); ax.set_ylim(0, 2.5)
            ax.set_title("Stable-key deduplication" if mode else "No receiver deduplication")
            ax.text(0, 2.15, textwrap.fill(event["phase"], 28), ha="center")
            ax.set_ylabel("Persisted receiving-system effects [count]")
            ax.text(0, 1.8, f"Worker completion saved: {event['worker_completion_saved']}", ha="center", fontsize=9)
    footer(fig, "Actual local SQLite inserts, simulated remote receiver. Unique business-operation key + receiver transaction prevents the second observable write in this fixture; no general exactly-once guarantee is claimed.")
    gif(fig, draw, list(range(len(phases))), config, "idempotency_demonstration.gif"); plt.close(fig)
    return {"rows": rows, "effects": effects, "resumed_events": [asdict(e) for e in resumed.events]}


def visualize_tradeoffs(config: RenderConfig) -> dict:
    data = tradeoff_study(config.tradeoff_trials, config.seed)
    rows = data["rows"]
    custom = [[r["workers"], r["max_retries"], r["max_replans"], r["quality"], r["risk"], r["pareto"]] for r in rows]
    fig = go.Figure(go.Scatter3d(x=[r["cost"] for r in rows], y=[r["latency"] for r in rows], z=[r["reliability"] for r in rows],
        mode="markers", customdata=custom, marker=dict(size=[10 if r["pareto"] else 6 for r in rows],
        color=[r["quality"] for r in rows], colorscale="Viridis", colorbar=dict(title="Evidence coverage")),
        hovertemplate="cost=%{x:.3f}<br>latency=%{y:.3f}<br>reliability=%{z:.3f}<br>workers=%{customdata[0]}<br>retries=%{customdata[1]}<br>replans=%{customdata[2]}<br>coverage=%{customdata[3]:.3f}<br>failure exposure=%{customdata[4]:.3f}<br>Pareto=%{customdata[5]}<extra></extra>"))
    fig.update_layout(title="Synthetic candidate plans: cost, latency and empirical reliability",
                      scene=dict(xaxis_title="Mean cost [units]", yaxis_title="Mean time [units]", zaxis_title="Empirical goal success"))
    controls = ''.join(f'<label>{label} <input id="{key}" type="number" min="0" step="0.1" value="{value}"></label>'
        for key, label, value in (("lc", "Cost weight", .3), ("lt", "Time weight", .2), ("lr", "Risk weight", .1),
                                  ("mc", "Maximum mean cost", 20), ("mt", "Maximum mean time", 40)))
    controls += '<button id="apply">Apply constraints and weights</button><p id="selection" role="status"></p>'
    script = 'const rows='+json.dumps(rows)+';'+"""
    function apply(){
      const ids=['lc','lt','lr','mc','mt'], v=ids.map(id=>Number(document.getElementById(id).value));
      if(v.some(x=>!Number.isFinite(x)||x<0)){document.getElementById('selection').textContent='Use finite, nonnegative values.';return;}
      const feasible=rows.map(r=>r.cost<=v[3]&&r.latency<=v[4]);
      const scores=rows.map((r,i)=>feasible[i]?r.quality-v[0]*r.cost/20-v[1]*r.latency/40-v[2]*r.risk:-Infinity);
      const best=Math.max(...scores), index=scores.indexOf(best);
      Plotly.restyle('planning-plot',{'marker.color':[rows.map((r,i)=>!feasible[i]?'#788391':i===index?'#ffae57':r.pareto?'#52da9a':'#46b5ff')], 'marker.size':[rows.map((r,i)=>i===index?14:r.pareto?10:6)], 'marker.showscale':false});
      document.getElementById('selection').textContent=Number.isFinite(best)?`Feasible ${feasible.filter(Boolean).length}/${rows.length}; best utility ${best.toFixed(3)}: W=${rows[index].workers}, retries=${rows[index].max_retries}, replans=${rows[index].max_replans}. Orange=selected, green=Pareto, blue=dominated, gray=infeasible.`:'No feasible plan; utility cannot override hard constraints.';
    }
    document.getElementById('apply').addEventListener('click',apply);apply();
    """
    write_html(fig, config.output / "planning_tradeoff_surface.html",
        "18 explicit worker/retry/replan configurations; paired seeds. Quality = fraction of active tasks with sufficient valid evidence; risk = fraction of jobs with a failed attempt. Both are proxies, not human quality or harm. Cost/20 and latency/40 are fixed unit conversions, not sample min-max scales. Constraints here bound candidate means, not every trajectory. Pareto minimizes cost/time and maximizes empirical success; sampling uncertainty may change dominance.",
        controls=controls, script=script)
    fig, axes = figure("Pareto efficiency depends on the chosen objectives", f"{config.tradeoff_trials} seeded jobs per candidate; Pareto objectives: minimum mean cost/time, maximum empirical success.")
    ax = axes[0]
    for efficient, marker, label in ((False, "x", "Dominated"), (True, "o", "Pareto-efficient")):
        selected = [r for r in rows if r["pareto"] == efficient]
        ax.scatter([r["cost"] for r in selected], [r["latency"] for r in selected],
                   c=[r["reliability"] for r in selected], cmap="viridis", vmin=0, vmax=1,
                   marker=marker, s=110, label=label)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1)); fig.colorbar(sm, ax=ax, label="Empirical goal success")
    ax.set(xlabel="Mean simulated cost [units]", ylabel="Mean simulated time [units]"); ax.legend()
    footer(fig, "All trajectories included, even failed jobs. Reliability uses pointwise Wilson intervals in run data. Low latency can reflect early failure. Utility weights trade normalized quantities; infeasible candidates remain rejected.")
    png(fig, config, "pareto_frontier.png"); plt.close(fig)
    return data


GROUPS = {"decomposition": visualize_decomposition, "scheduling": visualize_scheduling,
          "replanning": visualize_replanning, "architectures": visualize_architectures,
          "reliability": visualize_reliability, "surfaces": visualize_surfaces,
          "retries": visualize_retries, "checkpoints": visualize_checkpoints, "tradeoffs": visualize_tradeoffs}
CORE = ("decomposition", "scheduling", "replanning", "reliability")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=tuple(GROUPS))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-gif", action="store_true")
    parser.add_argument("--seed", type=int, default=92)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--policy-trials", type=int, default=200)
    parser.add_argument("--tradeoff-trials", type=int, default=100)
    args = parser.parse_args()
    if args.all and args.scenario:
        parser.error("choose --all or --scenario")
    if args.seed < 0 or min(args.trials, args.policy_trials, args.tradeoff_trials) < 1:
        parser.error("seed must be nonnegative and trials positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path(__file__).parent / "outputs" / stamp
    # New directories avoid overwriting historical runs or reviewed preview assets.
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    config = RenderConfig(output, args.quick, args.trials, args.policy_trials,
                          args.tradeoff_trials, args.seed, args.skip_gif)
    selected = tuple(GROUPS) if args.all else (args.scenario,) if args.scenario else CORE
    results = {}
    for name in selected:
        print(f"Generating {name}...", flush=True)
        results[name] = GROUPS[name](config)
    (output / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 92 outputs</title><body style="background:#101722;color:white;font:18px system-ui"><h1>Day 92 generated artifacts</h1><p>Synthetic educational models; author review required.</p><ul>'+''.join('<li><a style="color:#46b5ff" href="'+html.escape(p.name)+'">'+html.escape(p.name)+'</a></li>' for p in sorted(output.iterdir()) if p.suffix in {".png", ".gif", ".html"})+'</ul></body></html>', encoding="utf-8")
    write_record(output / "run.json", {"configuration": {**asdict(config), "output": str(output)},
                                      "groups": selected, "studies": results})
    print(f"Generated {len(selected)} groups in {output}", flush=True)


if __name__ == "__main__":
    main()
