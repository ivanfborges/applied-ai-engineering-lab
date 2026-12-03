"""Eleven offline teaching groups. All observations are synthetic or mathematical."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import PIL
import plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from example import INITIAL, SOURCE, evaluate, make_reviser
from lab_simulation import (
    COLORS, CostModel, analytical_correctness, correctness_surface, cost_study,
    deterministic_runs, episode_rows, evaluator_study, monte_carlo_study,
    pareto_mask, proxy_study, run_reflection, simulate_correctness,
    summarize_policies, validation_dimensions,
)

BG, PANEL, FG, MUTED = "#101923", "#172533", "#edf3f8", "#b6c5d3"
PALETTE = [COLORS[k] for k in ("generation", "baseline", "revision", "failure", "evaluation", "success")]
GROUPS = ("execution", "quality", "probability", "surfaces", "monte-carlo",
          "state", "cycles", "cost", "evaluation", "proxy", "policies")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "text.color": FG,
                    "axes.labelcolor": FG, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                    "ytick.color": MUTED, "grid.color": "#35475a", "font.size": 10,
                    "axes.titleweight": "bold", "savefig.facecolor": BG})


@dataclass(frozen=True)
class Config:
    output: Path
    seed: int = 42
    quick: bool = False
    show: bool = False

    @property
    def tasks(self) -> int:
        return 60 if self.quick else 250

    @property
    def seeds(self) -> int:
        return 4 if self.quick else 12

    def path(self, kind: str, name: str) -> Path:
        path = self.output / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def setup(fig, title: str, subtitle: str) -> None:
    fig.clear()
    fig.suptitle(title, x=0.055, y=0.975, ha="left", fontsize=18, weight="bold")
    fig.text(0.055, 0.918, subtitle, fontsize=10, color=MUTED)
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.09, right=0.95, wspace=0.35, hspace=0.55)


def footer(fig, text: str) -> None:
    fig.text(0.055, 0.04, textwrap.fill(text, 150), fontsize=9, color=MUTED)


def style(ax, xlabel: str = "Revision", ylabel: str = "Quality") -> None:
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.35)


def export_scene(config: Config, name: str, draw, frames: int, *, gif: bool = True) -> None:
    """Save a high-resolution still and a bounded Pillow animation, no FFmpeg."""
    fig = plt.figure(figsize=(12, 7))
    draw(fig, frames - 1)
    fig.savefig(config.path("figures", name + ".png"), dpi=160)
    if gif:
        indices = list(range(frames))
        movie = animation.FuncAnimation(fig, lambda i: draw(fig, i), frames=indices,
                                        interval=650, repeat=True, cache_frame_data=False)
        movie.save(config.path("animations", name + ".gif"),
                   writer=animation.PillowWriter(fps=1.5), dpi=85)
    if config.show:
        from PIL import Image
        Image.open(config.path("figures", name + ".png")).show()
    plt.close(fig)


def save_plotly(config: Config, name: str, fig, *, controls: str = "", script: str = "") -> None:
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
                      font=dict(family="Arial", size=14), margin=dict(t=95, b=90),
                      height=760)
    for menu in fig.layout.updatemenus:
        menu.update(bgcolor=PANEL, bordercolor=MUTED, font=dict(color=FG), showactive=False)
    document = fig.to_html(include_plotlyjs=True, full_html=True, auto_play=False,
                           div_id="lab-plot", post_script=script,
                           config=dict(responsive=True, displaylogo=False))
    banner = ('<style>body{background:#101923;color:#edf3f8;font:16px Arial;margin:18px}'
              'label{margin-right:24px}input,select{margin:10px}a{color:#62b5ff}</style>'
              '<p>Synthetic educational lab · Offline · Author review required</p>' + controls)
    document = document.replace("<body>", "<body>" + banner)
    config.path("interactive", name).write_text(document, encoding="utf-8")


def flatten_runs(runs: dict) -> pd.DataFrame:
    return pd.DataFrame([dict(strategy=label, **{k: json.dumps(v) if isinstance(v, (dict, list)) else v
                          for k, v in row.items()})
                         for label, run in runs.items() for row in run["history"]])


def execution(config: Config) -> None:
    run = run_reflection(INITIAL, evaluate, make_reviser("guided"))
    stages = [(0, "Input task"), (0, "Generator"), (0, "Candidate"),
              (0, "Evaluator"), (0, "Critic"), (0, "Feedback"), (0, "Controller"),
              (1, "Reviser"), (1, "Candidate"), (1, "Evaluator"), (1, "Critic"),
              (1, "Feedback"), (1, "Controller"), (2, "Reviser"), (2, "Candidate"),
              (2, "Evaluator"), (2, "Controller"), (2, "Accepted")]
    positions = {"Input task": (1.5, 9), "Generator": (4.5, 9), "Candidate": (7.5, 9),
                 "Evaluator": (7.5, 6), "Critic": (4.5, 6), "Feedback": (1.5, 6),
                 "Reviser": (1.5, 3), "Controller": (4.5, 3), "Accepted": (7.5, 3)}

    def draw(fig, frame):
        t, active = stages[frame]
        row = run["history"][t]
        setup(fig, "Reflection is controlled feedback", "Invoice extraction · known source · targeted repair · no repeated generation")
        left, right = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
        left.set(xlim=(0, 9), ylim=(1.6, 10))
        left.axis("off")
        edges = [("Input task", "Generator"), ("Generator", "Candidate"),
                 ("Candidate", "Evaluator"), ("Evaluator", "Critic"), ("Critic", "Feedback"),
                 ("Feedback", "Controller"), ("Controller", "Reviser"),
                 ("Reviser", "Candidate"), ("Controller", "Accepted")]
        for a, b in edges:
            left.annotate("", xy=positions[b], xytext=positions[a],
                          arrowprops=dict(arrowstyle="->", color="#496175", alpha=0.65,
                                          shrinkA=35, shrinkB=35, connectionstyle="arc3,rad=0.08"))
        for name, (x, y) in positions.items():
            category = "evaluation" if name in ("Evaluator", "Critic", "Feedback") else (
                "success" if name == "Accepted" else "revision" if name in ("Reviser", "Controller") else "generation")
            color = COLORS[category] if name == active else COLORS["baseline"]
            left.add_patch(FancyBboxPatch((x-1.1, y-.36), 2.2, .72, boxstyle="round,pad=0.05",
                                          facecolor=color if name == active else PANEL,
                                          edgecolor=color, linewidth=2))
            left.text(x, y, name, ha="center", va="center", fontsize=10,
                      color=BG if name == active else FG, weight="bold")
        if frame:
            previous = positions[stages[frame-1][1]]
            current = positions[active]
            left.scatter([(previous[0]+current[0])/2], [(previous[1]+current[1])/2],
                         s=100, color=COLORS["success"] if t == 2 else COLORS["revision"], zorder=5)
        right.axis("off")
        c = row["candidate"]
        fields = f"Quantity: {c['quantity']}\nUnit price: {c['unit_price_cents']/100:.2f}\nTotal: {c['total_cents']/100:.2f}\nCurrency: {c['currency'] or 'null'}"
        errors = "\n".join(row["errors"]) or "none — all four checks pass"
        if active == "Feedback":
            field = row["errors"][0]
            feedback_text = f"Repair: {field}\nExpected: {SOURCE.expected()[field]}\nPreserve other fields"
        else:
            feedback_text = "Validate → critique → revise → validate"
        right.text(0, .98, "AUTHORITATIVE SOURCE\n3 × 120.00 = 360.00 BRL", va="top", color=COLORS["generation"])
        right.text(0, .80, "CURRENT CANDIDATE\n" + fields, va="top", linespacing=1.5)
        right.text(0, .43, f"Score: {row['score']:.2f}  |  Revisions: {t}/5\nErrors: {errors}", va="top", linespacing=1.4)
        right.text(0, .20, feedback_text, va="top", fontsize=10, color=COLORS["evaluation"])
        right.text(0, .02, f"Active: {active}  |  Decision: {row['decision']}", fontsize=10, color=COLORS["success"] if t == 2 else COLORS["revision"])
        footer(fig, "Four source-bound checks. Initial evaluator detects both defects; critique addresses one per revision. Counts and values come from the execution trace.")
    export_scene(config, "reflection_execution_loop", draw, len(stages))


def quality(config: Config) -> None:
    runs = deterministic_runs()
    runs["Bounded oscillation"] = run_reflection(INITIAL, evaluate, make_reviser("oscillating"))
    flatten_runs(runs).to_csv(config.path("experiments", "quality_trajectories.csv"), index=False)
    def draw(fig, frame):
        setup(fig, "Later candidates need not be better", "Five policy families + bounded oscillation control · actual transformations and stopping decisions")
        ax, text = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.8, 1]))
        ax.axhline(1, color=COLORS["success"], ls=":", label="Acceptance threshold")
        for i, (label, result) in enumerate(runs.items()):
            history = result["history"][:frame+1]
            x = [r["iteration"] for r in history]
            y = [r["score"] for r in history]
            color = PALETTE[i % len(PALETTE)]
            ax.plot(x, y, "o-", color=color, lw=2, label=label)
            ax.plot(x, [r["best_score"] for r in history], "--", color=color, alpha=.5)
            for j in range(1, len(y)):
                if y[j] < y[j-1]:
                    ax.scatter(x[j], y[j], marker="v", color=COLORS["failure"], s=100, zorder=5)
            if frame >= result["revisions"]:
                ax.scatter(x[-1], y[-1], marker="X" if not result["accepted"] else "*", s=160,
                           color=color, edgecolors=BG, zorder=4)
        ax.set(xlim=(-.15, 5.2), ylim=(-.08, 1.12))
        style(ax)
        ax.legend(fontsize=8, loc="lower left", ncol=2)
        text.axis("off")
        details = []
        for label, result in runs.items():
            r = result["history"][min(frame, result["revisions"])]
            details.append(f"{label}: Q={r['score']:.2f}; best={r['best_score']:.2f}\n"
                           f"{r['decision']} · errors: {', '.join(r['errors']) or 'none'}")
        text.text(0, 1, "\n\n".join(details), va="top", fontsize=8.5, wrap=True)
        footer(fig, "Solid: latest quality. Dashed: best observed quality. Red triangles: regression. End markers stop at actual termination; no artificial continuation.")
    export_scene(config, "quality_trajectories", draw, 6)


REGIMES = (("High correction / low regression", .2, .6, .05),
           ("Low correction / high regression", .7, .05, .6),
           ("Balanced", .2, .25, .25), ("No change", .6, 0, 0),
           ("High initial quality degrades", .95, .2, .3),
           ("Oscillation: fixed point not reached", 1., 1., 1.))


def probability_group(config: Config) -> None:
    def draw(fig, frame):
        setup(fig, "Correction competes with regression", "Exact binary-state recurrence · forced revision · fixed probabilities, not measured LLM behavior")
        axes = fig.subplots(2, 3).ravel()
        for ax, (label, p0, a, b) in zip(axes, REGIMES):
            values = analytical_correctness(p0, a, b, 12)
            x = np.arange(min(frame+1, len(values)))
            ax.plot(x, values[:len(x)], "o-", color=COLORS["generation"], ms=3)
            if a+b:
                ax.axhline(a/(a+b), color=COLORS["evaluation"], ls="--", lw=1)
            for j in range(1, len(x)):
                ax.scatter(j, values[j], color=COLORS["success"] if values[j] > values[j-1] else COLORS["failure"] if values[j] < values[j-1] else MUTED, s=15)
            ax.set(title=label, ylim=(-.05, 1.05), xlim=(0, 12))
            ax.set_title(label, fontsize=10)
            ax.text(.03, .07, f"p0={p0:g}  a={a:g}  b={b:g}", transform=ax.transAxes, fontsize=8)
            style(ax, "Iteration", "P(correct)")
        footer(fig, "p(t+1)=a+(1-a-b)p(t). Green: increase; red: decrease; purple dashed: fixed point when defined. a=b=0 stays fixed; a=b=1 alternates.")
    export_scene(config, "correctness_convergence", draw, 13)


def surfaces(config: Config) -> None:
    a, b, z = correctness_surface(.7, 5)
    fig = go.Figure(go.Surface(x=a, y=b, z=z, colorscale="Blues", cmin=0, cmax=1,
                              colorbar=dict(title="P(correct)"),
                              hovertemplate="a=%{x:.2f}<br>b=%{y:.2f}<br>P=%{z:.4f}<extra></extra>"))
    fig.update_layout(title="Finite-iteration correctness · actual recurrence",
                      scene=dict(xaxis_title="Correction a", yaxis_title="Regression b", zaxis_title="P(correct)", zaxis_range=[0, 1]))
    controls = '<label>Initial correctness <input id="p0" type="range" min="0" max="1" step="0.05" value="0.7"><output id="p-value">0.70</output></label><label>Iterations <input id="steps" type="range" min="0" max="20" step="1" value="5"><output id="t-value">5</output></label>'
    script = """
const p=document.getElementById('p0'), t=document.getElementById('steps');
function updateSurface(){let p0=Number(p.value), T=Number(t.value), z=[];
 for(let j=0;j<31;j++){let row=[]; for(let i=0;i<31;i++){
 let a=i/30,b=j/30,q=p0; for(let k=0;k<T;k++)q=(1-q)*a+q*(1-b);row.push(q);}z.push(row);}
 document.getElementById('p-value').textContent=p0.toFixed(2);
 document.getElementById('t-value').textContent=T;
 Plotly.restyle('lab-plot',{z:[z]},[0]);}
p.addEventListener('input',updateSurface);t.addEventListener('input',updateSurface);
"""
    save_plotly(config, "correction_regression_surface.html", fig, controls=controls, script=script)
    marginal = a * (1-.7) - b * .7
    fig = go.Figure([go.Surface(x=a, y=b, z=marginal, colorscale=[[0, COLORS["failure"]], [.5, "#e8edf2"], [1, COLORS["success"]]], cmin=-1, cmax=1,
                               hovertemplate="a=%{x:.2f}<br>b=%{y:.2f}<br>Δp=%{z:.4f}<extra></extra>"),
                     go.Surface(x=a, y=b, z=np.zeros_like(a), opacity=.25, showscale=False, colorscale=[[0, "gray"], [1, "gray"]])])
    fig.update_layout(title="One-step marginal improvement · green positive / red negative",
                      scene=dict(xaxis_title="Correction a", yaxis_title="Regression b", zaxis_title="Delta P"))
    control = '<label>Initial correctness <input id="marginal-p" type="range" min="0" max="1" step="0.05" value="0.7"><output id="marginal-value">0.70</output></label>'
    script = """document.getElementById('marginal-p').addEventListener('input',function(){
let p=Number(this.value),z=[];for(let j=0;j<31;j++){let row=[];for(let i=0;i<31;i++)row.push(i/30*(1-p)-j/30*p);z.push(row);}
document.getElementById('marginal-value').textContent=p.toFixed(2);Plotly.restyle('lab-plot',{z:[z]},[0]);});"""
    save_plotly(config, "marginal_improvement_surface.html", fig, controls=control, script=script)
    def heat(fig, _):
        setup(fig, "A fixed point is not a convergence guarantee", "p* = a / (a+b) · white origin is undefined · a=b=1 can oscillate indefinitely")
        ax = fig.subplots()
        fixed = np.divide(a, a+b, out=np.full_like(a, np.nan), where=a+b != 0)
        artist = ax.pcolormesh(a, b, np.ma.masked_invalid(fixed), cmap="viridis", vmin=0, vmax=1, shading="auto")
        ax.set_facecolor("white")
        fig.colorbar(artist, ax=ax, label="Fixed-point correctness")
        ax.annotate("Undefined: a=b=0", xy=(0, 0), xytext=(.15, .13), arrowprops=dict(color=FG, arrowstyle="->"))
        style(ax, "Correction probability a", "Regression probability b")
        footer(fig, "Finite-horizon behavior depends on p0 and T. A negative multiplier gives oscillation; the a=b=1 boundary does not converge unless p0=0.5.")
    export_scene(config, "fixed_point_heatmap", heat, 1, gif=False)
    def preview(fig, _):
        setup(fig, "Finite-iteration correction–regression surface", "p0=0.70 · T=5 · all heights calculated using the recurrence")
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(a, b, z, cmap="Blues", vmin=0, vmax=1, alpha=.95)
        ax.set(xlabel="Correction a", ylabel="Regression b", zlabel="P(correct)", zlim=(0, 1))
        ax.view_init(25, -130)
        footer(fig, "Offline HTML allows changing initial correctness and horizon, rotating, zooming and inspecting the exact recurrence surface. No LLM measurement.")
    export_scene(config, "correction_regression_surface_preview", preview, 1, gif=False)


def monte_carlo(config: Config) -> None:
    data = monte_carlo_study(config.seed, (100, 1000, 10000), config.seeds)
    data.to_csv(config.path("experiments", "monte_carlo_results.csv"), index=False)
    states = simulate_correctness(.7, .3, .1, 12, 100, config.seed)
    exact = analytical_correctness(.7, .3, .1, 12)
    def draw(fig, frame):
        setup(fig, "Monte Carlo follows the transition model", "100 particles shown · a=0.3, b=0.1, p0=0.7 · simultaneous updates from previous state")
        grid, ax = fig.subplots(1, 2)
        from matplotlib.colors import ListedColormap
        grid.imshow(states[frame].reshape(10, 10), cmap=ListedColormap([COLORS["failure"], COLORS["success"]]), vmin=0, vmax=1)
        grid.set_title(f"Iteration {frame} · green correct / red incorrect")
        grid.set(xticks=[], yticks=[])
        ax.plot(np.arange(frame+1), exact[:frame+1], color=COLORS["generation"], label="Analytical")
        ax.plot(np.arange(frame+1), states.mean(axis=1)[:frame+1], "o-", color=COLORS["success"], label="This 100-particle run")
        multiple = data[data.population == 100].pivot(index="iteration", columns="seed", values="empirical")
        ax.fill_between(np.arange(frame+1), multiple.min(axis=1).to_numpy()[:frame+1], multiple.max(axis=1).to_numpy()[:frame+1], alpha=.2, color=COLORS["evaluation"], label="Min–max across seeds")
        ax.set(xlim=(0, 12), ylim=(.4, 1))
        style(ax, "Forced revision", "P(correct)")
        ax.legend(fontsize=8)
        footer(fig, "The band describes variability across seeded synthetic runs. It is not uncertainty about an LLM's ability to self-correct. Particle count does not encode real tasks.")
    export_scene(config, "monte_carlo_reflection", draw, 13)
    def validation(fig, _):
        setup(fig, "Approximation error shrinks with population in expectation", f"Actual errors from {config.seeds} seeds at N=100, 1,000, 10,000 · sampling noise remains")
        ax, right = fig.subplots(1, 2)
        for color, (population, part) in zip(PALETTE, data.groupby("population")):
            agg = part.groupby("iteration").empirical.agg(["mean", "std"])
            ax.plot(agg.index, agg["mean"], color=color, label=f"N={population:,}")
            ax.fill_between(agg.index, agg["mean"]-agg["std"], agg["mean"]+agg["std"], alpha=.15, color=color)
            error = part.groupby("iteration").absolute_error.mean()
            right.plot(error.index, error, "o-", color=color, label=f"N={population:,}")
        ax.plot(np.arange(13), exact, "--", color=FG, label="Analytical")
        style(ax, "Iteration", "Mean ± one across-seed SD")
        style(right, "Iteration", "Mean absolute approximation error")
        ax.legend(fontsize=8)
        right.legend(fontsize=8)
        footer(fig, "Exact probabilities versus independent finite-population simulations. Standard deviation across runs is a variability summary, not a confidence interval about real-world behavior.")
    export_scene(config, "monte_carlo_validation", validation, 1, gif=False)


def state_space(config: Config) -> None:
    runs = deterministic_runs()
    runs["Bounded oscillation"] = run_reflection(INITIAL, evaluate, make_reviser("oscillating"))
    def traces(t):
        result = []
        for i, (label, run) in enumerate(runs.items()):
            history = run["history"][:t+1]
            coords = np.array([validation_dimensions(row["candidate"]) for row in history])
            hover = [f"{label}<br>iteration={r['iteration']}<br>quality={r['score']:.2f}<br>errors={r['error_signature']}<br>decision={r['decision']}<br>repeated={r['repeated']}" for r in history]
            symbols = ["circle-open" if j == 0 else "diamond" if row["score"] == run["best_score"] else "x" if row["repeated"] or row["decision"] != "revise" else "circle" for j, row in enumerate(history)]
            result.append(go.Scatter3d(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                                       mode="lines+markers", name=label,
                                       line=dict(color=PALETTE[i], width=5),
                                       marker=dict(size=6, symbol=symbols, color=PALETTE[i]),
                                       text=hover, hovertemplate="%{text}<br>factual=%{x:.3f}<br>complete=%{y:.3f}<br>numeric=%{z:.3f}<extra></extra>"))
        return result
    corners = np.array([[x, y, z] for x in (.99, 1) for y in (.99, 1) for z in (.99, 1)])
    region = go.Mesh3d(x=corners[:, 0], y=corners[:, 1], z=corners[:, 2], opacity=.25,
                        color=COLORS["success"], alphahull=0, name="Acceptance (discrete endpoint)",
                        hovertemplate="All four checks pass at (1,1,1)<extra></extra>")
    fig = go.Figure([*traces(0), region])
    fig.frames = [go.Frame(name=str(t), data=traces(t), traces=list(range(len(runs)))) for t in range(6)]
    fig.update_layout(title="Validation state space · constructed checks, not embeddings",
                      scene=dict(xaxis=dict(title="Factual fidelity", range=[-.05, 1.08]),
                                 yaxis=dict(title="Completeness", range=[-.05, 1.08]),
                                 zaxis=dict(title="Numerical consistency", range=[-.05, 1.08])),
                      updatemenus=[dict(type="buttons", buttons=[dict(label="Play", method="animate", args=[None, {"frame": {"duration": 800}, "fromcurrent": True}]),
                                                                             dict(label="Pause", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0}}])])],
                      sliders=[dict(steps=[dict(label=str(t), method="animate", args=[[str(t)], {"mode": "immediate", "frame": {"duration": 0}}]) for t in range(6)], currentvalue=dict(prefix="Revision: "))])
    save_plotly(config, "agent_state_space_3d.html", fig,
                controls="<p>Initial: open circle; best: diamond; rejected/repeated: x; intermediate: circle. Acceptance volume is a display tolerance around the sole attainable accepted point (1,1,1).</p>")
    def draw(fig, frame):
        setup(fig, "Candidate validation state space", "Factual = three source fields · completeness = four present fields · numeric = source total")
        ax = fig.add_subplot(111, projection="3d")
        for i, (label, run) in enumerate(runs.items()):
            history = run["history"][:frame+1]
            coords = np.array([validation_dimensions(row["candidate"]) for row in history])
            ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], "o-", color=PALETTE[i], label=label, ms=4)
            ax.scatter(*coords[-1], s=80, marker="*" if history[-1]["decision"] == "accepted" else "x", color=PALETTE[i])
        ax.scatter(1, 1, 1, color=COLORS["success"], s=160, marker="*", label="Accepted endpoint")
        ax.set(xlabel="Factual fidelity", ylabel="Completeness", zlabel="Numerical consistency",
               xlim=(-.05, 1.1), ylim=(-.05, 1.1), zlim=(-.05, 1.1))
        ax.view_init(25, -55)
        ax.legend(loc="upper left", bbox_to_anchor=(-.45, 1), fontsize=8)
        footer(fig, "Chronological paths derive from actual candidates; trajectories stop when execution stops. These axes are engineered validation dimensions, not learned model activations.")
    export_scene(config, "agent_state_space", draw, 6)


def cycles(config: Config) -> None:
    initial = {**INITIAL, "total_cents": 36000}
    runs = {name: run_reflection(initial, evaluate, make_reviser("oscillating"),
                                 enhanced=enhanced, max_revisions=6, patience=5)
            for name, enhanced in (("Basic cap only", False), ("Enhanced", True))}
    flatten_runs(runs).to_csv(config.path("experiments", "controller_execution_logs.csv"), index=False)
    def draw(fig, frame):
        setup(fig, "Stop revisiting the same invalid states", "Same reviser: A=(360.00, null) ↔ B=(300.00, BRL) · four mandatory checks")
        axes = fig.subplots(1, 2)
        for ax, (label, run) in zip(axes, runs.items()):
            history = run["history"][:frame+1]
            ax.set(xlim=(-.5, 6.5), ylim=(-1.5, 2.2))
            ax.axis("off")
            ax.set_title(label, color=COLORS["revision"] if "Basic" in label else COLORS["evaluation"])
            for i, row in enumerate(history):
                y = .8 if row["candidate"]["currency"] is None else -.1
                color = COLORS["failure"] if row["repeated"] else COLORS["generation"]
                ax.scatter(i, y, s=250, color=color, zorder=3)
                ax.text(i, y, "A" if y > 0 else "B", ha="center", va="center", color=BG, weight="bold")
                ax.text(i, y+.3, f"t={i}", ha="center", fontsize=8)
                if i:
                    prev = history[i-1]
                    prev_y = .8 if prev["candidate"]["currency"] is None else -.1
                    ax.annotate("", xy=(i-.15, y), xytext=(i-1+.15, prev_y), arrowprops=dict(arrowstyle="->", color=MUTED))
            last = history[-1]
            repeats = sum(row["repeated"] for row in history)
            ax.text(-.3, 1.7, f"Evaluations: {len(history)}   Repeated visits: {repeats}", fontsize=10)
            ax.text(-.3, -1, f"Fingerprint: {last['fingerprint']}\nError signature: {last['error_signature']}\nDecision: {last['decision']}", linespacing=1.5, fontsize=9)
        footer(fig, "Expanded time graph: repeated colors mark revisits of fingerprints A/B. Basic uses 7 evaluations; enhanced uses 3. Repeated errors alone do not prove a repeated candidate.")
    export_scene(config, "cycle_detection", draw, 7)
    def comparison(fig, _):
        setup(fig, "A cycle detector saves work; it does not solve the task", "Same initial state, reviser and cap · enhanced controller escalates the unresolved attempt")
        ax, text = fig.subplots(1, 2)
        names = list(runs)
        x = np.arange(2)
        ax.bar(x-.18, [r["evaluator_calls"] for r in runs.values()], .35, label="Evaluator calls", color=COLORS["evaluation"])
        ax.bar(x+.18, [r["revisions"] for r in runs.values()], .35, label="Reviser calls", color=COLORS["revision"])
        ax.set_xticks(x, names)
        style(ax, "Controller", "Actual invocation count")
        ax.legend()
        text.axis("off")
        text.text(0, .9, "\n\n".join(f"{name}\n{r['status']} → {r['disposition']}\nBest Q={r['best_score']:.2f}; accepted={r['accepted']}\nAccepted candidate: null" for name, r in runs.items()), va="top", linespacing=1.6)
        footer(fig, "Cycle detection precedes stagnation here (patience 5). Rejection and escalation are local status values; no external human-review integration is claimed.")
    export_scene(config, "controller_comparison", comparison, 1, gif=False)


def costs(config: Config) -> None:
    runs, data = cost_study()
    final = data.sort_values("iteration").groupby("policy", sort=False).tail(1).copy()
    final["success"] = final.decision == "accepted"
    final["cost_per_success"] = np.where(final.success, final.cost, np.nan)
    final["pareto"] = pareto_mask(final.cost.to_numpy(), final.score.to_numpy())
    data.to_csv(config.path("experiments", "cost_quality_results.csv"), index=False)
    final.to_csv(config.path("experiments", "cost_policy_summary.csv"), index=False)
    selected = {name: r for name, r in runs.items() if "cap=5" in name and "oscillating" not in name}
    def draw(fig, frame):
        setup(fig, "Stop when another revision has no estimated value", "Declared estimator: initial gain prior 0.25, then last positive observed gain · V=12, λ=0.2")
        axes = fig.subplots(2, 2).ravel()
        for i, (name, run) in enumerate(selected.items()):
            h = run["history"][:frame+1]
            t = [r["iteration"] for r in h]
            q = [r["score"] for r in h]
            c = [r["cost"] for r in h]
            label = name.replace(" | cap=5 |", " /")
            color = PALETTE[i]
            axes[0].plot(t, q, "o-", color=color, label=label)
            axes[1].plot(t, c, "o-", color=color)
            axes[2].plot(t, [0]+list(np.diff(q)), "o-", color=color)
            axes[3].plot(c, q, "o-", color=color)
            if frame >= run["revisions"]:
                axes[0].annotate(run["status"], (t[-1], q[-1]), fontsize=7,
                                 xytext=(-6, 5+i*8), ha="right", textcoords="offset points", color=color)
        for ax, x, y in zip(axes, ("Revision", "Revision", "Revision", "Cumulative cost (synthetic units)"),
                             ("Quality", "Cumulative synthetic cost", "Observed marginal gain", "Quality")):
            style(ax, x, y)
        axes[0].set(ylim=(-.1, 1.3), xlim=(-.1, 5.1))
        axes[0].legend(fontsize=7, loc="lower right")
        footer(fig, "Generation=2, evaluation=0.5, revision=1.5 synthetic cost units. Sequential latency=2, 0.4, 1.3 units. Utility uses past observations only; it does not peek at future repairs.")
    export_scene(config, "cost_quality_tradeoff", draw, 6)
    def marginal(fig, _):
        setup(fig, "Utility is an assumed decision model", "Continue only when V × expected gain > incremental cost + λ × incremental latency")
        ax, right = fig.subplots(1, 2)
        for i, (name, r) in enumerate(selected.items()):
            if "utility" not in name:
                continue
            h = [row for row in r["history"] if "marginal_utility" in row]
            ax.plot([row["iteration"] for row in h], [row["marginal_utility"] for row in h], "o-", label=name.split(" |")[0], color=PALETTE[i])
            right.plot([row["iteration"] for row in r["history"]], [row["latency"] for row in r["history"]], "o-", label=name.split(" |")[0], color=PALETTE[i])
        ax.axhline(0, color=COLORS["failure"], ls="--")
        style(ax, "Decision before next revision", "Estimated marginal utility")
        style(right, "Completed revision", "Cumulative synthetic latency")
        ax.legend()
        right.legend()
        footer(fig, "Utility is evaluated only when execution is neither accepted nor otherwise terminated. Absence of a point is not zero utility; there was no continue decision.")
    export_scene(config, "marginal_utility", marginal, 1, gif=False)
    def pareto(fig, _):
        setup(fig, "Cost–quality frontier is conditional on these fixtures", "24 actual policy/configuration runs · minimize synthetic cost, maximize final source-bound quality")
        ax = fig.subplots()
        for strategy, part in final.groupby("strategy"):
            ax.scatter(part.cost, part.score, s=80, label=strategy)
        frontier = final[final.pareto].drop_duplicates(["cost", "score"]).sort_values("cost")
        ax.plot(frontier.cost, frontier.score, "--", color=COLORS["success"], label="Non-dominated configurations")
        for _, row in frontier.iterrows():
            ax.annotate(f"({row.cost:g}, {row.score:.2f})", (row.cost, row.score), xytext=(5, 9), textcoords="offset points", fontsize=9)
        style(ax, "Cumulative synthetic cost units", "Final diagnostic quality")
        ax.set_ylim(.4, 1.1)
        ax.legend()
        footer(fig, "Partial quality is diagnostic and may still be rejected. Cost per successful task is undefined (NaN in CSV) for policies with zero successes. No real API prices or wall-clock latency.")
    export_scene(config, "policy_pareto_frontier", pareto, 1, gif=False)


def evaluation(config: Config) -> None:
    grid = (0., .1, .3, .5) if config.quick else (0., .05, .1, .2, .3, .5)
    data = evaluator_study(config.seed, config.tasks, config.seeds, grid)
    data.to_csv(config.path("experiments", "evaluator_reliability_results.csv"), index=False)
    metrics = (("success", "True accepted success / all tasks"),
               ("false_accept_all", "False acceptance / all tasks"),
               ("unnecessary", "Unnecessary revision / initially correct"),
               ("regression", "Regression / initially correct"),
               ("revisions", "Mean revisions / all tasks"),
               ("false_accept_incorrect", "False acceptance / final incorrect"))
    noisy = data[data.policy == "noisy"]
    def draw(fig, _):
        setup(fig, "Evaluator errors change acceptance and revision behavior", f"{config.tasks} tasks × {config.seeds} paired seeds per cell · generic noisy feedback + uninformed field proposals")
        axes = fig.subplots(2, 3).ravel()
        for ax, (key, label) in zip(axes, metrics):
            values = noisy.pivot(index="fnr", columns="fpr", values=key)
            image = ax.imshow(values, origin="lower", cmap="Purples", vmin=0, vmax=5 if key == "revisions" else 1)
            ax.set_title(label, fontsize=9)
            ax.set_xticks(range(len(grid)), [f"{v:g}" for v in grid])
            ax.set_yticks(range(len(grid)), [f"{v:g}" for v in grid])
            ax.set(xlabel="False-positive probability", ylabel="False-negative probability")
            for j in range(len(grid)):
                for i in range(len(grid)):
                    v = values.iloc[j, i]
                    ax.text(i, j, "—" if pd.isna(v) else f"{v:.2f}", ha="center", va="center", color="white" if v > (.5 if key != "revisions" else 2.5) else "#241534", fontsize=8)
            fig.colorbar(image, ax=ax, shrink=.8)
        footer(fig, "Synthetic channel: FPR=P(accept | incorrect), FNR=P(reject | correct). Audit is post-execution. Source-bound deterministic control is in CSV/HTML; rates do not represent any LLM.")
    export_scene(config, "evaluator_reliability_heatmaps", draw, 1, gif=False)
    first = noisy.pivot(index="fnr", columns="fpr", values="success")
    fig = go.Figure(go.Heatmap(x=grid, y=grid, z=first, zmin=0, zmax=1, colorscale="Purples",
                              hovertemplate="FPR=%{x}<br>FNR=%{y}<br>metric=%{z:.4f}<extra></extra>"))
    buttons = []
    for policy in ("noisy", "independent"):
        for key, label in metrics:
            matrix = data[data.policy == policy].pivot(index="fnr", columns="fpr", values=key).to_numpy()
            buttons.append(dict(label=f"{policy}: {label}", method="update",
                                args=[{"z": [matrix], "zmax": [5 if key == "revisions" else 1]},
                                      {"title.text": f"{policy} · {label}"}]))
    fig.update_layout(title="noisy · True accepted success / all tasks", xaxis_title="False-positive probability", yaxis_title="False-negative probability",
                      updatemenus=[dict(buttons=buttons, y=1.22, x=0)])
    save_plotly(config, "evaluator_reliability_dashboard.html", fig,
                controls="<p>Independent: exact source gate, returning only a correctness bit. Noisy: same bit with simulated FPR/FNR. Both use identical random field proposals and enhanced stopping. Source checks are confined to the simulated channel and post-execution audit; no defect locations or reference values enter the proposals.</p>")


def proxy(config: Config) -> None:
    data = proxy_study()
    data.to_csv(config.path("experiments", "proxy_optimization_results.csv"), index=False)
    def draw(fig, frame):
        setup(fig, "Optimizing a biased evaluator can reward the wrong thing", "Proxy: 40% length + 40% formatting + 15% claimed citations + 5% factual accuracy")
        axes = fig.subplots(2, 2).ravel()
        for i, (name, part) in enumerate(data.groupby("strategy", sort=False)):
            part = part[part.iteration <= frame]
            color = COLORS["failure"] if i == 0 else COLORS["success"]
            for ax, key, label in zip(axes, ("proxy", "true_quality", "length", "invalid_citations"),
                                      ("Proxy evaluator score", "True audited quality", "Response length (synthetic words)", "Invalid claimed citations")):
                ax.plot(part.iteration, part[key], "o-", color=color, label=name)
                style(ax, "Revision", label)
        axes[0].set_ylim(0, 1.05)
        axes[1].set_ylim(0, 1.05)
        axes[0].legend(fontsize=8)
        footer(fig, "Ground truth: 60% factual accuracy + 40% citation validity. Unsupported facts and citations are explicitly constructed. This is reward hacking in a toy objective, not observed LLM behavior.")
    export_scene(config, "proxy_score_vs_true_quality", draw, 7)
    export_scene(config, "proxy_optimization", draw, 7, gif=False)


def policies(config: Config) -> None:
    data = episode_rows(config.seed, config.tasks, config.seeds)
    data.to_csv(config.path("experiments", "reflection_policy_results.csv"), index=False)
    summary = summarize_policies(data)
    summary.to_csv(config.path("experiments", "reflection_policy_summary.csv"), index=False)
    termination = pd.crosstab(data.policy, data.status, normalize="index")
    termination.to_csv(config.path("experiments", "policy_termination_distribution.csv"))
    metrics = (("success", "True accepted success / all tasks"), ("correction", "Correction / initially incorrect"),
               ("regression", "Regression / initially correct"), ("false_accept_all", "False acceptance / all tasks"),
               ("revisions", "Mean revisions"), ("evaluations", "Mean evaluator calls"),
               ("cost", "Mean synthetic cost"), ("latency_p95", "P95 synthetic latency"),
               ("cost_per_success", "Synthetic cost / successful task"))
    fig = make_subplots(rows=3, cols=3, subplot_titles=[label for _, label in metrics], vertical_spacing=.14)
    for i, (key, label) in enumerate(metrics):
        ci = summary.get(key + "_ci95", pd.Series(np.full(len(summary), np.nan)))
        ci_label = ["not estimated" if pd.isna(v) else f"{v:.4f}" for v in ci]
        fig.add_trace(go.Bar(x=summary.policy, y=summary[key], error_y=dict(type="data", array=ci),
                             marker_color=[PALETTE[j % len(PALETTE)] for j in range(len(summary))],
                             name=label, customdata=ci_label, showlegend=False,
                             hovertemplate="%{x}<br>value=%{y:.4f}<br>across-seed 95% half-width=%{customdata}<extra></extra>"), row=i//3+1, col=i%3+1)
    masks = [{"label": "All policies", "method": "restyle", "args": [{"selectedpoints": [None]}]}]
    for i, policy in enumerate(summary.policy):
        masks.append(dict(label=policy, method="restyle", args=[{"selectedpoints": [[i]],
                          "selected": {"marker": {"opacity": 1}}, "unselected": {"marker": {"opacity": .15}}}]))
    fig.update_layout(title="Common synthetic tasks · equal 12-call allowance · different evidence access",
                      updatemenus=[dict(buttons=masks, x=0, y=1.16)])
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=9))
    table = termination.round(3).to_html()
    save_plotly(config, "reflection_policy_dashboard.html", fig,
                controls=f"<p>{config.seeds} seeds × {config.tasks} paired tasks per policy. Single/blind/Best-of-N/noisy use FPR=FNR=0.1. Guided/bounded use field-level source feedback with imperfect repair. Independent uses source feedback and direct repair. Bars with error estimates use mean ± 1.96 SE across independent seed batches; no CI is supplied for pooled P95 or cost/success ratios.</p>" +
                         "<details><summary>Termination reason distribution (fraction of tasks)</summary>" + table + "</details>")
    def draw(fig, _):
        setup(fig, "Policy comparisons depend on evidence and proposal quality", f"{config.tasks} paired tasks × {config.seeds} seeds per policy · call allowance 12 · no commercial prices")
        axes = fig.subplots(2, 2).ravel()
        for ax, key, ylabel in zip(axes, ("success", "false_accept_all", "cost", "revisions"),
                                  ("True accepted success / all", "False acceptance / all", "Mean synthetic cost", "Mean revisions")):
            ax.bar(summary.policy, summary[key], yerr=summary[key+"_ci95"], color=[PALETTE[i%6] for i in range(len(summary))], capsize=3)
            ax.tick_params(axis="x", rotation=30, labelsize=8)
            style(ax, "Policy", ylabel)
        footer(fig, "Error bars: normal-approximation 95% intervals over seed-batch means (few seeds in quick mode). Oracle-assisted source policies and noisy self-evaluation proxies have different information.")
    export_scene(config, "reflection_policy_comparison", draw, 1, gif=False)


GENERATORS = dict(zip(GROUPS, (execution, quality, probability_group, surfaces, monte_carlo,
                              state_space, cycles, costs, evaluation, proxy, policies)))


def create_visualizations(config: Config, groups: tuple[str, ...]) -> dict:
    """Generate a new run, keeping every artifact and measurement local by default."""
    if not groups or any(g not in GENERATORS for g in groups):
        raise ValueError("choose one or more known visualization groups")
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("output directory must be new or empty; existing runs are preserved")
    config.output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    for group in groups:
        print(f"Generating {group} ...", flush=True)
        GENERATORS[group](config)
    root = Path(__file__).resolve().parent
    sources = ("visualizations.py", "lab_simulation.py", "example.py", "from_scratch.py")
    artifacts = sorted(p for p in config.output.rglob("*") if p.is_file())
    record = dict(run_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
                  synthetic=True, author_review_required=True, groups=groups,
                  configuration=dict(seed=config.seed, quick=config.quick, tasks_per_seed=config.tasks,
                                     seeds=config.seeds, mc_populations=[100, 1000, 10000],
                                     max_calls=12, costs=asdict(CostModel())),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                matplotlib=matplotlib.__version__, pillow=PIL.__version__, plotly=plotly.__version__),
                  source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources},
                  hypotheses=["Bounded controllers terminate redundant loops without fixing the reviser.",
                              "Binary Monte Carlo follows the stated transition model within sampling variability.",
                              "Noisy acceptance and proxy scores can diverge from audited success."],
                  interpretation_candidate="Review exported measurements conditional on task, evidence access, stopping and proposal assumptions; no universal policy ranking.",
                  limitations="Synthetic invoices and binary states; assumed costs/latencies; oracle-assisted source controls; no LLM or production measurement. Few-seed normal intervals are approximate.",
                  artifacts=[dict(path=p.relative_to(config.output).as_posix(), bytes=p.stat().st_size,
                                  sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in artifacts])
    config.path("experiments", "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    links = "\n".join(f'<li><a href="{p.relative_to(config.output).as_posix()}">{html.escape(p.name)}</a></li>' for p in artifacts)
    gallery = f"<!doctype html><html lang='en'><meta charset='utf-8'><title>Day 93 reflection lab</title><style>body{{background:{BG};color:{FG};font:16px Arial;max-width:1050px;margin:40px auto}}a{{color:#62b5ff}}li{{margin:9px}}</style><h1>Reflection and Self-Correction</h1><p>Synthetic educational outputs · Author review required · No LLM performance claims</p><p>Seed {config.seed}; quick={config.quick}. Mathematical, deterministic and stochastic outputs are separate groups. Full configuration and hashes: <a href='experiments/run_record.json'>run record</a>.</p><ul>{links}</ul></html>"
    (config.output / "index.html").write_text(gallery, encoding="utf-8")
    print(f"Saved {len(artifacts)} artifacts under {config.output}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--only", choices=GROUPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Reduce stochastic replication; preserve all teaching states")
    parser.add_argument("--show", action="store_true", help="Open saved PNGs in the OS image viewer; saving always uses Agg")
    args = parser.parse_args()
    if args.all and args.only:
        parser.error("--all and --only are mutually exclusive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(__file__).resolve().parent / "outputs" / ("visual-" + stamp)
    groups = GROUPS if args.all else (args.only,) if args.only else ("execution", "quality", "probability", "cycles")
    create_visualizations(Config(output, args.seed, args.quick, args.show), groups)


if __name__ == "__main__":
    main()
