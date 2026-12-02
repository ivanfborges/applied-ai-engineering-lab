"""Generate seven offline ReAct visual studies from shared synthetic traces."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import platform
import textwrap
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import react_simulation as sim


COLORS = {"decision": "#2563B0", "action": "#DF852B", "observation": "#8658AA",
          "success": "#21835D", "recovery": "#DF852B", "completed": "#21835D",
          "failed": "#C74351", "invalid": "#C74351", "repeated": "#C74351",
          "safe_stop": "#64748B", "initial": "#2563B0", "inactive": "#A5ADBA",
          "ink": "#22324A", "background": "#F3F6FA"}
CURVE_COLORS = [COLORS[k] for k in ("decision", "action", "observation", "success")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": COLORS["ink"], "axes.labelcolor": COLORS["ink"],
                     "figure.facecolor": COLORS["background"], "axes.facecolor": "white"})


@dataclass
class Config:
    output_dir: Path
    scenario: str = "recovery"
    seed: int = 42
    trials: int = 10000
    skip_gif: bool = False
    quick: bool = False
    show: bool = False
    initial: int = 1000
    growth: int = 400
    cycles: int = 30
    model_latency: float = 1.5
    tool_latency: float = .5
    input_price: float = .000002
    output_price: float = .000006
    tool_cost: float = .0001
    recovery: float = .5

    @property
    def assumptions(self):
        return sim.Assumptions(initial_tokens=self.initial, context_growth=self.growth,
                               model_latency=self.model_latency, tool_latency=self.tool_latency,
                               input_price=self.input_price, output_price=self.output_price, tool_cost=self.tool_cost)


def canvas(title, subtitle, footnote, *, projection=None):
    fig = plt.figure(figsize=(13, 8))
    fig.suptitle(title, x=.055, y=.965, ha="left", fontsize=18, fontweight="bold")
    fig.text(.055, .9, subtitle, fontsize=11, va="top")
    fig.text(.055, .075, textwrap.fill(footnote, 155), fontsize=9, va="top", color="#506176")
    fig.text(.055, .025, "DAY 91 / REACT     •     SYNTHETIC EDUCATIONAL LAB     •     AUTHOR REVIEW REQUIRED", fontsize=9)
    ax = fig.add_axes([.09, .22, .84, .60], projection=projection)
    return fig, ax


def save_png(config, fig, name):
    fig.savefig(config.output_dir / name, dpi=180)


def save_animation(config, fig, update, frames, name):
    if not config.skip_gif:
        frames = list(frames)
        if config.quick and len(frames) > 12:
            indices = np.linspace(0, len(frames) - 1, 12).astype(int)
            frames = [frames[i] for i in indices]
        frames += [frames[-1]] * 4
        animation = FuncAnimation(fig, update, frames=frames, interval=450, blit=False, repeat=True)
        animation.save(config.output_dir / name, writer=PillowWriter(fps=2), dpi=85)
    plt.close(fig)


def html_plot(config, fig, name, assumptions, controls="", script=""):
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=13),
                      paper_bgcolor=COLORS["background"], height=680,
                      margin=dict(l=75, r=60, t=90, b=110))
    graph = fig.to_html(full_html=False, include_plotlyjs=True, div_id="react-plot", auto_play=False,
                        config={"displaylogo": False, "responsive": True, "scrollZoom": True})
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 91 · {html.escape(name)}</title>
<style>body{{font:16px Arial;color:#22324a;background:#f3f6fa;margin:24px auto;max-width:1450px;padding:0 20px}}
p{{line-height:1.6}}label{{display:inline-block;padding:10px}}input{{width:90px}}button,select{{padding:8px;margin:6px}}
pre{{white-space:pre-wrap;background:white;padding:18px}}table{{border-collapse:collapse}}td,th{{padding:8px;border:1px solid #ccd3df}}</style>
</head><body><h1>Day 91 · ReAct visual lab</h1><p>{html.escape(assumptions)}</p>
{controls}{graph}<p>Educational simulation or analytical model, as labeled. No LLM execution or measured provider performance.
Author interpretation review required. All JavaScript is embedded; this file works offline.</p><script>{script}</script></body></html>'''
    (config.output_dir / name).write_text(document, encoding="utf-8")


def short(value, width=65):
    return textwrap.fill(json.dumps(value, ensure_ascii=False), width)


def visualize_loop(config):
    # The architecture animation deliberately always demonstrates recovery.
    run = sim.simulate("recovery", assumptions=config.assumptions)
    states = run["states"]
    fig, ax = canvas("01  ReAct closes the loop", "Conceptual architecture driven by the recorded recovery scenario.",
                     "A failed primary call consumes budget but adds no validated evidence. The next decision selects the backup.")
    ax.set_position([.06, .39, .88, .43])
    info = fig.add_axes([.06, .15, .88, .20])
    pos = {"User goal": (.08, .78), "Decision policy": (.36, .78), "Tool executor": (.78, .78),
           "Observation": (.78, .29), "State update": (.36, .29),
           "Termination gate": (.12, -.22), "Response / abstention": (.70, -.22)}
    edges = [("User goal", "Decision policy"), ("Decision policy", "Tool executor"),
             ("Tool executor", "Observation"), ("Observation", "State update"),
             ("State update", "Decision policy"), ("Decision policy", "Termination gate"),
             ("Termination gate", "Response / abstention")]
    kinds = ["inactive", "decision", "action", "observation", "success", "decision", "success"]
    timeline = [(0, 0, phase) for phase in (.0, .5, 1.)]
    timeline += [(i, edge, phase) for i in range(1, len(states) - 1) for edge in (1, 2, 3, 4) for phase in (.15, .85)]
    timeline += [(len(states) - 1, edge, phase) for edge in (5, 6) for phase in (.0, .5, 1.)]

    def update(frame):
        index, active_edge, fraction = frame
        state = states[index]
        ax.clear(); info.clear(); ax.axis("off"); info.axis("off")
        ax.set(xlim=(-.08, 1.), ylim=(-.42, 1.02))
        for j, (source, target) in enumerate(edges):
            color = COLORS["decision"] if j == active_edge else "#CCD4DF"
            ax.add_patch(FancyArrowPatch(pos[source], pos[target], arrowstyle="-|>", mutation_scale=18,
                                        linewidth=2.8 if j == active_edge else 1.5, color=color,
                                        shrinkA=32, shrinkB=38))
        active_nodes = edges[active_edge]
        for (node, point), kind in zip(pos.items(), kinds):
            color = COLORS[kind] if node in active_nodes else COLORS["inactive"]
            if node == "Observation" and state["observation_status"] == "unavailable":
                color = COLORS["failed"]
            ax.text(*point, node, ha="center", va="center", color="white", fontsize=11,
                    bbox=dict(boxstyle="round,pad=.65", fc=color, ec="none"))
        source, target = (np.array(pos[name]) for name in edges[active_edge])
        marker = source + fraction * (target - source)
        ax.scatter(*marker, s=100, c=COLORS["action"], edgecolors="white", linewidths=1.5, zorder=10)
        left = (f"RECOVERY  •  State {state['step']}  •  {state['termination_status']}\n"
                f"Decision: {state['decision_summary']}\nTool: {state['action']}\nArguments: {json.dumps(state['arguments'])}")
        observation = state['observation'] if index < len(states) - 1 else {"answer": run["answer"]}
        right = (f"Observation [{state['observation_status']}]:\n{short(observation, 70)}\n"
                 f"Evidence ({state['unique_evidence']}): {', '.join(state['evidence_ids']) or 'none'}\n"
                 f"Remaining calls: {state['remaining_budget']} / {run['budget']}")
        right = "\n".join(textwrap.fill(line, 78) for line in right.splitlines())
        info.text(0, 1., left, va="top", linespacing=1.65, fontsize=10)
        info.text(.51, 1., right, va="top", linespacing=1.3, fontsize=9)

    update((3, 3, .5)); save_png(config, fig, "01_react_execution_loop.png")
    save_animation(config, fig, update, timeline, "01_react_execution_loop.gif")


def graph_path(run):
    path = ["Start"]
    mapping = {"get_sales": "Sales", "get_products": "Products", "get_inventory": "Primary",
               "get_backup_inventory": "Backup"}
    for state in run["states"][1:-1]:
        path.append(mapping[state["action"]])
        if state["observation_status"] == "unavailable":
            path.append("Primary failed" if state["action"] == "get_inventory" else "Backup failed")
        if state["observation_status"] == "invalid_observation":
            path.append("Invalid data")
    terminal = {"completed": "Completed", "insufficient_evidence": "Abstain", "invalid_observation": "Abstain",
                "budget_exhausted": "Budget stop", "repeated_action": "Repeat stop"}[run["status"]]
    path.append(terminal)
    if terminal in {"Budget stop", "Repeat stop"}:
        path.append("Abstain")
    return path


def visualize_graph(config):
    runs = [sim.simulate(s, assumptions=config.assumptions) for s in sim.SCENARIOS]
    paths = [graph_path(r) for r in runs]
    graph = nx.DiGraph()
    for path in paths:
        graph.add_edges_from(zip(path, path[1:]))
    pos = {"Start": (0, 2), "Sales": (1.3, 2), "Products": (2.6, 2), "Primary": (4., 2),
           "Primary failed": (4., .6), "Backup": (5.6, .6), "Backup failed": (7.1, .6),
           "Completed": (7.1, 2.3), "Invalid data": (4., 3.4), "Budget stop": (2.6, .0),
           "Repeat stop": (1.3, 3.4), "Abstain": (7.1, 3.4)}
    fig, ax = canvas("02  Observations choose different trajectories", "Synthetic state-transition graph • fixed layout across all six scenarios.",
                     "Completed means the fictional evidence contract was satisfied. Safe termination does not identify the revenue cause.")
    frames = [(i, step) for i, path in enumerate(paths) for step in range(1, len(path) + 1)]

    def update(frame):
        i, count = frame
        ax.clear(); ax.axis("off")
        path = paths[i][:count]
        visited = set(zip(path, path[1:]))
        for source, target in graph.edges:
            failure = "failed" in target or target in {"Invalid data", "Budget stop", "Repeat stop", "Abstain"}
            color = COLORS["failed"] if failure else COLORS["action"] if target == "Backup" else COLORS["success"]
            nx.draw_networkx_edges(graph, pos, edgelist=[(source, target)], ax=ax, arrows=True,
                                   node_size=2500, arrowsize=18, width=2.8 if (source, target) in visited else 1,
                                   edge_color=color if (source, target) in visited else "#D5DAE2",
                                   connectionstyle="arc3,rad=0.08")
        colors = [COLORS["success"] if n == "Completed" else COLORS["failed"] if n in
                  {"Primary failed", "Backup failed", "Invalid data", "Repeat stop"} else
                  COLORS["safe_stop"] if n in {"Abstain", "Budget stop"} else
                  COLORS["action"] if n in {"Sales", "Products", "Primary", "Backup"} else COLORS["decision"] for n in graph]
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_shape="s", node_size=2500,
                               node_color=[c if n in path else "#E4E8EE" for n, c in zip(graph, colors)],
                               edgecolors=[COLORS["action"] if n == path[-1] else "white" for n in graph], linewidths=3)
        for node, color in zip(graph, colors):
            label_color = "white" if node in path and color != COLORS["action"] else COLORS["ink"]
            nx.draw_networkx_labels(graph, pos, {node: node.replace(" ", "\n")}, ax=ax, font_size=8.5,
                                    font_color=label_color, font_weight="bold")
        ax.set_title(f"Scenario: {runs[i]['scenario']}   |   Path position {count}/{len(paths[i])}   |   Final: {runs[i]['status']}", fontsize=12, pad=20)
        ax.set(xlim=(-.65, 7.9), ylim=(-.65, 4.))

    update((1, len(paths[1]))); save_png(config, fig, "02_adaptive_decision_graph.png")
    save_animation(config, fig, update, frames, "02_adaptive_decision_graph.gif")


def visualize_context(config):
    curves = sim.context_curves(config.cycles, config.initial, config.growth,
                                cap=config.initial + 1600, summary_cap=config.initial + 800)
    n = curves["iteration"]
    fig, unused = canvas("03  Retention changes cumulative context volume", "Analytical token accounting • no inference-quality equivalence is assumed.",
                         "Window cap = I₀ + 1,600; summary cap = I₀ + 800; selective retention keeps at most 3 items of Δ tokens.")
    unused.remove()
    axes = [fig.add_axes([.085, .25, .38, .55]), fig.add_axes([.565, .25, .38, .55])]
    ymax = max(float(v[-1]) for v in curves["cumulative"].values())
    with_summary = curves["cumulative"]["Summarized"] + curves["summarizer_input"]
    with (config.output_dir / "03_context_accounting.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["strategy", "model_call", "main_input_tokens", "cumulative_main_input",
                         "cumulative_helper_input", "cumulative_helper_output", "cumulative_total_input"])
        for name, values in curves["per_call"].items():
            for i, tokens in enumerate(values):
                helper_in = int(curves["summarizer_input"][i]) if name == "Summarized" else 0
                helper_out = int(curves["summarizer_output"][i]) if name == "Summarized" else 0
                cumulative = int(curves["cumulative"][name][i])
                writer.writerow([name, i + 1, int(tokens), cumulative, helper_in, helper_out, cumulative + helper_in])

    def update(count):
        for ax in axes:
            ax.clear(); ax.grid(alpha=.2); ax.set_xlim(1, max(2, config.cycles))
        for (name, values), color in zip(curves["per_call"].items(), CURVE_COLORS):
            axes[0].plot(n[:count], values[:count], label=name, color=color, linewidth=2.4)
            axes[1].plot(n[:count], curves["cumulative"][name][:count], color=color, linewidth=2.4)
        axes[1].plot(n[:count], with_summary[:count], color=COLORS["observation"], linestyle="--", label="Summary incl. helper input")
        axes[0].set(ylim=(0, max(v[-1] for v in curves["per_call"].values()) * 1.1 + 1),
                    xlabel="Model call t", ylabel="Main-model input tokens per call")
        axes[1].set(ylim=(0, max(ymax, with_summary[-1]) * 1.1 + 1), xlabel="Number of model calls N", ylabel="Cumulative input tokens")
        axes[0].legend(loc="upper left", fontsize=8)
        axes[1].legend(loc="upper left", fontsize=8)
        axes[0].set_title(f"Retained context • t = {count}", fontsize=11)
        axes[1].set_title("Main calls vs additional summarizer input", fontsize=11)

    update(config.cycles); save_png(config, fig, "03_context_growth.png")
    save_animation(config, fig, update, range(1, config.cycles + 1), "03_context_growth.gif")
    interactive = make_subplots(rows=1, cols=2, subplot_titles=("Main-model input per call", "Cumulative input tokens"))
    for (name, values), color in zip(curves["per_call"].items(), CURVE_COLORS):
        interactive.add_trace(go.Scatter(x=n, y=values, name=name, line=dict(color=color)), row=1, col=1)
        interactive.add_trace(go.Scatter(x=n, y=curves["cumulative"][name], name=name, showlegend=False, line=dict(color=color)), row=1, col=2)
    interactive.add_trace(go.Scatter(x=n, y=with_summary, name="Summary + helper input", line=dict(color=COLORS["observation"], dash="dash")), row=1, col=2)
    interactive.update_xaxes(title_text="Model calls"); interactive.update_yaxes(title_text="Tokens")
    interactive.update_layout(title="Analytical context accounting", legend=dict(orientation="h", y=-.15))
    controls = f'''<div><label>Initial context <input id="initial" type="number" min="0" max="20000" step="100" value="{config.initial}"></label>
<label>Growth / iteration <input id="growth" type="number" min="0" max="2000" step="100" value="{config.growth}"></label>
<label>Model calls <input id="cycles" type="number" min="1" max="60" value="{config.cycles}"></label>
<button id="apply">Update curves</button><span id="context-status" role="status"></span></div>'''
    script = '''function contextModel(n,i,d){
const x=Array.from({length:n},(_,k)=>k+1), values=[[],[],[],[]], cumulative=[[],[],[],[]];
let previous=i,helper=0;const extra=[];
for(let k=0;k<n;k++){const full=i+k*d,summary=Math.min(full,i+800);
if(k>0 && previous+d>i+800) helper+=previous+d;
previous=summary;const v=[full,Math.min(full,i+1600),summary,i+Math.min(k,3)*d];
v.forEach((a,j)=>{values[j].push(a);cumulative[j].push(a+(k?cumulative[j][k-1]:0));});
extra.push(cumulative[2][k]+helper);}
return {x,values,cumulative,extra};}
window.contextModel=contextModel;
document.getElementById('apply').onclick=()=>{
const i=Number(document.getElementById('initial').value),d=Number(document.getElementById('growth').value),n=Number(document.getElementById('cycles').value);
if(!Number.isInteger(i)||i<0||i>20000||!Number.isInteger(d)||d<0||d>2000||!Number.isInteger(n)||n<1||n>60){document.getElementById('context-status').textContent='Use integer values within the displayed ranges.';return;}
const c=contextModel(n,i,d),ys=[],xs=[];
for(let j=0;j<4;j++){ys.push(c.values[j],c.cumulative[j]);xs.push(c.x,c.x);}ys.push(c.extra);xs.push(c.x);
Plotly.restyle('react-plot',{x:xs,y:ys});document.getElementById('context-status').textContent='Updated: '+n+' calls; full-history input = '+c.cumulative[0][n-1]+' tokens.';};'''
    html_plot(config, interactive, "03_context_growth.html",
              "Analytical model. Window cap = I₀+1,600; summary cap = I₀+800. On overflow a separate summarizer reads I₀ plus previous retained material and new growth; emits at most 800 summary tokens. Dashed line includes its input; helper output is reported in numerical records, not counted as input. Selective retention keeps at most 3 distinct items of Δ tokens. Quality is not modeled.", controls, script)


def visualize_reliability(config):
    n = np.arange(1, config.cycles + 1)
    probabilities = (.99, .95, .90, .80)
    mc = sim.monte_carlo(config.cycles, .95, config.recovery, config.trials, config.seed)
    fig, ax = canvas("04  More critical actions, more opportunities for error", "Analytical independence model with a seeded Monte Carlo check at p = 0.95.",
                     f"P(all correct) = pᴺ. One independent recovery chance: p_eff = p + (1 − p)r; r = {config.recovery:g}. Not real agent success.")

    def update(count):
        ax.clear(); ax.grid(alpha=.2)
        for p, color in zip(probabilities, CURVE_COLORS):
            ax.plot(n[:count], sim.reliability(n[:count], p), color=color, linewidth=2.3, label=f"Analytical p={p:.2f}")
        ax.plot(n[:count], sim.reliability(n[:count], .95, config.recovery), "--", color=COLORS["success"], label="Analytical p=.95 + recovery")
        ax.scatter(n[:count], mc["plain"][:count], s=14, color=COLORS["ink"], label=f"MC plain ({config.trials:,} trials)")
        ax.scatter(n[:count], mc["recovered"][:count], s=17, marker="x", color=COLORS["success"], label="MC with recovery")
        ax.set(xlim=(1, max(2, config.cycles)), ylim=(0, 1.04), xlabel="Critical actions N", ylabel="Probability all actions correct")
        ax.legend(loc="lower left", fontsize=8, ncol=2)
        ax.set_title(f"Independent Bernoulli trials • seed {config.seed} • N = {count}", fontsize=11)

    update(config.cycles); save_png(config, fig, "04_error_propagation.png")
    save_animation(config, fig, update, range(1, config.cycles + 1), "04_error_propagation.gif")
    x, y = np.meshgrid(n, np.linspace(.5, 1, 45))
    surface = go.Figure(go.Surface(x=x, y=y, z=sim.reliability(x, y), colorscale="Viridis", cmin=0, cmax=1,
                                  colorbar=dict(title="P(all correct)"), contours=dict(z=dict(show=True, project_z=True)),
                                  hovertemplate="N=%{x}<br>p=%{y:.3f}<br>P(all correct)=%{z:.4f}<extra></extra>"))
    surface.update_layout(title="Independent-action reliability surface",
                          scene=dict(xaxis_title="Critical actions N", yaxis_title="Per-action p", zaxis_title="P(all correct)"))
    html_plot(config, surface, "04_reliability_surface.html", "Analytical p^N surface under independent actions with identical correctness probability. No recovery is included in this surface. Rotation, zoom and hover inspect assumptions; this is not a task-success predictor.")
    return {"trials": mc["trials"], "seed": config.seed, "p": .95, "recovery": config.recovery,
            "N": config.cycles, "analytical_plain": float(sim.reliability(config.cycles, .95)),
            "mc_plain": float(mc["plain"][-1]), "analytical_recovered": float(sim.reliability(config.cycles, .95, config.recovery)),
            "mc_recovered": float(mc["recovered"][-1])}


def visualize_operations(config):
    n = np.arange(1, config.cycles + 1)
    x, tool_latency = np.meshgrid(n, np.linspace(0, 3, 40))
    latency = sim.latency_cost(x, config.growth, tool_latency, config.assumptions)["latency"]
    fig = go.Figure(go.Surface(x=x, y=tool_latency, z=latency, colorscale="Blues",
                               colorbar=dict(title="Seconds"), hovertemplate="Cycles=%{x}<br>Tool seconds=%{y:.2f}<br>Total seconds=%{z:.2f}<extra></extra>"))
    fig.update_layout(title=f"Sequential latency • model {config.model_latency:g}s/call • M=N",
                      scene=dict(xaxis_title="Cycles N", yaxis_title="Tool latency (s)", zaxis_title="Total latency (s)"))
    html_plot(config, fig, "05_latency_surface.html", "Assumed sequential latency N×L_model + M×L_tool, with M=N. No overlap, network overhead or measured Python duration. Model latency is configurable via --model-latency.")
    x, growth = np.meshgrid(n, np.linspace(0, 1200, 40))
    cost = sim.latency_cost(x, growth, config.tool_latency, config.assumptions)["cost"]
    fig = go.Figure(go.Surface(x=x, y=growth, z=cost, colorscale="Oranges", colorbar=dict(title="Illustrative USD"),
                               hovertemplate="Cycles=%{x}<br>Growth=%{y:.0f} tokens<br>Cost=$%{z:.5f}<extra></extra>"))
    fig.update_layout(title="Full-history cost model • illustrative prices",
                      scene=dict(xaxis_title="Cycles N", yaxis_title="Context growth Δ (tokens)", zaxis_title="Estimated USD"))
    html_plot(config, fig, "05_cost_surface.html", f"Analytical cost = p_in×I_total + p_out×O_total + C_tools. Input ${config.input_price:g}/token; output ${config.output_price:g}/token; tools ${config.tool_cost:g}/call; 80 output tokens/cycle; I₀={config.initial}; M=N. These are invented illustrative prices, not current commercial rates.")
    run = sim.simulate(config.scenario, assumptions=config.assumptions)
    states = run["states"][1:]
    segments, current, calls = [], 0., 0
    for state in states:
        segments.append((current, config.model_latency, "decision", f"D{state['step']}"))
        current += config.model_latency
        if state["tool_calls"] > calls:
            segments.append((current, config.tool_latency, "action", f"T{state['tool_calls']}"))
            current += config.tool_latency
        calls = state["tool_calls"]
    fig, ax = canvas("05  Every failed call still consumes resources", f"Trace-based simulated timeline • {config.scenario} • includes the final decision with no tool.",
                     "Blue = assumed decision duration; orange = assumed tool duration. No wall-clock performance was measured.")

    def update(count):
        ax.clear()
        for start, duration, kind, label in segments[:count]:
            y = 1 if kind == "decision" else 0
            ax.barh(y, duration, left=start, color=COLORS[kind], height=.45)
            if duration > 0:
                ax.text(start + duration / 2, y, label, ha="center", va="center", color="white", fontsize=9)
        end = sum(s[1] for s in segments[:count])
        ax.axvline(end, color=COLORS["observation"], linestyle="--")
        ax.set(xlim=(0, max(current * 1.06, 1)), ylim=(-.8, 1.8), yticks=[0, 1], yticklabels=["Tool", "Decision"], xlabel="Simulated elapsed seconds")
        ax.set_title(f"Accumulated assumed latency: {end:.2f} s   |   terminal: {run['status']}", fontsize=12)

    update(len(segments)); save_png(config, fig, "05_latency_accumulation.png")
    save_animation(config, fig, update, range(1, len(segments) + 1), "05_latency_accumulation.gif")


def write_comparison(config, runs):
    fields = ["scenario", "strategy", "budget", "status", "model_calls", "tool_calls", "redundant_calls", "unique_evidence",
              "input_tokens", "output_tokens", "latency_seconds", "cost_usd", "unsupported", "answer"]
    with (config.output_dir / "06_experiment_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows({key: r[key] for key in fields} for r in runs)


def visualize_comparison(config):
    runs = sim.experiment(config.assumptions)
    summary = sim.metrics(runs)
    write_comparison(config, runs)
    fig, unused = canvas("06  Three controllers, identical environment conditions", "Executed synthetic traces • a fixed three-stage plan, ReAct-style feedback, and a replanning controller.",
                         "The fixed workflow has no backup stage. Plan-and-Execute and ReAct share outcomes here. This is not an LLM benchmark.")
    unused.remove()
    axes = [fig.add_axes([.07 + .31 * i, .23, .27, .56]) for i in range(3)]
    longest = max(len(r["states"]) for r in runs)
    frames = [(s, t) for s in sim.SCENARIOS for t in range(longest)]

    def update(frame):
        scenario, index = frame
        for ax, strategy in zip(axes, sim.STRATEGIES):
            ax.clear(); ax.axis("off")
            run = next(r for r in runs if r["scenario"] == scenario and r["strategy"] == strategy)
            visible = run["states"][1:min(index + 2, len(run["states"]))]
            ax.set_title(strategy.replace("_", " ").title(), color=COLORS["decision"], fontsize=13)
            for j, state in enumerate(visible):
                color = COLORS[state["kind"]]
                label = f"{state['step']}  {state['action']}\n{state['observation_status']} • evidence {state['unique_evidence']}"
                ax.text(.03, .98 - j * .145, label, transform=ax.transAxes, va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=.4", facecolor=color, alpha=.18, edgecolor=color))
            state = visible[-1]
            note = f"Calls {state['tool_calls']} • {state['latency_seconds']:.1f} assumed s\n{state['termination_status']}"
            if state["plan_updates"]:
                note += "\n" + textwrap.fill(state["plan_updates"][-1], 35)
            ax.text(.03, .07, note, transform=ax.transAxes, va="top", fontsize=9)
        fig.suptitle(f"06  {scenario.title()} • shared state index {index + 1}", x=.055, y=.965, ha="left", fontsize=20, fontweight="bold")

    update(("recovery", longest - 1))
    save_animation(config, fig, update, frames, "06_architecture_comparison.gif")
    fig, unused = canvas("06  Outcomes and resource use must be assessed together", "Actual metrics from 18 deterministic scenario/strategy runs • six authored scenarios per strategy.",
                         "Rates use all six cases; recovery uses the one recoverable outage case. Zero unsupported outputs follows the shared answer gate.")
    unused.remove()
    panels = [("task_success_rate", "Task completion (fraction)"), ("mean_tool_calls", "Mean tool calls"),
              ("mean_redundant_calls", "Mean redundant calls"), ("failure_recovery_rate", "Recovery (fraction)"),
              ("safe_abstention_rate", "Safe stop (fraction)"), ("unsupported_conclusion_rate", "Unsupported (fraction)"),
              ("mean_latency_seconds", "Mean assumed seconds"), ("mean_tokens", "Mean simulated tokens"),
              ("mean_cost_usd", "Mean illustrative USD")]
    for i, (key, title) in enumerate(panels):
        row, col = divmod(i, 3)
        ax = fig.add_axes([.09 + col * .30, .64 - row * .19, .23, .12])
        values = [s[key] for s in summary]
        ax.bar(["Fixed", "ReAct", "Plan"], values, color=CURVE_COLORS[:3])
        ax.set_title(title, fontsize=9); ax.tick_params(labelsize=8)
        ymax = 1 if key.endswith("_rate") else max(values) or 1
        ax.set_ylim(0, ymax * 1.35)
        for x, value in enumerate(values):
            ax.text(x, value + ymax * .06, f"{value:.3g}", ha="center", fontsize=8)
    save_png(config, fig, "06_architecture_comparison.png"); plt.close(fig)
    return runs, summary


def trajectory_figure(runs, upto=None):
    fig = go.Figure()
    symbols = {"initial": "diamond", "success": "circle", "failed": "x", "recovery": "square",
               "invalid": "diamond-open", "repeated": "square-open", "completed": "diamond", "safe_stop": "square"}
    for run in runs:
        states = run["states"] if upto is None else run["states"][:upto + 1]
        xyz = sim.trajectory({"states": states})
        hover = [f"{s['scenario']} | state {s['step']}<br>{html.escape(s['decision_summary'])}<br>Tool: {s['action']}"
                 f"<br>Arguments: {html.escape(json.dumps(s['arguments']))}<br>Observation: {html.escape(json.dumps(s['observation']))}"
                 f"<br>Status: {s['observation_status']} / {s['termination_status']}<br>Evidence: {s['unique_evidence']}"
                 f"<br>Budget consumed: {s['budget_consumed_pct']:.0f}%" for s in states]
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers", name=run["scenario"],
                                  line=dict(width=4), marker=dict(size=6, color=[COLORS[s["kind"]] for s in states],
                                                                 symbol=[symbols[s["kind"]] for s in states]),
                                  text=hover, hovertemplate="%{text}<extra></extra>"))
    for run in runs:
        states = run["states"] if upto is None else run["states"][:upto + 1]
        xyz = sim.trajectory({"states": states})
        point = xyz[-1]
        vector = xyz[-1] - xyz[-2] if len(xyz) > 1 else np.zeros(3)
        # Preserve the actual segment direction; only rescale its length.
        norm = np.linalg.norm(vector)
        unit = vector / norm * .15 if norm else vector
        fig.add_trace(go.Cone(x=[point[0]], y=[point[1]], z=[point[2]], u=[unit[0]], v=[unit[1]], w=[unit[2]],
                              sizemode="absolute", sizeref=.4, anchor="tip", showscale=False,
                              colorscale=[[0, COLORS["decision"]], [1, COLORS["decision"]]],
                              showlegend=False, hoverinfo="skip", name=f"{run['scenario']} direction"))
    fig.update_layout(title="07  Observable state trajectories • constructed coordinates",
                      scene=dict(xaxis=dict(title="Execution iteration", range=[0, 6]),
                                 yaxis=dict(title="Unique validated evidence", range=[0, 3.3]),
                                 zaxis=dict(title="Consumed call budget (%)", range=[0, 105]),
                                 camera=dict(eye=dict(x=1.5, y=1.6, z=1.0))), uirevision="preserve-camera",
                      legend=dict(orientation="h", y=-.12))
    return fig


def visualize_trajectory(config):
    runs = [sim.simulate(s, assumptions=config.assumptions) for s in sim.SCENARIOS]
    fig = trajectory_figure(runs)
    max_states = max(len(r["states"]) for r in runs)
    fig.frames = [go.Frame(name=str(i), data=trajectory_figure(runs, i).data) for i in range(max_states)]
    fig.update_layout(updatemenus=[dict(type="buttons", x=0, y=1.12, direction="left", buttons=[
        dict(label="Play", method="animate", execute=False, args=[None, dict(frame=dict(duration=800, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
        dict(label="Pause", method="animate", execute=False, args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(active=max_states - 1, currentvalue=dict(prefix="State index: "), steps=[
            dict(label=str(i), method="animate", execute=False, args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
            for i in range(max_states)])])
    controls = '<p id="animation-status" role="status">Ready. Select Play or an execution state.</p>'
    script = '''const trajectoryPlot=document.getElementById('react-plot');
let interruptions=0;
trajectoryPlot.on('plotly_animationinterrupted',()=>{interruptions++;});
function runAnimation(args,label){
 const started=interruptions, status=document.getElementById('animation-status');
 status.textContent=label==='Play'?'Playing recorded states.':label==='Pause'?'Paused.':'Selecting state '+label+'.';
 // Plotly rejects with undefined when its frame queue is explicitly interrupted.
 // Handle only that observed cancellation; unexpected failures remain visible.
 Plotly.animate(trajectoryPlot,args[0],args[1]).then(()=>{
  status.textContent=label==='Play'?'Playback complete.':label==='Pause'?'Paused.':'Selected state '+label+'.';
 }).catch(error=>{
  if(error===undefined && interruptions>started) return;
  status.textContent='Animation failed. Reload the file and try again.';
  console.error(error===undefined?new Error('Unexpected animation rejection'):error);
 });
}
trajectoryPlot.on('plotly_buttonclicked',event=>runAnimation(event.button.args,event.button.label));
trajectoryPlot.on('plotly_sliderchange',event=>runAnimation(event.step.args,event.step.label));'''
    html_plot(config, fig, "07_agent_state_trajectory.html",
              "Each point is an actual recorded transition, including initial and terminal decisions. X=iteration; Y=unique validated evidence; Z=consumed tool-call budget %. Failed calls consume budget without evidence. Final decisions add modeled tokens/time but no tool budget. Coordinates are engineered observables, not embeddings, latent states or internal cognition. Events: blue diamond initial, green circle evidence, red x failed tool, red open diamond invalid, red open square repeat, orange square recovery, green diamond completion, gray square safe stop. Lines and arrows follow increasing iteration; use the step slider to inspect direction.", controls, script)
    fig, ax = canvas("07  Progress is evidence, not elapsed iterations", "Actual synthetic state transitions • engineered coordinates, not an LLM latent space.",
                     "Failed tools use budget without adding evidence. Markers show terminal states; lines follow increasing iteration. All runs are deterministic.", projection="3d")
    ax.set_position([.04, .18, .69, .67])
    markers = {"initial": "D", "success": "o", "failed": "x", "recovery": "s", "invalid": "X",
               "repeated": "^", "completed": "*", "safe_stop": "P"}
    scenario_colors = [*CURVE_COLORS, "#708399", "#A3387C"]
    fig.legend([Line2D([0], [0], color=c, lw=2) for c in scenario_colors], [r["scenario"] for r in runs],
               loc="upper left", bbox_to_anchor=(.77, .83), title="Scenario", fontsize=9)

    def update(index):
        ax.clear()
        for run, color in zip(runs, scenario_colors):
            states = run["states"][:index + 1]
            xyz = sim.trajectory({"states": states})
            ax.plot(*xyz.T, color=color, alpha=.55, linewidth=2, label=run["scenario"])
            if len(xyz) > 1:
                vector = xyz[-1] - xyz[-2]
                ax.quiver(*xyz[-2], *vector, color=color, arrow_length_ratio=.18, linewidth=1.4)
            for point, state in zip(xyz, states):
                ax.scatter(*point, color=COLORS[state["kind"]], marker=markers[state["kind"]], s=45)
        ax.set(xlim=(0, 6), ylim=(0, 3.3), zlim=(0, 105), xlabel="Execution iteration",
               ylabel="Validated evidence items", zlabel="Call budget consumed (%)")
        ax.view_init(elev=24, azim=-56)
        ax.set_title(f"Shared state index: {index} • fixed camera and limits", fontsize=11)

    events = [("initial", "Initial"), ("success", "Validated evidence"), ("failed", "Failed tool"),
              ("recovery", "Recovery"), ("invalid", "Invalid observation"), ("repeated", "Repeat stopped"),
              ("completed", "Completed"), ("safe_stop", "Safe termination")]
    fig.legend([Line2D([0], [0], color=COLORS[k], marker=markers[k], linestyle="", markersize=7) for k, _ in events],
               [label for _, label in events], loc="upper left", bbox_to_anchor=(.77, .51), title="Event", fontsize=9)
    update(max_states - 1); save_png(config, fig, "07_agent_state_trajectory.png")
    save_animation(config, fig, update, range(max_states), "07_agent_state_trajectory.gif")


def dashboard(config, runs, summary):
    files = [("3D state trajectories", "07_agent_state_trajectory.html"), ("Context growth", "03_context_growth.html"),
             ("Reliability", "04_reliability_surface.html"), ("Latency", "05_latency_surface.html"), ("Cost", "05_cost_surface.html")]
    options = "".join(f'<option value="{name}">{label}</option>' for label, name in files)
    scenarios = "".join(f'<option>{name}</option>' for name in sim.SCENARIOS)
    payload = json.dumps(runs).replace("<", "\\u003c")
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReAct visualization dashboard</title><style>body{{font:16px Arial;background:#f3f6fa;color:#22324a;max-width:1450px;margin:24px auto;padding:0 20px}}
iframe{{width:100%;height:870px;border:1px solid #d2dae6}}select,button{{padding:8px;margin:8px}}pre{{background:white;padding:16px;white-space:pre-wrap;max-height:360px;overflow:auto}}
img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{padding:8px;border:1px solid #ccd3df}}</style></head>
<body><h1>Day 91 · ReAct visualization lab</h1><p>Offline synthetic orchestration. No LLM reasoning, commercial pricing or causal identification. Author review required.</p>
<h2>Execution loop</h2><img src="01_react_execution_loop.{'png' if config.skip_gif else 'gif'}" alt="Animated ReAct feedback loop">
<h2>Inspect an actual trace</h2><label>Scenario <select id="scenario">{scenarios}</select></label>
<label>Strategy <select id="strategy">{''.join(f'<option>{s}</option>' for s in sim.STRATEGIES)}</select></label>
<pre id="trace"></pre><h2>Interactive models</h2><label>Visualization <select id="chart">{options}</select></label>
<iframe id="viewer" title="Interactive ReAct visualization" src="07_agent_state_trajectory.html"></iframe>
<h2>Architecture comparison</h2><img src="06_architecture_comparison.png" alt="Nine metric panels from synthetic experiments">
<p>Task completion and safe stops use six scenarios per strategy. Recovery uses one recoverable outage. Latency, tokens and USD are modeled.
Fixed runs sales/products/primary only; ReAct selects after observations; Plan-and-Execute appends backup on primary outage.
The two adaptive controllers tie in these cases. A guarded fixed workflow could match them.</p>
<script>const runs={payload};function showTrace(){{const r=runs.find(r=>r.scenario===document.getElementById('scenario').value&&r.strategy===document.getElementById('strategy').value);
document.getElementById('trace').textContent=JSON.stringify(r,null,2);}}
document.getElementById('scenario').onchange=showTrace;document.getElementById('strategy').onchange=showTrace;showTrace();
document.getElementById('chart').onchange=()=>document.getElementById('viewer').src=document.getElementById('chart').value;</script></body></html>'''
    (config.output_dir / "react_visualization_dashboard.html").write_text(document, encoding="utf-8")


def manifest(config, groups, monte=None, summary=None):
    names = ["numpy", "matplotlib", "Pillow", "plotly", "networkx"]
    root = Path(__file__).parent
    record = {"run_utc": datetime.now(timezone.utc).isoformat(), "synthetic": True, "author_review_required": True,
              "hypothesis": "Feedback/replanning recover from a recoverable outage; fixed stages can use fewer resources and miss available evidence.",
              "configuration": {**asdict(config), "output_dir": str(config.output_dir)},
              "groups": groups, "python": platform.python_version(), "versions": {name: importlib.metadata.version(name) for name in names},
              "sources_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
                                 ("example.py", "react_simulation.py", "visualize_react.py")},
              "monte_carlo": monte, "architecture_metrics": summary,
              "interpretation_candidate": "Recovery is a designed branch; conditional workflows can reproduce it. Fewer calls alone do not mean better completion.",
              "limitations": "Authored policy and cases; assumed resource values; independent reliability; no provider or production benchmark.",
              "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                            for p in sorted(config.output_dir.iterdir()) if p.suffix in {".png", ".gif", ".html", ".csv"}}}
    name = "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    (config.output_dir / name).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Generate all seven groups (the default)")
    parser.add_argument("--visualization", type=int, choices=range(1, 8), action="append")
    parser.add_argument("--scenario", choices=sim.SCENARIOS, default="recovery")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--skip-gif", action="store_true")
    parser.add_argument("--quick", action="store_true", help="At most twelve sampled frames per animation; same numerical data")
    parser.add_argument("--initial", type=int, default=1000)
    parser.add_argument("--growth", type=int, default=400)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--model-latency", type=float, default=1.5)
    parser.add_argument("--tool-latency", type=float, default=.5)
    parser.add_argument("--input-price", type=float, default=.000002)
    parser.add_argument("--output-price", type=float, default=.000006)
    parser.add_argument("--tool-cost", type=float, default=.0001)
    parser.add_argument("--recovery", type=float, default=.5)
    args = parser.parse_args()
    groups = list(range(1, 8)) if args.all or not args.visualization else sorted(set(args.visualization))
    config = Config(**{k: v for k, v in vars(args).items() if k not in {"all", "visualization"}})
    try:
        config.assumptions
        if not 1 <= config.cycles <= 60 or not 1 <= config.trials <= 1000000 or config.seed < 0:
            raise ValueError("Use cycles in [1,60], trials in [1,1000000] and a nonnegative seed")
        sim.reliability(1, .95, config.recovery)
    except ValueError as error:
        parser.error(str(error))
    config.output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve full trace data for every generator, even when selecting one visual.
    runs = sim.experiment(config.assumptions)
    (config.output_dir / "execution_traces.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    monte, summary = None, sim.metrics(runs)
    generators = {1: visualize_loop, 2: visualize_graph, 3: visualize_context, 4: visualize_reliability,
                  5: visualize_operations, 6: visualize_comparison, 7: visualize_trajectory}
    for group in groups:
        print(f"Generating visualization {group}...", flush=True)
        result = generators[group](config)
        if group == 4:
            monte = result
    if groups == list(range(1, 8)):
        dashboard(config, runs, summary)
    manifest(config, groups, monte, summary)
    print(json.dumps({"groups": groups, "output_dir": str(config.output_dir), "architecture_metrics": summary}, indent=2))
    if config.show:
        paths = list(config.output_dir.glob("*.html"))
        if paths:
            webbrowser.open((config.output_dir / "react_visualization_dashboard.html" if len(groups) == 7 else paths[0]).resolve().as_uri())


if __name__ == "__main__":
    main()
