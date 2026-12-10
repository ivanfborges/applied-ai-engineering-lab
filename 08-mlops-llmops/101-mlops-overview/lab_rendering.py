"""Scientific figures and bounded animations from computed lab state."""

import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from lab_statistics import SCENARIOS, drift_study
from lab_workflows import LIFECYCLE, dependency_graph, selection_table

BLUE, GREEN, RED, AMBER, GRAY = "#0072B2", "#00876C", "#C54242", "#C17C00", "#A7B3BF"
COLORS = {"running": BLUE, "completed": GREEN, "failed": RED, "rejected": RED,
          "retry": AMBER, "pending": "#E0E6ED", "skipped": GRAY}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#F5F7FB", "axes.facecolor": "white",
                         "axes.grid": True, "grid.alpha": 0.15, "savefig.facecolor": "#F5F7FB"})


def finish(fig, title, subtitle):
    fig.suptitle(title, x=0.06, ha="left", fontsize=17, weight="bold")
    fig.text(0.06, 0.91, subtitle, fontsize=9, color="#42566A")
    fig.text(0.06, 0.025, "DAY 101 · SYNTHETIC EDUCATIONAL LAB · Interpretation requires author review", fontsize=8)
    fig.tight_layout(rect=(0.03, 0.06, 0.98, 0.86))
    return fig


def plotly_style(fig, title, subtitle="Synthetic educational lab"):
    fig.update_layout(template="plotly_white", title={"text": title + "<br><sup>" + subtitle + "</sup>"},
                      height=580, margin={"l": 55, "r": 30, "t": 90, "b": 65},
                      font={"family": "Arial", "size": 13}, paper_bgcolor="#F5F7FB")
    return fig


def tracking_figure(report):
    style()
    table = pd.DataFrame(report["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    axes[0].barh(table.name, table.validation_auc, color=BLUE, label="Validation ROC-AUC")
    axes[0].scatter(table.validation_f1, table.name, color=AMBER, label="Validation F1", zorder=3)
    axes[0].set(xlim=(0.5, 1), xlabel="Measured validation quality")
    axes[0].legend()
    axes[1].barh(table.name, table.training_seconds, color=GREEN)
    axes[1].set(xlabel="Locally measured fit duration (seconds)")
    return finish(fig, "Which run produced which evidence?", "Six actual fits · identical synthetic splits · test evaluated only for the validation winner")


def parallel_figure(report):
    table = pd.DataFrame(report["rows"])
    table["family_id"] = pd.Categorical(table.family).codes
    fig = go.Figure(go.Parcoords(dimensions=[
        {"label": "Model family", "values": table.family_id, "tickvals": [0, 1, 2],
         "ticktext": list(pd.Categorical(table.family).categories)},
        {"label": "Parameter value *", "values": table.parameter_value},
        {"label": "Validation AUC", "values": table.validation_auc},
        {"label": "Fit seconds", "values": table.training_seconds},
        {"label": "Single-row p95 ms", "values": table.latency_ms},
        {"label": "Artifact KiB", "values": table.artifact_bytes / 1024}],
        line={"color": table.validation_auc, "colorscale": "Viridis", "showscale": True}))
    plotly_style(fig, "Experiment relationships: brush an axis to filter", "* C, tree depth and tree count have different meanings; compare sensitivity within a family")
    fig.update_layout(height=650, margin={"t": 150, "b": 70}, title={"y": .98, "yanchor": "top"})
    return fig


def selection_figure(rows, max_latency=2, max_cost=0.2, min_auc=0.8):
    table = selection_table(rows, max_latency, max_cost, min_auc)
    color = [GREEN if best else BLUE if feasible else GRAY for best, feasible in zip(table.best, table.feasible)]
    fig = go.Figure(go.Scatter3d(x=table.latency_ms, y=table.hypothetical_cost, z=table.validation_auc,
                               mode="markers", customdata=table.name,
                               hovertemplate="%{customdata}<br>Local p95 %{x:.3f} ms<br>Hypothetical cost %{y:.3f}<br>Validation AUC %{z:.4f}<extra></extra>",
                               marker={"size": 6 + 8 * np.sqrt(table.artifact_bytes / max(table.artifact_bytes)),
                                       "color": color, "line": {"width": 1, "color": "#273748"}}, name="Candidates"))
    pareto = table[table.pareto]
    fig.add_trace(go.Scatter3d(x=pareto.latency_ms, y=pareto.hypothetical_cost, z=pareto.validation_auc,
                             mode="markers", marker={"size": 17, "symbol": "circle-open", "color": AMBER}, name="Pareto frontier"))
    top = table.loc[table.validation_auc.idxmax()]
    fig.add_trace(go.Scatter3d(x=[top.latency_ms], y=[top.hypothetical_cost], z=[top.validation_auc],
                             mode="markers", marker={"size": 7, "symbol": "diamond", "color": RED}, name="Unconstrained highest AUC"))
    xmax = max(float(table.latency_ms.max()) * 1.2, max_latency)
    ymax = max(float(table.hypothetical_cost.max()) * 1.2, max_cost)
    fig.add_trace(go.Surface(x=[[max_latency]*2]*2, y=[[0, ymax]]*2, z=[[0.5, 0.5], [1, 1]],
                            opacity=0.12, showscale=False, colorscale=[[0, BLUE], [1, BLUE]], name="Latency limit", hoverinfo="skip"))
    fig.add_trace(go.Surface(x=[[0, xmax]]*2, y=[[max_cost]*2]*2, z=[[0.5, 0.5], [1, 1]],
                            opacity=0.12, showscale=False, colorscale=[[0, AMBER], [1, AMBER]], name="Cost limit", hoverinfo="skip"))
    fig.add_trace(go.Surface(x=[[0, xmax]]*2, y=[[0, 0], [ymax, ymax]], z=[[min_auc]*2]*2,
                            opacity=0.12, showscale=False, colorscale=[[0, GREEN], [1, GREEN]], name="Quality floor", hoverinfo="skip"))
    fig.update_layout(scene={"xaxis_title": "Local single-row p95 (ms)", "yaxis_title": "Hypothetical units / 1000",
                             "zaxis_title": "Validation ROC-AUC", "camera": {"eye": {"x": 1.7, "y": 1.7, "z": 1.4}}})
    plotly_style(fig, "Feasibility is a policy decision", "Green = best feasible · blue = feasible · gray = rejected · size = measured artifact bytes")
    fig.update_layout(height=680)
    return fig, table


def pareto_figure(report):
    style()
    rows = selection_table(report["rows"], 1e6, 1e6, 0)
    fig, ax = plt.subplots(figsize=(11, 6))
    for _, row in rows.iterrows():
        ax.scatter(row.latency_ms, row.validation_auc, s=60 + row.artifact_bytes / 10000,
                   color=AMBER if row.pareto else BLUE, edgecolor="#253748")
        offset = (8, 12 if row.parameter_value == 0.1 else -14) if row.family == "Logistic" else (6, 4)
        ax.annotate(row["name"], (row.latency_ms, row.validation_auc), xytext=offset, textcoords="offset points")
    ax.set(xlabel="Locally measured single-row p95 inference (ms)", ylabel="Measured validation ROC-AUC")
    ax.margins(x=0.2, y=0.2)
    return finish(fig, "Which candidates are dominated?", "Amber = nondominated in quality, local timing AND hypothetical cost; this 2D projection hides the cost axis")


def gantt_figure(result):
    rows = result["attempts"]
    fig = go.Figure()
    for status, part in rows.groupby("result"):
        fig.add_trace(go.Bar(x=part.end - part.start, base=part.start, y="DAG: " + part.task + " #" + part.attempt.astype(str),
                             orientation="h", name=status, marker_color=COLORS[status]))
    names = list(nx.topological_sort(result["graph"]))
    durations = [result["graph"].nodes[name]["duration"] for name in names]
    fig.add_trace(go.Bar(x=durations, base=np.r_[0, np.cumsum(durations)[:-1]],
                         y=["Serial: " + name for name in names], orientation="h",
                         name="Sequential no-failure baseline", marker_color=GRAY))
    fig.update_layout(xaxis_title="Simulated seconds", yaxis_title="Task and attempt", barmode="overlay")
    plotly_style(fig, "Dependencies, retries and finite workers", f"Makespan {result['makespan']:.1f}s · ideal no-failure critical path {result['critical']['duration']:.1f}s · sequential no-failure baseline {result['critical']['sequential_duration']:.1f}s")
    fig.update_layout(height=800)
    return fig


def dag_positions(graph):
    positions = {}
    for layer, nodes in enumerate(nx.topological_generations(graph)):
        nodes = list(nodes)
        for j, node in enumerate(nodes):
            positions[node] = (layer, j - (len(nodes) - 1) / 2)
    return positions


def pipeline_figure(result):
    style()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    graph = result["graph"]
    path = result["critical"]["path"]
    nx.draw_networkx(graph, dag_positions(graph), ax=ax, node_size=1300, font_size=8,
                     node_color=[AMBER if name in path else "#DCE7EF" for name in graph],
                     arrowsize=17, labels={n: n.replace("_", "\n") for n in graph})
    ax.axis("off")
    return finish(fig, "The longest dependency chain bounds ideal execution", f"Amber = critical path, {result['critical']['duration']} simulated seconds · unlimited workers, no failures for this lower bound")


def drift_figure(study, window=-1, feature=None):
    style()
    data = study["samples"][window]
    ref = study["reference"]
    row = study["rows"].iloc[window]
    feature = int(row.metric_feature) if feature is None else feature
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    values = np.r_[ref["X"][:, feature], data["served"][:, feature]]
    edges = np.linspace(values.min(), values.max(), 28)
    axes[0, 0].hist(ref["X"][:, feature], edges, density=True, alpha=0.4, label="Reference", color=BLUE)
    axes[0, 0].hist(data["served"][:, feature], edges, density=True, alpha=0.4, label="Current", color=AMBER)
    axes[0, 0].set(xlabel=f"Served feature x{feature}", ylabel="Empirical density")
    axes[0, 0].legend()
    axes[0, 1].scatter(data["X"][:, 0], data["X"][:, 1], c=data["y"], cmap="coolwarm", s=8, alpha=0.4)
    direction = data["true_direction"]
    x = np.linspace(-4, 4, 100)
    # Parametric line avoids a singular slope when the true boundary is vertical.
    axes[0, 1].plot(-direction[1] * x, direction[0] * x, color=GREEN, label="True P(Y=1|X)=.5")
    scaler, classifier = study["model"].steps[0][1], study["model"].steps[1][1]
    weights = classifier.coef_[0] / scaler.scale_
    intercept = classifier.intercept_[0] - weights @ scaler.mean_
    center = -intercept * weights / (weights @ weights)
    tangent = np.array([-weights[1], weights[0]]) / np.linalg.norm(weights)
    line = center[:, None] + tangent[:, None] * x
    axes[0, 1].plot(line[0], line[1], color=BLUE, ls="--", label="Fitted reference boundary (nominal inputs)")
    axes[0, 1].set(xlim=(-4, 4), ylim=(-4, 4), xlabel="Logical x0", ylabel="Logical x1")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].hist(study["reference_probabilities"], bins=np.linspace(0, 1, 21), density=True, alpha=0.4, label="Reference predictions", color=BLUE)
    axes[1, 0].hist(data["probabilities"], bins=np.linspace(0, 1, 21), density=True, alpha=0.4, label="Current predictions", color=AMBER)
    axes[1, 0].set(xlabel="Predicted P(Y=1)", ylabel="Empirical density")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].imshow(row.confusion, cmap="Blues", vmin=0, vmax=len(data["y"]))
    for i in range(2):
        for j in range(2):
            axes[1, 1].text(j, i, str(row.confusion[i][j]), ha="center", va="center", fontsize=15)
    axes[1, 1].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="True class")
    auc_text = f"{row.auc:.3f}" if pd.notna(row.auc) else "undefined: one target class"
    return finish(fig, study["config"]["scenario"], f"Window {int(row.window)} · measured AUC {auc_text} · F1 {row.f1:.3f} · sampled labels")


def density_figure(study, feature=0):
    values = [sample["served"][:, feature] for sample in study["samples"]]
    bins = np.linspace(min(v.min() for v in values), max(v.max() for v in values), 46)
    z = [np.histogram(v, bins, density=True)[0] for v in values]
    fig = go.Figure(go.Surface(x=(bins[:-1] + bins[1:]) / 2, y=np.arange(len(z)), z=z, colorscale="Viridis"))
    fig.update_layout(scene={"xaxis_title": f"Served feature x{feature}", "yaxis_title": "Monitoring window", "zaxis_title": "Empirical density"})
    return plotly_style(fig, "A distribution evolves across monitoring windows", "Actual generated samples · common bins · density height is not model quality")


def monitoring_figure(study, window=None):
    style()
    rows = study["rows"] if window is None else study["rows"].iloc[:window + 1]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(rows.window, rows.observed_f1, "o-", color=BLUE, label="F1 available now (delayed cohort)")
    axes[0].plot(rows.window, rows.eventual_f1, "--", color=GRAY, label="Retrospective arrival-cohort F1; unavailable at arrival")
    axes[0].axhline(0.72, color=RED, ls=":", label="Investigation threshold")
    axes[0].set(ylabel="Measured synthetic F1", ylim=(0, 1.03))
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].plot(rows.window, rows.max_mean_shift, color=AMBER, label="Maximum feature mean shift (SD)")
    axes[1].plot(rows.window, rows.prediction_js, color=GREEN, label="Prediction JS divergence (nats)")
    axes[1].set(ylabel="Statistical diagnostics", ylim=(0, max(0.4, float(study["rows"].max_mean_shift.max()) * 1.1)))
    axes[1].legend(fontsize=8)
    axes[2].step(rows.window, [int(v[1:]) for v in rows.version], where="post", color=BLUE, label="Version used at arrival")
    axes[2].set(yticks=[1, 2], yticklabels=["v1", "v2"], ylim=(0.7, 2.3), xlabel="Observation/decision window", ylabel="Local serving simulation")
    for event in study["events"]:
        if window is None or event["window"] <= window:
            axes[0].axvline(event["window"], color=GRAY, alpha=0.35)
    for ax in axes:
        ax.axvline(study["config"]["onset"], color=RED, ls="--", alpha=0.5)
        ax.set_xlim(0, study["config"]["windows"] - 1)
    return finish(fig, "Detection, diagnosis and release are distinct decisions", f"{study['config']['outcome']} · label delay {study['config']['label_delay']} windows · vertical lines = computed response events")


def animate(path, count, draw, frames=24, fps=3, dpi=85):
    if not 2 <= frames <= 160 or not 1 <= fps <= 20 or not 50 <= dpi <= 180:
        raise ValueError("animation limits: 2–160 frames, 1–20 fps, 50–180 dpi")
    style()
    fig = plt.figure(figsize=(12, 7))
    indices = np.linspace(0, count - 1, max(count, frames)).astype(int)
    def update(i):
        fig.clear()
        draw(fig, int(indices[i]))
    animation = FuncAnimation(fig, update, frames=len(indices), interval=1000 / fps, blit=False)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


def lifecycle_draw(events, metric_text="Illustrative gate replay; no tracked score loaded"):
    def draw(fig, index):
        event = events[index]
        ax = fig.add_subplot()
        positions = {name: (i % 4 if (i // 4) % 2 == 0 else 3 - i % 4, -(i // 4))
                     for i, name in enumerate(LIFECYCLE)}
        graph = nx.DiGraph(zip(LIFECYCLE[:-1], LIFECYCLE[1:]))
        nx.draw_networkx(graph, positions, ax=ax, node_size=2800,
                         node_color=[COLORS[event["status"][n]] for n in graph], font_size=9,
                         labels={n: n.replace(" ", "\n", 1) for n in graph}, arrowsize=18)
        nx.draw_networkx_edges(graph, positions, edgelist=[("Feedback", "Validate data")], ax=ax,
                               style="dashed", edge_color=AMBER, connectionstyle="arc3,rad=0.35", arrowsize=18)
        for name, (x, y) in positions.items():
            ax.text(x, y - 0.28, event["status"][name], ha="center", fontsize=8)
        active = positions[event["stage"]]
        ax.scatter(*active, s=3500, facecolors="none", edgecolors=BLUE, linewidths=2)
        ax.set(xlim=(-0.6, 3.6), ylim=(-2.6, 0.6))
        ax.axis("off")
        finish(fig, "A model artifact moves through controlled decisions", event["note"] + " · stages are a lifecycle simulation")
        fig.text(0.06, 0.065, f"Artifact exists: {event['artifact_exists']} · Evaluation available: {event['metrics_visible']}", fontsize=10)
        if event["metrics_visible"]:
            fig.text(0.06, 0.105, metric_text, fontsize=10, color=BLUE)
    return draw


def pipeline_draw(result):
    def draw(fig, index):
        event = result["events"][index]
        statuses = {name: "pending" for name in result["graph"]}
        for previous in result["events"][:index + 1]:
            statuses[previous["task"]] = previous["status"]
        ax = fig.add_subplot()
        nx.draw_networkx(result["graph"], dag_positions(result["graph"]), ax=ax, node_size=1400, font_size=8,
                         node_color=[COLORS[statuses[n]] for n in result["graph"]], arrowsize=17)
        ax.axis("off")
        finish(fig, "Dependency-aware virtual execution", f"Simulated t={event['time']:.1f}s · {event['task']}: {event['status']} · blue=running, amber=retry, red=failed, gray=skipped")
    return draw


def export_html(fig, path, controls="", script=""):
    plot = fig.to_html(full_html=False, include_plotlyjs=True, include_mathjax=False,
                       div_id="lab-plot", config={"responsive": True, "displaylogo": False}, auto_play=False)
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Day 101 · MLOps Visual Lab</title><style>body{font:16px Arial;margin:24px;background:#f5f7fb;color:#24364a}'
            'label{display:inline-block;margin:8px 20px 8px 0}input,select,button{font:inherit}table{border-collapse:collapse}'
            'td,th{padding:8px;border:1px solid #bcc8d4}#lab-plot{min-height:580px}output{font-weight:bold}</style></head><body>'
            '<h1>MLOps Visual Lab · Day 101</h1><p>Synthetic educational evidence. Local timings are not production latency. Interpretation requires author review.</p>'
            + controls + plot + '<script>' + script + '</script></body></html>')
    Path(path).write_text(html, encoding="utf-8")


def selection_html(report, path):
    rows = report["rows"]
    latency = max(row["latency_ms"] for row in rows) * 1.25
    cost = max(row["hypothetical_cost"] for row in rows) * 1.25
    fig, _ = selection_figure(rows, latency, cost, 0.8)
    controls = (f'<label>Max local p95 ms <input id="latency" type="range" min="0" max="{latency}" value="{latency}" step="{latency/100}"></label>'
                f'<label>Max hypothetical units/1000 <input id="cost" type="range" min="0" max="{cost}" value="{cost}" step="{cost/100}"></label>'
                '<label>Min validation AUC <input id="quality" type="range" min="0.5" max="1" step="0.005" value="0.8"></label>'
                '<p id="selection-status" aria-live="polite"></p><div id="constraint-table"></div>')
    script = 'const rows=' + json.dumps(rows) + ';' + """
const chart=document.getElementById('lab-plot');
function update(){
 const l=+document.getElementById('latency').value,c=+document.getElementById('cost').value,q=+document.getElementById('quality').value;
 const feasible=rows.map(r=>r.latency_ms<=l&&r.hypothetical_cost<=c&&r.validation_auc>=q);
 let best=-1;rows.forEach((r,i)=>{if(feasible[i]&&(best<0||r.validation_auc>rows[best].validation_auc))best=i;});
 const colors=rows.map((r,i)=>i===best?'#00876C':feasible[i]?'#0072B2':'#A7B3BF');
 Plotly.restyle(chart,{'marker.color':[colors]},[0]);
 Plotly.restyle(chart,{x:[[[l,l],[l,l]]]},[3]);Plotly.restyle(chart,{y:[[[c,c],[c,c]]]},[4]);
 Plotly.restyle(chart,{z:[[[q,q],[q,q]]]},[5]);
 document.getElementById('selection-status').textContent=`${feasible.filter(Boolean).length} feasible; best: ${best<0?'none':rows[best].name}; limits ${l.toFixed(3)} ms / ${c.toFixed(3)} units / AUC ${q.toFixed(3)}`;
 document.getElementById('constraint-table').innerHTML='<table><tr><th>Run</th><th>Latency pass</th><th>Cost pass</th><th>Quality pass</th></tr>'+rows.map(r=>`<tr><td>${r.name}</td><td>${r.latency_ms<=l}</td><td>${r.hypothetical_cost<=c}</td><td>${r.validation_auc>=q}</td></tr>`).join('')+'</table>';
 window.selectionResult={feasible,best};
}
for(const id of ['latency','cost','quality'])document.getElementById(id).addEventListener('input',update);update();
"""
    export_html(fig, path, controls, script)


def dependency_figure(selected="Embedding model"):
    graph = dependency_graph()
    affected = nx.descendants(graph, selected) | {selected}
    positions = dag_positions(graph)
    edges_x, edges_y = [], []
    for a, b in graph.edges:
        edges_x += [positions[a][0], positions[b][0], None]
        edges_y += [positions[a][1], positions[b][1], None]
    fig = go.Figure(go.Scatter(x=edges_x, y=edges_y, mode="lines", line={"color": "#B8C6D3", "width": 1}, hoverinfo="skip", name="Dependencies"))
    fig.add_trace(go.Scatter(x=[positions[n][0] for n in graph], y=[positions[n][1] for n in graph],
                             mode="markers+text", text=["<br>".join(textwrap.wrap(n, 18)) for n in graph],
                             customdata=list(graph), hovertemplate="%{customdata}<extra></extra>",
                             textposition="top center", textfont={"size": 11},
                             marker={"size": 12, "color": [AMBER if n in affected else BLUE for n in graph]}, name="Components"))
    fig.update_xaxes(visible=False, range=[-.7, max(p[0] for p in positions.values()) + .7])
    fig.update_yaxes(visible=False, range=[-6, 6])
    plotly_style(fig, "A component change has downstream obligations", f"Selected: {selected} · {len(affected)-1} downstream components · layout is illustrative; edges run left to right")
    fig.update_layout(height=850, showlegend=False)
    return fig


def dependency_html(path):
    graph = dependency_graph()
    nodes = list(graph)
    controls = '<label>Changed component <select id="component">' + ''.join(f'<option>{n}</option>' for n in nodes) + '</select></label><p id="affected" aria-live="polite"></p>'
    mapping = {n: sorted(nx.descendants(graph, n) | {n}) for n in nodes}
    script = 'const affectedMap=' + json.dumps(mapping) + ';const nodes=' + json.dumps(nodes) + ';' + """
function update(){const name=document.getElementById('component').value;const a=affectedMap[name];
Plotly.restyle('lab-plot',{'marker.color':[nodes.map(n=>a.includes(n)?'#C17C00':'#0072B2')]},[1]);
document.getElementById('affected').textContent=`Downstream of ${name}: ${a.filter(n=>n!==name).join(' · ')}`;
Plotly.relayout('lab-plot',{'title.text':`A component change has downstream obligations<br><sup>Selected: ${name} · ${a.length-1} downstream components · layout is illustrative; edges run left to right</sup>`});
window.affectedComponents=a;}
document.getElementById('component').value='Embedding model';document.getElementById('component').addEventListener('change',update);update();
"""
    export_html(dependency_figure(), path, controls, script)
