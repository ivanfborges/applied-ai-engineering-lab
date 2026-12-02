"""Headless scientific rendering and self-contained offline HTML helpers."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import networkx as nx
import numpy as np
from plotly.offline import get_plotlyjs

BLUE, TEAL, ORANGE, RED, GREEN, GRAY = (
    "#2874A6", "#087F8C", "#BD6100", "#BD3544", "#287D3C", "#697786"
)
PALETTE = [BLUE, TEAL, ORANGE, GREEN, RED]


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white",
                         "savefig.facecolor": "white", "svg.fonttype": "none"})


def figure(path, draw, size=(10, 6)):
    fig = plt.figure(figsize=size, layout="constrained")
    draw(fig)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animation(path, frames, draw, size=(11, 6.5), fps=2):
    fig = plt.figure(figsize=size, layout="constrained")

    def update(index):
        fig.clear()
        draw(fig, index)

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, repeat=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)


def graph(ax, nodes, edges, active=None, executed=(), labels=None, positions=None,
          title="", decision=()):
    network = nx.DiGraph()
    network.add_nodes_from(nodes)
    network.add_edges_from(edges)
    positions = positions or nx.spring_layout(network, seed=89)
    node_colors = [GREEN if n in {"Success", "Finish", "Return"} and n == active else
                   ORANGE if n in decision and n == active else
                   TEAL if n == active else "#E7EDF2" for n in nodes]
    nx.draw_networkx_nodes(network, positions, ax=ax, node_color=node_colors,
                           edgecolors=[TEAL if n == active else GRAY for n in nodes],
                           node_size=2100, linewidths=1.3)
    for node, (x, y) in positions.items():
        ax.text(x, y, node.replace(" ", "\n"), ha="center", va="center", fontsize=8,
                color="white" if node == active else "#102B3F", zorder=4)
    nx.draw_networkx_edges(network, positions, ax=ax, edge_color="#B5C1CC",
                           arrowsize=13, node_size=2100, style="dashed",
                           connectionstyle="arc3,rad=0.06")
    visited = [e for e in executed if network.has_edge(*e)]
    if visited:
        nx.draw_networkx_edges(network, positions, ax=ax, edgelist=visited,
                               edge_color=TEAL, width=2.2, arrowsize=15,
                               node_size=2100, connectionstyle="arc3,rad=0.06")
    if labels:
        nx.draw_networkx_edge_labels(network, positions, ax=ax, edge_labels=labels,
                                     font_size=7, rotate=False)
    ax.set_title(title, fontsize=11)
    ax.margins(.25)
    ax.set_axis_off()


def input_range(name, label, value, low, high, step=.1):
    return (f'<label>{html.escape(label)} <output id="{name}Value">{value}</output>'
            f'<input aria-label="{html.escape(label)}" id="{name}" type="range" '
            f'min="{low}" max="{high}" step="{step}" value="{value}"></label>')


def select(name, label, values):
    return (f'<label>{html.escape(label)}<select id="{name}" aria-label="{html.escape(label)}">'
            + ''.join(f'<option value="{html.escape(str(v))}">{html.escape(str(v))}</option>'
                      for v in values) + '</select></label>')


def page(path, title, explanation, controls, data, script):
    payload = json.dumps(data, allow_nan=False, default=lambda a: a.tolist()).replace('<', '\\u003c')
    content = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TITLE</title>
<style>
body{margin:0;background:#F4F7FA;color:#153044;font:16px/1.5 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:24px}h1{font-size:28px;margin:0 0 8px}
.controls{display:flex;flex-wrap:wrap;gap:18px;padding:16px;background:white;border-radius:8px}
label{display:flex;flex-direction:column;font-weight:600;font-size:14px;min-width:150px}
select,button{font:inherit;padding:8px;border:1px solid #697786;border-radius:5px;background:white;color:#153044}
button{cursor:pointer}input{accent-color:#087F8C}#plot{height:530px}#secondary{min-height:120px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:#E8EFF4;border-radius:8px}
.note{max-width:1100px}a{color:#1A6185}output{font-weight:400} .plots{background:white;margin-top:16px}
</style><main><a href="index.html">← Learning lab</a><h1>TITLE</h1><p class="note">EXPLANATION</p>
<div class="controls">CONTROLS</div><div class="plots"><div id="plot"></div><div id="secondary"></div></div>
<pre id="state" aria-live="polite"></pre><p>Synthetic educational model · no LLM, cloud API or production benchmark.</p>
</main><script>PLOTLY</script><script>
const DATA=PAYLOAD;
const el=id=>document.getElementById(id), value=id=>+el(id).value;
const layout={paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'system-ui',size:14,color:'#153044'},margin:{l:65,r:30,t:60,b:65}};
const config={responsive:true,displaylogo:false};
let revision=0; window.labState={};
async function finish(state,promises=[]){const current=++revision;document.body.dataset.ready='false';
 await Promise.all(promises);if(current!==revision)return;
 window.labState=state;el('state').textContent=JSON.stringify(state,null,2);document.body.dataset.ready='true';}
SCRIPT
for(const control of document.querySelectorAll('input,select'))control.addEventListener('input',()=>{
 for(const input of document.querySelectorAll('input')){const output=el(input.id+'Value');if(output)output.textContent=input.value;}render();});
render();
</script></html>'''
    for key, val in [('TITLE', html.escape(title)), ('EXPLANATION', html.escape(explanation)),
                     ('CONTROLS', controls), ('PLOTLY', get_plotlyjs()), ('PAYLOAD', payload), ('SCRIPT', script)]:
        content = content.replace(key, val)
    Path(path).write_text(content, encoding="utf-8")


def timeline(ax, records, title, upto=None):
    max_calls = max(r["calls"] for r in records)
    for row, record in enumerate(records):
        for event in record["trace"]:
            if upto is not None and event["step"] > upto:
                continue
            color = RED if event["observation"] == "transport_failure" else (
                GREEN if event["observation"] in {"delivered", "in_transit", "processing"} else BLUE)
            ax.barh(row, .83, left=event["step"] - .4, color=color, alpha=.85)
            ax.text(event["step"], row, f'{event["action"]}\n{event["observation"]}',
                    ha="center", va="center", fontsize=8, color="white")
        visible = [event for event in record["trace"] if upto is None or event["step"] <= upto]
        complete = upto is None or upto >= record["calls"]
        label = next((e["observation"] for e in visible
                      if e["observation"] in {"processing", "delivered", "in_transit"}), None)
        phase = record["reason"] if complete else "running"
        visible_cost = sum(event["cost"] for event in visible)
        ax.text(max_calls + .6, row, f"{label or ('unresolved' if complete else 'pending')}\n{phase}\ncost={visible_cost}", va="center", fontsize=9)
    ax.set(yticks=range(len(records)), yticklabels=[r["mode"] for r in records],
           xlim=(.4, max_calls + 2.5), xticks=range(1, max_calls + 1),
           xlabel="Executed tool call (logical step; not elapsed time)", title=title)
    ax.invert_yaxis()


def table_plot(ax, headers, rows, title):
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title(title, pad=20)
