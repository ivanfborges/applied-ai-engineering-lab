"""Static and interactive charts for the synthetic cost lab."""

import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from from_scratch import expected_cascade_cost
from visual_engine import (
    TIERS, Policy, break_even_hit, cache_overhead, cascade_boundary, choose_tier,
    context_quality, expected_cache_cost, feasible, frontier, inference_charge, metrics,
    select_policy, simulate,
)
from visual_operations import SCHEDULERS, schedule
from visual_render import BLUE, GOLD, INK, MUTED, RED, TEAL, TIER_COLORS

TOKENS = np.array([
    [400, 1_200, 2_600, 120, 800, 760],
    [400, 1_200, 1_850, 120, 800, 760],
    [400, 560, 1_850, 120, 800, 760],
    [400, 560, 1_100, 120, 800, 760],
    [400, 560, 680, 120, 280, 760],
    [400, 560, 680, 120, 280, 320],
])
TOKEN_STAGES = ("Initial prompt", "Deduplicate", "Summarize history", "Dynamic top-k", "Compress context", "Cap output")
TOKEN_SEGMENTS = ("Instructions", "History", "Retrieved documents", "Query", "Tools", "Reserved output")


def token_case(inp, out, cfg):
    tier = cfg.models[2]
    actual = np.minimum(out, 340)
    quality = tier.quality[1] * context_quality(inp, 2_900, cfg) * context_quality(actual, 340, cfg)
    cost = inference_charge(tier, inp, actual, reasoning=tier.reason_tokens)
    return cost, quality


def token_chart(export, cfg):
    x = np.unique(np.r_[np.linspace(160, 5_400, 120).astype(int), cfg.input_budget])
    costs, qualities = token_case(x, cfg.output_budget, cfg)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=x, y=costs, name="Inference USD")
    fig.add_scatter(x=x, y=qualities, name="Synthetic correctness", secondary_y=True)
    fig.add_scatter(x=[], y=[], name="Cheapest feasible", mode="markers",
                    marker={"color": TEAL, "size": 13, "symbol": "diamond"})
    fig.update_xaxes(title_text="Input tokens")
    fig.update_yaxes(title_text="USD / inference", secondary_y=False)
    fig.update_yaxes(title_text="Synthetic correctness", tickformat=".0%", range=[0, 1.02], secondary_y=True)
    controls = (f'<div class="controls"><label>Quality floor <input id="floor" type="range" min="0" max="1" '
                f'step="0.01" value="{cfg.quality_floor}"></label><output id="decision"></output></div>')
    script = f"""
const grid={json.dumps(x.tolist())}, quality={json.dumps(qualities.tolist())}, cost={json.dumps(costs.tolist())};
const floor=document.getElementById('floor'), decision=document.getElementById('decision');
function refresh() {{
  const i=quality.findIndex(q=>q>=Number(floor.value));
  Plotly.restyle('chart', {{x:[i<0?[]:[grid[i]]],y:[i<0?[]:[cost[i]]]}}, [2]);
  decision.textContent=Number(floor.value).toLocaleString('en',{{style:'percent'}})+
    (i<0?' · No feasible input on this grid':' · '+grid[i]+' tokens · USD '+cost[i].toFixed(5));
}}
floor.addEventListener('input',refresh); refresh();
"""
    export.html("01_token_budget_quality.html", fig, "Token budget and synthetic quality",
                "A saturating context-retention curve determines correctness. Billing uses actual output and configured reasoning tokens.",
                controls=controls, script=script)


def cache_charts(export, cfg):
    x = np.linspace(0, 1, 61)
    tokens, out = cfg.input_budget, min(250, cfg.output_budget)
    model = cfg.models[2]
    miss = float(inference_charge(model, tokens, out, reasoning=model.reason_tokens, config=cfg))
    covered = int(tokens * cfg.cache_coverage)
    hit = float(inference_charge(model, tokens, out, covered, model.reason_tokens, config=cfg))
    overhead = cache_overhead(cfg)
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    ax.axhline(miss, color=INK, linestyle="--", label="No-cache baseline")
    for multiplier in (0.0, 1.0, 3.0):
        value = multiplier * overhead
        ax.plot(x, expected_cache_cost(x, miss, hit, value), label=f"Overhead USD {value:.5f}")
        threshold = break_even_hit(miss, hit, value)
        if 0 <= threshold <= 1:
            ax.scatter(threshold, miss, s=30)
    ax.set(xlabel="Request-level hit probability", ylabel="Expected USD / request",
           title=f"Prefix-cache break-even at {cfg.cache_coverage:.0%} token coverage")
    ax.grid()
    ax.legend()
    export.png("02_cache_hit_rate_vs_cost.png", fig)

    coverage = x
    hits = inference_charge(model, tokens, out, (tokens * coverage).astype(int), model.reason_tokens, config=cfg)
    cost = expected_cache_cost(x[None, :], miss, hits[:, None], overhead)
    figure = go.Figure([
        go.Surface(x=x, y=coverage, z=np.where(cost >= miss, cost, np.nan),
                   colorscale=[[0, BLUE], [1, BLUE]], showscale=False, name="Cost at or above baseline"),
        go.Surface(x=x, y=coverage, z=np.full_like(cost, miss), opacity=0.34, showscale=False,
                   colorscale=[[0, "#8196b5"], [1, "#8196b5"]], name="No cache"),
        go.Surface(x=x, y=coverage, z=np.where(cost < miss, cost, np.nan),
                   colorscale=[[0, TEAL], [1, TEAL]], showscale=False, name="Net saving"),
    ])
    scene(figure, "Request hit probability", "Input token coverage", "Expected USD / request")
    figure.update_layout(scene_xaxis_tickformat=".0%", scene_yaxis_tickformat=".0%", scene_zaxis_tickformat=".4f")
    export.html("02_cache_economics_3d.html", figure, "Prefix-cache economics",
                f"Teal indicates net savings; blue indicates cost at or above the gray uncached baseline. "
                f"Amortized overhead is USD {overhead:.5f} per eligible lookup.")

    discounts = x
    eligible_saving = (model.rates.input - model.rates.cached_input) * covered / 1e9
    headroom = np.outer(discounts, x) * eligible_saving
    fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    image = ax.imshow(headroom, origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap="viridis")
    if headroom.min() < overhead < headroom.max():
        contour = ax.contour(x, discounts, headroom, levels=[overhead], colors="white")
        ax.clabel(contour, fmt={overhead: "Configured overhead"})
    fig.colorbar(image, ax=ax, label="Maximum break-even overhead (USD / request)")
    ax.set(xlabel="Request-level hit probability", ylabel="Fraction of cached-rate saving",
           title=f"Maximum cache overhead at {cfg.cache_coverage:.0%} token coverage")
    export.png("02_cache_break_even_heatmap.png", fig)
    return {"overhead": overhead, "miss": miss, "hit": hit,
            "break_even": break_even_hit(miss, hit, overhead) if miss > hit else None}


def scene(figure, x, y, z):
    figure.update_layout(scene={
        "xaxis_title": x, "yaxis_title": y, "zaxis_title": z,
        "camera": {"eye": {"x": 1.48, "y": -1.62, "z": 1.05}},
        "aspectmode": "cube",
    })


def routing_charts(export, tasks, cfg):
    axis = np.linspace(0, 1, 61)
    colors = [(point, color) for i, color in enumerate(TIER_COLORS) for point in (i / 3, (i + 1) / 3)]
    tiers = choose_tier(axis[None, :], axis[:, None], cfg.route_low, cfg.route_high)
    fig = go.Figure(go.Heatmap(
        x=axis, y=axis, z=tiers, zmin=-0.5, zmax=2.5, colorscale=colors,
        colorbar={"tickvals": [0, 1, 2], "ticktext": list(TIERS)},
        hovertemplate="Complexity %{x:.2f}<br>Risk %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Estimated complexity", yaxis_title="Estimated business risk")
    controls = f"""<div class="controls"><label>Small / medium threshold
<input type="range" min="0" max="1" step="0.01" id="low" value="{cfg.route_low}"></label>
<label>Medium / premium threshold
<input type="range" min="0" max="1" step="0.01" id="high" value="{cfg.route_high}"></label>
<output id="thresholds"></output></div>"""
    script = f"""
const axis={json.dumps(axis.tolist())}, low=document.getElementById('low'), high=document.getElementById('high');
function refresh(event) {{
 let l=Number(low.value), h=Number(high.value);
 if(l>h) {{ if(event?.target===low) {{high.value=l; h=l;}} else {{low.value=h; l=h;}} }}
 const z=axis.map(y=>axis.map(x=>Math.max(x,y)<l?0:Math.max(x,y)<h?1:2));
 Plotly.restyle('chart',{{z:[z]}},[0]);
 document.getElementById('thresholds').textContent=l.toFixed(2)+' / '+h.toFixed(2);
}}
low.addEventListener('input',refresh); high.addEventListener('input',refresh); refresh();
"""
    export.html("03_routing_decision_boundary.html", fig, "Model routing decision regions",
                "The router takes the maximum of estimated complexity and risk. Simulation errors can move a request one tier away.",
                controls=controls, script=script)
    aggression = np.linspace(0, 1, 19)
    errors = np.linspace(0, 1, 19)
    z = np.empty((len(errors), len(aggression)))
    quality = np.empty_like(z)
    for i, error in enumerate(errors):
        for j, a in enumerate(aggression):
            settings = replace(cfg, route_low=cfg.route_low + a * (1 - cfg.route_low),
                               route_high=cfg.route_high + a * (1 - cfg.route_high), route_error=error)
            row = metrics(simulate(tasks, Policy("Routed", route=True), settings))
            z[i, j], quality[i, j] = row["per_task"], row["quality"]
    fig = go.Figure(go.Surface(x=aggression, y=errors, z=z, surfacecolor=quality,
                               colorscale="Viridis", colorbar={"title": "Success"}, cmin=0, cmax=1,
                               hovertemplate="Aggressiveness %{x:.2f}<br>Error %{y:.2f}<br>USD %{z:.5f}<br>Success %{surfacecolor:.1%}<extra></extra>"))
    scene(fig, "Routing aggressiveness", "Adjacent-tier error probability", "USD / offered task")
    export.html("03_routing_cost_quality_3d.html", fig, "Imperfect routing cost and quality",
                "Aggressiveness shifts both cutoffs upward. The height and color come from paired replays of the same tasks.")


def cascade_charts(export, cfg):
    x = np.linspace(0, 1, 61)
    ratios = np.linspace(0, 1.2, 61)
    premium = max(1e-9, float(inference_charge(cfg.models[2], cfg.input_budget, min(240, cfg.output_budget),
                                                reasoning=cfg.models[2].reason_tokens)))
    validation_ratio = cfg.validation_cost / premium
    cost = np.array([[expected_cascade_cost(float(r), validation_ratio, 1, float(p)) for p in x]
                     for r in ratios])
    lines = np.linspace(0, max(0, 1 - validation_ratio), 61)
    figure = go.Figure([
        go.Surface(x=x, y=ratios, z=cost, colorscale="Teal", colorbar={"title": "Cost ratio"}),
        go.Surface(x=x, y=ratios, z=np.ones_like(cost), opacity=0.30, showscale=False,
                   colorscale=[[0, "#8196b5"], [1, "#8196b5"]]),
    ])
    if validation_ratio < 1:
        figure.add_trace(go.Scatter3d(x=1 - validation_ratio - lines, y=lines, z=np.ones_like(lines),
                                      mode="lines", line={"color": GOLD, "width": 8}, name="Break-even"))
    scene(figure, "Fallback probability", "Small / premium cost", "Cascade / premium cost")
    export.html("04_cascade_cost_surface.html", figure, "Cascade break-even surface",
                f"Small/premium + validation/premium + fallback probability. Validation/premium is {validation_ratio:.2%}. The plane is direct premium.")
    return validation_ratio


def batching_charts(export, workload, cfg):
    arrivals, lengths = workload
    sizes = tuple(range(1, 13))
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Throughput (tasks/s)", "Mean task latency (s)", "P95 task latency (s)", "Estimated USD / task",
    ))
    for color, mode in zip((BLUE, TEAL, GOLD, RED), SCHEDULERS):
        rows = [schedule(arrivals / cfg.arrival_rate, lengths, s, mode, cfg).metrics() for s in sizes]
        for i, key in enumerate(("throughput", "mean", "p95", "cost")):
            y = [r[key] / len(arrivals) if key == "cost" else r[key] for r in rows]
            fig.add_trace(go.Scatter(x=sizes, y=y, mode="lines+markers", name=mode, legendgroup=mode,
                                     showlegend=i == 0, line={"color": color}), row=i // 2 + 1, col=i % 2 + 1)
    fig.update_xaxes(title_text="Concurrent slots")
    export.html("05_batch_size_tradeoff.html", fig, "Batch size and scheduling trade-offs",
                "Static groups wait for capacity or timeout. Continuous decoding reuses slots. Managed async adds a release delay and a fictional tariff.")
    rates = np.linspace(cfg.arrival_rate * 0.33, cfg.arrival_rate * 3, 22)
    waits = [[schedule(arrivals / r, lengths, size, "Static batch", cfg).metrics()["wait"] for size in sizes]
             for r in rates]
    fig = go.Figure(go.Surface(x=sizes, y=rates, z=waits, colorscale="Teal", colorbar={"title": "Seconds"}))
    scene(fig, "Static batch size", "Arrival rate (tasks/s)", "Mean wait before decode (s)")
    export.html("05_batching_tradeoff_3d.html", fig, "Static-batch waiting surface",
                "The same interarrival draws are rescaled to each arrival rate. Timeout and setup can dominate at low traffic; this is a synthetic scheduler.")


def policy_chart(export, rows, cfg):
    labels = [r["name"] for r in rows]
    catalog = {
        "per_task": ("USD / offered task", [r["per_task"] for r in rows]),
        "per_success": ("USD / success", [r["per_success"] for r in rows]),
        "cost": ("Total USD", [r["cost"] for r in rows]),
        "successes": ("Successful tasks", [r["successes"] for r in rows]),
        "failures": ("Failed tasks", [r["failures"] for r in rows]),
        "mean": ("Mean simulated latency (s)", [r["mean"] for r in rows]),
        "p95": ("P95 simulated latency (s)", [r["p95"] for r in rows]),
        "monthly": ("Projected monthly USD", [r["per_task"] * cfg.monthly_volume for r in rows]),
    }
    fig = go.Figure(go.Bar(x=labels, y=catalog["per_success"][1],
                           marker_color=[BLUE, TEAL, GOLD, BLUE, TEAL, RED, GOLD, RED]))
    fig.update_layout(yaxis_title=catalog["per_success"][0],
                      xaxis={"tickangle": -21, "automargin": True})
    options = "".join(f'<option value="{key}" {"selected" if key == "per_success" else ""}>{label}</option>'
                      for key, (label, _) in catalog.items())
    controls = f'<div class="controls"><label>Metric <select id="metric">{options}</select></label><output id="undefined"></output></div>'
    script = f"""
const catalog={json.dumps(catalog)}, select=document.getElementById('metric');
function refresh() {{
 const [label, values]=catalog[select.value];
 const numbers=values.filter(x=>x!==null);
 const logarithmic=numbers.length && Math.min(...numbers)>0 && Math.max(...numbers)/Math.min(...numbers)>15;
 Plotly.update('chart',{{y:[values]}},{{'yaxis.title.text':label,
  'yaxis.type':logarithmic?'log':'linear','yaxis.autorange':true}},[0]);
 document.getElementById('undefined').textContent=values.some(x=>x===null)?
  'Blank bar: no successes, so the ratio is undefined.':(logarithmic?'Logarithmic scale':'');
}}
select.addEventListener('change',refresh); refresh();
"""
    export.html("07_policy_comparison.html", fig, "Compare paired inference policies",
                f"Choose a metric, including a linear monthly projection at {cfg.monthly_volume:,} offered tasks with the same workload mix.",
                controls=controls, script=script)


def pareto_charts(export, rows, cfg):
    flags = frontier(rows)
    valid = [{**r, "frontier": bool(flag)} for r, flag in zip(rows, flags) if r["per_success"] is not None]
    controls = f"""<div class="controls">
<label>Minimum success <input id="quality" type="number" value="{cfg.quality_floor}" min="0" max="1" step=".01"></label>
<label>Max P95 (s) <input id="latency" type="number" value="{cfg.p95_limit}" min="0" step=".1"></label>
<label>Max failure <input id="failure" type="number" value="{cfg.failure_limit}" min="0" max="1" step=".01"></label>
<label>Max USD/task <input id="budget" type="number" value="{cfg.policy_budget}" min="0" step=".001"></label>
<output id="choice"></output></div>"""
    for dimensional in (False, True):
        fig = go.Figure()
        base = "Dominated" if dimensional else "All policies · color = P95"
        for name, color in ((base, "#9daec5"), ("Pareto efficient", TEAL), ("Feasible", BLUE), ("Lowest feasible cost", GOLD)):
            marker = {"size": 7, "color": color}
            if name == "Lowest feasible cost":
                marker.update(size=12, symbol="diamond")
            elif name in ("Pareto efficient", "Feasible"):
                marker.update(symbol="circle-open", size=11 if name == "Pareto efficient" else 8)
            if dimensional:
                fig.add_trace(go.Scatter3d(x=[], y=[], z=[], text=[], mode="markers", name=name,
                                           marker=marker, hovertemplate="%{text}<extra></extra>"))
            else:
                if name == base:
                    marker.update(color=[], colorscale="Viridis", showscale=True, colorbar={"title": "P95 (s)"})
                fig.add_trace(go.Scatter(x=[], y=[], text=[], mode="markers", name=name, marker=marker,
                                         hovertemplate="%{text}<extra></extra>"))
        if dimensional:
            scene(fig, "USD / success", "P95 simulated latency (s)", "Synthetic success rate")
            fig.update_layout(scene_zaxis_tickformat=".0%", legend={"orientation": "h"})
        else:
            fig.update_layout(xaxis_title="USD / success", yaxis_title="Synthetic success rate",
                              yaxis_tickformat=".0%", legend={"orientation": "h", "y": 1.11})
        script = f"""
const rows={json.dumps(valid)}, three={str(dimensional).lower()};
const controls=['quality','latency','failure','budget'].map(x=>document.getElementById(x));
function refresh() {{
 const [q,l,f,b]=controls.map(x=>Number(x.value));
 const feasible=rows.filter(r=>r.quality>=q && 1-r.quality<=f+1e-12 && r.p95<=l && r.per_task<=b)
  .sort((a,b)=>a.per_success-b.per_success);
 const groups=[three?rows.filter(r=>!r.frontier):rows,rows.filter(r=>r.frontier),feasible,feasible.slice(0,1)];
 const data={{x:groups.map(g=>g.map(r=>r.per_success)),
   y:groups.map(g=>g.map(r=>three?r.p95:r.quality)),
   text:groups.map(g=>g.map(r=>r.name+' · USD '+r.per_success.toFixed(5)+'/success<br>'+
    (100*r.quality).toFixed(1)+'% success · P95 '+r.p95.toFixed(2)+' s<br>Input '+r.input_budget+
    ' · route low '+r.low.toFixed(2)+' · cache hit '+r.hit+' · coverage '+r.coverage+
    '<br>Detection '+r.detection+' · fallback '+r.cascade+' · batch '+r.batch))}};
 if(three) data.z=groups.map(g=>g.map(r=>r.quality));
 Plotly.restyle('chart',data,[0,1,2,3]);
 if(!three) Plotly.restyle('chart',{{'marker.color':[groups[0].map(r=>r.p95)]}},[0]);
 document.getElementById('choice').textContent=feasible.length?
  feasible.length+' feasible · '+feasible[0].name+' · USD '+feasible[0].per_success.toFixed(5)+'/success':
  'No feasible configuration';
}}
controls.forEach(x=>x.addEventListener('input',refresh)); refresh();
"""
        suffix = "_3d" if dimensional else ""
        export.html(f"08_pareto_frontier{suffix}.html", fig, "Cost, quality and latency frontier",
                    "Every point is a paired synthetic replay. Adjust feasibility limits independently of three-objective dominance.",
                    controls=controls, script=script)
    return {"grid": len(rows), "pareto": int(flags.sum()), "feasible": sum(feasible(row, cfg) for row in rows),
            "selected": select_policy(rows, cfg)}


def heatmap(export, filename, x, y, values, title, xlabel, ylabel, unit):
    fig, ax = plt.subplots(figsize=(8.1, 4.7), layout="constrained")
    mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(values), shading="nearest", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label=unit)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if not np.isfinite(values).any():
        ax.text(0.5, 0.5, "No successful tasks on this grid", transform=ax.transAxes,
                ha="center", color=INK, bbox={"facecolor": "white"})
    export.png(filename, fig)


def sensitivity_charts(export, tasks, cfg):
    budget = np.unique(np.linspace(max(1, cfg.input_budget // 10), cfg.input_budget * 2, 23).astype(int))
    probabilities = np.linspace(0, 1, 23)
    cache_cost = np.empty((23, len(budget)))
    cache_success = np.empty_like(cache_cost)
    routing_success = np.empty_like(cache_cost)
    validation_cost = np.empty((23, 23))
    validation_success = np.empty_like(validation_cost)
    validation_policy = Policy("Small-first", initial=0, cascade=True)
    for i, p in enumerate(probabilities):
        for j, tokens in enumerate(budget):
            row = metrics(simulate(tasks, Policy("Cache", input_budget=int(tokens), cache=True),
                                   replace(cfg, cache_hit=p)))
            cache_cost[i, j] = row["per_task"]
            cache_success[i, j] = np.nan if row["per_success"] is None else row["per_success"]
            route = replace(cfg, route_low=cfg.route_low + p * (1 - cfg.route_low),
                            route_high=cfg.route_high + p * (1 - cfg.route_high))
            row = metrics(simulate(tasks, Policy("Routing", route=True, input_budget=int(tokens)), route))
            routing_success[i, j] = np.nan if row["per_success"] is None else row["per_success"]
        for j, detection in enumerate(probabilities):
            row = metrics(simulate(tasks, validation_policy, replace(cfg, false_reject=p, detection=detection)))
            validation_cost[i, j], validation_success[i, j] = row["per_task"], row["quality"]
    heatmap(export, "09_cost_sensitivity_heatmap.png", budget, probabilities, cache_success,
            "Context budget and cache reuse", "Input token cap", "Prefix hit probability", "USD / success")
    heatmap(export, "09_validator_sensitivity_heatmap.png", probabilities, probabilities, validation_success,
            "Validator behavior and final success", "Incorrect-answer detection", "False rejection", "Success rate")
    specs = (
        (budget, probabilities, cache_cost, "A · Prefix cache", "Input token cap", "Prefix hit probability", "USD / task"),
        (budget, probabilities, routing_success, "B · Routed tasks", "Input token cap", "Routing aggressiveness", "USD / success"),
        (probabilities, probabilities, validation_cost, "C · Small-first cascade", "Detection probability", "False rejection", "USD / task"),
    )
    fig = go.Figure()
    buttons = []
    for i, (x, y, z, label, xt, yt, zt) in enumerate(specs):
        fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale="Viridis", visible=i == 0, colorbar={"title": zt}))
        buttons.append({"label": label, "method": "update", "args": [
            {"visible": [j == i for j in range(3)]},
            {"scene.xaxis.title.text": xt, "scene.yaxis.title.text": yt, "scene.zaxis.title.text": zt},
        ]})
    scene(fig, *specs[0][4:])
    fig.update_layout(updatemenus=[{"buttons": buttons, "x": 0, "y": 1.10, "xanchor": "left"}])
    export.html("09_optimization_surface_3d.html", fig, "Three sensitivity surfaces",
                "A varies billed input and prefix reuse. B also changes tier assignment and evidence retention. C varies both validator errors, changing spend on escalation.")
