"""Hypothetical instance lifecycle, economics and enterprise architecture."""

from __future__ import annotations

from dataclasses import asdict
from bisect import bisect_right

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from serving_experiments import range_controls
from serving_render import COLORS, INK, MUTED, Panel, Span, chart, path_gif, timeline_gif, timeline_html
from serving_simulation import Policy, cost_per_success, simulate, workload


def _scale_replay(gallery, runs):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.1))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.12, top=0.78, wspace=0.25, hspace=0.53)
    fig.text(0.055, 0.933, "Warm capacity changes the startup exposure", weight="bold", size=20, color=INK)
    fig.text(0.055, 0.872, "Purple live instances · blue warm instances · orange queue depth (right scale)", size=9, color=MUTED)
    clock = fig.text(0.95, 0.935, "", ha="right", family="monospace", color=INK)
    artists = []
    horizon = next(iter(runs.values())).policy.horizon
    max_depth = max(run.metrics()["peak_queue"] for run in runs.values())
    for axis, (label, run) in zip(axes.flat, runs.items()):
        axis.set(title=label, xlim=(0, horizon), ylim=(0, max(s.live for s in run.snapshots) + 0.5),
                 ylabel="Instances", xlabel="Simulated time (s)")
        axis.tick_params(labelsize=8)
        right = axis.twinx()
        right.set(ylim=(0, max(2, max_depth + 1)), ylabel="Queue")
        right.tick_params(labelsize=8, colors=COLORS["wait"])
        right.grid(False)
        times = [row.time for row in run.snapshots]
        fields = [[getattr(row, field) for row in run.snapshots] for field in ("live", "warm", "depth")]
        lines = []
        for target, values, name in zip((axis, axis, right), fields, ("cold", "warm", "wait")):
            target.step(times, values, where="post", alpha=0.20, color=COLORS[name])
            line, = target.step([], [], where="post", color=COLORS[name], lw=1.8)
            lines.append(line)
        marker = axis.axvline(0, color=INK, alpha=0.5)
        detail = axis.text(0.05, 0.88, "", transform=axis.transAxes, color=INK, size=7,
                           bbox={"facecolor": "#f3f7fb", "edgecolor": "none", "alpha": 0.9})
        artists.append((run, times, fields, lines, marker, detail))

    def draw(now):
        clock.set_text(f"t = {now:5.2f} s")
        for run, times, fields, lines, marker, detail in artists:
            index = max(0, bisect_right(times, now) - 1)
            for line, field in zip(lines, fields):
                line.set_data([*times[:index + 1], now], [*field[:index + 1], field[index]])
            marker.set_xdata([now, now])
            snap = run.snapshots[index]
            detail.set_text(f"{snap.busy} busy slots · {snap.rejected} rejected · {snap.completed} completed")

    gallery.gif("serverless_autoscaling.gif", fig, draw, np.linspace(0, horizon, gallery.frames))


def autoscaling(gallery, options):
    horizon = options.duration or 30
    rate, service = options.arrival_rate or 7, options.service_rate or 7
    traffic = options.traffic or "time-varying"
    requests = workload(rate, horizon, service, traffic, options.seed)
    minimum = max(1, options.workers)
    limit = max(minimum, options.max_workers)
    scalable = dict(max_workers=limit, startup=options.startup, model_load=options.model_load,
                    scale_interval=options.scale_interval, scale_threshold=options.scale_threshold,
                    idle_timeout=options.idle_timeout)
    common = dict(concurrency=options.concurrency, queue_capacity=max(4, options.queue_capacity),
                  deadline=options.deadline)
    policies = {
        "Scale to zero": Policy(horizon, workers=0, **common, **scalable),
        "Warm floor": Policy(horizon, workers=minimum, **common, **scalable),
        "Fixed provisioned": Policy(horizon, workers=limit, **common),
        "Autoscaled containers": Policy(horizon, workers=min(limit, max(2, minimum)), **common, **scalable),
    }
    runs = {name: simulate(requests, policy, options.seed) for name, policy in policies.items()}
    _scale_replay(gallery, runs)
    panels = []
    for name in ("Scale to zero", "Warm floor"):
        run = runs[name]
        spans = []
        rows = [f"Replica {i + 1}" for i in range(min(5, len(run.instances)))]
        for i, (row, instance) in enumerate(zip(rows, run.instances)):
            loaded = min(instance.since + options.startup, instance.ready_at, horizon)
            if instance.ready_at > instance.since:
                spans.append(Span(row, instance.since, loaded, "cold", "container start"))
                spans.append(Span(row, loaded, min(instance.ready_at, horizon), "wait", "model load"))
            end = instance.stopped if instance.stopped is not None else horizon
            if instance.ready_at < end:
                spans.append(Span(row, instance.ready_at, end, "warm", "available"))
            spans.extend(Span(row, attempt.start, min(attempt.finish, horizon), "online", "busy")
                         for trace in run.traces for attempt in trace.attempts if attempt.worker == i)
        panels.append(Panel(name, rows or ["No replica"], spans))
    timeline_gif(gallery, "cold_start_comparison.gif", "Cold initialization and warm execution",
                 "Cold startup and model load occupy simulated time before a new replica is ready",
                 panels, horizon)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), layout="constrained", sharex=True)
    fig.suptitle("Completed latency by startup attribution", color=INK, weight="bold")
    for index, cold in enumerate((True, False)):
        for name, run in runs.items():
            latencies = np.sort([(row.completion - row.request.arrival) * 1000 for row in run.traces
                                 if row.completion is not None and any(a.cold for a in row.attempts) == cold])
            if len(latencies):
                axes[index].step(latencies, np.arange(1, len(latencies) + 1) / len(latencies),
                                 where="post", label=f"{name} · n={len(latencies)}")
        axes[index].set(title="First batch waited for a replica" if cold else "Other completed requests",
                        xlabel="Simulated response (ms)", ylabel="Empirical CDF")
        if axes[index].lines:
            axes[index].legend(frameon=False, fontsize=7)
    gallery.png("cold_vs_warm_latency.png", fig)

    plot = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         subplot_titles=("Live and warm instance counts", "Queue depth and rejections"))
    names = list(runs)
    for name, run in runs.items():
        for field, row in (("live", 1), ("warm", 1), ("depth", 2), ("rejected", 2)):
            plot.add_scatter(x=[s.time for s in run.snapshots], y=[getattr(s, field) for s in run.snapshots],
                             name=field, visible=name == names[0], line_shape="hv", row=row, col=1)
    plot.update_layout(updatemenus=[{"x": 0, "y": 1.23, "buttons": [
        {"label": name, "method": "update",
         "args": [{"visible": [i // 4 == index for i in range(4 * len(names))]}]}
        for index, name in enumerate(names)
    ]}])
    plot.update_xaxes(title="Simulated time (s)", row=2, col=1)
    gallery.html("instance_scaling_timeline.html", "Cold startup, steady traffic and recovery", "Hypothetical scaling policy",
                 "The policy checks queue pressure periodically. It starts at most one instance each check, and removes one idle replica after an idle cooldown while respecting the warm floor. An initially warm replica skips startup. Cold attribution identifies the first batch on a new instance that arrived before readiness. Other saturated requests can still wait behind startup.",
                 chart(plot, "Select a capacity policy", height=650), gif="serverless_autoscaling.gif")
    return {"traffic": traffic, "arrival_rate": rate, "service_rate_per_slot": service,
            "policies": {k: asdict(v) for k, v in policies.items()},
            "instance_events": {k: run.instance_events for k, run in runs.items()},
            "observations": {k: run.metrics() for k, run in runs.items()}}


def containerized(gallery, _options):
    horizon = 11.0
    replica_rows = ["v1-a", "v1-b", "v2-a", "Routing"]
    spans = [
        Span("v1-a", 0, 11, "warm", "healthy / ready"),
        Span("v1-b", 1, 2, "cold", "start"), Span("v1-b", 2, 3, "wait", "load"),
        Span("v1-b", 3, 5, "warm", "ready"), Span("v1-b", 5, 6, "error", "unhealthy"),
        Span("v2-a", 3.5, 4.35, "cold", "start"), Span("v2-a", 4.35, 5.6, "wait", "load"),
        Span("v2-a", 5.6, 8.2, "warm", "ready"), Span("v2-a", 8.2, 11, "batch", "drained"),
        Span("Routing", 0, 6, "online", "100% v1"),
        Span("Routing", 6, 8, "async", "25% canary"),
        Span("Routing", 8, 11, "online", "100% v1"),
    ]
    deliveries = []
    for i in range(22):
        now = i * 0.48 + 0.18
        if 6 <= now < 8 and i % 4 == 0:
            replica = "v2-a"
        elif 3 <= now < 5 and i % 2 == 0:
            replica = "v1-b"
        else:
            replica = "v1-a"
        spans.append(Span(replica, now, min(now + 0.16, horizon), "online", "routed"))
        deliveries.append({"time_s": round(now, 3), "replica": replica})
    panel = Panel("Replica readiness and routing", replica_rows, spans)
    timeline_gif(gallery, "model_version_rollout.gif", "Readiness gates a canary rollout",
                 "Blue pulses mark routed requests · red replica is removed · rollback restores the v1 route",
                 [panel], horizon)
    routes = [
        (["Container image", "Python runtime", "ML dependencies", "Model artifact", "Inference app", "Readiness gate"],
         "warm", [(0, 3.0), (3.5, 2.1)]),
        (["Request", "Load balancer", "Health gate", "Ready replicas", "Version route", "Response"], "online",
         [(row["time_s"], 0.43) for row in deliveries if row["time_s"] < 10.5]),
    ]
    path_gif(gallery, "containerized_serving_lifecycle.gif", "Packages become routable replicas",
             "Image contents are portable packaging · a hypothetical orchestrator owns readiness, health and routing",
             routes, horizon, status=lambda t: "Canary policy 25% v2" if 6 <= t < 8 else "Route policy 100% v1")
    return {"routed_requests": deliveries, "canary_window_s": [6, 8], "target_fraction": 0.25,
            "readiness_s": {"v1-a": 0, "v1-b": 3, "v2-a": 5.6},
            "health_removed_s": 5, "rollback_s": 8}


def _frontier(rows):
    ordered = sorted((row for row in rows if row["cost_per_success"] is not None and row["p95_ms"] is not None),
                     key=lambda row: (row["p95_ms"], row["cost_per_success"]))
    chosen = []
    lowest = float("inf")
    for row in ordered:
        if row["cost_per_success"] < lowest:
            chosen.append(row)
            lowest = row["cost_per_success"]
    return chosen


def costs(gallery, options):
    horizon, service = options.duration or 14, options.service_rate or 7
    rate = options.arrival_rate or 10
    rates = sorted({round(rate * frac, 3) for frac in (0.35, 0.65, 1, 1.5, 2, 2.6)})
    limits = list(range(1, options.max_workers + 1))
    rates_model = {key: value for key, value in asdict(options).items() if key.endswith("_cost")}
    rows = []
    for arrival in rates:
        requests = workload(arrival, horizon, service, options.traffic or "bursty", options.seed)
        for workers in limits:
            for mode in ("Fixed", "Scale to zero"):
                config = Policy(horizon, workers=workers if mode == "Fixed" else 0,
                                max_workers=None if mode == "Fixed" else workers, concurrency=options.concurrency,
                                startup=options.startup, model_load=options.model_load,
                                queue_capacity=options.queue_capacity, deadline=options.deadline,
                                failure=0.10, retries=options.retries, backoff=options.backoff,
                                scale_interval=options.scale_interval, idle_timeout=options.idle_timeout,
                                scale_threshold=options.scale_threshold)
                totals = simulate(requests, config, options.seed).metrics()
                completed = totals["completed"]
                total_cost = (options.active_cost * totals["busy_slot_s"] + options.idle_cost * totals["idle_slot_s"]
                              + options.provisioned_cost * totals["provisioned_s"]
                              + options.storage_cost * completed + options.network_cost * totals["submitted"]
                              + options.api_cost * (totals["submitted"] - totals["rejected"])
                              + options.retry_cost * totals["retry_attempts"])
                rows.append({"arrival_per_s": arrival, "instance_limit": workers, "mode": mode, **totals,
                             "total_cost": total_cost, "cost_per_success": cost_per_success(total_cost, completed)})
    gallery.csv("configuration_comparison.csv", rows)
    selected_rate = min(rates, key=lambda value: abs(value - rate))
    selected = [row for row in rows if row["arrival_per_s"] == selected_rate]
    plot = make_subplots(rows=2, cols=2, subplot_titles=("Traffic versus total cost", "Utilization versus unit cost",
                                                         "Instance limit versus p95", "Capacity and offered load"))
    for mode, color in (("Fixed", "online"), ("Scale to zero", "async")):
        filtered = [row for row in rows if row["mode"] == mode]
        maximum = [row for row in filtered if row["instance_limit"] == limits[-1]]
        common_rate = [row for row in filtered if row["arrival_per_s"] == selected_rate]
        for (x, y), row, col in (
            (([r["arrival_per_s"] for r in maximum], [r["total_cost"] for r in maximum]), 1, 1),
            (([r["warm_slot_utilization"] for r in filtered], [r["cost_per_success"] for r in filtered]), 1, 2),
            (([r["instance_limit"] for r in common_rate], [r["p95_ms"] for r in common_rate]), 2, 1),
        ):
            plot.add_scatter(x=x, y=y, mode="markers" if col == 2 else "lines+markers", name=mode,
                             marker_color=COLORS[color], showlegend=(row, col) == (1, 1), row=row, col=col)
    grid = [[next(row["p95_ms"] for row in rows if row["mode"] == "Fixed"
                  and row["arrival_per_s"] == arrival and row["instance_limit"] == limit)
             for limit in limits] for arrival in rates]
    plot.add_heatmap(x=limits, y=rates, z=grid, colorscale="Viridis", colorbar={"title": "p95 ms"}, row=2, col=2)
    for row, col, x, y in ((1, 1, "Arrival (req/s)", "Cost (synthetic units)"),
                           (1, 2, "Warm-slot utilization (fraction)", "Cost / success"),
                           (2, 1, "Instance limit", "p95 (ms)"),
                           (2, 2, "Fixed instances", "Arrival (req/s)")):
        plot.update_xaxes(title=x, row=row, col=col)
        plot.update_yaxes(title=y, row=row, col=col)
    gallery.html("serving_cost_analysis.html", "Cost changes with the traffic contract", "Hypothetical cost units",
                 "The cost model charges busy slot-seconds, idle warm slot-seconds and provisioned instance-seconds as independent terms. Storage, network, an external-model proxy and retry activity add separate synthetic charges. A configuration with zero successful completions has an undefined unit cost.",
                 chart(plot, "Traffic, latency and costs", height=720))

    figure = go.Figure()
    for mode, color in (("Fixed", "online"), ("Scale to zero", "async")):
        subset = [row for row in selected if row["mode"] == mode]
        figure.add_scatter(x=[r["p95_ms"] for r in subset], y=[r["cost_per_success"] for r in subset],
                           mode="markers", name=mode, marker_color=COLORS[color])
    figure.add_scatter(x=[], y=[], mode="lines+markers", name="Eligible Pareto frontier", line_color=COLORS["done"])
    figure.update_layout(xaxis_title="Completed-request p95 (ms)", yaxis_title="Synthetic cost per completion")
    max_latency = max(1000, 1.05 * max((row["p95_ms"] or 0) for row in rows))
    max_budget = max(1, 1.05 * max(row["total_cost"] for row in rows))
    controls = range_controls(
        [("slo", "Maximum p95 (ms)", 0, max_latency, 1, max_latency),
         ("success", "Minimum completion rate (%)", 0, 100, 1, 0),
         ("budget", "Maximum total cost (synthetic units)", 0, max_budget, 0.01, max_budget)])
    import json

    script = "const candidates=" + json.dumps(selected) + ";" + """
const inputs=['slo','success','budget'].map(id=>document.getElementById(id));
function update(){
 const [slo,success,budget]=inputs.map(e=>Number(e.value));
 const eligible=candidates.filter(r=>r.p95_ms!==null&&r.cost_per_success!==null&&
   r.p95_ms<=slo&&r.completion_fraction>=success/100&&r.total_cost<=budget);
 const ordered=[...eligible].sort((a,b)=>a.p95_ms-b.p95_ms||a.cost_per_success-b.cost_per_success);
 let best=Infinity;
 const frontier=ordered.filter(r=>{if(r.cost_per_success>=best)return false;best=r.cost_per_success;return true});
 const groups=['Fixed','Scale to zero'].map(mode=>eligible.filter(r=>r.mode===mode)).concat([frontier]);
 Plotly.restyle('experiment-chart',{x:groups.map(g=>g.map(r=>r.p95_ms)),y:groups.map(g=>g.map(r=>r.cost_per_success)),
 text:groups.map(g=>g.map(r=>r.mode+' · limit '+r.instance_limit+' · completed '+(100*r.completion_fraction).toFixed(1)+'%'))});
 document.querySelector('#readout').textContent=slo.toFixed(0)+' ms p95 · '+success+'% complete · budget '+budget.toFixed(2)+
   ' · '+eligible.length+' eligible · '+frontier.length+' on frontier';
}
inputs.forEach(e=>e.addEventListener('input',update));update();
"""
    gallery.html("cost_latency_pareto_frontier.html", "Which configurations fit the constraints?",
                 "Finite-horizon synthetic workload and hypothetical prices",
                 f"All configurations use the same offered workload at {selected_rate:g} requests/s nominal. The frontier minimizes cost per successful prediction and p95 among options that meet all three constraints. Tied objective vectors are represented once in the frontier line.",
                 chart(figure, "Eligible p95 and unit cost"), controls=controls, script=script)
    cost_grid = [[next(row["cost_per_success"] for row in rows if row["mode"] == "Fixed"
                       and row["arrival_per_s"] == arrival and row["instance_limit"] == limit)
                  for limit in limits] for arrival in rates]
    surface = go.Figure(go.Surface(x=rates, y=limits, z=list(map(list, zip(*cost_grid))),
                                   colorscale="Viridis", connectgaps=False))
    surface.update_layout(scene={"xaxis_title": "Arrival (req/s)", "yaxis_title": "Provisioned instances",
                                 "zaxis_title": "Cost / success"})
    gallery.html("serving_cost_surface_3d.html", "Unit cost across offered load and capacity",
                 "Hypothetical fixed-capacity surface",
                 "Holes represent undefined cost when there are zero successful predictions. The surface is illustrative. Use the constrained comparison alongside it because low cost alone can hide poor completion coverage.",
                 chart(surface, "Cost per complete prediction"))
    return {"hypothetical_rates": rates_model, "comparison_rate": selected_rate,
            "frontier": _frontier(selected), "candidates": rows, "service_rate_per_slot": service,
            "horizon_s": horizon, "retry_failure_probability": 0.10}


def enterprise_architecture(gallery, _options):
    ingest = ["Upload", "Object store", "Submit job", "Queue", "OCR", "Normalize", "Batch embed", "Vector index", "Notify"]
    online = ["Question", "Online API", "Query embed", "Retrieve", "Rerank", "Build prompt", "Model", "Stream", "Complete"]
    upkeep = ["Schedule", "Version change", "Reprocess", "Rebuild index", "Validate", "Activate"]
    routes = [
        (ingest, "async", [(0.35, 5.3), (1.45, 5.0), (4.2, 4.9)]),
        (online, "online", [(0.95, 3.4), (3.4, 3.3), (6.1, 3.5), (9.4, 2.0)]),
        (upkeep, "batch", [(3.8, 5.2)]),
    ]
    end = 12.0
    path_gif(gallery, "hybrid_enterprise_ai_architecture.gif", "One application, three serving paths",
             "Purple ingestion · blue retrieval · teal streaming · gray batch · orange queue",
             routes, end,
             status=lambda t: "Index v2 active for new questions" if t >= 9 else "Index v1 serves reads while v2 builds",
             node_colors={"Queue": "wait", "Batch embed": "batch", "Stream": "stream"})
    panels = []
    for (nodes, color, jobs), title, prefix in zip(
        routes, ("Document ingestion", "Interactive RAG", "Index maintenance"), ("Doc", "Query", "Index")
    ):
        rows = [f"{prefix} {i + 1}" for i in range(len(jobs))]
        spans = []
        for row, (start, dur) in zip(rows, jobs):
            version = "v1" if start < 9 else "v2"
            for i, stage in enumerate(nodes):
                a, b = start + i * dur / len(nodes), start + (i + 1) * dur / len(nodes)
                shade = "stream" if stage == "Stream" else "wait" if stage == "Queue" else color
                note = f"{stage} · {version}" if stage in {"Retrieve", "Vector index"} else stage
                spans.append(Span(row, a, b, shade, note))
        panels.append(Panel(title, rows, spans))
    timeline_html(gallery, "rag_serving_architecture.html", "Document intelligence and RAG serving paths",
                  "Scrub to follow asynchronous OCR and indexing, online retrieval and streaming, and a background index rebuild. Queries pin their index at submission. Validation finishes before v2 activates at 9 s. Component durations, version changes and records are illustrative scenario data.",
                  panels, end, gif="hybrid_enterprise_ai_architecture.gif",
                  stats=lambda index, t: f"{panels[index].title} · active index {'v2' if t >= 9 else 'v1'}")
    return {"routes": [{"nodes": nodes, "mode": color, "jobs_s": jobs} for nodes, color, jobs in routes],
            "index_v2_activation_s": 9.0, "delay_policy": "equal-duration conceptual stage segments"}
