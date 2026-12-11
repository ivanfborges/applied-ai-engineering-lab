"""Serving contracts, saturation, queueing theory and batching experiments."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from math import log1p
from random import Random
from statistics import fmean

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from example import Features, predict
from from_scratch import fcfs_times, theoretical_queue
from serving_render import BG, COLORS, INK, MUTED, Panel, Span, chart, timeline_gif, timeline_html
from serving_simulation import Policy, Request, simulate, workload


@dataclass(frozen=True)
class Settings:
    seed: int
    quick: bool
    arrival_rate: float | None = None
    service_rate: float | None = None
    duration: float | None = None
    traffic: str | None = None
    workers: int = 1
    concurrency: int = 1
    queue_capacity: int = 6
    batch_size: int = 4
    batch_delay: float = 0.25
    overhead: float = 0.045
    per_item: float = 0.055
    deadline: float | None = None
    startup: float = 0.6
    model_load: float = 1.1
    scale_interval: float = 0.5
    scale_threshold: int = 1
    idle_timeout: float = 3
    max_workers: int = 4
    failure: float = 0.58
    permanent_failure: float = 0.12
    retries: int = 2
    backoff: float = 0.42
    tokens: int = 12
    prefill: float = 0.85
    first_decode: float = 0.18
    token_interval: float = 0.13
    token_variability: float = 0.38
    active_cost: float = 0.038
    idle_cost: float = 0.011
    provisioned_cost: float = 0.014
    storage_cost: float = 0.001
    network_cost: float = 0.002
    api_cost: float = 0.0025
    retry_cost: float = 0.004


def trace_panel(title, run, *, limit=8, streaming=False, receipts=False, selected=None):
    traces = run.traces[:limit] if selected is None else selected
    spans = []
    rows = []
    for trace in traces:
        row = f"R{trace.request.request_id + 1:02}"
        rows.append(row)
        for index, (start, status) in enumerate(trace.events):
            if status == "running":
                attempt = next(item for item in trace.attempts if item.start == start)
                end = min(attempt.finish, run.policy.horizon)
                if streaming:
                    partial = start + 0.36 * (end - start)
                    spans.append(Span(row, start, partial, "online", f"W{attempt.worker + 1}"))
                    spans.append(Span(row, partial, end, "stream", "partial output"))
                else:
                    spans.append(Span(row, start, end, "online", f"W{attempt.worker + 1} / B{attempt.batch + 1}"))
            elif status in {"completed", "rejected", "failed", "dead-lettered", "expired"}:
                result = "done" if status == "completed" else "error"
                label = "persisted result" if result == "done" and (receipts or run.policy.release_time) else status
                spans.append(Span(row, start, min(start + 0.18, run.policy.horizon), result, label))
            else:
                end = trace.events[index + 1][0] if index + 1 < len(trace.events) else run.policy.horizon
                spans.append(Span(row, start, end, "batch" if status == "collected" else "wait", status))
        if receipts:
            arrival = trace.request.arrival
            spans.append(Span(row, arrival, arrival + 0.08, "async", "receipt"))
    return Panel(title, rows, spans)


def serving_patterns(gallery, options):
    horizon = 7.0
    requests = [Request(i, i * 0.58, 180 + i * 60, duration)
                for i, duration in enumerate((0.72, 0.54, 0.82, 0.56, 0.68, 0.91))]
    common = Policy(horizon)
    offline = Policy(horizon, batch_size=len(requests), batch_delay=horizon,
                     release_time=3.4, batch_overhead=0.20, per_item=0.17)
    titles = ("Offline snapshot", "Synchronous online", "Output streaming", "Asynchronous job")
    runs = [simulate(requests, policy, options.seed) for policy in (offline, common, common, common)]
    panels = [trace_panel(title, run, streaming=index == 2, receipts=index == 3)
              for index, (title, run) in enumerate(zip(titles, runs))]

    def first_result(index, trace):
        if trace.completion is None:
            return None
        attempt = trace.attempts[0]
        return attempt.start + 0.36 * (trace.completion - attempt.start) if index == 2 else trace.completion

    def summary(index, now):
        traces = runs[index].traces
        sent = [row for row in traces if row.request.arrival <= now]
        done = [row for row in sent if row.completion is not None and row.completion <= now]
        first = [first_result(index, row) - row.request.arrival for row in sent
                 if first_result(index, row) is not None and first_result(index, row) <= now]
        latency = fmean(row.completion - row.request.arrival for row in done) * 1000 if done else None
        first_ms = f"{fmean(first) * 1000:.0f}" if first else "–"
        return (f"{len(sent)} in / {len(done)} done / {len(sent) - len(done)} pending · "
                f"{len(done) / now if now else 0:.1f}/s · mean {round(latency) if latency is not None else '–'} ms · first {first_ms} ms")

    filename = "serving_patterns_comparison.gif"
    timeline_gif(gallery, filename, "One classifier, four delivery contracts",
                 "Orange waits · blue executes · teal streams · purple acknowledges · green returns or commits",
                 panels, horizon, stats=summary)
    timeline_html(
        gallery, "serving_patterns_comparison.html", "One classifier, four delivery contracts",
        "The same six requests and classifier inputs feed every panel. The offline job seals a snapshot at 3.4 s, scores it using an illustrative batch service cost and persists the results at completion. Online and streaming share a compute schedule. The async receipt is immediate in model time and independent of result persistence. Use Play or scrub the simulated clock.",
        panels, horizon, stats=summary, gif=filename,
    )
    scores = [asdict(predict(Features(2 - i * 0.5, i * 0.2))) for i in range(len(requests))]
    return {
        "policies": dict(zip(titles, (asdict(offline), asdict(common), asdict(common), asdict(common)))),
        "same_classifier_outputs": scores,
        "observations": {
            title: {**run.metrics(), "mean_first_result_ms": fmean(
                first_result(index, row) - row.request.arrival for row in run.traces
            ) * 1000, "mean_ack_ms": 0 if index == 3 else None}
            for index, (title, run) in enumerate(zip(titles, runs))
        },
    }


def _queue_replay(gallery, name, headline, caption, runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(11.6, 4.5), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.73, wspace=0.27)
    fig.text(0.05, 0.93, headline, size=20, color=INK, weight="bold")
    fig.text(0.05, 0.865, caption, size=9, color=MUTED)
    clock = fig.text(0.95, 0.93, "", ha="right", family="monospace", size=10, color=INK)
    replay = []
    peak = max(run.metrics()["peak_queue"] for run in runs.values())
    for axis, (label, run) in zip(axes.flat, runs.items()):
        times = [row.time for row in run.snapshots]
        depths = [row.depth for row in run.snapshots]
        axis.set(title=label, xlabel="Simulated time (s)", ylim=(-0.2, max(2, peak * 1.15)),
                 xlim=(0, run.policy.horizon))
        axis.tick_params(labelsize=8)
        axis.step(times, depths, where="post", color=COLORS["wait"], alpha=0.2)
        history, = axis.step([], [], where="post", color=COLORS["wait"], lw=2)
        marker, = axis.plot([], [], marker="o", color=COLORS["wait"])
        waiting, = axis.plot([], [], "o", transform=axis.transAxes, color=COLORS["wait"], markersize=4)
        workers, = axis.plot([], [], "s", transform=axis.transAxes, color=COLORS["online"], markersize=5)
        stat = axis.text(0.02, 1.19, "", transform=axis.transAxes, size=7, color=MUTED, va="top")
        badge = axis.text(0.98, 0.92, "", transform=axis.transAxes, ha="right", size=8, color=INK,
                          bbox={"facecolor": BG, "edgecolor": "none", "alpha": 0.97, "pad": 3})
        replay.append((run, times, depths, history, marker, waiting, workers, stat, badge))
    axes[0, 0].set_ylabel("Requests queued")

    def draw(now):
        clock.set_text(f"t = {now:5.2f} s")
        for run, times, depths, history, marker, waiting, workers, stat, badge in replay:
            index = max(0, int(np.searchsorted(times, now, side="right") - 1))
            current = run.snapshots[index]
            completed = [row for row in run.traces if row.completion is not None and row.completion <= now]
            arrivals = sum(row.request.arrival <= now for row in run.traces)
            response = [(row.completion - row.request.arrival) * 1000 for row in completed]
            mean = f"{fmean(response):.0f}" if response else "–"
            p95 = f"{np.percentile(response, 95):.0f}" if response else "–"
            latency = f"mean / p95 {mean} / {p95} ms"
            stat.set_text(f"{arrivals} in · {current.completed} done · {current.rejected} rejected\n"
                          f"{arrivals / now if now else 0:.1f} in/s · "
                          f"{current.completed / now if now else 0:.1f} out/s · {latency}")
            utilization = current.busy / (current.warm * run.policy.concurrency) if current.warm else 0
            rejected = current.rejected / arrivals if arrivals else 0
            badge.set_text(f"QUEUE {current.depth} | BUSY {utilization:.0%} | REJECTED {rejected:.0%}")
            waiting.set_data(np.linspace(0.07, 0.57, 10)[:current.depth], [0.73] * min(current.depth, 10))
            workers.set_data(np.linspace(0.63, 0.94, 8)[:current.busy], [0.73] * min(current.busy, 8))
            history.set_data([*times[:index + 1], now], [*depths[:index + 1], current.depth])
            marker.set_data([now], [current.depth])

    horizon = next(iter(runs.values())).policy.horizon
    gallery.gif(name, fig, draw, np.linspace(0, horizon, gallery.frames))


def saturation(gallery, options):
    horizon = options.duration or 12
    service = options.service_rate or 10
    traffic = options.traffic or "poisson"
    near = options.arrival_rate or service * options.workers * options.concurrency * 0.94
    titles = ("Underutilized", "Near capacity", "Overloaded")
    if options.arrival_rate is not None:
        titles = ("Lower offered rate", "Configured offered rate", "Higher offered rate")
    arrival_rates = (near * 0.52, near, near * 1.65)
    figures = {}
    for title, rate in zip(titles, arrival_rates):
        requests = workload(rate, horizon, service, traffic, options.seed)
        figures[title] = simulate(requests, Policy(horizon, workers=options.workers,
                                                   concurrency=options.concurrency), options.seed)
    _queue_replay(gallery, "inference_queue_dynamics.gif", "Where does overload accumulate?",
                  "Shared model clock · sampled arrival and completion rates · latencies among completed requests", figures)
    requests = [row.request for row in figures[titles[-1]].traces]
    policies = {
        "Unbounded": Policy(horizon, workers=options.workers, concurrency=options.concurrency, deadline=options.deadline),
        "Reject at limit": Policy(horizon, workers=options.workers, concurrency=options.concurrency,
                                  queue_capacity=options.queue_capacity, deadline=options.deadline),
        "Defer once": Policy(horizon, workers=options.workers, concurrency=options.concurrency,
                             queue_capacity=options.queue_capacity, defer_delay=0.55, deadline=options.deadline),
    }
    runs = {title: simulate(requests, policy, options.seed) for title, policy in policies.items()}
    _queue_replay(gallery, "backpressure_comparison.gif", "What should admission do under load?",
                  "Identical overload input · deferrals wait outside the server queue · finite horizon", runs)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.1, 6.3), layout="constrained")
    fig.suptitle("Same offered load, three admission policies", color=INK, weight="bold")
    for (label, run), color in zip(runs.items(), ("batch", "error", "async")):
        time = [row.time for row in run.snapshots]
        axes[0].step(time, [row.depth for row in run.snapshots], where="post", label=label, color=COLORS[color])
        axes[1].step(time, [row.completed for row in run.snapshots], where="post", label=label, color=COLORS[color])
    axes[0].set(ylabel="Server queue depth")
    axes[1].set(xlabel="Simulated time (s)", ylabel="Completed requests")
    axes[0].legend(frameon=False)
    gallery.png("queue_depth_over_time.png", fig)
    return {"traffic": traffic, "service_rate_per_slot": service,
            "arrival_rates": arrival_rates,
            "policies": {k: asdict(v) for k, v in policies.items()},
            "saturation": {label: run.metrics() for label, run in figures.items()},
            "admission": {label: run.metrics() for label, run in runs.items()}}


def mm1_samples(arrival, service, seed, requests, warmup):
    theoretical_queue(arrival, service)
    if not 0 <= warmup < requests:
        raise ValueError("warm-up must leave at least one request")
    rng = Random(seed)
    sequence = ((rng.expovariate(arrival), rng.expovariate(service)) for _ in range(requests))
    return np.asarray([pair for i, pair in enumerate(fcfs_times(sequence)) if i >= warmup])


def queueing_theory(gallery, options):
    service = options.service_rate or 10
    seeds = [options.seed + 1009 * i for i in range(4 if options.quick else 6)]
    requests, warmup = (12_000, 2_000) if options.quick else (55_000, 5_000)
    rows, cdfs = [], {}
    for rho in (0.25, 0.5, 0.8, 0.9, 0.95, 0.98):
        rate = rho * service
        theory = theoretical_queue(rate, service)
        observed = []
        for seed in seeds:
            sample = mm1_samples(rate, service, seed, requests, warmup)
            percentiles = np.quantile(sample[:, 1], [0.5, 0.95, 0.99])
            observed.append([*sample.mean(axis=0), *percentiles, rate * sample[:, 0].mean()])
            if rho in (0.5, 0.8, 0.95):
                cdfs.setdefault(rho, []).append(sample[:, 1])
        means = np.mean(observed, axis=0)
        spreads = np.std(observed, axis=0, ddof=1)
        expected = [theory.mean_wait_s, theory.mean_response_s,
                    *[-log1p(-p) / (service - rate) for p in (0.5, 0.95, 0.99)],
                    rho ** 2 / (1 - rho)]
        row = {"utilization": rho, "arrival_per_s": rate, "service_per_s": service,
               "theory_L": rate * theory.mean_response_s, "replicates": len(seeds)}
        for i, metric in enumerate(("wait_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "Lq")):
            scale = 1000 if i < 5 else 1
            row.update({f"theory_{metric}": expected[i] * scale,
                        f"simulation_{metric}": float(means[i] * scale),
                        f"replicate_sd_{metric}": float(spreads[i] * scale)})
        rows.append(row)
    gallery.csv("analytical_vs_simulated.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), layout="constrained")
    fig.suptitle("M/M/1 stationarity · latency and average queue size", color=INK, weight="bold")
    rhos = [row["utilization"] for row in rows]
    for metric, color in zip(("mean", "p50", "p95", "p99"), ("online", "batch", "async", "error")):
        axes[0].plot(rhos, [row[f"theory_{metric}_ms"] for row in rows], color=COLORS[color],
                     label=f"{metric} theory")
        axes[0].errorbar(rhos, [row[f"simulation_{metric}_ms"] for row in rows],
                         yerr=[row[f"replicate_sd_{metric}_ms"] for row in rows], fmt="o",
                         capsize=2, color=COLORS[color], markersize=4, alpha=0.8)
    axes[0].set(xlabel="Utilization ρ", ylabel="Response (ms, log scale)", yscale="log")
    axes[0].legend(frameon=False)
    axes[1].plot(rhos, [row["theory_Lq"] for row in rows], color=COLORS["wait"], label="Theory")
    axes[1].errorbar(rhos, [row["simulation_Lq"] for row in rows],
                     yerr=[row["replicate_sd_Lq"] for row in rows], fmt="o", capsize=2,
                     color=COLORS["online"], label="Wait × arrival rate, ±1 replicate SD")
    axes[1].set(xlabel="Utilization ρ", ylabel="Mean requests waiting")
    axes[1].legend(frameon=False, fontsize=8)
    gallery.png("utilization_vs_latency.png", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")
    fig.suptitle("Response-time distribution under rising utilization", color=INK, weight="bold")
    for (rho, samples), color in zip(cdfs.items(), ("online", "async", "error")):
        pooled = np.sort(np.concatenate(samples)) * 1000
        axes[0].hist(pooled, bins=np.geomspace(1, max(2000, pooled[-1]), 55), density=True,
                     histtype="step", color=COLORS[color], label=f"ρ = {rho:.0%}")
        axes[1].plot(pooled[::12], np.arange(1, len(pooled) + 1)[::12] / len(pooled), color=COLORS[color])
        x = np.linspace(0, pooled[-1], 350)
        axes[1].plot(x, 1 - np.exp(-x * service * (1 - rho) / 1000), "--", color=COLORS[color], alpha=0.7)
    axes[0].set(xlabel="Response (ms, log scale)", ylabel="Density per ms", xscale="log")
    axes[1].set(xlabel="Response (ms, log scale)", ylabel="CDF · solid empirical, dashed theory", xscale="log")
    axes[0].legend(frameon=False)
    gallery.png("latency_distribution.png", fig)

    plot = make_subplots(rows=1, cols=2, subplot_titles=("Response mean and p95", "Average waiting population"))
    for metric, label, col in (("mean_ms", "Mean (ms)", 1), ("p95_ms", "p95 (ms)", 1), ("Lq", "Mean queue length", 2)):
        plot.add_scatter(x=rhos, y=[row[f"theory_{metric}"] for row in rows], name=f"{label} theory", row=1, col=col)
        plot.add_scatter(x=rhos, y=[row[f"simulation_{metric}"] for row in rows], mode="markers",
                         error_y={"array": [row[f"replicate_sd_{metric}"] for row in rows]},
                         name=f"{label} simulated", row=1, col=col)
    plot.update_xaxes(title="Utilization ρ")
    default_rate = options.arrival_rate or service * 0.8
    controls = range_controls([
        ("arrival", "Arrival rate (requests/s)", 0.1, max(30, default_rate * 1.5), 0.1, default_rate),
        ("capacity", "Service capacity (requests/s)", 0.1, max(30, service * 1.5), 0.1, service),
    ])
    script = """
const fields=['arrival','capacity'].map(id=>document.getElementById(id));
function update(){
 const [arrival,capacity]=fields.map(e=>Number(e.value)), rho=arrival/capacity;
 const readout=document.getElementById('readout');
 const base='λ '+arrival.toFixed(1)+'/s · μ '+capacity.toFixed(1)+'/s · ρ '+(100*rho).toFixed(1)+'%';
 readout.textContent = rho>=1 ? base+' · Unstable. Stationary metrics are undefined.' : base+
   ' · W '+(1000/(capacity-arrival)).toFixed(2)+' ms · Wq '+(1000*rho/(capacity-arrival)).toFixed(2)+
   ' ms · L '+(rho/(1-rho)).toFixed(2)+' · Lq '+(rho*rho/(1-rho)).toFixed(2)+
   ' · p95 '+(-Math.log(.05)*1000/(capacity-arrival)).toFixed(2)+' ms';
 Plotly.relayout('experiment-chart', {shapes:rho<1?[
   {type:'line',xref:'x',yref:'paper',x0:rho,x1:rho,y0:0,y1:1,line:{color:'#14283c',dash:'dot'}},
   {type:'line',xref:'x2',yref:'paper',x0:rho,x1:rho,y0:0,y1:1,line:{color:'#14283c',dash:'dot'}}
 ]:[]});
}
fields.forEach(e=>e.addEventListener('input',update));update();
"""
    gallery.html("queueing_theory_interactive.html", "Stable M/M/1 queueing",
                 "Analytical formulas and repeated synthetic FCFS trials",
                 "Poisson arrivals, exponential service, one FCFS worker and an unbounded queue. The plotted simulations retain observations after warm-up. Error bars show one standard deviation across independent replicates. Sliders calculate a stationary operating point only for λ < μ.",
                 chart(plot, "Theory and simulation"), controls=controls, script=script)
    return {"requests_per_trial": requests, "warmup": warmup, "seeds": seeds,
            "estimates": rows, "reference": "stationary first-come first-served M/M/1"}


def range_controls(specs, *, extra=""):
    labels = []
    for key, label, low, high, step, value in specs:
        labels.append(f'<label>{label}<input id="{key}" type="range" min="{low}" max="{high}" step="{step}" value="{value}"></label>')
    return '<div class="controls">' + "".join(labels) + extra + '<output id="readout"></output></div>'


def queue_surfaces(gallery, options):
    arrival_default, capacity_default = options.arrival_rate or 8, options.service_rate or 12
    maximum = max(24, 1.5 * max(arrival_default, capacity_default))
    values = np.linspace(0.5, maximum, 32)
    lam, mu = np.meshgrid(values, values)
    stable = lam < mu
    latency = np.divide(1000, mu - lam, out=np.full_like(mu, np.nan), where=stable)
    queue = np.divide(lam ** 2, mu * (mu - lam), out=np.full_like(mu, np.nan), where=stable)
    for (label, surface, filename, quantity) in (
        ("Mean response (ms)", latency, "latency_surface_3d.html", "latency"),
        ("Mean requests waiting", queue, "queue_length_surface_3d.html", "queue"),
    ):
        z = [[round(float(v), 6) if np.isfinite(v) else None for v in row] for row in surface]
        values_plot = values.tolist()
        plot = make_subplots(rows=1, cols=2, specs=[[{"type": "surface"}, {"type": "heatmap"}]],
                             subplot_titles=("Rotate the surface", "Top-down stability map"), column_widths=[0.57, 0.43])
        plot.add_trace(go.Surface(x=values_plot, y=values_plot, z=z, connectgaps=False,
                                  colorscale="Viridis", showscale=False, name="Stable region"), row=1, col=1)
        plot.add_trace(go.Scatter3d(x=values_plot, y=values_plot, z=[0] * len(values_plot),
                                   mode="lines", name="λ = μ", line={"color": "#b52f43", "width": 6}), row=1, col=1)
        plot.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", name="Operating point",
                                   marker={"color": "#ea7a22", "size": 6}), row=1, col=1)
        plot.add_trace(go.Heatmap(x=values_plot, y=values_plot, z=z, hoverongaps=False,
                                 colorscale="Viridis", showscale=True), row=1, col=2)
        plot.add_trace(go.Scatter(x=values_plot, y=values_plot, mode="lines", showlegend=False,
                                  line={"color": "#b52f43", "dash": "dash"}, hoverinfo="skip"), row=1, col=2)
        plot.add_trace(go.Scatter(x=[], y=[], mode="markers", showlegend=False,
                                  marker={"color": "#ea7a22", "size": 11}, name="Operating point"), row=1, col=2)
        plot.add_trace(go.Scatter(x=[], y=[], mode="lines", showlegend=False,
                                  line={"color": "#ffffff", "dash": "dot", "width": 2},
                                  name="Constant utilization"), row=1, col=2)
        plot.update_layout(scene={"xaxis_title": "Arrival (req/s)", "yaxis_title": "Capacity (req/s)",
                                  "zaxis_title": label, "aspectmode": "cube"})
        plot.update_xaxes(title="Arrival (req/s)")
        plot.update_yaxes(title="Service capacity (req/s)")
        controls = range_controls(
            [("arrival", "Arrival rate (requests/s)", 0.5, maximum, 0.1, arrival_default),
             ("capacity", "Capacity (requests/s)", 0.5, maximum, 0.1, capacity_default),
             ("range", "Displayed range ceiling (requests/s)", 5, maximum, 0.5, maximum)],
            extra='<label>Vertical transform<select id="scale"><option value="linear">Linear</option><option value="log">log₁₀(1 + value)</option></select></label>')
        script = "const mode=" + json.dumps(quantity) + ", label=" + json.dumps(label) + ";" + """
const inputs=['arrival','capacity','range','scale'].map(id=>document.getElementById(id));
function update(){
 const λ=Number(inputs[0].value), μ=Number(inputs[1].value), ceiling=Number(inputs[2].value);
 const log=inputs[3].value==='log', point=λ<μ, rho=λ/μ;
 const plot=document.getElementById('experiment-chart');
 const metric=(a,m)=> mode==='latency'?1000/(m-a):a*a/(m*(m-a));
 const transform=v=>log?Math.log10(1+v):v;
 const x=Array.from({length:32},(_,i)=>.5+(ceiling-.5)*i/31);
 const z=x.map(m=>x.map(a=>a<m?transform(metric(a,m)):null));
 const val=point?metric(λ,μ):null;
 Plotly.restyle(plot,{x:[x],y:[x],z:[z]},[0,3]);
 Plotly.restyle(plot,{x:[x],y:[x]},[1,4]);
 Plotly.restyle(plot,{z:[x.map(()=>0)]},[1]);
 Plotly.restyle(plot,{x:[point?[λ]:[]],y:[point?[μ]:[]],z:[point?[transform(val)]:[]]},[2]);
 Plotly.restyle(plot,{x:[[λ]],y:[[μ]]},[5]);
 Plotly.restyle(plot,{x:[point?[rho*.5,rho*ceiling]:[]],y:[point?[.5,ceiling]:[]]},[6]);
 Plotly.relayout(plot,{'scene.zaxis.title.text':log?'log₁₀(1 + '+label+')':label,
   'scene.xaxis.range':[.5,ceiling], 'scene.yaxis.range':[.5,ceiling],
   'xaxis.range':[.5,ceiling], 'yaxis.range':[.5,ceiling]});
 document.getElementById('readout').textContent='λ '+λ.toFixed(1)+'/s · μ '+μ.toFixed(1)+
   '/s · ρ '+(rho*100).toFixed(1)+'% · '+(point?label+' '+val.toFixed(2):'Unstable · no finite stationary value')+
   (Math.max(λ,μ)>ceiling?' · operating point outside displayed range':'');
}
inputs.forEach(e=>e.addEventListener('input',update));update();
"""
        gallery.html(filename, f"M/M/1 · {label}", "Analytical stable region",
                     "The red diagonal is λ = μ. The colored surface and heatmap contain only λ < μ. The dotted utilization contour follows the selected stable point. Zoom and rotate the surface, reduce the displayed range, or use a logarithmic transform to inspect values near saturation. There is no numerical clipping.",
                     chart(plot, label, height=600), controls=controls, script=script)
    fig, axis = plt.subplots(figsize=(8.5, 5.3), layout="constrained")
    from matplotlib.colors import LogNorm

    heat = axis.pcolormesh(values, values, latency, cmap="viridis", norm=LogNorm(), shading="nearest")
    axis.plot(values, values, "--", color=COLORS["error"], label="λ = μ")
    axis.fill_between(values, 0, values, color="#e5edf4", alpha=0.45)
    axis.set(title="Finite stationary response exists above the diagonal", xlabel="Arrival (requests/s)",
             ylabel="Service capacity (requests/s)", ylim=(0.5, maximum))
    axis.legend(frameon=False)
    fig.colorbar(heat, ax=axis, label="Mean response (ms, logarithmic color)")
    gallery.png("latency_capacity_heatmap.png", fig)
    return {"grid": [32, 32], "maximum_rate": maximum, "unstable_cells": int(np.count_nonzero(~stable)),
            "default_operating_point": [arrival_default, capacity_default], "clipping": None}


def continuous_decode(arrivals, lengths, capacity, iteration):
    """Admit sequences between iterations and return each generated token timestamp."""
    if len(arrivals) != len(lengths) or not arrivals or capacity < 1 or iteration <= 0:
        raise ValueError("a positive capacity, iteration time and matching sequences are required")
    if any(n < 1 for n in lengths) or any(t < 0 for t in arrivals) or arrivals != sorted(arrivals):
        raise ValueError("positive lengths and sorted nonnegative arrivals required")
    pending = deque(range(len(arrivals)))
    active = {}
    tokens = [[] for _ in arrivals]
    now = 0.0
    while pending or active:
        if not active:
            now = max(now, arrivals[pending[0]])
        while pending and arrivals[pending[0]] <= now and len(active) < capacity:
            sequence = pending.popleft()
            active[sequence] = lengths[sequence]
        now += iteration
        for sequence in list(active):
            tokens[sequence].append(now)
            active[sequence] -= 1
            if active[sequence] == 0:
                del active[sequence]
    return tokens


def batching(gallery, options):
    horizon, rate, service = options.duration or 9, options.arrival_rate or 12, options.service_rate or 12
    requests = workload(rate, horizon, service, options.traffic or "bursty", options.seed)
    static = Policy(horizon, batch_size=options.batch_size, batch_delay=horizon,
                    batch_overhead=options.overhead, per_item=options.per_item)
    dynamic = Policy(horizon, batch_size=options.batch_size, batch_delay=options.batch_delay,
                     batch_overhead=options.overhead, per_item=options.per_item)
    runs = [simulate(requests, policy, options.seed) for policy in (static, dynamic)]
    panels = [trace_panel(title, run, limit=7) for title, run in zip(("Fixed size", "Size or timeout"), runs)]
    timeline_gif(gallery, "dynamic_batching.gif", "Requests wait to form a batch",
                 "Orange formation and queue wait · blue execution · B identifies a compute batch",
                 panels, horizon)

    arrivals = [0, 0.12, 0.25, 0.5, 0.63, 0.81, 1.05]
    lengths = [8, 3, 9, 4, 6, 3, 7]
    tokens = continuous_decode(arrivals, lengths, min(options.batch_size, 4), 0.16)
    d = 0.16
    continuous = Panel("Continuous slots", [f"S{i + 1}" for i in range(len(arrivals))], [])
    for i, schedule in enumerate(tokens):
        row = f"S{i + 1}"
        continuous.spans.append(Span(row, arrivals[i], schedule[0] - d, "wait", "waiting"))
        continuous.spans.extend(Span(row, t - d, t - 0.012, "stream", str(j + 1)) for j, t in enumerate(schedule))
    timeline_gif(gallery, "continuous_batching.gif", "New sequences join between decode steps",
                 "One synthetic token per active sequence and iteration · a completed sequence frees a slot",
                 [continuous], max(t[-1] for t in tokens) + 0.25)

    sizes = sorted({1, 2, 3, options.batch_size, *range(4, 10, 2)})
    rates = sorted({max(0.01, round(rate * scale, 3)) for scale in (0.35, 0.6, 0.85, 1, 1.35, 1.8)})
    timeouts = sorted({0.0, options.batch_delay, max(0.36, options.batch_delay * 2)})
    overheads = sorted({options.overhead, options.overhead * 2})
    bundles = []
    for timeout in timeouts:
        for overhead in overheads:
            grid = []
            for candidate_rate in rates:
                work = workload(candidate_rate, horizon, service, "poisson", options.seed)
                grid.append([
                    simulate(work, Policy(horizon, batch_size=size, batch_delay=timeout,
                                          batch_overhead=overhead, per_item=options.per_item), options.seed).metrics()["p95_ms"]
                    for size in sizes
                ])
            bundles.append({"timeout": timeout, "overhead": overhead, "p95": grid})
    plot = make_subplots(rows=2, cols=2, subplot_titles=("Ideal compute throughput", "Average compute time",
                                                         "Client response p95", "Hypothetical memory"))
    efficiency = [options.overhead + options.per_item * size for size in sizes]
    p95_values = bundles[timeouts.index(options.batch_delay) * len(overheads)]["p95"][rates.index(rate) if rate in rates else 0]
    angles = [( [size / t for size, t in zip(sizes, efficiency)], 1, 1, "items/s"),
              ( [1000 * t / size for size, t in zip(sizes, efficiency)], 1, 2, "ms per item"),
              (p95_values, 2, 1, "ms, completed requests"),
              ([96 + 14 * size for size in sizes], 2, 2, "MiB")]
    for y, row, col, label in angles:
        plot.add_scatter(x=sizes, y=y, mode="lines+markers", showlegend=False, row=row, col=col)
        plot.update_yaxes(title=label, row=row, col=col)
    plot.update_xaxes(title="Maximum batch size")
    gallery.html("batching_tradeoffs.html", "Batching changes compute and waiting", "Analytical compute and synthetic latency",
                 "T(B) = a + bB. The memory model is hypothetical: 96 MiB base plus 14 MiB per item. The response curve includes formation delay and worker queueing at the selected nominal rate. The fixed-size replay holds an incomplete final group at the horizon. Continuous decoding uses fixed-duration iterations and no KV cache.",
                 chart(plot, "Batch-size trade-offs", height=670), gif="dynamic_batching.gif")

    initial = timeouts.index(options.batch_delay) * len(overheads)
    surface = go.Figure(go.Surface(x=sizes, y=rates, z=bundles[initial]["p95"], colorscale="Viridis", connectgaps=False))
    surface.update_layout(scene={"xaxis_title": "Item limit", "yaxis_title": "Arrival (req/s)",
                                 "zaxis_title": "Response p95 (ms)"})
    html_options = "".join(f'<option value="{i}" {"selected" if i == initial else ""}>'
                           f'{row["timeout"] * 1000:g} ms timeout · {row["overhead"] * 1000:g} ms overhead</option>'
                           for i, row in enumerate(bundles))
    controls = '<div class="controls"><label>Timeout and fixed overhead<select id="schedule">' + html_options + '</select></label><label>Maximum batch size ceiling<select id="batch-limit">' + "".join(f'<option value="{i+1}" {"selected" if i == len(sizes)-1 else ""}>{size} items</option>' for i, size in enumerate(sizes)) + '</select></label><output id="readout"></output></div>'
    script = "const bundles=" + json.dumps(bundles) + ", sizes=" + json.dumps(sizes) + ";" + """
const choice=document.querySelector('#schedule'), limit=document.querySelector('#batch-limit');
function update(){
 const row=bundles[Number(choice.value)], n=Number(limit.value);
 Plotly.restyle('experiment-chart',{x:[sizes.slice(0,n)],z:[row.p95.map(values=>values.slice(0,n))]});
 document.querySelector('#readout').textContent=choice.selectedOptions[0].text+' · batch limits up to '+sizes[n-1];
}
[choice,limit].forEach(e=>e.addEventListener('input',update));update();
"""
    gallery.html("batching_latency_surface_3d.html", "Batching latency surface", "Finite-horizon synthetic p95",
                 "Change the timeout, fixed overhead and displayed batch-size ceiling. Each grid cell uses the same service-cost model and one seeded Poisson workload per rate. Completions alone define p95. Heavy overload can censor slower work at the horizon.",
                 chart(surface, "Response p95 under arrival pressure"), controls=controls, script=script)
    return {"static_policy": asdict(static), "dynamic_policy": asdict(dynamic), "arrival_rate": rate,
            "static": runs[0].metrics(), "dynamic": runs[1].metrics(), "continuous_token_times_s": tokens,
            "surface": bundles, "surface_rates": rates, "surface_sizes": sizes}
