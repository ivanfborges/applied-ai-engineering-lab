"""Latency decomposition, streaming delivery and asynchronous job experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from random import Random

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from serving_experiments import range_controls, trace_panel
from serving_render import COLORS, INK, Panel, Span, chart, path_gif, timeline_gif, timeline_html
from serving_simulation import Policy, simulate, workload


def latency_decomposition(gallery, _options):
    labels = ("Network", "Queue", "Preprocessing", "Inference", "Postprocessing", "Startup", "Model load")
    scenarios = {
        "Inference dominated": (24, 18, 28, 240, 12, 0, 0),
        "Queue dominated": (22, 300, 24, 67, 13, 0, 0),
        "Network dominated": (280, 14, 36, 70, 16, 0, 0),
        "Preprocessing dominated": (25, 30, 230, 75, 17, 0, 0),
        "Cold-start dominated": (32, 15, 22, 130, 14, 620, 850),
    }
    plot = go.Figure()
    colors = [COLORS[key] for key in ("online", "wait", "async", "stream", "batch", "cold", "done")]
    defaults = scenarios["Inference dominated"]
    for name, value, color in zip(labels, defaults, colors):
        plot.add_bar(y=["Baseline", "Optimized model"], x=[value, value / 2 if name == "Inference" else value],
                     name=name, orientation="h", marker_color=color)
    plot.update_layout(barmode="stack", xaxis_title="Serial path duration (ms)")
    dropdown = '<label>Scenario<select id="preset">' + "".join(f"<option>{name}</option>" for name in scenarios) + "</select></label>"
    controls = range_controls(
        [(f"piece-{i}", f"{name} (ms)", 0, 1000, 1, defaults[i]) for i, name in enumerate(labels)]
        + [("speed", "Inference speedup (×)", 1, 6, 0.1, 2)], extra=dropdown,
    )
    script = "const presets=" + json.dumps(scenarios) + ";" + """
const pieces=Array.from({length:7},(_,i)=>document.getElementById('piece-'+i));
const speed=document.getElementById('speed'), preset=document.getElementById('preset');
function update(){
 const values=pieces.map(el=>Number(el.value));
 const optimized=values.map((x,i)=>i===3?x/Number(speed.value):x);
 Plotly.restyle('experiment-chart',{x:values.map((x,i)=>[x,optimized[i]])});
 const baseline=values.reduce((a,b)=>a+b,0), newTotal=optimized.reduce((a,b)=>a+b,0);
 document.querySelector('#readout').textContent= pieces.map((el,i)=>el.parentNode.firstChild.textContent+' '+values[i]).join(' · ')+
   ' | '+baseline.toFixed(1)+' → '+newTotal.toFixed(1)+' ms';
}
preset.addEventListener('change',()=>{pieces.forEach((el,i)=>el.value=presets[preset.value][i]);update()});
[...pieces,speed].forEach(el=>el.addEventListener('input',update));update();
"""
    gallery.html("latency_decomposition.html", "Which component dominates end-to-end time?",
                 "Illustrative serial-path arithmetic",
                 "Change a preset or adjust any stage. A model speedup affects inference only. Cold initialization applies to the selected request, and overlapping work would instead require a critical-path calculation.",
                 chart(plot, "Baseline and optimized model"), controls=controls, script=script)
    comparisons = {name: (sum(values), sum(values) - values[3] / 2) for name, values in scenarios.items()}
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for i, (name, (old, new)) in enumerate(comparisons.items()):
        ax.barh(i, old, height=0.58, color="#d2e1ee")
        ax.barh(i, new, height=0.27, color=COLORS["stream"])
        ax.text(old + 14, i, f"−{(old-new)/old:.0%}", va="center", color=INK)
    ax.set(yticks=range(len(comparisons)), yticklabels=list(comparisons),
           xlabel="Elapsed serial path (ms)", title="The same 2× model speedup has different end-to-end effects")
    ax.legend(["Baseline", "Optimized"], frameon=False)
    gallery.png("latency_optimization_comparison.png", fig)
    return {"components_ms": scenarios, "baseline_and_2x_inference_ms": comparisons}


def token_schedule(count, prefill, first_decode, interval, variability, seed):
    if type(count) is not int or count < 1 or min(prefill, first_decode) < 0 or interval <= 0 or not 0 <= variability < 1:
        raise ValueError("positive token count and interval, nonnegative prefill and first decode, variability in [0, 1)")
    random = Random(seed)
    times = [prefill + first_decode]
    for _ in range(count - 1):
        times.append(times[-1] + interval * random.uniform(1 - variability, 1 + variability))
    return times


def streaming_metrics(times, buffered=False):
    count = len(times)
    first, last = times[0], times[-1]
    tpot = (last - first) / (count - 1) if count > 1 else None
    return {"tokens": count, "first_delivered_ms": 1000 * (last if buffered else first),
            "generation_ttft_ms": first * 1000, "generation_tpot_ms": tpot * 1000 if tpot is not None else None,
            "completion_ms": last * 1000, "decode_tokens_per_s_after_first": 1 / tpot if tpot is not None else None}


def streaming(gallery, options):
    times = token_schedule(options.tokens, options.prefill, options.first_decode, options.token_interval,
                           options.token_variability, options.seed)
    end = times[-1] + 0.3
    names = ("Incremental output", "Buffered output")
    panels = []
    for title, buffered in zip(names, (False, True)):
        spans = [Span("Model", 0, options.prefill, "batch", "prompt / prefill"),
                 Span("Model", options.prefill, times[0], "online", "first decode")]
        for i, t in enumerate(times):
            if i > 0:
                spans.append(Span("Model", times[i - 1], t, "online", "decode"))
            if not buffered:
                spans.append(Span("Client", t, t + 0.022, "stream", f"T{i + 1}"))
        if buffered:
            spans.append(Span("Client", times[-1], times[-1] + 0.065, "stream", f"{len(times)} tokens"))
        panels.append(Panel(title, ["Model", "Client"], spans))

    def counter(index, now):
        produced = sum(t <= now for t in times)
        delivered = produced if index == 0 else len(times) if now >= times[-1] else 0
        return f"{produced}/{len(times)} generated · {delivered} received"

    timeline_gif(gallery, "llm_streaming_comparison.gif", "Generation clock and delivery clock",
                 "Both paths generate the same synthetic tokens at the same times · teal is client delivery",
                 panels, end, stats=counter)
    plot = go.Figure()
    plot.add_scatter(x=[0, *times, end], y=[0, *range(1, len(times) + 1), len(times)],
                     line_shape="hv", name="Incremental client")
    plot.add_scatter(x=[0, times[-1], end], y=[0, len(times), len(times)],
                     line_shape="hv", name="Buffered client", line_color=COLORS["async"])
    plot.add_scatter(x=times[1:], y=[(b - a) * 1000 for a, b in zip(times, times[1:])],
                     mode="lines+markers", name="Generation inter-token time (ms)", yaxis="y2")
    plot.update_layout(xaxis_title="Simulated time (s)", yaxis={"title": "Cumulative tokens received"},
                       yaxis2={"overlaying": "y", "side": "right", "title": "Inter-token time (ms)"})
    stream, buffered = streaming_metrics(times), streaming_metrics(times, buffered=True)
    controls = range_controls([("clock", "Mark time (model ms)", 0, int(end * 1000) + 1, 5, 0)])
    plot.add_vline(x=0)
    script = "const schedule=" + json.dumps(times) + ";" + """
const clock=document.querySelector('#clock');
function update(){
 const t=Number(clock.value)/1000, n=schedule.filter(time=>time<=t).length;
 document.querySelector('#readout').textContent='t = '+t.toFixed(3)+' s · '+n+
  ' incremental · '+(t>=schedule.at(-1)?schedule.length:0)+' buffered';
 Plotly.relayout('experiment-chart',{'shapes[0].x0':t,'shapes[0].x1':t});
}
clock.addEventListener('input',update);update();
"""
    gallery.html("token_generation_timeline.html", "Synthetic token generation and delivery", "Scheduled synthetic output",
                 "The prompt/prefill stage ends before the first decoding step. A shared generation schedule gives both clients the same completion time. Buffered delivery exposes the first token only at the end. TPOT is undefined for one token. No tokenizer, model or network transport runs.",
                 chart(plot, "Tokens received and inter-token latency"), controls=controls,
                 script=script, gif="llm_streaming_comparison.gif")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7), layout="constrained")
    for i, (label, data) in enumerate(zip(names, (stream, buffered))):
        axes[0].bar(i - 0.15, data["first_delivered_ms"], width=0.28, color=COLORS["stream"])
        axes[0].bar(i + 0.15, data["completion_ms"], width=0.28, color=COLORS["online"])
    axes[0].set(xticks=[0, 1], xticklabels=["Streaming", "Buffered"], ylabel="Simulated ms", title="First delivery and completion")
    axes[0].legend(["First delivery", "Completion"], frameon=False)
    if len(times) > 1:
        axes[1].plot(range(2, len(times) + 1), [(b - a) * 1000 for a, b in zip(times, times[1:])],
                     "o-", color=COLORS["stream"], label=f'Reciprocal TPOT = {stream["decode_tokens_per_s_after_first"]:.2f} tokens/s')
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "One token · TPOT undefined", transform=axes[1].transAxes, ha="center")
    axes[1].set(xlabel="Generated token index", ylabel="Inter-token latency (ms)", title="Model generation schedule")
    gallery.png("streaming_metrics.png", fig)
    return {"generation_times_s": times, "streaming": stream, "buffered": buffered}


def deduplicate(deliveries):
    """Deduplicate ordered logical job submissions, binding the key to content."""
    accepted, duplicates = {}, []
    for now, request in sorted(deliveries, key=lambda item: item[0]):
        key = request.request_id
        if key in accepted:
            prior = accepted[key]
            if (prior.input_size, prior.model_version, prior.service) != (
                request.input_size, request.model_version, request.service
            ):
                raise ValueError(f"idempotency key {key} already belongs to a different payload")
            duplicates.append((now, key))
        else:
            accepted[key] = replace(request, arrival=now)
    return list(accepted.values()), duplicates


def asynchronous(gallery, options):
    horizon = options.duration or 15
    ack = 0.04
    rows = workload(options.arrival_rate or 3, horizon - ack, options.service_rate or 4,
                    options.traffic or "poisson", options.seed)
    deliveries = [(row.arrival + ack, row) for row in rows]
    deliveries.extend((row.arrival + ack + 0.16, row) for row in rows[::4] if row.arrival + ack + 0.16 < horizon)
    accepted, duplicates = deduplicate(deliveries)
    policy = Policy(horizon, workers=max(2, options.workers), concurrency=options.concurrency,
                    queue_capacity=max(8, options.queue_capacity), failure=options.failure,
                    retries=options.retries, permanent_failure=options.permanent_failure,
                    backoff=options.backoff, deadline=options.deadline)
    run = simulate(accepted, policy, options.seed)
    selection = []
    for status in ("completed", "failed", "dead-lettered", "unfinished"):
        matching = [row for row in run.traces if row.status == status
                    or (status == "unfinished" and row.status in {"pending", "running", "retrying"})]
        selection.extend(sorted(matching, key=lambda row: -row.retries)[:2])
    if not selection:
        selection = run.traces[:6]
    panel = trace_panel("Accepted jobs", run, selected=selection, receipts=True)
    for time, key in duplicates:
        row = f"R{key + 1:02}"
        if row in panel.rows:
            panel.spans.append(Span(row, time, min(horizon, time + 0.12), "async", "duplicate suppressed"))

    def counters(_index, now):
        accepted_count = sum(row.request.arrival <= now for row in run.traces)
        done = sum(row.completion is not None and row.completion <= now for row in run.traces)
        retry = sum(state == "retrying" and t <= now for row in run.traces for t, state in row.events)
        dead = sum(state == "dead-lettered" and t <= now for row in run.traces for t, state in row.events)
        return f"{accepted_count} accepted · {done} completed · {retry} retry signals · {dead} DLQ"

    timeline_gif(gallery, "retry_and_idempotency.gif", "One logical job, bounded retries",
                 "Purple receipt or duplicate · orange pending/backoff · blue running · green result · red terminal error",
                 [panel], horizon, stats=counters)
    success = [row for row in run.traces if row.completion is not None][:4]
    routes = [
        (["Client", "Submission API", "Job ID", "Queue", "Worker", "Result store", "Poll result"], "async",
         [(row.request.arrival - ack, row.completion - row.request.arrival + ack + 0.35) for row in success]),
        (["Key accepted", "Duplicate delivery", "Check job state", "Reuse receipt"], "wait",
         [(time, min(0.8, horizon - time)) for time, _ in duplicates[:4]]),
    ]
    path_gif(gallery, "asynchronous_job_lifecycle.gif", "An acknowledgment and a result are separate events",
             "Illustrative path driven by simulated acceptance and completion timestamps · queue and store are abstractions",
             routes, horizon, status=lambda t: counters(0, t))
    timeline_html(gallery, "asynchronous_metrics.html", "Deferred acceptance, execution and delivery",
                  "A simulated 202 receipt returns after 40 ms. Duplicate deliveries reuse the logical job key, while the worker retries transient failures with bounded exponential backoff and jitter. Permanent failure and exhaustion are separate states. A simulated queue and result store carry no real persistence guarantees.",
                  [panel], horizon, stats=counters, gif="asynchronous_job_lifecycle.gif")
    values = run.metrics()
    return {"policy": asdict(policy), "acceptance_ms": ack * 1000 if accepted else None,
            "duplicate_deliveries_s": duplicates, "duplicate_logical_executions": 0,
            "completion_fraction": values["completion_fraction"],
            "end_to_end_mean_ms": values["mean_ms"] + ack * 1000 if values["mean_ms"] is not None else None,
            "mean_queue_and_dispatch_ms": values["mean_first_start_ms"],
            "retry_fraction": sum(row.retries > 0 for row in run.traces) / len(run.traces) if run.traces else 0,
            "metrics": values}
