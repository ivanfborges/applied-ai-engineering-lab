"""Bounded offline PNG/GIF/Plotly exports derived from shared simulation records."""

from dataclasses import dataclass
import html
import json
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import networkx as nx
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from lab_analysis import aggregate, task_record, weighted_failure
from simulator import TaskTrace, context_inputs, critical_path, propagation_view


COLORS = {"model": "#2874c7", "retrieval": "#008c95", "tool": "#e67e22",
          "error": "#cc3e49", "retry": "#b07900", "memory": "#8064b3",
          "validation": "#8064b3", "orchestration": "#788490", "queue": "#9ca6b2",
          "completion": "#23865b", "human": "#b64791"}
PALETTE = ["#2874c7", "#008c95", "#b07900", "#8064b3"]


@dataclass(frozen=True)
class RenderOptions:
    frames: int = 120
    fps: int = 12
    width: int = 1080
    height: int = 640
    gifs: bool = True

    def __post_init__(self):
        if not 6 <= self.frames <= 240 or not 1 <= self.fps <= 30:
            raise ValueError("frames must be 6-240 and fps 1-30")
        if self.width < 640 or self.height < 400:
            raise ValueError("render dimensions too small")


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "#f5f8fc",
                         "axes.facecolor": "#ffffff", "savefig.facecolor": "#f5f8fc"})


def color(span: dict) -> str:
    return COLORS["error"] if span["operational_status"] == "ERROR" else COLORS[span["operation_type"]]


def clean_json(value) -> str:
    def default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    return json.dumps(value, default=default, allow_nan=False).replace("<", "\\u003c")


def page(path: Path, title: str, mode: str, data: dict) -> None:
    script = Path(__file__).with_name("lab_interactions.js").read_text(encoding="utf-8")
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>@@LAB_TITLE@@</title>
<style>body{font:16px system-ui;margin:0;background:#eef3f9;color:#172b46}main{max-width:1320px;margin:auto;padding:24px}
h1{margin-bottom:8px}p{line-height:1.5}.tag{color:#39526e;font-size:14px}.controls{display:flex;gap:16px;flex-wrap:wrap;background:white;padding:16px;border-radius:10px}
label{display:flex;flex-direction:column;font-size:14px;gap:6px}input,select,button{font:inherit;padding:5px;max-width:180px}
.plot{min-height:430px;background:white;margin-top:18px;border-radius:10px}#summary{padding:18px;background:#dceaf7;margin:16px 0;white-space:pre-wrap}
table{border-collapse:collapse;width:100%;font-size:13px;background:white}td,th{padding:8px;border-bottom:1px solid #dce4ee;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:18px}a{color:#175a9b}button{cursor:pointer}
@media(max-width:650px){main{padding:12px}.grid{display:block}.plot{min-height:360px}table{display:block;overflow:auto}}</style>
<script>@@LAB_RUNTIME@@</script></head><body><main><a href="index.html">Lab index</a><h1>@@LAB_TITLE@@</h1>
<p class="tag">Synthetic simulation • hypothetical USD • virtual milliseconds • author interpretation review required</p>
<div id="controls" class="controls"></div><div id="summary" aria-live="polite"></div>
<div id="chart" class="plot"></div><div class="grid"><div id="chart2" class="plot"></div><div id="chart3" class="plot"></div></div>
<div id="details"></div><p id="limitations"></p></main><script>window.LAB=@@LAB_PAYLOAD@@;</script><script>@@LAB_SCRIPT@@</script></body></html>"""
    document = document.replace("@@LAB_TITLE@@", html.escape(title))
    document = document.replace("@@LAB_PAYLOAD@@", clean_json({"mode": mode, "data": data, "colors": COLORS}))
    document = document.replace("@@LAB_SCRIPT@@", script).replace("@@LAB_RUNTIME@@", get_plotlyjs())
    path.write_text(document, encoding="utf-8")


def figure(options: RenderOptions, rows: int = 1, cols: int = 1):
    style()
    return plt.subplots(rows, cols, figsize=(options.width / 100, options.height / 100),
                        dpi=100, squeeze=False, layout="constrained")


def save_png(fig, path: Path) -> None:
    fig.savefig(path, dpi=100)


def animate(fig, draw: Callable[[int], None], path: Path, options: RenderOptions) -> None:
    if options.gifs:
        animation = FuncAnimation(fig, draw, frames=options.frames, interval=1000 / options.fps,
                                  repeat=True, cache_frame_data=False)
        animation.save(path, writer=PillowWriter(fps=options.fps))
    plt.close(fig)


def draw_waterfall(ax, trace: TaskTrace, now: float) -> None:
    ax.clear()
    spans = [s.record() for s in trace.spans]
    for row, span in enumerate(spans):
        duration = min(span["duration_ms"], max(0, now - span["start_time"]))
        if now >= span["start_time"]:
            ax.barh(row, max(duration, .1), left=span["start_time"], color=color(span),
                    alpha=.45 if span["container"] else .95, height=.65)
    ax.set_yticks(range(len(spans)), [s["operation_name"] for s in spans], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, trace.root.end_time * 1.05))
    ax.set_xlabel("Virtual elapsed time (ms)")
    completed = [s for s in spans if not s["container"] and s["end_time"] <= now]
    active = sum(s["start_time"] <= now < s["end_time"] for s in spans if not s["container"])
    cost = sum(s["estimated_cost_usd"] for s in completed)
    ins = sum(s["input_tokens"] for s in completed)
    outs = sum(s["output_tokens"] for s in completed)
    errors = sum(s["operational_status"] == "ERROR" for s in completed)
    attempts = sum(s["operation_type"] == "tool" and s["start_time"] <= now for s in spans)
    status = trace.termination_reason if now >= trace.root.end_time else "running"
    ax.set_title(f"{trace.agent_configuration['name']} | t={now:.0f} ms | {status}\n"
                 f"active {active} • done {len(completed)} • tokens {ins:,}/{outs:,} • USD {cost:.4f} • attempts {attempts} • errors {errors}", fontsize=10)


def export_trace(out: Path, traces: list[TaskTrace], options: RenderOptions) -> None:
    chosen = traces[:3]
    fig, axes = figure(options)
    def draw(frame):
        phase = min(2, int(frame * 3 / options.frames))
        progress = (frame % (options.frames / 3)) / max(1, options.frames / 3 - 1)
        draw_waterfall(axes[0, 0], chosen[phase], min(1, progress) * chosen[phase].root.end_time)
    draw(options.frames - 1)
    save_png(fig, out / "agent_trace_waterfall.png")
    animate(fig, draw, out / "agent_trace_waterfall.gif", options)
    page(out / "agent_trace_waterfall.html", "Follow an agent execution", "trace",
         {"traces": [t.record() for t in traces]})


def export_graph(out: Path, trace: TaskTrace, options: RenderOptions) -> None:
    records = [s.record() for s in trace.spans]
    graph = nx.DiGraph([(s["parent_span_id"], s["span_id"]) for s in records if s["parent_span_id"]])
    layout = {s["span_id"]: (s["start_time"], -i) for i, s in enumerate(records)}
    fig, axes = figure(options)
    def draw(frame):
        ax = axes[0, 0]
        ax.clear()
        now = trace.root.end_time * frame / (options.frames - 1)
        visible = [s for s in records if s["start_time"] <= now]
        ids = [s["span_id"] for s in visible]
        subgraph = graph.subgraph(ids)
        nx.draw_networkx_edges(subgraph, layout, ax=ax, arrows=True, alpha=.35)
        nx.draw_networkx_nodes(subgraph, layout, ax=ax, node_size=90,
                               node_color=[color(next(s for s in records if s["span_id"] == n)) for n in subgraph])
        for s in visible:
            x, y = layout[s["span_id"]]
            ax.text(x + 15, y, f"{s['span_id']} · {s['operation_name']} · {s['service']}", fontsize=7, va="center")
        ax.set_xlim(-80, trace.root.end_time * 1.8)
        ax.set_ylim(-len(records), 1)
        ax.set_title(f"Context creates a trace tree • {trace.root.trace_id[-8:]} • virtual t={now:.0f} ms")
        ax.axis("off")
    animate(fig, draw, out / "distributed_trace_graph.gif", options)
    page(out / "distributed_trace_graph.html", "Context propagation and fragmentation", "graph",
         {"correct": propagation_view(trace), "missing": propagation_view(trace, True)})


def export_parallel(out: Path, variants: list[TaskTrace], options: RenderOptions) -> None:
    fig, axes = figure(options)
    maximum = max(t.root.end_time for t in variants)
    def draw(frame):
        ax = axes[0, 0]
        ax.clear()
        now = maximum * frame / (options.frames - 1)
        for row, trace in enumerate(variants):
            for span in trace.spans[1:]:
                width = min(span.duration_ms, max(0, now - span.start_time))
                if width:
                    name = span.operation_name
                    if name == "dispatch":
                        offset = -.72
                    elif name == "join":
                        offset = .72
                    elif name in {"tool.failed", "retry.backoff"}:
                        offset = .42
                    else:
                        tool_index = int(name[-1]) if name[-1].isdigit() else 1
                        offset = (tool_index - 1) * .42
                    ax.barh(row * 2 + offset, width, left=span.start_time,
                            color=color(span.record()), height=.30)
            active = sum(s.start_time <= now < s.end_time for s in trace.spans[1:])
            cp, _ = critical_path(trace)
            work = sum(s.duration_ms for s in trace.spans[1:] if s.operation_type == "tool")
            ax.text(maximum * 1.03, row * 2, f"L={trace.root.end_time:.0f} • work={work:.0f}\nCP={cp:.0f} • active={active} • {variants[0].root.end_time / trace.root.end_time:.2f}×", va="center", fontsize=8)
        ax.set_yticks([r * 2 for r in range(len(variants))], [t.agent_configuration["name"] for t in variants])
        ax.invert_yaxis()
        ax.set_xlim(0, maximum * 1.50)
        ax.set_xlabel("Virtual elapsed time (ms); work = summed tool intervals")
        ax.set_title(f"Overlapping work is not elapsed time • cursor {now:.0f} ms")
        ax.axvline(now, color="#172b46", alpha=.5)
    draw(options.frames - 1)
    save_png(fig, out / "execution_latency_comparison.png")
    animate(fig, draw, out / "sequential_vs_parallel.gif", options)
    page(out / "critical_path_analysis.html", "Critical paths and scheduling", "parallel",
         {"traces": [t.record() for t in variants],
          "paths": [critical_path(t)[1] for t in variants]})


def export_tokens(out: Path, options: RenderOptions) -> None:
    records = {s: context_inputs(s, 20) for s in ("full", "window", "summary", "selective")}
    fig, axes = figure(options, 2, 2)
    def draw(frame):
        limit = max(1, int(20 * (frame + 1) / options.frames))
        for ax in axes.flat:
            ax.clear()
        for index, (strategy, calls) in enumerate(records.items()):
            selected = [c for c in calls if c["iteration"] <= limit]
            x = [c["iteration"] for c in selected]
            inputs = np.array([c["input_tokens"] for c in selected])
            outputs = np.array([c["output_tokens"] for c in selected])
            axes[0, 0].plot(x, inputs, color=PALETTE[index], label=strategy)
            axes[0, 1].plot(x, inputs.cumsum(), color=PALETTE[index])
            axes[1, 0].plot(x, outputs.cumsum(), color=PALETTE[index])
            axes[1, 1].plot(x, (2 * inputs + 8 * outputs).cumsum() / 1e6, color=PALETTE[index])
        titles = ["Input tokens per call (summary calls included)", "Cumulative input tokens",
                  "Cumulative output tokens", "Cumulative inference cost (hypothetical USD)"]
        for ax, title in zip(axes.flat, titles):
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Agent iteration")
            ax.grid(alpha=.15)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Context strategies change accounting, not validated answer quality", fontsize=12)
    draw(options.frames - 1)
    save_png(fig, out / "token_consumption_comparison.png")
    animate(fig, draw, out / "context_growth.gif", options)
    page(out / "token_growth_surface.html", "Context growth and token amplification", "tokens", {})


def export_latency(out: Path, frames: dict[str, pd.DataFrame], options: RenderOptions) -> None:
    fig, axes = figure(options, 2, 2)
    max_latency = max(f.latency_ms.max() for f in frames.values())
    bins = np.linspace(0, max_latency, 45)
    def draw(frame):
        for ax in axes.flat:
            ax.clear()
        for i, (name, population) in enumerate(frames.items()):
            n = max(10, int(len(population) * (frame + 1) / options.frames))
            subset = population.iloc[:n]
            values = subset.latency_ms.to_numpy()
            axes[0, 0].hist(values, bins=bins, alpha=.38, color=PALETTE[i], label=f"{name} n={len(values)}")
            axes[0, 1].plot(np.sort(values), np.arange(1, len(values) + 1) / len(values), color=PALETTE[i])
            quantiles = np.percentile(values, [50, 95, 99], method="inverted_cdf")
            axes[1, 0].plot([50, 95, 99], quantiles, "o-", color=PALETTE[i])
            axes[1, 1].scatter(subset.complexity, values, s=5, alpha=.2, color=PALETTE[i])
        axes[0, 0].set_title("Distribution grows with observed tasks")
        axes[0, 0].legend(fontsize=7)
        axes[0, 1].set_title("Empirical cumulative distribution")
        axes[0, 1].set_ylabel("Cumulative probability")
        axes[1, 0].set_title("Nearest-rank percentiles")
        axes[1, 0].set_xlabel("Percentile")
        axes[1, 0].set_ylabel("Virtual latency (ms)")
        axes[1, 1].set_title("Complexity versus virtual latency")
        axes[1, 1].set_xlabel("Synthetic complexity")
        for ax in axes[0]:
            ax.set_xlabel("Virtual latency (ms)")
        fig.suptitle("Simulated tails • log-normal service times • no measured model performance", fontsize=12)
    draw(options.frames - 1)
    save_png(fig, out / "latency_percentiles.png")
    animate(fig, draw, out / "latency_distribution.gif", options)
    page(out / "latency_ecdf.html", "Why the average hides slow tasks", "latency",
         {"populations": {k: v.to_dict("records") for k, v in frames.items()}})


def export_retries(out: Path, retry: pd.DataFrame, reliability: pd.DataFrame, options: RenderOptions) -> None:
    fig, axes = figure(options)
    def draw(frame):
        ax = axes[0, 0]
        ax.clear()
        upto = max(1, int(40 * (frame + 1) / options.frames))
        steps = np.arange(1, upto + 1)
        for i, p in enumerate((.9, .95, .99)):
            ax.plot(steps, p ** steps, color=PALETTE[i], label=f"p={p} independent required steps")
            subset = reliability[(reliability.p == p) & (reliability.steps <= upto)]
            ax.errorbar(subset.steps, subset.observed, yerr=2 * subset.mc_se, fmt="o", color=PALETTE[i], markersize=4)
        ax.set(xlim=(1, 40), ylim=(0, 1.04), xlabel="Required operations (no retries)", ylabel="Task success probability")
        ax.set_title("Independent-step reliability • theory lines and Monte Carlo ±2 SE")
        ax.legend(fontsize=9)
    animate(fig, draw, out / "reliability_degradation.gif", options)
    fig, axes = figure(options, 1, 2)
    for ax, column, title in zip(axes.flat, ("expected_success", "expected_attempts"),
                                 ("Success probability", "Expected attempts")):
        matrix = retry.pivot(index="retries", columns="failure_probability", values=column)
        image = ax.imshow(matrix.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(matrix.columns)), [str(q) for q in matrix.columns])
        ax.set_yticks(range(4), range(4))
        ax.set(xlabel="Attempt failure probability q", ylabel="Retries after initial attempt", title=title)
        fig.colorbar(image, ax=ax, shrink=.7)
    save_png(fig, out / "retry_amplification_heatmap.png")
    plt.close(fig)
    data = {"retry": retry.to_dict("records"), "reliability": reliability.to_dict("records")}
    page(out / "retry_reliability_surface.html", "Retries: reliability and persistent outages", "retries", data)
    page(out / "retry_cost_surface.html", "Retries: expected attempts and hypothetical cost", "retry_cost", data)


def export_cost(out: Path, traces: list[TaskTrace], frame: pd.DataFrame, options: RenderOptions) -> None:
    selected = [traces[i] for i in (0, 1, 2, 3, 8)]
    records = pd.DataFrame([task_record(t) for t in selected])
    fig, axes = figure(options)
    bottom = np.zeros(len(records))
    for kind in ("model", "retrieval", "tool", "orchestration", "human"):
        values = records[f"cost_{kind}"].to_numpy()
        axes[0, 0].bar(range(len(records)), values, bottom=bottom, label=kind, color=COLORS[kind])
        bottom += values
    axes[0, 0].set_xticks(range(len(records)), [t.agent_configuration["name"] for t in selected])
    axes[0, 0].set(ylabel="Hypothetical USD", title="Direct charges include failed attempts and human assistance")
    axes[0, 0].legend()
    save_png(fig, out / "task_cost_breakdown.png")
    plt.close(fig)
    fig, axes = figure(options, 1, 2)
    def draw(index):
        n = max(1, int(len(frame) * (index + 1) / options.frames))
        subset = frame.iloc[:n]
        xs = np.arange(1, n + 1)
        spent = subset.cost_usd.cumsum().to_numpy()
        successes = subset.task_success.cumsum().to_numpy()
        for ax in axes.flat:
            ax.clear()
        axes[0, 0].plot(xs, spent, label="Cumulative USD", color=PALETTE[0])
        axes[0, 0].set(xlabel="Attempted tasks", ylabel="Hypothetical USD", title=f"Cumulative spending • {n} tasks")
        axes[0, 1].plot(xs, spent / xs, label="Cost per attempt", color=PALETTE[0])
        per_success = np.divide(spent, successes, out=np.full(n, np.nan), where=successes > 0)
        axes[0, 1].plot(xs, per_success, label="All cost / successful tasks", color=PALETTE[1])
        axes[0, 1].set(xlabel="Attempted tasks", ylabel="Hypothetical USD", title=f"Evaluated successes: {successes[-1]} • zero success = undefined")
        axes[0, 1].legend(fontsize=8)
    animate(fig, draw, out / "cost_per_success.gif", options)
    page(out / "cost_comparison.html", "Cost per attempt versus cost per success", "cost",
         {"tasks": frame.to_dict("records"), "traces": [t.record() for t in selected]})


def export_pareto(out: Path, landscape: pd.DataFrame, options: RenderOptions) -> None:
    eligible = landscape[landscape.pareto_eligible]
    fig, axes = figure(options)
    for efficient, label, color_value in ((False, "Dominated in 3D", "#99a8b9"), (True, "Pareto efficient in 3D", "#008c95")):
        selected = eligible[eligible.pareto == efficient]
        axes[0, 0].scatter(selected.cost_per_success_usd, selected.task_success_rate,
                           c=selected.p95_ms, cmap="viridis", s=60 if efficient else 18,
                           marker="D" if efficient else "o", label=label, edgecolors=color_value)
    axes[0, 0].set(xlabel="All cost / successful tasks (hypothetical USD)", ylabel="Simulated task success rate",
                  title="2D projection of a three-objective frontier • latency can hide dominance")
    axes[0, 0].legend()
    save_png(fig, out / "pareto_frontier.png")
    plt.close(fig)
    style()
    fig = plt.figure(figsize=(options.width / 100, options.height / 100), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.scatter(eligible.cost_per_success_usd, eligible.p95_ms, eligible.task_success_rate,
               c=np.where(eligible.pareto, 1, 0), cmap="viridis", s=28)
    ax.set(xlabel="USD / successful task", ylabel="Virtual P95 (ms)", zlabel="Simulated task success",
           title="Three meaningful objectives • no commercial model benchmark")
    def draw(index):
        ax.view_init(elev=24, azim=20 + 360 * index / options.frames)
    animate(fig, draw, out / "pareto_frontier_rotation.gif", options)
    payload = landscape.astype(object).where(pd.notna(landscape), None).to_dict("records")
    page(out / "quality_latency_cost_3d.html", "Quality, latency and cost trade-offs", "pareto", {"configurations": payload})


def export_sampling(out: Path, population: pd.DataFrame, comparison: pd.DataFrame,
                    retained: dict, options: RenderOptions) -> None:
    fig, axes = figure(options, 1, 2)
    x = np.arange(len(comparison))
    axes[0, 0].bar(x - .18, comparison.naive_failure_rate, .36, label="Naive sample", color=PALETTE[0])
    axes[0, 0].bar(x + .18, comparison.weighted_failure_rate, .36, label="IPW ratio estimate", color=PALETTE[1])
    axes[0, 0].axhline(float((~population.task_success).mean()), color=COLORS["error"], label="True population")
    axes[0, 0].set_xticks(x, comparison.policy, rotation=20)
    axes[0, 0].set(ylabel="Failure proportion", title=f"Debugging samples • population N={len(population):,}")
    axes[0, 0].legend(fontsize=8)
    for i, (name, subset) in enumerate(retained.items()):
        values = np.sort(subset.latency_ms)
        axes[0, 1].plot(values, np.arange(1, len(values) + 1) / len(values), label=name, color=PALETTE[i])
    axes[0, 1].set(xlabel="Virtual latency (ms)", ylabel="Empirical cumulative probability", title="Retained samples change latency distributions")
    axes[0, 1].legend(fontsize=8)
    save_png(fig, out / "sampling_comparison.png")
    plt.close(fig)
    fig, axes = figure(options)
    def draw(index):
        ax = axes[0, 0]
        ax.clear()
        fraction = (index + 1) / options.frames
        counts = []
        estimates = []
        for name in comparison.policy:
            subset = retained[name].iloc[:max(1, int(len(retained[name]) * fraction))]
            counts.append(len(subset))
            estimates.append((float((~subset.task_success).mean()),
                              weighted_failure((~subset.task_success).to_numpy(), subset.inclusion_probability)))
        ax.bar(x, counts, color=PALETTE)
        for j, (naive, weighted_estimate) in enumerate(estimates):
            ax.text(j, counts[j], f"naive {naive:.1%}\nweighted {weighted_estimate:.1%}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, comparison.policy)
        ax.set_ylim(0, comparison.retained.max() * 1.25)
        ax.set(ylabel="Retained traces processed", title=f"A retained sample is not the population • progress {fraction:.0%}\nRates recomputed from each accumulated retained sample")
    animate(fig, draw, out / "trace_sampling_bias.gif", options)
    page(out / "sampling_analysis.html", "Trace retention and statistical bias", "sampling",
         {"tasks": population.to_dict("records"), "seed": 98,
          "comparison": comparison.to_dict("records")})


def export_semantic(out: Path, population: pd.DataFrame, traces: list[TaskTrace], options: RenderOptions) -> None:
    fig, axes = figure(options, 1, 2)
    matrix = np.zeros((2, 2), dtype=int)
    for _, row in population.iterrows():
        matrix[int(row.operational_success), int(row.semantic_success)] += 1
    axes[0, 0].imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[0, 0].text(j, i, f"{matrix[i,j]:,}", ha="center", va="center", fontsize=18,
                              color="white" if matrix[i,j] > matrix.max() / 2 else "#172b46")
    axes[0, 0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Incorrect / absent", "Correct"],
                  yticklabels=["Failed", "Completed"], xlabel="Simulated semantic outcome", ylabel="Operational outcome", title="Independent recorded outcomes")
    axes[0, 1].bar(["Operational", "Semantic", "Task"], [population[c].mean() for c in
                          ("operational_success", "semantic_success", "task_success")], color=PALETTE[:3])
    axes[0, 1].set(ylim=(0, 1), ylabel="Population proportion", title="Quality labels are simulated, not evaluated answers")
    save_png(fig, out / "operational_vs_semantic_success.png")
    plt.close(fig)
    page(out / "semantic_failure_analysis.html", "Operational completion is not task quality", "semantic",
         {"tasks": population.to_dict("records"), "traces": [t.record() for t in traces]})


def export_dashboard(out: Path, populations: dict[str, pd.DataFrame], trace_sets: dict[str, list[TaskTrace]]) -> None:
    page(out / "agent_observability_dashboard.html", "Agent observability laboratory", "dashboard",
         {"populations": {name: frame.to_dict("records") for name, frame in populations.items()},
          "trace_sets": {name: [t.record() for t in traces] for name, traces in trace_sets.items()}})
