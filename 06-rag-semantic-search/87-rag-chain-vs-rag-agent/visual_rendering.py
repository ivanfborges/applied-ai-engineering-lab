"""Trace-driven raster animations and offline Plotly exports for the private lab."""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import TruncatedSVD

from lab_evaluation import CASES, fact_metrics
from simulation import ARCHITECTURES, COLORS, Backend, Config, corpus, run

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#f5f7fb", "axes.facecolor": "#ffffff"})


def html_plot(fig, path: Path, note: str):
    fig.update_layout(template="plotly_white", font_size=14, margin=dict(t=110, b=90),
                      title=dict(subtitle=dict(text=note)), height=720)
    fig.write_html(path, include_plotlyjs=True, full_html=True, config={"displaylogo": False})


def gif(fig, callback, frames, path, fps=1.2):
    animation = FuncAnimation(fig, callback, frames=frames, interval=1000/fps, repeat=True)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)


def wrapped(value, width=73):
    return "\n".join(textwrap.wrap(str(value), width))


def execution_panel(ax, result, index, title):
    ax.clear()
    ax.set(xlim=(0, 10), ylim=(-5.8, 6.7))
    ax.axis("off")
    event = result["trace"][min(index, len(result["trace"])-1)]
    adaptive = result["config"]["architecture"] == "Adaptive"
    stages = ["receive", "initialize", "decide", "retrieve", "inspect", "reformulate", "follow_reference", "assemble", "answer", "response"] if adaptive else ["receive", "initialize", "retrieve", "inspect", "assemble", "answer", "response"]
    active = event["action"]
    if active in {"abstain", "unsafe_stop", "reject_answer", "reject_tool"} or (result["status"] == "abstain" and event["termination_reason"]):
        stages[-2] = active
        if active == "response":
            stages[-2] = "abstain"
    positions = {stage: (1.1+(i%3)*3.6, 5.6-(i//3)*1.45) for i, stage in enumerate(stages)}
    color = COLORS[result["config"]["architecture"]]
    for previous, current in zip(stages, stages[1:]):
        x, y = positions[previous]
        nx, ny = positions[current]
        ax.annotate("", xy=(nx, ny), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=2,
                    color=color if current == active else "#cbd5e1"), zorder=1)
    # Actual observed transition can loop back; this overlay follows the trace.
    if index > 0:
        previous = result["trace"][min(index-1, len(result["trace"])-1)]["action"]
        if previous in positions and active in positions and previous != active:
            ax.annotate("", xy=positions[active], xytext=positions[previous],
                        arrowprops=dict(arrowstyle="->", color=color, lw=3, connectionstyle="arc3,rad=.16"))
    for stage, (x, y) in positions.items():
        stage_color = COLORS["tool"] if stage in {"retrieve", "follow_reference"} else color
        if stage == "inspect" and event["new_evidence"]:
            stage_color = COLORS["supported"]
        if stage in {"abstain", "unsafe_stop", "reject_answer", "reject_tool"}:
            stage_color = COLORS["missing"]
        ax.add_patch(FancyBboxPatch((x-1, y-.35), 2.1, .7, boxstyle="round,pad=.1",
                                   fc=stage_color if stage == active else "white", ec=stage_color, lw=2, zorder=2))
        ax.text(x, y, stage.replace("_", "\n"), ha="center", va="center", fontsize=9,
                color="white" if stage == active else "#172033", zorder=3)
    state = event["state"]
    lines = [f"Step {event['step']} | action: {active}",
             f"Remaining calls: {state['remaining_calls']} | docs: {state['remaining_documents']} | steps: {state['remaining_steps']}",
             f"Evidence: {', '.join(state['evidence']) or 'none'}",
             f"New: {', '.join(event['new_evidence']) or 'none'} | returned: {', '.join(event['retrieved_ids']) or '-'}",
             f"Missing (runtime rules): {', '.join(state['missing']) or 'none'}",
             f"Query: {event['query'] or state['current_query']}",
             f"Termination: {event['termination_reason'] or 'running'}"]
    ax.text(.05, -1.1, "\n".join(wrapped(s, 68) for s in lines),
            va="top", fontsize=9, family="monospace")
    if event["termination_reason"]:
        ax.text(.05, -3.8, wrapped(f"{result['status'].upper()}: {result['response'][:170]}", 75),
                va="top", fontsize=9, color=COLORS["missing"] if result["status"] == "abstain" else COLORS["supported"])
    ax.set_title(title, color=color, fontweight="bold", fontsize=13)


def side_by_side(case, backend, path):
    fixed = run(case["question"], backend, Config("Fixed"))
    adaptive = run(case["question"], backend, Config("Adaptive"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    fig.suptitle("Same request, same TF-IDF backend — actual simulation traces\n"+wrapped(case["question"], 100), fontsize=14)
    fig.subplots_adjust(top=.82, bottom=.10, wspace=.12)
    def draw(index):
        execution_panel(axes[0], fixed, index, "Fixed chain (k=1)")
        execution_panel(axes[1], adaptive, index, "Adaptive rules (k=1, cap=4)")
    fig.text(.05, .02, "Blue: fixed | purple: decisions | cyan: tools | red: failure. Timings are not real-time playback.", fontsize=10)
    gif(fig, draw, max(len(fixed["trace"]), len(adaptive["trace"])), path)
    return fixed, adaptive


def state_graph(results, path):
    sequences = [(label, result, i) for label, result in results for i in range(len(result["trace"]))]
    fig, ax = plt.subplots(figsize=(13, 8))
    def draw(index):
        label, result, step = sequences[index]
        execution_panel(ax, result, step, f"State → action → observation: {label}")
        state = result["trace"][step]["state"]
        ax.text(0, -5.15, wrapped(f"Claims: {state['claims']} | Pending refs: {state['pending_references']}", 120), fontsize=9)
    fig.text(.05, .025, "a=π(s) for these deterministic rules; o=E(a,s); next state=U(s,a,o). No model reasoning is simulated.")
    gif(fig, draw, len(sequences), path)


def evidence_animation(case, backend, path, matrix_path, coverage_path, animate=True):
    results = [(a, run(case["question"], backend, Config(a))) for a in ARCHITECTURES]
    results.append(("Fixed k=4", run(case["question"], backend, Config("Fixed", top_k=4))))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1, 1.3]})
    fig.subplots_adjust(hspace=.72, bottom=.12, top=.88)
    required = list(case["facts"])
    count = max(len(result["trace"]) for _, result in results)
    def draw(index):
        for ax in axes:
            ax.clear()
        matrix = []
        for label, result in results:
            prefix = result["trace"][:min(index+1, len(result["trace"]))]
            call, xs, ys = 0, [0], [0]
            for event in prefix:
                if event["action"] in {"retrieve", "follow_reference"}:
                    call += 1
                    xs.append(call)
                    ys.append(fact_metrics(event["state"]["evidence"], case["facts"])["fact_coverage"] or 0)
            color = COLORS.get(label, "#111827")
            axes[0].step(xs, ys, where="post", label=label, color=color, lw=2)
            event = prefix[-1]
            facts = fact_metrics(event["state"]["evidence"], case["facts"])
            matrix.append([int(key in facts["supported_facts"]) for key in required])
        axes[0].set(xlim=(0, 4), ylim=(-.03, 1.07), xlabel="Actual retrieval calls", ylabel="Required-fact coverage",
                    title="Cumulative independently annotated evidence coverage")
        axes[0].legend(ncol=3, fontsize=9, loc="lower right")
        axes[1].imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        axes[1].set(yticks=range(len(results)), yticklabels=[label for label, _ in results],
                    xticks=range(len(required)), xticklabels=required, title=f"Evidence matrix — trace event {index}")
        for i, (label, result) in enumerate(results):
            event = result["trace"][min(index, len(result["trace"])-1)]
            ids = event["state"]["evidence"]
            facts = fact_metrics(ids, case["facts"])
            relevant = [d for d in ids if fact_metrics([d], case["facts"])["evidence_precision"] == 1]
            history = [d for e in result["trace"][:index+1] for d in e["retrieved_ids"]]
            duplicate = len(history)-len(set(backend.by_id[d].content for d in history))
            axes[1].text(len(required)-.4, i, f" IDs={ids} | relevant={len(relevant)}\n irrelevant={len(ids)-len(relevant)}, duplicates={duplicate}", fontsize=8, va="center")
        axes[1].set_xlim(-.5, len(required)+4)
    fig.suptitle("Evidence acquisition — facts scored after execution, never passed to the controller", fontsize=13)
    fig.text(.05, .025, "Green: supported requirement; red: missing. Metadata/topic matches alone do not count. Greeting coverage is n/a.")
    draw(count-1)
    fig.savefig(matrix_path, dpi=160)
    if animate:
        gif(fig, draw, count, path)
    else:
        plt.close(fig)
    document_name = "document_by_step.png" if matrix_path.name == "retrieval_evidence_matrix.png" else matrix_path.stem+"_documents.png"
    document_heatmap(results, case, matrix_path.with_name(document_name))
    plot = go.Figure()
    for label, result in results:
        events = [event for event in result["trace"] if event["action"] in {"retrieve", "follow_reference"}]
        values = [0]+[fact_metrics(event["state"]["evidence"], case["facts"])["fact_coverage"] for event in events]
        plot.add_scatter(x=list(range(len(values))), y=values, name=label, mode="lines+markers",
                         line=dict(shape="hv", color=COLORS.get(label, "#111827")))
    plot.update_layout(title="Fixed breadth vs iterative retrieval", xaxis_title="Actual retrieval calls",
                       yaxis=dict(title="Required-fact coverage", range=[-.03, 1.05]))
    html_plot(plot, coverage_path, "Executed synthetic traces; independent fact labels. No generated-answer quality measurement.")


def document_heatmap(results, case, target):
    fig, axes = plt.subplots(1, len(results), figsize=(16, 6), sharey=True)
    doc_ids = sorted({doc_id for _, result in results for doc_id in result["evidence_ids"]})
    for ax, (name, result) in zip(axes, results):
        events = [e for e in result["trace"] if e["action"] in {"retrieve", "follow_reference"}]
        mat = [[int(doc in e["state"]["evidence"]) for e in events] for doc in doc_ids]
        if events and doc_ids:
            ax.imshow(mat, aspect="auto", vmin=0, vmax=1, cmap="Blues")
            ax.set(xticks=range(len(events)), xticklabels=range(1, len(events)+1), yticks=range(len(doc_ids)), yticklabels=doc_ids)
        ax.set_title(name, color=COLORS.get(name, "black"))
        ax.set_xlabel("Tool call")
    fig.suptitle("Document-by-step accumulation — actual tool observations")
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)


def trajectory_3d(case, backend, result, target, seed):
    svd = TruncatedSVD(n_components=3, random_state=seed)
    xyz = svd.fit_transform(backend.matrix)
    events = [event for event in result["trace"] if event["action"] in {"retrieve", "follow_reference"}]
    queries = [case["question"]] + [e["query"] for e in events]
    query_xyz = svd.transform(backend.vectorizer.transform(queries))
    original_scores = backend.scores(case["question"])
    relevant = [fact_metrics([doc.id], case["facts"])["evidence_precision"] == 1 for doc in backend.documents]
    def traces(step):
        acquired = {doc for event in events[:step] for doc in event["retrieved_ids"]}
        scores = backend.scores(queries[step])
        points = go.Scatter3d(x=xyz[:, 0].tolist(), y=xyz[:, 1].tolist(), z=xyz[:, 2].tolist(), mode="markers+text",
              text=[d.id for d in backend.documents], name="Documents",
              marker=dict(size=[11 if d.id in acquired else 6 for d in backend.documents],
                          color=[COLORS["supported"] if r else COLORS["irrelevant"] for r in relevant],
                          symbol=["diamond" if d.id in acquired else "circle" for d in backend.documents]),
              customdata=[[d.id, d.topic, "relevant" if r else "irrelevant", float(score), float(orig)]
                          for d, r, score, orig in zip(backend.documents, relevant, scores, original_scores)],
              hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<br>current original-space cosine=%{customdata[3]:.3f}<br>initial cosine=%{customdata[4]:.3f}<extra></extra>")
        query = go.Scatter3d(x=query_xyz[:step+1, 0].tolist(), y=query_xyz[:step+1, 1].tolist(), z=query_xyz[:step+1, 2].tolist(),
                            mode="lines+markers", name="Actual query/tool path", line=dict(color=COLORS["Adaptive"], width=5),
                            text=queries[:step+1], hovertemplate="%{text}<extra></extra>")
        lines = []
        for i, doc in enumerate(backend.documents):
            for ref in doc.references:
                j = next(j for j, d in enumerate(backend.documents) if d.id == ref)
                lines.extend([xyz[i], xyz[j], [None, None, None]])
        edges = np.array(lines, dtype=object)
        links = go.Scatter3d(x=edges[:, 0].tolist(), y=edges[:, 1].tolist(), z=edges[:, 2].tolist(), mode="lines",
                            name="Document references", line=dict(color="#d97706", width=2), hoverinfo="skip")
        return [points, query, links]
    # Discrete restyle avoids the animation-promise rejection observed with 3D frames.
    steps = []
    for step in range(len(events)+1):
        data = [trace.to_plotly_json() for trace in traces(step)]
        update = {key: [trace.get(key) for trace in data]
                  for key in ("x", "y", "z", "marker", "customdata", "text")}
        steps.append(dict(label=str(step), method="restyle", args=[update, [0, 1, 2]]))
    fig = go.Figure(data=traces(0))
    fig.update_layout(title="Retrieval trajectory in a 3D TF-IDF projection",
        scene=dict(xaxis_title="SVD 1", yaxis_title="SVD 2", zaxis_title="SVD 3"),
        sliders=[dict(currentvalue=dict(prefix="Tool observations: "), steps=steps)])
    html_plot(fig, target, "Full-space cosine in hover; SVD distorts geometry. Reference tools use IDs, not those cosine scores.")
    return {"svd_explained_variance_sum": float(svd.explained_variance_ratio_.sum()), "queries": queries}


def empirical_plots(frame, output):
    clean = frame[(frame.noise == False) & (frame.conflicts_enabled == False) & (frame.reliability == 1)]
    selected = clean[(clean.top_k == 1) & (clean.max_calls == 4)]
    grouped = selected.groupby(["category", "architecture"])["task_success"].mean().unstack().reindex(columns=ARCHITECTURES)
    grouped = grouped.rename(index={"conflict": "conflict probe\n(source off)"})
    fig, ax = plt.subplots(figsize=(13, 5))
    grouped.plot.bar(ax=ax, color=[COLORS[a] for a in ARCHITECTURES], rot=0)
    ax.set(ylim=(0, 1.13), ylabel="Task success fraction", title="Baseline corpus: noise/conflicts off — k=1, call cap=4, document cap=4")
    ax.legend(ncol=4, fontsize=9)
    fig.text(.05, .01, "12 authored questions; success includes required abstention. One timing observation per cell, not a production benchmark.", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(output/"experimental_comparison.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    for architecture in ARCHITECTURES:
        means = clean[(clean.architecture == architecture) & (clean.top_k == 1)].groupby("max_calls")["fact_coverage"].mean()
        ax.plot(means.index, means.values, "o-", label=architecture, color=COLORS[architecture])
    ax.set(xlabel="Maximum retrieval calls (all share a 4-document cap)", ylabel="Mean required-fact coverage",
           ylim=(-.03, 1.03), title="Budget vs coverage — greetings excluded as n/a; unsupported facts retained")
    ax.legend(); fig.tight_layout(); fig.savefig(output/"budget_vs_coverage.png", dpi=170); plt.close(fig)


def reliability_plots(failures, output, no_gif=False):
    fig, ax = plt.subplots(figsize=(10, 5))
    n = np.arange(1, 31)
    for probability in (.8, .9, .95, .99):
        ax.plot(n, probability**n, label=f"p={probability}")
    ax.set(xlabel="Required critical decisions n", ylabel="Probability every decision succeeds",
           title="Theoretical independent-decision model: pⁿ", ylim=(0, 1)); ax.legend()
    fig.text(.05, .01, "Assumes independent equally reliable decisions and no recovery; not a predictor of LLM reliability.", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(output/"error_propagation.png", dpi=170); plt.close(fig)
    p = np.linspace(.7, 1, 35)
    surface = go.Figure(go.Surface(x=n, y=p, z=p[:, None]**n[None, :], colorscale="Viridis"))
    surface.update_layout(title="Independent-decision success probability", scene=dict(xaxis_title="Required decisions n", yaxis_title="Per-decision p", zaxis_title="pⁿ"))
    html_plot(surface, output/"controller_reliability_3d.html", "Mathematical model, not observed LLM behavior; every decision must succeed and no recovery is allowed.")
    if not no_gif:
        fig, ax = plt.subplots(figsize=(11, 6))
        reps = int(failures.replicate.max())+1
        counts = sorted(set([1, 2, 5, 10, reps//2, reps]))
        def draw(index):
            ax.clear()
            count = counts[index]
            sub = failures[failures.replicate < count]
            for recovery in (False, True):
                values = sub[sub.recovery == recovery].groupby("reliability").task_success.mean()
                ax.plot(values.index, values, "o-", label=f"Recovery={recovery}")
            ax.set(xlim=(.78, 1.02), ylim=(-.05, 1.05), xlabel="Injected per-decision reliability",
                   ylabel="Observed synthetic task success", title=f"Seeded faulty-controller runs — {count} replicates / cell")
            ax.legend(); ax.text(.8, .08, "Actual executed actions; five error types.\nDifferent trajectories and recovery violate pⁿ assumptions.", fontsize=10)
        gif(fig, draw, len(counts), output/"controller_failure_simulation.gif", fps=.8)


def failure_traces():
    normal = Backend(corpus())
    conflict = Backend(corpus(conflicts=True))
    hop = next(case for case in CASES if case["id"] == "multihop")
    disputed = next(case for case in CASES if case["id"] == "conflict")
    unsupported = next(case for case in CASES if case["id"] == "unsupported")
    settings = [
        ("Sufficient evidence", hop, normal, Config()),
        ("Premature stop (unsafe injected fault)", hop, normal, Config(reliability=0, error_mode="premature", recovery=False)),
        ("Repeated query", hop, normal, Config(reliability=0, error_mode="repeat")),
        ("Detected conflicting facts", disputed, conflict, Config(top_k=4)),
        ("Call budget exhausted", hop, normal, Config(max_calls=1)),
        ("Appropriate abstention", unsupported, normal, Config()),
        ("Topic-only mistake ignores conflicting facts", disputed, conflict,
         Config(top_k=4, reliability=0, error_mode="topic_only", recovery=False)),
    ]
    return [(name, run(case["question"], backend, config)) for name, case, backend, config in settings]


def failure_animation(results, path):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    sequence = [(label, result, i) for label, result in results for i in range(len(result["trace"]))
                if result["trace"][i]["action"] not in {"receive", "initialize", "assemble"}]
    def draw(index):
        label, result, step = sequence[index]
        execution_panel(ax, result, step, label)
        event = result["trace"][step]
        ax.text(0, -5.15, f"Conflicts: {event['state']['conflicts']} | injected fault: {event['error'] or '-'}", color=COLORS["missing"], fontsize=9)
    fig.text(.05, .025, "Actual simulated failures. High lexical similarity/topic presence cannot settle applicability or factual correctness.")
    gif(fig, draw, len(sequence), path)


def latency_gif(traces, path):
    samples = [r for r in traces if r["case_id"] in {"greeting", "multihop"}
               and r["config"]["top_k"] == 1 and r["config"]["reliability"] == 1][:24]
    fig, ax = plt.subplots(figsize=(12, 5))
    def draw(index):
        ax.clear()
        result = samples[index]
        left = 0
        for event in result["trace"]:
            duration = event["modeled_ms"]
            if duration:
                ax.barh([event["action"]], [duration], left=left,
                        color=COLORS["tool"] if event["action"] in {"retrieve", "follow_reference"} else COLORS[result["config"]["architecture"]])
                left += duration
        ax.set(xlim=(0, 7000), xlabel="Modeled sequential time (ms)",
               title=f"{result['config']['architecture']} · {result['case_id']} · cap={result['config']['max_calls']}")
        ax.text(.01, -.24, f"Actual Python: {result['local_ms']:.3f} ms (single observation) | modeled: {left:.0f} ms", transform=ax.transAxes)
    fig.subplots_adjust(bottom=.25)
    gif(fig, draw, len(samples), path, fps=1)


def model_html(kind, output, records):
    """Generated pages share supplier Plotly JS inline and task-specific controls."""
    from plotly.offline import get_plotlyjs
    template = (Path(__file__).with_name("lab_controls.html")).read_text(encoding="utf-8")
    javascript = (Path(__file__).with_name("lab_controls.js")).read_text(encoding="utf-8")
    payload = json.dumps(records, allow_nan=False).replace("</", "<\\/")
    content = template.replace("__PLOTLY__", get_plotlyjs()).replace("__MODE__", kind)
    content = content.replace("__DATA__", payload).replace("__CONTROLS__", javascript)
    (output/f"{kind}.html").write_text(content, encoding="utf-8")
