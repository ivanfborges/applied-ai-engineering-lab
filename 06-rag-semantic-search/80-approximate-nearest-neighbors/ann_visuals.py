"""English algorithm animations and self-contained Plotly explorers for Day 80."""

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

import ann_visual_core as core
from from_scratch import exact_search, recall_at_k, squared_l2


QUERY, GRAY, BLUE, GREEN, ORANGE, PURPLE = "#D62728", "#A8AFB8", "#0072B2", "#009E73", "#E69F00", "#8A5AA5"
CLUSTERS = [BLUE, ORANGE, GREEN, PURPLE, "#56B4E9", "#CC79A7", "#999933", "#4477AA"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white"})


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, default=json_default, indent=2, allow_nan=False), encoding="utf-8")


def png(folder, name, fig):
    fig.savefig(Path(folder) / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gif(folder, name, draw, frames, fps=4, panels=1, projection=None):
    fig, axes = plt.subplots(1, panels, figsize=(10.8, 5.8), squeeze=False,
                             subplot_kw={"projection": projection} if projection else {})
    axes = axes[0]
    fig.subplots_adjust(top=.78, bottom=.16, wspace=.32)

    def update(frame):
        for ax in axes:
            ax.clear()
        fig.suptitle("")
        draw(fig, axes, frame)
        return []

    animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    animation.save(Path(folder) / name, writer=PillowWriter(fps=fps), dpi=95)
    plt.close(fig)


def points(ax, vectors, query=None, visited=(), ids=(), missed=(), labels=None, truth=None):
    colors = [CLUSTERS[int(c) % len(CLUSTERS)] for c in labels] if labels is not None else GRAY
    ax.scatter(*vectors[:, :2].T, c=colors, s=23, alpha=.7, label="Indexed vectors")
    correct = sorted(set(ids) & set(truth)) if truth is not None else ids
    for selected, color, marker, label in ((visited, BLUE, "o", "Examined"), (correct, GREEN, "o", "Recovered exact neighbor"),
                                           (missed, ORANGE, "s", "Missed exact neighbor")):
        selected = np.asarray(selected, dtype=int)
        if selected.size:
            ax.scatter(*vectors[selected, :2].T, s=72, facecolors="none", edgecolors=color,
                       marker=marker, linewidths=1.8, label=label)
    if query is not None:
        ax.scatter(*query[:2], s=125, marker="*", color=QUERY, edgecolors="white", label="Query", zorder=9)
    ax.set(xlabel="Vector coordinate x", ylabel="Vector coordinate y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=7)


def scatter3(vectors, name, color=GRAY, size=4, ids=None):
    vectors = np.asarray(vectors)
    return go.Scatter3d(x=vectors[:, 0], y=vectors[:, 1], z=vectors[:, 2], mode="markers", name=name,
                        marker=dict(color=color, size=size), text=list(range(len(vectors))) if ids is None else ids,
                        hovertemplate="ID %{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra>%{fullData.name}</extra>")


def layout(fig, title, is3d=False):
    fig.update_layout(title=dict(text=title, font_size=20), template="plotly_white", height=700,
                      margin=dict(l=70, r=35, t=140, b=100), font=dict(family="Arial", size=13),
                      legend=dict(orientation="h", y=-.13), uirevision="keep-camera")
    if is3d:
        fig.update_layout(scene=dict(xaxis_title="Vector x", yaxis_title="Vector y", zaxis_title="Vector z",
                                     aspectmode="data"))
    return fig


def state_html(folder, name, states, title, description, is3d=False, slider_label="Recorded state"):
    """Native Plotly slider/dropdown selects fully computed numerical states."""
    fig = go.Figure()
    offsets, counts = [], []
    for i, (label, traces, subtitle) in enumerate(states):
        offsets.append(len(fig.data))
        counts.append(len(traces))
        for trace in traces:
            trace.visible = i == 0
            fig.add_trace(trace)
    steps = []
    if name.startswith("10_"):
        x_label, y_label = states[0][0], "Exact-neighbor recall"
    elif name.startswith("09_"):
        x_label, y_label = "Ambient dimension", states[0][0]
    elif name.startswith("11_"):
        x_label, y_label = "Pipeline stage", "Authored document ID"
    else:
        x_label, y_label = "Vector coordinate x", "Vector coordinate y"
    for i, (label, _, subtitle) in enumerate(states):
        visible = [offsets[i] <= j < offsets[i] + counts[i] for j in range(len(fig.data))]
        change = {"title": dict(text=f"{title}<br><sup>{subtitle}</sup>"),
                  "sliders[0].active": i, "updatemenus[0].active": i}
        if name.startswith("10_"):
            change["xaxis.title.text"] = str(label)
        elif name.startswith("09_"):
            change["yaxis.title.text"] = str(label)
        steps.append(dict(method="update", label=str(label), args=[dict(visible=visible), change]))
    layout(fig, title + "<br><sup>" + states[0][2] + "</sup>", is3d)
    if is3d and name.startswith(("03_", "04_")):
        fig.update_layout(scene_zaxis_title="Graph layer (not embedding z)")
    elif not is3d:
        fig.update_xaxes(title_text=x_label)
        fig.update_yaxes(title_text=y_label)
        if name.startswith("11_"):
            fig.update_xaxes(tickvals=[0, 1, 2, 3], ticktext=["Retrieved", "Eligible", "Reranked", "Final selection"])
    fig.update_layout(sliders=[dict(active=0, currentvalue=dict(prefix=slider_label + ": "), steps=steps,
                                    y=-.02, pad=dict(t=20))],
                      updatemenus=[dict(type="dropdown", x=0, y=1.16, buttons=steps, active=0)])
    plot = fig.to_html(full_html=False, include_plotlyjs=True, include_mathjax=False,
                       config=dict(displaylogo=False, responsive=True), div_id="plot")
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) + '</title><style>body{font:16px Arial;max-width:1440px;margin:24px auto;padding:18px;color:#172b4d}p{line-height:1.5}#plot{min-height:700px}</style><body><h1>' + html.escape(title) + '</h1><p>' + html.escape(description) + '</p>' + plot + '<p>Offline · synthetic or explicitly measured data · author interpretation review required.</p><script>document.body.dataset.ready="true";</script></body></html>'
    (Path(folder) / name).write_text(document, encoding="utf-8")


def controlled_html(folder, name, mode, payload):
    script = Path(__file__).with_name("ann_controls.js").read_text(encoding="utf-8")
    title = "Embedding geometry and metrics" if mode == "geometry" else "Theoretical vector storage calculator"
    data = json.dumps(payload, default=json_default, allow_nan=False).replace("</", "<\\/")
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + title + '</title><style>body{font:16px Arial;max-width:1400px;margin:24px auto;padding:18px;color:#172b4d}#controls{display:flex;gap:18px;flex-wrap:wrap}label{display:grid;gap:7px}input,select{font:inherit;max-width:140px;padding:6px}#status{display:block;padding:18px;white-space:pre-wrap;background:#eef3fa;margin-top:18px}#plot{min-height:650px}</style><script>' + get_plotlyjs() + '</script><body><h1>' + title + '</h1><p>Local numerical calculations. Synthetic coordinates or theoretical storage estimates; no service or process-memory measurement.</p><div id="controls"></div><output id="status" role="status"></output><div id="plot"></div><script>const MODE=' + json.dumps(mode) + ';const DATA=' + data + ';' + script + '</script></body></html>'
    (Path(folder) / name).write_text(document, encoding="utf-8")


def geometry(folder, seed=42, quick=False, fps=4):
    vectors = core.mixture(100, 3, seed)
    query = np.array([2.5, .8, 1.0])
    controlled_html(folder, "01_embedding_geometry_3d.html", "geometry", dict(vectors=vectors, query=query))
    normalized = core.unit(vectors)
    ranks = [core.ranking(vectors, query, metric, True)[0] for metric in ("l2", "cosine", "inner")]
    if not all(np.array_equal(ranks[0], ids) for ids in ranks[1:]):
        raise RuntimeError("normalized rankings disagree; inspect ties")
    save_json(Path(folder) / "01_metric_validation.json", dict(normalized_rankings=ranks,
              equivalence=True, hypothesis="Unit normalization aligns exact metric rankings.", seed=seed,
              review_status="author review required"))
    chosen = vectors[:7]
    frames = 14 if quick else 28

    def draw(fig, axes, frame):
        ax = axes[0]
        progress = frame / (frames - 1)
        moved = chosen * (1 - progress) + core.unit(chosen) * progress
        azimuth, elevation = np.meshgrid(np.linspace(0, 2 * np.pi, 22), np.linspace(0, np.pi, 12))
        ax.plot_wireframe(np.cos(azimuth) * np.sin(elevation), np.sin(azimuth) * np.sin(elevation),
                          np.cos(elevation), color=PURPLE, alpha=.18, linewidth=.5)
        for i, vector in enumerate(moved):
            ax.quiver(0, 0, 0, *vector, color=CLUSTERS[i % 8], arrow_length_ratio=.1)
            ax.text(*vector, f" {i}", fontsize=8)
        ax.text2D(1.02, .85, "Vector norms\n" + "\n".join(f"ID {i}: {np.linalg.norm(v):.3f}" for i, v in enumerate(moved)),
                  transform=ax.transAxes, fontsize=10, va="top")
        limit = max(1.5, np.max(np.abs(chosen))) + .5
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((1, 1, 1))
        fig.suptitle("01 · Normalize genuine 3D vectors onto the unit sphere\nRadial interpolation; final norms = 1", fontsize=14)
    gif(folder, "01_vector_normalization.gif", draw, frames, fps, projection="3d")


def exact(folder, seed=42, quick=False, fps=4):
    model, query = core.boundary_case(seed)
    vectors = model["vectors"]
    approximate = core.probe(model, query, 1)
    exact_states = core.exact_trace(vectors, query, batch=12 if quick else 6)
    approximate_states = core.exact_trace(vectors, query, candidate_ids=approximate["candidates"], batch=6)
    truth = exact_search(vectors, [query], 5)[1][0]
    frames = max(len(exact_states), len(approximate_states))

    def draw(fig, axes, frame):
        fig.suptitle("02 · Exact scan versus IVF candidate scan\nActual vector/centroid evaluations; these counters are not latency", fontsize=14)
        for i, (states, name) in enumerate(((exact_states, "Exact"), (approximate_states, "IVF: one selected list"))):
            state = states[min(frame, len(states) - 1)]
            missed = sorted(set(truth) - set(state["ids"]))
            points(axes[i], vectors, query, state["visited"], state["ids"], missed, truth=truth)
            overlap = len(set(truth) & set(state["ids"])) / 5
            axes[i].set_title(f"{name}\nVector scores: {state['evaluations']}/{len(vectors)}; centroids: {6 if i else 0}\nCurrent Recall@5: {overlap:.2f}", fontsize=10)
    gif(folder, "02_exact_vs_ann.gif", draw, frames, fps, panels=2)
    save_json(Path(folder) / "02_search_counts.json", dict(exact_vector_evaluations=len(vectors),
              approximate=approximate, query=query, hypothesis="Partition routing saves scores but can miss neighbors.",
              review_status="author review required"))


def graph_traces(graph, query=None, state=None, path=None):
    vectors, layers = graph["vectors"], graph["layers"]
    traces = []
    for level, layer in enumerate(layers):
        for a, b in layer.edges:
            traces.append(go.Scatter3d(x=vectors[[a, b], 0], y=vectors[[a, b], 1], z=[level, level],
                                       mode="lines", line=dict(color="#bbc2cb", width=2), showlegend=False, hoverinfo="skip"))
        ids = sorted(layer.nodes)
        xyz = np.column_stack([vectors[ids], np.full(len(ids), level)])
        colors = [GREEN if state and i in state["ids"] and i in state.get("truth", []) else BLUE if state and i in state["visited"] else PURPLE for i in ids]
        traces.append(scatter3(xyz, f"Layer {level}", colors, 5, ids))
    for i, level in enumerate(graph["levels"]):
        if level:
            traces.append(go.Scatter3d(x=[vectors[i, 0]] * 2, y=[vectors[i, 1]] * 2, z=[0, level],
                                       mode="lines", line=dict(color=PURPLE, width=2, dash="dot"), showlegend=False))
    if query is not None:
        layer = state["layer"] if state else 0
        traces.append(scatter3(np.array([[*query, layer]]), "Query projected on active layer", QUERY, 9))
    if path:
        xyz = np.array([[*vectors[s["current"]], s["layer"]] for s in path])
        traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers",
                                   name="Recorded traversal/descent", line=dict(color=QUERY, width=6)))
    return traces


def hnsw(folder, seed=42, quick=False, fps=4):
    graph, query = core.graph_case(seed, 36 if quick else 48)
    vectors = graph["vectors"]
    events = graph["events"]
    frame_ids = np.unique(np.linspace(0, len(events) - 1, 18 if quick else len(events), dtype=int))

    def draw_build(fig, axes, frame):
        ax, event = axes[0], events[int(frame_ids[frame])]
        node = event["node"]
        for a, b in graph["layers"][0].edges:
            if max(a, b) <= node:
                ax.plot(*vectors[[a, b]].T, color="#ccd1d8", lw=1, zorder=0)
        older = sorted({i for _, i in event["candidates"]})
        points(ax, vectors[:node + 1], visited=older)
        for layer, other in event["selected"]:
            ax.plot(*vectors[[node, other]].T, color=PURPLE, lw=2, alpha=.6)
        ax.scatter(*vectors[node], s=140, marker="*", color=QUERY, zorder=10)
        fig.suptitle(f"03 · Educational hierarchical graph insertion {node + 1}/{len(vectors)}\nSampled maximum level={event['level']}; nearest-older connections per layer; no pruning", fontsize=13)
        ax.text(.02, .02, f"Construction candidates: {len(event['candidates'])}\nSelected layer edges: {len(event['selected'])}\nBrute-force insertion candidate scoring; no HNSW diversity heuristic", transform=ax.transAxes, fontsize=8, bbox=dict(facecolor="white", alpha=.9))
    gif(folder, "03_hnsw_graph_construction.gif", draw_build, len(frame_ids), fps)
    state_html(folder, "03_hnsw_hierarchy_3d.html", [("Hierarchy", graph_traces(graph), "x/y = true 2D coordinates; z = graph level, not an embedding dimension")],
               "03 · HNSW-inspired hierarchy", "Educational insertion: nearest older nodes per layer, undirected edges, no pruning or production HNSW heuristic.", True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    levels = np.arange(len(graph["layers"]))
    observed = [len(layer.nodes) for layer in graph["layers"]]
    ax.bar(levels - .16, observed, width=.32, color=PURPLE, label="Observed seeded sample")
    ax.bar(levels + .16, len(vectors) / graph["M"]**levels, width=.32, color=GRAY, label="Expected N / M^level")
    ax.set(xlabel="Graph layer", ylabel="Node population", title="03 · Sampled hierarchy versus expectation")
    ax.legend()
    fig.tight_layout()
    png(folder, "03_hnsw_layer_distribution.png", fig)
    breadths = sorted({3, 6, 12, len(vectors)})
    searches = [core.graph_search(graph, query, 3, ef) for ef in breadths]
    narrow = searches[0]

    def draw_search(fig, axes, frame):
        state = narrow["states"][frame]
        ax, queue_ax = axes
        for a, b in graph["layers"][state["layer"]].edges:
            ax.plot(*vectors[[a, b]].T, color="#ccd1d8", lw=.8)
        points(ax, vectors, query, state["visited"], state["ids"], sorted(set(narrow["truth"]) - set(state["ids"])), truth=narrow["truth"])
        ax.scatter(*vectors[state["current"]], marker="D", s=70, color=PURPLE, label="Current node")
        shown = state["queue"][:8]
        queue_ax.barh([f"ID {i}" for i in shown], [np.linalg.norm(vectors[i] - query) for i in shown], color=BLUE)
        queue_ax.set(title="Actual priority queue (first 8)", xlabel="Query distance")
        queue_ax.invert_yaxis()
        fig.suptitle(f"04 · {state['phase']} · layer {state['layer']} · ef={state['ef']}\nUnique vector scores={state['calculations']}; base expanded={len(state['expanded'])}", fontsize=13)
    gif(folder, "04_hnsw_query_navigation.gif", draw_search, len(narrow["states"]), fps, panels=2)

    def draw_breadth(fig, axes, frame):
        run = searches[frame]
        final = run["states"][-1]
        points(axes[0], vectors, query, final["visited"], run["ids"], sorted(set(run["truth"]) - set(run["ids"])), truth=run["truth"])
        axes[1].bar([str(r["ef"]) for r in searches], [r["recall"] for r in searches], color=[GREEN if i == frame else GRAY for i in range(len(searches))])
        axes[1].set(xlabel="Retained-candidate breadth ef", ylabel="Recall@3", ylim=(0, 1.1))
        fig.suptitle(f"04 · Search breadth ef={run['ef']} · Recall@3={run['recall']:.2f}\nUnique scored nodes={run['calculations']}/{len(vectors)} · educational graph only", fontsize=14)
    gif(folder, "04_hnsw_search_breadth.gif", draw_breadth, len(searches), max(1, fps // 2), panels=2)
    selected_steps = np.unique(np.linspace(0, len(narrow["states"]) - 1, min(12, len(narrow["states"])), dtype=int))
    state_html(folder, "04_hnsw_query_path_3d.html", [(str(i), graph_traces(graph, query, {**narrow["states"][i], "truth": narrow["truth"]}, narrow["states"][:i + 1]),
               f"layer={narrow['states'][i]['layer']}; scored={narrow['states'][i]['calculations']}; {narrow['states'][i]['phase']}; z=graph level") for i in selected_steps],
               "04 · Actual educational graph traversal", "Computed greedy descent and best-first base traversal. This is not an internal FAISS trace.", True)
    save_json(Path(folder) / "04_graph_traces.json", dict(levels=graph["levels"], insertion=events, searches=searches,
              hypothesis="Narrow search can miss exact neighbors; broad search covers this connected educational graph.",
              review_status="author review required"))


def ivf(folder, seed=42, quick=False, fps=4):
    model, query = core.boundary_case(seed)
    vectors = model["vectors"]
    grid_x, grid_y = np.meshgrid(np.linspace(vectors[:, 0].min() - 1, vectors[:, 0].max() + 1, 85),
                                np.linspace(vectors[:, 1].min() - 1, vectors[:, 1].max() + 1, 85))
    grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    states = model["states"]

    def draw_train(fig, axes, frame):
        state = states[frame]
        regions = np.argmin(squared_l2(grid, state["centers"]), axis=1).reshape(grid_x.shape)
        axes[0].contourf(grid_x, grid_y, regions, levels=np.arange(7) - .5,
                         cmap=ListedColormap(CLUSTERS[:6]), alpha=.12)
        points(axes[0], vectors, labels=state["labels"])
        axes[0].scatter(*state["centers"].T, marker="X", color=PURPLE, s=150)
        sizes = np.bincount(state["labels"], minlength=6)
        axes[1].bar(range(6), sizes, color=PURPLE)
        axes[1].set(xlabel="Inverted list", ylabel="Assigned vectors", ylim=(0, len(vectors)))
        fig.suptitle(f"05 · Lloyd centroid training · iteration {state['iteration']} · {state['phase']}\nRegions use nearest current centroid; assignment colors update in assignment states", fontsize=13)
    gif(folder, "05_ivf_centroid_training.gif", draw_train, len(states), fps, panels=2)
    vectors3 = core.mixture(160, 3, seed)
    query3 = vectors3.mean(axis=0)
    partition_states = []
    sizes_by_count = []
    for nlist in (2, 4, 8):
        trained = core.lloyd_trace(vectors3, nlist, seed)
        result = core.probe(trained, query3, 1)
        colors = [CLUSTERS[c % 8] for c in trained["labels"]]
        traces = [scatter3(vectors3, "List memberships", colors), scatter3(trained["centers"], "Coarse centroids", PURPLE, 8),
                  scatter3(query3[None], "Query", QUERY, 10), scatter3(vectors3[result["candidates"]], "Candidate list", BLUE, 6, result["candidates"]),
                  scatter3(vectors3[result["ids"]], "Approximate top-5", BLUE, 8, result["ids"]),
                  scatter3(vectors3[np.intersect1d(result["truth"], result["ids"])], "Recovered exact neighbors", GREEN, 10),
                  scatter3(vectors3[np.setdiff1d(result["truth"], result["ids"])], "Missed exact neighbors", ORANGE, 8)]
        partition_states.append((str(nlist), traces, f"centroid scores={nlist}; candidate scores={len(result['candidates'])}; recall={result['recall']:.2f}"))
        sizes_by_count.append(np.bincount(trained["labels"], minlength=nlist))
    state_html(folder, "05_ivf_partitioning_3d.html", partition_states, "05 · Genuine 3D IVF partitions",
               "Change nlist; centroids and lists are independently trained for each value. Three axes are actual vector coordinates.", True, "nlist")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, nlist, sizes in zip(axes, (2, 4, 8), sizes_by_count):
        ax.bar(range(nlist), sizes, color=PURPLE)
        ax.set(title=f"nlist={nlist}; routing scores={nlist}", xlabel="List ID", ylabel="Vectors per list")
    fig.tight_layout()
    png(folder, "05_ivf_partition_sizes.png", fig)
    probes = [core.probe(model, query, nprobe=p) for p in range(1, 7)]

    def draw_probe(fig, axes, frame):
        result = probes[frame]
        missed = sorted(set(result["truth"]) - set(result["ids"]))
        points(axes[0], vectors, query, result["candidates"], result["ids"], missed, truth=result["truth"])
        axes[0].scatter(*model["centers"].T, color=PURPLE, marker="x", s=80)
        axes[0].scatter(*model["centers"][result["partitions"]].T, color=PURPLE, marker="X", s=180)
        fig.suptitle(f"06 · Boundary query · nprobe={frame + 1}/6 · Recall@5={result['recall']:.2f}\nCandidate scores={len(result['candidates'])}/{len(vectors)} ({len(result['candidates']) / len(vectors):.1%}); centroid scores=6", fontsize=14)
    gif(folder, "06_ivf_nprobe_animation.gif", draw_probe, len(probes), max(1, fps // 2))
    html_states = []
    for p, result in enumerate(probes, 1):
        colors = [GREEN if i in result["ids"] and i in result["truth"] else ORANGE if i in result["truth"] else BLUE if i in result["candidates"] else GRAY for i in range(len(vectors))]
        traces = [go.Scatter(x=vectors[:, 0], y=vectors[:, 1], mode="markers", marker=dict(color=colors, size=9),
                            text=[f"ID {i}; list {model['labels'][i]}" for i in range(len(vectors))], name="Candidates and neighbors"),
                  go.Scatter(x=model["centers"][:, 0], y=model["centers"][:, 1], mode="markers", marker=dict(color=PURPLE, size=14, symbol="x"), name="Centroids"),
                  go.Scatter(x=[query[0]], y=[query[1]], mode="markers", marker=dict(color=QUERY, size=17, symbol="star"), name="Query")]
        html_states.append((str(p), traces, f"recall={result['recall']:.2f}; scored={len(result['candidates'])}/120; 6 centroid scores"))
    state_html(folder, "06_ivf_nprobe_interactive.html", html_states, "06 · IVF boundary failure and recovery",
               "Green=retrieved; orange=missed exact; blue=candidates; purple=centroids. Slider selects actual computed candidate sets.", slider_label="nprobe")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, 7), [len(r["candidates"]) for r in probes], "o-", color=BLUE, label="Actual selected-list sizes")
    ax.plot(range(1, 7), len(vectors) * np.arange(1, 7) / 6, "--", color=ORANGE, label="Balanced approximation N × nprobe/nlist")
    ax.set(xlabel="nprobe", ylabel="Candidate vector scores", title="06 · List imbalance changes actual work")
    ax.legend()
    fig.tight_layout()
    png(folder, "06_ivf_candidate_workload.png", fig)
    save_json(Path(folder) / "06_ivf_probe_records.json", dict(query=query, probes=probes,
              hypothesis="Full-list exact scoring recovers omitted boundary neighbors.", review_status="author review required"))


def pq(folder, seed=42, quick=False, fps=4):
    vectors = core.mixture(320 if quick else 640, 16, seed)
    query = core.mixture(1, 16, seed + 1)[0]
    books = core.fit_pq(vectors, 4, 3, seed)
    codes = core.encode_pq(vectors, books)
    reconstructed = core.decode_pq(codes, books)
    approximate, lookup, contributions = core.adc(query, codes, books)
    exact_distances = squared_l2([query], vectors)[0]
    exact_ids, approximate_ids = np.argsort(exact_distances)[:10], np.argsort(approximate)[:10]
    overlap = len(set(exact_ids) & set(approximate_ids)) / 10
    frames = 12 if quick else 24
    phases = ["Original vector", "Split into four 4D subvectors", "Nearest learned codeword per subspace",
              "Store integer code IDs", "Concatenate selected codewords", "Measure reconstruction error"]

    def draw_compression(fig, axes, frame):
        phase = min(5, frame * 6 // frames)
        ax = axes[0]
        ax.bar(np.arange(16) - .18, vectors[0], .36, color=BLUE, label="Original 16D vector")
        if phase >= 4:
            ax.bar(np.arange(16) + .18, reconstructed[0], .36, color=ORANGE, label="Reconstructed")
        for j in range(4):
            ax.axvspan(j * 4 - .5, (j + 1) * 4 - .5, color=CLUSTERS[j], alpha=.09 if phase else 0)
            if phase >= 2:
                ax.text(j * 4 + 1, vectors[0].max() + .8, f"subspace {j}\ncode {codes[0, j]}", ha="center", fontsize=9)
        ax.set(xlabel="Original vector coordinate", ylabel="Coordinate value", ylim=(min(vectors[0].min(), reconstructed[0].min()) - 1, vectors[0].max() + 3))
        ax.legend(fontsize=8)
        fig.suptitle(f"07 · Product quantization · {phases[phase]}\nSelected vector L2 reconstruction error={np.linalg.norm(vectors[0] - reconstructed[0]):.4f}", fontsize=14)
    gif(folder, "07_product_quantization.gif", draw_compression, frames, fps)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    shared = max(abs(vectors[:30]).max(), abs(reconstructed[:30]).max())
    for ax, data, title in zip(axes, (vectors[:30], reconstructed[:30], np.abs(vectors[:30] - reconstructed[:30])),
                               ("Original", "PQ reconstruction", "Absolute coordinate error")):
        error = title.startswith("Absolute")
        im = ax.imshow(data, aspect="auto", cmap="magma" if error else "coolwarm", vmin=0 if error else -shared,
                       vmax=None if error else shared)
        ax.set(title=title, xlabel="Vector coordinate", ylabel="Corpus row (first 30)")
        fig.colorbar(im, ax=ax, shrink=.75)
    fig.tight_layout()
    png(folder, "07_pq_reconstruction_heatmap.png", fig)

    def draw_lookup(fig, axes, frame):
        used = frame + 1
        im = axes[0].imshow(lookup, aspect="auto", cmap="viridis")
        axes[0].set(xlabel="Codeword ID", ylabel="Subspace j", title="Query-to-codeword squared distances")
        axes[0].set_yticks(range(4))
        for j in range(4):
            for c in range(8):
                axes[0].text(c, j, f"{lookup[j, c]:.1f}", ha="center", va="center", color="white", fontsize=7)
        axes[0].scatter(codes[0, :used], np.arange(used), s=220, facecolors="none", edgecolors=ORANGE, linewidths=2)
        partial = contributions[:12, :used].sum(axis=1)
        axes[1].bar(range(12), partial, color=BLUE)
        axes[1].set(xlabel="Corpus row (first 12)", ylabel="Accumulated ADC score", title=f"Sum of {used}/4 table lookups")
        fig.suptitle(f"07 · Asymmetric distance computation: full-precision query, PQ codes\nRow 0: selected IDs {codes[0, :used].tolist()} → sum={partial[0]:.3f}", fontsize=13)
    gif(folder, "07_pq_distance_lookup.gif", draw_lookup, 4, max(1, fps // 2), panels=2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, ids, distances, title in ((axes[0], exact_ids, exact_distances, "Exact original-vector ranking"),
                                       (axes[1], approximate_ids, approximate, "PQ ADC ranking")):
        ax.barh([str(i) for i in ids], distances[ids], color=[GREEN if i in set(exact_ids) & set(approximate_ids) else ORANGE for i in ids])
        ax.invert_yaxis()
        ax.set(xlabel="Squared L2 score", ylabel="Vector ID", title=title)
    fig.suptitle(f"07 · Different scores can change neighbor sets · Recall@10={overlap:.2f}")
    fig.tight_layout()
    png(folder, "07_pq_ranking_comparison.png", fig)
    stats = dict(n=len(vectors), dimension=16, m=4, bits=3, code_storage_actual_bytes=codes.nbytes,
                 original_float32_bytes=vectors.astype(np.float32).nbytes,
                 theoretical_bitpacked_bytes=len(vectors) * int(np.ceil(4 * 3 / 8)),
                 codebook_bytes=books.nbytes, uint8_code_ratio=vectors.astype(np.float32).nbytes / codes.nbytes,
                 theoretical_bitpacked_ratio=64 / np.ceil(12 / 8),
                 mean_squared_reconstruction_error=float(np.mean((vectors - reconstructed)**2)),
                 exact_ids=exact_ids, approximate_ids=approximate_ids, recall_at_10=overlap,
                 hypothesis="Compact subspace codes change reconstructed coordinates and neighbor ranking.",
                 limitations="Actual educational codes use one uint8 per subspace, not bit packing. Codebooks, IDs, metadata and optional originals are separate.",
                 review_status="author review required")
    save_json(Path(folder) / "07_pq_calculations.json", stats)


def scann(folder, seed=42, quick=False, fps=4):
    pipeline = core.scann_pipeline(seed)
    vectors, query = pipeline["vectors"], pipeline["query"]
    sets = [pipeline["candidates"], pipeline["candidates"], pipeline["shortlist"], pipeline["final"], pipeline["final"]]
    stages = ["Partition candidates", "PQ approximate inner products", "Approximate-score shortlist",
              "Exact inner-product reordering", "Final top-k"]

    def draw_pipeline(fig, axes, frame):
        selected = sets[frame]
        ax = axes[0]
        score = pipeline["approximate_scores"] if frame in (1, 2) else pipeline["exact_scores"]
        ax.scatter(np.arange(len(vectors)), score, color=GRAY, s=12, label="All indexed IDs")
        ax.scatter(selected, score[selected], color=BLUE, s=24, label="Current candidates")
        found = sorted(set(selected) & set(pipeline["truth"]))
        missed = sorted(set(pipeline["truth"]) - set(selected))
        ax.scatter(found, score[found], color=GREEN, s=80, marker="o", label="Exact-IP neighbors present")
        ax.scatter(missed, score[missed], color=ORANGE, s=80, marker="s", label="Exact-IP neighbors absent")
        ax.set(xlabel="Corpus vector ID", ylabel="Inner product score")
        ax.legend(fontsize=8)
        fig.suptitle(f"08 · ScaNN-inspired educational pipeline · {stages[frame]}\nCurrent pool={len(selected)}; exact-IP top-5 coverage={len(found)}/5", fontsize=13)
    gif(folder, "08_scann_candidate_pipeline.gif", draw_pipeline, 5, max(1, fps // 2))
    frames = 18 if quick else 36
    calculations = []
    x, q = np.array([1.6, .4, .8]), np.array([1.0, 1.0, .2])
    parallel = x / np.linalg.norm(x)
    orthogonal = np.cross(parallel, [0., 0., 1.])
    orthogonal /= np.linalg.norm(orthogonal)
    for angle in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        error = .6 * (np.cos(angle) * parallel + np.sin(angle) * orthogonal)
        calculations.append(core.error_decomposition(x, q, error))

    def draw_error(fig, axes, frame):
        value = calculations[frame]
        ax = axes[0]
        for name, color in (("x", BLUE), ("query", QUERY), ("reconstructed", GREEN), ("error", ORANGE),
                            ("parallel", PURPLE), ("perpendicular", GRAY)):
            vector = value[name]
            ax.annotate("", vector[:2], (0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
            ax.plot([], [], color=color, label=name)
        ax.set(xlim=(-1, 2.4), ylim=(-1.2, 1.8), xlabel="x (xy projection)", ylabel="y (xy projection)", aspect="equal")
        ax.legend(fontsize=8, loc="upper right")
        axes[1].bar(["Parallel² × 4", "Perpendicular²", "Toy anisotropic loss"],
                    [4 * np.sum(value["parallel"]**2), np.sum(value["perpendicular"]**2), value["loss"]], color=[PURPLE, GRAY, BLUE])
        axes[1].set(ylim=(0, 1.6), ylabel="Squared-error loss")
        axes[1].tick_params(axis="x", labelrotation=15)
        fig.suptitle(f"08 · Fixed error norm {value['norm']:.3f}; direction rotates\nqᵀx={value['exact']:.3f}; qᵀx_hat={value['approximate']:.3f}; difference=qᵀe={value['score_error']:.3f}", fontsize=13)
    gif(folder, "08_anisotropic_quantization.gif", draw_error, frames, fps, panels=2)
    states = []
    for i, value in enumerate(calculations):
        traces = []
        for name, color in (("x", BLUE), ("reconstructed", GREEN), ("query", QUERY), ("error", ORANGE),
                            ("parallel", PURPLE), ("perpendicular", GRAY), ("query_projection", "#CC79A7")):
            end = value[name]
            traces.append(go.Scatter3d(x=[0, end[0]], y=[0, end[1]], z=[0, end[2]], mode="lines+markers", name=name,
                                      line=dict(color=color, width=6)))
        states.append((str(round(i * 360 / frames)), traces,
                       f"||e||={value['norm']:.3f}; exact={value['exact']:.3f}; approx={value['approximate']:.3f}; q·e={value['score_error']:.3f}; toy loss={value['loss']:.3f}"))
    state_html(folder, "08_anisotropic_error_3d.html", states, "08 · Equal reconstruction norm, different score error",
               "Error decomposition is relative to indexed x. Query projection differs. Toy loss uses 4||e_parallel||²+||e_perp||²; it is not the full ScaNN training objective. All arrows are translated to the origin for comparison.", True, "Error angle (degrees)")
    save_json(Path(folder) / "08_scann_calculations.json", dict(pipeline=pipeline, errors=calculations,
              hypothesis="Direction affects inner-product error even at constant reconstruction-error norm.",
              review_status="author review required", limitation="Educational routing/PQ/rescoring; no actual ScaNN library or anisotropic codebook training."))


def dimension(folder, seed=42, quick=False, fps=4):
    records, samples = core.dimensionality(seed, 160 if quick else 320, 300 if quick else 1000)
    table = pd.DataFrame([{k: v for k, v in row.items() if k != "exact_ids"} for row in records])
    table.to_csv(Path(folder) / "09_dimensionality_statistics.csv", index=False)
    save_json(Path(folder) / "09_exact_neighbor_ids.json", records)
    dimensions = sorted(table.dimension.unique())

    def draw_hist(fig, axes, frame):
        d = dimensions[frame]
        for ax, kind in zip(axes, ("Gaussian", "Unit sphere", "Clustered")):
            distances = samples[(d, kind)]
            normalized = distances / distances.mean()
            ax.hist(normalized, bins=np.linspace(0, 3, 35), density=True, color=BLUE, alpha=.75)
            ax.set(xlim=(0, 3), ylim=(0, 12), xlabel="Distance / its mean", ylabel="Density", title=f"{kind}\nCV={distances.std()/distances.mean():.3f}")
        fig.suptitle(f"09 · Dimension {d}: relative concentration, with absolute scale removed\nGaussian / unit sphere / 4-component mixture with at most 4 varying axes per component", fontsize=13)
    gif(folder, "09_distance_concentration.gif", draw_hist, len(dimensions), max(1, fps // 2), panels=3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for kind, color in zip(table.distribution.unique(), (BLUE, GREEN, PURPLE)):
        selected = table[table.distribution == kind]
        axes[0].plot(selected.dimension, selected.distance_cv, "o-", label=kind, color=color)
        axes[1].plot(selected.dimension, selected.relative_contrast, "o-", label=kind, color=color)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Ambient dimension")
        ax.legend(fontsize=8)
    axes[0].set(ylabel="Pair-distance coefficient of variation", title="Relative distance concentration")
    axes[1].set(ylabel="Mean (farthest − nearest) / nearest", title="Query-relative contrast")
    fig.tight_layout()
    png(folder, "09_relative_distance_contrast.png", fig)
    states = []
    for column in ("mean_distance", "distance_cv", "relative_contrast", "nearest", "farthest"):
        traces = [go.Scatter(x=table[table.distribution == kind].dimension,
                            y=table[table.distribution == kind][column], mode="lines+markers", name=kind)
                  for kind in table.distribution.unique()]
        states.append((column, traces, "Sampled independent corpus pairs; independent query extrema; no universal embedding-distribution claim"))
    state_html(folder, "09_dimensionality_analysis.html", states, "09 · Ambient dimension and structured data",
               "Raw distance scale and relative concentration are separate metrics. Clustered samples vary on at most four axes within each component; intrinsic structure matters.", slider_label="Metric")


def rag(folder, seed=42, quick=False, fps=4):
    data = core.rag_scenarios()
    rows = data["rows"]
    frames = len(rows) * 4
    stages = ["retrieved", "filtered", "reranked", "final"]

    def draw_rag(fig, axes, frame):
        row, stage = rows[frame // 4], stages[frame % 4]
        ids = row[stage]
        for i in range(12):
            color = GREEN if i in ids and i in data["relevant"] else BLUE if i in ids else ORANGE if i in data["relevant"] else GRAY
            axes[0].scatter(i, .3 if i in ids else -.3, color=color, s=170, marker="s" if i in data["relevant"] else "o")
            axes[0].text(i, .3 if i in ids else -.3, str(i), ha="center", va="center", color="white", fontsize=8)
        axes[0].set(xlim=(-1, 12), ylim=(-1, 1), yticks=[-.3, .3], yticklabels=["Outside current pool", "Inside current pool"], xlabel="Authored document ID")
        axes[1].bar(["ANN overlap@5", "Final relevance recall", "Final precision"],
                    [row["ann_recall_at_5"], row["relevance_recall"], row["precision"]], color=[BLUE, GREEN, PURPLE])
        axes[1].set(ylim=(0, 1.15), ylabel="Different metrics, different denominators")
        axes[1].tick_params(axis="x", labelrotation=15)
        fig.suptitle(f"11 · {row['name']} · {stage}\nRelevant IDs={data['relevant']}; filtered pools exclude 0,1,3,4; bars describe final scenario", fontsize=13)
    gif(folder, "11_rag_retrieval_pipeline.gif", draw_rag, frames, fps, panels=2)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(rows))
    for offset, metric, label, color in ((-.24, "ann_recall_at_5", "ANN overlap@5 with global exact", BLUE),
                                        (0, "relevance_recall", "Final relevance recall", GREEN),
                                        (.24, "precision", "Final precision", PURPLE)):
        ax.bar(x + offset, [r[metric] for r in rows], .24, label=label, color=color)
    ax.set(xticks=x, xticklabels=[r["name"] for r in rows], ylabel="Metric value", ylim=(0, 1.1), title="11 · Perfect neighbor recall is not semantic retrieval quality")
    ax.tick_params(axis="x", labelrotation=18)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png(folder, "11_ann_vs_semantic_recall.png", fig)
    states = []
    for row in rows:
        traces = [go.Scatter(x=[stages.index(stage)] * len(row[stage]), y=row[stage], mode="markers+text",
                            text=[f"doc {i}" for i in row[stage]], textposition="middle right", name=stage,
                            marker=dict(size=12, color=[GREEN if i in data["relevant"] else GRAY for i in row[stage]])) for stage in stages]
        states.append((row["name"], traces, f"ANN@5={row['ann_recall_at_5']:.2f}; relevance recall={row['relevance_recall']:.2f}; precision={row['precision']:.2f}; final IDs={row['final']}"))
    state_html(folder, "11_rag_candidate_analysis.html", states, "11 · Candidate coverage through a synthetic retrieval pipeline",
               "Hand-authored labels and a label-oracle reranker, not a learned ranker or actual embedding model. ANN@5 always compares the first five pre-filter IDs with GLOBAL exact top-5; this is deliberately not eligible-only ANN recall. Final relevance recall denominator is four relevant documents.", slider_label="Scenario")
    save_json(Path(folder) / "11_rag_calculations.json", data)


def memory(folder, seed=42, quick=False, fps=4):
    controlled_html(folder, "12_vector_storage_calculator.html", "storage", {})
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = [("HNSW M", "Build", "Graph connectivity, storage; rebuild for comparison"),
            ("efConstruction", "Build", "Insertion exploration; rebuild"),
            ("IVF nlist", "Build", "Coarse quantizer / partitioning; retrain"),
            ("PQ m / bits", "Build", "Code representation and training"),
            ("HNSW efSearch", "Query", "Traversal breadth on a fixed graph"),
            ("IVF nprobe", "Query", "Lists visited on a fixed quantizer"),
            ("Rescoring pool", "Query", "Shortlist budget; optional originals")]
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Parameter", "When changed", "Mechanism / cost"],
                     colWidths=[.22, .16, .62], cellLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e8edf5")
        elif col == 1:
            cell.set_facecolor("#eee5f5" if rows[row - 1][1] == "Build" else "#dceff9")
    ax.set_title("12 · Build-time and query-time choices answer different questions", pad=22)
    fig.tight_layout()
    png(folder, "12_indexing_strategy_comparison.png", fig)


def benchmark_figures(folder, table, metadata):
    """Every plot reads the returned table written by the real benchmark, never mock data."""
    from from_scratch import pareto_mask
    families = list(table.family.unique())
    palette = dict(zip(families, (GRAY, PURPLE, BLUE, GREEN)))
    for metric, name, xlabel in (("p95_ms", "10_recall_latency_tradeoff.png", "Warm singleton p95 latency (ms)"),
                                  ("batch_qps", "10_recall_throughput.png", "Warmed batched queries / second"),
                                  ("serialized_bytes", "10_recall_serialized_size.png", "Serialized bytes (not process RAM)")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for family in families:
            selected = table[table.family == family]
            ax.scatter(selected[metric], selected.recall_at_k, color=palette[family], label=family, alpha=.8)
        if metric == "p95_ms":
            front = table[table.pareto_recall_p95].sort_values("p95_ms")
            ax.plot(front.p95_ms, front.recall_at_k, "k--", lw=1, label="Observed 2-objective frontier")
        ax.set(xlabel=xlabel, ylabel=f"Neighbor Recall@{metadata['configuration']['k']}", ylim=(-.03, 1.05),
               title="10 · Measured synthetic FAISS configurations")
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
        fig.tight_layout()
        png(folder, name, fig)
    builds = table.drop_duplicates("build_id")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(builds.build_id, builds.build_seconds, color=[palette[f] for f in builds.family])
    ax.set(xlabel="One build, seconds (creation + training + add)", title="10 · Build costs, not query-time sweeps")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    png(folder, "10_index_construction_time.png", fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, families_selected, parameter in ((axes[0], ["hnsw"], "efSearch"), (axes[1], ["ivf_flat", "ivf_pq"], "nprobe")):
        subset = table[table.family.isin(families_selected)]
        grid = subset.pivot(index="build_id", columns=parameter, values="recall_at_k")
        im = ax.imshow(grid.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set(xticks=range(len(grid.columns)), xticklabels=[str(int(c)) for c in grid.columns],
               yticks=range(len(grid.index)), yticklabels=grid.index, xlabel=parameter,
               title=f"Observed Recall@{metadata['configuration']['k']}")
        ax.tick_params(axis="y", labelsize=7)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid.values[i, j]):
                    ax.text(j, i, f"{grid.values[i, j]:.2f}", color="white", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    png(folder, "10_hyperparameter_heatmap.png", fig)
    states = []
    for metric in ("p95_ms", "batch_qps", "serialized_bytes", "build_seconds"):
        traces = []
        for family in families:
            selected = table[table.family == family]
            traces.append(go.Scatter(x=selected[metric], y=selected.recall_at_k, mode="markers", name=family,
                                     marker=dict(color=palette[family], size=10), text=selected.config_id,
                                     customdata=np.column_stack([selected.p50_ms, selected.p95_ms, selected.p99_ms,
                                                                 selected.batch_qps, selected.serialized_bytes, selected.build_seconds]),
                                     hovertemplate="%{text}<br>Recall=%{y:.4f}<br>Selected x=%{x:.5g}<br>p50=%{customdata[0]:.4f}ms; p95=%{customdata[1]:.4f}ms; p99=%{customdata[2]:.4f}ms<br>batch QPS=%{customdata[3]:.1f}<br>serialized bytes=%{customdata[4]:.0f}; build=%{customdata[5]:.3f}s<extra>%{fullData.name}</extra>"))
        states.append((metric, traces, f"x={metric}; y=exact-neighbor recall; actual recorded data, synthetic corpus"))
    state_html(folder, "10_benchmark_dashboard.html", states, "10 · Measured FAISS benchmark dashboard",
               "Select an x metric; hover to inspect parameters and all measurements. p99 is a small, correlated warm-call tail estimate; batched QPS is a separate full-query-batch experiment. Bytes are serialized storage, not RAM.", slider_label="x metric")
    frontier_states = []
    for metric in ("p95_ms", "batch_qps", "serialized_bytes"):
        costs = 1 / table[metric] if metric == "batch_qps" else table[metric]
        mask = pareto_mask(table.recall_at_k, costs)
        traces = [go.Scatter(x=table[metric], y=table.recall_at_k, mode="markers", name="All measured configurations",
                            text=table.config_id, marker=dict(color=GRAY, size=8), hovertemplate="%{text}<br>x=%{x:.5g}<br>Recall=%{y:.4f}<extra></extra>"),
                  go.Scatter(x=table.loc[mask, metric], y=table.loc[mask, "recall_at_k"], mode="markers", name="Non-dominated for selected objectives",
                            text=table.loc[mask, "config_id"], marker=dict(color=GREEN, size=13, symbol="diamond"),
                            hovertemplate="%{text}<br>x=%{x:.5g}<br>Recall=%{y:.4f}<extra>Observed frontier</extra>")]
        frontier_states.append((metric, traces, f"maximize recall; {'maximize' if metric == 'batch_qps' else 'minimize'} {metric}; no uncertainty model"))
    state_html(folder, "10_pareto_frontier.html", frontier_states, "10 · Workload-specific Pareto sets",
               "Non-dominated points depend on the selected pair of objectives. Timing noise, build cost, index freshness and unmodeled memory can change decisions. No universal best algorithm is selected.", slider_label="Cost objective")
    save_json(Path(folder) / "10_plot_provenance.json", dict(csv_sha256=metadata["csv_sha256"],
              configurations=table.config_id.tolist(), rows=len(table), measurements="benchmark_results.csv",
              hypothesis=metadata["hypothesis"], review_status="author review required"))


def gallery(folder, sources=None):
    folder = Path(folder)
    sources = [folder] if sources is None else sources
    import os
    candidates = {}
    for source in sources:
        candidates.update({p.name: p for p in Path(source).iterdir() if p.is_file()})
    names = ["Geometry and metrics", "Exact versus candidate search", "Hierarchical graph insertion",
             "Computed graph traversal", "Centroid training", "Boundary failure and nprobe", "Product quantization",
             "ScaNN-inspired scoring", "Dimensionality", "Measured FAISS grids", "Synthetic RAG coverage", "Theoretical storage"]
    sections = []
    for i, name in enumerate(names, 1):
        files = [p for name, p in sorted(candidates.items()) if name.startswith(f"{i:02d}_")]
        if files:
            links = ''.join(f'<li><a href="{html.escape(Path(os.path.relpath(p, folder)).as_posix())}">{html.escape(p.name)}</a> ({p.stat().st_size:,} B)</li>' for p in files)
            sections.append(f'<section><h2>{i:02d} · {name}</h2><ul>{links}</ul></section>')
    measurements = ''.join(f'<li><a href="{html.escape(Path(os.path.relpath(p, folder)).as_posix())}">{html.escape(name)}</a></li>'
                           for name, p in sorted(candidates.items()) if name.startswith('benchmark_'))
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 80 ANN lab</title><style>body{font:16px Arial;max-width:1300px;margin:28px auto;padding:16px;color:#172b4d;background:#f5f7fa}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:18px}section{background:white;padding:18px;border:1px solid #dde3eb}li{margin:12px 0;overflow-wrap:anywhere}h2{font-size:20px}</style><body><h1>Day 80 · Approximate nearest neighbor laboratory</h1><p>Choose a computational question. Graph and ScaNN animations are educational implementations; FAISS CSVs contain real measurements. All inputs are synthetic. Storage is theoretical. Interpretations require author review.</p><main>' + ''.join(sections) + '</main><h2>Raw measured records</h2><ul>' + measurements + '</ul></body></html>'
    (folder / "index.html").write_text(document, encoding="utf-8")
