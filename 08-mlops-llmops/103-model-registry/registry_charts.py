"""Display the measured run and the explicitly simulated state transitions."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from registry_lifecycle import RAG_COMPONENTS, pareto_versions, promotion_policy


INK = "#17243b"
PAPER = "#f4f6fa"
BLUE = "#285caa"
TEAL = "#15766e"
GOLD = "#b77a12"
CORAL = "#b94358"
PURPLE = "#7453a5"
MUTED = "#54627a"
GRID = "#dbe2ec"
COLORS = [BLUE, "#5a79a0", PURPLE, "#59612d", "#367d8b", CORAL, GOLD]


def headline(fig, title, subtitle):
    fig.patch.set_facecolor(PAPER)
    fig.text(0.06, 0.93, title, fontsize=20, fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.875, subtitle, fontsize=10, color=MUTED, ha="left")


def panel(axis, title, unit=""):
    axis.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    axis.set_ylabel(unit, fontsize=9, color=MUTED)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(axis="y", color=GRID, linewidth=0.65)
    axis.set_axisbelow(True)


def style_plotly(fig, title, *, height=645):
    fig.update_layout(
        title={"text": title, "x": 0.04, "xanchor": "left"},
        template="plotly_white", height=height, paper_bgcolor=PAPER,
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        margin={"t": 95, "b": 60, "l": 78, "r": 55},
    )
    return fig


def comparison_panels(rows):
    baseline = rows[0]["f1"]
    return [
        ("Validation F1", "score", {"F1": [r["f1"] for r in rows]}),
        ("Validation ROC-AUC", "score", {"ROC-AUC": [r["roc_auc"] for r in rows]}),
        ("Precision and recall", "score", {"Precision": [r["precision"] for r in rows],
                                           "Recall": [r["recall"] for r in rows]}),
        ("Training duration", "s", {"Training": [r["training_s"] for r in rows]}),
        ("Warm batch inference", "ms / 32 rows", {"Median": [r["median_ms"] for r in rows],
                                                "p95": [r["p95_ms"] for r in rows]}),
        ("Serialized estimator", "KiB", {"Size": [r["size_kib"] for r in rows]}),
        ("Forest complexity", "tree nodes", {"Tree nodes": [r["tree_nodes"] for r in rows]}),
        ("Linear complexity", "terms", {"Coefficients + intercept": [r["linear_terms"] for r in rows]}),
        ("F1 difference from baseline", "Δ F1", {"Δ F1": [r["f1"] - baseline for r in rows]}),
    ]


def comparison_summary(rows, policy):
    best = max(rows, key=lambda r: r["f1"])["version"]
    fastest = min(rows, key=lambda r: r["p95_ms"])["version"]
    smallest = min(rows, key=lambda r: r["size_kib"])["version"]
    selected = policy["selected"]
    return (
        f"Baseline v1  |  Highest F1 v{best}  |  Fastest p95 v{fastest}  |  "
        f"Smallest v{smallest}  |  Policy selection {f'v{selected}' if selected else 'none'}"
    )


def comparison_png(report, policy):
    rows = report["versions"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    fig.subplots_adjust(left=.085, right=.97, bottom=.10, top=.82, wspace=.42, hspace=.62)
    headline(fig, "Comparing registered versions", comparison_summary(rows, policy))
    positions = np.arange(len(rows))
    for axis, (title, unit, groups) in zip(axes.flat, comparison_panels(rows)):
        panel(axis, title, unit)
        for offset, (label, values) in enumerate(groups.items()):
            colors = COLORS if len(groups) == 1 else ([BLUE, TEAL][offset],) * len(rows)
            for pos, value, color in zip(positions, values, colors):
                if value is not None:
                    axis.bar(pos + (offset - (len(groups) - 1) / 2) * .34,
                             value, .32 if len(groups) > 1 else .66, color=color,
                             label=label if pos == 0 else None)
        axis.set_xticks(positions, [f"v{row['version']}" for row in rows])
        if unit == "score":
            axis.set_ylim(0, 1.04)
        if len(groups) > 1:
            axis.legend(fontsize=7, frameon=False, loc="upper left")
    fig.text(.085, .035, "Measured on synthetic data and one local CPU. Complexity units are model-family specific.",
             fontsize=9, color=MUTED)
    return fig


def version_hover(row):
    params = row["parameters"]
    config = (f"{params['n_estimators']} trees · depth {params['max_depth']} · seed {row['seed']}"
              if row["tree_nodes"] is not None else "StandardScaler + LogisticRegression")
    return (
        f"<b>v{row['version']} · {row['label']}</b><br>Dataset {row['dataset']} · {config}"
        f"<br>F1 {row['f1']:.4f} · ROC-AUC {row['roc_auc']:.4f}"
        f"<br>p95 {row['p95_ms']:.3f} ms · {row['size_kib']:.1f} KiB"
    )


def comparison_html(report, policy):
    rows = report["versions"]
    panels = comparison_panels(rows)
    fig = make_subplots(rows=3, cols=3, subplot_titles=[p[0] for p in panels], vertical_spacing=.12)
    for index, (_, unit, groups) in enumerate(panels):
        row_idx, col_idx = divmod(index, 3)
        for offset, (label, values) in enumerate(groups.items()):
            colors = COLORS if len(groups) == 1 else [BLUE, TEAL][offset]
            fig.add_trace(go.Bar(
                x=[f"v{r['version']}" for r in rows], y=values, name=label, marker_color=colors,
                showlegend=len(groups) > 1, text=[version_hover(r) for r in rows],
                hovertemplate=f"%{{text}}<br>{label}: %{{y:.4g}} {unit}<extra></extra>",
            ), row=row_idx + 1, col=col_idx + 1)
        fig.update_yaxes(title_text=unit, range=[0, 1.04] if unit == "score" else None,
                         row=row_idx + 1, col=col_idx + 1)
    return style_plotly(fig, "Version comparison · measured on synthetic data<br><sup>"
                        + comparison_summary(rows, policy) + "</sup>", height=850)


def promotion_figure(rows, thresholds):
    policy = promotion_policy(rows, **thresholds)
    frontier = set(pareto_versions(rows))
    fig = go.Figure()
    for label, color, symbol in (
        ("Baseline v1", BLUE, "diamond"), ("Eligible", TEAL, "circle"),
        ("Ineligible", CORAL, "x"), ("Policy selection", GOLD, "diamond-open"),
        ("Pareto frontier", PURPLE, "circle-open"),
    ):
        chosen = {
            "Baseline v1": lambda r: r["version"] == 1,
            "Eligible": lambda r: r["version"] != 1 and r["version"] in policy["eligible"],
            "Ineligible": lambda r: r["version"] != 1 and r["version"] not in policy["eligible"],
            "Policy selection": lambda r: r["version"] == policy["selected"],
            "Pareto frontier": lambda r: r["version"] in frontier,
        }[label]
        points = [r for r in rows if chosen(r)]
        fig.add_trace(go.Scatter3d(
            name=label, x=[r["p95_ms"] for r in points], y=[r["size_kib"] for r in points],
            z=[r["f1"] for r in points], mode="markers+text" if label in {"Baseline v1", "Eligible", "Ineligible"}
            else "markers",
            marker={"symbol": symbol, "color": color,
                    "size": 12 if label == "Policy selection" else 8 if label == "Pareto frontier" else 6,
                    "line": {"width": 2 if "open" in symbol else 0}},
            text=[f"v{r['version']}" for r in points], textposition="top center",
            customdata=[version_hover(r) for r in points], hovertemplate="%{customdata}<extra></extra>",
        ))
    fig.update_layout(scene={
        "xaxis_title": "p95 latency (ms / 32 rows)", "yaxis_title": "Artifact size (KiB)",
        "zaxis": {"title": "Validation F1", "range": [0, 1.04]},
        "camera": {"eye": {"x": 1.5, "y": 1.65, "z": 1.08}},
    }, uirevision="keep-camera", legend={"orientation": "h", "y": -.06})
    return style_plotly(fig, "Promotion space · measured on synthetic data")


def promotion_png(rows, thresholds):
    policy = promotion_policy(rows, **thresholds)
    frontier = pareto_versions(rows)
    selected = f"v{policy['selected']}" if policy["selected"] is not None else "none"
    fig = plt.figure(figsize=(11, 6.5))
    headline(fig, "The promotion policy changes the choice",
             "Measured synthetic candidates · maximize F1, minimize batch p95 and artifact size")
    axis = fig.add_axes((.04, .09, .61, .74), projection="3d")
    axis.set_facecolor(PAPER)
    for row in rows:
        ver = row["version"]
        color = TEAL if ver in policy["eligible"] else CORAL
        marker = "*" if ver == policy["selected"] else "o" if ver in policy["eligible"] else "x"
        x, y, z = row["p95_ms"], row["size_kib"], row["f1"]
        axis.scatter(x, y, z, c=color, marker=marker, s=150 if marker == "*" else 60, depthshade=False)
        label_offset = .045 if ver != 1 else -.075
        axis.text(x, y, z + label_offset, f"v{ver}", color=INK, fontsize=10,
                  fontweight="bold" if ver == policy["selected"] else "normal")
    axis.set(xlabel="p95 (ms / 32 rows)", ylabel="Artifact (KiB)", zlabel="Validation F1", zlim=(0, 1))
    axis.view_init(elev=22, azim=43)
    note = (
        f"DEFAULT GATES\n\nF1 ≥ {thresholds['min_f1']:.3f}\n"
        f"p95 ≤ {thresholds['max_p95_ms']:.2f} ms\n"
        f"Artifact ≤ {thresholds['max_kib']:.1f} KiB\n\n"
        f"Eligible  {', '.join(f'v{i}' for i in policy['eligible']) or 'none'}\n"
        f"Selected  {selected}\n"
        f"Pareto  {', '.join(f'v{i}' for i in frontier)}\n\n"
        "★ Selected    ● Eligible    × Ineligible"
    )
    fig.text(.65, .46, note, color=INK, fontsize=12, linespacing=1.45, va="center")
    return fig


def repro_panels(axis, histogram, reference, item, *, legend=True):
    other = np.array(item["probabilities"])
    panel(axis, f"{item['scenario']} · {item['label']}")
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    axis.scatter(reference, other, color=BLUE, s=10, alpha=.43, edgecolors="none")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Baseline probability", ylabel="Compared probability")
    panel(histogram, "Absolute difference", "rows")
    histogram.hist(np.abs(other - reference), bins=np.linspace(0, 1, 26), color=PURPLE)
    histogram.set(xlim=(0, 1), ylim=(0, len(reference) * 1.1), xlabel="Absolute probability difference")
    if legend:
        histogram.text(.95, .94, f"Max {item['max_abs']:.4f}\nMean {item['mean_abs']:.4f}",
                       transform=histogram.transAxes, ha="right", va="top", fontsize=9, color=INK)


def repro_png(report):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.9))
    fig.subplots_adjust(left=.07, right=.98, bottom=.15, top=.80, wspace=.56, hspace=.68)
    headline(fig, "What survives a rerun?", "Five measured comparisons on the same synthetic validation rows")
    reference = np.array(report["reference_probabilities"])
    for index, item in enumerate(report["reproducibility"]):
        repro_panels(*axes[:, index], reference, item)
    fig.text(.07, .040, "Identity line compares probabilities. Fixed histogram axes preserve scale across scenarios.",
             fontsize=9, color=MUTED)
    return fig


def repro_summary(item):
    return (
        f"Max |Δp| {item['max_abs']:.4g} · Mean |Δp| {item['mean_abs']:.4g} · "
        f"Class agreement {item['agreement']:.1%} · SHA-256 equal {'yes' if item['hash_equal'] else 'no'} · "
        f"allclose {'yes' if item['allclose'] else 'no'} · F1 {item['metrics']['f1']:.4f} · "
        f"ROC-AUC {item['metrics']['roc_auc']:.4f}"
    )


def repro_html(report):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Against the baseline", "Absolute probability differences"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": MUTED},
                             name="Identity", showlegend=False), row=1, col=1)
    reference = report["reference_probabilities"]
    buttons = []
    for i, item in enumerate(report["reproducibility"]):
        fig.add_trace(go.Scatter(
            x=reference, y=item["probabilities"], visible=i == 0, mode="markers",
            marker={"color": BLUE, "opacity": .55, "size": 5}, name=item["label"], showlegend=False,
        ), row=1, col=1)
        counts, edges = np.histogram(np.abs(np.asarray(item["probabilities"]) - reference), bins=np.linspace(0, 1, 26))
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=.04, visible=i == 0,
                             marker_color=PURPLE, name=item["label"], showlegend=False), row=1, col=2)
        visible = [True] + [j == i for j in range(len(report["reproducibility"])) for _ in range(2)]
        buttons.append({"label": f"{item['scenario']} · {item['label']}", "method": "update",
                        "args": [{"visible": visible}, {"title.text": "Reproducibility · measured<br><sup>"
                                                        + repro_summary(item) + "</sup>"}]})
    fig.update_xaxes(range=[0, 1], title_text="Baseline probability", row=1, col=1)
    fig.update_xaxes(range=[0, 1], title_text="Absolute probability difference", row=1, col=2)
    fig.update_yaxes(range=[0, 1], title_text="Compared probability", row=1, col=1)
    fig.update_yaxes(range=[0, len(reference) * 1.1], title_text="Rows", row=1, col=2)
    fig.update_layout(updatemenus=[{"buttons": buttons, "x": 0, "y": 1.16, "xanchor": "left",
                                    "yanchor": "top"}])
    style_plotly(fig, "Reproducibility · measured<br><sup>" + repro_summary(report["reproducibility"][0]) + "</sup>")
    fig.update_layout(margin={"t": 170, "b": 75})
    return fig


def release_matrices(report):
    versions = [report["versions"][i] for i in (0, 2, 5, 6)]
    ml = {
        "Artifact": [r["artifact_sha256"][:12] for r in versions],
        "Training dataset": [f"{r['dataset']} · {r['dataset_sha256'][:8]}" for r in versions],
        "Source code": [r["source_sha256"][:12] for r in versions],
        "Hyperparameters": [
            f"{r['parameters']['n_estimators']} trees / depth {r['parameters']['max_depth']}"
            if r["tree_nodes"] is not None else "logistic C=1" for r in versions
        ],
        "Preprocessing": ["Raw features" if r["tree_nodes"] is not None else "StandardScaler" for r in versions],
        "Runtime": ["Python " + report["configuration"]["environment"]["python"]] * len(versions),
        "Evaluation dataset": [f"Fixed validation · {report['split_rows']['validation']} rows"] * len(versions),
    }
    rag = {name: [r["components"][key] for r in report["rag"]] for key, name in RAG_COMPONENTS.items()}
    return [("Measured classical ML", [f"v{r['version']}" for r in versions], ml),
            ("Illustrative RAG releases", [r["release"] for r in report["rag"]], rag)]


def matrix_data(table):
    return [[0] + [int(before != after) for before, after in zip(values, values[1:])]
            for values in table.values()]


def matrix_png(report):
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.15, wspace=.52, right=.98, top=.78, bottom=.13)
    headline(fig, "A release is a set of versioned components",
             "Highlighted cells changed relative to the preceding displayed release")
    for axis, (title, releases, table) in zip(axes, release_matrices(report)):
        changes = matrix_data(table)
        axis.imshow(changes, cmap=ListedColormap(["#e6ecf6", "#f7cc80"]), vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(releases)), releases)
        axis.set_yticks(range(len(table)), list(table))
        for r, values in enumerate(table.values()):
            for c, value in enumerate(values):
                text = value.split(" · ")[0]
                axis.text(c, r, ("Δ\n" if changes[r][c] else "") + text[:23],
                          ha="center", va="center", fontsize=7.6, color=INK, wrap=True)
        axis.set_title(title, color=INK, loc="left", fontsize=12, fontweight="bold")
        axis.tick_params(length=0, labelsize=9, colors=MUTED)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.text(.15, .05, "Δ marks a changed identifier. RAG provider and generation settings are illustrative.", color=MUTED)
    return fig


IMPLICATIONS = {
    "Artifact": "Recovered bytes and runtime compatibility can change.",
    "Training dataset": "Review population and label lineage.",
    "Source code": "Review fitting and evaluation implementation.",
    "Hyperparameters": "Review capacity and decision behavior.",
    "Preprocessing": "Preserve the fitted input transformation.",
    "Runtime": "Check deserialization and numerical compatibility.",
    "Evaluation dataset": "A changed population limits direct score comparison.",
    "Foundation model": "Recheck generation behavior and provider compatibility.",
    "System prompt": "Re-evaluate generation and structured output.",
    "Embedding model": "Rebuild the index and re-evaluate retrieval.",
    "Document corpus": "Refresh indexed evidence and re-evaluate retrieval.",
    "Chunking strategy": "Rebuild the index and recheck retrievable spans.",
    "Vector index": "Confirm compatibility with the corpus and embedding configuration.",
    "Retriever": "Re-evaluate evidence ordering and coverage.",
    "Reranker": "Recheck ordering within the retrieved candidate pool.",
    "Agent workflow": "Recheck control flow and interactions.",
    "Tool schemas": "Check argument and response compatibility.",
    "Guardrails": "Run policy and behavioral regression checks.",
}


def matrix_html(report):
    fig = make_subplots(rows=1, cols=2, subplot_titles=[p[0] for p in release_matrices(report)],
                        horizontal_spacing=.27)
    for idx, (_, releases, table) in enumerate(release_matrices(report), start=1):
        hover = [
            [f"{key} · {releases[i]}<br>Previous: {values[i - 1] if i else 'initial'}"
             f"<br>Current: {value}<br>{'Changed' if i and value != values[i - 1] else 'Retained' if i else 'Initial'}"
             f"<br>{IMPLICATIONS[key]}" for i, value in enumerate(values)]
            for key, values in table.items()
        ]
        fig.add_trace(go.Heatmap(
            x=releases, y=list(table), z=matrix_data(table),
            text=[["Δ" if value else "" for value in row] for row in matrix_data(table)],
            texttemplate="%{text}", customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            colorscale=[[0, "#e6ecf6"], [1, "#f7cc80"]], zmin=0, zmax=1, showscale=False,
        ), row=1, col=idx)
        fig.update_yaxes(autorange="reversed", row=1, col=idx)
    return style_plotly(fig, "Release matrix · Δ shows a changed component from the preceding displayed release")


LINEAGE_STAGES = (
    "Create the initial training snapshot", "Record source, recipe and execution environment",
    "Fit the first model", "Serialize the first artifact", "Evaluate on fixed validation data",
    "Register the first model version", "Change the training inputs or recipe",
    "Fit, serialize and evaluate the second version", "Register the second model version",
    "Create an illustrative deployment reference",
)


def lineage_graph(report, comparison=6):
    first = report["versions"][0]
    second = next(row for row in report["versions"] if row["version"] == comparison)
    g = nx.DiGraph()

    def node(key, text, x, y, step, color):
        g.add_node(key, text=text, pos=(x, y), step=step, color=color)

    node("A", f"Snapshot A\n{report['datasets']['A']['sha256'][:8]}", .7, 2.7, 0, TEAL)
    node("code", f"Source bytes\n{first['source_sha256'][:8]}", .7, 1.96, 1, BLUE)
    node("env", f"Environment\nPython {report['configuration']['environment']['python']}", .7, 1.31, 1, MUTED)
    node("val", "Fixed validation\nrows", 4.39, 3.02, 4, TEAL)
    node("release", f"Review reference\nv{comparison} · simulated", 7.16, .85, 9, CORAL)
    if second["dataset"] == "B":
        node("B", f"Snapshot B\n{report['datasets']['B']['sha256'][:8]}", .7, .51, 6, TEAL)
    for prefix, row, y, steps in (
        ("a", first, 2.26, (1, 2, 3, 4, 5)),
        ("b", second, .62, (6, 7, 7, 7, 8)),
    ):
        params = row["parameters"]
        recipe = (f"{params['n_estimators']} trees · d={params['max_depth']}"
                  if row["tree_nodes"] is not None else "Scaled logistic")
        node(prefix + "p", f"Recipe\n{recipe}", 1.98, y + .45, steps[0], GOLD)
        node(prefix + "r", f"Training run\n…-v{row['version']}", 2.57, y - .15, steps[1], PURPLE)
        node(prefix + "m", f"Artifact\n{row['artifact_sha256'][:8]}", 3.84, y - .18, steps[2], BLUE)
        node(prefix + "e", f"Evaluation\nF1 {row['f1']:.3f}", 4.85, y + .38, steps[3], TEAL)
        node(prefix + "v", f"Registry\nv{row['version']}", 5.96, y - .15, steps[4], GOLD)
        g.add_edges_from((upstream, prefix + "r") for upstream in ("code", "env", row["dataset"], prefix + "p"))
        g.add_edges_from([
            (prefix + "r", prefix + "m"), (prefix + "m", prefix + "e"),
            ("val", prefix + "e"), (prefix + "m", prefix + "v"), (prefix + "e", prefix + "v"),
        ])
    g.add_edge("bv", "release")
    if not nx.is_directed_acyclic_graph(g):
        raise ValueError("lineage must be acyclic")
    return g


def lineage_draw(fig, graph, step):
    headline(fig, "Model lineage · from inputs to a release",
             f"{step + 1}/{len(LINEAGE_STAGES)}  {LINEAGE_STAGES[step]}  |  Measured synthetic training")
    axis = fig.add_axes((.025, .15, .95, .68))
    axis.set(xlim=(0, 7.9), ylim=(-.05, 3.37))
    axis.axis("off")
    visible = [key for key in graph if graph.nodes[key]["step"] <= step]
    focus = nx.ancestors(graph, "bv") | {"bv", "release"} if step >= 8 else set(visible)
    positions = nx.get_node_attributes(graph, "pos")
    current = graph.subgraph(visible)
    nx.draw_networkx_edges(current, positions, ax=axis, arrowstyle="-|>", arrowsize=13,
                           edge_color=[MUTED if a in focus and b in focus else GRID for a, b in current.edges],
                           min_source_margin=27, min_target_margin=30, width=1.4)
    for key in visible:
        spec = graph.nodes[key]
        axis.text(*spec["pos"], spec["text"], ha="center", va="center", fontsize=9.5, color="white",
                  bbox={"boxstyle": "round,pad=.47", "fc": spec["color"],
                        "alpha": 1 if key in focus else .46, "ec": "white", "lw": 1})
    fig.text(.06, .06, "Training and registry nodes use recorded metadata. The deployment reference is illustrative.",
             fontsize=9, color=MUTED)


def graph_traces(graph, changed=None):
    attrs = graph.nodes
    arrows = []
    for left, right in graph.edges:
        x0, y0 = attrs[left]["pos"]
        x1, y1 = attrs[right]["pos"]
        arrows.append({"x": x1, "y": y1, "ax": x0, "ay": y0, "axref": "x", "ayref": "y",
                       "xref": "x", "yref": "y", "showarrow": True, "text": "",
                       "standoff": 13, "startstandoff": 10, "arrowwidth": 1, "arrowcolor": MUTED})
    nodes = list(graph)
    marker = [GOLD if changed is not None and n in changed else attrs[n]["color"] for n in nodes]
    trace = go.Scatter(
        x=[attrs[n]["pos"][0] for n in nodes], y=[attrs[n]["pos"][1] for n in nodes],
        mode="markers+text", text=[attrs[n]["text"].split("\n")[0] for n in nodes],
        textposition="top center", marker={"color": marker, "size": 17},
        hovertext=[attrs[n]["text"].replace("\n", "<br>") for n in nodes],
        hovertemplate="%{hovertext}<extra></extra>", showlegend=False,
    )
    return trace, arrows


def lineage_plotly(report, comparison):
    graph = lineage_graph(report, comparison)
    trace, arrows = graph_traces(graph)
    fig = go.Figure(trace)
    fig.update_layout(annotations=arrows, xaxis={"visible": False, "range": [0, 8]},
                      yaxis={"visible": False, "range": [0, 3.6]})
    return style_plotly(fig, "Measured training lineage · simulated review reference", height=500)


def lifecycle_draw(fig, report, step):
    event = report["lifecycle"][step]
    headline(fig, event["event"], f"{step + 1}/11  |  Simulated approvals, alias changes and endpoint traffic")
    axis = fig.add_axes((.06, .17, .88, .61))
    axis.axis("off")
    headers = [("REGISTRY", .02), ("ALIASES", .36), ("SERVING REVISIONS", .66)]
    for text, x in headers:
        axis.text(x, .92, text, color=MUTED, fontweight="bold", fontsize=11, transform=axis.transAxes)
    for i, version in enumerate((1, 3)):
        row = report["versions"][version - 1]
        retained = version in event["registered"]
        axis.text(.02, .72 - .24 * i, f"v{version}   {row['label']}\nSHA-256   {row['artifact_sha256'][:14]}…",
                  transform=axis.transAxes, fontsize=11, va="top", color=INK if retained else MUTED,
                  alpha=1 if retained else .35,
                  bbox={"facecolor": "#e8edfa", "edgecolor": "none", "boxstyle": "round,pad=.55"})
    for i, name in enumerate(("champion", "candidate")):
        version = event[name]
        axis.text(.36, .72 - .24 * i, f"{name} → {f'v{version}' if version else 'unset'}",
                  transform=axis.transAxes, va="top", fontsize=13, color=INK, fontweight="bold")
    for i, endpoint in enumerate(event["serving"]):
        share = event["traffic_pct"][endpoint["revision"]]
        axis.text(.66, .72 - .24 * i, f"{endpoint['revision']}\n{share}% of traffic",
                  transform=axis.transAxes, va="top", fontsize=12, color=BLUE if endpoint["version"] == 1 else CORAL)
    if not event["serving"]:
        axis.text(.66, .72, "Endpoint idle", transform=axis.transAxes, fontsize=12, color=MUTED)
    axis.text(.36, .19, "Approval  " + event["approval"], transform=axis.transAxes, fontsize=10, color=INK)
    axis.text(.66, .19, "Restore target  " + event["rollback_target"]["revision"],
              transform=axis.transAxes, fontsize=10, color=INK)
    fig.text(.06, .095, " → ".join(e["event"] for e in report["lifecycle"][max(0, step - 2):step + 1]),
             fontsize=9, color=MUTED)


INTEGRITY_STEPS = (
    "Read the registered bytes", "Compute the original SHA-256", "Record the expected digest",
    "Verify the original bytes", "Flip exactly one bit in a copied byte", "Hash the modified copy",
    "Compare expected and observed digests", "Reject the copy before deserialization",
)


def integrity_draw(fig, values, step):
    import textwrap

    headline(fig, "Verifying the artifact before loading it",
             f"{step + 1}/8  {INTEGRITY_STEPS[step]}  |  Measured bytes from the synthetic baseline")
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.33, 1]})
    fig.subplots_adjust(top=.77, left=.065, right=.96, bottom=.16, wspace=.2)
    text_axis, grid_axis = axes
    text_axis.axis("off")
    lines = [f"Byte at offset {values['offset']:,}    0x{values['original_byte']:02x}"]
    if step >= 1:
        lines += ["", "Original / expected SHA-256", *textwrap.wrap(values["expected"], 32)]
    if step >= 3:
        lines += ["", "Original verification passed."]
    if step >= 4:
        lines += [f"Copied byte is now 0x{values['changed_byte']:02x}."]
    if step >= 5:
        lines += ["", "Observed SHA-256", *textwrap.wrap(values["observed"], 32)]
    text_axis.text(0, .96, "\n".join(lines), transform=text_axis.transAxes, va="top", color=INK,
                   family="monospace", fontsize=10.5)
    from matplotlib.colors import ListedColormap
    if step >= 6:
        expected = int(values["expected"], 16)
        observed = int(values["observed"], 16)
        grid = [int(bit) for bit in f"{expected ^ observed:0256b}"]
        grid_axis.imshow(np.array(grid).reshape(16, 16), cmap=ListedColormap(["#e1e7f0", CORAL]), vmin=0, vmax=1)
        grid_axis.set_title(f"{values['hamming_bits']} / 256 digest bits changed", color=INK)
    grid_axis.axis("off")
    note = ("REJECTED  |  The original artifact remains unchanged." if step == 7
            else "Verification depends on a trusted reference digest.")
    fig.text(.06, .08, note, fontsize=11, color=CORAL if step == 7 else MUTED)


TELEMETRY_PANELS = [
    ("Traffic allocation", "share_pct", "%"), ("Tail latency", "p95_ms", "ms"),
    ("Request volume", "requests", "requests"), ("Error rate", "error_pct", "%"),
    ("Task success", "success_pct", "%"), ("Utilization", "utilization_pct", "%"),
]


def telemetry_fig(telemetry, frame=None, canvas=None):
    rows = telemetry["windows"]
    window = [r["window"] for r in rows]
    changes = [i for i, r in enumerate(rows) if not i or r["phase"] != rows[i - 1]["phase"]]
    visible = len(rows) if frame is None else frame + 1
    channels = sorted({p["version"] for row in rows for p in row["by_version"]})
    series = {}
    for version in channels:
        series[version] = [next((p for p in row["by_version"] if p["version"] == version), None) for row in rows]
    if frame is None:
        fig = make_subplots(rows=3, cols=2, subplot_titles=[p[0] for p in TELEMETRY_PANELS],
                            vertical_spacing=.13)
    else:
        fig = canvas if canvas is not None else plt.figure(figsize=(12, 7))
        axes = fig.subplots(2, 3)
        fig.subplots_adjust(left=.085, right=.965, bottom=.13, top=.76, hspace=.60, wspace=.40)
        headline(fig, "Detecting a regression and restoring service",
                 f"Synthetic telemetry · window {frame} · {rows[frame]['phase']} · "
                 + ", ".join(f"v{p['version']} {p['share_pct']}%" for p in rows[frame]["by_version"]))
    for p, (title, key, unit) in enumerate(TELEMETRY_PANELS):
        color_pairs = list(zip(channels, (BLUE, CORAL)))
        aggregate = [row[key] for row in rows] if key != "share_pct" else []
        traces = [("Combined" if key != "utilization_pct" else "Max served revision", INK, aggregate)] if aggregate else []
        traces.extend((f"v{v}", color, [point[key] if point else None for point in series[v]])
                      for v, color in color_pairs)
        maximum = max(value for _, _, ys in traces for value in ys if value is not None)
        if frame is None:
            r, c = divmod(p, 2)
            for j, (label, color, ys) in enumerate(traces):
                fig.add_trace(go.Scatter(
                    x=window, y=ys, name=label, legendgroup=label, showlegend=p == 1,
                    mode="lines+markers", line={"color": color, "width": 2 if j else 2.6},
                    customdata=[row["phase"] + " · " + ", ".join(e["revision"] for e in row["by_version"])
                                for row in rows],
                    hovertemplate=f"{label} · %{{y:.2f}} {unit}<br>%{{customdata}}<extra></extra>",
                ), row=r + 1, col=c + 1)
            for a, b in zip(changes, changes[1:] + [len(rows)]):
                fig.add_vrect(x0=a - .5, x1=b - .5, fillcolor=GRID, opacity=.43 if changes.index(a) % 2 else .15,
                              row=r + 1, col=c + 1, layer="below", line_width=0)
                fig.add_vline(x=a - .5, line_dash="dot", line_color=MUTED, row=r + 1, col=c + 1)
            fig.update_yaxes(title_text=unit, rangemode="tozero", row=r + 1, col=c + 1)
            if key == "p95_ms":
                fig.add_hline(y=telemetry["latency_limit_ms"], line_dash="dash", line_color=CORAL,
                              row=r + 1, col=c + 1)
                alert = telemetry["alert_window"]
                if alert is not None:
                    fig.add_trace(go.Scatter(
                        x=[row["window"] for row in rows if row["breach"]],
                        y=[row["p95_ms"] for row in rows if row["breach"]],
                        name="Threshold breached", mode="markers",
                        marker={"color": CORAL, "symbol": "x", "size": 10},
                    ), row=r + 1, col=c + 1)
                    fig.add_vline(x=alert, line_color=CORAL, row=r + 1, col=c + 1)
        else:
            axis = axes.flat[p]
            panel(axis, title, unit)
            axis.set(xlim=(-.5, len(rows) - .5), ylim=(0, max(1, maximum * 1.12)))
            for a, b in zip(changes, changes[1:] + [len(rows)]):
                axis.axvspan(a - .5, b - .5, color=GRID, alpha=.45 if changes.index(a) % 2 else .18)
                axis.axvline(a - .5, color=MUTED, lw=.55, ls=":")
            for label, color, ys in traces:
                axis.plot(window[:visible], ys[:visible], color=color, label=label, lw=1.8)
            if key == "p95_ms":
                axis.axhline(telemetry["latency_limit_ms"], color=CORAL, lw=1.2, ls="--")
                bad = [row for row in rows[:visible] if row["breach"]]
                axis.scatter([r["window"] for r in bad], [r["p95_ms"] for r in bad], color=CORAL, marker="x")
    if frame is None:
        return style_plotly(fig, "Production regression and rollback · synthetic telemetry", height=820)
    fig.text(.085, .048, "Blue: v1  |  Rose: v3  |  Dark: combined (utilization: maximum of serving revisions)",
             color=MUTED, fontsize=9)
    return fig


RAG_POSITIONS = {
    "corpus": (.65, 2.7), "chunking": (.65, 1.9), "embedding": (.65, 1.1),
    "index": (2.0, 1.9), "retriever": (3.25, 1.9), "reranker": (4.55, 1.9),
    "foundation_model": (3.45, 3.12), "prompt": (5, 3.12), "agent": (6, 1.9),
    "tools": (3.45, .56), "guardrails": (5, .56), "evaluation": (6.65, .56),
    "release": (7.48, 1.9),
}


def rag_graph(releases, index):
    manifest = releases[index]
    previous = releases[index - 1]["components"] if index else manifest["components"]
    graph = nx.DiGraph()
    changed = set()
    for key, identifier in manifest["components"].items():
        graph.add_node(key, text=f"{RAG_COMPONENTS[key]}\n{identifier}", pos=RAG_POSITIONS[key], color=BLUE)
        if previous[key] != identifier:
            changed.add(key)
    graph.add_node("release", text=f"Release {manifest['release']}\nIllustrative", pos=RAG_POSITIONS["release"], color=TEAL)
    graph.add_edges_from([
        ("corpus", "index"), ("chunking", "index"), ("embedding", "index"),
        ("index", "retriever"), ("retriever", "reranker"), ("reranker", "agent"),
        ("foundation_model", "agent"), ("prompt", "agent"), ("tools", "agent"),
        ("guardrails", "agent"), ("evaluation", "release"), ("agent", "release"),
    ])
    return graph, changed


def evidence_line(manifest):
    return "  ·  ".join(f"{item['document']} ({item['score']:.3f})" for item in manifest["evidence"])


def rag_draw(fig, releases, index):
    manifest = releases[index]
    graph, changed = rag_graph(releases, index)
    headline(fig, f"RAG release {manifest['release']} · versioned dependencies",
             "Illustrative release manifest · measured local TF-IDF retrieval on synthetic documents")
    axis = fig.add_axes((.025, .24, .95, .59))
    axis.set(xlim=(-.1, 8.15), ylim=(0, 3.55))
    axis.axis("off")
    nx.draw_networkx_edges(graph, RAG_POSITIONS, ax=axis, arrowsize=13, arrowstyle="-|>",
                           edge_color=MUTED, min_source_margin=24, min_target_margin=29)
    for key, node in graph.nodes(data=True):
        axis.text(*node["pos"], ("Δ " if key in changed else "") + node["text"], va="center", ha="center",
                  color="white", fontsize=9, bbox={"boxstyle": "round,pad=.43",
                                                   "fc": "#825513" if key in changed else node["color"],
                                                   "ec": "white", "lw": 1})
    fig.text(.06, .15, f"Query  {manifest['question']}", fontsize=10, color=INK)
    fig.text(.06, .09, "Retrieved  " + evidence_line(manifest), fontsize=10, color=MUTED)


def rag_html(releases, *, selected=0, show_selector=True):
    fig = go.Figure()
    buttons = []
    for index, manifest in enumerate(releases):
        graph, changed = rag_graph(releases, index)
        trace, arrows = graph_traces(graph, changed)
        trace.visible = index == selected
        fig.add_trace(trace)
        title = f"RAG release {manifest['release']} · illustrative manifest<br><sup>"
        title += "Measured TF-IDF evidence on synthetic documents: " + evidence_line(manifest) + "</sup>"
        annotation = {"x": 0, "y": -.04, "xref": "paper", "yref": "paper",
                      "text": manifest["question"], "showarrow": False, "xanchor": "left"}
        buttons.append({"label": f"Release {manifest['release']}", "method": "update",
                        "args": [{"visible": [j == index for j in range(len(releases))]},
                                 {"annotations": arrows + [annotation], "title.text": title}]})
    fig.update_layout(
        xaxis={"visible": False, "range": [-.05, 8.15]}, yaxis={"visible": False, "range": [0, 3.7]},
        annotations=buttons[selected]["args"][1]["annotations"],
        updatemenus=[{"buttons": buttons, "x": 0, "y": 1.15, "xanchor": "left", "yanchor": "top"}]
        if show_selector else [],
    )
    style_plotly(fig, buttons[selected]["args"][1]["title.text"], height=630)
    fig.update_layout(margin={"t": 160 if show_selector else 120, "b": 85})
    return fig
