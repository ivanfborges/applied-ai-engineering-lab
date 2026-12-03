"""Scientific renderers shared by the Streamlit app and bounded file generator."""

from __future__ import annotations

import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from from_scratch import recency_scores
from memory_engine import COLORS, Access, dense_retrieval, normalize_weights, select_context
from simulation_data import ACCESS, NOW, TOPICS, consolidation, context_candidates, fixture, geometry, projection, session_story, timeline, write_schedule

FG, MUTED, BG, RED = "#182c40", "#526576", "#f8fafc", COLORS["rejected"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 13, "axes.labelsize": 10,
                    "figure.facecolor": BG, "axes.facecolor": "white", "text.color": FG,
                    "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                    "axes.spines.top": False, "axes.spines.right": False,
                    "savefig.facecolor": BG})


def figure(title: str, note: str, *, size: tuple[float, float] = (11, 6.4)):
    fig = plt.figure(figsize=size)
    fig.suptitle(title, x=0.05, ha="left", y=0.98, weight="bold", fontsize=17)
    fig.text(0.05, 0.88, textwrap.fill(note, 130), fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.20, top=0.77, wspace=0.35)
    fig.text(0.05, 0.035, "SYNTHETIC EDUCATIONAL MODEL  |  No LLM, cloud, real user data or production claim", color=MUTED, fontsize=9)
    return fig


def plotly_style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=19)), template="plotly_white",
                      font=dict(family="Arial", color=FG), height=550,
                      margin=dict(l=20, r=20, t=80, b=35), legend=dict(orientation="h"))
    return fig


def comparison_plot(step: int = 6):
    row = session_story().iloc[step]
    fig = figure("01 / Recall is reconstructed from external state", f"Step {step+1}/7 · {row.session} · deterministic response templates, not model generation")
    for i, (title, response, ids) in enumerate([
        ("A  /  No retained memory", row.without_memory, "No retained records"),
        ("B  /  Authorized memory", row.with_memory, "Used IDs: " + row.used_ids),
    ]):
        ax = fig.add_subplot(1, 2, i+1)
        ax.axis("off")
        ax.text(0, 1, title, fontsize=14, weight="bold", transform=ax.transAxes)
        ax.text(0, 0.77, textwrap.fill("Request: " + row.request, 40), fontsize=11, transform=ax.transAxes, va="top")
        ax.text(0, 0.4, textwrap.fill(response, 40), fontsize=12, transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round,pad=.6", facecolor="#eef3f9", edgecolor="#b5c7d7"))
        ax.text(0, 0.02, textwrap.fill(ids, 42), fontsize=10, transform=ax.transAxes, color=MUTED)
    return fig


def taxonomy_plot():
    fig = figure("02 / Scope and content are independent dimensions", "A border denotes recall scope; a color and label denote content. Cross-session recall here is process-local.")
    ax = fig.add_subplot(111)
    for i, kind in enumerate(("episodic", "semantic", "profile", "procedural")):
        for j, scope in enumerate(("short-term", "long-term")):
            ax.barh(j * 5 + i, 1, color=COLORS[kind], edgecolor=COLORS[scope], linewidth=3)
            ax.text(0.5, j * 5+i, f"{kind.title()}  /  {scope}", ha="center", va="center", fontsize=12, color=FG)
    ax.set(xlim=(0, 1), xlabel="Content category (labels) × recall scope (border)", yticks=[], xticks=[])
    return fig


LIFECYCLE = ("Observe", "Extract", "Validate", "Classify", "Store", "Retrieve", "Use", "Update / consolidate", "Expire / delete")


def lifecycle_plot(step: int = 0):
    fig = figure("02 / Memory is a lifecycle, not an append-only list", "Explicit source and ownership checks precede storage. Generated text does not become trusted policy.")
    ax = fig.add_subplot(111)
    ax.axis("off")
    positions = {i: (i % 3, 2 - i // 3) for i in range(9)}
    for i, name in enumerate(LIFECYCLE):
        x, y = positions[i]
        ax.text(x, y, textwrap.fill(name, 19), ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=.6", facecolor="#ffeab0" if i == step % 9 else "#e9f0f5", edgecolor="#718b9d"))
        if i:
            previous = positions[i-1]
            ax.add_patch(FancyArrowPatch(previous, (x, y), arrowstyle="->", mutation_scale=14,
                                          shrinkA=47, shrinkB=47, color=MUTED))
    ax.text(1, -0.6, "Reject: low reliability / wrong owner   •   Correct: keyed profile   •   Forget: explicit TTL", ha="center", fontsize=10)
    ax.set(xlim=(-.6, 2.6), ylim=(-.85, 2.6))
    return fig


def write_plot(progress: float = 1.0):
    fig = figure("02 / Synchronous and asynchronous write visibility", "Constructed delays (ms). Background writes shorten the modeled response path but are not immediately visible.")
    ax = fig.add_subplot(111)
    for j, asynchronous in enumerate((False, True)):
        data = write_schedule(asynchronous)
        for i, row in data.iterrows():
            width = min(row.duration_ms, max(0, progress * 180 - row.start_ms))
            ax.barh(j*6+i, width, left=row.start_ms, height=.75, label=row.stage if j == 0 else None,
                    color=list(COLORS.values())[i])
            ax.text(row.start_ms + 2, j*6+i, row.stage, va="center", fontsize=9)
    ax.set(xlim=(0, 210), yticks=[2, 8], yticklabels=["Synchronous", "Asynchronous"], xlabel="Simulated milliseconds", ylabel="Write strategy")
    ax.grid(axis="x", alpha=.2)
    return fig


def decay_plot(age: float = 365):
    fig = figure("03 / Half-life controls ranking recency", "Recency is not validity. Each marker is R(h)=0.5; 365 days must be visible to compare every half-life.")
    ax = fig.add_subplot(111)
    ages = np.linspace(0, 365, 400)
    for half in (1, 7, 14, 30, 90, 365):
        line, = ax.plot(ages, recency_scores(ages, half), label=f"h={half} days", lw=2)
        ax.scatter([half], [.5], color=line.get_color(), s=25)
    ax.axvline(age, color=MUTED, ls="--", alpha=.7, label="Selected age")
    ax.set(xlabel="Memory age (days)", ylabel="Recency weight", ylim=(0, 1.04), xlim=(0, 365))
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=.2)
    return fig


def decay_strategy_plot():
    fig = figure("03 / Decay, expiry and deletion answer different questions", "Half-life=30d; linear reaches zero at 60d; TTL=30d is an eligibility rule. None of these curves deletes a record.")
    ax = fig.add_subplot(111)
    age = np.linspace(0, 120, 241)
    for name, y, style in [("Exponential", recency_scores(age), "-"),
                           ("Linear", np.maximum(0, 1-age/60), "--"),
                           ("Hard TTL eligibility", (age < 30).astype(float), ":"),
                           ("No decay", np.ones_like(age), "-.")]:
        ax.plot(age, y, style, label=name, lw=2)
    ax.set(xlabel="Age (days)", ylabel="Weight / eligibility indicator", ylim=(-.03, 1.1))
    ax.legend()
    ax.grid(alpha=.2)
    return fig


def decay_surface(max_age: int = 365) -> go.Figure:
    age, half = np.linspace(0, max_age, 70), np.geomspace(1, 365, 55)
    z = 2 ** (-age[None, :] / half[:, None])
    fig = go.Figure(go.Surface(x=age, y=half, z=z, colorscale="Viridis", colorbar=dict(title="Recency")))
    fig.update_layout(scene=dict(xaxis_title="Age (days)", yaxis_title="Half-life (days)", zaxis_title="Recency weight"))
    return plotly_style(fig, "Synthetic mathematical surface: R = 2^(-age / half-life)")


def embedding_figure(size: int = 120, noise: float = .18, seed: int = 94, topic: int = 0,
                     top_k: int = 5, threshold: float = 0.1, access: Access = ACCESS,
                     memory_type: str = "all", offset: float = 0) -> tuple[go.Figure, pd.DataFrame]:
    vectors, meta, centers = geometry(size, noise, seed)
    query = centers[topic].copy()
    query[-1] = offset
    table = dense_retrieval(query, vectors, meta, access, top_k, threshold, memory_type)
    xyz, query_xyz, explained = projection(vectors, query)
    fig = go.Figure()
    for name, mask, symbol, color in [
        ("Selected (original-space cosine)", table.selected, "diamond", COLORS["query"]),
        ("Unauthorized (hard reject)", ~table.authorized, "x", RED),
    ]:
        points = xyz[mask.to_numpy()]
        fig.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=name,
                                  marker=dict(size=6, symbol=symbol, color=color),
                                  text=table.loc[mask, "memory_id"], hovertemplate="%{text}<extra></extra>"))
    for group, kind in enumerate(("episodic", "semantic", "profile", "procedural")):
        mask = table.authorized & ~table.selected & (table.memory_type == kind)
        points = xyz[mask.to_numpy()]
        hover = [f"{row.memory_id}<br>{row.topic}<br>{row.user_id} / {row.tenant_id}<br>signed cosine={row.cosine:.3f}"
                 for row in table[mask].itertuples()]
        fig.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                                  name=f"{kind} / eligible owner", marker=dict(size=4, color=COLORS[kind]),
                                  text=hover, hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[query_xyz[0]], y=[query_xyz[1]], z=[query_xyz[2]], mode="markers+text", text=["QUERY"],
                              name="Current query", marker=dict(size=10, color="#253a59", symbol="cross")))
    fig.update_layout(scene=dict(xaxis_title="PCA component 1", yaxis_title="PCA component 2", zaxis_title="PCA component 3"))
    return plotly_style(fig, f"Synthetic 8D vectors → PCA display ({explained:.0%} variance); scores remain 8D"), table


def cluster_plot(topic: int = 0, rotation: float = 30, seed: int = 94):
    vectors, meta, centers = geometry(seed=seed)
    xyz, q, _ = projection(vectors, centers[topic])
    result = dense_retrieval(centers[topic], vectors, meta, ACCESS)
    fig = figure("04 / Geometry is a controlled synthetic experiment", "PCA coordinates are for display. Selection uses signed cosine in the original 8D space, with owner filtering.")
    ax = fig.add_subplot(111, projection="3d")
    for index, name in enumerate(TOPICS):
        mask = (meta.topic == name).to_numpy()
        ax.scatter(*xyz[mask].T, s=16, alpha=.65, label=name)
    mask = result.selected.to_numpy()
    ax.scatter(*xyz[mask].T, s=80, facecolors="none", edgecolors="#172b42", marker="D", label="Selected")
    ax.scatter(*q, s=150, marker="*", color=COLORS["query"], edgecolor=FG, label="Query")
    ax.view_init(elev=23, azim=rotation)
    ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1), fontsize=8)
    fig.subplots_adjust(right=.7)
    return fig


def cosine_plot(angle: float = 60):
    theta = np.deg2rad(angle)
    fig = figure("04 / Cosine compares direction; distance also depends on length", f"Angle={angle:.0f}° · unit cosine={np.cos(theta):.3f} · dot(q, 2m)={2*np.cos(theta):.3f} · ||q-2m||={np.sqrt(5-4*np.cos(theta)):.3f}")
    ax = fig.add_subplot(111)
    for x, y, name, color in [(1, 0, "q (unit)", FG), (np.cos(theta), np.sin(theta), "m (unit)", COLORS["semantic"]),
                                (2*np.cos(theta), 2*np.sin(theta), "2m (same cosine)", COLORS["episodic"])]:
        ax.arrow(0, 0, x, y, head_width=.06, length_includes_head=True, color=color, lw=2, label=name)
    ax.axhline(0, lw=.7, color=MUTED)
    ax.axvline(0, lw=.7, color=MUTED)
    ax.set(xlim=(-2.3, 2.3), ylim=(-.4, 2.3), xlabel="Coordinate 1", ylabel="Coordinate 2", aspect="equal")
    ax.legend(loc="lower left")
    ax.grid(alpha=.2)
    return fig


def ranking_plot(weights=(.6, .2, .1, .1), half_life: float = 30):
    engine = fixture()
    data = engine.rank("database connection timeout", ACCESS, NOW, weights=weights, half_life=half_life)
    eligible = data[data.eligible].head(6)
    rejected = data[~data.eligible & data.reason.isin(["unauthorized", "not yet available", "expired"])].head(4)
    shown = pd.concat([eligible, rejected])
    fig = figure("05 / Eligibility precedes weighted ranking", "Bars sum the four weighted signals. Rejected records have no score; their labels explain the hard exclusion.")
    ax = fig.add_subplot(111)
    left = np.zeros(len(shown))
    for name, label, color in [("similarity_part", "Relevance", COLORS["semantic"]), ("recency_part", "Recency", COLORS["episodic"]),
                               ("importance_part", "Importance", COLORS["profile"]), ("confidence_part", "Confidence", COLORS["procedural"])]:
        ax.barh(np.arange(len(shown)), shown[name], left=left, label=label, color=color)
        left += shown[name].to_numpy()
    labels = [f"{row.memory_id}  /  {row.reason}" for row in shown.itertuples()]
    ax.set(yticks=np.arange(len(shown)), yticklabels=labels, xlabel="Weighted heuristic score (not probability)", xlim=(0, 1.03))
    ax.invert_yaxis()
    for tick, row in zip(ax.get_yticklabels(), shown.itertuples()):
        if not row.eligible:
            tick.set_color(RED)
    ax.legend(ncol=4, fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.subplots_adjust(left=.4)
    return fig


def decision_plot():
    weights = np.linspace(0, 1, 61)
    winners = np.full((61, 61), np.nan)
    margin = np.full_like(winners, np.nan)
    for i, ws in enumerate(weights):
        for j, wr in enumerate(weights):
            if ws + wr <= 1 + 1e-12:
                other = max(0, 1-ws-wr)
                old = ws*.95 + wr*2**(-90/30) + other*.9
                recent = ws*.5 + wr*2**(-1/30) + other*.7
                winners[j, i] = int(recent > old)
                margin[j, i] = recent-old
    fig = figure("05 / Rank changes are decisions under explicit assumptions", "Old incident: relevance=.95, age=90d, metadata=.9. Recent: relevance=.5, age=1d, metadata=.7; h=30d. White region: invalid weights.")
    ax = fig.add_subplot(111)
    image = ax.imshow(winners, origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set(xlabel="Relevance weight", ylabel="Recency weight")
    bar = fig.colorbar(image, ax=ax, ticks=[0, 1])
    bar.ax.set_yticklabels(["Old incident wins", "Recent memory wins"])
    return fig


def score_surface(weights=(.6, .2, .1, .1), half_life: float = 30, importance: float = .5, confidence: float = .8) -> go.Figure:
    w = normalize_weights(weights)
    similarity, age = np.linspace(0, 1, 65), np.linspace(0, 180, 55)
    z = w[0]*similarity[None, :] + w[1]*2**(-age[:, None]/half_life) + w[2]*importance + w[3]*confidence
    fig = go.Figure(go.Surface(x=similarity, y=age, z=z, colorscale="Viridis", colorbar=dict(title="Score")))
    fig.update_layout(scene=dict(xaxis_title="Relevance [0, 1]", yaxis_title="Age (days)", zaxis_title="Heuristic score"))
    return plotly_style(fig, "Synthetic eligible-candidate score surface; validity is a separate gate")


def temporal_plot(day: int = 40, deleted: bool = False):
    fig = figure("06 / Versioned preferences preserve bounded history", f"Query day={day} · deletion at Day 45 destroys all editor versions in the live store, including historical lookup.")
    ax = fig.add_subplot(111)
    data = timeline(day, deleted)
    if data.empty:
        ax.text(.5, .5, "DELETED\nNo historical editor records remain", ha="center", transform=ax.transAxes, color=RED, fontsize=14)
    else:
        for i, row in data.iterrows():
            end = row.valid_until if pd.notna(row.valid_until) else 45
            ax.barh(i, end-row.valid_from, left=row.valid_from, height=.55, color=COLORS["profile"], alpha=1 if row.reason == "eligible" else .3)
            ax.text(row.valid_from+.8, i, row.content + " / " + row.reason, va="center", fontsize=10)
        ax.set(yticks=range(len(data)), yticklabels=data.memory_id)
    ax.axvline(day, color=FG, ls="--", label="Historical query")
    ax.axvline(45, color=RED, ls=":", label="Deletion boundary")
    ax.set(xlim=(0, 60), xlabel="Synthetic day", ylabel="Preference version")
    ax.legend()
    return fig


def leakage_plot():
    fig = figure("06 / Event time is not knowledge availability", "Backdated event occurs on Day 10; report arrives on Day 50. A Day 40 historical query must not use that report.")
    ax = fig.add_subplot(111)
    ax.barh([0, 1], [1, 0], color=[RED, COLORS["semantic"]])
    ax.set(yticks=[0, 1], yticklabels=["Event-only filter (unsafe)", "Availability-aware filter"],
           xlabel="Late report incorrectly included (indicator)", xlim=(0, 1.2))
    ax.text(.03, 1, "Excluded: available_at=50 > query_day=40", va="center", fontsize=11)
    return fig


def consolidation_plot(approved: bool = False, visible: int = 5):
    candidate, evidence = consolidation(approved)
    fig = figure("07 / Episodes support a candidate, not a causal law", f"Support=3 · counterexamples=2 · heuristic confidence={candidate.confidence:.2f} (not calibrated) · simulated status={candidate.status}")
    ax = fig.add_subplot(111)
    graph = nx.DiGraph()
    graph.add_node("Candidate", label="Conditional batch-size hypothesis\n" + candidate.status)
    positions = {"Candidate": (1.8, 0)}
    for i, row in evidence.head(visible).iterrows():
        graph.add_node(row.memory_id, label=textwrap.fill(row.content, 32))
        graph.add_edge(row.memory_id, "Candidate", role=row.role)
        positions[row.memory_id] = (0, 2-i)
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=2500, node_color=[COLORS["semantic"] if node == "Candidate" else COLORS["episodic"] for node in graph], alpha=.4)
    nx.draw_networkx_labels(graph, positions, labels=nx.get_node_attributes(graph, "label"), ax=ax, font_size=8)
    nx.draw_networkx_edges(graph, positions, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=16,
                           edge_color=[COLORS["semantic"] if data["role"] == "support" else RED for _, _, data in graph.edges(data=True)],
                           style=["solid" if data["role"] == "support" else "dashed" for _, _, data in graph.edges(data=True)])
    ax.set(xlim=(-.7, 2.6), ylim=(-2.7, 2.7))
    ax.axis("off")
    return fig


def context_plot(budget: int = 160, count: int = 10, redundancy: float = .3,
                 data: pd.DataFrame | None = None):
    data = context_candidates(count, redundancy) if data is None else data
    fig = figure("08 / Context packing compares the same additive objective", f"Memory budget={budget} synthetic tokens; system/query/history/tools/generation reserved separately. Exact solver is bounded to small collections.")
    ax = fig.add_subplot(111)
    for j, strategy in enumerate(("score", "density", "exact")):
        result = select_context(data, budget, strategy)
        selected = result[result.selected]
        left = 0
        for i, row in selected.iterrows():
            ax.barh(j, row.token_count, left=left, color=list(COLORS.values())[i % 4], edgecolor="white")
            if row.token_count >= 25:
                ax.text(left+row.token_count/2, j, row.memory_id[-2:], ha="center", va="center", fontsize=9)
            left += row.token_count
        ax.text(budget+5, j, f"U={selected.score.sum():.2f}\n{left} tokens", va="center", fontsize=10)
    ax.axvline(budget, color=RED, ls="--", label="Memory budget")
    ax.set(yticks=[0, 1, 2], yticklabels=["Score greedy", "Utility/token greedy", "Exact 0/1"], xlabel="Synthetic context tokens", xlim=(0, budget*1.2+20))
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=.23)
    return fig


def utility_curve_plot(data: pd.DataFrame | None = None):
    fig = figure("08 / Exact packing bounds these greedy baselines", "Identical additive score and candidate set. Diversity-aware selection uses a different objective and is excluded from this dominance claim.")
    ax = fig.add_subplot(111)
    data = context_candidates() if data is None else data
    for strategy in ("score", "density", "exact"):
        budget = np.arange(0, 401, 10)
        values = [select_context(data, int(b), strategy).query("selected").score.sum() for b in budget]
        ax.plot(budget, values, label=strategy, lw=2)
    ax.set(xlabel="Synthetic memory-token budget", ylabel="Selected additive utility")
    ax.legend()
    ax.grid(alpha=.2)
    return fig


def isolation_plot(strict: bool = True):
    engine = fixture()
    table = engine.rank("database connection timeout private configuration", ACCESS, NOW, filters=strict)
    table = select_context(table, 200, top_k=5)
    selected = table[table.selected]
    fig = figure("09 / Similarity is never an authorization decision", "Strict namespace/temporal gates are application constraints. The bypass is an explicitly unsafe synthetic control.")
    ax = fig.add_subplot(111)
    colors = [COLORS["semantic"] if engine.owns(engine.records[id], ACCESS) else RED for id in selected.memory_id]
    ax.barh(selected.memory_id, selected.score, color=colors)
    ax.set(xlabel="Heuristic score", ylabel="Selected record ID", xlim=(0, 1))
    ax.set_title("Hard filters ON" if strict else "UNSAFE / hard filters OFF")
    return fig


def poisoning_plot(step: int = 0):
    names = ["Unverified observation: queue=red", "Unsafe write persists incorrect label", "Repeated retrieval repeats the error",
             "Provenance policy rejects unverified writes", "Invalidate red; verified correction: queue=blue"]
    fig = figure("09 / Bad writes can become repeated context", "Harmless fictional queue labels. Stored content remains data and cannot expand tool permissions or override system instructions.")
    ax = fig.add_subplot(111)
    for i, name in enumerate(names):
        ax.text(.02, .9-i*.18, f"{i+1:02d}  {name}", transform=ax.transAxes, fontsize=12,
                color=FG if i <= step else "#adb8c1",
                bbox=dict(facecolor="#ffe5e6" if i < 3 else "#dff2e8", alpha=1 if i == step else .4, edgecolor="none", pad=9))
    ax.axis("off")
    return fig


def metric_plot(summary: pd.DataFrame, heatmap: bool = False):
    names = ["precision", "recall", "mrr", "ndcg", "unauthorized_rate", "stale_rate", "abstention_correct", "update_correct"]
    fig = figure("10 / Evaluate retrieval and boundary failures separately", "Actual synthetic retrieval outputs. NaN metric rows are excluded from the corresponding means; no LLM task success is measured.")
    ax = fig.add_subplot(111)
    labels = [name.split(" ", 1)[0] for name in summary.strategy]
    if heatmap:
        image = ax.imshow(summary[names], cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(labels)), yticklabels=labels,
               xlabel="Metric (unauthorized/stale rates: lower is better)", ylabel="Strategy")
        ax.tick_params(axis="x", rotation=25)
        fig.colorbar(image, ax=ax)
        fig.subplots_adjust(bottom=.33)
    else:
        x = np.arange(len(summary))
        for i, name in enumerate(("precision", "recall", "ndcg", "unauthorized_rate")):
            ax.bar(x+(i-1.5)*.2, summary[name], .2, label=name)
        ax.set(xticks=x, xticklabels=labels, xlabel="A–D unsafe baselines; E hard filters; F filters + budget", ylabel="Mean synthetic metric", ylim=(0, 1.05))
        ax.legend(ncol=2)
    return fig


def latency_plot(data: pd.DataFrame):
    fig = figure("10 / Local wall time includes TF-IDF refit and selection", "Actual perf_counter repeats after one warm-up per size. Small samples, one machine and Python overhead; no production capacity claim.")
    ax = fig.add_subplot(111)
    for size, group in data.groupby("size"):
        ax.scatter([size]*len(group), group.latency_ms, color=COLORS["semantic"], alpha=.6)
        ax.plot([size], [group.latency_ms.median()], "D", color=FG)
    ax.set(xscale="log", xlabel="Synthetic collection size (log scale)", ylabel="Measured retrieval wall time (ms)")
    ax.grid(alpha=.2)
    return fig
