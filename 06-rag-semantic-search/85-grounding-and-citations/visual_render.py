"""Bounded Matplotlib/Pillow exports and standalone offline Plotly pages."""

from __future__ import annotations

from datetime import date
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
import networkx as nx
import numpy as np
from plotly.offline import get_plotlyjs

from synthetic_data import ALL_CLAIMS, ALL_SOURCES, ASSOCIATED_SOURCE, BASE_CLAIMS, BASE_SOURCES
from visual_core import relation, temporal_resolution, threshold_metrics


COLORS = {"evidence": "#2868b2", "entailment": "#18835e", "contradiction": "#cb394b",
          "neutral": "#c97913", "verification": "#7955b5", "inactive": "#8995a5"}
METRICS = ("faithfulness", "citation_completeness", "citation_precision", "citation_validity",
           "risk_weighted_faithfulness")
METRIC_NAMES = ("Faithfulness", "Citation completeness", "Citation precision", "ID validity", "Weighted faithfulness")
GROUPS = {
    "semantic-space": (1, "Foundations: similarity in 3D", "Rotate, zoom and filter categories. Hover for original-space cosine and complete text.",
                       "Cosine is measured before SVD/PCA; the projection can distort distances. Labels are manual."),
    "similarity": (2, "Similarity versus entailment", "Switch heatmap type and claim. Compare lexical scores with independent manual labels.",
                   "Measured TF-IDF cosine is not a support probability. Optional NLI scores, if present, are uncalibrated local inference."),
    "attribution": (3, "Claim–evidence attribution", "Move the step slider through citation validation, repair and withholding.",
                    "Repairs use explicit labels, not an automatic semantic verifier. Positions remain stable."),
    "metrics": (4, "Grounding metrics", "Choose an intervention and inspect its numerators, denominators and retained claim coverage.",
                "Metrics aggregate annotations. Empty denominators are N/A, never automatically perfect."),
    "threshold": (5, "Verification thresholds", "Move the threshold; compare validation/test subsets and the confusion matrix.",
                  "All verifier scores are synthetically simulated. Risk = FP/(TP+FP); false acceptance = FP/(FP+TN)."),
    "temporal": (6, "Temporal grounding and source authority", "Change reference date and scope; compare raw similarity with eligible/winning versions.",
                 "Metadata filtering is deterministic. Equal-authority/version conflicts cause abstention, not semantic resolution."),
    "pipeline": (7, "Production RAG architecture", "Select a failure scenario and advance through the twelve stages.",
                 "Scripted architecture simulation: no LLM, production service, NLI or end-to-end retrieval system is executed here."),
    "evidence-removal": (8, "Retrieval failures", "Remove context and compare always-answer, supported-only and oracle recovery policies.",
                         "The authoritative KB stays fixed. Additional retrieval is an explicitly scripted oracle, not a measured retriever."),
    "risk-weighted": (9, "Risk-weighted evaluation", "Adjust illustrative business weights and compare equal unweighted scores.",
                      "Weights are hypothetical preferences. Financial/deadline hard gates remain independent of the aggregate score."),
}
FILES = {
    "semantic-space": ("01_semantic_space_3d.html", "01_semantic_space_rotation.gif", "01_semantic_space.png"),
    "similarity": ("02_similarity_vs_entailment.html", "02_similarity_heatmap.png", "02_entailment_heatmap.png"),
    "attribution": ("03_claim_evidence_graph.html", "03_claim_evidence_graph.gif", "03_claim_evidence_graph.png"),
    "metrics": ("04_grounding_metrics_dashboard.html", "04_grounding_metrics_evolution.gif", "04_grounding_metrics_comparison.png"),
    "threshold": ("05_threshold_dashboard.html", "05_verification_threshold.gif", "05_risk_coverage_curve.png"),
    "temporal": ("06_temporal_grounding.html", "06_temporal_grounding.gif", "06_source_conflict_resolution.png"),
    "pipeline": ("07_grounded_rag_pipeline.gif", "07_grounded_rag_architecture.png"),
    "evidence-removal": ("08_retrieval_failure_analysis.html", "08_evidence_removal.gif"),
    "risk-weighted": ("09_risk_weighted_faithfulness.html", "09_risk_weighted_faithfulness.png"),
}


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "figure.facecolor": "white", "axes.facecolor": "#f4f7fb",
                         "text.color": "#182b45", "axes.labelcolor": "#182b45",
                         "axes.spines.top": False, "axes.spines.right": False})


def caption(fig, title: str, note: str) -> None:
    fig.suptitle(title, x=.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(.06, .025, textwrap.fill(note, 137), fontsize=9, va="bottom", color="#44546c")


def fractions(snapshot: dict) -> list[str]:
    c = snapshot["report"]["counts"]
    w = snapshot["report"]["weighted_counts"]
    pairs = ((c["supported_claims"], c["claims"]), (c["sufficiently_cited_claims"], c["claims"]),
             (c["supporting_links"], c["citation_links"]), (c["valid_links"], c["citation_links"]),
             (w["supported_weight"], w["total_weight"]))
    return [f"{a:g}/{b:g}" if b else "N/A (0 denominator)" for a, b in pairs]


def draw_semantic(fig, data, angle=35):
    ax = fig.add_subplot(111, projection="3d")
    p = np.asarray(data["representations"]["projection"])
    n = len(ALL_SOURCES)
    ax.scatter(*p[:n].T, c=COLORS["evidence"], marker="o", s=85, label="Evidence", edgecolor="white")
    for label, marker in (("entailment", "D"), ("contradiction", "X"), ("neutral", "^")):
        indices = [i for i, c in enumerate(ALL_CLAIMS) if relation(c.claim_id, ASSOCIATED_SOURCE[c.claim_id]) == label]
        ax.scatter(*p[[n + i for i in indices]].T, c=COLORS[label], marker=marker, s=60, label=label.title())
    for i, claim in enumerate(ALL_CLAIMS):
        j = next(j for j, s in enumerate(ALL_SOURCES) if s.source_id == ASSOCIATED_SOURCE[claim.claim_id])
        ax.plot(*p[[j, n + i]].T, color=COLORS[relation(claim.claim_id, ALL_SOURCES[j].source_id)], alpha=.35, lw=1)
        ax.text(*p[n + i], claim.claim_id, fontsize=8)
    for i, source in enumerate(ALL_SOURCES):
        ax.text(*p[i], source.source_id, fontsize=9, fontweight="bold")
    for axis, values in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), p.T):
        lo, hi = values.min(), values.max()
        margin = max((hi - lo) * .12, .05)
        axis(lo - margin, hi + margin)
    ax.view_init(elev=24, azim=angle)
    ax.set(xlabel="Projection component 1", ylabel="Component 2", zlabel="Component 3")
    ax.legend(loc="upper left", fontsize=9)
    caption(fig, "01 · Similarity does not establish entailment", data["representations"]["method"]
            + ". Actual projected coordinates, no jitter; exact matches can overlap. Colors are manual relations; distances may be distorted.")
    fig.subplots_adjust(top=.86, bottom=.17, left=.02, right=.95)


def draw_heatmap(fig, data, categorical=False):
    ax = fig.add_subplot(111)
    reps = data["representations"]
    z = np.array([[{"neutral": 0, "contradiction": 1, "entailment": 2}[v] for v in row]
                  for row in reps["labels"]]) if categorical else np.asarray(reps["cosine"])
    image = ax.imshow(z, aspect="auto", vmin=0 if categorical or "TF-IDF" in reps["method"] else -1, vmax=2 if categorical else 1,
                      cmap=ListedColormap([COLORS["neutral"], COLORS["contradiction"], COLORS["entailment"]]) if categorical else "Blues")
    ax.set_xticks(range(len(ALL_SOURCES)), [s.source_id for s in ALL_SOURCES])
    ax.set_yticks(range(len(ALL_CLAIMS)), [c.claim_id + " · " + textwrap.shorten(c.text, 61) for c in ALL_CLAIMS], fontsize=8)
    for i in range(len(ALL_CLAIMS)):
        for j in range(len(ALL_SOURCES)):
            ax.text(j, i, ("N", "C", "E")[int(z[i, j])] if categorical else f"{z[i, j]:.2f}",
                    ha="center", va="center", fontsize=8, color="white" if categorical or z[i, j] > .6 else "#182b45")
    ax.set(xlabel="Evidence source", ylabel="Scripted candidate claim")
    if not categorical:
        fig.colorbar(image, ax=ax, label="Original-space cosine [0,1] for TF-IDF; no support probability")
    caption(fig, "02 · " + ("Manual logical relationships: E / C / N" if categorical else "Measured claim–evidence cosine"),
            "E = entailment, C = contradiction, N = unestablished/neutral in this synthetic fixture. These labels are independent of similarity.")
    fig.subplots_adjust(left=.46, right=.94, bottom=.18, top=.88)


def graph_layout() -> tuple[nx.Graph, dict]:
    graph = nx.Graph()
    nodes = [c.claim_id for c in BASE_CLAIMS] + ["S1", "S2", "S3", "S9"]
    graph.add_nodes_from(nodes)
    positions = {node: (0 if node.startswith("C") else 1, 3 - i % 4) for i, node in enumerate(nodes)}
    return graph, positions


def draw_graph(fig, data, step=5):
    ax = fig.add_subplot(111)
    state = data["attribution"][step]
    graph, positions = graph_layout()
    active = {c["claim_id"]: c for c in state["claims"]}
    for claim in BASE_CLAIMS:
        key = claim.claim_id
        ax.text(-.08, positions[key][1], textwrap.fill(key + " · " + claim.text, 38), ha="right", va="center", fontsize=9,
                color="#182b45" if key in active else COLORS["inactive"])
    claim_nodes = [c.claim_id for c in BASE_CLAIMS]
    nx.draw_networkx_nodes(graph, positions, nodelist=claim_nodes, ax=ax, node_shape="s", node_size=850,
                           node_color=[COLORS["inactive"] if c not in active else COLORS["contradiction"] if c == "C2" and step >= 5
                                       else COLORS["verification"] for c in claim_nodes])
    if step >= 1:
        nx.draw_networkx_nodes(graph, positions, nodelist=["S1", "S2", "S3"], node_color=COLORS["evidence"], node_size=850, ax=ax)
        nx.draw_networkx_nodes(graph, positions, nodelist=["S9"], node_shape="X", node_color="white", edgecolors=COLORS["contradiction"], node_size=850, ax=ax)
        for i, text in enumerate([s.text for s in BASE_SOURCES] + ["NONEXISTENT SOURCE; no document"]):
            ax.text(1.08, 3 - i, textwrap.fill(text, 35), va="center", fontsize=9)
    nx.draw_networkx_labels(graph, positions, labels={n: n for n in claim_nodes + (["S1", "S2", "S3", "S9"] if step >= 1 else [])},
                            ax=ax, font_size=10, font_color="white")
    if step >= 1:
        ax.text(1, 0, "S9", ha="center", va="center", color=COLORS["contradiction"], fontweight="bold")
    if step >= 2:
        edges = []
        for claim in state["claims"]:
            for source in set(claim["citations"]):
                supporting = source in data["baseline_judgments"][claim["claim_id"]]["supporting"]
                color = COLORS["inactive"] if step < 4 and source != "S9" else COLORS["entailment"] if supporting else COLORS["contradiction"]
                edges.append((claim["claim_id"], source, color, "dashed" if source == "S9" else "solid"))
        if step >= 4:
            for claim in state["claims"]:
                for source in data["baseline_judgments"][claim["claim_id"]]["supporting"]:
                    if source not in claim["citations"]:
                        edges.append((claim["claim_id"], source, COLORS["neutral"], "dashed"))
        for start, end, color, linestyle in edges:
            nx.draw_networkx_edges(graph, positions, edgelist=[(start, end)], edge_color=color,
                                   style=linestyle, width=2.5, ax=ax, node_size=850)
    ax.set(xlim=(-1.2, 2.1), ylim=(-.5, 3.5))
    ax.axis("off")
    caption(fig, f"03 · {step + 1}/10 · {state['name']}", state["note"]
            + " Green solid: supporting; red solid: wrong; orange dashed: missing support link; red dashed + X: nonexistent source.")
    fig.subplots_adjust(top=.85, bottom=.2, left=.03, right=.98)


def draw_metrics(fig, data, frame=0, comparison=False):
    if comparison:
        ax = fig.add_subplot(111)
        z = np.array([[s["report"]["metrics"][m] if s["report"]["metrics"][m] is not None else np.nan
                       for m in METRICS] for s in data["metrics"]])
        ax.imshow(z, vmin=0, vmax=1, aspect="auto", cmap="Purples")
        ax.set_xticks(range(5), [textwrap.fill(n, 17) for n in METRIC_NAMES], fontsize=9)
        ax.set_yticks(range(len(z)), [s["name"] for s in data["metrics"]])
        for i, row in enumerate(z):
            for j, value in enumerate(row):
                ax.text(j, i, "N/A" if np.isnan(value) else f"{fractions(data['metrics'][i])[j]} = {value:.0%}",
                        ha="center", va="center", fontsize=9, color="white" if value > .65 else "#182b45")
        fig.subplots_adjust(left=.25, right=.96, top=.87, bottom=.2)
        note = "Independent interventions from the same baseline. Weighted F doubles C2's illustrative weight. N/A means an empty denominator."
    else:
        ax = fig.add_subplot(111)
        state = data["metrics"][frame]
        values = [state["report"]["metrics"][m] for m in METRICS]
        bars = ax.bar(range(5), [0 if v is None else v for v in values], color=COLORS["verification"])
        for bar, value, fraction in zip(bars, values, fractions(state)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .04,
                    fraction.replace("N/A (0 denominator)", "N/A\n0 denominator")
                    + ("" if value is None else f"\n{value:.0%}"), ha="center", fontsize=11)
        ax.set_xticks(range(5), [textwrap.fill(n, 19) for n in METRIC_NAMES])
        ax.set(ylim=(0, 1.25), ylabel="Calculated score", title=state["name"])
        note = state["note"] + f" Retained baseline claim coverage: {state['answer_coverage']:.0%}. Labels are synthetic, not predicted."
        fig.subplots_adjust(left=.09, right=.97, top=.8, bottom=.24)
    caption(fig, "04 · Grounding and citation metrics", note)


def draw_threshold(fig, data, frame=.75, curves=False):
    fixture = data["verifier"]
    scores, truth = np.asarray(fixture["scores"]), np.asarray(fixture["supported"])
    ax, bx = fig.subplots(1, 2)
    rows = [threshold_metrics(scores, truth, float(t)) for t in np.linspace(0, 1, 101)]
    if curves:
        ax.plot([r["coverage"] for r in rows], [r["selective_risk"] for r in rows], color=COLORS["verification"], marker=".", ms=3)
        ax.set(xlabel="Coverage = accepted / candidates", ylabel="Selective risk = FP / accepted", ylim=(0, 1), xlim=(0, 1), title="Measured curve on simulated scores")
        bx.plot([r["threshold"] for r in rows], [r["coverage"] for r in rows], label="Coverage", color=COLORS["evidence"])
        bx.plot([r["threshold"] for r in rows], [r["selective_risk"] for r in rows], label="Selective risk", color=COLORS["contradiction"])
        bx.set(xlabel="Acceptance threshold (score ≥ threshold)", ylabel="Rate", ylim=(0, 1))
        bx.legend()
        note = "Synthetic imperfect verifier, seed 85. Empirical risk need not decrease monotonically; zero accepted claims makes risk undefined."
    else:
        for flag, color, name in ((True, COLORS["entailment"], "Supported"), (False, COLORS["contradiction"], "Unsupported")):
            ax.hist(scores[truth == flag], bins=np.linspace(0, 1, 16), color=color, alpha=.55, label=name)
        ax.axvline(frame, color=COLORS["verification"], lw=3, label=f"threshold {frame:.2f}")
        ax.set(xlim=(0, 1), ylim=(0, 25), xlabel="Simulated confidence", ylabel="Count", title="Overlapping distributions")
        ax.legend(fontsize=9)
        result = threshold_metrics(scores, truth, frame)
        matrix = [[result["tp"], result["fn"]], [result["fp"], result["tn"]]]
        bx.imshow(matrix, cmap="Purples", vmin=0, vmax=len(scores) / 2)
        for i in range(2):
            for j in range(2):
                bx.text(j, i, f"{(('TP','FN'),('FP','TN'))[i][j]}\n{matrix[i][j]}", ha="center", va="center", fontsize=16)
        bx.set_xticks([0, 1], ["Accept", "Withhold"])
        bx.set_yticks([0, 1], ["Supported", "Unsupported"])
        risk = "N/A" if result["selective_risk"] is None else f"{result['selective_risk']:.1%}"
        bx.set_title(f"Coverage {result['coverage']:.1%} · selective risk {risk}")
        note = "Simulated, not NLI inference. FP/(TP+FP) is selective risk; FP/(FP+TN) is false acceptance rate. Thresholds accept equality."
    caption(fig, "05 · Coverage and selective risk", note)
    fig.subplots_adjust(left=.08, right=.96, top=.82, bottom=.23, wspace=.35)


def draw_temporal(fig, data, frame="2026-01-01", conflict=False):
    ax = fig.add_subplot(111)
    if conflict:
        rows = []
        for when, scope in (("2023-12-31", "global"), ("2025-12-31", "global"),
                            ("2026-01-01", "global"), ("2026-01-01", "branch-A")):
            result = temporal_resolution(when, scope)
            rows.append([when, scope, ", ".join(result["selected"]) or "None", str(result["days"]), result["decision"]])
        table = ax.table(cellText=rows, colLabels=["As of", "Scope", "Winning sources", "Days", "Decision"],
                         cellLoc="left", loc="center", colWidths=[.13, .11, .22, .08, .46])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.6)
        ax.axis("off")
    else:
        from synthetic_data import POLICIES
        from matplotlib.dates import DateFormatter, date2num
        current = temporal_resolution(frame)
        for i, policy in enumerate(POLICIES):
            start = date.fromisoformat(policy.effective)
            end = date.fromisoformat(policy.until) if policy.until else date(2028, 12, 31)
            color = COLORS["entailment"] if policy.source_id in current["selected"] else COLORS["evidence"] if policy.source_id in current["eligible"] else COLORS["inactive"]
            ax.barh(i, date2num(end) - date2num(start), left=date2num(start), color=color, height=.45)
            ax.text(date2num(start) + 15, i, f"{policy.carryover_days} days · authority {policy.authority} · {policy.scope}", va="center", color="white", fontsize=9)
        ax.axvline(date2num(date.fromisoformat(frame)), color=COLORS["verification"], lw=2)
        ax.set_yticks(range(len(POLICIES)), [p.source_id for p in POLICIES])
        ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        ax.set(xlim=(date2num(date(2023, 1, 1)), date2num(date(2029, 1, 1))), xlabel="Policy validity [effective, until)", title=f"As of {frame} · global · {current['decision']} · days={current['days']}")
    caption(fig, "06 · Applicability before source selection", "Similarity alone ignores effective dates. Policy: filter date/scope, prefer authority then revision; conflicting winners cause abstention. Fictional metadata, not legal rules.")
    fig.subplots_adjust(left=.13, right=.97, top=.8, bottom=.25)


def pipeline_positions():
    return [(i % 4 if i // 4 % 2 == 0 else 3 - i % 4, 2 - i // 4) for i in range(12)]


def draw_pipeline(fig, data, frame=(0, 0)):
    ax = fig.add_subplot(111)
    scenario, stage = frame
    state = data["pipeline"][scenario]
    positions = pipeline_positions()
    for i, (x, y) in enumerate(positions):
        color = COLORS["contradiction"] if i in state["failures"] and i <= stage else COLORS["verification"] if i == stage else COLORS["evidence"] if i < stage else COLORS["inactive"]
        ax.text(x, y, textwrap.fill(f"{i+1}. {state['stages'][i]}", 21), ha="center", va="center", fontsize=9,
                color="white", bbox={"boxstyle": "round,pad=.65", "facecolor": color, "edgecolor": "white"})
        if i:
            prev = positions[i - 1]
            ax.annotate("", xy=(x, y), xytext=prev, arrowprops={"arrowstyle": "->", "color": "#bbc5d3", "shrinkA": 60, "shrinkB": 60}, zorder=0)
    ax.set(xlim=(-.65, 3.65), ylim=(-.65, 2.65))
    ax.axis("off")
    caption(fig, f"07 · {state['name']} · stage {stage + 1}/12", state["origin"] + ". " + state["note"] + f"; final decision: {state['decision']}. Snapshot references are calculated for retained claims.")
    fig.subplots_adjust(top=.82, bottom=.23, left=.03, right=.97)


def draw_removal(fig, data, frame=0):
    ax, bx = fig.subplots(1, 2)
    block = data["removal"][frame * 3:frame * 3 + 3]
    initial = block[0]["initial_context"]
    for i, source in enumerate(BASE_SOURCES):
        ax.barh(2 - i, 1, color=COLORS["evidence"] if source.source_id in initial else COLORS["inactive"])
        ax.text(.05, 2 - i, source.source_id + (" available" if source.source_id in initial else " removed"), color="white", va="center")
    ax.set(xlim=(0, 1), ylim=(-.8, 2.8), title=f"Initial required-source recall = {block[0]['retrieval_recall']:.0%}")
    ax.set_xticks([])
    ax.set_yticks([])
    metrics = ["faithfulness", "citation_completeness", "citation_validity"]
    for j, key in enumerate(metrics):
        vals = [s["report"]["metrics"][key] for s in block]
        bx.bar(np.arange(3) + (j - 1) * .22, [0 if v is None else v for v in vals], width=.22, label=key.replace("citation_", ""))
        for i, v in enumerate(vals):
            if v is None:
                bx.text(i + (j - 1) * .22, .03, "N/A", rotation=90, ha="center", fontsize=8)
    bx.set_xticks(range(3), ["Always\nanswer", "Supported\nonly", "Oracle\nrecovery"])
    bx.set(ylim=(0, 1.22), ylabel="Calculated metric", title="Returned-answer metrics; N/A ≠ perfect")
    bx.legend(fontsize=8)
    details = "; ".join(f"{s['name']}: coverage {s['answer_coverage']:.0%}, unsupported {s['unsupported_claims']}" for s in block)
    caption(fig, "08 · A correct fact may lack retrieved support", details + ". Authoritative KB unchanged; recovery is scripted oracle access, not measured retrieval.")
    fig.subplots_adjust(left=.06, right=.97, top=.8, bottom=.28, wspace=.27)


def draw_risk(fig, data):
    from synthetic_data import RISK_CATEGORIES, RISK_SUPPORT, RISK_WEIGHTS
    from visual_core import weighted_faithfulness
    ax, bx = fig.subplots(1, 2)
    names = list(RISK_SUPPORT)[:2]
    x = np.arange(5)
    for j, name in enumerate(names):
        flags = RISK_SUPPORT[name]
        ax.bar(x + (j - .5) * .32, [w * int(f) for w, f in zip(RISK_WEIGHTS, flags)], width=.32, label=name)
    ax.set_xticks(x, [textwrap.fill(t, 13) for t in RISK_CATEGORIES], fontsize=8)
    ax.set(ylabel="Supported illustrative weight", ylim=(0, 12))
    ax.legend(fontsize=8)
    for j, name in enumerate(names):
        flags = RISK_SUPPORT[name]
        vals = [sum(flags) / len(flags), weighted_faithfulness(flags, RISK_WEIGHTS)]
        bx.bar(np.array([0, 1]) + (j - .5) * .32, vals, width=.32, label=name)
        for k, v in enumerate(vals):
            bx.text(k + (j - .5) * .32, v + .03, f"{v:.1%}", ha="center", fontsize=10)
    bx.set_xticks([0, 1], ["Unweighted", "Risk weighted"])
    bx.set(ylim=(0, 1.2), ylabel="Faithfulness")
    caption(fig, "09 · Equal ordinary scores can hide different critical failures", "Illustrative weights [1,3,8,5,10]. Both answers support 4/5 claims. An unsupported financial amount or regulatory deadline fails a hard gate regardless of the average.")
    fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.26, wspace=.3)


def save_png(path: Path, draw, *args, **kwargs) -> None:
    style()
    fig = plt.figure(figsize=(12, 6.7))
    try:
        draw(fig, *args, **kwargs)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def save_gif(path: Path, draw, data: dict, frames: list, fps: float = 1) -> None:
    style()
    fig = plt.figure(figsize=(10, 5.6), dpi=95)
    def update(frame):
        fig.clear()
        draw(fig, data, frame)
        return []
    try:
        animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, repeat=True, cache_frame_data=False)
        animation.save(path, writer=PillowWriter(fps=fps), dpi=95)
    finally:
        plt.close(fig)


def html_page(kind: str, data: dict, bundle: str) -> str:
    _, title, interaction, limitation = GROUPS[kind]
    if kind == "similarity":
        method = data["representations"]["method"].split(" / ")[0]
        limitation = limitation.replace("Measured TF-IDF cosine", f"Measured {method} cosine")
    controls = {
        "semantic-space": '<label>Category <select id="category"><option value="all">All categories</option><option>evidence</option><option>entailment</option><option>contradiction</option><option>neutral</option></select></label>',
        "similarity": '<label>Heatmap <select id="heatmap"><option value="cosine">Measured cosine</option><option value="labels">Manual relationships</option></select></label><label>Claim <select id="claim">' + ''.join(f'<option>{c.claim_id}</option>' for c in ALL_CLAIMS) + '</select></label>',
        "attribution": '<label>Attribution step <input id="step" type="range" min="0" max="9" value="0" step="1"></label>',
        "metrics": '<label>Intervention <select id="scenario">' + ''.join(f'<option value="{i}">{html.escape(s["name"])}</option>' for i, s in enumerate(data["metrics"])) + '</select></label>',
        "threshold": '<label>Acceptance threshold <input id="threshold" type="range" min="0" max="1" value="0.75" step="0.01"></label><label>Evaluation subset <select id="split"><option>all</option><option>validation</option><option>test</option></select></label><label>Three-class entailment threshold <input id="entailment" type="number" min="0.51" max="1" step="0.01" value="0.75"></label><label>Three-class contradiction threshold <input id="contradiction" type="number" min="0.51" max="1" step="0.01" value="0.75"></label>',
        "temporal": '<label>Reference date <input id="date" type="date" min="2023-01-01" max="2028-12-31" value="2026-01-01"></label><label>Applicability scope <select id="scope"><option>global</option><option>branch-A</option></select></label>',
        "pipeline": '<label>Pipeline scenario <select id="scenario">' + ''.join(f'<option value="{i}">{s["name"]}</option>' for i, s in enumerate(data["pipeline"])) + '</select></label><label>Pipeline stage <input id="stage" type="range" min="0" max="11" value="0"></label>',
        "evidence-removal": '<label>Context removal step <input id="level" type="range" min="0" max="3" step="1" value="0"></label><label>Answer policy <select id="policy"><option value="0">Always answer</option><option value="1">Sufficient evidence only</option><option value="2">Retrieve again then abstain</option></select></label>',
        "risk-weighted": '<label>Answer scenario <select id="riskScenario">' + ''.join(f'<option>{html.escape(s)}</option>' for s in data["risk"]["support"]) + '</select></label>' + ''.join(f'<label>{html.escape(name)} weight <input class="riskWeight" id="weight{i}" type="number" min="0" max="100" step="1" value="{weight}"></label>' for i, (name, weight) in enumerate(zip(data["risk"]["categories"], data["risk"]["weights"]))),
    }[kind]
    payload = json.dumps({"kind": kind, "data": data}, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    script = Path(__file__).with_name("visual_controls.js").read_text(encoding="utf-8")
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Day 85 · {title}</title><style>{css()}</style></head><body><main>
<nav><a href="index.html">← All experiments</a></nav><h1>{title}</h1>
<p>{interaction}</p><p class="notice">{limitation} All policy text is fictional. Interpretation: author review required.</p>
<section class="controls" aria-label="Experiment controls">{controls}</section>
<p id="status" role="status">Preparing calculated views…</p><div id="chart" class="chart"></div><div id="aux" class="chart"></div><div id="extra" class="chart"></div>
<details open><summary>Calculated values, decisions and evidence</summary><pre id="detail"></pre></details>
<noscript>Enable JavaScript to use the local interactive controls.</noscript></main>
<script>{bundle}</script><script id="lab-data" type="application/json">{payload}</script><script>{script}</script></body></html>'''


def css() -> str:
    return """body{margin:0;background:#f3f6fb;color:#182b45;font:16px/1.55 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:28px}h1{font-size:29px;line-height:1.2}a{color:#2868b2}.notice{background:#fff6e7;border-left:4px solid #c97913;padding:12px}.controls{display:flex;flex-wrap:wrap;gap:16px;background:white;padding:18px;border-radius:8px}label{display:flex;flex-direction:column;gap:5px;font-size:14px;font-weight:600}input,select{padding:8px;font:inherit;max-width:300px}input[type=range]{width:240px}.chart{background:white;border-radius:8px;margin-top:16px;min-height:40px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:18px;font-size:13px}.card{background:white;padding:22px;margin:18px 0;border-radius:8px}.artifacts{display:flex;flex-wrap:wrap;gap:15px}.badge{color:#7955b5;font-weight:600}img{max-width:100%;height:auto}#status{font-weight:600}summary{cursor:pointer}button{font:inherit;padding:8px}*:focus-visible{outline:3px solid #7955b5;outline-offset:3px}"""


def write_index(folder: Path, experiments: list[str], artifacts: list[str], smoke: bool) -> None:
    cards = []
    available = set(artifacts)
    for kind in experiments:
        number, title, interaction, limitation = GROUPS[kind]
        links = ''.join(f'<a href="{name}">{html.escape(name)}</a>' for name in FILES[kind] if name in available)
        if kind == "pipeline":
            links += '<a href="07_pipeline_interactive.html">Interactive pipeline explorer</a>'
        math = {
            "semantic-space": "Cosine = dot(u,v)/(norm(u) norm(v)); projection = TruncatedSVD or PCA.",
            "similarity": "Continuous cosine versus categorical entailment/contradiction/neutral judgments.",
            "attribution": "Bipartite claim-to-source edges: ID resolution and independently annotated support.",
            "metrics": "Faithfulness = supported claims/all claims; citation precision = useful links/all links.",
            "threshold": "Coverage = (TP+FP)/N; risk = FP/(TP+FP); false acceptance = FP/(FP+TN).",
            "temporal": "Eligibility: effective ≤ reference date < until; priority: authority, then revision.",
            "pipeline": "Sequential evidence/validation gates; final retained claims and exact snapshot references.",
            "evidence-removal": "Recall = retrieved required sources/all required sources; answer coverage = retained baseline claims/4.",
            "risk-weighted": "Weighted faithfulness = sum(weight × support)/sum(weight); critical failures counted separately.",
        }[kind]
        cards.append(f'<article class="card"><h2>{number:02d} · {title}</h2><p>{interaction}</p><p><strong>Mathematical concept:</strong> {math}</p><p>{limitation}</p><p class="badge">{origin(kind)}</p><div class="artifacts">{links}</div></article>')
    (folder / "index.html").write_text(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 85 · Grounding learning lab</title><style>{css()}</style></head><body><main><h1>Grounding and Citations · Visual Learning Lab</h1><p>Inspect how evidence, claims, attribution and verification decisions interact. Each page works offline; no server or API key is required.</p><p class="notice">Synthetic policies and AI-assisted manual labels. {'SMOKE RUN: animations have reduced frames.' if smoke else 'Full core export.'} No production RAG or LLM execution. Interpretations require author review.</p>{''.join(cards)}</main></body></html>''', encoding="utf-8")


def origin(kind: str) -> str:
    return {"semantic-space": "Measured representation · manual logical labels",
            "similarity": "Measured cosine · manual labels · optional real local NLI",
            "attribution": "Scripted repairs · calculated metrics · manual support",
            "metrics": "Analytically calculated from explicit claim/citation structures",
            "threshold": "Synthetic confidence simulation · calculated confusion counts",
            "temporal": "Synthetic version metadata · measured lexical retrieval · deterministic filtering",
            "pipeline": "Scripted generation/decomposition/verification architecture simulation",
            "evidence-removal": "Calculated annotation-based metrics · scripted policy and oracle recovery",
            "risk-weighted": "Illustrative business weights · calculated weighted averages"}[kind]


def generate(folder: Path, data: dict, experiments: list[str], no_gif=False, smoke=False) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    bundle = get_plotlyjs()
    artifacts = []
    for kind in experiments:
        print(f"Exporting {kind}…", flush=True)
        paths = FILES[kind]
        for name in paths:
            path = folder / name
            if name.endswith(".html"):
                path.write_text(html_page(kind, data, bundle), encoding="utf-8")
            elif name.endswith(".gif"):
                if no_gif:
                    continue
                frames, draw = {
                    "semantic-space": (list(np.linspace(0, 340, 18)), draw_semantic),
                    "attribution": (list(range(10)), draw_graph),
                    "metrics": (list(range(len(data["metrics"]))), draw_metrics),
                    "threshold": (list(np.linspace(0, 1, 21)), draw_threshold),
                    "temporal": (["2023-12-31", "2024-01-01", "2025-12-31", "2026-01-01", "2026-06-01"], draw_temporal),
                    "pipeline": ([(i, j) for i in range(len(data["pipeline"])) for j in range(12)], draw_pipeline),
                    "evidence-removal": (list(range(4)), draw_removal),
                }[kind]
                if smoke:
                    frames = [frames[i] for i in sorted(set((0, len(frames) // 2, len(frames) - 1)))][:3]
                save_gif(path, draw, data, frames, fps=1 if kind != "pipeline" else 1.5)
            else:
                if kind == "semantic-space":
                    save_png(path, draw_semantic, data)
                elif kind == "similarity":
                    save_png(path, draw_heatmap, data, categorical="entailment" in name)
                elif kind == "attribution":
                    save_png(path, draw_graph, data)
                elif kind == "metrics":
                    save_png(path, draw_metrics, data, comparison=True)
                elif kind == "threshold":
                    save_png(path, draw_threshold, data, curves=True)
                elif kind == "temporal":
                    save_png(path, draw_temporal, data, conflict=True)
                elif kind == "pipeline":
                    save_png(path, draw_pipeline, data, frame=(3, 11))
                elif kind == "risk-weighted":
                    save_png(path, draw_risk, data)
            artifacts.append(name)
        if kind == "pipeline":
            name = "07_pipeline_interactive.html"
            (folder / name).write_text(html_page(kind, data, bundle), encoding="utf-8")
            artifacts.append(name)
    write_index(folder, experiments, artifacts, smoke)
    return ["index.html", *artifacts]
