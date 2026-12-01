"""Bounded mechanism animations, scientific figures and offline HTML explorers."""

from __future__ import annotations

import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from plotly.offline import get_plotlyjs

from from_scratch import context_precision, precision_at_k
from visual_core import METRICS, NAMES, aggregates, calibrate, composition, geometry, metrics_for

COLORS = {"retrieval": "#2563a6", "supported": "#087f72", "generation": "#7951b0",
          "contradicted": "#c43c50", "insufficient": "#ce791c", "neutral": "#8993a2", "ink": "#203049"}
GROUPS = {
    "pipeline": ("RAG evaluation pipeline", "Which stage exposes each scripted failure?", "Scripted stages; no LLM or automatic claim extraction."),
    "faithfulness": ("Faithfulness and atomic grounding", "How do unsupported additions change the claim denominator?", "Explicit support labels; source truth is a separate reference."),
    "relevance": ("Answer relevance in 3D", "How do angle and wording affect reverse-question similarity?", "Controlled vectors and measured lexical proxy; no semantic evaluator."),
    "precision": ("Context precision and reranking", "What changes when the same documents move?", "Relevant-item normalization can mask missing evidence."),
    "recall": ("Evidence coverage", "Why can document recall disagree with claim recall?", "Equivalent evidence is explicitly annotated; no inference engine."),
    "retrieval": ("Retrieval depth and top-K", "When does additional context become pure noise?", "Token lengths are assigned synthetic counts; price is hypothetical."),
    "completeness": ("Faithfulness versus completeness", "Can grounded answers omit almost everything?", "Ten reference claims; no automatic semantic claim alignment."),
    "diagnosis": ("Failure diagnosis", "Which metric patterns suggest the next inspection?", "Patterns suggest plausible causes; they do not establish causality."),
    "space": ("Multidimensional quality", "What failures can a high aggregate conceal?", "Custom aggregates and illustrative gates are not standard metrics."),
    "golden_dataset": ("Golden dataset coverage", "How do category mix and split groups affect evaluation?", "168 synthetic cases; template variety does not prove representativeness."),
    "statistics": ("Uncertainty and hidden failures", "Can similar averages conceal category regressions?", "Paired bootstrap describes this synthetic fixture, not a population claim."),
    "evaluator": ("Evaluating the evaluator", "How do controlled judge errors distort apparent quality?", "Hypothetical reference labels and predictions; no humans or LLM judge ran."),
    "gates": ("Regression quality gates", "Can improved averages coexist with a critical regression?", "Simulated release decisions; thresholds need domain validation."),
}
FILES = {
    "pipeline": ("rag_evaluation_pipeline.gif", "rag_evaluation_pipeline.png", "rag_pipeline_interactive.html"),
    "faithfulness": ("faithfulness_claim_grounding.gif", "faithfulness_degradation.png", "faithfulness_interactive.html"),
    "relevance": ("answer_relevance_cosine.gif", "answer_relevance_comparison.png", "answer_relevance_3d.html"),
    "precision": ("context_precision_reranking.gif", "context_precision_comparison.png", "context_precision_interactive.html"),
    "recall": ("context_recall_coverage.gif", "document_vs_claim_recall.png", "context_recall_interactive.html"),
    "retrieval": ("top_k_tradeoff.gif", "precision_recall_tradeoff.png", "retrieval_depth_interactive.html"),
    "completeness": ("faithfulness_vs_completeness.gif", "faithfulness_completeness.png", "faithfulness_completeness_space.html"),
    "diagnosis": ("rag_failure_comparison.gif", "rag_failure_diagnosis_heatmap.png", "rag_metric_profiles.html"),
    "space": ("composite_metric_limitations.png", "rag_evaluation_3d_space.html", "rag_quality_surface_3d.html"),
    "golden_dataset": ("golden_dataset_evolution.gif", "golden_dataset_coverage.png", "golden_dataset_dashboard.html"),
    "statistics": ("evaluation_uncertainty.gif", "aggregate_metrics_hidden_failures.png", "paired_bootstrap_comparison.html"),
    "evaluator": ("evaluator_bias_simulation.gif", "evaluator_confusion_matrix.png", "evaluator_calibration.html"),
    "gates": ("rag_regression_quality_gates.gif", "quality_gate_summary.png", "release_comparison_dashboard.html"),
}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
                         "axes.facecolor": "#f3f6fa", "text.color": COLORS["ink"], "axes.labelcolor": COLORS["ink"],
                         "axes.spines.top": False, "axes.spines.right": False})


def caption(fig, title, note):
    fig.suptitle(title, x=.06, y=.98, ha="left", fontsize=17, fontweight="bold")
    fig.text(.06, .025, textwrap.fill(note, 135), fontsize=9, va="bottom", color="#44546a")
    fig.subplots_adjust(left=.09, right=.95, bottom=.19, top=.86, wspace=.35, hspace=.5)


def fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def bars(ax, labels, values, title):
    positions = np.arange(len(labels))
    actual = [0 if value is None else value for value in values]
    ax.barh(positions, actual, color=[COLORS["retrieval"] if i < 2 else COLORS["generation"] for i in positions])
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 1.13)
    for i, value in enumerate(values):
        ax.text(actual[i] + .02, i, fmt(value), va="center", fontsize=9)
    ax.set(xlabel="Computed score (N/A = undefined)", title=title)
    ax.invert_yaxis()


def pipeline(fig, data, frame=0):
    names = ["reranked", "missing_evidence", "baseline", "unsupported_addition", "incomplete_answer", "relevant_contradiction", "faithful_to_archive"]
    row = next(row for row in data["rows"] if row["scenario_id"] == names[(frame // 7) % 7])
    stage = frame % 7
    ax = fig.add_subplot(121)
    ax.set(xlim=(0, 10), ylim=(-.3, 7.5)); ax.axis("off")
    stages = ["Question", "Query processing", "Retriever", "Retrieved context", "LLM generator (scripted)", "Answer + atomic claims", "Evaluation engine"]
    for i, name in enumerate(stages):
        color = COLORS["retrieval"] if i <= 3 else COLORS["generation"]
        y = 6.5 - i
        ax.add_patch(FancyBboxPatch((.4, y), 8.6, .62, boxstyle="round,pad=.05", facecolor=color if i == stage else "#e4eaf1", edgecolor=color))
        ax.text(4.7, y + .31, name, ha="center", va="center", fontsize=10, color="white" if i == stage else COLORS["ink"])
        if i < 6:
            ax.annotate("", (4.7, y - .32), (4.7, y - .04), arrowprops={"arrowstyle": "->", "color": COLORS["neutral"]})
    ax.scatter([.1], [6.81-stage], s=180, marker=">", color=COLORS["insufficient"], zorder=10)
    ax.set_title(row["scenario_id"].replace("_", " "))
    second = fig.add_subplot(122)
    case = data["cases"][row["question_id"]]
    if stage == 6:
        bars(second, list(NAMES), [row["metrics"].get(key) for key in METRICS], "Annotation-derived diagnostics")
    else:
        second.axis("off")
        second.set_title(stages[stage] + " · inspect the mechanism")
        if stage == 0:
            second.text(.03,.8,textwrap.fill(case["question"],36),fontsize=12,va="top")
            second.text(.03,.28,"Question is synthetic.\nRequired facts: " + ", ".join(case["reference_claims"]),fontsize=11)
        elif stage == 1:
            tokens = case["question"].lower().split()
            second.text(.03,.82,"Lowercase token preview",fontsize=13,weight="bold")
            second.text(.03,.68,textwrap.fill(" | ".join(tokens),55),fontsize=11,va="top")
            second.text(.03,.2,"Preview only: ranking is explicitly scripted,\nnot produced by a measured retriever.",fontsize=11)
        elif stage in (2,3):
            candidates = row["retrieved_ids"] + [key for key in case["documents"] if key not in row["retrieved_ids"]]
            selected = candidates if stage == 2 else row["retrieved_ids"]
            for i, doc_id in enumerate(selected):
                is_relevant = doc_id in case["relevant_document_ids"]
                label = (f"{i+1}. {doc_id} · " + ("RELEVANT" if is_relevant else "NOISE / STALE"))
                second.text(.03,.92-i*.13,label,fontsize=10,color=COLORS["supported"] if is_relevant else COLORS["neutral"],weight="bold")
                second.text(.03,.87-i*.13,textwrap.shorten(case["documents"][doc_id]["text"],65),fontsize=8)
            if stage == 3:
                second.text(.03,.12,f"CP={fmt(row['metrics']['context_precision'])}\nClaim recall={fmt(row['metrics']['context_recall_claims'])}",fontsize=12)
        elif stage == 4:
            second.text(.03,.82,"SCRIPTED answer; no model call",fontsize=12,weight="bold")
            second.text(.03,.65,textwrap.fill(row["answer"],42),fontsize=11,va="top")
        else:
            for i, (claim, label) in enumerate(zip(row["claim_ids"],row["claim_labels"])):
                second.text(.03,.9-i*.22,f"{claim} · {label.upper()}",color=COLORS.get(label,COLORS["neutral"]),fontsize=11,weight="bold")
                second.text(.03,.83-i*.22,textwrap.fill(data["claims"][claim],55),fontsize=10,va="top")
            missing = set(case["reference_claims"]) - set(row["claim_ids"])
            second.text(.03,.12,"Missing required: " + (", ".join(sorted(missing)) or "none"),fontsize=11,color=COLORS["insufficient"])
    details = f"Retrieved: {', '.join(row['retrieved_ids']) or 'none'} | Claims: {', '.join(row['claim_ids']) or 'none'}. {row['diagnosis']}"
    caption(fig, "01 · Follow evidence, then inspect the answer", details + " Animated token denotes scripted progression, not execution of an LLM.")


def grounding(fig, data, frame=0):
    unsupported = min(frame, 6)
    ax = fig.add_subplot(121); ax.set(xlim=(0, 10), ylim=(-1, 9)); ax.axis("off")
    for i, text in enumerate(("D1: three remote days", "D2: manager approval")):
        ax.text(.1, 7 - i, text, bbox={"boxstyle": "round,pad=.4", "fc": "#e6f4f0", "ec": COLORS["supported"]}, fontsize=10)
        ax.annotate("", (5.2, 7 - i), (4, 7 - i), arrowprops={"arrowstyle": "->", "color": COLORS["supported"]})
    labels = ["SUPPORTED: three days", "SUPPORTED: approval"] + [f"{'CONTRADICTED' if i % 2 else 'INSUFFICIENT'}: extra {i + 1}" for i in range(unsupported)]
    for i, text in enumerate(labels):
        color = COLORS["supported"] if i < 2 else COLORS["contradicted"] if i % 2 else COLORS["insufficient"]
        ax.text(5.3, 7 - i, text, fontsize=9, color=color, va="center")
    ax.text(.1, .4, "Required facts present: 2 / 2\nOmission controls: interactive page", fontsize=9,
            bbox={"fc": "white", "ec": COLORS["neutral"], "linestyle": "--"})
    curve = fig.add_subplot(122)
    xs = list(range(7)); ys = [composition(2, 0, u)["faithfulness"] for u in xs]
    curve.plot(xs, ys, "o-", color=COLORS["generation"], label="S = 2 fixed supported claims")
    curve.scatter([unsupported], [ys[unsupported]], s=180, marker="D", color=COLORS["contradicted"], zorder=5)
    curve.set(xlabel="U = unsupported generated claims", ylabel="Faithfulness", ylim=(0, 1.08),
              title=f"F = S / (S + U) = 2 / {2 + unsupported} = {ys[unsupported]:.3f}")
    curve.legend(fontsize=8)
    caption(fig, "02 · Each extra unsupported claim changes the denominator", "Explicit labels distinguish contradiction from insufficient evidence. Archived-source control: F = 1, authoritative claim correctness = 0. No similarity-as-entailment.")


def relevance(fig, data, frame=0):
    angle = frame * 15
    ax = fig.add_subplot(121, projection="3d")
    values = geometry(angle, 3)
    for vector, color in [(values["original"], COLORS["retrieval"]), *[(v, COLORS["generation"]) for v in values["vectors"]]]:
        ax.quiver(0, 0, 0, *vector, color=color, arrow_length_ratio=.1)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel="X", ylabel="Y", zlabel="Z", title=f"Known geometry: {angle}°; cosine {values['mean']:.3f}")
    ax.view_init(20, 35)
    other = fig.add_subplot(122)
    rows = data["relevance"]["rows"]
    bars(other, [row["name"] for row in rows], [row["mean"] for row in rows], "Measured TF-IDF reverse-question proxy")
    caption(fig, "03 · Directional similarity does not verify a fact", "Mode A: constructed unit vectors; AR = mean cosine. Mode B: original-space TF-IDF over manual reverse questions. Correct and incorrect answers deliberately share reverse questions; no LLM ran.")


def precision(fig, data, frame=0):
    rankings = [[0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0], [1, 1, 0, 1, 0, 0], [1, 1, 1, 0, 0, 0]]
    labels = rankings[min(frame, 4)]
    ax = fig.add_subplot(121)
    relevant, noise = iter(["D1", "D2", "D3"]), iter(["D6", "D7", "D8"])
    ids = [next(relevant) if flag else next(noise) for flag in labels]
    positions = np.arange(6)
    ax.bar(positions, [1] * 6, color=[COLORS["supported"] if v else COLORS["neutral"] for v in labels], hatch="/")
    hits = 0
    for i, flag in enumerate(labels):
        hits += flag
        ax.text(i, .7, f"{ids[i]}\n{'R' if flag else 'N'}", ha="center", color="white", fontsize=11)
        ax.text(i, .12, f"+{hits}/{i+1}" if flag else "+0", ha="center", color="white", fontsize=9)
    ax.set_xticks(positions, range(1, 7)); ax.set_yticks([])
    ax.set(xlabel="Retrieval position; R = relevant; N = noise", title="Same six IDs, changing order")
    second = fig.add_subplot(122)
    bars(second, ["P@6", "CP@6", "ID recall (3 of 5)"], [precision_at_k(labels), context_precision(labels), 3/5], "Numerator contributions shown inside cards")
    caption(fig, "04 · Reranking changes early precision, not coverage", "CP = sum(P@i × relevance_i) / retrieved relevant items. All stages retain three relevant and three irrelevant IDs. Two additional gold IDs remain missing; CP can reach 1 while recall stays 0.6.")


def recall(fig, data, frame=0):
    fixture = data["retrieval"]
    order = ["D5", "D6", "D3", "D4", "D1", "D2"]
    selected = order[:min(frame + 1, 6)]
    metrics = metrics_for(fixture, selected, [])
    ax = fig.add_subplot(121)
    matrix = np.array([[int(claim in doc["supports"]) for claim in fixture["reference_claims"]] for doc in fixture["documents"].values()])
    ax.imshow(matrix, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), fixture["reference_claims"])
    ax.set_yticks(range(10), [f"{'[x]' if doc in selected else '[ ]'} {doc}" for doc in fixture["documents"]])
    ax.set(xlabel="Required facts", ylabel="Document; [x] means retrieved", title="D5 duplicates facts f1 + f2")
    second = fig.add_subplot(122)
    bars(second, ["ID recall", "Claim recall"], [metrics["context_recall_ids"], metrics["context_recall_claims"]], "Same selected context, different denominators")
    caption(fig, "05 · Recover facts without requiring every redundant source", f"Selected IDs: {', '.join(selected)}. ID recall divides by 5 relevant documents; claim recall divides by 4 facts. Matrix entries are explicit support annotations.")


def depth(fig, data, frame=0):
    k = min(frame, 10)
    rows = data["depth"]
    ax = fig.add_subplot(121)
    for key, label, color, marker in [("precision_at_k", "P@K", COLORS["neutral"], "o"), ("context_precision", "CP@K", COLORS["retrieval"], "s"), ("context_recall_claims", "Claim recall", COLORS["supported"], "^")]:
        ax.plot(range(k + 1), [np.nan if row[key] is None else row[key] for row in rows[:k + 1]], marker=marker, label=label, color=color)
    ax.set(xlim=(0, 10), ylim=(0, 1.08), xlabel="K (nested retrieval prefix)", ylabel="Computed metric", title="Evidence saturates before context stops growing")
    ax.legend(fontsize=8)
    other = fig.add_subplot(122)
    other.plot(range(k+1), [r["retrieved_tokens"] for r in rows[:k+1]], "o-", color=COLORS["insufficient"], label="Assigned synthetic token counts")
    other.set(xlim=(0,10), ylim=(0, rows[-1]["retrieved_tokens"] * 1.1), xlabel="K", ylabel="Synthetic tokens", title=f"K={k}; noise documents={rows[k]['irrelevant_documents']}")
    other.legend(fontsize=8)
    caption(fig, "06 · More context can add only noise and consumption", "Fixed ranking and labels. No generator, tokenizer, cloud timing or pricing measurement. Nested-set recall is nondecreasing; precision and answer quality have no such guarantee.")


def completeness(fig, data, frame=0):
    # First shorten a faithful answer, then add required and unsupported claims together.
    current = composition(max(1, 10-frame), 0, 0) if frame < 10 else composition(min(10, frame-9), 0, min(10, frame-9))
    ax = fig.add_subplot(121)
    points = [r for r in data["composition"] if r["faithfulness"] is not None]
    scatter = ax.scatter([r["completeness"] for r in points], [r["faithfulness"] for r in points], c=[r["unsupported_rate"] for r in points], s=[15+3*r["claims"] for r in points], cmap="magma_r", vmin=0, vmax=1, alpha=.6)
    ax.scatter(current["completeness"], current["faithfulness"], s=220, marker="*", c=COLORS["supported"], edgecolors="black", label="Animated answer")
    ax.set(xlim=(-.04,1.04), ylim=(-.04,1.06), xlabel="Completeness: required present / 10", ylabel="Faithfulness: supported / generated")
    ax.legend(fontsize=8); fig.colorbar(scatter, ax=ax, shrink=.7, label="Unsupported rate")
    other = fig.add_subplot(122)
    bars(other, ["Faithfulness", "Completeness", "Unsupported rate"], [current["faithfulness"], current["completeness"], current["unsupported_rate"]], f"Generated claims: {current['claims']}")
    caption(fig, "07 · A shorter grounded answer can omit the essential facts", "First: supported claims removed, F stays 1. Then: required facts and unsupported additions grow together. Marker size = generated claim count. Supported unrelated facts can yield F=1 with completeness=0.")


def diagnosis(fig, data, frame=0):
    rows = [row for row in data["rows"] if row["scenario_id"] not in ("correct_abstention", "false_refusal", "unsupported_bonus")]
    ax = fig.add_subplot(111)
    matrix = np.asarray([[np.nan if row["metrics"].get(key) is None else row["metrics"][key] for key in METRICS] for row in rows])
    ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(NAMES)), [name.replace(" ", "\n") for name in NAMES], fontsize=9)
    ax.set_yticks(range(len(rows)), [r["scenario_id"].replace("_", " ") for r in rows], fontsize=9)
    for i in range(len(rows)):
        for j in range(len(METRICS)):
            ax.text(j, i, fmt(matrix[i,j]), ha="center", va="center", color="white" if matrix[i,j] > .6 else COLORS["ink"], fontsize=9)
    selected = frame % len(rows)
    ax.add_patch(plt.Rectangle((-.5, selected-.5), 6, 1, fill=False, edgecolor=COLORS["insufficient"], linewidth=3))
    fig.subplots_adjust(left=.24)
    caption(fig, "08 · Diagnose with separate measurements", rows[selected]["diagnosis"] + " Correctness counts all generated authoritative-true claims, including unnecessary true facts; completeness measures required coverage.")
    fig.subplots_adjust(left=.25)


def quality(fig, data, frame=0):
    ax = fig.add_subplot(121)
    examples = [(1,1,.2), (1,.2,1), (.9,.9,.95)]
    methods = [aggregates(values, (.45,.45,.1)) for values in examples]
    x = np.arange(3)
    for i, method in enumerate(("weighted", "geometric", "minimum")):
        ax.bar(x + (i-1)*.24, [m[method] for m in methods], width=.24, label=method)
    ax.set_xticks(x, ["F=0.2", "CR=0.2", "Balanced"])
    ax.set(ylim=(0,1.07), ylabel="Illustrative aggregate", title="Weights: CP=.45, CR=.45, F=.10")
    ax.legend(fontsize=8)
    other = fig.add_subplot(122, projection="3d")
    rows = [r for r in data["rows"] if all(r["metrics"].get(key) is not None for key in METRICS[:3])]
    other.scatter(*np.array([[r["metrics"][key] for key in METRICS[:3]] for r in rows]).T, c=[r["metrics"]["answer_completeness"] for r in rows], cmap="viridis", vmin=0, vmax=1, s=65)
    other.set(xlabel="CP", ylabel="Claim recall", zlabel="Faithfulness", xlim=(0,1), ylim=(0,1), zlim=(0,1)); other.view_init(25,35)
    caption(fig, "09 · An attractive aggregate can hide a failed gate", "Q = wCP×CP + wCR×CR + wF×F; nonnegative weights sum to 1. Gates independently require CP>=.8, CR>=.8, F>=.95. Low-F example scores .92 but fails the faithfulness gate.")


def golden(fig, data, frame=6):
    categories = list(dict.fromkeys(row["question_type"] for row in data["golden"]))[:min(frame+1,7)]
    rows = [row for row in data["golden"] if row["question_type"] in categories]
    ax = fig.add_subplot(121)
    ax.barh(categories, [sum(row["question_type"] == cat for row in rows) for cat in categories], color=COLORS["retrieval"])
    ax.set(xlim=(0,28), xlabel="Synthetic cases", title=f"Coverage expands to {len(categories)} categories")
    other = fig.add_subplot(122)
    labels = ["development", "validation", "held_out"]
    other.bar(labels, [sum(row["split"] == name for row in rows) for name in labels], color=[COLORS["retrieval"], COLORS["insufficient"], COLORS["generation"]])
    other.set(ylabel="Cases", title=f"{len(rows)} cases; template families stay together")
    caption(fig, "10 · Category variety needs explicit annotation and split design", "Six domain families, seven categories, four sibling variants. Whole domains remain within one split; two held-out domains limit uncertainty estimation. More synthetic categories do not prove user-traffic representativeness.")
    fig.subplots_adjust(left=.16)


def statistics(fig, data, frame=0):
    summary = data["statistics"]
    ax = fig.add_subplot(121)
    categories = list(summary["systems"]["A"]["categories"])
    x = np.arange(len(categories))
    for i, name in enumerate(("A", "B")):
        ax.bar(x + (i-.5)*.35, [summary["systems"][name]["categories"][cat] for cat in categories], width=.35, label=name)
    ax.set_xticks(x, [cat.replace("_", "\n") for cat in categories], rotation=25, fontsize=8)
    ax.set(ylim=(0,1.1), ylabel="Macro faithfulness", title="Similar global means; critical regression")
    ax.legend()
    other = fig.add_subplot(122)
    samples = summary["grouped"]["samples"]
    count = min(len(samples), 100 + frame * 100)
    other.hist(samples[:count], bins=np.linspace(-.2,.2,25), color=COLORS["generation"], alpha=.8)
    for key in ("lower", "upper"):
        other.axvline(summary["grouped"][key], color=COLORS["contradicted"], linestyle="--")
    other.set(xlabel="Paired mean difference B - A", ylabel="Bootstrap draws", title=f"Grouped resampling; {count} shown / 1000")
    caption(fig, "11 · Uncertainty does not replace category inspection", f"Held-out fixture only. Fixed-seed grouped percentile 95% interval [{summary['grouped']['lower']:.3f}, {summary['grouped']['upper']:.3f}]. Ordinary question-level bootstrap ignores sibling dependence. No population or production inference.")


def evaluator(fig, data, frame=0):
    probability = frame / 10
    values = calibrate(data["evaluator"], probability, .1)
    ax = fig.add_subplot(121)
    matrix = np.asarray(values["matrix"])
    ax.imshow(matrix, cmap="Blues")
    labels = ["supported", "contradicted", "insufficient"]
    ax.set_xticks(range(3), labels, rotation=20); ax.set_yticks(range(3), labels)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center", color="white" if matrix[i,j]>40 else COLORS["ink"])
    ax.set(xlabel="Simulated prediction", ylabel="Hypothetical reference", title=f"False-accept probability = {probability:.1f}")
    other = fig.add_subplot(122)
    bars(other, ["Agreement", "False acceptance", "False rejection", "Apparent supported", "Reference supported"], [values[k] for k in ("agreement", "false_acceptance", "false_rejection", "apparent_faithfulness", "reference_supported_rate")], f"Cohen kappa = {fmt(values['kappa'])}")
    caption(fig, "12 · An evaluator can inflate apparent faithfulness", "120 hypothetical reference labels; fixed uniform draws and controlled error probabilities. Ambiguous cases map to insufficient evidence by declared rubric. No human annotation study, actual LLM outputs or calibrated probabilities.")
    fig.subplots_adjust(left=.17, wspace=.5)


def gates(fig, data, frame=0):
    ax = fig.add_subplot(121)
    keys = ["faithfulness", "context_recall_claims", "answer_completeness", "answer_relevance_tfidf_proxy"]
    x = np.arange(4)
    for i, system in enumerate(("A", "B")):
        ax.bar(x + (i-.5)*.35, [data["release"][system]["values"][key] or 0 for key in keys], width=.35, label=system)
    ax.set_xticks(x, ["Faithfulness", "Claim\nrecall", "Completeness", "Lexical\nproxy"])
    ax.set(ylim=(0,1.08), ylabel="Held-out scenario mean", title="Independent thresholds complement averages")
    ax.legend()
    other = fig.add_subplot(122); other.axis("off")
    steps = ["Compare fixed outputs", "Check independent metrics", "Check token budget", "Inspect critical category", "Reject B: critical regression"]
    for i, text in enumerate(steps):
        other.text(.05, .88-i*.17, f"{'→' if i == frame % 5 else '·'} {text}", fontsize=12, color=COLORS["contradicted"] if i == 4 else COLORS["ink"])
    caption(fig, "13 · Better ranking averages can coexist with an unacceptable regression", "A has noisy rankings; B repairs ranking but omits required exception facts and adds unsupported claims in every critical exception case. This is a scripted release simulation; all thresholds are illustrative.")


DRAW = {"pipeline": pipeline, "faithfulness": grounding, "relevance": relevance, "precision": precision,
        "recall": recall, "retrieval": depth, "completeness": completeness, "diagnosis": diagnosis,
        "space": quality, "golden_dataset": golden, "statistics": statistics, "evaluator": evaluator, "gates": gates}
FRAMES = {"pipeline": list(range(49)), "faithfulness": list(range(7)), "relevance": list(range(13)),
          "precision": list(range(5)), "recall": list(range(6)), "retrieval": list(range(11)),
          "completeness": list(range(20)), "diagnosis": list(range(10)), "golden_dataset": list(range(7)),
          "statistics": list(range(10)), "evaluator": list(range(11)), "gates": list(range(5))}


def payload(kind, data):
    if kind in ("pipeline", "diagnosis", "space"):
        return {"rows": data["rows"], "claims": data["claims"], "cases": data["cases"]}
    if kind == "faithfulness":
        return {"corpus": data["corpus"]}
    if kind == "relevance":
        return data["relevance"]
    if kind in ("precision", "recall", "retrieval"):
        return {"retrieval": data["retrieval"], "depth": data["depth"]}
    if kind == "completeness":
        return {"points": data["composition"]}
    if kind in ("golden_dataset", "statistics", "gates"):
        return {"golden": data["golden"], "comparison": data["comparison"], "statistics": data["statistics"], "release": data["release"]}
    return {"fixture": data["evaluator"], "calibration": data["calibration"]}


def html_page(kind, data, surface=False):
    title, question, limitation = GROUPS[kind]
    serialized = json.dumps(payload(kind, data), ensure_ascii=True, allow_nan=False).replace("</", "<\\/")
    runtime = get_plotlyjs()
    script = Path(__file__).with_name("visual_controls.js").read_text(encoding="utf-8")
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{margin:0;background:#eef2f7;color:#203049;font:16px system-ui}}main{{max-width:1320px;margin:auto;padding:24px}}h1{{margin-bottom:8px}}.notice{{border-left:5px solid #ce791c;background:#fff4df;padding:12px}}#controls{{display:flex;gap:18px;flex-wrap:wrap;background:white;padding:16px;border-radius:8px}}label{{display:flex;flex-direction:column;gap:6px;font-weight:600}}input[type=range]{{width:180px}}select,button{{padding:7px}}#metrics{{padding:12px;background:#e6f4f0;white-space:pre-wrap}}.plot{{min-height:460px;background:white;margin:14px 0}}#details{{background:white;padding:14px;overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:7px;border-bottom:1px solid #ddd;text-align:left}}pre{{white-space:pre-wrap}}a{{color:#2563a6}}.formulas{{font-family:monospace}}@media(max-width:700px){{main{{padding:10px}}.plot{{min-height:400px}}}}</style>
<script>{runtime}</script></head><body><main><a href="../index.html">← Experiment gallery</a><h1>{html.escape(title)}</h1><p>{html.escape(question)}</p>
<p class="notice">{html.escape(limitation)} Synthetic data · interpretation requires author review · all calculations local/offline.</p>
<div id="controls"></div><p id="formula" class="formulas"></p><output id="metrics" aria-live="polite"></output><div id="chart" class="plot"></div><div id="chart2" class="plot"></div><section id="details"></section>
<script>const LAB_DATA={serialized};const LAB_KIND={json.dumps(kind)};const LAB_SURFACE={str(surface).lower()};</script><script>{script}</script></main></body></html>'''


def generate(folder, data, experiments, quick=False, no_gif=False):
    style()
    artifacts = []
    for sub in ("animations", "figures", "interactive", "reports", "data"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for kind in experiments:
        print(f"Exporting {kind}", flush=True)
        for name in FILES[kind]:
            suffix = Path(name).suffix
            sub = {".gif": "animations", ".png": "figures", ".html": "interactive"}[suffix]
            path = folder / sub / name
            if suffix == ".html":
                path.write_text(html_page(kind, data, surface="surface" in name), encoding="utf-8")
            elif suffix == ".png":
                fig = plt.figure(figsize=(12, 6.8), dpi=140)
                default = {"pipeline": 6, "faithfulness": 3, "relevance": 3, "precision": 2, "recall": 3, "retrieval": 10, "completeness": 8, "golden_dataset": 6, "evaluator": 2}.get(kind, 0)
                DRAW[kind](fig, data, default)
                fig.savefig(path, dpi=140)
                plt.close(fig)
            else:
                if no_gif:
                    continue
                frames = FRAMES[kind]
                if quick:
                    frames = [frames[index] for index in sorted(set((0, len(frames)//2, len(frames)-1)))]
                fig = plt.figure(figsize=(12,6.8), dpi=85)
                def update(frame):
                    fig.clear()
                    DRAW[kind](fig, data, frame)
                animation = FuncAnimation(fig, update, frames=frames, interval=850, repeat=True)
                animation.save(path, writer=PillowWriter(fps=2 if kind == "pipeline" else 1.25), dpi=85)
                plt.close(fig)
            artifacts.append(path.relative_to(folder).as_posix())
    cards = []
    for kind in experiments:
        links = " · ".join(f'<a href="{name}">{html.escape(Path(name).name)}</a>' for name in artifacts if Path(name).name in FILES[kind])
        title, question, limitation = GROUPS[kind]
        cards.append(f'<article><h2>{html.escape(title)}</h2><p>{html.escape(question)}</p><p>{html.escape(limitation)}</p><p>{links}</p></article>')
    (folder / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 86 visual learning lab</title><style>body{font:16px system-ui;background:#eef2f7;color:#203049;max-width:1100px;margin:30px auto;padding:20px}article{background:white;padding:20px;margin:14px 0;border-radius:10px}a{color:#2563a6}</style><h1>Day 86 · RAG Evaluation Visual Lab</h1><p>Synthetic, offline and reproducible. No actual LLM, human-labeled evaluation or production benchmark. Author review required.</p>' + ('<p>QUICK EXPORT: sampled animation states.</p>' if quick else '') + ''.join(cards) + '</html>', encoding="utf-8")
    return ["index.html", *artifacts]
