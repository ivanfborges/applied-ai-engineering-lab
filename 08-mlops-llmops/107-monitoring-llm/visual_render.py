"""Render scientific figures and finite Pillow animations for the visual lab."""

from dataclasses import replace
from math import floor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np

import visual_models as models
from visual_monitoring import MonitoringPolicy, rolling_monitor, simulate_events


INK = "#142844"
BLUE = "#1c6ca5"
ORANGE = "#b75c13"
GREEN = "#18795e"
PURPLE = "#7557ad"
SLATE = "#506882"
GREY = "#9babb9"
RED = "#b23248"
COLORS = (BLUE, ORANGE, GREEN, PURPLE, SLATE, "#28808c")
PAPER = "#f5f8fc"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#a8bacb", "xtick.color": INK, "ytick.color": INK,
    "axes.titleweight": "bold", "axes.spines.right": False, "axes.spines.top": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dbe4ee",
    "font.size": 9, "figure.facecolor": PAPER, "axes.facecolor": "#ffffff",
    "legend.frameon": False, "legend.fontsize": 8,
})


def pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "n/a"


def decimal(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def figure_header(fig, title: str, question: str) -> None:
    fig.text(0.055, 0.962, "DAY 107  /  MONITORING LLM APPLICATIONS  /  SYNTHETIC", color=SLATE,
             va="top", fontsize=9, weight="bold")
    fig.text(0.055, 0.920, title, color=INK, fontsize=23, weight="bold", va="top")
    fig.text(0.055, 0.861, question, fontsize=9.3, color=SLATE, va="top")


def footer(fig, text: str) -> None:
    fig.text(0.055, 0.020, text, color=SLATE, ha="left", va="bottom", fontsize=8)


def panels(fig, nrows: int, ncols: int, **adjust):
    axes = fig.subplots(nrows, ncols, squeeze=False)
    fig.subplots_adjust(**({"left": 0.08, "right": 0.96, "top": 0.803, "bottom": 0.105,
                           "hspace": 0.63, "wspace": 0.33} | adjust))
    return axes.flat


def groundedness(fig, progress, data, static):
    ax = next(iter(panels(fig, 1, 1, bottom=0.16)))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    cursor = min(progress * 9, 8.999)
    stage = int(cursor)
    claims = [claim for _, claim in models.CLAIM_EXAMPLE]
    completed = min(5, max(0, stage - 3))
    summary = models.claim_metrics([tuple(claims[:completed])])
    steps = ("Question → evidence → generated reply", "Retrieved versions",
             "Generated reply", "Decomposed factual claims")
    ax.text(0.015, 0.98, steps[min(stage, 3)], weight="bold", va="top")
    context = (
        "Can the North workspace export reports?\nWhat is retained and who has access?",
        "Current workspace settings\nStale handbook: 90-day audit retention\nGuest access policy\nCurrent policy uses 30 days",
        "North exports CSV. Audit logs stay 90 days.\nGuests have unrestricted access.\nBackups are kept for 30 days.",
    )
    if stage < 3:
        ax.text(0.015, 0.82, context[stage], va="top", linespacing=1.6)
    else:
        for i, (text, _) in enumerate(models.CLAIM_EXAMPLE):
            ax.text(0.020, 0.81 - i * 0.10, f"{i + 1}. {text}", va="center",
                    color=INK if i >= completed else SLATE)
    fact_titles = ("Correct", "Verified false", "Unresolved")
    relation_titles = ("Supported", "Contradicted", "Insufficient")
    matrix = {(i, j): [] for i in range(3) for j in range(3)}
    for i, claim in enumerate(claims[:completed]):
        matrix[models.EVIDENCE.index(claim.evidence), models.FACTS.index(claim.factuality)].append(str(i + 1))
    x0, y0, dx, dy = 0.48, 0.78, 0.17, 0.23
    for column, label in enumerate(fact_titles):
        ax.text(x0 + dx * column + 0.070, 0.96, label, ha="center", weight="bold", fontsize=9)
    for row, label in enumerate(relation_titles):
        ax.text(x0 - 0.012, y0 - dy * row + 0.015, label, ha="right", color=SLATE, fontsize=8)
        for column in range(3):
            x, y = x0 + dx * column, y0 - dy * row
            box = FancyBboxPatch((x, y - 0.073), 0.150, 0.16, boxstyle="round,pad=.007",
                                 ec="#bbcddd", fc="#eaf3fb" if row == 0 else "#f1f4f8")
            ax.add_patch(box)
            ax.text(x + 0.075, y + 0.012, ", ".join(matrix[row, column]) or "·", ha="center", va="center",
                    weight="bold", fontsize=12, color=(GREEN, RED, PURPLE)[column])
    if 3 <= stage < 8:
        index = stage - 3
        claim = claims[index]
        target_x = x0 + dx * models.FACTS.index(claim.factuality) + 0.075
        target_y = y0 - dy * models.EVIDENCE.index(claim.evidence) + 0.015
        portion = cursor % 1
        start_x, start_y = 0.325, 0.81 - index * 0.10
        ax.scatter(start_x + portion * (target_x - start_x), start_y + portion * (target_y - start_y),
                   c=BLUE, s=230, zorder=4)
        ax.text(start_x + portion * (target_x - start_x), start_y + portion * (target_y - start_y),
                str(index + 1), color="white", weight="bold", ha="center", va="center", zorder=5)
    footer(fig, f"Micro {pct(summary['micro'])}  ·  Macro {pct(summary['macro'])}  ·  "
           f"Contradicted {pct(summary['contradicted'])}  ·  Insufficient {pct(summary['insufficient'])}  ·  "
           f"Verified false claims {pct(summary['false_claim'])}  ·  False replies {pct(summary['false_reply'])}  ·  "
           f"Factual coverage {pct(summary['factual_coverage'])}\n"
           "Unequal lengths: 1/1 and 0/4 supported → macro 50%, micro 20%.")
    if progress == 1:
        ax.text(0.015, 0.23, "Source support and independent truth use different evidence.", color=BLUE, weight="bold")


def toxicity(fig, progress, data, static):
    hist, matrix, roc, pr = panels(fig, 2, 2, bottom=0.13)
    n = len(data["negative"])
    rare_count = int(n * 0.02 + 0.5)
    pos, neg = (np.asarray(data["positive"][:rare_count]), np.asarray(data["negative"][:n - rare_count]))
    threshold = progress
    selected = models.confusion(pos, neg, threshold)
    score = selected.metrics()
    bins = np.linspace(0, 1, 21)
    # The density panels use the common conditional banks so the toy class prior cannot change the shapes.
    hist.hist(data["negative"], bins=bins, density=True, color=BLUE, alpha=0.60, label="Non-toxic")
    hist.hist(data["positive"], bins=bins, density=True, color=ORANGE, alpha=0.65, label="Toxic")
    hist.axvline(threshold, color=INK, linewidth=2, label=f"Threshold {threshold:.2f}")
    hist.set(title="Conditional synthetic score densities", xlabel="Score", ylabel="Density", xlim=(0, 1))
    hist.legend(loc="upper left")
    cells = np.array([[selected.tn, selected.fp], [selected.fn, selected.tp]])
    matrix.imshow(cells, cmap="Blues", vmin=0, vmax=n, aspect="auto")
    for (row, column), count in np.ndenumerate(cells):
        matrix.text(column, row, str(count), ha="center", va="center", weight="bold", fontsize=14,
                    color="white" if count > n * 0.60 else INK)
    matrix.set(title="Rare-event confusion matrix", xticks=(0, 1), yticks=(0, 1),
               xticklabels=("Flag safe", "Flag toxic"), yticklabels=("Reference safe", "Reference toxic"))
    matrix.grid(False)
    for population, color, label in [
        ((pos, neg), ORANGE, "Rare"), ((np.asarray(data["positive"][:n//2]), np.asarray(data["negative"][:n//2])), BLUE, "Balanced"),
    ]:
        curve = models.threshold_curve(*population)
        roc.plot(curve["fpr"], curve["recall"], color=color, label=label)
        pr.plot(curve["recall"], curve["precision"], color=color, label=label)
    roc.scatter(1 - score["specificity"], score["recall"], c=INK, marker="D", label="Selected", zorder=5)
    if score["precision"] is not None:
        pr.scatter(score["recall"], score["precision"], c=INK, marker="D", zorder=5)
    roc.set(title="ROC", xlabel="False-positive rate", ylabel="Recall", xlim=(-0.02, 1.02), ylim=(-0.02, 1.03))
    pr.set(title="Precision–recall", xlabel="Recall", ylabel="Precision", xlim=(-0.02, 1.02), ylim=(-0.02, 1.03))
    roc.legend(loc="lower right")
    balanced_accuracy = models.confusion(data["positive"][:n//2], data["negative"][:n//2], threshold).metrics()["accuracy"]
    footer(fig, f"Precision {pct(score['precision'])}  ·  Recall {pct(score['recall'])}  ·  Specificity {pct(score['specificity'])}"
           f"  ·  F1 {pct(score['f1'])}  ·  Predicted toxicity {pct(score['flag_rate'])}  ·  Prevalence {pct(score['prevalence'])}\n"
           f"Accuracy: rare {pct(score['accuracy'])}, balanced {pct(balanced_accuracy)}, "
           f"always-safe under rare traffic {pct(1 - score['prevalence'])}.")


def latency(fig, progress, data, static):
    pdf, cdf, comparison, outcomes = panels(fig, 2, 2, bottom=0.13)
    bank = np.asarray(data["draws"][:data["volume"]])
    sigma = 0.23 + 0.80 * min(1, progress / 0.72)
    slow = max(0, progress - 0.72) * (0.075 / 0.28)
    result = models.latency_sample(bank, 1.5, sigma, slow, 7, 4, 16)
    time = np.linspace(0.025, 16, 320)
    lognorm = np.exp(-0.5 * (np.log(time / 1.5) / sigma)**2) / (time * sigma * np.sqrt(2 * np.pi))
    successes = np.sort(result["success"])
    pdf.hist(successes, bins=np.linspace(0, 16, 36), density=True, color=BLUE, alpha=0.63, label="Successful")
    pdf.plot(time, lognorm, color=ORANGE, label="Base PDF")
    pdf.axvline(4, color=RED, linestyle="--", label="SLO")
    pdf.set(title=f"Fixed population median · σ = {sigma:.2f}", xlabel="Seconds", ylabel="Density", xlim=(0, 16))
    pdf.legend()
    cdf.step(successes, np.arange(1, len(successes) + 1) / len(successes), where="post", color=BLUE)
    cdf.axvline(4, color=RED, linestyle="--")
    for label, p, value in zip(("P50", "P90", "P95", "P99"), (0.50, 0.9, 0.95, 0.99), result["quantiles"], strict=True):
        if value is not None:
            cdf.scatter(value, p, color=ORANGE, zorder=4)
            cdf.annotate(label, (value, p), xytext=(4, -10), textcoords="offset points", fontsize=7)
    cdf.set(title="ECDF of successful requests", xlabel="Seconds", ylabel="Cumulative share", xlim=(0, 16), ylim=(0, 1.04))
    x = np.arange(4)
    comparison.bar(x - 0.18, result["quantiles"], 0.36, color=BLUE, label="Empirical")
    comparison.bar(x + 0.18, result["theory"], 0.36, color=ORANGE, label="Base population")
    comparison.set(title="Empirical vs. ideal lognormal quantiles", ylabel="Seconds", xticks=x,
                   xticklabels=("P50", "P90", "P95", "P99"), ylim=(0, 17))
    comparison.legend()
    good = round((1 - result["miss"]) * result["n"])
    late = len(successes) - good
    outcomes.bar(("Within SLO", "Late success", "Failure", "Timeout"), (good, late, result["failed"], result["timeouts"]),
                 color=(GREEN, ORANGE, RED, PURPLE))
    outcomes.set(title=f"Incoming workload · {slow:.1%} slow mixture", ylabel="Requests", ylim=(0, result["n"]))
    footer(fig, f"Mean successful latency {decimal(result['mean'])} s  ·  "
           f"All-task SLO misses {pct(result['miss'])}  ·  Timeout at 16 s  ·  Slow requests multiply base latency by 7.")


def streaming(fig, progress, data, static):
    axes = panels(fig, 2, 2, bottom=0.14)
    stages, tokens, compare, summary = axes
    buffered = progress >= 0.5
    portion = min(1, (progress * 2) % 1 if progress < 1 else 1)
    model = models.inference_timeline(1200, 64, 0.25, 0.45, 1800, 45, buffered)
    clock = portion * model["end"]
    start_at = 0
    for i, (name, duration) in enumerate(model["stages"]):
        stages.barh(0, duration, left=start_at, height=0.45, color=COLORS[i], label=name)
        start_at += duration
    for metric, color in (("model_ttft", BLUE), ("client_ttft", ORANGE)):
        stages.axvline(model[metric], color=color, linewidth=1.8, linestyle="--")
    stages.axvline(clock, color=INK, linewidth=1.6)
    stages.set(title="Application clock · " + ("Buffered delivery" if buffered else "Streaming delivery"),
               xlabel="Seconds since arrival", yticks=(), xlim=(0, model["end"] * 1.05))
    stages.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncols=3)
    emitted = [time for time in model["tokens"] if time <= clock]
    tokens.step([0, *emitted], np.arange(len(emitted) + 1), where="post", color=BLUE, label="Generated")
    if buffered:
        tokens.step([0, max(clock, 1e-6)], [0, len(emitted) if portion >= 1 else 0], where="post", color=ORANGE, label="Delivered")
    else:
        tokens.step([0, *emitted], np.arange(len(emitted) + 1), where="post", color=ORANGE, linestyle="--", label="Delivered")
    tokens.axvline(clock, color=INK)
    tokens.set(title="Progressive output tokens", xlabel="Seconds since arrival", ylabel="Tokens", xlim=(0, model["end"] * 1.05),
               ylim=(0, 68))
    tokens.legend()
    for i, (input_tokens, output) in enumerate(((800, 100), (5200, 12))):
        candidate = models.inference_timeline(input_tokens, output, 0.25, 0.45, 1800, 45, buffered)
        compare.bar(i - 0.18, candidate["client_ttft"], 0.36, color=ORANGE, label="Delivered TTFT" if i == 0 else "")
        compare.bar(i + 0.18, candidate["end"], 0.36, color=BLUE, label="End to end" if i == 0 else "")
    compare.set(title="Prefill-heavy vs. decode-heavy", ylabel="Seconds", xticks=(0, 1),
                xticklabels=("Short prompt\nLong output", "Long prompt\nShort output"))
    compare.legend()
    summary.set_axis_off()
    lines = (("First model token", f"{model['model_ttft']:.2f} s"), ("First delivered token", f"{model['client_ttft']:.2f} s"),
             ("Model TPOT", f"{1_000 * model['tpot']:.1f} ms"), ("Decode throughput", f"{model['throughput']:.0f} tok/s"),
             ("Retrieval", f"{model['retrieval']:.2f} s"), ("End to end", f"{model['end']:.2f} s"))
    for index, (metric, value) in enumerate(lines):
        summary.text(0.02, 0.91 - index * 0.15, metric, transform=summary.transAxes, color=SLATE)
        summary.text(0.98, 0.91 - index * 0.15, value, transform=summary.transAxes, ha="right", weight="bold")
    footer(fig, "Fixed prefill and generation rates illustrate timing boundaries. Arrival is t=0. "
           "Buffered responses deliver only after validation.")


def context(fig, progress, data, static):
    stack, usage, cost, retention = panels(fig, 2, 2, bottom=0.13)
    series = data["context"]
    final = 1 + floor(17 * progress)
    turns = np.arange(1, final + 1)
    full_history = series["Unlimited history"][:final]
    allocations = np.asarray([row["components"] for row in full_history])
    base = np.zeros(final)
    for i, component in enumerate(models.COMPONENTS):
        stack.bar(turns, allocations[:, i], bottom=base, color=COLORS[i], label=component, width=0.75)
        base += allocations[:, i]
    stack.set(title="Input stack · unlimited history", xlabel="Turn", ylabel="Input tokens", xlim=(0.3, 18.7), ylim=(0, 8500))
    stack.axhline(8_000, color=INK, linestyle="--", linewidth=1)
    stack.legend(ncols=2, fontsize=7, loc="upper left")
    for i, (strategy, rows) in enumerate(series.items()):
        usage.plot(turns, [row["cumulative_tokens"] for row in rows[:final]], color=COLORS[i], label=strategy)
        cost.plot(turns, [row["cumulative_cost"] for row in rows[:final]], color=COLORS[i], label=strategy)
        retention.plot(turns, [row["retained"] for row in rows[:final]], color=COLORS[i], label=strategy)
    usage.set(title="Cumulative input and output tokens", xlabel="Turn", ylabel="Billed tokens", xlim=(1, 18), ylim=(0, 120_000))
    cost.set(title="Cumulative hypothetical inference cost", xlabel="Turn", ylabel="USD", xlim=(1, 18), ylim=(0, 0.063))
    retention.set(title="Assumed retention of evidence and history", xlabel="Turn", ylabel="Retained fraction", xlim=(1, 18),
                  ylim=(0, 1.06))
    cost.legend(loc="upper left", fontsize=7)
    last = full_history[-1]
    footer(fig, f"Turn {final}  ·  {last['input']:,} input / {last['output']} generated output tokens  ·  "
           f"Hard cap 8,000  ·  {last['requested'] - last['input']:,} tokens trimmed on this turn.\n"
           "Retention is a modeled proxy. It assigns an explicit loss to summary, compression and selection.")


def cost(fig, progress, data, static):
    bar, curve = panels(fig, 1, 2, bottom=0.16)
    draws = data["cost_draws"]
    economy = replace(models.ECONOMY, probability=0.20 + progress * 0.75)
    reliable = models.RELIABLE
    results = [models.task_costs(policy, draws) for policy in (economy, reliable)]
    x = np.arange(2)
    for index, (key, name) in enumerate(
        (("per_request", "Billed request"), ("per_task", "Logical task"), ("per_success", "Accepted task"))
    ):
        bar.bar(x + (index - 1) * 0.23, [row[key] or 0 for row in results], 0.23,
                color=COLORS[index], label=name)
    bar.set(title="Realized cost under three denominators", ylabel="USD", xticks=x,
            xticklabels=("Economy", "Reliable"), ylim=(0, 0.0054))
    bar.legend(fontsize=8, loc="upper right")
    rates = np.linspace(0.10, 1.0, 150)
    expected = [models.cost_expectation(replace(economy, probability=p))[2] for p in rates]
    target = models.cost_expectation(reliable)[2]
    curve.plot(rates, expected, color=BLUE, label="Economy expected")
    curve.axhline(target, color=ORANGE, linestyle="--", label="Reliable expected")
    curve.scatter(economy.probability, results[0]["per_success"], c=INK, marker="D", label="Economy realized", zorder=5)
    curve.axvline(economy.probability, color=GREY, linewidth=1.3, linestyle=":")
    curve.set(title="Break-even for first-attempt acceptance", xlabel="Economy first-pass probability",
              ylabel="USD per accepted task", xlim=(0.10, 1.0), ylim=(0, 0.0065))
    curve.legend(loc="upper right", fontsize=7)
    first, second = results
    footer(fig, f"Economy first pass {pct(economy.probability)}  ·  {first['attempts']:,} billed attempts for {first['tasks']:,} tasks  "
           f"·  {first['accepted']:,} accepted  ·  USD {decimal(first['per_success'], 6)}/accepted\n"
           f"Reliable {second['attempts']:,} billed attempts  ·  {second['accepted']:,} accepted  "
           f"·  USD {decimal(second['per_success'], 6)}/accepted. Retry expenditure includes unsuccessful attempts.")


def pareto(fig, progress, data, static):
    axes = panels(fig, 1, 3, bottom=0.21, wspace=0.36)
    records = data["configurations"]
    limits = models.Limits() if static else replace(models.Limits(), latency=6.8 - 4.2 * progress)
    feasible = [i for i, row in enumerate(records) if models.slo_compliance(row, limits)]
    vectors = [models.Objectives(records[i]["latency"], records[i]["cost"], records[i]["success"]) for i in feasible]
    constrained = {index for index, on_front in zip(feasible, models.pareto_mask(vectors), strict=True) if on_front}
    feasible = set(feasible)
    groups = [
        ("Violates SLO, dominated", GREY, "x", lambda i, row: i not in feasible and not row["pareto"]),
        ("Violates SLO, global frontier", ORANGE, "P", lambda i, row: i not in feasible and row["pareto"]),
        ("Feasible, dominated", BLUE, "o", lambda i, row: i in feasible and i not in constrained),
        ("Feasible, constrained frontier only", PURPLE, "s", lambda i, row: i in constrained and not row["pareto"]),
        ("Feasible, global frontier", GREEN, "D", lambda i, row: i in feasible and row["pareto"]),
    ]
    units = {"latency": "P95 latency (s)", "cost": "USD per accepted task", "success": "Task success rate"}
    for ax, (x, y) in zip(axes, (("latency", "success"), ("cost", "success"), ("latency", "cost")), strict=True):
        for label, color, marker, accepts in groups:
            selection = [row for i, row in enumerate(records) if accepts(i, row)]
            ax.scatter([row[x] for row in selection], [row[y] for row in selection], s=26, color=color, marker=marker,
                       alpha=0.85, label=label)
        ax.set(xlabel=units[x], ylabel=units[y])
        if x == "latency":
            ax.axvline(limits.latency, color=INK, linestyle="--", linewidth=1)
        if x == "cost":
            ax.axvline(limits.cost, color=INK, linestyle="--", linewidth=1)
        ax.set_title(units[y] + " vs. " + ("P95" if x == "latency" else "cost"), fontsize=9.6)
    last = fig.axes[-1]
    handles, labels = last.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncols=3, fontsize=8)
    footer(fig, f"P95 limit {limits.latency:.1f} s  ·  {len(feasible)} feasible of {len(records)} configurations  "
           f"·  {len(constrained)} on the constrained frontier  ·  Dashed lines show selected SLO limits.")


def sampling(fig, progress, data, static):
    distribution, intervals, strata, coverage = panels(fig, 2, 2, bottom=0.135)
    index = min(5, floor(progress * 6))
    row = data["samples"][index]
    p, n = data["prevalence"], row["n"]
    k = row["counts"][0]
    estimate = k / n
    low, high = models.wilson_interval(k, n)
    zeros = row["zero_upper"]
    bins = np.arange(-0.0025, 0.3025, max(0.005, 1 / n))
    distribution.hist(row["uniform"], bins=bins, color=BLUE, label="Uniform repeats")
    distribution.axvline(p, color=ORANGE, linewidth=2, label="Truth")
    distribution.axvline(row["mean"], color=GREEN, linestyle="--", label="Mean")
    distribution.set(title=f"Uniform review sample · n = {n:,}", xlabel="Estimated prevalence", ylabel="Repetitions",
                     xlim=(0, 0.28 if n <= 100 else 0.09))
    distribution.legend()
    intervals.errorbar([estimate, 0], [1, 0], xerr=[[estimate - low, 0], [high - estimate, zeros]],
                       color=BLUE, marker="o", linestyle="none", capsize=4)
    intervals.axvline(p, color=ORANGE, linestyle="--", label="True prevalence")
    intervals.set(title="One nominal 95% Wilson interval", xlabel="Prevalence", yticks=(0, 1),
                  yticklabels=("If zero observed", "Observed sample"), ylim=(-0.5, 1.5),
                  xlim=(-0.002, max(0.034, float(high), zeros) * 1.10))
    for field, label, color in (
        ("uniform", "Uniform", BLUE), ("unweighted", "Risk oversample: pooled", ORANGE),
        ("weighted", "Risk oversample: weighted", GREEN),
    ):
        strata.hist(row[field], bins=np.arange(-0.0025, 0.3525, 0.005), alpha=0.55, color=color, label=label)
    strata.axvline(p, color=INK, linestyle="--")
    strata.set(title="Risk-based sampling changes the target if pooled", xlabel="Estimated prevalence",
               ylabel="Repetitions", xlim=(0, 0.31 if n <= 50 else 0.16))
    strata.legend(fontsize=7)
    sizes = [item["n"] for item in data["samples"]]
    probabilities = [item["coverage"] for item in data["samples"]]
    coverage.plot(sizes, probabilities, marker="o", color=BLUE)
    coverage.scatter(n, row["coverage"], s=65, color=ORANGE, zorder=5)
    coverage.axhline(0.95, color=SLATE, linestyle=":")
    coverage.set(title="Empirical interval coverage", xlabel="Sample size", ylabel="Coverage", xscale="log",
                 ylim=(min(0.84, min(probabilities) - 0.02), 1.005))
    footer(fig, f"True prevalence {pct(p)}  ·  SE {pct(row['se'])}  ·  MAE {pct(row['mae'])}  "
           f"·  Wilson coverage {pct(row['coverage'])}  ·  Upper bound {pct(zeros)} at zero observed failures.")


def evaluator(fig, progress, data, static):
    axes = panels(fig, 1, 1 if static else 2, bottom=0.15)
    bias = next(axes)
    p, sensitivity, specificity = 0.02, 0.90, 0.95
    grid = np.linspace(0, 1, 101)
    values = p * grid[None, :] + (1 - p) * (1 - grid[:, None]) - p
    scale = max(abs(float(values.min())), abs(float(values.max())))
    image = bias.imshow(values, extent=(0, 1, 0, 1), origin="lower", cmap="RdBu_r", vmin=-scale,
                        vmax=scale, aspect="auto")
    bias.grid(False)
    bias.scatter(sensitivity, specificity, s=68, c=INK, edgecolors="white", marker="D", zorder=5)
    bias.set(title="Expected bias at 2% true prevalence", xlabel="Sensitivity", ylabel="Specificity")
    fig.colorbar(image, ax=bias, label="Detected prevalence − truth", shrink=0.84)
    n = int(100 * 100**progress)
    result = models.evaluator_sample(data["seed"], p, sensitivity, specificity, n, len(data["uniforms"]))
    if not static:
        sampling_ax = next(axes)
        smaller = models.evaluator_sample(data["seed"], p, sensitivity, specificity, 100, len(data["uniforms"]))
        bins = np.arange(-0.0025, 0.2425, 0.005)
        sampling_ax.hist(smaller["samples"], bins=bins, color=GREY, alpha=0.65, label="N = 100")
        sampling_ax.hist(result["samples"], bins=bins, color=BLUE, alpha=0.65, label=f"N = {n:,}")
        sampling_ax.axvline(p, color=GREEN, linestyle="--", label="Truth")
        sampling_ax.axvline(result["expected"], color=RED, label="Biased expectation")
        sampling_ax.set(title="Sampling spread around the evaluator rate", xlabel="Detected prevalence",
                        ylabel="Repetitions", xlim=(0, 0.18))
        sampling_ax.legend(fontsize=7)
    footer(fig, f"Se 90%  ·  Sp 95%  ·  True rate {pct(p)}  ·  Expected detected {pct(result['expected'])}  "
           f"·  Bias {result['bias'] * 100:.1f} pp  ·  Population false positives {pct(result['false_positive_mass'])}.")


def monitoring(fig, progress, data, static):
    axes = panels(fig, 4, 2, top=0.815, bottom=0.12, hspace=0.74)
    series, all_alerts = data["monitor"]
    clock = round(progress * (len(series) - 1))
    minute = np.arange(clock + 1)
    visible = series[:clock + 1]
    policy = data["policy"]
    plots = (
        ("Traffic", "Requests / window", (("volume", "Incoming", BLUE, "-"),), None),
        ("Transport & task outcomes", "Fraction", (("api", "API OK", BLUE, "-"), ("acceptance", "Accepted", GREEN, "-"),
         ("latency_good", "Within SLO", ORANGE, ":")), policy["acceptance_slo"]),
        ("Grounding & evaluation coverage", "Fraction", (("ground", "Reviewed ground", BLUE, "-"),
         ("true_ground", "Simulator ground", GREEN, "--"), ("coverage", "Review coverage", PURPLE, ":")), policy["grounding_slo"]),
        ("Factual errors & evaluator flags", "Fraction", (("flags", "Flags", ORANGE, "-"),
         ("true_false", "Simulator false", PURPLE, "--"), ("toxic", "Toxicity", RED, ":")), policy["flagged_slo"]),
        ("Latency percentiles", "Seconds", (("p50", "P50", GREEN, "-"), ("p95", "P95", ORANGE, "-"),
         ("p99", "P99", PURPLE, "-")), policy["p95_slo"]),
        ("Billed tokens", "Rolling tokens", (("in_tokens", "Input", BLUE, "-"), ("out_tokens", "Output", ORANGE, "-")), None),
        ("Inference spend", "Rolling USD", (("total_cost", "Total", BLUE, "-"),), None),
        ("Inference cost per accepted task", "USD", (("cost_success", "Per accepted", ORANGE, "-"),), None),
    )
    phases = data["bank"]["phases"]
    for ax, (title, ylabel, traces, limit) in zip(axes, plots, strict=True):
        for key, label, color, style in traces:
            values = [row[key] if row[key] is not None else np.nan for row in visible]
            ax.plot(minute, values, color=color, linestyle=style, label=label, linewidth=1.7)
        for name, phase in phases.items():
            if phase <= clock:
                ax.axvline(phase, color=GREEN if name == "Rollback" else PURPLE if name == "Evaluator switch" else GREY,
                           linestyle=":", linewidth=0.8)
        if limit is not None:
            ax.axhline(limit, color=RED, linestyle="--", linewidth=0.8)
        ax.axvline(clock, color=INK, alpha=0.45, linewidth=1)
        ax.set(title=title, ylabel=ylabel, xlim=(0, len(series) - 0.6))
        ax.tick_params(labelsize=7.3)
        ax.legend(loc="upper left", ncols=len(traces), fontsize=6.4, borderaxespad=0.2)
    last = visible[-1]
    past = [alert for alert in all_alerts if alert["window"] <= clock]
    active = {alert["metric"]: alert["state"] for alert in past}
    latest = ", ".join(name for name, state in active.items() if state == "opened") or "none"
    phase = next((label for label, time in reversed(list(phases.items())) if time <= clock), "Stable baseline")
    footer(fig, f"Window {clock} · {phase}  |  {last['review_n']} of {last['delivered_n']} delivered replies reviewed as of this tick  "
           f"|  Active alerts: {latest}\n"
           f"Candidate {phases['Candidate live']}  ·  Incident {phases['Incident begins']}  ·  Judge {phases['Evaluator switch']}  "
           f"·  Investigate {phases['Investigation']}  ·  Mitigate {phases['Mitigation']}  ·  Roll back {phases['Rollback']}.")


def architecture(fig, progress, data, static):
    ax = next(iter(panels(fig, 1, 1, left=0.045, right=0.97, bottom=0.1, top=0.825)))
    ax.set(xlim=(-0.035, 1.020), ylim=(0, 1))
    ax.set_axis_off()
    node = {
        "user": (0.075, 0.80, "User request", BLUE), "rag": (0.245, 0.80, "RAG application\nTrace created", BLUE),
        "retrieval": (0.415, 0.80, "Retrieve and\nassemble evidence", BLUE),
        "inference": (0.585, 0.80, "LLM inference", BLUE),
        "validation": (0.755, 0.80, "Output validation\nGuardrail", ORANGE),
        "delivery": (0.925, 0.80, "Reply or refusal", BLUE),
        "instrument": (0.245, 0.52, "Telemetry\ninstrumentation", GREEN),
        "signals": (0.415, 0.52, "Metrics, logs,\nand traces", GREEN),
        "evaluate": (0.585, 0.52, "Sampled async\nsemantic evaluation", PURPLE),
        "store": (0.755, 0.52, "Evaluation storage\nJoined by trace ID", PURPLE),
        "dashboard": (0.415, 0.26, "Monitoring\ndashboards", SLATE),
        "alerts": (0.585, 0.26, "SLO alerts", SLATE),
        "review": (0.755, 0.26, "Human review", SLATE),
        "investigate": (0.925, 0.26, "Incident\ninvestigation", SLATE),
        "correct": (0.755, 0.06, "Corrective deployment", SLATE),
    }
    edges = [
        ("user", "rag"), ("rag", "retrieval"), ("retrieval", "inference"), ("inference", "validation"),
        ("validation", "delivery"), ("rag", "instrument"), ("instrument", "signals"), ("signals", "evaluate"),
        ("evaluate", "store"), ("signals", "dashboard"), ("store", "review"), ("dashboard", "alerts"),
        ("alerts", "review"), ("review", "investigate"), ("investigate", "correct"),
    ]
    ax.text(0.01, 0.957, "Serving + guardrails", color=BLUE, weight="bold")
    ax.text(0.01, 0.65, "Evidence and telemetry", color=GREEN, weight="bold")
    ax.text(0.01, 0.38, "Monitoring and response", color=SLATE, weight="bold")
    for src, dst in edges:
        x0, y0, _, _ = node[src]
        x1, y1, _, _ = node[dst]
        color = node[dst][3]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={
            "arrowstyle": "->", "color": color, "linewidth": 1.5, "shrinkA": 33, "shrinkB": 33,
        }, zorder=1)
    ax.annotate("", xy=(0.49, 0.26), xytext=(0.70, 0.47), arrowprops={
        "arrowstyle": "->", "color": PURPLE, "linewidth": 1.3, "connectionstyle": "arc3,rad=.30",
    }, zorder=1)
    ax.plot([0.679, -0.012, -0.012, 0.245], [0.06, 0.06, 0.902, 0.902],
            color=SLATE, linestyle="--", linewidth=1.1, zorder=1)
    ax.annotate("", xy=(0.245, 0.862), xytext=(0.245, 0.902),
                arrowprops={"arrowstyle": "->", "color": SLATE, "linestyle": "--"}, zorder=1)
    ax.text(0.355, 0.079, "Reviewed rollout updates the serving configuration", ha="center", color=SLATE, fontsize=8)
    for x, y, text, color in node.values():
        height = 0.118 if y > 0.1 else 0.090
        ax.add_patch(FancyBboxPatch((x - 0.073, y - height / 2), 0.146, height, boxstyle="round,pad=.006",
                                    ec=color, fc="white", linewidth=1.4, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, weight="bold", color=color, zorder=3)
    path1 = ("user", "rag", "retrieval", "inference", "validation", "delivery")
    path2 = ("rag", "instrument", "signals", "evaluate", "store", "review", "investigate", "correct")
    if not static:
        for path, p, color in ((path1, min(1, 1.5 * progress), BLUE), (path2, max(0, (progress - 0.20) / 0.80), PURPLE)):
            at = min((len(path) - 1) * p, len(path) - 1.001)
            start, end = node[path[int(at)]], node[path[int(at) + 1]]
            portion = at % 1
            point = [start[i] + (end[i] - start[i]) * portion for i in (0, 1)]
            ax.scatter(*point, s=88, color=color, edgecolor="white", linewidth=0.9, zorder=4)
    ax.text(0.06, 0.533, "req-042 / trace-042", color=GREEN, weight="bold", ha="center", fontsize=8)
    ax.text(0.908, 0.522, "trace-042", color=PURPLE, ha="center", weight="bold", fontsize=8)
    footer(fig, "Conceptual local model  ·  Blue: request  ·  Orange: guardrail  ·  Green: observability  "
           "·  Violet: evaluation  ·  Slate: monitoring and incident response.")


DRAW = {
    "groundedness": groundedness, "toxicity": toxicity, "latency": latency, "streaming": streaming,
    "context": context, "cost": cost, "pareto": pareto, "sampling": sampling,
    "evaluator": evaluator, "monitoring": monitoring, "architecture": architecture,
}


def render(path: Path, name: str, title: str, question: str, data: dict, frames: int, fps: int) -> None:
    """Render PNG for an instructive fixed state or GIF for a bounded trajectory."""
    data = dict(data)
    if name == "context":
        data["context"] = models.context_series(18, 5, 360, 8_000)
    elif name == "cost":
        data["cost_draws"] = np.asarray(data["draws"])
    elif name == "monitoring":
        data["monitor"] = rolling_monitor(simulate_events(data["bank"]), MonitoringPolicy(**data["policy"]))
    large = name in {"monitoring", "architecture"}
    dimensions = (13.5, 8.8 if name == "monitoring" else 7.0) if large else (11.5, 6.8)
    if path.suffix == ".png" and name == "evaluator":
        dimensions = (8.0, 5.6)
    fig = plt.figure(figsize=dimensions, dpi=76 if data["quick"] else 95)

    def frame(progress: float) -> None:
        fig.clear()
        figure_header(fig, title, question)
        DRAW[name](fig, progress, data, path.suffix == ".png")

    try:
        if path.suffix == ".png":
            frame(1.0)
            fig.savefig(path, facecolor=PAPER)
        else:
            timeline = np.linspace(0, 1, frames)
            animation = FuncAnimation(fig, frame, frames=timeline, interval=1_000 / fps, cache_frame_data=False)
            animation.save(path, writer=PillowWriter(fps=fps), dpi=fig.dpi, savefig_kwargs={"facecolor": PAPER})
    finally:
        plt.close(fig)
