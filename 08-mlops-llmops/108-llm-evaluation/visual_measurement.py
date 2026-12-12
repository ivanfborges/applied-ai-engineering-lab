"""Judge-error, annotation and interval experiments."""

from itertools import product

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from evaluation_metrics import agreement, confusion, proportion_intervals
from visual_render import (
    BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, bars, caption, choose_scenario,
    classification_heatmap, mpl_confusion, plotly_bars,
)


def _matrix(result):
    return [[result["tn"], result["fp"]], [result["fn"], result["tp"]]]


def judge_calibration(lab):
    candidate = lab.candidate
    reference = ~candidate["reference_pass"]
    actual = confusion(reference, candidate["judge_failure"])
    rng = np.random.default_rng(lab.seed + 9)
    rank = rng.permutation(len(candidate))
    draw = rng.random(len(candidate))
    scenarios = {"Shared candidate": actual}
    for prevalence, sensitivity, specificity in product((.02, .20, .50), (.35, .80), (.85, .99)):
        truth = rank < round(len(candidate) * prevalence)
        flag = draw < np.where(truth, sensitivity, 1 - specificity)
        label = f"Prev {prevalence:.0%} · Sens {sensitivity:.0%} · Spec {specificity:.0%}"
        scenarios[label] = confusion(truth, flag)
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Confusion matrix", "Evaluator measures"))
    metric_names = ["accuracy", "precision", "recall", "f1", "specificity", "kappa"]
    groups = []
    for name, result in scenarios.items():
        measures = {key: result[key] for key in metric_names}
        figure.add_trace(classification_heatmap(_matrix(result), metrics=measures), row=1, col=1)
        figure.add_trace(plotly_bars(metric_names, measures.values(), name="Measured", color=PURPLE),
                         row=1, col=2)
        undefined = [key for key, value in measures.items() if value is None]
        figure.add_trace(go.Scatter(x=undefined, y=[.05] * len(undefined), mode="text",
                                    text=["Undefined"] * len(undefined),
                                    showlegend=False), row=1, col=2)
        groups.append((name, 3))
    choose_scenario(figure, groups, title="Judge operating point")
    figure.update_xaxes(title="Judged label", row=1, col=1)
    figure.update_yaxes(title="Synthetic reference", row=1, col=1, autorange="reversed")
    figure.update_yaxes(title="Score", range=[-.22, 1.05], row=1, col=2)
    figure.update_xaxes(tickangle=-30, row=1, col=2)
    lab.export.html(figure, "09_judge_confusion_matrix.html", "Calibrating a binary judge",
                    "Failure is positive; false negatives are missed failures")

    picks = [0, 1, 2, 4, 8, 12]
    rows = list(scenarios.items())

    def render(fig, i):
        label, row = rows[i]
        caption(fig, label, f"{row['fn']} missed failures · {row['fp']} false alarms")
        left, right = fig.subplots(1, 2)
        mpl_confusion(left, _matrix(row))
        values = [row[key] if row[key] is not None else 0 for key in metric_names]
        bars(right, metric_names, values, color=[BLUE, PURPLE, RED, GRAY, GREEN, ORANGE])
        for position, key in enumerate(metric_names):
            if row[key] is None:
                right.text(position, 0, "undefined", rotation=90, ha="center", va="bottom", color=RED)
        right.tick_params(axis="x", labelrotation=40, labelsize=8)
        right.set(ylim=(-.22, 1.05), ylabel="Measured score")

    lab.export.gif("09_judge_calibration.gif", picks, render)
    lab.export.csv(pd.DataFrame([dict(scenario=name, **row) for name, row in rows]),
                   "09_judge_calibration.csv")
    return scenarios


def judge_biases(lab):
    rng = np.random.default_rng(lab.seed + 10)
    n = len(lab.candidate)
    quality = rng.uniform(.2, .75, n)
    alternate = rng.uniform(.2, .75, n)
    length = rng.integers(30, 401, n)
    score = np.clip(quality + .24 * (length - 30) / 370 + rng.normal(0, .025, n), 0, 1)
    paired_first = quality + .10 > alternate
    paired_second = quality > alternate + .10
    first_is_a = rng.random(n) < .5
    randomized = np.where(first_is_a, paired_first, paired_second)
    noise = rng.normal(0, .045, n)
    other_family = np.clip(quality + noise, 0, 1)
    own_family = np.clip(quality + noise + .07, 0, 1)
    repeats = np.clip(.62 + rng.normal(0, .10, 120), 0, 1)
    bands = np.digitize(quality, [.37, .55])
    table = pd.DataFrame({"quality": quality, "alternate_quality": alternate, "length": length,
                          "judge_score": score, "a_wins_a_first": paired_first,
                          "a_wins_b_first": paired_second, "a_wins_randomized": randomized,
                          "other_family_score": other_family, "own_family_score": own_family,
                          "quality_band": bands})
    labels = ["Quality only", "A first", "B first", "Randomized"]
    shares = [float(array.mean()) for array in (quality > alternate, paired_first, paired_second, randomized)]
    figure = make_subplots(rows=2, cols=2, subplot_titles=(
        "Position", "Verbosity within quality bands", "Family attribution", "Repeated same answer"))
    figure.add_trace(plotly_bars(labels, shares, name="A wins"), row=1, col=1)
    for band in range(3):
        sample = table.loc[table["quality_band"].eq(band)]
        figure.add_trace(go.Scattergl(x=sample["length"], y=sample["judge_score"], mode="markers",
                                      name=f"Quality band {band + 1}", opacity=.54), row=1, col=2)
    figure.add_trace(go.Box(y=other_family, name="Other family", marker_color=BLUE), row=2, col=1)
    figure.add_trace(go.Box(y=own_family, name="Own family", marker_color=PURPLE), row=2, col=1)
    figure.add_trace(go.Histogram(x=repeats, name="Repeated scores", marker_color=ORANGE), row=2, col=2)
    figure.update_xaxes(title="Response length (words)", row=1, col=2)
    figure.update_xaxes(title="Score of an unchanged reply", row=2, col=2)
    figure.update_yaxes(title="Judge score", row=1, col=2)
    figure.update_yaxes(title="A win share", row=1, col=1, range=[0, 1])
    lab.export.html(figure, "10_judge_biases.html", "Four synthetic judge biases",
                    "Identical quality can receive different judgments", height=790)

    def draw_position(fig, end):
        reversals = int((paired_first != paired_second).sum())
        caption(fig, "A/B order swap", f"{reversals}/{n} pairs reverse when order is swapped")
        ax = fig.subplots()
        bars(ax, labels[:end], shares[:end], color=[GRAY, BLUE, PURPLE, GREEN][:end])
        ax.set(ylim=(0, 1), ylabel="Share preferring A")
        ax.axhline(shares[0], color=GRAY, linestyle=":")

    def draw_verbosity(fig):
        caption(fig, "Length bonus within true-quality strata", "Quality and length are generated independently")
        ax = fig.subplots()
        for band, color in enumerate([BLUE, PURPLE, GREEN]):
            local = table.loc[table["quality_band"].eq(band)].sort_values("length")
            ax.scatter(local["length"], local["judge_score"], color=color, alpha=.42, s=20,
                       label=f"Quality band {band + 1}")
            fitted = np.polyfit(local["length"], local["judge_score"], 1)
            ax.plot(local["length"], np.polyval(fitted, local["length"]), color=color)
        ax.set(xlabel="Response length (words)", ylabel="Judge score")
        ax.legend()

    lab.export.gif("10_position_bias.gif", list(range(1, 5)), draw_position)
    lab.export.image("10_verbosity_bias.png", draw_verbosity)
    lab.export.csv(table, "10_judge_biases.csv")
    lab.export.csv(pd.DataFrame({"repeat": np.arange(len(repeats)), "score": repeats}), "10_repeats.csv")
    return {"order_reversal_rate": float((paired_first != paired_second).mean()),
            "a_win_share": dict(zip(labels, shares)), "family_bonus": float((own_family - other_family).mean()),
            "repeat_sd": float(repeats.std(ddof=1))}


def human_agreement(lab):
    rng = np.random.default_rng(lab.seed + 11)
    n = len(lab.candidate)
    order = rng.permutation(n)
    reviewer_draws = rng.random((2, n))
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Independent labels", "Raw and chance-adjusted"))
    outputs = {}
    labels = []
    traces = []
    for prevalence, error_a, error_b in ((.02, .03, .07), (.02, .10, .18),
                                          (.20, .03, .07), (.20, .10, .18),
                                          (.50, .03, .07), (.50, .10, .18), (.50, .03, .18)):
        gold = order < round(n * prevalence)
        a = gold ^ (reviewer_draws[0] < error_a)
        b = gold ^ (reviewer_draws[1] < error_b)
        result = agreement(a, b)
        label = f"Prev {prevalence:.0%} · A error {error_a:.0%} · B error {error_b:.0%}"
        outputs[label] = {**result, "adjudicated_failures": int(gold.sum()),
                          "disagreements": int((a != b).sum())}
        table = pd.DataFrame({"scenario": label, "adjudicated_failure": gold, "reviewer_a": a,
                              "reviewer_b": b, "disagreement": a != b})
        labels.append(table)
        limited = table.sample(min(32, n), random_state=11)
        figure.add_trace(go.Heatmap(
            x=limited.index, y=["Reviewer A", "Reviewer B", "Disagreement", "Adjudicated"],
            z=limited[["reviewer_a", "reviewer_b", "disagreement", "adjudicated_failure"]].to_numpy().T.astype(int),
            zmin=0, zmax=1, showscale=False, colorscale=[[0, "#e1e9f1"], [1, PURPLE]],
        ), row=1, col=1)
        figure.add_trace(plotly_bars(["Raw agreement", "Expected", "Kappa"], result.values(),
                                     name="Agreement"), row=1, col=2)
        traces.append((label, 2))
    choose_scenario(figure, traces, title="Annotator assumptions")
    figure.update_xaxes(title="Case index (32 sampled for display)", row=1, col=1, type="category")
    figure.update_yaxes(range=[-.2, 1.02], row=1, col=2)
    lab.export.html(figure, "11_human_agreement.html", "Human agreement sandbox",
                    "Two simulated annotators and an adjudicated fixture")
    lab.export.csv(pd.concat(labels).rename_axis("case_index").reset_index(), "11_annotations.csv")

    def draw(fig):
        caption(fig, "Raw and chance-adjusted agreement can diverge", "Reviewers make independent synthetic errors")
        ax = fig.subplots()
        first, last = list(outputs)[0], list(outputs)[4]
        index = np.arange(3)
        for k, (name, color) in enumerate(((first, BLUE), (last, PURPLE))):
            ax.bar(index + (k - .5) * .33, [outputs[name][key] for key in ("observed", "expected", "kappa")],
                   width=.33, color=color, label=name)
        ax.set(xticks=index, xticklabels=["Raw", "Expected", "Kappa"], ylim=(-.1, 1.05), ylabel="Agreement")
        ax.legend(fontsize=8)

    lab.export.image("11_annotation_agreement.png", draw)
    return outputs


def uncertainty(lab):
    sizes = [20, 50, 100, 200, 500, 1000, 5000]
    rates = [0, .02, .5, .9, .98, 1]
    records = []
    figure = go.Figure()
    groups = []
    for p in rates:
        rows = [{"n": n, "successes": round(p * n), **proportion_intervals(round(p * n), n)} for n in sizes]
        records.append(rows)
        means = [row["rate"] for row in rows]
        for key, color in (("wilson", BLUE), ("normal", ORANGE)):
            lo, hi = np.array([row[key] for row in rows]).T
            figure.add_trace(go.Scatter(
                x=sizes, y=means, name=key.title(), mode="lines+markers", line=dict(color=color),
                error_y=dict(type="data", symmetric=False, array=hi - means, arrayminus=means - lo),
                customdata=np.column_stack([hi - lo, [row["se"] for row in rows],
                                            [row["successes"] for row in rows]]),
                hovertemplate="n=%{x} · successes=%{customdata[2]:.0f}<br>Rate=%{y:.2%}<br>"
                              "Width=%{customdata[0]:.3f} · SE=%{customdata[1]:.3f}<extra></extra>",
            ))
        groups.append((f"Target rate {p:.0%}", 2))
    choose_scenario(figure, groups, title="Observed proportion scenario")
    figure.update_xaxes(type="log", title="Case count", tickvals=sizes)
    figure.update_yaxes(title="Rate and 95% interval", range=[-.07, 1.07], tickformat=".0%")
    lab.export.html(figure, "12_confidence_intervals.html", "Uncertainty across sample sizes",
                    "Wilson and untruncated normal intervals use integer success counts")

    def render(fig, frame):
        caption(fig, f"{sizes[frame]} cases", "Same target proportions; Wilson and normal 95% intervals")
        ax = fig.subplots()
        for rows, y in zip(records, range(len(records))):
            row = rows[frame]
            for key, color, offset in (("wilson", BLUE, .13), ("normal", ORANGE, -.13)):
                low, high = row[key]
                ax.hlines(y + offset, low, high, color=color, lw=3)
                ax.plot(row["rate"], y + offset, "o", color=color)
            ax.text(.49, y + .17 if y != 2 else y + .42,
                    f"{row['successes']}/{row['n']} · SE {row['se']:.3f}", fontsize=8, ha="center")
        ax.plot([], [], color=BLUE, label="Wilson")
        ax.plot([], [], color=ORANGE, label="Normal approximation")
        ax.set(xlim=(-.08, 1.08), ylim=(-.55, len(rates) - .35),
               yticks=range(len(rates)), yticklabels=[f"Target {p:.0%}" for p in rates], xlabel="Pass rate")
        ax.legend(loc="center right", fontsize=8)

    lab.export.gif("12_statistical_uncertainty.gif", list(range(len(sizes))), render)
    flat = [dict(target=p, **row) for p, group in zip(rates, records) for row in group]
    lab.export.csv(pd.json_normalize(flat), "12_confidence_intervals.csv")
    return flat
