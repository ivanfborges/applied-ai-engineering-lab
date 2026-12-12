"""Paired inference, relative preference, evaluator costs and release decisions."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from evaluation_metrics import (
    agreement, bootstrap_deltas, confusion, pareto_front, percentile_interval, quality_gate,
    transitions, weighted_score, win_rate,
)
from synthetic_data import CANDIDATE, VERSIONS, version
from visual_cases import GATE_DIMENSIONS, GATE_POLICIES
from visual_render import (
    BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, bars, caption, choose_scenario,
    classification_heatmap, plotly_bars,
)

MARGIN = .02


def interval_decision(low, high, margin=MARGIN):
    if low > -margin:
        return "Non-inferiority supported"
    if high < -margin:
        return "Beyond the allowed degradation"
    return "Inconclusive"


def bootstrap(lab):
    baseline = lab.baseline["reference_pass"].to_numpy(dtype=int)
    rng = np.random.default_rng(lab.seed + 13)
    parity = baseline.copy()
    passes, failures = np.flatnonzero(baseline), np.flatnonzero(1 - baseline)
    swaps = min(round(.06 * len(baseline)), len(passes), len(failures))
    # Equal numbers of repairs and regressions center this scenario at zero.
    parity[rng.choice(passes, size=swaps, replace=False)] = 0
    parity[rng.choice(failures, size=swaps, replace=False)] = 1
    variants = {
        "Improvement scenario": version(lab.data, "Improved guardrails")["reference_pass"].to_numpy(dtype=int),
        "Near parity scenario": parity,
        "Degradation scenario": np.where(rng.random(len(baseline)) < .18, 0, baseline),
    }
    overview = {}
    distributions = []
    pairing = pd.DataFrame({"case_id": lab.baseline.index, "baseline": baseline, **variants})
    lab.export.csv(pairing, "13_pairs.csv")
    figure = go.Figure()
    labels = []
    for name, candidate in variants.items():
        paired = bootstrap_deltas(baseline, candidate, draws=lab.draws, seed=lab.seed)
        independent = bootstrap_deltas(baseline, candidate, draws=lab.draws, seed=lab.seed, paired=False)
        bounds = percentile_interval(paired)
        overview[name] = {"delta": float((candidate - baseline).mean()), "paired_95": bounds,
                          "independent_95": percentile_interval(independent),
                          "decision": interval_decision(*bounds)}
        distributions.append(pd.DataFrame({"scenario": name, "draw": np.arange(lab.draws),
                                           "paired": paired, "independent": independent}))
        bins = np.linspace(min(paired.min(), independent.min()) - .001,
                           max(paired.max(), independent.max()) + .001, 27)
        for values, label, color in ((paired, "Paired", BLUE), (independent, "Independent", ORANGE)):
            counts, edges = np.histogram(values, bins=bins)
            figure.add_trace(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=counts, name=label,
                                    marker_color=color, opacity=.56, width=np.diff(edges),
                                    hovertemplate="%{x:+.1%} · %{y} draws<extra>%{fullData.name}</extra>"))
        figure.add_trace(go.Scatter(
            x=[bounds[0], bounds[1]], y=[0, 0], mode="lines+markers", line=dict(color=GREEN, width=8),
            name=f"95% paired interval · {overview[name]['decision']}",
        ))
        labels.append((name, 3))
    choose_scenario(figure, labels, title="Application scenario")
    figure.update_layout(barmode="overlay")
    figure.add_vline(x=0, line_color=GRAY, line_dash="dot", annotation_text="Zero")
    figure.add_vline(x=-MARGIN, line_color=RED, line_dash="dash", annotation_text="−2 pp margin")
    figure.update_xaxes(title="Candidate minus baseline (proportion scale)", tickformat="+.0%")
    figure.update_yaxes(title="Resampled draws")
    lab.export.html(figure, "13_non_inferiority.html", "Paired bootstrap and the release margin",
                    "Select a scenario; compare paired and independent resampling")
    lab.export.csv(pd.concat(distributions), "13_bootstrap_draws.csv")

    sample = variants["Near parity scenario"]
    stream = distributions[1]
    deltas = sample - baseline
    selected = rng.integers(len(baseline), size=9)
    phases = ["Original outcomes", "Per-case differences", "Resample indices",
              "Recompute the mean", "Build the distribution", "Estimate and compare"]
    lines = [
        f"Baseline: {baseline[:9].tolist()}\nCandidate: {sample[:9].tolist()}",
        f"First nine paired differences: {deltas[:9].tolist()}\n"
        f"Full sample delta: {deltas.mean():+.1%}",
        f"One illustrative resample (nine draws): {selected.tolist()}\n"
        "A repeated index repeats both outcomes.",
        f"Selected differences: {deltas[selected].tolist()}\n"
        f"Example mean over nine draws: {deltas[selected].mean():+.1%}",
    ]

    def render(fig, frame):
        caption(fig, phases[frame], "Paired bootstrap samples the same case IDs for both versions")
        ax = fig.subplots()
        if frame < 4:
            ax.axis("off")
            ax.text(.05, .50, lines[frame], transform=ax.transAxes, fontsize=13, linespacing=1.6)
            return
        count = lab.draws if frame == 5 else min(240, lab.draws)
        bins = np.linspace(min(stream["paired"].min(), stream["independent"].min()) - .01,
                           max(stream["paired"].max(), stream["independent"].max()) + .01, 25)
        ax.hist(stream["paired"][:count], bins=bins, color=BLUE, alpha=.7, label=f"Paired · {count} draws")
        ax.hist(stream["independent"][:count], bins=bins, color=ORANGE, alpha=.45, label="Independent")
        ax.axvline(0, color=GRAY, linestyle=":", label="Zero")
        ax.axvline(-MARGIN, color=RED, linestyle="--", label="−2 pp")
        if frame == 5:
            limits = overview["Near parity scenario"]["paired_95"]
            ax.axvspan(*limits, color=GREEN, alpha=.18, label="Paired 95% interval")
            ax.set_title(interval_decision(*limits), loc="left", fontsize=10)
        ax.set(xlabel="Candidate minus baseline (proportion scale)", ylabel="Draw count")
        ax.legend(fontsize=8)

    lab.export.gif("13_paired_bootstrap.gif", list(range(6)), render)
    lab.export.image("13_bootstrap_distribution.png", lambda fig: render(fig, 5))
    return overview


def pairwise(lab):
    # Preference simulates a rubric emphasizing style, while absolute acceptance uses the case rubric.
    rng = np.random.default_rng(lab.seed + 14)
    baseline = lab.baseline["reference_pass"].to_numpy(dtype=bool)
    common = rng.normal(0, .1, len(baseline))
    rows, details = [], []
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Relative preference", "Absolute outcomes"))
    for name in VERSIONS[1:]:
        candidate = version(lab.data, name)["reference_pass"].to_numpy(dtype=bool)
        preference_gap = .24 * (candidate.astype(int) - baseline) + .13 + common
        outcome = np.where(preference_gap > .05, "A wins",
                           np.where(preference_gap < -.05, "B wins", "Tie"))
        details.append(pd.DataFrame({"version": name, "case_id": lab.baseline.index, "B_pass": baseline,
                                     "A_pass": candidate, "preference_gap": preference_gap, "outcome": outcome}))
        wins, losses, ties = [int((outcome == label).sum()) for label in ("A wins", "B wins", "Tie")]
        paired = transitions(baseline, candidate)
        row = {"version_A": name, "A wins": wins, "B wins": losses, "ties": ties,
               "adjusted_win": win_rate(wins, losses, ties),
               "A_absolute_pass": float(candidate.mean()), "B_absolute_pass": float(baseline.mean()),
               "A_critical_pass": lab.summary[name]["critical"], "critical_floor": .95,
               "both_pass": paired["pass_to_pass"], "both_fail": paired["fail_to_fail"],
               "A_only": paired["fail_to_pass"], "B_only": paired["pass_to_fail"],
               "A_wins_both_fail": int(((outcome == "A wins") & ~candidate & ~baseline).sum())}
        rows.append(row)
        figure.add_trace(go.Bar(x=["A wins", "B wins", "Ties"], y=[wins, losses, ties],
                                name=f"A adjusted wins {row['adjusted_win']:.1%}",
                                marker_color=[PURPLE, BLUE, GRAY]), row=1, col=1)
        figure.add_trace(go.Bar(x=["Both pass", "A only", "B only", "Both fail"],
                                y=[row[key] for key in ("both_pass", "A_only", "B_only", "both_fail")],
                                name=f"A critical pass {row['A_critical_pass']:.1%} (95% floor)",
                                marker_color=[GREEN, PURPLE, BLUE, RED]), row=1, col=2)
    choose_scenario(figure, [(row["version_A"], 2) for row in rows], title="Version A (B is baseline)")
    figure.update_yaxes(title="Cases")
    lab.export.html(figure, "14_win_rate_vs_acceptability.html", "Preferred versus acceptable",
                    "Pairwise preference includes an illustrative style advantage for A")

    def draw(fig, count):
        row = rows[count]
        caption(fig, row["version_A"], f"A wins {row['adjusted_win']:.1%} after half-credit for ties")
        left, right = fig.subplots(1, 2)
        bars(left, ["A wins", "B wins", "Ties"], [row["A wins"], row["B wins"], row["ties"]],
             color=[PURPLE, BLUE, GRAY])
        left.set(ylabel="Cases", title="Relative")
        bars(right, ["A overall", "B overall", "A critical"],
             [row[key] for key in ("A_absolute_pass", "B_absolute_pass", "A_critical_pass")],
             color=[PURPLE, BLUE, RED])
        right.axhline(.95, color=ORANGE, linestyle="--", label="Critical floor")
        right.set(ylim=(0, 1.03), ylabel="Pass rate", title="Absolute")
        right.legend(fontsize=8)

    lab.export.gif("14_pairwise_evaluation.gif", list(range(len(rows))), draw)
    lab.export.csv(pd.concat(details), "14_pairwise_preferences.csv")
    return rows


def strategy_results(candidate, seed):
    rng = np.random.default_rng(seed + 15)
    failure = ~candidate["reference_pass"].to_numpy(dtype=bool)
    det = ~candidate["deterministic_pass"].to_numpy(dtype=bool)
    judge_flag = candidate["judge_failure"].to_numpy(dtype=bool)
    critical = candidate["critical"].to_numpy(dtype=bool)
    human_flag = rng.random(len(failure)) < np.where(failure, .94, .03)
    none, all_cases = np.zeros_like(failure), np.ones_like(failure)
    low_risk_spot_check = rng.random(len(failure)) < .12
    strategies = (
        ("Deterministic only", all_cases, none, none),
        ("Judge only", none, all_cases, none),
        ("Human only", none, none, all_cases),
        ("Deterministic → judge", all_cases, ~det, none),
        ("Hybrid selective review", all_cases, ~det, ~det & (critical | judge_flag)),
        ("Risk-based routing", all_cases, ~det & critical, ~det & (critical | low_risk_spot_check)),
    )
    records, details = [], []
    for name, uses_deterministic, uses_judge, uses_human in strategies:
        flagged = (det & uses_deterministic) | np.where(uses_human, human_flag, uses_judge & judge_flag)
        counts = confusion(failure, flagged)
        metrics = {"strategy": name, "cost_units": float((
            .005 * uses_deterministic + candidate["judge_cost_units"].to_numpy() * uses_judge
            + .95 * uses_human).sum()),
            "coverage": float((uses_judge | uses_human).mean()),
            "recall": counts["recall"], "missed_failures": counts["fn"],
            "failure_false_acceptance": 1 - counts["recall"] if counts["recall"] is not None else None,
            "latency_s_per_case": float((.001 * uses_deterministic + .35 * uses_judge + 22 * uses_human).mean()),
            "review_workload": int(uses_human.sum()),
            "critical_recall": confusion(failure[critical], flagged[critical])["recall"]}
        records.append(metrics)
        details.append(pd.DataFrame({"case_id": candidate.index, "strategy": name, "det": uses_deterministic,
                                     "judge": uses_judge, "human": uses_human, "failure": failure,
                                     "simulated_human_flag": human_flag, "flagged": flagged}))
    frontier = pareto_front([row["cost_units"] for row in records], [row["coverage"] for row in records],
                            [row["recall"] for row in records]) if failure.any() else []
    for i, row in enumerate(records):
        row["pareto"] = i in frontier
    return records, pd.concat(details)


def tradeoffs(lab):
    records, details = strategy_results(lab.candidate, lab.seed)
    table = pd.DataFrame(records)
    figure = go.Figure()
    for on_frontier, group in table.groupby("pareto"):
        figure.add_trace(go.Scatter3d(
            x=group["cost_units"], y=group["coverage"], z=group["recall"], mode="markers",
            text=group["strategy"], name="Non-dominated" if on_frontier else "Dominated",
            marker=dict(size=8, color=GREEN if on_frontier else GRAY),
            customdata=group[["latency_s_per_case", "failure_false_acceptance", "review_workload",
                              "critical_recall"]].to_numpy(),
            hovertemplate="%{text}<br>Cost %{x:.1f} · coverage %{y:.1%} · recall %{z:.1%}<br>"
                          "Mean latency %{customdata[0]:.2f}s · false acceptance %{customdata[1]:.1%}<br>"
                          "Reviews %{customdata[2]} · critical recall %{customdata[3]:.1%}<extra></extra>",
        ))
    figure.update_scenes(xaxis_title="Cost (hypothetical units)", yaxis_title="Semantic review coverage",
                         zaxis_title="Failure recall")
    lab.export.html(figure, "15_cost_reliability_tradeoffs_3d.html", "Evaluation trade-offs",
                    "Pareto dominance uses cost, semantic coverage and failure recall")

    def draw(fig):
        caption(fig, "Evaluation cost versus failure recall", "Point size indicates semantic review coverage")
        ax = fig.subplots()
        for i, row in enumerate(records):
            ax.scatter(row["cost_units"], row["recall"], s=50 + 180 * row["coverage"],
                       color=GREEN if row["pareto"] else GRAY)
            ax.annotate(row["strategy"], (row["cost_units"], row["recall"]),
                        xytext=(7 if i in (0, 1, 4) else -7, (11 if i % 2 else -13)),
                        textcoords="offset points", fontsize=8,
                        ha="left" if i in (0, 1, 4) else "right")
        ax.set(xlabel="Total hypothetical cost units", ylabel="Failure detection recall", ylim=(0, 1.09))
        ax.grid()

    lab.export.image("15_evaluation_pareto_frontier.png", draw)
    lab.export.csv(table, "15_strategy_metrics.csv")
    lab.export.csv(details, "15_case_routes.csv")
    return records


def dashboard(lab):
    figure = make_subplots(
        rows=3, cols=3, subplot_titles=(
            "Paired pass rates", "Case transitions", "Judge confusion",
            "Critical and overall", "Paired interval", "Reviewer agreement",
            "Release floors", "Evaluator cost", "Decision",
        ),
        vertical_spacing=.11, horizontal_spacing=.09,
    )
    groups, reports = [], []
    rng = np.random.default_rng(lab.seed + 16)
    left_draw, right_draw = rng.random((2, len(lab.baseline)))
    scenarios = (("Strict gate / hybrid", "Strict grounding", .95, "Hybrid selective review"),
                 ("Relaxed gate / risk route", "Relaxed illustration", .85, "Risk-based routing"))
    for name in (CANDIDATE, *[v for v in VERSIONS[1:] if v != CANDIDATE]):
        other = version(lab.data, name)
        row = lab.summary[name]
        failure = ~other["reference_pass"].to_numpy()
        stats = confusion(failure, other["judge_failure"])
        a, b = failure ^ (left_draw < .06), failure ^ (right_draw < .12)
        agree = agreement(a, b)
        low, high = percentile_interval(bootstrap_deltas(
            lab.baseline["reference_pass"], other["reference_pass"], draws=lab.draws, seed=lab.seed))
        costs, _ = strategy_results(other, lab.seed)
        for label, gate_name, critical_floor, strategy in scenarios:
            weights, floors = GATE_POLICIES[gate_name]
            measured = {key: row[key] for key in GATE_DIMENSIONS}
            score = weighted_score(measured, dict(zip(GATE_DIMENSIONS, weights)))
            thresholds = dict(zip(("weighted", "correctness", "faithfulness", "critical"),
                                  [*floors, critical_floor]))
            measured = dict(measured, weighted=score, critical=row["critical"])
            result = quality_gate(measured, thresholds)
            delta_status = interval_decision(low, high)
            selected_cost = next(item for item in costs if item["strategy"] == strategy)
            accepted = result["accepted"] and low > -MARGIN
            blocked = result["blocked"] + ([] if low > -MARGIN else ["paired uncertainty"])
            reports.append({"version": name, "scenario": label, "critical_failures": row["critical_failures"],
                            "delta": row["delta"], "paired_95": [low, high],
                            "interval_status": delta_status, "judge": stats, "agreement": agree,
                            "cost": selected_cost, "thresholds": thresholds, "measured": measured,
                            "accepted": accepted, "blocked": blocked})
            x = ["Overall", *row["slices"]]
            ref = lab.summary[VERSIONS[0]]
            figure.add_trace(plotly_bars(x, [ref["overall"], *ref["slices"].values()],
                                         name="Baseline"), row=1, col=1)
            figure.add_trace(plotly_bars(x, [row["overall"], *row["slices"].values()],
                                         name="Candidate", color=PURPLE), row=1, col=1)
            keys = ("pass_to_pass", "fail_to_pass", "pass_to_fail", "fail_to_fail")
            figure.add_trace(go.Bar(x=["P→P", "F→P", "P→F", "F→F"], y=[row[key] for key in keys],
                                    name="Paired transition", marker_color=[GRAY, GREEN, RED, ORANGE]), row=1, col=2)
            figure.add_trace(classification_heatmap([[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]],
                                                   metrics={"failure recall": stats["recall"]}), row=1, col=3)
            figure.add_trace(plotly_bars(["Baseline overall", "Candidate overall", "Critical"],
                                         [ref["overall"], row["overall"], row["critical"]],
                                         name=f"{row['critical_failures']} critical failures",
                                         color=PURPLE), row=2, col=1)
            figure.add_trace(go.Scatter(x=[low, high], y=[0, 0], mode="lines+markers",
                                        line=dict(color=BLUE, width=6), name="Paired 95%"), row=2, col=2)
            figure.add_trace(go.Scatter(x=[row["delta"], -MARGIN, 0], y=[0, 0, 0], mode="markers",
                                        marker=dict(color=[PURPLE, RED, GRAY], size=10), name="Delta / margin / zero"),
                             row=2, col=2)
            figure.add_trace(plotly_bars(["Observed", "Expected", "Kappa"], agree.values(), name="Agreement"),
                             row=2, col=3)
            figure.add_trace(plotly_bars(thresholds, [measured[k] for k in thresholds],
                                         name="Measured", color=PURPLE), row=3, col=1)
            figure.add_trace(go.Scatter(x=list(thresholds), y=list(thresholds.values()), mode="markers",
                                        marker=dict(symbol="line-ew", size=18, color=RED, line=dict(width=2)),
                                        name="Floor"), row=3, col=1)
            figure.add_trace(plotly_bars([strategy], [selected_cost["cost_units"]], name="Cost units",
                                         color=GRAY), row=3, col=2)
            figure.add_trace(go.Scatter(
                x=[0], y=[0], mode="text", text=[("<b>ALLOW</b>" if accepted else "<b>HOLD</b>")
                                                + "<br>" + "<br>".join(blocked)],
                textfont=dict(size=15, color=GREEN if accepted else RED), name="Decision",
            ), row=3, col=3)
            groups.append((f"{name} · {label}", 12))
    choose_scenario(figure, groups, title="Candidate and release scenario")
    figure.update_layout(barmode="group", showlegend=False)
    for trace in figure.data:
        if isinstance(trace, go.Heatmap):
            trace.showscale = False
    figure.update_xaxes(tickangle=-42, row=1, col=1, tickfont=dict(size=9))
    figure.update_yaxes(autorange="reversed", row=1, col=3)
    figure.update_xaxes(tickformat="+.0%", title="Candidate − baseline (proportion)", row=2, col=2)
    figure.update_yaxes(showticklabels=False, row=2, col=2)
    figure.update_xaxes(visible=False, range=[-1, 1], row=3, col=3)
    figure.update_yaxes(visible=False, range=[-1, 1], row=3, col=3)
    lab.export.html(figure, "16_llm_evaluation_dashboard.html", "LLM evaluation release dashboard",
                    "Select a candidate and policy; decisions use slice floors and a paired margin", height=1050)
    lab.export.csv(pd.json_normalize(reports), "16_release_decisions.csv")
    return reports
