"""Case-level evaluation, regression and gate experiments."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from evaluation_metrics import faithfulness, pass_rates, quality_gate, transitions, weighted_score
from synthetic_data import CANDIDATE, VERSIONS, version
from visual_render import (
    BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, bars, caption, choose_scenario, plotly_bars,
)

DIMENSIONS = ("correctness", "faithfulness", "relevance", "completeness",
              "citation_valid", "abstention_correct")


def version_metrics(data):
    baseline = version(data, VERSIONS[0])
    rows = []
    for name in VERSIONS:
        candidate = version(data, name).loc[baseline.index]
        rates = pass_rates(candidate["reference_pass"], candidate["category"])
        pairs = transitions(baseline["reference_pass"], candidate["reference_pass"])
        dimensions = {dimension: float(candidate[dimension].dropna().astype(float).mean())
                      for dimension in DIMENSIONS}
        rows.append({
            "version": name, **dimensions, "critical": float(candidate.loc[
                candidate["critical"], "reference_pass"].mean()),
            "critical_failures": int((~candidate.loc[candidate["critical"], "reference_pass"]).sum()),
            "overall": rates["micro"], "macro": rates["macro"], **pairs,
            "slices": rates["slices"], "counts": rates["counts"],
            "denominators": {key: int(candidate[key].notna().sum()) for key in DIMENSIONS},
        })
    return rows


def pipeline(lab):
    case = lab.candidate
    row = case.loc["D1"]
    counts = [
        len(case), len(case), int(case["response"].ne("").sum()),
        int(case["deterministic_pass"].sum()), int((~case["judge_failure"]).sum()),
        int(case["reference_pass"].sum()), int(case["reference_pass"].sum()),
        lab.summary[CANDIDATE]["pass_to_fail"], lab.summary[CANDIDATE]["critical_failures"],
        int(lab.summary[CANDIDATE]["critical"] >= .95),
    ]
    stages = ["Golden dataset", "Run application", "Response recorded", "Deterministic",
              "Simulated judge", "Reference review", "Aggregation", "Regression",
              "Quality gates", "Decision"]
    units = ["cases", "attempts", "responses", "passes", "accepts", "passes",
             "passes", "new failures", "critical failures", "release authorized"]
    story = [
        "Use the frozen question and its evidence", "Replay model-replacement behavior",
        row["response"], "The cited identifier exists and the output contract passes",
        "The judge accepts the answer", "The synthetic reference rejects the contradiction",
        "Compute overall and slice pass rates", "Compare outcomes on the same IDs",
        "Apply the independent critical floor (95%)", "BLOCKED" if not counts[-1] else "ALLOWED",
    ]
    positions = [(i, 1) for i in range(5)] + [(i, 0) for i in reversed(range(5))]

    def draw(fig, frame):
        caption(fig, "From golden case to release decision", f"Step {frame + 1}/10 · Case D1")
        ax = fig.subplots()
        ax.set(xlim=(-.58, 4.58), ylim=(-.65, 1.65))
        ax.axis("off")
        for i, ((x, y), title) in enumerate(zip(positions, stages)):
            if i:
                ax.annotate("", (x, y), positions[i - 1], arrowprops=dict(arrowstyle="->", color=GRAY))
            color = GRAY if i > frame else BLUE
            if i <= frame and i in (5, 7, 8, 9):
                color = RED if i != 8 else ORANGE
            ax.text(x, y, f"{i + 1:02d}  {title}", ha="center", va="center", color="white",
                    fontsize=8, bbox=dict(boxstyle="round,pad=.45", facecolor=color, edgecolor="white"))
        x, y = positions[frame]
        ax.scatter(x, y + .19, s=90, color=GREEN if frame < 5 else RED, marker="D", zorder=4)
        ax.text(2, -.39, f"{story[frame]}\n{counts[frame]} {units[frame]}",
                ha="center", va="center", fontsize=11, wrap=True)

    lab.export.gif("01_evaluation_pipeline.gif", list(range(10)), draw)
    auto_accept = row["deterministic_pass"] and not row["judge_failure"]
    return dict(zip(stages, counts)) | {
        "case": "D1", "auto_accept_reference_fail": bool(auto_accept and not row["reference_pass"])
    }


def coverage(lab):
    case = lab.candidate
    poor = case.loc[case["category"].isin(["Factual QA", "Summarization", "Numerical extraction"])]
    poor = pd.concat([poor] * (len(case) // len(poor) + 1)).iloc[:len(case)]
    categories = sorted(case["category"].unique())
    failure_types = sorted(case["failure_type"].unique())
    groups = {"Broad coverage": case, "Routine-only workload": poor}

    def cross(table):
        return pd.crosstab(
            table["category"].to_numpy(), table["failure_type"].to_numpy(),
            rownames=["category"], colnames=["failure_type"],
        ).reindex(index=categories, columns=failure_types, fill_value=0)

    panels = []
    figure = make_subplots(rows=1, cols=2, column_widths=[.62, .38],
                           subplot_titles=("Category × observed failure", "Golden case attributes"))
    for name, table in groups.items():
        labels = {"Critical": table["critical"], "Edge": table["edge_case"],
                  "Abstain expected": table["expected_behavior"].eq("abstain"),
                  "Held-out": table["split"].eq("held-out")}
        tally = {key: int(mask.sum()) for key, mask in labels.items()}
        figure.add_trace(go.Heatmap(z=cross(table).to_numpy(), x=failure_types, y=categories,
                                    colorscale="Blues", colorbar=dict(x=.61, title="Rows")), row=1, col=1)
        figure.add_trace(plotly_bars(tally, tally.values(), name=name), row=1, col=2)
        panels.append((name, 2))
        export = cross(table).stack().rename("count").reset_index()
        lab.export.csv(export, f"02_{name.split()[0].lower()}_coverage.csv")
    choose_scenario(figure, panels, title="Workload composition")
    figure.update_xaxes(tickangle=-35, row=1, col=1)
    lab.export.html(figure, "02_dataset_coverage_interactive.html", "Golden dataset coverage",
                    "Compare equal row counts and unique critical coverage")

    def draw(fig):
        caption(fig, "Same number of rows, different coverage", "Repeated routine cases conceal missing risks")
        left, right = fig.subplots(1, 2)
        maximum = max(cross(table).to_numpy().max() for table in groups.values())
        for ax, (name, table) in zip((left, right), groups.items()):
            matrix = cross(table)
            image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=maximum)
            ax.set(title=f"{name}\n{len(table)} rows, {table.index.nunique()} unique",
                   yticks=range(len(categories)), yticklabels=categories,
                   xticks=range(len(failure_types)), xticklabels=failure_types)
            ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        fig.colorbar(image, ax=[left, right], label="Row count", shrink=.7)

    lab.export.image("02_golden_dataset_coverage.png", draw)
    return {name: {"rows": len(table), "unique": table.index.nunique(),
                   "critical": int(table["critical"].sum()),
                   "held_out": int(table["split"].eq("held-out").sum())}
            for name, table in groups.items()}


def grounding(lab):
    table = lab.candidate.dropna(subset=["faithfulness", "completeness"]).reset_index()
    figure = go.Figure()
    # The offsets expose repeated discrete scores. Hover reports the original values.
    offsets = np.random.default_rng(lab.seed).uniform(-.035, .035, (len(table), 2))
    table["x"] = table["faithfulness"] + offsets[:, 0]
    table["y"] = table["correctness"] + offsets[:, 1]
    for category, group in table.groupby("category", sort=False):
        figure.add_trace(go.Scatter(
            x=group["x"], y=group["y"], mode="markers", name=category,
            marker=dict(size=7 + 9 * group["completeness"], opacity=.65),
            customdata=group[["question", "source_context", "response", "reference_answer",
                              "failure_type", "faithfulness", "correctness", "completeness"]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>Evidence: %{customdata[1]}<br>"
                          "Answer: %{customdata[2]}<br>Reference: %{customdata[3]}<br>"
                          "%{customdata[4]} · F=%{customdata[5]:.2f} · C=%{customdata[6]} · "
                          "completeness=%{customdata[7]:.2f}<extra></extra>",
        ))
    figure.add_vline(x=.5, line_dash="dot")
    figure.add_hline(y=.5, line_dash="dot")
    for x, y, label in ((.21, .78, "Correct / unsupported"), (.76, .78, "Correct / faithful"),
                        (.21, .23, "Incorrect / unsupported"), (.76, .23, "Incorrect / faithful")):
        figure.add_annotation(x=x, y=y, text=label, showarrow=False, bgcolor="white")
    figure.update_xaxes(title="Claim support (jittered)", range=[-.08, 1.08])
    figure.update_yaxes(title="Verified correctness (jittered)", range=[-.08, 1.08])
    lab.export.html(figure, "03_correctness_vs_faithfulness.html", "Correctness and faithfulness",
                    "Point size is required-fact coverage; dotted lines are illustrative")
    quadrant = table.assign(grounded=table["faithfulness"] >= .5).groupby(
        ["correctness", "grounded"]).size()
    return {f"correct={c}, grounded={f}": int(n) for (c, f), n in quadrant.items()}


def similarity(lab):
    examples = [
        ("Reference", "The administrative appeal was timely and remains open.", True),
        ("Paraphrase", "The challenge met the deadline and is still pending.", True),
        ("Negation", "The administrative appeal was not timely and remains open.", False),
        ("Contradiction", "The administrative appeal was timely and is now closed.", False),
        ("Same topic", "The administrative appeal was filed late and rejected.", False),
        ("Unrelated", "Orchids grow in humid tropical forests.", False),
        ("Paraphrase 2", "The administrative appeal was on time and remains open.", True),
    ]
    table = pd.DataFrame(examples, columns=["label", "text", "correct"])
    matrix = TfidfVectorizer().fit_transform(table["text"])
    table["cosine"] = cosine_similarity(matrix, matrix[0]).ravel()
    coordinates = TruncatedSVD(n_components=3, random_state=lab.seed).fit_transform(matrix)
    table[["svd_x", "svd_y", "svd_z"]] = coordinates
    display = table.iloc[1:]
    figure = go.Figure()
    for correct, group in table.groupby("correct"):
        figure.add_trace(go.Scatter3d(
            x=group["svd_x"], y=group["svd_y"], z=group["svd_z"], mode="markers+text",
            name="Correct" if correct else "Incorrect", text=group["label"],
            customdata=group[["text", "cosine"]].to_numpy(),
            marker=dict(size=7, color=GREEN if correct else RED),
            hovertemplate="%{customdata[0]}<br>Original-space cosine: %{customdata[1]:.3f}<extra></extra>",
        ))
    figure.update_scenes(xaxis_title="SVD 1", yaxis_title="SVD 2", zaxis_title="SVD 3")
    lab.export.html(figure, "04_similarity_vs_correctness_3d.html", "Lexical proximity and correctness",
                    "SVD coordinates visualize TF-IDF; hover reports the original-space cosine")

    def draw(fig):
        caption(fig, "Overlap can reward a negation", "Original-space cosine · manually assigned factual labels")
        ax = fig.subplots()
        ax.scatter(display["cosine"], list(range(len(display))),
                   c=[GREEN if correct else RED for correct in display["correct"]], s=90)
        ax.set(xlim=(-.04, 1.04), xlabel="TF-IDF cosine to reference", yticks=range(len(display)),
               yticklabels=[f"{label} · {'correct' if ok else 'incorrect'}"
                            for label, ok in zip(display["label"], display["correct"])])
        ax.grid(axis="x")

    lab.export.image("04_similarity_failure_examples.png", draw)
    lab.export.csv(table, "04_similarity.csv")
    return {row.label: round(row.cosine, 4) for row in display.itertuples()}


def regression(lab):
    measures = (*DIMENSIONS, "overall", "critical")
    pairs = ("pass_to_pass", "fail_to_pass", "pass_to_fail", "fail_to_fail")
    names = [key.replace("_", " ").title() for key in measures]
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Application measures", "Paired transitions"))
    groups = []
    for name, row in lab.summary.items():
        figure.add_trace(plotly_bars(names, [row[key] for key in measures], name=name,
                                     color=PURPLE), row=1, col=1)
        figure.add_trace(go.Bar(x=list(pairs), y=[row[key] for key in pairs], name=name,
                                marker_color=[GRAY, GREEN, RED, ORANGE]), row=1, col=2)
        groups.append((name, 2))
    figure.update_yaxes(title="Rate", range=[0, 1.03], row=1, col=1)
    figure.update_yaxes(title="Cases", row=1, col=2)
    figure.update_xaxes(tickangle=-30, row=1, col=1)
    choose_scenario(figure, groups, title="Application version")
    lab.export.html(figure, "05_version_comparison.html", "Paired version comparison",
                    "Every version is compared against the same baseline case IDs")

    def draw(fig, name):
        result = lab.summary[name]
        caption(fig, name, f"Paired delta {100 * result['delta']:+.1f} pp · "
                f"{result['pass_to_fail']} newly failing cases")
        left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.32, 1]})
        bars(left, names, [result[key] for key in measures], color=PURPLE)
        left.plot(names, [lab.summary[VERSIONS[0]][key] for key in measures], "o",
                  color=BLUE, label="Baseline")
        left.tick_params(axis="x", labelrotation=55, labelsize=7)
        left.set(ylim=(0, 1.05), ylabel="Rate")
        left.legend(loc="lower left", fontsize=8)
        bars(right, ["Pass → pass", "Fail → pass", "Pass → fail", "Fail → fail"],
             [result[key] for key in pairs], color=[GRAY, GREEN, RED, ORANGE])
        right.tick_params(axis="x", labelrotation=40, labelsize=8)
        right.set(ylim=(0, len(lab.baseline)), ylabel="Case count")

    lab.export.gif("05_regression_testing.gif", list(VERSIONS), draw)
    return lab.summary


def imbalance(lab):
    case = lab.candidate
    routine = case.loc[case["category"].eq("Factual QA")]
    rows = []
    for copies in [1, 2, 4, 8, 16, 32, 64]:
        workload = pd.concat([case] + [routine] * (copies - 1), ignore_index=True)
        result = pass_rates(workload["reference_pass"], workload["category"])
        critical = workload.loc[workload["critical"], "reference_pass"]
        rows.append({"copies": copies, "rows": len(workload), "micro": result["micro"],
                     "macro": result["macro"], "critical": float(critical.mean()),
                     "failures": int((~workload["reference_pass"]).sum()), **result["slices"]})
    table = pd.DataFrame(rows)
    lab.export.csv(table, "06_reweighted_workload.csv")

    def draw(fig, frame):
        row = rows[frame]
        caption(fig, "Reweighting easy cases changes the micro-average",
                f"{row['rows']} rows · {row['failures']} failure rows (duplicates count)")
        left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1]})
        for key, color in (("micro", BLUE), ("macro", PURPLE), ("critical", RED)):
            left.plot(table["copies"][:frame + 1], table[key][:frame + 1], "o-", label=key, color=color)
        left.axhline(.9, color=ORANGE, linestyle="--", label="Illustrative floor")
        left.set(xscale="log", xlim=(.9, 72), ylim=(.6, 1.01),
                 xlabel="Factual QA duplication multiplier", ylabel="Pass rate")
        left.legend(loc="lower right", fontsize=8)
        slices = list(lab.summary[CANDIDATE]["slices"])
        right.barh(slices, [row[name] for name in slices], color=GRAY)
        right.set(xlim=(0, 1), xlabel="Category pass rate")
        right.tick_params(axis="y", labelsize=8)

    lab.export.gif("06_aggregate_vs_slice_metrics.gif", list(range(len(rows))), draw)
    lab.export.image("06_slice_analysis.png", lambda fig: draw(fig, len(rows) - 1))
    return {"initial": rows[0], "final": rows[-1]}


GATE_POLICIES = {
    "Strict grounding": ([.4, .4, .2], [.85, .85, .90]),
    "Relevance emphasis": ([.30, .20, .50], [.88, .85, .90]),
    "Relaxed illustration": ([.45, .35, .20], [.80, .80, .80]),
}
GATE_DIMENSIONS = ("correctness", "faithfulness", "relevance")


def gates(lab):
    figure = go.Figure()
    groups, decisions = [], []
    grid = np.linspace(0.55, 1, 17)
    xx, yy = np.meshgrid(grid, grid)
    cx, fy, rz = np.meshgrid(grid[::2], grid[::2], grid[::2])
    for name, (weights, minima) in GATE_POLICIES.items():
        weight = dict(zip(GATE_DIMENSIONS, weights))
        floors = dict(zip(("weighted", "correctness", "faithfulness"), minima))
        z = (minima[0] - weights[0] * xx - weights[1] * yy) / weights[2]
        figure.add_trace(go.Surface(x=xx, y=yy, z=np.where((z >= .55) & (z <= 1), z, np.nan),
                                    showscale=False, opacity=.38, name="Weighted floor",
                                    colorscale=[[0, PURPLE], [1, PURPLE]], hoverinfo="skip"))
        for x, y, z, label in (
            (np.full_like(xx, minima[1]), xx, yy, "Correctness floor"),
            (xx, np.full_like(xx, minima[2]), yy, "Faithfulness floor"),
        ):
            figure.add_trace(go.Surface(x=x, y=y, z=z, showscale=False, opacity=.22,
                                        name=label, colorscale=[[0, ORANGE], [1, ORANGE]],
                                        hoverinfo="skip", showlegend=True))
        region = ((weights[0] * cx + weights[1] * fy + weights[2] * rz >= minima[0])
                  & (cx >= minima[1]) & (fy >= minima[2]))
        for accepted, mask in (("Accepted region", region), ("Rejected region", ~region)):
            figure.add_trace(go.Scatter3d(x=cx[mask], y=fy[mask], z=rz[mask], mode="markers",
                                         marker=dict(size=2, opacity=.22,
                                                     color=GREEN if accepted.startswith("Accepted") else RED),
                                         name=accepted, hoverinfo="skip"))
        for label, record in lab.summary.items():
            scores = {key: record[key] for key in GATE_DIMENSIONS}
            overall = weighted_score(scores, weight)
            result = quality_gate(dict(scores, weighted=overall), floors)
            decisions.append({"policy": name, "version": label, "weighted": overall,
                              "accepted": result["accepted"], "blocked": ", ".join(result["blocked"]),
                              "weighted_floor": minima[0], "correctness_floor": minima[1],
                              "faithfulness_floor": minima[2], **scores})
        rows = decisions[-len(VERSIONS):]
        figure.add_trace(go.Scatter3d(
            x=[row["correctness"] for row in rows], y=[row["faithfulness"] for row in rows],
            z=[row["relevance"] for row in rows], mode="markers", name="Version",
            marker=dict(size=7, color=[GREEN if row["accepted"] else RED for row in rows],
                        line=dict(color="white", width=1)),
            text=[f"{r['version']} · weighted {r['weighted']:.1%} · {r['blocked'] or 'passes'}"
                  for r in rows], hovertemplate="%{text}<extra></extra>",
        ))
        groups.append((name, 6))
    choose_scenario(figure, groups, title="Release policy")
    figure.update_scenes(
        xaxis=dict(title="Correctness", range=[.55, 1]), yaxis=dict(title="Faithfulness", range=[.55, 1]),
        zaxis=dict(title="Relevance", range=[.55, 1]),
    )
    lab.export.html(figure, "07_quality_gate_3d.html", "Quality gate geometry",
                    "A weighted floor and two independent minimums define the accepted region")
    table = pd.DataFrame(decisions)
    lab.export.csv(table, "07_quality_gates.csv")

    def draw(fig, name):
        local = table.loc[table["policy"].eq(name)]
        _, minima = GATE_POLICIES[name]
        caption(fig, name, "Green clears all floors; red violates at least one")
        ax = fig.subplots()
        ax.barh(local["version"], local["weighted"], color=[GREEN if a else RED for a in local["accepted"]])
        ax.axvline(minima[0], color=BLUE, linestyle="--", label="Weighted score floor")
        for i, row in enumerate(local.itertuples()):
            ax.text(.57, i, row.blocked or "Passes all gates", va="center", color="white", fontsize=9)
        ax.set(xlim=(.55, 1), xlabel="Weighted score")
        ax.legend(loc="lower right", fontsize=8)

    lab.export.gif("07_quality_gate_animation.gif", list(GATE_POLICIES), draw)
    return decisions


def claims(lab):
    examples = [
        ("Answer with an unsupported extra claim",
         [("Appeal filed on March 10", "supported"),
          ("Appeal was timely", "supported"), ("Fine reduced by 50% [D1]", "insufficient")], 2, 3),
        ("Faithful but incomplete", [("Appeal filed on March 10", "supported")], 1, 3),
        ("Contradiction with a valid citation", [("Appeal was late [D1]", "contradicted")], 0, 3),
        ("No factual assertions", [], 0, 3),
    ]
    frames = [(i, n) for i, (_, claims_, _, _) in enumerate(examples) for n in range(len(claims_) + 1)]
    colors = {"supported": GREEN, "contradicted": RED, "insufficient": ORANGE}

    def draw(fig, frame):
        i, count = frame
        label, annotations, covered, required = examples[i]
        caption(fig, label, "Predefined claim labels · citation existence is a separate check")
        ax = fig.subplots()
        ax.axis("off")
        ax.text(.02, .9, "D1: filed March 10, within deadline; process still open.",
                transform=ax.transAxes, fontsize=11, color=BLUE)
        response = ". ".join(text for text, _ in annotations) or "Insufficient evidence"
        ax.text(.02, .77, f"Reply: {response}", transform=ax.transAxes, fontsize=10)
        evaluated = annotations[:count]
        for j, (claim, status) in enumerate(evaluated):
            ax.text(.05, .65 - .11 * j, f"{claim}  →  {status}", color=colors[status],
                    transform=ax.transAxes)
        score = faithfulness(status for _, status in evaluated)
        supported = sum(status == "supported" for _, status in evaluated)
        result = f"{supported}/{count} = {score:.0%}" if score is not None else "undefined (0 assessed claims)"
        ax.text(.02, .17, f"Faithfulness: {result}\nCompleteness on full reply: {covered}/{required}",
                transform=ax.transAxes, fontsize=12)

    lab.export.gif("08_claim_level_faithfulness.gif", frames, draw)
    return [{"scenario": label, "faithfulness": faithfulness(status for _, status in annotations),
             "completeness": covered / required, "annotations": annotations}
            for label, annotations, covered, required in examples]
