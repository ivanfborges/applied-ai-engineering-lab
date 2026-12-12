"""Quality, uncertainty and exposure charts."""

import json

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from plotly.subplots import make_subplots

from visual_data import (
    COST_LIMIT, LATENCY_LIMIT, QUALITY_FLOOR, REGRESSION_MARGIN, RISK_LEVELS, ROLLOUT_LEVELS, SAMPLE_SIZES,
    confidence_intervals, expected_failures, quality_decision, zero_failure_upper,
)
from visual_render import PALETTE, VERSION_COLORS

GREEN, RED, BLUE, ORANGE = (PALETTE[k] for k in ("healthy", "regressed", "active", "holding"))
REGION = ListedColormap(["#f8e2e5", "#d8eee4"])


def behavior(export, evidence):
    versions = list(evidence)
    definitions = (
        ("Unit checks", "pass %", lambda row: 100 * np.mean(list(row["unit_checks"].values())), 100),
        ("Integration", "pass %", lambda row: 100 * np.mean(list(row["integration_checks"].values())), 100),
        ("Smoke-style", "pass %", lambda row: 100 * np.mean(list(row["smoke_checks"].values())), 100),
        ("Answer + citation correctness", "case %", lambda row: 100 * row["quality"], 100 * QUALITY_FLOOR),
        ("Citation validity", "issued citation %", lambda row: 100 * row["valid_citations"] / row["citation_count"], None),
        ("Abstention correctness", "critical case %", lambda row: 100 * row["correct_abstentions"] / row["abstention_count"], 100),
        ("Critical failures", "cases", lambda row: len(row["critical_failures"]), 0),
        ("Simulated p95 latency", "seconds", lambda row: row["p95_seconds"], LATENCY_LIMIT),
        ("Simulated inference cost", "USD/request", lambda row: row["mean_cost_usd"], COST_LIMIT),
    )
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    chart = make_subplots(rows=3, cols=3, subplot_titles=[item[0] for item in definitions], vertical_spacing=.13)
    result = {}
    for index, (ax, (title, unit, metric, limit)) in enumerate(zip(axes.flat, definitions, strict=True)):
        values = [float(metric(row)) for row in evidence.values()]
        result[title] = dict(zip(versions, values, strict=True))
        bars = ax.bar(versions, values, color=VERSION_COLORS, width=.58)
        labels = [f"{value:.3f}" if unit == "USD/request" else f"{value:.1f}" for value in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.set(title=title, ylabel=unit, ylim=(0, 1.27 * max(*values, limit or 0, .001)))
        ax.grid(axis="y", alpha=.6)
        ax.set_axisbelow(True)
        row, col = divmod(index, 3)
        chart.add_trace(go.Bar(x=versions, y=values, marker_color=VERSION_COLORS,
                               text=labels, textposition="auto", showlegend=False), row + 1, col + 1)
        chart.update_yaxes(title_text=unit, range=[0, ax.get_ylim()[1]], row=row + 1, col=col + 1)
        if limit is not None:
            ax.axhline(limit, color=ORANGE, linestyle="--", linewidth=1.2)
            chart.add_hline(y=limit, line_dash="dash", line_color=ORANGE, row=row + 1, col=col + 1)
    fig.suptitle("Synthetic release evidence · dashed lines mark illustrative acceptance limits", fontsize=16)
    chart.update_layout(height=850)
    name = "02_behavioral_regression_dashboard"
    export.png(name, fig)
    export.html(name, "Software checks and behavioral evaluation",
                "Compare separate denominators and units. Citation validity measures source identity among issued citations. "
                "Latency and price are simulated. The local CLI uses behavioral and contract gates.", chart)
    return result


def gate(export, evidence):
    baseline = round(evidence["stable"]["quality"] * 100, 2)
    minimum, margin, candidate = 100 * QUALITY_FLOOR, 100 * REGRESSION_MARGIN, 100 * evidence["healthy"]["quality"]
    x, y = np.linspace(0, 100, 201), np.linspace(0, 30, 91)

    def surfaces(base, floor):
        line = base - y
        return (x[None, :] >= np.maximum(floor, line[:, None])).astype(int), line

    grid, line = surfaces(baseline, minimum)

    def draw(ax, selected, tolerance):
        outcome = quality_decision(baseline / 100, minimum / 100, tolerance / 100, selected / 100)
        ax.clear()
        ax.pcolormesh(x, y, grid, cmap=REGION, vmin=0, vmax=1, shading="nearest")
        ax.axvline(minimum, color=ORANGE, linestyle="--", label="Absolute quality floor")
        ax.plot(line, y, color=BLUE, linewidth=2, label="Relative quality boundary")
        ax.scatter(selected, tolerance, color=GREEN if outcome["approved"] else RED,
                   s=78, marker="D", edgecolors="white", zorder=5, clip_on=False, label="Selected candidate")
        ax.text(.03, .94, "REJECTED", transform=ax.transAxes, color=RED)
        ax.text(.86, .94, "ACCEPTED", transform=ax.transAxes, color=GREEN)
        status = "PASS" if outcome["approved"] else "BLOCK"
        ax.set(xlim=(65, 101), ylim=(0, 30), xlabel="Candidate quality (%)",
               ylabel="Allowed regression (percentage points)",
               title=f"{status} · selected {selected:.1f}% · effective floor {outcome['effective_minimum']:.2%}")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)

    figure, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    draw(ax, candidate, margin)
    export.png("03_evaluation_gate_heatmap", figure)
    figure, ax = plt.subplots(figsize=(8.8, 5.8), layout="constrained")
    export.gif("03_threshold_sensitivity", figure, lambda state: draw(ax, *state),
               [(quality, tolerance) for quality, tolerance in zip(
                   np.linspace(86, 96, 12), [0, 0, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8], strict=True)])
    chart = go.Figure([
        go.Heatmap(x=x.tolist(), y=y.tolist(), z=grid.tolist(), showscale=False, zmin=0, zmax=1,
                   colorscale=[[0, "#f8e2e5"], [1, "#d8eee4"]],
                   hovertemplate="Quality %{x:.1f}%<br>Tolerance %{y:.1f} pp<extra></extra>"),
        go.Scatter(x=[minimum, minimum], y=[0, 30], name="Absolute floor", line={"color": ORANGE, "dash": "dash"}),
        go.Scatter(x=line.tolist(), y=y.tolist(), name="Relative boundary", line={"color": BLUE}),
        go.Scatter(x=[candidate], y=[margin], mode="markers", name="Selected",
                   marker={"symbol": "diamond", "size": 13, "color": GREEN}),
    ])
    chart.update_layout(xaxis={"title": "Candidate quality (%)", "range": [0, 101]},
                        yaxis_title="Allowed regression (pp)")
    options = (("baseline", "Baseline quality (%)", baseline, 100),
               ("minimum", "Minimum quality (%)", minimum, 100),
               ("margin", "Allowed regression (pp)", margin, 30),
               ("candidate", "Candidate quality (%)", candidate, 100))
    controls = '<div class="fields">' + "".join(
        f'<label>{label}<input id="{key}" type="number" value="{value}" min="0" max="{upper}" step="0.01"></label>'
        for key, label, value, upper in options
    ) + '</div><output id="decision" aria-live="polite"></output>'
    script = """
const plot = document.getElementById('plot');
const fields = ['baseline','minimum','margin','candidate'].map(id => document.getElementById(id));
function updateGate() {
    if (fields.some(field => field.value === '' || !field.validity.valid)) return;
    const [base, floor, margin, candidate] = fields.map(field => Math.round(Number(field.value)*100));
    const limit = Math.max(floor, base-margin);
    const absolute = candidate >= floor, relative = candidate >= base-margin;
    const y = plot.data[0].y, x = plot.data[0].x;
    const boundary = Array.from(y, v => (base - Math.round(v*100))/100);
    const z = Array.from(y, v => Array.from(x, q => Math.round(q*100)>=Math.max(floor,base-Math.round(v*100))?1:0));
    Plotly.restyle(plot, {z:[z]}, [0]);
    Plotly.restyle(plot, {x:[[floor/100,floor/100]]}, [1]);
    Plotly.restyle(plot, {x:[boundary]}, [2]);
    Plotly.restyle(plot, {x:[[candidate/100]], y:[[margin/100]],
        'marker.color': absolute && relative ? '#087856' : '#b63b4d'}, [3]);
    document.getElementById('decision').textContent = (absolute && relative ? 'Eligible' : 'Blocked')
        + ' | Absolute ' + (absolute?'pass':'fail') + ' | Relative ' + (relative?'pass':'fail')
        + ' | Effective floor ' + (limit/100).toFixed(2) + '%';
}
fields.forEach(field => field.addEventListener('input', updateGate));
updateGate();
"""
    export.html("03_evaluation_gate_interactive", "Quality gate decision boundaries",
                "Green means both quality requirements pass. The baseline starts at the fixture value rounded to 0.01 percentage points. "
                "The selected point can move independently of the boundary.", chart, controls, script)
    return {"baseline_display_percent": baseline, "candidate_percent": candidate, "minimum_percent": minimum,
            "margin_pp": margin, **quality_decision(baseline / 100, minimum / 100, margin / 100, candidate / 100)}


def bootstrap(export, scenarios):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharex=True)
    chart = make_subplots(rows=1, cols=2, subplot_titles=list(scenarios))
    for column, (ax, (title, data)) in enumerate(zip(axes, scenarios.items(), strict=True), 1):
        means = np.array(data["means"]) * 100
        color = GREEN if data["passes"] else RED
        ax.hist(means, bins=29, color=color, alpha=.62)
        status = "PASS" if data["passes"] else "BLOCK"
        ax.set(title=f"{title} · n={data['n']} · {status}", xlabel="Paired mean change (pp)", ylabel="Resamples")
        chart.add_trace(go.Histogram(x=means.tolist(), nbinsx=29, marker_color=color, showlegend=False), 1, column)
        for value, label, ink in (
            (data["delta"], "Observed", BLUE), (data["lower_bound"], "95% lower bound", color),
            (-data["margin"], "Policy margin", ORANGE),
        ):
            ax.axvline(100 * value, color=ink, linestyle="--", label=f"{label} {100 * value:+.1f} pp")
            chart.add_vline(x=100 * value, line_color=ink, line_dash="dash", row=1, col=column)
        ax.legend(fontsize=8)
        chart.update_xaxes(title_text="Paired mean change (pp)", row=1, col=column)
        chart.update_yaxes(title_text="Resamples", row=1, col=column)
    fig.suptitle("Actual paired bootstrap means · the lower bound must clear the margin")
    export.png("04_bootstrap_distribution", fig)
    comparison = " · ".join(
        f"{title}: n={row['n']}, delta {100 * row['delta']:+.1f} pp, lower bound {100 * row['lower_bound']:+.1f} pp, "
        f"{'pass' if row['passes'] else 'blocked'}"
        for title, row in scenarios.items()
    )
    export.html("04_bootstrap_comparison", "Paired bootstrap comparison",
                "Blue marks the observed change, orange the margin, and the scenario color the one-sided lower bound. " + comparison,
                chart)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    first = next(iter(scenarios.values()))
    count = len(first["means"])

    def draw(frame):
        title, data, step = frame
        sample = data["first_indices"][:20]
        baseline = np.asarray(data["baseline"])
        candidate = np.asarray(data["candidate"])
        differences = np.asarray(data["differences"])
        axes[0].clear()
        axes[1].clear()
        if step == 0:
            axes[0].step(range(20), baseline[:20], label="Stable", color=VERSION_COLORS[0], where="mid")
            axes[0].scatter(range(20), candidate[:20], label="Candidate", color=BLUE, marker="x")
            axes[0].legend(loc="upper right")
            axes[0].set(title="Original paired scores · first 20 shown", xlabel="Pair position")
        else:
            selected = list(range(20)) if step == 1 else sample
            axes[0].bar(range(20), differences[selected], color=BLUE)
            axes[0].set_xticks(range(20), [str(index + 1) for index in selected], fontsize=8)
            axes[0].set(title="Per-case differences" if step == 1 else "First bootstrap draw · repeated IDs are allowed",
                        xlabel="Source pair ID", ylim=(-1.2, 1.2), ylabel="Candidate − stable")
        if step >= 3:
            means = np.asarray(data["means"]) * 100
            keep = [12, 40, 120, max(1, count // 2), count][step - 3]
            axes[1].hist(means[:keep], bins=np.linspace(min(means.min(), -3), max(means.max(), 4), 30), color=BLUE, alpha=.7)
            axes[1].set(title=f"Empirical means · {min(keep, count):,} of {count:,} draws",
                        xlabel="Paired mean change (pp)", ylabel="Draws")
            if keep >= count:
                color = GREEN if data["passes"] else RED
                axes[1].axvline(-100 * data["margin"], color=ORANGE, label="Policy margin", linestyle="--")
                axes[1].axvline(100 * data["lower_bound"], color=color, label=f"Bound {100 * data['lower_bound']:+.1f} pp")
                axes[1].set_title("PASS · lower bound clears margin" if data["passes"] else "BLOCK · lower bound below margin")
                axes[1].legend()
        else:
            axes[1].set_axis_off()
            axes[1].text(.5, .52, "Draw n pair IDs with replacement, then average their differences.",
                         ha="center", transform=axes[1].transAxes)
        if step >= 3:
            axes[1].set_axis_on()
        fig.suptitle(f"{title} · {data['n']} pairs · observed change {100 * data['delta']:+.1f} pp")

    frames = [(title, data, step) for title, data in scenarios.items() for step in range(8) for _ in range(2)]
    export.gif("04_paired_bootstrap", fig, draw, frames)
    return scenarios


def acceptance(export, points):
    bounds = [(100 * QUALITY_FLOOR, 100), (0, LATENCY_LIMIT), (0, COST_LIMIT)]
    corners = [(x, y, z) for x in bounds[0] for y in bounds[1] for z in bounds[2]]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    triangles = [(a, b, c) for face in faces for a, b, c in ((face[0], face[1], face[2]), (face[0], face[2], face[3]))]
    a, b, c = zip(*corners, strict=True)
    i, j, k = zip(*triangles, strict=True)
    chart = go.Figure(go.Mesh3d(x=a, y=b, z=c, i=i, j=j, k=k, color=GREEN, opacity=.17,
                                name="Numeric feasible volume", hoverinfo="skip", showlegend=True))

    def groups():
        for label, color, symbol in (
            ("Eligible", GREEN, "circle"), ("Rejected", RED, "x"), ("Critical veto", ORANGE, "diamond"),
        ):
            rows = [p for p in points if label == (
                "Critical veto" if p["critical"] else "Rejected" if p["reasons"] else "Eligible")]
            yield label, color, symbol, rows

    def coords(rows):
        return ([100 * row["quality"] for row in rows], [row["p95_seconds"] for row in rows],
                [row["mean_cost_usd"] for row in rows])

    highlight = {"Stable", "Healthy", "Regressed", "Inclusive boundary", "Inside volume, unsafe"}
    for label, color, symbol, rows in groups():
        chart.add_scatter3d(x=coords(rows)[0], y=coords(rows)[1], z=coords(rows)[2],
                            mode="markers", name=label, marker={"color": color, "symbol": symbol,
                            "size": [8 if row["name"] in highlight else 4 for row in rows]},
                            text=[f"{row['name']}<br>Critical failures: {row['critical']}<br>"
                                  + ("; ".join(row["reasons"]) or "Eligible") for row in rows],
                            hovertemplate="%{text}<br>Quality %{x:.1f}%<br>p95 %{y:.2f} s<br>Cost $%{z:.4f}<extra></extra>")
    chart.update_layout(scene={"xaxis_title": "Answer correctness (%)", "yaxis_title": "p95 latency (s)",
                               "zaxis_title": "Mean cost (USD/request)", "xaxis": {"range": [62, 102]}},
                        height=620)
    export.html("05_multiobjective_acceptance_region", "Multi-objective acceptance region",
                "Rotate and hover over the orange diamond inside the translucent box. It meets all three numeric limits "
                "and still fails the separate critical-safety requirement. Larger marks identify the reference releases and boundary cases.",
                chart)

    def projection():
        fig = plt.figure(figsize=(9, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        ax.add_collection3d(Poly3DCollection([[corners[j] for j in face] for face in faces],
                                            facecolor=GREEN, edgecolor=GREEN, alpha=.12))
        for label, color, symbol, rows in groups():
            ax.scatter(*coords(rows), c=color, marker={"circle": "o", "x": "x", "diamond": "D"}[symbol],
                       s=[51 if row["name"] in highlight else 16 for row in rows], label=label, depthshade=False)
        ax.set(xlim=(62, 103), ylim=(0, 5), zlim=(0, .035), xlabel="Correctness (%)",
               ylabel="p95 latency (s)", zlabel="Mean cost (USD/request)")
        ax.legend(loc="upper left")
        fig.suptitle("Three numeric constraints and an independent critical-safety veto")
        ax.view_init(elev=23, azim=-64)
        return fig, ax

    fig, _ = projection()
    export.png("05_multiobjective_acceptance_region", fig)
    fig, ax = projection()
    export.gif("05_multiobjective_acceptance_region", fig, lambda angle: ax.view_init(elev=23, azim=angle),
               np.linspace(-64, 296, 14 if export.quick else 36, endpoint=False))
    return points


def risk(export, _):
    traffic = np.linspace(0, 1, 51)
    probability = np.linspace(0, .25, 41)
    rate, duration, p_candidate, p_stable = 1_000, 10, .10, .01
    x, y = np.meshgrid(traffic, probability)
    failures = expected_failures(rate, x, duration, y)
    levels = np.asarray(RISK_LEVELS)
    operating = expected_failures(rate, levels, duration, p_candidate)
    mean_progressive_fraction = sum(ROLLOUT_LEVELS) / len(ROLLOUT_LEVELS)
    progressive_failures = expected_failures(rate, mean_progressive_fraction, duration, p_candidate)
    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    contour = ax.contourf(x * 100, y * 100, failures, levels=16, cmap="cividis")
    fig.colorbar(contour, ax=ax, label="Expected failed requests")
    ax.scatter(levels * 100, np.full_like(levels, 10), color="white", edgecolor="black", clip_on=False)
    offsets = [(-2, 15), (2, -21), (9, 15), (0, -22), (0, 15), (-17, 15)]
    for level, value, offset in zip(levels, operating, offsets, strict=True):
        ax.annotate(f"{level:.0%} · {value:.0f}", (level * 100, 10), xytext=offset,
                    textcoords="offset points", ha="center", color=PALETTE["ink"], fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 2})
    ax.set(xlabel="Candidate traffic (%)", ylabel="Candidate failure probability (%)",
           title="Expected failures at 1,000 requests/minute over 10 minutes")
    export.png("07_deployment_risk_heatmap", fig)
    fig = plt.figure(figsize=(9, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x * 100, y * 100, failures, cmap="cividis", alpha=.84, linewidth=0)
    ax.scatter(levels * 100, np.full_like(levels, 10), operating, color=ORANGE, depthshade=False, s=35)
    ax.set(xlabel="Candidate traffic (%)", ylabel="Failure probability (%)", zlabel="Expected failures")
    fig.suptitle("Expected candidate failures · exposure × failure probability")
    export.gif("07_deployment_risk_surface", fig, lambda angle: ax.view_init(elev=27, azim=angle),
               np.linspace(-72, 288, 14 if export.quick else 36, endpoint=False))

    chart = go.Figure([
        go.Surface(x=(traffic * 100).tolist(), y=(probability * 100).tolist(), z=failures.tolist(),
                   colorscale="Cividis", colorbar={"title": "Exp. failures"}, name="Expectation"),
        go.Scatter3d(x=(levels * 100).tolist(), y=[10] * len(levels), z=operating.tolist(), mode="markers",
                     name="Operating points at 10% failure", marker={"size": 5, "color": ORANGE}),
    ])
    chart.update_layout(scene={"xaxis_title": "Candidate traffic (%)", "yaxis_title": "Failure probability (%)",
                               "zaxis_title": "Expected failed requests"}, height=620)
    controls = """
<div class="fields"><label>Requests per minute<input id="rate" type="number" min="1" max="100000" value="1000"></label>
<label>Duration (minutes)<input id="duration" type="number" min="1" max="1440" value="10"></label></div>
<output id="risk-summary" aria-live="polite"></output>
"""
    script = f"const progressiveFraction = {mean_progressive_fraction};" + """
const plot = document.getElementById('plot');
const rate = document.getElementById('rate'), duration = document.getElementById('duration');
function updateRisk() {
    if (!rate.value || !duration.value || !rate.validity.valid || !duration.validity.valid) return;
    const exposure = Number(rate.value) * Number(duration.value);
    const x = plot.data[0].x, y = plot.data[0].y;
    Plotly.restyle(plot, {z:[Array.from(y, p => Array.from(x, f => exposure*f*p/10000))]}, [0]);
    Plotly.restyle(plot, {z:[Array.from(plot.data[1].x, f => exposure*f*0.10/100)]}, [1]);
    document.getElementById('risk-summary').textContent = 'At 10% failure probability: 5% canary '
        + (exposure*.05*.1).toFixed(1) + ' expected failures | Full rollout '
        + (exposure*.1).toFixed(1) + ' | 5% canary excess over 1% stable failure rate '
        + (exposure*.05*.09).toFixed(1) + ' | Equal-time progressive rollout '
        + (exposure*progressiveFraction*.1).toFixed(1);
}
[rate,duration].forEach(field => field.addEventListener('input', updateRisk));
updateRisk();
"""
    export.html("07_deployment_risk_surface", "Deployment exposure and expected failures",
                "The orange points compare equal exposure windows. For the progressive scenario, split the same total "
                "duration equally across 5%, 10%, 25%, 50% and 100% traffic at a constant failure probability.",
                chart, controls, script)
    return {"requests_per_minute": rate, "minutes": duration, "candidate_failure_probability": p_candidate,
            "equal_time_progression": {"fractions": ROLLOUT_LEVELS, "expected_failures": progressive_failures,
                                       "immediate_full_expected_failures": float(operating[-1])},
            "stable_failure_probability": p_stable, "operating_points": [
                {"fraction": float(f), "expected_failures": float(value),
                 "excess_failures": float(value - expected_failures(rate, f, duration, p_stable))}
                for f, value in zip(levels, operating, strict=True)]}


def confidence(export, _):
    lookup = {n: [confidence_intervals(round(n * percent / 100), n) for percent in range(101)] for n in SAMPLE_SIZES}
    representative = [lookup[n][90] for n in SAMPLE_SIZES]
    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    for shift, interval, color in ((-.10, "wald", BLUE), (.10, "wilson", GREEN)):
        positions = np.arange(len(SAMPLE_SIZES)) + shift
        bounds = np.array([record[interval] for record in representative]) * 100
        ax.vlines(positions, bounds[:, 0], bounds[:, 1], color=color, linewidth=3, label=interval.title())
        ax.scatter(positions, [r["p"] * 100 for r in representative], color=color, s=14)
    ax.set_xticks(range(len(SAMPLE_SIZES)), [f"{n:,}" for n in SAMPLE_SIZES])
    ax.set(xlabel="Independent binary cases", ylabel="Correctness (%)", title="Two-sided 95% intervals at 90% observed")
    ax.axhline(90, color=ORANGE, linestyle="--", linewidth=1)
    ax.legend()
    export.png("09_sample_size_uncertainty", fig)

    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    sizes = np.unique(np.geomspace(1, 10_000, 100).astype(int))
    ax.loglog(sizes, [100 * zero_failure_upper(int(n)) for n in sizes], color=BLUE, label="Exact one-sided 95% bound")
    ax.loglog(sizes, 300 / sizes, color=ORANGE, linestyle="--", label="Rule of three · 3/n")
    ax.axhline(100, color=PALETTE["stable"], linestyle=":", linewidth=1, label="100% probability")
    ax.set(xlabel="Independent trials with zero observed failures", ylabel="Upper failure probability (%)",
           title="Zero observed events leave uncertainty")
    ax.legend()
    export.png("09_zero_failure_risk", fig)

    chart = go.Figure([
        go.Scatter(x=["Normal", "Wilson"], y=[90, 90], mode="markers", marker={"color": [BLUE, GREEN], "size": 10},
                   showlegend=False, error_y={"type": "data", "array": [5, 5], "arrayminus": [5, 5], "symmetric": False}),
    ])
    chart.update_layout(yaxis_title="Correctness and 95% limits (%)", height=450)
    sizes_options = "".join(f'<option value="{n}"{" selected" if n == 100 else ""}>{n:,}</option>' for n in SAMPLE_SIZES)
    controls = (
        f'<div class="fields"><label>Sample size<select id="sample-size">{sizes_options}</select></label>'
        '<label>Target observed correctness (%)<input type="range" id="observed" min="0" max="100" value="90"></label>'
        '</div><output id="interval-summary" aria-live="polite"></output>'
    )
    script = "const intervals = " + json.dumps(lookup, separators=(",", ":")) + ";" + """
const plot = document.getElementById('plot'), n = document.getElementById('sample-size');
const observed = document.getElementById('observed');
function updateIntervals() {
    const row = intervals[n.value][observed.value], p = row.p * 100;
    const bounds = [row.wald,row.wilson];
    Plotly.restyle(plot, {y:[[p,p]], 'error_y.array':[bounds.map(v => v[1]*100-p)],
        'error_y.arrayminus':[bounds.map(v => p-v[0]*100)]}, [0]);
    document.getElementById('interval-summary').textContent = 'Observed ' + Math.round(row.p*Number(n.value))
        + '/' + n.value + ' (' + p.toFixed(2) + '%) | SE ' + (row.se*100).toFixed(2)
        + ' pp | Normal ' + row.wald.map(x => (x*100).toFixed(2)).join(' to ')
        + '% | Wilson ' + row.wilson.map(x => (x*100).toFixed(2)).join(' to ') + '%';
}
[n,observed].forEach(field => field.addEventListener('input',updateIntervals));
updateIntervals();
"""
    export.html("09_sample_size_uncertainty", "Sample size and interval behavior",
                "The slider target is converted into the nearest achievable integer count. Unclipped normal limits can exceed the probability range.",
                chart, controls, script)
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")

    def draw(state):
        n, percent = state
        row = lookup[n][percent]
        ax.clear()
        for index, (key, color) in enumerate((("wald", BLUE), ("wilson", GREEN))):
            ax.hlines(index, *[value * 100 for value in row[key]], color=color, linewidth=4)
            ax.scatter(100 * row["p"], index, color=color, zorder=3)
        ax.axvline(100, color=ORANGE, linestyle="--", linewidth=1)
        ax.set_yticks([0, 1], ["Normal", "Wilson"])
        ax.set(xlim=(73, 105), ylim=(-.65, 1.65), xlabel="Correctness (%)",
               title=f"{round(n * row['p']):,}/{n:,} correct · SE {100 * row['se']:.2f} pp")
        ax.grid(axis="x")

    export.gif("09_confidence_interval_evolution", fig, draw,
               [(n, percent) for percent in (90, 99, 100) for n in SAMPLE_SIZES for _ in range(2)])
    return {"representative_intervals": dict(zip(SAMPLE_SIZES, representative, strict=True)),
            "zero_failure_bounds": {n: {"exact": zero_failure_upper(n), "rule_of_three": 3 / n} for n in SAMPLE_SIZES}}
