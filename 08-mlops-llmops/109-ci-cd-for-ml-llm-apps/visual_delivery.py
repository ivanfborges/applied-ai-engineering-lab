"""Pipeline and deployment state, routing, manifests and test scheduling."""

import json
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from plotly.subplots import make_subplots

from visual_data import LAYERS, STRATEGIES, TRADEOFFS, TRIGGERS, VALIDATION_SCHEDULE
from visual_render import PALETTE

GREEN, RED, BLUE, ORANGE, GRAY = (PALETTE[k] for k in ("healthy", "regressed", "active", "holding", "stable"))
STAGES = (
    "Change and pinned input", "Unit checks", "Integration checks", "Behavioral evaluation",
    "Artifact registration", "Staging deployment", "Smoke check", "Canary deployment", "Production promotion",
)
STATUS = {
    "Pending": GRAY, "Skipped": GRAY, "Running": BLUE, "Passed": GREEN,
    "Failed": RED, "Holding": ORANGE,
}


def pipeline_trace(row, canary_outcome):
    checks = (
        True, all(row["unit_checks"].values()), all(row["integration_checks"].values()),
        all(row["gates"].values()), True, True, all(row["smoke_checks"].values()),
        canary_outcome == "Promoted", True,
    )
    states = ["Pending"] * len(STAGES)
    frames = [{"stage": None, "states": states.copy()}]
    for index, passed in enumerate(checks):
        states[index] = "Running"
        frames.append({"stage": index, "states": states.copy()})
        if index == 7:
            states[index] = "Holding"
            frames.append({"stage": index, "states": states.copy()})
            if canary_outcome not in {"Promoted", "Rolled back"}:
                break
        states[index] = "Passed" if passed else "Failed"
        if not passed:
            states[index + 1:] = ["Skipped"] * (len(STAGES) - index - 1)
        frames.append({"stage": index, "states": states.copy()})
        if not passed:
            break
    return frames


def pipeline(export, inputs):
    evidence = inputs["application"]
    canary_result = inputs["canary"]["rows"][-1]["decision"]
    versions = ("healthy", "regressed")
    traces = {name: pipeline_trace(evidence[name], canary_result) for name in versions}
    labels = {"minimum_quality": "absolute quality", "point_non_regression": "point non-regression",
              "zero_critical_failures": "critical abstention", "response_contract": "response contract"}

    def canvas():
        return plt.subplots(1, 2, figsize=(12, 7), layout="constrained")

    def draw(fig, axes, frame):
        for ax, name in zip(axes, versions, strict=True):
            row = evidence[name]
            current = traces[name][min(frame, len(traces[name]) - 1)]
            stage = current["stage"]
            states = current["states"]
            ax.clear()
            ax.set(xlim=(0, 10), ylim=(0, 13.3))
            ax.axis("off")
            ax.text(.25, 12.75, f"{name.capitalize()} candidate", fontsize=17, weight="bold",
                    color=PALETTE[name])
            for index, (label, status) in enumerate(zip(STAGES, states, strict=True)):
                y = 11.6 - index * .85
                ax.add_patch(Rectangle((.25, y - .3), 9.4, .68, color=STATUS[status], alpha=.09))
                ax.text(.45, y, f"{index + 1:02}   {label}", va="center", fontsize=10.2)
                ax.text(9.35, y, status.upper(), color=STATUS[status], ha="right", va="center",
                        weight="bold", fontsize=8.5)
            observed = "Evaluation pending"
            details = "Local exit pending"
            if stage is not None and stage >= 3 and states[3] in {"Passed", "Failed"}:
                bad = [labels[key] for key, value in row["gates"].items() if not value]
                observed = f"{row['correct']}/{row['cases']} correct · {len(row['critical_failures'])} critical failures"
                details = f"Local CLI exit {row['local_exit_code']} · " + (", ".join(bad) if bad else "all local gates passed")
            ax.text(.35, 3.92, f"Current: {STAGES[stage] if stage is not None else 'Queued'}", fontsize=9.5)
            ax.text(.35, 3.06, observed, weight="bold", fontsize=10)
            ax.text(.35, 2.19, fill(details, 61), fontsize=9.1, color=PALETTE["muted"])
            ax.text(.35, .65, "Staging, registry and promotion are simulated.", fontsize=8, color=GRAY)
        fig.suptitle("CI/CD release progression · local RAG evidence and simulated deployment", fontsize=16)

    last = max(map(len, traces.values())) - 1
    fig, axes = canvas()
    draw(fig, axes, last)
    export.png("01_cicd_pipeline_summary", fig)
    fig, axes = canvas()
    export.gif("01_cicd_pipeline_execution", fig, lambda frame: draw(fig, axes, frame), range(last + 1))
    return {"stage_names": STAGES, "trace": traces, "healthy_canary_outcome": canary_result}


def _canary_panels(axes, rollout, last):
    rows = rollout["rows"][:last + 1]
    minutes = [row["minute"] for row in rows]
    policy = rollout["policy"]
    latest = rows[-1]
    items = (
        (("target_fraction", "Candidate share", BLUE, "-"), ("stable_fraction", "Stable share", GRAY, "--")),
        (("window_error_rate", "Candidate window", RED, "-"), ("stable_error_rate", "Stable minute", GRAY, "--")),
        (("window_p95", "Candidate window", BLUE, "-"), ("stable_p95", "Stable minute", GRAY, "--")),
        (("cumulative_errors", "Realized candidate failures", RED, "-"), ("cumulative_expected", "Expected candidate failures", GRAY, "--")),
    )
    for index, (ax, descriptions) in enumerate(zip(axes, items, strict=True)):
        ax.clear()
        for key, label, color, style in descriptions:
            values = [1 - row["target_fraction"] if key == "stable_fraction" else row[key] for row in rows]
            if index < 2:
                values = [value * 100 if value is not None else None for value in values]
            ax.plot(minutes, values, color=color, linestyle=style, label=label,
                    drawstyle="steps-post" if index == 0 else "default", marker=".", markersize=3)
        if index in (1, 2):
            ceiling = 100 * policy["max_error_rate"] if index == 1 else policy["max_p95_seconds"]
            ax.axhline(ceiling, color=ORANGE, linestyle=":", label="Candidate limit", linewidth=1)
        for row in rows:
            decision = row["decision"]
            if decision in {"Promoting", "Rolling back", "Rolled back", "Promoted"}:
                ax.axvline(row["minute"], color=RED if "back" in decision else GREEN, alpha=.26, linewidth=1)
        ax.set(xlim=(-.25, rollout["rows"][-1]["minute"] + .4),
               ylabel=("Traffic (%)", "Errors (%)", "p95 (s)", "Failures")[index])
        ax.grid(alpha=.55)
        ax.legend(loc="upper left", fontsize=7.1, ncol=2)
    axes[0].set_title(
        f"{rollout['version'].capitalize()} · minute {latest['minute']} · {latest['decision']}\n"
        f"{latest['trigger']} · {latest['window_candidate_requests']} requests / {latest['delayed_labels']} mature labels",
        fontsize=10.5,
    )
    axes[-1].set_xlabel("Simulated minute")


def canary(export, scenarios):
    fig, axes = plt.subplots(4, 2, figsize=(13, 10), layout="constrained")
    for index, rollout in enumerate(scenarios):
        _canary_panels(axes[:, index], rollout, len(rollout["rows"]) - 1)
    fig.suptitle("Canary traffic and monitoring · vertical markers show release decisions", fontsize=15)
    export.png("06_canary_comparison", fig)
    for rollout, suffix in zip(scenarios, ("success", "rollback"), strict=True):
        fig, axes = plt.subplots(4, 1, figsize=(9.5, 8), layout="constrained")
        export.gif(f"06_canary_{suffix}", fig,
                   lambda frame: _canary_panels(axes, rollout, frame),
                   [index for index in range(len(rollout["rows"])) for _ in range(2)])

    panels = (
        ("Traffic allocation (%)", (("target_fraction", "Candidate", BLUE), ("stable_fraction", "Stable", GRAY)), 100),
        ("Error rate (%)", (("window_error_rate", "Candidate window", RED), ("stable_error_rate", "Stable minute", GRAY)), 100),
        ("p95 latency (s)", (("window_p95", "Candidate window", BLUE), ("stable_p95", "Stable minute", GRAY)), 1),
        ("Cumulative candidate failures", (("cumulative_errors", "Realized", RED), ("cumulative_expected", "Expected", GRAY)), 1),
        ("Mature candidate labels", (("delayed_labels", "Reviewed labels", BLUE),), 1),
        ("Simulated mean cost (USD/request)", (("mean_cost_usd", "Candidate window", ORANGE),
                                              ("stable_mean_cost_usd", "Stable minute", GRAY)), 1),
    )
    chart = make_subplots(rows=3, cols=2, subplot_titles=[panel[0] for panel in panels], vertical_spacing=.12)
    trace_count = sum(len(lines) for _, lines, _ in panels)
    for scenario_index, rollout in enumerate(scenarios):
        rows = rollout["rows"]
        details = [f"{row['decision']} · {row['trigger']}<br>{row['candidate_requests']} candidate requests, "
                   f"{row['candidate_tokens']} candidate tokens<br>{row['delayed_labels']} mature labels · "
                   f"quality {'pending' if row['quality'] is None else format(row['quality'], '.1%')}" for row in rows]
        for index, (_, lines, multiplier) in enumerate(panels):
            row_index, column_index = divmod(index, 2)
            for key, name, ink in lines:
                values = [1 - row["target_fraction"] if key == "stable_fraction" else row[key] for row in rows]
                chart.add_trace(go.Scatter(
                    x=[row["minute"] for row in rows], y=[value * multiplier if value is not None else None for value in values],
                    name=name, visible=scenario_index == 0, mode="lines+markers",
                    line={"color": ink, "shape": "hv" if index == 0 else "linear"},
                    marker={"size": [8 if row["decision"] in {"Promoting", "Rolling back", "Rolled back", "Promoted"}
                                     else 4 for row in rows]},
                    showlegend=False, text=details,
                    hovertemplate=name + " · minute %{x}<br>Value %{y:.3f}<br>%{text}<extra></extra>",
                ), row_index + 1, column_index + 1)
    chart.update_layout(height=780)
    chart.update_xaxes(title_text="Simulated minute", row=3)
    policy = scenarios[0]["policy"]
    chart.add_hline(y=100 * policy["max_error_rate"], line_color=ORANGE, line_dash="dot", row=1, col=2)
    chart.add_hline(y=policy["max_p95_seconds"], line_color=ORANGE, line_dash="dot", row=2, col=1)
    chart.add_hline(y=policy["min_labels"], line_color=ORANGE, line_dash="dot", row=3, col=1)
    chart.add_hline(y=policy["max_mean_cost_usd"], line_color=ORANGE, line_dash="dot", row=3, col=2)
    controls = (
        '<div class="fields"><label>Candidate<select id="rollout">'
        '<option value="0">Healthy</option><option value="1">Regressed</option>'
        '</select></label></div><output id="rollout-summary" aria-live="polite"></output>'
    )
    outcomes = [f"{row['decision']} · minute {row['minute']} · {row['trigger']}"
                for row in (rollout["rows"][-1] for rollout in scenarios)]
    script = f"const groupSize = {trace_count}; const outcomes = {json.dumps(outcomes)};" + """
const plot = document.getElementById('plot'), menu = document.getElementById('rollout');
function selectRollout() {
    const selected = Number(menu.value);
    Plotly.restyle(plot, {visible:plot.data.map((_,i) => Math.floor(i/groupSize)===selected)});
    document.getElementById('rollout-summary').textContent = outcomes[selected];
}
menu.addEventListener('change',selectRollout);
selectRollout();
"""
    export.html("06_canary_monitoring", "Canary monitoring and rollback",
                "Switch candidate with the menu and hover to see each decision and traffic count. Candidate gates use "
                "stage-local rolling windows. Stable lines are per-minute context. The regressed canary is a counterfactual "
                "replay that assumes its offline gate was bypassed.", chart, controls, script)
    return scenarios


def strategies(export, _):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    for ax, (name, (served, inventory, mirror, explanation)) in zip(axes.flat, STRATEGIES.items(), strict=True):
        steps = list(range(len(served)))
        ax.step(steps, np.asarray(served) * 100, where="post", marker="o", color=BLUE, label="User-visible candidate")
        ax.plot(steps, np.asarray(inventory) * 100, linestyle="--", marker="s", color=GREEN, label="Candidate instances")
        ax.plot(steps, np.asarray(mirror) * 100, linestyle=":", marker="D", color=ORANGE, label="Mirrored requests")
        ax.set(title=name, ylim=(-7, 112), xlabel="Deployment step", ylabel="Share (%)")
        ax.set_xticks(steps)
        ax.grid(alpha=.5)
        ax.legend(fontsize=7)
    fig.suptitle("Deployment strategies · traffic, installed capacity and mirrored load are distinct")
    export.png("08_deployment_strategies_comparison", fig)

    fig, ax = plt.subplots(figsize=(10.5, 5.1), layout="constrained")
    nodes = {"Users": (1.15, 2.4), "Router": (3.6, 2.4), "Stable": (6, 3.35), "Candidate": (6, 1.45),
             "User response": (9, 2.4), "Monitoring": (9, 4)}

    def arrow(src, dst, color, style="-"):
        ax.add_patch(FancyArrowPatch(nodes[src], nodes[dst], color=color, linestyle=style,
                                     arrowstyle="-|>", shrinkA=41, shrinkB=41, mutation_scale=11, linewidth=1.55))

    def draw(frame):
        name, step, phase = frame
        served, inventory, mirror, explanation = STRATEGIES[name]
        ax.clear()
        ax.set(xlim=(0, 10.4), ylim=(-.65, 4.75))
        ax.axis("off")
        for node, (x, y) in nodes.items():
            color = BLUE if node == "Candidate" else GRAY
            ax.add_patch(FancyBboxPatch((x - .7, y - .26), 1.4, .52,
                                        boxstyle="round,pad=.04", facecolor="white", edgecolor=color))
            ax.text(x, y, node, ha="center", va="center", weight="bold", fontsize=9)
        arrow("Users", "Router", GRAY)
        for name2, share, color in (("Stable", 1 - served[step], GRAY), ("Candidate", served[step], BLUE)):
            if share == 0:
                continue
            arrow("Router", name2, color)
            arrow(name2, "User response", color)
            route = np.asarray([nodes["Users"], nodes["Router"], nodes[name2], nodes["User response"]])
            progress = phase * 3
            leg = min(2, int(progress))
            position = route[leg] + (progress - leg) * (route[leg + 1] - route[leg])
            ax.scatter(*position, c=color, s=53, edgecolor="white", zorder=8)
            ax.text(6.8, nodes[name2][1] + .11, f"{share:.0%} served", color=color, fontsize=8)
        if mirror[step]:
            arrow("Router", "Candidate", ORANGE, "--")
            progress = max(0, (phase - .25) / .75)
            position = np.asarray(nodes["Router"]) + progress * (np.asarray(nodes["Candidate"]) - nodes["Router"])
            ax.scatter(*position, c=ORANGE, marker="D", s=47, zorder=8)
            ax.text(7.1, 1.35, "Mirror only · reply discarded", color=ORANGE, fontsize=9)
        arrow("Stable", "Monitoring", GRAY, ":")
        if inventory[step]:
            arrow("Candidate", "Monitoring", BLUE, ":")
        ax.text(.45, .52, f"Step {step + 1}/{len(served)}   ·   Candidate instances {inventory[step]:.0%}"
                f"   ·   Candidate user traffic {served[step]:.0%}   ·   Mirrored {mirror[step]:.0%}",
                fontsize=10, weight="bold")
        ax.text(.45, -.03, fill(explanation, 105), fontsize=9)
        ax.set_title(name, fontsize=15)
    frames = [
        (name, step, phase) for name, (served, _, _, _) in STRATEGIES.items()
        for step in range(len(served)) for phase in (.15, .55, .86)
    ]
    export.gif("08_deployment_strategies", fig, draw, frames)
    return {name: {"user_visible": served, "candidate_instances": inventory, "mirrored": mirror}
            for name, (served, inventory, mirror, _) in STRATEGIES.items()}


def manifests(export, scenarios):
    output = export.directory / "reports" / "10_release_compatibility.json"
    output.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    export.record(output)
    nodes = {
        "code": ("Application code", (1.4, 3.8)), "model": ("Model version", (4.0, 3.8)),
        "prompt": ("Prompt", (6.6, 3.8)), "dependencies": ("Dependency lock", (9.2, 3.8)),
        "embedding": ("Embedding model", (1.4, 2.55)), "knowledge": ("Knowledge snapshot", (4.0, 2.55)),
        "index": ("Vector index", (2.7, 1.36)), "tools": ("Agent tools", (6.6, 2.55)),
        "runtime": ("Runtime config", (9.2, 2.55)), "evaluation": ("Evaluation dataset", (7.9, 1.36)),
    }

    def draw(ax, index):
        record = scenarios[index]
        manifest = record["manifest"]
        issues = record["issues"]
        ax.clear()
        ax.set(xlim=(0, 10.6), ylim=(0, 4.66))
        ax.axis("off")
        for start, end, mismatch in (
            ("embedding", "index", manifest["embedding"] != manifest["index_embedding"]),
            ("knowledge", "index", manifest["knowledge"] != manifest["index_knowledge"]),
            ("tools", "runtime", manifest["tool_contract"] != manifest["runtime_tool_contract"]),
        ):
            ax.add_patch(FancyArrowPatch(nodes[start][1], nodes[end][1], arrowstyle="-|>",
                                         color=RED if mismatch else GREEN, mutation_scale=13, linewidth=2,
                                         linestyle="--" if mismatch else "-", shrinkA=42, shrinkB=46))
        for key, (label, (x, y)) in nodes.items():
            edge = RED if key == "index" and issues else GRAY
            ax.add_patch(FancyBboxPatch((x - 1.02, y - .37), 2.04, .74, boxstyle="round,pad=.04",
                                        edgecolor=edge, facecolor="white"))
            ax.text(x, y + .13, label, ha="center", fontsize=9, weight="bold")
            ax.text(x, y - .16, manifest[key], ha="center", fontsize=9)
        summary = "INCOMPATIBLE   " + "; ".join(issues) if issues else "COMPATIBLE   Declared dependencies match"
        ax.text(.38, .55, summary, color=RED if issues else GREEN, weight="bold", fontsize=10)
        ax.text(.38, .19, f"Index built with {manifest['index_embedding']} / {manifest['index_knowledge']} · "
                f"Tool contracts {manifest['tool_contract']} and {manifest['runtime_tool_contract']}", fontsize=8.7)
        ax.set_title(f"{index + 1}/{len(scenarios)} · {record['step']}", fontsize=14)

    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    draw(ax, 2)
    export.png("10_release_manifest", fig)
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    export.gif("10_release_versioning", fig, lambda index: draw(ax, index),
               [index for index in range(len(scenarios)) for _ in range(4)])
    return scenarios


def schedule_matrix(change):
    return [[int(layer in active) for active in VALIDATION_SCHEDULE[change]] for layer in range(len(LAYERS))]


def schedule(export, _):
    labels = list(LAYERS)
    scores = list(LAYERS.values())
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for index, label in enumerate(labels):
        width = 9.2 - index * 1.1
        ax.add_patch(Rectangle(((10 - width) / 2, index + .2), width, .8,
                               facecolor=BLUE if index < 3 else GREEN, alpha=.18 + .08 * index))
        ax.text(5, index + .61, label, ha="center", va="center", weight="bold")
    ax.set(xlim=(0, 10), ylim=(0, 6.5), title="Illustrative testing layers")
    ax.axis("off")
    heat = matrix.imshow(scores, vmin=1, vmax=5, cmap="Blues", aspect="auto")
    for i, row in enumerate(scores):
        for j, value in enumerate(row):
            matrix.text(j, i, str(value), ha="center", va="center", color="white" if value >= 4 else "black")
    matrix.set_xticks(range(len(TRADEOFFS)), TRADEOFFS, rotation=22, ha="right")
    matrix.set_yticks(range(len(labels)), labels)
    matrix.set_title("Hypothetical trade-offs · 1 low to 5 high")
    fig.colorbar(heat, ax=matrix, fraction=.046)
    export.png("11_ai_testing_pyramid", fig)

    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")

    def draw(frame):
        change, upto = frame
        enabled = np.asarray(schedule_matrix(change))
        visible = enabled.copy()
        visible[:, upto + 1:] = -1
        ax.clear()
        ax.imshow(visible, cmap=ListedColormap(["#edf2f7", "#ffffff", "#bdd5fc"]),
                  vmin=-1, vmax=1, aspect="auto")
        for row in range(len(labels)):
            for col in range(upto + 1):
                ax.text(col, row, "RUN" if enabled[row, col] else "·", ha="center", va="center",
                        color=BLUE if enabled[row, col] else GRAY, weight="bold")
        ax.axvline(upto + .5, color=ORANGE, linewidth=1.3, linestyle="--")
        ax.set_xticks(range(len(TRIGGERS)), TRIGGERS, rotation=15, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"{change} change · {TRIGGERS[upto]}")

    frames = [(change, index) for change in VALIDATION_SCHEDULE for index in range(len(TRIGGERS))]
    export.gif("11_evaluation_scheduling", fig, draw, frames)

    chart = make_subplots(rows=1, cols=2, subplot_titles=["Hypothetical trade-offs", "Checks by milestone"],
                          horizontal_spacing=.17)
    chart.add_trace(go.Heatmap(x=TRADEOFFS, y=labels, z=scores, zmin=1, zmax=5, colorscale="Blues",
                              text=scores, texttemplate="%{text}", showscale=False), 1, 1)
    for index, change in enumerate(VALIDATION_SCHEDULE):
        values = schedule_matrix(change)
        chart.add_trace(go.Heatmap(x=TRIGGERS, y=labels, z=values, zmin=0, zmax=1, visible=index == 0,
                                  text=[["RUN" if cell else "·" for cell in row] for row in values],
                                  texttemplate="%{text}", colorscale=[[0, "#f6f8fb"], [1, "#91b9fa"]], showscale=False),
                        1, 2)
    chart.update_yaxes(autorange="reversed")
    chart.update_xaxes(tickangle=-23)
    chart.update_layout(height=495)
    options = "".join(f'<option value="{index}">{name}</option>'
                      for index, name in enumerate(VALIDATION_SCHEDULE, 1))
    controls = f'<div class="fields"><label>Change<select id="change">{options}</select></label></div>'
    script = """
const plot = document.getElementById('plot'), menu = document.getElementById('change');
menu.addEventListener('change', () => {
    Plotly.restyle(plot, {visible:plot.data.map((_,i) => i===0 || i===Number(menu.value))});
});
"""
    export.html("11_testing_tradeoffs", "Testing layers and scheduling",
                "Select a change to compare illustrated test scope across delivery milestones. "
                "Ratings describe one hypothetical system. Any release policy should account for coverage and risk.",
                chart, controls, script)
    return {"layers": LAYERS, "tradeoff_names": TRADEOFFS, "triggers": TRIGGERS,
            "scopes": {change: schedule_matrix(change) for change in VALIDATION_SCHEDULE}}
