"""Scientific figures from the shared simulation; conceptual stories labeled."""

import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from hitl_simulation import ROUTES, evaluate, routed


COLORS = {"auto": "#25815b", "review": "#d28b22", "escalate": "#8055a3",
          "blocked": "#b93545", "proposal": "#2875aa", "inactive": "#ccd4dd"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.titlesize": 12, "axes.labelsize": 10,
                     "figure.facecolor": "#f6f8fb", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18})


def figure(title, subtitle="Synthetic educational model · interpretation requires author review", shape=(1, 1)):
    fig, axes = plt.subplots(*shape, figsize=(12, 7.4), squeeze=False)
    fig.suptitle(title, x=.05, ha="left", fontsize=17, fontweight="bold", y=.98, color="#172b3a")
    fig.text(.05, .925, subtitle, fontsize=10, color="#415465")
    fig.subplots_adjust(left=.09, right=.94, top=.85, bottom=.10, hspace=.60, wspace=.38)
    return fig, axes


def risk(data, t1, t2=3000.):
    fig, axes = figure(f"Risk routing · automatic threshold {t1:.0f}, escalation {t2:.0f}")
    ax = axes[0, 0]
    rs = routed(data, t1, t2)
    markers = ("o", "s", "D", "x")
    for name, marker in zip(ROUTES, markers):
        mask = np.flatnonzero(rs == name)[:180]
        ax.scatter(data.estimated_p[mask], data.impact[mask], label=name,
                   c=COLORS[name], marker=marker, s=17, alpha=.7)
    x = np.linspace(.001, .32, 200)
    ax.plot(x, t1/x, "k--", lw=1.5, label="L = automatic threshold / p")
    ax.plot(x, t2/x, "k:", lw=1.5, label="L = escalation threshold / p")
    ax.set(xlabel="Estimated harmful-action probability", ylabel="Potential impact (loss units)",
           xlim=(0, .32), ylim=(0, data.impact.max()*1.05))
    ax.legend(loc="upper right", fontsize=9)
    metrics = evaluate(data, rs)
    fig.text(.10, .035, f"All actions: auto {metrics['autonomous_coverage']:.1%} · review {metrics['review_rate']:.1%} "
             f"(includes escalation {metrics['escalation_rate']:.1%}) · harmful auto count "
             f"{int(round(metrics['harmful_auto_rate_all']*len(data.p)))} · expected selective loss "
             f"{metrics['expected_selective_risk'] if metrics['expected_selective_risk'] is not None else 'undefined'}", fontsize=9)
    return fig


def coverage(rows, index):
    fig, axes = figure("Risk, coverage and review workload", "Actual paired synthetic sweep · no curve shape imposed", (2, 2))
    specifications = [
        ("autonomous_coverage", "selective_risk", "Autonomous coverage", "Loss / autonomous action", "Selective risk (undefined at zero coverage)"),
        ("autonomous_coverage", "harmful_rate_all", "Autonomous coverage", "Harmful executions / all requests", "Overall harm includes review misses"),
        ("threshold", "review_rate", "Automatic threshold (loss units)", "Review requests / all requests", "Review workload includes escalations"),
        ("threshold", "cost_per_action", "Automatic threshold (loss units)", "Cost / incoming action", "Realized versus expected cost"),
    ]
    point = rows.iloc[index]
    for ax, (x, y, xlabel, ylabel, title) in zip(axes.flat, specifications):
        ax.plot(rows[x], rows[y], "o-", color=COLORS["proposal"], ms=3)
        if np.isfinite(point[y]):
            ax.plot(point[x], point[y], "o", color=COLORS["blocked"], ms=10)
        if y == "cost_per_action":
            ax.plot(rows[x], rows.expected_cost_per_action, "--", label="Expected", color=COLORS["escalate"])
            ax.legend(fontsize=8)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    fig.text(.10, .02, f"Operating point: threshold {point.threshold:.1f} · mandatory approvals always override autonomy", fontsize=10)
    return fig


def cost_heatmap(taus, sensitivities, z):
    fig, axes = figure("Analytical review cost over policy and reviewer assumptions", shape=(1, 2))
    for ax, contour in zip(axes.flat, (False, True)):
        plot = (ax.contourf(taus, sensitivities, z, levels=14, cmap="viridis") if contour
                else ax.pcolormesh(taus, sensitivities, z, shading="auto", cmap="viridis"))
        ax.set(xlabel="Automatic threshold (loss units)", ylabel="Reviewer harmful-action detection",
               title="Cost contours" if contour else "Expected cost / incoming action")
        j, i = np.unravel_index(np.argmin(z), z.shape)
        ax.plot(taus[i], sensitivities[j], "rx", ms=10)
        fig.colorbar(plot, ax=ax, label="Expected loss units / action", shrink=.7)
    fig.text(.10, .035, "x = minimum on the displayed finite grid; reviewer quality is a hypothetical input, not an optimization capability.", fontsize=9)
    return fig


def rotating_cost(taus, sensitivities, z, angle):
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    x, y = np.meshgrid(taus, sensitivities)
    ax.plot_surface(x, y, z, cmap="viridis", alpha=.9)
    ax.view_init(25, angle)
    ax.set(xlabel="Automatic threshold", ylabel="Reviewer detection", zlabel="Expected cost / action")
    fig.suptitle("Expected-cost surface · analytical population average", fontsize=16)
    fig.text(.10, .03, "Synthetic assumptions · hard approvals enforced · boundary minima are allowed", fontsize=11)
    return fig


def reliability():
    fig, axes = figure("Human review can miss harm and reject safe actions", "Exact assumed probabilities · not measurements of real reviewers", (1, 3))
    ps, quality = np.linspace(0, .3, 30), np.linspace(0, 1, 30)
    x, y = np.meshgrid(ps, quality)
    for ax, z, label, ylabel in (
        (axes[0, 0], x*(1-y)*1000, "Residual expected loss\nL=1000, all reviewed", "Sensitivity"),
        (axes[0, 1], (1-x)*y*30, "Safe-rejection opportunity cost\nblocking cost=30", "False rejection probability"),
    ):
        im = ax.pcolormesh(x, y, z, cmap="viridis", shading="auto")
        ax.set(xlabel="True harmful-action probability", ylabel=ylabel, title=label)
        fig.colorbar(im, ax=ax, shrink=.6, label="Loss units / reviewed action")
    axes[0, 2].plot(quality, 1-quality, color=COLORS["blocked"], lw=2)
    axes[0, 2].set(xlabel="Reviewer sensitivity", ylabel="P(approve | harmful, reviewed)",
                   title="Conditional miss probability = 1 - sensitivity", xlim=(0, 1), ylim=(0, 1))
    return fig


REVIEWERS = (("Effective", .98, .02), ("Low detection", .50, .02),
             ("Overly conservative", .98, .40), ("High false rejection", .75, .60))


def confusion(data, case):
    name, s, f = REVIEWERS[case]
    rejects = data.review_u < np.where(data.harmful, s, f)
    counts = np.array([[np.sum(~data.harmful & ~rejects), np.sum(~data.harmful & rejects)],
                       [np.sum(data.harmful & ~rejects), np.sum(data.harmful & rejects)]])
    fig, axes = figure(f"Hypothetical reviewer: {name}", f"All {len(data.p)} actions submitted to review · positive = reject as harmful · sensitivity={s:.0%}, FPR={f:.0%}")
    ax = axes[0, 0]
    ax.imshow(counts, cmap="Blues", aspect="auto")
    for (i, j), value in np.ndenumerate(counts):
        ax.text(j, i, f"{['TN','FP','FN','TP'][i*2+j]}\n{value:,}", ha="center", va="center", fontsize=22,
                color="white" if value > counts.max()*.55 else "#172b3a")
    ax.set(xticks=[0, 1], xticklabels=["Approved", "Rejected"], yticks=[0, 1], yticklabels=["Actually safe", "Actually harmful"],
           xlabel="Reviewer decision", ylabel="Synthetic truth")
    fig.text(.10, .035, f"FN = harmful actions missed; FP = safe actions blocked. Conditional assumed miss rate = {1-s:.0%}.", fontsize=11)
    return fig


def policy_comparison(rows):
    fig, axes = figure("Review policy comparison on identical actions", "Authorization shared; autonomous/selective baselines deliberately ignore mandatory approval", (2, 2))
    for ax, key, title, unit in zip(axes.flat,
        ("autonomous_coverage", "harmful_rate_all", "cost_per_action", "review_workload"),
        ("Autonomous coverage", "Harmful executions", "Realized cost", "Human workload"),
        ("Fraction of all actions", "Fraction of all actions", "Loss units / action", "Review requests")):
        ax.bar([r["policy"] for r in rows], [r[key] for r in rows], color=[COLORS[k] for k in ("proposal", "review", "escalate", "auto")])
        ax.set(title=title, ylabel=unit)
        ax.tick_params(axis="x", labelsize=8)
    return fig


def shift_chart(rows, diagrams, active=None):
    fig, axes = figure("Risk estimates and shifted impact", "Thresholds selected on validation; shift reuses the specified-risk threshold · 10 equal-width ECE bins", (2, 2))
    ax = axes[0, 0]
    ax.plot([0, .3], [0, .3], "k--", label="Perfect calibration")
    for i, row in enumerate(rows):
        name = row["scenario"]
        if active is None or active == i:
            d = diagrams[name]
            ax.plot([p["predicted"] for p in d], [p["observed"] for p in d], "o-", label=name, ms=4)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed harmful fraction", title="Reliability (nonempty bins)")
    ax.legend(fontsize=6)
    labels = [r["scenario"].replace("_", "\n") for r in rows]
    for ax, keys, title in ((axes[0, 1], ("brier", "ece"), "Probability error diagnostics"),
                             (axes[1, 0], ("harmful_auto_rate_all", "review_rate"), "Different fractions of all requests"),
                             (axes[1, 1], ("cost_per_action", "expected_cost_per_action"), "Realized and expected costs")):
        x = np.arange(len(rows))
        for k, key in enumerate(keys):
            ax.bar(x+(k-.5)*.35, [r[key] for r in rows], width=.35, label=key)
        ax.set(xticks=x, xticklabels=labels, title=title, ylabel="Loss units / action" if "cost" in keys[0] else "Fraction / score")
        ax.tick_params(axis="x", labelsize=6)
        ax.legend(fontsize=7)
    return fig


def queue(records, case, fraction):
    name, record = list(records.items())[case]
    time = fraction*record["config"]["horizon"]
    snapshots = record["snapshots"]
    current = max((s for s in snapshots if s["time"] <= time), key=lambda s: s["time"])
    fig, axes = figure(f"Review queue: {name} · t={time:.2f} hours", "Actual finite-horizon events · FCFS shared pool · exponential service · deadlines expire pending/active work", (2, 2))
    ax = axes[0, 0]
    ax.set(xlim=(0, 12), ylim=(0, 4), title=f"Waiting {current['queue']} | Busy {current['busy']}/{record['config']['reviewers']}")
    ax.axis("off")
    for i, action_id in enumerate(current["waiting_ids"][:18]):
        ax.text(.5+(i%9)*1.15, 3-(i//9)*.7, str(action_id), bbox={"boxstyle": "round", "fc": "#f6dcad"}, fontsize=9)
    for i in range(record["config"]["reviewers"]):
        active = current["active_ids"][i] if current["active_ids"][i] is not None else "idle"
        ax.text(.5+i*2.7, .7, f"Worker {i+1}\n{active}", bbox={"boxstyle": "round", "fc": "#dfd3ed"}, fontsize=10)
    if current["queue"] > 18:
        ax.text(1, 1.4, f"+ {current['queue']-18} more waiting (not drawn)")
    visible = [s for s in snapshots if s["time"] <= time]
    for ax, keys, title, ylabel in (
        (axes[0, 1], ("queue", "busy"), "Waiting requests and busy reviewers", "Count"),
        (axes[1, 0], ("completed", "expired"), "Completion and expiry", "Cumulative requests"),
        (axes[1, 1], ("mean_wait_started", "completed_latency"), "Selected latency populations", "Hours")):
        for key in keys:
            ax.step([s["time"] for s in visible], [s[key] for s in visible], where="post", label=key)
        ax.set(xlabel="Time (hours)", ylabel=ylabel, title=title, xlim=(0, record["config"]["horizon"]))
        ax.legend(fontsize=7)
    summary = record["summary"]
    fig.text(.08, .025, f"Offered rho={summary['rho']:.2f} · full-run busy fraction={summary['busy_fraction']:.2f} · "
             f"final unfinished={summary['backlog']} · final expired={summary['expired']} · no survivor-only SLA claim", fontsize=9)
    return fig


STATES = ("PROPOSED", "VALIDATED", "AWAITING_APPROVAL", "ESCALATED", "APPROVED", "REJECTED",
          "EXPIRED", "INVALIDATED", "EXECUTING", "COMPLETED", "FAILED", "BLOCKED")


def state_trace(name, trace, event_index):
    events = trace["events"]
    event = events[event_index]
    fig, axes = figure(f"Durable approval: {name}", "Actual committed SQLite audit · all external effects simulated · denial is never consent")
    ax = axes[0, 0]
    ax.set(xlim=(0, 12), ylim=(0, 7))
    ax.axis("off")
    positions = {s: (i%4*3+.15, 5.9-i//4*1.15) for i, s in enumerate(STATES)}
    from hitl_persistence import TRANSITIONS
    for source, targets in TRANSITIONS.items():
        for target in targets:
            x, y = positions[source]
            xx, yy = positions[target]
            ax.add_patch(FancyArrowPatch((x+1.3, y), (xx+1.3, yy), color="#c4cbd4", arrowstyle="->", mutation_scale=10, lw=.7, alpha=.6))
    for state, (x, y) in positions.items():
        color = COLORS["inactive"]
        if state == event["state"]:
            color = COLORS["blocked"] if event["event"] == "denied" else COLORS["escalate"]
        ax.add_patch(FancyBboxPatch((x, y-.3), 2.65, .6, boxstyle="round,pad=.02", fc=color, ec="white"))
        ax.text(x+1.32, y, state, ha="center", va="center", fontsize=9)
    visible = events[max(0, event_index-3):event_index+1]
    for i, e in enumerate(visible):
        ax.text(.1, 2.2-i*.47, f"tick {e['tick']} · {e['event']} → {e['state']}\n{textwrap.shorten(e['reason'], width=115)}",
                fontsize=9, color=COLORS["blocked"] if e["event"] == "denied" else "#172b3a")
    fig.text(.09, .035, f"Event {event_index+1}/{len(events)} · mock receipts after entire scenario: {trace['effects']} · hash binds payload, not identity", fontsize=10)
    return fig


WORKFLOW_NODES = ("User request", "Agent reasoning", "Action proposal", "Policy evaluation", "Risk assessment",
                  "Auto execution", "Approval request", "Persist checkpoint", "Human approval", "Human rejection",
                  "Human modification", "Escalation", "Revalidation", "Final execution", "Audit logging")
STORIES = (
    ("Low risk and permitted", [0,1,2,3,4,5,14], "Eligible low-risk action proceeds automatically."),
    ("Medium risk", [0,1,2,3,4,6,7,8,12,13,14], "Wait for a scoped reviewer; revalidate before the mock effect."),
    ("Reviewer detects harm", [0,1,2,3,4,6,7,9,14], "A rejection prevents execution; reviewers can also miss harms."),
    ("Specialist escalation", [0,1,2,3,4,11,7,8,12,13,14], "Escalation changes review authority; it is not permission."),
    ("Human modification", [0,1,2,3,4,6,7,10,2,3,6,7,8,12,13,14], "Edited payload returns to proposal and renewed consent."),
    ("Mandatory override", [0,1,2,3,6,7,8,12,13,14], "A mandatory approval rule overrides a low numerical risk."),
)


def workflow(story, fraction):
    name, path, annotation = STORIES[story]
    fig, axes = figure(f"Illustrative HITL workflow · {name}", "Conceptual token paths, not measured action frequencies · all external effects simulated")
    ax = axes[0, 0]
    ax.axis("off")
    ax.set(xlim=(-.5, 10), ylim=(-.5, 6))
    positions = {i: ((i%5)*2, 5-(i//5)*2) for i in range(15)}
    active = min(int(fraction*(len(path)-1)), len(path)-2)
    for i, j in zip(path, path[1:]):
        ax.add_patch(FancyArrowPatch(positions[i], positions[j], arrowstyle="->", mutation_scale=13,
                                    color="#a4aebc", lw=1, connectionstyle="arc3,rad=.08"))
    for i, label in enumerate(WORKFLOW_NODES):
        x, y = positions[i]
        color = COLORS["proposal"] if i <= 4 else COLORS["auto"] if i in (5,8,12,13) else COLORS["review"]
        if i in (7,11): color = COLORS["escalate"]
        if i == 9: color = COLORS["blocked"]
        if i not in path: color = COLORS["inactive"]
        ax.text(x, y, label.replace(" ", "\n", 1), ha="center", va="center", fontsize=9,
                bbox={"boxstyle": "round,pad=.6", "fc": color, "ec": "white"}, color="#fff" if i in path else "#172b3a")
    progress = fraction*(len(path)-1)-active
    pos = np.array(positions[path[active]])*(1-progress)+np.array(positions[path[active+1]])*progress
    ax.plot(pos[0], pos[1], "o", ms=17, mfc="#ffe66d", mec="#172b3a", mew=2, zorder=10)
    fig.text(.08, .035, annotation, fontsize=12, color="#172b3a")
    return fig
