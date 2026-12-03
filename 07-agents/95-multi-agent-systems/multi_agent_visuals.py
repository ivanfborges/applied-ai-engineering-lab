"""Matplotlib figures driven by explicit simulation snapshots and formulas."""

import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
import networkx as nx
import numpy as np

from from_scratch import majority_probability
from multi_agent_math import (TASK_NAMES, WORKER_SUCCESS, critic_probabilities,
                              pipeline_probability, topology, topology_metrics)
from multi_agent_simulation import NODES, STATE_COLORS


BLUE, GREEN, ORANGE, PURPLE, RED = "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#D55E00"
PALETTE = (BLUE, GREEN, ORANGE, PURPLE, RED, "#555555")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.18, "figure.facecolor": "white"})


def finish(fig, title, note="Synthetic educational model; no LLM or production measurements."):
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
    fig.text(0.03, 0.025, note, fontsize=9, color="#475569")
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.08, right=0.94, wspace=0.35, hspace=0.55)
    return fig


def draw_graph(ax, graph, positions, states=None, edge=None, progress=0.5, labels=None,
               node_size=1300, font_size=9):
    colors = [STATE_COLORS.get((states or {}).get(n, "idle"), STATE_COLORS["idle"]) for n in graph]
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#94A3B8", alpha=0.6,
                           arrows=graph.is_directed(), arrowsize=14, node_size=node_size)
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_color=colors, node_size=node_size,
                           edgecolors="#334155", linewidths=0.8)
    nx.draw_networkx_labels(graph, positions, ax=ax, labels=labels, font_size=font_size,
                            font_weight="bold")
    if edge and edge[0] in positions and edge[1] in positions:
        start, end = np.array(positions[edge[0]]), np.array(positions[edge[1]])
        nx.draw_networkx_edges(graph, positions, ax=ax, edgelist=[edge],
                               edge_color=BLUE, width=2.5, arrows=graph.is_directed(),
                               arrowsize=18, node_size=node_size)
        point = start + progress * (end - start)
        ax.scatter(*point, s=110, color=ORANGE, edgecolor="#111827", zorder=6)
    ax.margins(0.22)
    ax.set_axis_off()


POSITIONS = {"User": (0, 1), "Supervisor": (1.3, 1), "Router": (1.3, 2),
             "Research": (2.7, 2), "Analysis": (2.7, 1), "Calculation": (2.7, 0),
             "Critic": (4.1, 1), "Final response": (5.5, 1.6), "Human review": (5.5, 0.4)}


def supervisor_frame(story, index, progress=0.5):
    event = story[index]
    graph = nx.DiGraph()
    graph.add_nodes_from(NODES)
    graph.add_edges_from((e.sender, e.receiver) for e in story if e.sender != e.receiver)
    fig, (ax, info) = plt.subplots(1, 2, figsize=(12, 6.8), gridspec_kw={"width_ratios": [2.1, 1]})
    labels = {n: n.replace(" ", "\n") for n in NODES}
    draw_graph(ax, graph, POSITIONS, dict(event.states), (event.sender, event.receiver),
               progress, labels=labels, node_size=1500)
    info.axis("off")
    summary = (f"Task T95 | transition {event.step + 1}/{len(story)}\n\n"
               f"State: {event.state}\nActive role: {event.receiver}\n"
               f"Worker + critic calls: {event.calls}\nRevision budget left: {event.revisions_left}\n"
               f"Synthetic tokens: {event.tokens}\n\n"
               + textwrap.fill(event.explanation, 38) + "\n\n"
               + "Completed: " + ", ".join(event.completed)
               + "\n\nArtifacts:\n" + "\n".join(textwrap.fill(f"{k}: {v}", 38) for k, v in event.artifacts)
               + ("\n\nTermination: " + event.reason if event.reason else ""))
    info.text(0, 1, summary, va="top", fontsize=10, linespacing=1.35)
    fig.legend(handles=[Patch(color=c, label=s) for s, c in STATE_COLORS.items()],
               loc="lower center", ncol=6, bbox_to_anchor=(0.49, 0.075), frameon=False)
    return finish(fig, "Supervisor-worker: evidence, targeted revision and termination",
                  "Fixed mock workflow. Human review is a local state; no notification is sent.")


ARCHITECTURES = (
    ("Single agent", [("User", "Agent"), ("Agent", "Tool"), ("Tool", "Agent"), ("Agent", "Out")],
     ["User", "Agent", "Tool", "Agent", "Out"], "One control owner; deterministic mock policy"),
    ("Router", [("User", "Router"), ("Router", "R"), ("Router", "C"), ("C", "Out")],
     ["User", "Router", "C", "Out"], "Choose one specialist; predefined routing"),
    ("Supervisor-worker", [("S", "R"), ("R", "S"), ("S", "C"), ("C", "S"), ("S", "Out")],
     ["S", "R", "S", "C", "S", "Out"], "S owns delegation and aggregation; fixed plan here"),
    ("Generator-critic", [("User", "Gen"), ("Gen", "Critic"), ("Critic", "Gen"), ("Critic", "Out")],
     ["User", "Gen", "Critic", "Gen", "Critic", "Out"], "Explicit rejection and bounded revision"),
    ("Parallel collaboration", [("Fanout", "R"), ("Fanout", "A"), ("Fanout", "C"),
                                 ("R", "Merge"), ("A", "Merge"), ("C", "Merge")],
     ["Fanout", "R", "Merge"], "R, A, C run independently, then join (no timing scale)"),
    ("Sequential handoffs", [("User", "R"), ("R", "A"), ("A", "C"), ("C", "Out")],
     ["User", "R", "A", "C", "Out"], "Control/result passes along dependencies"),
    ("Decentralized collaboration", [("R", "A"), ("A", "C"), ("C", "R"), ("A", "Out")],
     ["R", "A", "C", "R", "A", "Out"], "Peer handoffs; scripted route, no autonomy claim"),
)


def architecture_frame(phase):
    fig, axes = plt.subplots(2, 4, figsize=(14, 8))
    for ax, (name, edges, path, caption) in zip(axes.flat, ARCHITECTURES):
        graph = nx.DiGraph(edges)
        pos = nx.circular_layout(graph)
        segment = min(int(phase * (len(path) - 1)), len(path) - 2)
        edge = (path[segment], path[segment + 1])
        progress = min(1, phase * (len(path) - 1) - segment)
        states = {edge[0]: "completed", edge[1]: "running"}
        if name == "Parallel collaboration":
            states.update({n: "running" if phase < 0.6 else "completed" for n in ("R", "A", "C")})
        draw_graph(ax, graph, pos, states, edge, progress, node_size=850, font_size=9)
        if name == "Parallel collaboration":
            for node in ("A", "C"):
                start, end = ("Fanout", node) if phase < 0.5 else (node, "Merge")
                point = np.array(pos[start]) + ((phase * 2) % 1) * (np.array(pos[end]) - pos[start])
                ax.scatter(*point, color=ORANGE, s=60, zorder=8)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.text(0.5, -0.08, textwrap.fill(caption, 34), transform=ax.transAxes, ha="center", fontsize=9)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.95, "R = Research\nA = Analysis\nC = Calculation\nS = Supervisor\n\nBlue: active owner/role\nOrange: message\n\nPhase is schematic,\nnot elapsed runtime.", fontsize=12, va="top")
    return finish(fig, "Collaboration structures: ownership, paths and joins",
                  "All paths are predefined mock workflows. Dynamic agent-driven orchestration would choose paths at runtime.")


def topology_frame(n):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, kind in zip(axes.flat, ("star", "tree", "ring", "mesh")):
        graph = topology(kind, n)
        pos = nx.circular_layout(graph) if kind != "star" else nx.shell_layout(graph, [[0], list(range(1, n))])
        nx.draw_networkx(graph, pos, ax=ax, node_size=90, with_labels=False,
                         node_color=[ORANGE if node == 0 else BLUE for node in graph],
                         edge_color="#94A3B8", width=0.6, alpha=0.85)
        m = topology_metrics(kind, n)
        ax.set_title(f"{kind.title()}: n={n}, E={m['edges']}, max degree={m['max_degree']}\n"
                     f"mean degree={m['mean_degree']:.2f}, density={m['density']:.3f}\n"
                     f"diameter={m['diameter']}, mean path={m['mean_path']:.2f}", fontsize=10)
        ax.set_axis_off()
    return finish(fig, "Potential communication pairs as participants increase",
                  "Undirected connected graphs; center is included in n. Pair count is not runtime message volume.")


def complexity_plot(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    for color, (kind, group) in zip(PALETTE, metrics.groupby("topology", sort=False)):
        for ax, column in zip(axes, ("edges", "max_degree", "mean_path")):
            ax.plot(group.nodes, group[column], label=kind, color=color,
                    linestyle="--" if kind == "tree" else "-")
    for ax, title in zip(axes, ("Potential pairs", "Largest node degree", "Average shortest path (hops)")):
        ax.set(xlabel="Total participants", ylabel=title)
        ax.legend(fontsize=9)
    return finish(fig, "Connectivity: sparse paths versus dense channels",
                  "Star/tree both have n-1 edges; ring n; mesh n(n-1)/2. Degree exposes structural load, not measured queues.")


def majority_plot(counts=(1, 3, 5, 9, 21), mc=None):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    p = np.linspace(0, 1, 201)
    for color, n in zip(PALETTE, counts):
        ax.plot(p, [majority_probability(float(x), n) for x in p], color=color,
                label=f"{n} voter(s): {n} worker outcomes/task")
    if mc is not None:
        sample = mc[(mc.n_agents == 9) & (mc.shared_probability == 0)]
        ax.errorbar(sample.accuracy, sample.majority,
                    yerr=[sample.majority - sample.ci_low, sample.ci_high - sample.majority],
                    fmt="o", color="black", capsize=3, label="9 voters: Monte Carlo + 95% Wilson CI")
    ax.axvline(0.5, color="#64748B", linestyle=":")
    ax.set(xlabel="Individual correctness probability p", ylabel="Majority correctness probability", xlim=(0, 1), ylim=(0, 1))
    ax.text(0.08, 0.88, "p < 0.5: amplifies errors", color=RED)
    ax.text(0.52, 0.12, "p > 0.5: independence can help", color=GREEN)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.78), fontsize=9)
    return finish(fig, "Independent binary voting: extra computation can help or harm",
                  "Exact binomial curves; independent identical correctness. p=0.5 stays at chance. Not LLM performance.")


def decision_frame(outcomes, frame):
    task, visible = divmod(frame, outcomes.shape[1] + 1)
    task = min(task, len(outcomes) - 1)
    votes = outcomes[task]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, correct in enumerate(votes):
        active = i < visible
        color = (GREEN if correct else RED) if active else "#CBD5E1"
        ax.scatter(i, 0.7, s=1600, color=color, edgecolor="#334155")
        ax.text(i, 0.7, ("C" if correct else "W") if active else "?", ha="center", va="center", weight="bold")
    complete = visible == len(votes)
    majority = votes.sum() > len(votes) // 2
    ax.text((len(votes) - 1) / 2, 0.2,
            f"Majority: {'CORRECT' if majority else 'INCORRECT'} ({int(votes.sum())}/{len(votes)} correct)" if complete else "Wait for every vote before aggregation",
            ha="center", fontsize=15, color=(GREEN if majority else RED) if complete else "#334155")
    ax.set(xlim=(-1, len(votes)), ylim=(0, 1.1))
    ax.set_axis_off()
    return finish(fig, f"Synthetic task {task + 1}: reveal individual votes, then aggregate",
                  "C = correct, W = wrong. Small illustrative sample only; quantitative estimates use at least 100,000 tasks.")


def correlation_plot(mc):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    rho = np.linspace(0, 1, 41)
    p = 0.8
    for n, color in zip((3, 9, 21), PALETTE):
        ax.plot(rho, [majority_probability(p, n, float(r)) for r in rho], color=color, label=f"{n} voters: theory")
        sample = mc[(mc.n_agents == n) & (mc.accuracy == p)]
        ax.errorbar(sample.shared_probability, sample.majority,
                    yerr=[sample.majority - sample.ci_low, sample.ci_high - sample.majority],
                    fmt="o", capsize=4, color=color)
    ax.axhline(p, color="#475569", linestyle="--", label="Single voter p=0.8")
    ax.set(xlabel="Shared-outcome branch probability rho", ylabel="Collective correctness probability", ylim=(0.75, 1.01))
    ax.legend()
    return finish(fig, "Dependent errors remove independent-voting gains",
                  "Dots: Monte Carlo with 95% Wilson intervals. Mixture retains marginal p; it is not a universal LLM error model.")


def correlation_surface(p=0.8, azimuth=35):
    n, rho = np.arange(1, 32, 2), np.linspace(0, 1, 31)
    xx, yy = np.meshgrid(n, rho)
    zz = np.array([[majority_probability(p, int(k), float(r)) for k in n] for r in rho])
    fig = plt.figure(figsize=(10, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    norm = Normalize(0, 0.45)
    ax.plot_surface(xx, yy, zz, facecolors=plt.cm.viridis(norm(zz - p)), linewidth=0,
                    shade=False, alpha=0.95)
    ax.set(xlabel="Voters (odd n)", ylabel="Shared probability rho", zlabel="Collective accuracy", zlim=(0.5, 1))
    ax.view_init(elev=27, azim=azimuth)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=0.55,
                 pad=0.12, label="Gain over p (probability units)")
    return finish(fig, f"Collective accuracy under the shared-outcome mixture | p={p:.2f}",
                  "Surface interpolates odd n only. Rho=1 duplicates outcomes; no additional information is created.")


def gain_heatmap():
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=True)
    n, rho = np.arange(1, 32, 2), np.linspace(0, 1, 31)
    for ax, p in zip(axes, (0.55, 0.7, 0.8, 0.9)):
        z = np.array([[majority_probability(p, int(k), float(r)) - p for k in n] for r in rho])
        image = ax.imshow(z, origin="lower", aspect="auto", extent=(0, 32, 0, 1), vmin=0, vmax=0.45, cmap="viridis")
        ax.set(title=f"p={p:.2f}", xlabel="Odd voter count")
    axes[0].set_ylabel("Shared-outcome probability rho")
    fig.colorbar(image, ax=list(axes), shrink=0.75, pad=0.03, label="Accuracy gain (probability units)")
    fig.suptitle("Independent information, not agent labels, drives this voting gain", y=0.96, weight="bold")
    fig.text(0.03, 0.02, "Exact mixture; each column is an odd voter count. All gains vanish at rho=1.", fontsize=9)
    return fig


def reliability_plot(retries=False):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    stages = np.arange(1, 31)
    for value, color in zip(((1, 2, 3) if retries else (0.8, 0.9, 0.95, 0.99)), PALETTE):
        p, attempts = (0.9, value) if retries else (value, 1)
        ax.plot(stages, [pipeline_probability(p, int(n), attempts) for n in stages],
                label=f"{attempts} total attempt(s)/stage, p={p}" if retries else f"Stage reliability p={p}", color=color)
    ax.set(xlabel="Mandatory stages", ylabel="End-to-end success probability", ylim=(0, 1.02))
    ax.legend()
    return finish(fig, "Independent recovery across mandatory stages" if retries else "Every mandatory stage must succeed",
                  "P=[1-(1-p)^r]^n; r includes initial attempt. Unchanged independent attempts/stages; no semantic LLM claim.")


def propagation_frame(stage, failed_at=2):
    fig, ax = plt.subplots(figsize=(11, 5))
    graph = nx.DiGraph((i, i + 1) for i in range(5))
    positions = {i: (i, 0) for i in range(6)}
    states = {i: "completed" for i in range(min(stage, failed_at))}
    if stage >= failed_at:
        states[failed_at] = "rejected"
    elif stage < 6:
        states[stage] = "running"
    draw_graph(ax, graph, positions, states, labels={i: f"Stage {i+1}" for i in graph}, node_size=1800)
    ax.text(0.5, 0.05, "Stage 3 failed: downstream work is BLOCKED, not executed as valid" if stage >= failed_at else "Advance only after the mandatory predecessor succeeds", transform=ax.transAxes, ha="center", fontsize=12)
    return finish(fig, "Sequential failure propagation: one failed dependency blocks completion",
                  "Constructed execution trace; probability curves are calculated separately from independent-stage assumptions.")


def critic_frame(data, index):
    correct, accepted = bool(data.iloc[index].correct), bool(data.iloc[index].accepted)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    graph = nx.DiGraph([("Generator", "Critic"), ("Critic", "Accepted"), ("Critic", "Rejected")])
    positions = {"Generator": (0, 0), "Critic": (1, 0), "Accepted": (2, 0.6), "Rejected": (2, -0.6)}
    target = "Accepted" if accepted else "Rejected"
    draw_graph(ax, graph, positions, {target: "completed" if correct == accepted else "rejected"},
               ("Critic", target), labels=None, node_size=2300)
    outcome = ("Correct" if correct else "Incorrect") + (" and accepted" if accepted else " and rejected")
    ax.text(0.5, -0.02, f"Candidate {index+1}: {outcome}", transform=ax.transAxes, ha="center", fontsize=14)
    return finish(fig, "A critic is a probabilistic selector, not a truth guarantee",
                  "Generator q=0.70; critic alpha=0.20, beta=0.10. Outcome labels come from the synthetic oracle.")


def matrix_plot(matrix, title, xlabels, ylabels, xlabel, ylabel, fmt=".3f", vmax=1):
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    matrix = np.asarray(matrix, dtype=float)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels)), labels=xlabels)
    ax.set_yticks(range(len(ylabels)), labels=ylabels)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center",
                    color="white" if matrix[i, j] > vmax * 0.6 else "#111827", fontsize=12)
    fig.colorbar(image, ax=ax, label="Probability over all candidates" if matrix.shape == (2, 2) else "P(selected worker | true task)")
    return finish(fig, title)


def critic_heatmap(coverage=False, q=0.7):
    fig, ax = plt.subplots(figsize=(9, 5.7))
    values = np.linspace(0, 1, 51)
    cells = [[critic_probabilities(q, float(a), float(b)) for a in values] for b in values]
    key = "coverage" if coverage else "accepted_accuracy"
    zz = np.array([[np.nan if x[key] is None else x[key] for x in row] for row in cells])
    cmap = plt.cm.viridis.with_extremes(bad="#E5E7EB")
    image = ax.imshow(zz, origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set(xlabel="False acceptance alpha = P(accept | incorrect)", ylabel="False rejection beta = P(reject | correct)")
    fig.colorbar(image, ax=ax, label="Acceptance coverage" if coverage else "Correctness among accepted outputs")
    return finish(fig, f"Critic {'coverage' if coverage else 'accepted-output accuracy'} | generator q={q}",
                  "One pass. Gray = undefined when coverage=0; rejecting everything is not perfect accepted-output accuracy.")


def routing_frame(data, frame):
    row_index, phase = divmod(frame, 4)
    row = data.iloc[row_index % len(data)]
    selected = int(row.initial_worker if phase < 2 else row.final_worker)
    graph = nx.DiGraph([("Task", "Router"), *(("Router", name) for name in TASK_NAMES),
                        *((name, "Validate") for name in TASK_NAMES),
                        ("Validate", "Router"), ("Validate", "Final"), ("Validate", "Human")])
    pos = {"Task": (0, 1), "Router": (1, 1), "Research": (2, 2), "Calculation": (2, 1),
           "Data analysis": (2, 0), "Validate": (3, 1), "Final": (4, 1.7), "Human": (4, 0.3)}
    if phase == 0:
        edge = ("Task", "Router")
    elif phase == 1:
        edge = ("Router", TASK_NAMES[selected])
    elif phase == 2 and row.rerouted:
        edge = ("Validate", "Router")
    elif phase == 2:
        edge = (TASK_NAMES[selected], "Validate")
    else:
        edge = ("Validate", "Final" if row.success else "Human")
    fig, ax = plt.subplots(figsize=(11, 6))
    draw_graph(ax, graph, pos, {edge[1]: "running"}, edge, node_size=1600,
               labels={n: n.replace(" ", "\n") for n in graph})
    ax.text(0.5, 0.01, f"Task {row_index+1}: true type={TASK_NAMES[int(row.task_type)]}; initial={TASK_NAMES[int(row.initial_worker)]}\n"
            f"Rerouted={bool(row.rerouted)}; final worker={TASK_NAMES[int(row.final_worker)]}; success={bool(row.success)}",
            transform=ax.transAxes, ha="center", fontsize=11)
    return finish(fig, "Delegation: specialization, misroutes, bounded rerouting and escalation",
                  "Synthetic task labels and outcome oracle; detection=0.8, at most one correct reroute. No real human queue.")


def gantt_plot(data, stats, time=None):
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, row in data.iterrows():
        end = row.end if time is None else min(row.end, max(row.start, time))
        color = ORANGE if row.overhead else BLUE
        if row.task in stats["critical_tasks"]:
            color = PURPLE if not row.overhead else ORANGE
        ax.barh(i, row.duration, left=row.start, height=0.6, color="#E2E8F0")
        ax.barh(i, max(0, end - row.start), left=row.start, height=0.6, color=color)
        if row.resource_wait > 0:
            ax.plot([row.ready_at, row.start], [i, i], color=RED, linestyle=":", linewidth=2)
        ax.text(row.start + row.duration / 2, i, f"slot {int(row.slot)+1}", ha="center", va="center", fontsize=9)
    ax.set_yticks(range(len(data)), labels=data.task)
    ax.invert_yaxis()
    ax.set(xlabel="Simulated seconds", xlim=(0, stats["makespan"] + 0.4))
    if time is not None:
        ax.axvline(time, color=GREEN, label=f"t={time:.1f}s")
    fig.legend(handles=[Patch(color=PURPLE, label="Critical-path work"), Patch(color=ORANGE, label="Control overhead"),
                        Patch(color=BLUE, label="Other work"), Patch(color=RED, label="Ready but resource-limited")],
               fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False)
    if time is not None:
        ax.text(0.98, 0.96, f"Virtual clock: {time:.1f}s", transform=ax.transAxes, ha="right", va="top", color=GREEN)
    finish(fig, f"DAG schedule | workers={stats['concurrency']} | makespan={stats['makespan']:.1f}s | critical path={stats['critical_path']:.1f}s",
           f"Work={stats['total_work']:.1f} slot-s; idle={stats['idle_slot_seconds']:.1f} slot-s; speedup={stats['speedup']:.2f}x. No sleeping or measured runtime.")
    fig.subplots_adjust(top=0.76)
    return fig


def scheduling_plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    names = list(results)
    stats = [results[n][1] for n in names]
    axes[0].bar(range(len(names)), [s["makespan"] for s in stats], color=BLUE, label="Scheduled makespan")
    axes[0].plot(range(len(names)), [s["critical_path"] for s in stats], "o", color=RED, label="Weighted critical path lower bound")
    axes[0].set(ylabel="Simulated seconds")
    axes[1].bar(range(len(names)), [s["idle_slot_seconds"] for s in stats], color=ORANGE)
    axes[1].set(ylabel="Idle slot-seconds = capacity * makespan - work")
    for ax in axes:
        ax.set_xticks(range(len(names)), labels=names, rotation=22, ha="right", fontsize=9)
    axes[0].legend(fontsize=9)
    finish(fig, "Dependencies and worker capacity determine latency",
           "Independent and dependent scenarios have different explicit work; speedup is relative to each scenario's own serial work.")
    fig.subplots_adjust(bottom=0.25)
    return fig


def tradeoff_plot(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for i, row in data.iterrows():
        marker = "*" if row.pareto else "o"
        size = 200 if row.pareto else 70
        axes[0].scatter(row.expected_cost, row.mean_latency, s=size, marker=marker, color=PALETTE[i % len(PALETTE)], label=row.family)
        axes[0].annotate(f"{row.success_rate:.1%}", (row.expected_cost, row.mean_latency), xytext=(4, 5), textcoords="offset points", fontsize=9)
        axes[1].errorbar(i, row.success_rate, yerr=[[row.success_rate-row.ci_low], [row.ci_high-row.success_rate]],
                         fmt="o", color=PALETTE[i % len(PALETTE)], capsize=4)
    axes[0].set(xlabel="Expected cost (synthetic currency/task)", ylabel="Mean simulated latency (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9, loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False)
    axes[1].set_xticks(range(len(data)), labels=data.family, rotation=24, ha="right", fontsize=9)
    axes[1].set(ylabel="Unconditional task success rate", ylim=(0, 1.02))
    finish(fig, "Hypothetical architectural trade-offs | stars = 3-objective Pareto set",
           "Unequal documented compute budgets; labels are success rates; error bars are 95% Wilson intervals, not LLM benchmarks.")
    fig.subplots_adjust(top=0.76, bottom=0.25)
    return fig


def state_frame(story, index):
    event = story[index]
    states = ("RECEIVED", "PLANNING", "ROUTING", "EXECUTING", "AGGREGATING", "VALIDATING",
              "REVISING", "COMPLETED", "FAILED", "HUMAN_REVIEW")
    graph = nx.DiGraph()
    graph.add_nodes_from(states)
    graph.add_edges_from((a.state, b.state) for a, b in zip(story, story[1:]) if a.state != b.state)
    fig, (ax, info) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [1.3, 1]})
    draw_graph(ax, graph, nx.circular_layout(graph), {event.state: "running"}, node_size=1550, font_size=8)
    info.axis("off")
    info.text(0, 1, f"Task: T95\nState: {event.state}\nActive: {event.receiver}\n"
              f"Completed subtasks: {', '.join(event.completed)}\n"
              f"Revisions left: {event.revisions_left}\nSynthetic tokens: {event.tokens}\n"
              f"Reason: {event.reason or 'in progress'}\n\nShared artifacts:\n"
              + "\n".join(textwrap.fill(f"{k}: {v}", 42) for k, v in event.artifacts)
              + "\n\n" + textwrap.fill(event.explanation, 42), va="top", fontsize=11, linespacing=1.5)
    return finish(fig, "Execution state: artifacts persist while one worker revises",
                  "Finite mock trace; counters bound repeated work, not the duration of a nonreturning external call.")


def termination_frame(stories, phase):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (mode, story) in zip(axes.flat, stories.items()):
        event = story[min(int(phase * len(story)), len(story) - 1)]
        color = GREEN if event.state == "COMPLETED" else ORANGE if event.state == "HUMAN_REVIEW" else BLUE
        ax.set_axis_off()
        ax.text(0, 0.97, mode.replace("_", " ").title(), va="top", fontsize=14, weight="bold", color=color)
        ax.text(0, 0.8, f"Task T95 | transition {event.step+1}/{len(story)}\n{event.state} | active={event.receiver}\n"
                f"Calls={event.calls}; revisions left={event.revisions_left}; tokens={event.tokens}\n"
                f"Completed: {', '.join(event.completed)}\nReason: {event.reason or 'running'}\n\n"
                + textwrap.fill(event.explanation, 58), va="top", linespacing=1.5)
    return finish(fig, "Termination policies: success, repair, repetition and exhaustion",
                  "Panels advance by trace phase, not synchronized wall time. Escalation is represented locally only.")
