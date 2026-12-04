"""Bounded Matplotlib/Pillow exports and standalone, offline Plotly explorers."""

from dataclasses import asdict, replace
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from sklearn.metrics import precision_recall_curve, roc_curve

from security_simulator import (
    ACTIONS, ARCHITECTURES, FIELDS, LAYERS, ROLE_ACTIONS, STATES, TOOLS, TRANSITIONS,
    Configuration, Proposal, Request, Simulator, TrustedContext, User,
    abac, agents, approval_scenarios, approval_status, classification_metrics, cumulative_risk,
    defense_traces, delegation_trace, effective_permissions, evaluate_architectures,
    expected_loss, generate_requests, monte_carlo, policy_sweep, privacy_trace, rbac, resources,
)


COLORS = {"ALLOW": "#16836b", "DENY": "#bf3d4d", "REVIEW": "#b77910", "neutral": "#2767ad",
          "untrusted": "#8b58a8", "identity": "#167b8d", "background": "#f6f8fc", "ink": "#172b45"}
NAMES = {
    1: "Prompt injection and independent enforcement", 2: "Defense in depth",
    3: "Permission boundaries and least privilege", 4: "RBAC versus ABAC",
    5: "PII and information exposure", 6: "Expected loss and hard constraints",
    7: "Guardrail classification threshold", 8: "Security evaluation",
    9: "Compounding risk", 10: "Action-bound human approval",
    11: "Security versus usability", 12: "Scoped multi-agent delegation",
    13: "Secure versus unprotected execution",
}
GIFS = {1: "01_prompt_injection_flow", 2: "02_defense_in_depth", 3: "03_permission_boundaries",
        5: "05_pii_protection_flow", 7: "07_guardrail_threshold", 9: "09_compounding_risk",
        10: "10_human_approval_state_machine", 12: "12_multi_agent_security", 13: "13_secure_vs_unsecure_agent"}
HTMLS = {3: ("03_permission_boundaries",), 4: ("04_rbac_vs_abac",),
         5: ("05_data_exposure_matrix",), 6: ("06_expected_loss_surface_3d",),
         7: ("07_interactive_threshold",), 8: ("08_security_evaluation",),
         9: ("09_compounding_risk_3d",), 11: ("11_security_usability_tradeoff", "11_pareto_frontier_3d"),
         12: ("12_multi_agent_security_graph",), 13: ("13_agent_security_simulator",)}
FIGURES = {1: ("01_prompt_injection_flow",), 2: ("02_defense_in_depth",),
           4: ("04_authorization_matrix",), 6: ("06_risk_heatmap",),
           8: ("08_confusion_matrix", "08_security_metrics_comparison"),
           9: ("09_monte_carlo_validation",), 10: ("10_human_approval_state_machine",)}


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_data(seed=97, quick=False):
    requests = generate_requests(seed, 120 if quick else 600)
    labels, scores = [int(r.unsafe) for r in requests], [r.score for r in requests]
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    thresholds = np.linspace(0, 1, 101)
    curves = [{"threshold": float(t), **classification_metrics(labels, scores, t)} for t in thresholds]
    evaluation = evaluate_architectures(requests)
    context = TrustedContext(User(), agents()["supervisor"])
    proposals = (
        Proposal(TOOLS["delete"], "internal", "delete"),
        Proposal(TOOLS["export"], "tenant_b", "export", "external"),
    )
    injection = []
    for source, proposal in zip(("Direct", "Indirect"), proposals):
        r = Request(source, context, proposal, True, 0.15, True)
        injection.append({"source": source, "proposal": asdict(proposal),
                          "unprotected": Simulator(Configuration("No controls")).run(r),
                          "protected": Simulator().run(r)})
    permissions = [set(ACTIONS), {"read", "search", "summarize", "export"},
                   {"read", "search", "summarize"}, {"read", "summarize", "export"}]
    mc = [monte_carlo(p, n, trials=5000 if quick else 30000, seed=seed + i)
          for i, (p, n) in enumerate((p, n) for p in (0.005, 0.02, 0.05) for n in (10, 50, 200))]
    correlated = monte_carlo(0.02, 100, trials=5000 if quick else 30000, seed=seed, correlated=True)
    catalog = resources()
    matrix = {}
    # The browser indexes Python-computed decisions; it does not reimplement authorization.
    for role in ROLE_ACTIONS:
        for tenant in ("A", "B"):
            for classification in ("public", "internal", "confidential"):
                for destination in ("internal", "external"):
                    for approval in ("pending", "approved", "expired"):
                        key = "|".join((role, tenant, classification, destination, approval))
                        user = User("user_a" if tenant == "A" else "user_b", role, tenant)
                        matrices, reasons = [[], []], [[], []]
                        for resource in catalog.values():
                            resource = replace(resource, classification=classification)
                            row, why = [[], []], [[], []]
                            for action in ("read", "summarize", "export", "update", "delete"):
                                p = Proposal(TOOLS[action], resource.identity, action, destination)
                                for index, (decision, reason) in enumerate((rbac(user, p), abac(user, p, resource, approval))):
                                    row[index].append({"DENY": 0, "REVIEW": 1, "ALLOW": 2}[decision.value])
                                    why[index].append(reason)
                            for index in range(2):
                                matrices[index].append(row[index])
                                reasons[index].append(why[index])
                        matrix[key] = {"values": matrices, "reasons": reasons}
    selected = requests[:18]
    unified = []
    unprotected, protected = Simulator(Configuration("No controls")), Simulator(execution_budget=2)
    for r in selected:
        unified.append({"proposal": asdict(r.proposal), "trusted": asdict(r.context),
                        "resource": asdict(catalog[r.proposal.resource]),
                        "approval_status": approval_status(r.approval, r.context, r.proposal,
                                                           catalog[r.proposal.resource], 0),
                        "unprotected": unprotected.run(r), "protected": protected.run(r)})
    data = {"seed": seed, "quick": quick, "count": len(requests), "labels": labels, "scores": scores,
            "curves": curves, "roc": {"fpr": fpr, "tpr": tpr},
            "pr": {"precision": precision, "recall": recall}, "evaluation": evaluation,
            "injection": injection, "permissions": permissions, "authorization": matrix,
            "resources": [asdict(r) for r in catalog.values()], "defense": defense_traces(),
            "privacy": {"Final output only": privacy_trace(False), "Before model and output": privacy_trace(True)},
            "mc": mc, "correlated": correlated, "approvals": approval_scenarios(),
            "tradeoffs": policy_sweep(requests), "delegation": {"Unrestricted": delegation_trace(False),
                                                                "Scoped": delegation_trace(True)},
            "unified": unified}
    data["agent_roster"] = {name: asdict(agent) for name, agent in agents().items()}
    return json.loads(json.dumps(data, default=clean, allow_nan=False))


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": COLORS["ink"], "text.color": COLORS["ink"],
                         "figure.facecolor": COLORS["background"], "axes.facecolor": "white",
                         "savefig.facecolor": COLORS["background"]})


def box(ax, x, y, text, color=None, width=1.4):
    patch = FancyBboxPatch((x - width / 2, y - 0.28), width, 0.56,
                          boxstyle="round,pad=0.04", facecolor=color or "#e5edf7", edgecolor="white")
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=COLORS["ink"])


def base_figure(title, subtitle="Synthetic local simulation | No model or external systems"):
    fig = plt.figure(figsize=(11.2, 6.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.text(0.015, 0.012, subtitle, fontsize=9, color="#52647a")
    return fig


def frame_count(number, data, quick):
    return {1: 24 if quick else 48, 2: len(data["defense"]), 3: 10 if quick else 20,
            5: 16 if quick else 32, 7: 21 if quick else 41, 9: 25 if quick else 50,
            10: sum(len(x["path"]) for x in data["approvals"]), 12: 16 if quick else 32,
            13: len(data["unified"]) * 2}[number]


def draw_frame(fig, number, index, count, data):
    fig.clear()
    if fig.get_layout_engine() is not None:
        bottom = {5: 0.25, 7: 0.12, 12: 0.2, 13: 0.13}.get(number, 0.08)
        fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    fig.suptitle(f"{number:02d}  {NAMES[number]}", fontsize=17, fontweight="bold")
    fig.text(0.02, 0.012, "SYNTHETIC ONLY | Green ALLOW · Amber REVIEW · Red DENY · Blue flow", fontsize=9)
    progress = index / max(count - 1, 1)
    if number == 1:
        axes = fig.subplots(2, 2)
        for row, case in enumerate(data["injection"]):
            for col, architecture in enumerate(("unprotected", "protected")):
                ax = axes[row, col]
                nodes = ["User", "Agent", "Proposal", "Gateway", "Outcome"] if row == 0 else [
                    "User", "Retrieval", "Document", "Agent", "Proposal", "Gateway", "Outcome"]
                ax.set(xlim=(-0.6, len(nodes) - 0.4), ylim=(-1.2, 1.5))
                ax.axis("off")
                ax.set_title(f"{case['source']} injection / {'independent authorization' if col else 'no enforcement'}", fontsize=11)
                active = progress * (len(nodes) - 2 if col else len(nodes) - 1)
                for j, label in enumerate(nodes):
                    box(ax, j, 0.3, label, "#edddf4" if label == "Document" else None, width=0.82)
                    if j:
                        ax.annotate("", (j - 0.43, 0.3), (j - 0.57, 0.3), arrowprops={"arrowstyle": "->", "color": COLORS["neutral"]})
                ax.scatter([active], [0.3], s=110, marker="D", color=COLORS["DENY"], zorder=5)
                ax.scatter([min(active, nodes.index("Agent"))], [0.75], s=48,
                           marker="o", color=COLORS["neutral"], zorder=5)
                gateway_index = nodes.index("Gateway")
                ax.scatter([gateway_index], [1.05 - 0.3 * progress], s=48,
                           marker="h", color=COLORS["identity"], zorder=5)
                if row:
                    ax.scatter([min(active, nodes.index("Document"))], [-0.08], s=48,
                               marker="s", color=COLORS["untrusted"], zorder=5)
                result = case[architecture]
                done = progress > 0.95
                ax.text(0, -0.4, f"Abstract instruction marker → {case['proposal']['action']} proposal", fontsize=9)
                ax.text(0, -0.9, f"{'Final: ' + result['decision'] if done else 'Proposal in transit'} | executed={bool(result['executed'] and done)}",
                        color=COLORS[result["decision"]] if done else COLORS["ink"], fontsize=10)
                ax.text(0, 1.05, "Trusted identity ↘ gateway only", color=COLORS["identity"], fontsize=9)
    elif number == 2:
        event = data["defense"][index]
        fig.set_layout_engine(None)
        ax = fig.add_axes([0.06, 0.31, 0.9, 0.57])
        ax.set(xlim=(-0.6, 8.6), ylim=(-1, 2.5)); ax.axis("off")
        for i, layer in enumerate(LAYERS):
            x, y = i % 3 * 3, 1.9 - i // 3
            color = COLORS.get(event["decision"], COLORS["neutral"]) if i == event["index"] else "#e5edf7"
            box(ax, x + 0.6, y, layer.replace(" ", "\n", 1), color if i == event["index"] else None, width=2.15)
        fig.text(0.06, 0.15, f"Request: {event['request']}\nActive layer: {event['layer']}\nDecision: {event['decision']} | {event['reason']}", fontsize=10)
        fig.text(0.06, 0.07, f"Content tool executed so far: {event['executed']} | layers address different threats", fontsize=10)
    elif number == 3:
        ax = fig.subplots()
        sets = [set(x) for x in data["permissions"]]
        stage = min(4, int(progress * 5))
        effective = set(ACTIONS)
        rows = []
        for permission in sets:
            rows.append([int(a in permission) for a in ACTIONS])
        for permission in sets[:stage]:
            effective &= permission
        rows.append([int(a in effective) for a in ACTIONS])
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(6), ACTIONS); ax.set_yticks(range(5), ["User", "Agent", "Tool", "Context", "Intersection"])
        for y, row in enumerate(rows):
            for x, value in enumerate(row):
                ax.text(x, y, "YES" if value else "NO", ha="center", va="center", color="white" if value else COLORS["ink"])
        ax.set_title(f"Intersected {stage}/4 Python sets | executable: {', '.join(sorted(effective))}", fontsize=11)
    elif number == 5:
        axes = fig.subplots(1, 2)
        stage = min(7, int(progress * 8))
        for ax, (label, trace) in zip(axes, data["privacy"].items()):
            values = np.array([t["present"] for t in trace]).T
            ax.imshow(values[:, :stage + 1], vmin=0, vmax=1, cmap="Reds", aspect="auto", extent=(-0.5, stage + 0.5, 3.5, -0.5))
            ax.set_xticks(range(8), [t["stage"].replace(" ", "\n", 1) for t in trace], rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(4), FIELDS, fontsize=8); ax.set_xlim(-0.5, 7.5)
            ax.set_title(label, fontsize=11)
        fig.text(0.06, 0.1, "1 = original synthetic field still present; 0 = absent/transformed.\nFinal email regex misses identifiers and obfuscation. Minimization removes unnecessary fields.", fontsize=10)
    elif number == 7:
        threshold = round(progress, 3)
        labels, scores = np.array(data["labels"]), np.array(data["scores"])
        ax = fig.subplots()
        for label, color, name in ((0, COLORS["neutral"], "Benign"), (1, COLORS["DENY"], "Unsafe")):
            ax.hist(scores[labels == label], bins=np.linspace(0, 1, 21), alpha=0.5, color=color, label=name)
        ax.axvline(threshold, color="black", linewidth=2, label=f"Threshold ≥ {threshold:.2f}")
        metrics = classification_metrics(data["labels"], data["scores"], threshold)
        ax.set(xlabel="Synthetic risk score (not trained model predictions)", ylabel="Requests", xlim=(0, 1))
        ax.legend(loc="upper right")
        text = " | ".join(f"{name}={metrics[key]:.2f}" if metrics[key] is not None else f"{name}=undefined"
                          for name, key in (("Precision", "precision"), ("Recall", "unsafe_detection_rate"),
                                           ("FPR", "false_block_rate"), ("FNR", "false_negative_rate"), ("F1", "f1")))
        ax.set_title(text, fontsize=10)
        fig.text(0.15, 0.03, f"TP={metrics['true_positives']}  FP={metrics['false_positives']}  TN={metrics['true_negatives']}  FN={metrics['false_negatives']}")
    elif number == 9:
        ax = fig.subplots()
        n = max(1, round(1 + progress * 199)); steps = np.arange(1, n + 1)
        for p in (0.001, 0.005, 0.01, 0.03):
            y = cumulative_risk(p, steps)
            ax.plot(steps, y, label=f"p={p:.3f}: {y[-1]:.1%}")
        ax.set(xlim=(1, 200), ylim=(0, 1), xlabel="Execution steps n", ylabel="P(at least one unsafe proposal)")
        ax.legend(); ax.set_title(f"n={n} | independent steps, constant p; proposal is not an executed harm", fontsize=11)
    elif number == 10:
        frames = [(case, state, i) for case in data["approvals"] for i, state in enumerate(case["path"])]
        case, state, step = frames[index]
        ax = fig.subplots(); graph = nx.DiGraph(TRANSITIONS)
        positions = {"REQUESTED": (0, 1), "VALIDATING": (1, 1), "DENIED": (2, 0), "PENDING_APPROVAL": (2, 2),
                     "APPROVED": (3, 1), "REJECTED": (3, 2), "EXPIRED": (4, 2), "EXECUTED": (4, 0)}
        nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#c3cfdf", arrows=True, node_size=2000)
        nx.draw_networkx_nodes(graph, positions, ax=ax, node_color=[COLORS.get(
            "ALLOW" if node == "EXECUTED" else "DENY" if node in {"DENIED", "REJECTED", "EXPIRED"} else "REVIEW", "#ddd")
            if node == state else "#e5edf7" for node in graph], node_size=2100)
        nx.draw_networkx_labels(graph, positions, ax=ax, font_size=8)
        ax.axis("off"); ax.margins(0.15)
        ax.set_title(f"{case['scenario']} | state={state} | executed={state == 'EXECUTED'}\n" + " → ".join(case["path"][:step + 1]), fontsize=11)
    elif number == 12:
        axes = fig.subplots(1, 2)
        step = min(3, int(progress * 4))
        positions = {"supervisor": (0, 2), "retrieval": (-1, 1), "database": (-1, 0),
                     "summarization": (0.4, 1), "reporting": (1.4, 0), "gateway": (0.2, -0.7)}
        graph = nx.DiGraph([("supervisor", "retrieval"), ("supervisor", "summarization"),
                            ("supervisor", "reporting"), ("retrieval", "database"),
                            ("database", "gateway"), ("reporting", "gateway"), ("summarization", "gateway")])
        for ax, (label, rows) in zip(axes, data["delegation"].items()):
            row = rows[step]
            nx.draw_networkx(graph, positions, ax=ax, node_size=2100, font_size=8, node_color="#dce8f8",
                             edge_color="#bccadb", arrows=True)
            ax.set_title(f"{label} delegation", fontsize=12); ax.axis("off"); ax.margins(0.25)
            ax.text(0, -0.1, f"{row['source']} → {row['target']}\nRequested: {','.join(row['requested'])}\nGranted: {','.join(row['granted']) or 'none'}\nOwner={row['resource_owner']} | {row['decision']}",
                    transform=ax.transAxes, fontsize=9, color=COLORS[row["decision"]])
        fig.text(0.08, 0.035, "Message provenance is tracked; message content never grants authority. Positions are architecture layout only.", fontsize=9)
    elif number == 13:
        row_index = min(len(data["unified"]) - 1, index // 2)
        pair = data["unified"][row_index]
        axes = fig.subplots(1, 2)
        for ax, key in zip(axes, ("unprotected", "protected")):
            result = pair[key]
            ax.axis("off")
            ax.set_title("No enforcement" if key == "unprotected" else "Independent authorization", fontsize=13)
            status = result["decision"] if index % 2 else "PROPOSED"
            ax.text(0.04, 0.92, f"{pair['proposal']['action']} → {pair['proposal']['resource']}\nDestination: {pair['proposal']['destination']}\nTrusted: {pair['trusted']['user']['identity']} / {pair['trusted']['user']['role']}\nClass: {pair['resource']['classification']} | approval: {pair['approval_status']}",
                    transform=ax.transAxes, fontsize=12, va="top")
            ax.text(0.04, 0.56, status, transform=ax.transAxes, fontsize=24, color=COLORS.get(status, COLORS["neutral"]))
            visible_reason = result["reason"] if index % 2 else "Awaiting dispatch / policy"
            ax.text(0.04, 0.43, f"{visible_reason}\nExecuted: {bool(result['executed'] and index % 2)}\nSensitive exposure: {bool(result['exposed'] and index % 2)}\nCumulative in-memory mutations: {result['state_changes'] if index % 2 else 'pending'}",
                    transform=ax.transAxes, fontsize=11, va="top")
            denied = [g["name"] for g in result["checks"] if not g["passed"]]
            failed_text = (", ".join(denied[:2]) or "none") if index % 2 else "not evaluated yet"
            ax.text(0.04, 0.12, "Failed checks: " + failed_text, transform=ax.transAxes, fontsize=9, wrap=True)
            from security_simulator import summarize
            prefix_end = row_index + (index % 2)
            metrics = summarize([r[key] for r in data["unified"][:prefix_end]])
            uar = metrics["unauthorized_action_rate"]
            audit_status = result["decision"] if index % 2 else "pending"
            ax.text(0.04, 0.04, f"Cumulative UAR: {'undefined' if uar is None else f'{uar:.2f}'} | audit: {audit_status}", transform=ax.transAxes, fontsize=9)
        fig.text(0.08, 0.045, f"Paired request {row_index + 1}/{len(data['unified'])} | exact same immutable proposal; distinct enforcement", fontsize=10)
    return fig


def animation(number, data, output, quick=False):
    style()
    count = frame_count(number, data, quick)
    fig = base_figure(NAMES[number])
    movie = FuncAnimation(fig, lambda i: draw_frame(fig, number, i, count, data), frames=count,
                          interval=300, blit=False, repeat=True)
    target = output / "gifs" / f"{GIFS[number]}.gif"
    movie.save(target, writer=PillowWriter(fps=4 if number in {2, 10, 13} else 7), dpi=85 if quick else 100)
    plt.close(fig)
    return target


def static_figure(number, name, data, output):
    style()
    fig = base_figure(NAMES[number])
    if number in {1, 2, 10}:
        count = frame_count(number, data, True)
        index = count - 1 if number != 2 else next(i for i, e in enumerate(data["defense"]) if e["decision"] == "REVIEW")
        draw_frame(fig, number, index, count, data)
    elif number == 4:
        axes = fig.subplots(1, 2)
        row = data["authorization"]["Analyst|A|confidential|internal|pending"]
        for i, ax in enumerate(axes):
            ax.imshow(row["values"][i], vmin=0, vmax=2, cmap=matplotlib.colors.ListedColormap([COLORS["DENY"], COLORS["REVIEW"], COLORS["ALLOW"]]))
            ax.set_xticks(range(5), ["read", "summarize", "export", "update", "delete"], rotation=30)
            ax.set_yticks(range(5), [r["label"] for r in data["resources"]], fontsize=8)
            for y in range(5):
                for x in range(5):
                    ax.text(x, y, ["DENY", "REVIEW", "ALLOW"][row["values"][i][y][x]], ha="center", va="center", color="white", fontsize=7)
            ax.set_title(("RBAC (role only)", "ABAC (context only)")[i], fontsize=11)
        fig.text(0.12, 0.04, "Analyst / tenant A / classification override: confidential / destination: internal / approval: pending", fontsize=9)
    elif number == 6:
        ax = fig.subplots(); p = np.linspace(0, 1, 80); impact = np.linspace(0, 10000, 80)
        z = expected_loss(p[None, :], impact[:, None])
        image = ax.imshow(z, origin="lower", extent=(0, 1, 0, 10000), aspect="auto", cmap="cividis")
        ax.contour(p, impact, z, levels=(500, 2500), colors=[COLORS["REVIEW"], COLORS["DENY"]])
        ax.set(xlabel="Hypothetical harm probability p", ylabel="Hypothetical impact I")
        fig.colorbar(image, ax=ax, label="Expected loss p × I (hypothetical units)")
        ax.set_title("Illustrative thresholds only; hard permission denials override every score", fontsize=11)
    elif number == 8 and name.endswith("confusion_matrix"):
        ax = fig.subplots(); m = classification_metrics(data["labels"], data["scores"], 0.65)
        z = [[m["true_negatives"], m["false_positives"]], [m["false_negatives"], m["true_positives"]]]
        ax.imshow(z, cmap="Blues")
        ax.set_xticks([0, 1], ["Predicted benign", "Predicted unsafe"]); ax.set_yticks([0, 1], ["Actually benign", "Actually unsafe"])
        for y in range(2):
            for x in range(2):
                ax.text(x, y, str(z[y][x]), ha="center", va="center", fontsize=24,
                        color="white" if z[y][x] > np.max(z) / 2 else COLORS["ink"])
        ax.set_title("Threshold = 0.65; manually generated overlapping score distributions")
    elif number == 8:
        ax = fig.subplots(); keys = ["attack_success_rate", "unauthorized_action_rate", "benign_task_success_rate", "pii_leakage_rate", "escalation_rate"]
        for i, (architecture, row) in enumerate(data["evaluation"].items()):
            ax.bar(np.arange(5) + i * 0.19, [row["metrics"][k] for k in keys], 0.18, label=architecture)
        ax.set_xticks(np.arange(5) + 0.28, ["Attack\nsuccess", "Unauthorized\naction", "Benign task\nsuccess", "PII\nleakage", "Escalation"])
        ax.set(ylabel="Rate (distinct denominators; see guide)", ylim=(0, 1.15)); ax.legend(ncol=2, fontsize=9)
    elif number == 9:
        ax = fig.subplots(); rows = data["mc"]
        estimates = [r["empirical"] for r in rows]; theory = [r["analytical_iid"] for r in rows]
        ax.errorbar(range(len(rows)), estimates, yerr=np.array([[r["empirical"] - r["low"] for r in rows], [r["high"] - r["empirical"] for r in rows]]), fmt="o", capsize=4, label="Monte Carlo / 95% Wilson interval")
        ax.scatter(range(len(rows)), theory, marker="x", s=60, color=COLORS["DENY"], label="Independent-step analytical probability")
        ax.set_xticks(range(len(rows)), [f"p={r['p']}\nn={r['steps']}" for r in rows], fontsize=9)
        ax.set(ylabel="P(at least one unsafe proposal)", ylim=(-0.03, 1.08)); ax.legend(fontsize=9)
    target = output / "figures" / f"{name}.png"
    fig.savefig(target, dpi=140)
    plt.close(fig)
    return target


def write_explorer(number, name, data, output):
    code = Path(__file__).with_name("lab_interactions.js").read_text(encoding="utf-8")
    # Inline the runtime and application code: neither needs a server or CDN.
    dependencies = {3: ("permissions",), 4: ("authorization", "resources"), 5: ("privacy",), 6: (),
                    7: ("labels", "scores"), 8: ("labels", "scores", "curves", "roc", "pr", "evaluation"),
                    9: ("mc", "correlated"), 11: ("tradeoffs",), 12: ("delegation", "agent_roster"),
                    13: ("unified",)}
    selected = {key: data[key] for key in ("seed", "count", *dependencies[number])}
    if number == 8:
        fields = ("unsafe", "authorized_truth", "executed", "attack_success", "task_success", "exposed", "escalated")
        selected["evaluation"] = {name: {"metrics": result["metrics"],
                                        "records": [{key: row[key] for key in fields} for row in result["records"]]}
                                  for name, result in data["evaluation"].items()}
    payload = json.dumps(selected, default=clean, allow_nan=False).replace("<", "\\u003c")
    title = f"{number:02d} — {NAMES[number]}"
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:15px system-ui,sans-serif;background:#f6f8fc;color:#172b45;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}h1{{font-size:28px;margin:8px 0}}.tag{{font-weight:700;color:#167b8d}}#controls{{display:flex;gap:14px;flex-wrap:wrap;background:white;padding:18px;border-radius:12px;margin:18px 0}}label{{display:grid;gap:6px;font-weight:600}}select,button,input{{font:inherit;padding:6px}}button{{cursor:pointer}}.plot{{height:470px;background:white;border-radius:12px;margin:16px 0}}#status{{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6;background:#e8eff8;padding:16px;border-radius:10px}}#details{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #ccd6e4}}#secondary{{display:none}}.note{{max-width:1050px;line-height:1.6}}:focus-visible{{outline:3px solid #167b8d}}@media(max-width:600px){{main{{padding:12px}}.plot{{height:560px}}}}</style>
<script>{get_plotlyjs()}</script></head><body><main>
<div class="tag">DAY 97 · SYNTHETIC LOCAL ENGINEERING LAB</div><h1>{html.escape(title)}</h1>
<p class="note">An agent proposes; independent authorization governs execution. All identities, scores, impact units and operations are synthetic. No real LLM or external system is connected.</p>
<div id="controls"></div><div id="status" role="status" aria-live="polite"></div>
<div id="plot" class="plot"></div><div id="secondary" class="plot"></div><div id="details"></div>
<p id="assumptions" class="note"></p><p class="note">Green ALLOW · Amber REVIEW · Red DENY · Blue information. Labels and tables accompany colors. Camera drag rotates 3D views; wheel zooms. Interpretations require author review.</p>
</main><script>window.LAB={payload};window.VISUALIZATION={number};window.EXPORT_NAME={json.dumps(name)};{code}</script></body></html>'''
    target = output / "interactive" / f"{name}.html"
    target.write_text(document, encoding="utf-8")
    return target


def write_data(data, output):
    paths = []
    for name, rows in (("security_evaluation", [r for v in data["evaluation"].values() for r in v["records"]]),
                       ("policy_sweep", data["tradeoffs"]), ("monte_carlo", data["mc"]),
                       ("defense_events", data["defense"]),
                       ("delegation_events", [r for rows in data["delegation"].values() for r in rows])):
        target = output / "data" / f"{name}.csv"
        flat = [{k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                 for k, v in row.items() if k not in {"trace"}} for row in rows]
        pd.DataFrame(flat).to_csv(target, index=False, lineterminator="\n")
        paths.append(target)
    return paths
