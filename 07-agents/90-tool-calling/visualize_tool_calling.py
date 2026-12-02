"""Generate the offline, synthetic Day 90 Tool Calling visual learning laboratory."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageStat
import plotly.graph_objects as go

import tool_calling_simulation as sim


COLORS = {"model": "#6554C0", "passed": "#14805E", "failed": "#C13D4A",
          "retry": "#C77512", "inactive": "#929AA5", "external": "#2368A0", "ink": "#202C3D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": COLORS["ink"], "text.color": COLORS["ink"],
                     "figure.facecolor": "#F5F7FA", "axes.facecolor": "white"})


@dataclass
class Config:
    output_dir: Path
    seed: int = 42
    trials: int = 10000
    quick: bool = False
    show: bool = False
    durations: tuple[float, float, float] = (2., 3., 4.)
    failure_probability: float = .5
    attempt_duration: float = .4
    base_delay: float = .5
    max_delay: float = 4.
    cost_per_attempt: float = .01
    deadline: float = 3.
    clients: int = 24
    outage: float = 5.

    def path(self, folder, name):
        target = self.output_dir / folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        return target


def canvas(title, concept, limitation, *, figsize=(12, 7.2)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=.12, right=.94, top=.79, bottom=.24)
    fig.suptitle(title, x=.06, y=.96, ha="left", fontsize=19, fontweight="bold")
    fig.text(.06, .885, concept, fontsize=11, va="top")
    fig.text(.06, .13, limitation, fontsize=10, va="top", color="#536174")
    fig.text(.06, .035, "DAY 90  /  TOOL CALLING     |     SYNTHETIC EDUCATIONAL LAB     |     AUTHOR REVIEW REQUIRED", fontsize=9)
    return fig, ax


def save_gif(config, fig, update, frames, name):
    animation = FuncAnimation(fig, update, frames=frames, interval=250, repeat=True, blit=False)
    animation.save(config.path("animations", name), writer=PillowWriter(fps=3 if config.quick else 6), dpi=100)
    plt.close(fig)


def save_png(config, fig, name):
    fig.savefig(config.path("figures", name), dpi=130)
    plt.close(fig)


def save_html(config, fig, name, concept, interpretation, extra=""):
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=14),
                      height=720, margin=dict(l=70, r=70, b=70, t=100),
                      paper_bgcolor="#F5F7FA")
    plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id="tool-lab-plot",
                       config={"displaylogo": False, "responsive": True})
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(fig.layout.title.text)}</title>
<style>body{{font:16px Arial;color:#202c3d;background:#f5f7fa;margin:24px auto;max-width:1400px;padding:0 20px}}
p{{line-height:1.55}}table{{border-collapse:collapse}}td,th{{padding:8px;border:1px solid #ccd3dc}}
.table-scroll{{overflow-x:auto;max-width:100%}}</style></head>
<body><h1>Day 90 · Tool Calling</h1><p>{html.escape(concept)}</p>{plot}
<p><strong>Interpretation and limits:</strong> {html.escape(interpretation)}</p><div class="table-scroll" tabindex="0" aria-label="Synthetic data table">{extra}</div>
<p>Synthetic educational data. No model or cloud calls. Author review required.</p></body></html>'''
    config.path("interactive", name).write_text(document, encoding="utf-8")


def visualize_tool_lifecycle(config):
    labels = ["1  User request", "2  Schemas to model", "3  Tool selection", "4  Arguments",
              "5  Tool registry", "6  Input validation", "7  Authorization", "8  Business rules",
              "9  API executes", "10  Output validation", "11  Result to model", "12  Answer / next call"]
    kinds = ["inactive", "model", "model", "model", "passed", "passed", "passed", "passed", "external", "passed", "model", "model"]
    details = ['"What is the status of process 12345?"', "Available function schemas enter model context",
               "Simulated selection: get_process_status", '{"process_id": 12345}',
               "Resolve only an explicitly registered function", "Strict integer; positive ID; no extra fields",
               "Trusted context: user may read process 12345", "Synthetic record embargo is inactive",
               "Fixed-destination GET; returned body remains untrusted", "Validate structure and requested resource ID",
               '{"process_id": 12345, "status": "pending"}', "Simulated answer or another bounded tool proposal"]
    states = [(False, i) for i in range(12)] + [(True, i) for i in range(7)]
    repeat = 1 if config.quick else 3
    fig, ax = canvas("01  Complete tool calling lifecycle", "The model proposes. The application authorizes. The tool executes.",
                     "Purple: simulated model   Green: application   Blue: external system   Red: rejection\nTrusted permissions enter at gate 7; external bodies are untrusted. No LLM or remote execution.")

    def update(frame):
        rejected, active = states[frame // repeat]
        ax.clear(); ax.axis("off"); ax.set(xlim=(0, 4), ylim=(-.7, 3))
        positions = [((i % 4 if i // 4 % 2 == 0 else 3-i % 4) + .5, 2.5 - i // 4) for i in range(12)]
        for i, ((x, y), label) in enumerate(zip(positions, labels)):
            color = COLORS["failed" if rejected and i == active == 6 else kinds[i]]
            face = color if i == active else "#EDF0F5"
            ax.add_patch(FancyBboxPatch((x-.45, y-.28), .90, .56, boxstyle="round,pad=.02", facecolor=face, edgecolor=color, linewidth=2))
            ax.text(x, y, label, ha="center", va="center", fontsize=9, color="white" if i == active else COLORS["ink"])
            if i < 11:
                nx, ny = positions[i+1]
                dx = nx-x
                start = (x+np.sign(dx)*.47, y) if dx else (x, y-.30)
                stop = (nx-np.sign(dx)*.47, ny) if dx else (nx, ny+.30)
                ax.annotate("", xy=stop, xytext=start, arrowprops=dict(arrowstyle="->", color="#B6BFCC", lw=1))
        x, y = positions[active]
        ax.plot(x-.3+.6*(frame % repeat + 1)/repeat, y-.36, "o", color=COLORS["failed"] if rejected else COLORS["model"], ms=8)
        text = "REJECTED: alternate trusted context denies access; API attempts = 0" if rejected and active == 6 else details[active]
        ax.text(0, -.45, ("DENIED PATH" if rejected else "AUTHORIZED PATH") + "  |  " + text, fontsize=11)
    save_gif(config, fig, update, len(states)*repeat, "01_tool_calling_lifecycle.gif")


def selection_cases():
    return [
        ("Status of process 12345?", [.80,.06,.03,.06,.05], 0, 0, {"process_id": 12345}),
        ("Find documents about appeal deadlines", [.10,.73,.10,.04,.03], 1, 1, {"query": "appeal deadlines"}),
        ("Calculate deadline from 2026-12-02 plus 5 days", [.03,.06,.82,.04,.05], 2, 2, {"start": "2026-12-02", "days": 5}),
        ("Status of process 12345? (routing error)", [.32,.42,.08,.10,.08], 1, 0, {"query": "process 12345 status"}),
        ("What does tool calling mean?", [.05,.06,.04,.05,.80], 4, 4, {}),
        ("Count fictional cases by status", [.10,.08,.04,.72,.06], 3, 3, {"group_by": "status"})]


def visualize_tool_selection(config):
    cases, repeat = selection_cases(), (2 if config.quick else 8)
    fig, ax = canvas("02  Tool selection and argument generation",
                     "P(tool, args | context, schemas) = P(tool | context, schemas) × P(args | tool, context, schemas)",
                     "Synthetic weights are not real model confidence. This is a conceptual factorization.\nArguments and selections are authored; no provider inference or internal model architecture is asserted.")

    call_caption = fig.text(.06, .165, "", fontsize=10)

    def update(frame):
        request, weights, selected, expected, args = cases[frame // repeat]
        assert np.isclose(sum(weights), 1)
        ax.clear()
        ax.barh(range(5), weights, color=[COLORS["model"] if i == selected else "#CFD5DF" for i in range(5)])
        ax.set(yticks=range(5), yticklabels=[t.replace("_", " ") for t in sim.TOOL_LABELS], xlim=(0, 1), xlabel="Illustrative candidate probability")
        ax.tick_params(axis="y", labelsize=9)
        fig.subplots_adjust(left=.25)
        for i, w in enumerate(weights):
            ax.text(w+.015, i, f"{w:.0%}", va="center")
        ax.set_title(request, loc="left", fontsize=12)
        call = "No call required" if selected == 4 else json.dumps({"name": sim.TOOL_LABELS[selected], "arguments": args})
        phase = frame % repeat >= repeat/2
        call_caption.set_text((("CORRECT" if selected == expected else "WRONG TOOL") + "  |  Extract request fields → " + call)
                              if phase else f"SELECTION  |  Selected {sim.TOOL_LABELS[selected]} from the synthetic distribution")
        call_caption.set_color(COLORS["passed" if selected == expected else "failed"])
    save_gif(config, fig, update, len(cases)*repeat, "02_tool_selection_and_arguments.gif")


def visualize_constrained_decoding(config):
    labels = ["pending", "approved", "rejected", "completed", "unknown", "123", "arbitrary_text"]
    initial = np.array([.30,.20,.15,.10,.12,.08,.05])
    valid = np.arange(7) < 4
    constrained = sim.constrained_distribution(initial, valid)
    fig, ax = canvas("03  Candidate-level constrained generation",
                     "For valid a: P_constrained(a) = P(a) / valid mass. Invalid candidates receive zero probability.",
                     "Simplified candidate-level masking; real constrained decoding usually operates on tokens.\nA valid 'approved' output can still be false when the fictional reference status is 'rejected'.")
    frames = 6 if config.quick else 30

    def update(frame):
        ax.clear()
        progress = frame / (frames - 1)
        if progress < .34:
            values, phase = initial, "Initial synthetic distribution; invalid mass = 25%"
        elif progress < .67:
            values, phase = np.where(valid, initial, 0), "Remove invalid candidates; remaining mass = 75%"
        else:
            values, phase = constrained, "Renormalize valid mass to 100%; semantic errors remain possible"
        ax.bar(labels, values, color=[COLORS["model"] if v else COLORS["failed"] for v in valid])
        ax.set(ylim=(0, .5), ylabel="Candidate probability", title=phase)
        ax.tick_params(axis="x", labelsize=10)
        for i, v in enumerate(values):
            ax.text(i, v+.01, f"{v:.1%}", ha="center")
    save_gif(config, fig, update, frames, "03_constrained_decoding.gif")
    table = sim.validation_comparison()
    fig, ax = canvas("03  Strict versus lax Pydantic validation",
                     "The same positive-integer field is validated with and without strict mode.",
                     "Green: accepted   Red: rejected. Both models forbid extra fields and require a positive ID.\nLax mode converts true to integer 1: acceptance still does not prove correct identity or authorization.")
    ax.axis("off")
    plot = ax.table(cellText=table.values, colLabels=["Input", "Strict", "Lax"], loc="center", cellLoc="center")
    plot.auto_set_font_size(False); plot.set_fontsize(12); plot.scale(1, 2.4)
    for (r, c), cell in plot.get_celld().items():
        if r > 0 and c > 0:
            cell.set_facecolor("#DBEEE7" if "accept" in str(table.iloc[r-1, c]) else "#F7E1E4")
    save_png(config, fig, "03_schema_validation_comparison.png")


def visualize_authorization_space(config):
    table = sim.authorization_table()
    fig = go.Figure(go.Scatter3d(x=table.valid, y=table.authorized, z=table.business, mode="markers",
                    marker=dict(size=11, color=[COLORS["passed"] if ok else COLORS["failed"] for ok in table.execute]),
                    text=[f"Execution {'allowed' if row.execute else 'rejected'}: {row.reason}" for row in table.itertuples()],
                    hovertemplate="V=%{x}, A=%{y}, B=%{z}<br>%{text}<extra></extra>", name="Execution policy"))
    fig.update_layout(title="04 · Authorization decision space: E = V AND A AND B",
                      scene=dict(xaxis=dict(title="Schema valid (V)", tickvals=[0,1]),
                                 yaxis=dict(title="Resource authorized (A)", tickvals=[0,1]),
                                 zaxis=dict(title="Business rules satisfied (B)", tickvals=[0,1])))
    save_html(config, fig, "04_authorization_decision_space.html", "Rotate, zoom and hover over all eight policy combinations.",
              "Only (1,1,1) allows execution. This is a logical decision space, not a learned classification boundary.",
              "<h2>Logical truth table</h2>" + table.to_html(index=False))


def visualize_validation_pipeline(config):
    scenarios = sim.security_scenarios()
    rows = [{"scenario": s["scenario"], "outcome": s.get("error", "success"), "total_requests": s["requests"], **e}
            for s in scenarios for e in s["events"]]
    pd.DataFrame(rows).to_csv(config.path("data", "05_execution_trace_results.csv"), index=False)
    states = [(s, i) for s in scenarios for i in range(len(s["events"]))]
    repeat = 1 if config.quick else 2
    fig, ax = canvas("05  Actual validation and security execution traces",
                     "Frames replay instrumented dispatcher events, including strict validation, permissions and a business embargo.",
                     "Green: passed   Red: failed   Orange: transient retry   Gray: not reached\nHTTPX MockTransport only. Invalid/denied requests assert zero API executions; timeout duration is not measured.")

    def update(frame):
        scenario, upto = states[frame // repeat]
        events = scenario["events"][:upto+1]
        ax.clear(); ax.axis("off"); ax.set(xlim=(0, 8), ylim=(-1, 2))
        status = {e["stage"]: e["status"] for e in events}
        for i, stage in enumerate(sim.STAGES):
            color = COLORS[status.get(stage, "inactive")]
            ax.add_patch(FancyBboxPatch((i+.04,.5), .88,.65, boxstyle="round,pad=.01", facecolor=color, edgecolor="white"))
            ax.text(i+.48,.825, stage, ha="center", va="center", color="white", fontsize=9, rotation=0)
        current = events[-1]
        ax.text(0, 1.65, scenario["scenario"].upper(), fontsize=15, weight="bold")
        ax.text(0, -.05, f"Event {upto+1}/{len(scenario['events'])}   |   External attempts so far: {current['attempts']}", fontsize=13)
        ax.text(0, -.55, f"{current['stage']}: {current['status']}   {current['detail']}", fontsize=12)
    save_gif(config, fig, update, len(states)*repeat, "05_validation_and_security_pipeline.gif")


def visualize_reliability_funnel(config):
    stages, values = ["Selection", "Arguments", "Execution", "Interpretation"], [.98,.95,.99,.97]
    cumulative = sim.reliability_chain(values)
    losses = np.r_[1., cumulative[:-1]] - cumulative
    fig, ax = canvas("06  Conditional reliability accumulates across stages",
                     "P(success) = P(S) × P(A|S) × P(E|S,A) × P(R|S,A,E)",
                     "Illustrative authorized-task probabilities. Chain rule uses conditional rates, not an independence assumption.\nCorrect rejection of unauthorized actions is evaluated separately, not multiplied into this task funnel.")
    repeat = 2 if config.quick else 8

    def update(frame):
        upto = frame // repeat + 1
        ax.clear(); ax.set(xlim=(0, 105), xlabel="Expected surviving tasks per 100 permitted tasks")
        ax.barh(stages[:upto], cumulative[:upto]*100, color=COLORS["passed"])
        for i in range(upto):
            ax.text(2, i, f"Conditional {values[i]:.0%}  |  cumulative {cumulative[i]:.2%}  |  loss {100*losses[i]:.2f}/100", color="white", va="center", fontsize=11)
        ax.invert_yaxis()
    save_gif(config, fig, update, 4*repeat, "06_reliability_funnel.gif")
    scenarios = {"Baseline": values, "Argument bottleneck": [.98,.70,.99,.97],
                 "Execution outage": [.98,.95,.60,.97], "Interpretation bottleneck": [.98,.95,.99,.65]}
    fig = go.Figure([go.Bar(x=stages, y=values, name="Conditional rate", marker_color=COLORS["model"]),
                     go.Bar(x=stages, y=cumulative.tolist(), name="Cumulative rate", marker_color=COLORS["passed"])])
    buttons = [dict(label=name, method="update", args=[{"y": [p, sim.reliability_chain(p).tolist()]},
               {"title.text": f"06 · {name}: final {sim.reliability_chain(p)[-1]:.2%}"}]) for name, p in scenarios.items()]
    fig.update_layout(title=f"06 · Baseline: final {cumulative[-1]:.2%}", yaxis=dict(title="Success probability", range=[0,1.08], tickformat=".0%"),
                      updatemenus=[dict(buttons=buttons, x=0, y=1.17)], barmode="group")
    save_html(config, fig, "06_reliability_dashboard.html", "Choose a predefined conditional-rate scenario from the dropdown.",
              "Cumulative rates multiply conditional probabilities by the chain rule. These are hypothetical rates for authorized tasks; safe rejection has its own denominator.")


def visualize_retry_probability(config):
    results = sim.retry_simulation(config.seed, config.trials)
    results.to_csv(config.path("data", "07_retry_simulation_results.csv"), index=False)
    ns = np.arange(1, 11)
    fig, ax = canvas("07  Retry probability under independent failures",
                     "P(success within n total attempts) = 1 − p^n; the first request counts as an attempt.",
                     "Analytical curves assume constant independent failure probability and stop after success.\nRetries do not repair a persistent outage; this is not an availability benchmark.")
    for p in (.1,.3,.5,.7,.9):
        ax.plot(ns, 1-p**ns, "o-", label=f"p = {p:.0%}")
    ax.set(xlabel="Maximum total attempts (integer)", ylabel="At least one success", ylim=(0,1.04), xticks=ns)
    ax.legend(ncol=3, fontsize=10)
    save_png(config, fig, "07_retry_probability_curves.png")
    ps, attempt_grid = np.meshgrid(np.linspace(0,1,51), ns)
    fig3 = go.Figure(go.Surface(x=ps.tolist(), y=attempt_grid.tolist(), z=(1-ps**attempt_grid).tolist(), colorscale="Viridis",
                               hovertemplate="Failure p=%{x:.2f}<br>Total attempts=%{y:.0f}<br>Success=%{z:.3f}<extra></extra>"))
    fig3.update_layout(title="07 · Independent retry reliability", scene=dict(xaxis_title="Failure probability p",
                       yaxis=dict(title="Total attempts n", tickvals=ns.tolist()), zaxis_title="Success probability"))
    save_html(config, fig3, "07_retry_probability_surface.html", "Rotate the surface and inspect integer attempt budgets.",
              "The surface connects integer-budget slices for readability; only integer attempts are defined. Persistent or correlated failures violate this independent model.")
    fig, ax = canvas("07  Monte Carlo: independent attempts versus persistent outage",
                     f"{config.trials:,} trials per combination; points show empirical success and 95% Wilson intervals.",
                     "p = 70%. In the outage model one draw determines failure for the entire episode.\nIntervals are pointwise; rows share random draws. Script checks error against a six-standard-error tolerance.")
    repeat = 1 if config.quick else 4

    def update(frame):
        n = frame // repeat + 1
        ax.clear()
        for model, color, marker in [("independent", COLORS["passed"], "o"), ("persistent_outage", COLORS["failed"], "s")]:
            selected = results[(results.failure_probability == .7) & (results.model == model) & (results.max_attempts <= n)]
            y = selected.empirical.to_numpy()
            ax.errorbar(selected.max_attempts, y, yerr=np.vstack([y-selected.ci_low, selected.ci_high-y]), fmt=marker+"-", color=color, label=model)
        ax.plot(ns, 1-.7**ns, "--", color=COLORS["passed"], alpha=.6, label="independent analytical")
        ax.axhline(.3, color=COLORS["failed"], linestyle=":", label="persistent outage expectation")
        ax.set(xlim=(.5,10.5), ylim=(0,1.05), xticks=ns, xlabel="Maximum total attempts", ylabel="Success probability")
        ax.legend(fontsize=10)
    save_gif(config, fig, update, 10*repeat, "07_retry_monte_carlo.gif")


def visualize_execution_strategies(config):
    schedule = sim.execution_schedule(config.durations)
    sequential = sum(config.durations)
    frames = 8 if config.quick else 40
    fig, ax = canvas("08  Sequential, parallel and dependency-aware execution",
                     "Independent: T_seq = Σ duration; T_parallel = max(duration). Dependency case: A → B, C independent.",
                     "Idealized simulated time; no scheduling overhead, model latency, resource contention or rate limits.\nThe dependency case uses max(duration A + duration B, duration C), not full parallelism.")

    summary = "\n".join(f"{s}: T={g.total.iloc[0]:g}, speedup={g.speedup.iloc[0]:.2f}×, critical {g.critical_path.iloc[0]}" for s,g in schedule.groupby("strategy", sort=False))
    fig.text(.06, .205, summary, fontsize=9, va="top")

    def update(frame):
        t = sequential * frame / (frames-1)
        ax.clear()
        for i, row in enumerate(schedule.itertuples()):
            color = COLORS["passed"] if row.finish <= t else COLORS["external"] if row.start <= t else COLORS["inactive"]
            ax.barh(i, row.duration, left=row.start, color=color, alpha=.85)
            ax.text(row.start+row.duration/2, i, f"{row.tool}  {row.start:g}→{row.finish:g}", ha="center", va="center", fontsize=9, color="white")
        ax.axvline(t, color=COLORS["retry"], label=f"Simulated clock: {t:.1f}")
        ax.set(yticks=range(9), yticklabels=[f"{r.strategy}: {r.tool}" for r in schedule.itertuples()], xlim=(0,sequential+.3), xlabel="Synthetic time units")
        ax.tick_params(axis="y", labelsize=9); ax.invert_yaxis()
        ax.legend(loc="lower right", fontsize=9)
    save_gif(config, fig, update, frames, "08_sequential_parallel_execution.gif")


def visualize_backoff_and_jitter(config):
    data = sim.retry_traffic(config.seed, config.clients, config.outage, base=config.base_delay, cap=config.max_delay)
    data.to_csv(config.path("data", "09_retry_traffic.csv"), index=False)
    end = max(data.timestamp.max(), config.outage+1)
    fig, ax = canvas("09  Retry synchronization and full jitter",
                     "delay_k = min(cap, base × 2^k); full jitter draws uniformly from [0, delay_k].",
                     f"Same {config.clients} clients at t=0, outage ends at t={config.outage:g}, six-attempt budget, request duration 0.25.\nSimulated time only. Jitter spreads retries; it does not guarantee recovery or reduce every traffic bin.")
    frames = 8 if config.quick else 40

    def update(frame):
        t = end * frame/(frames-1)
        ax.clear()
        for i, policy in enumerate(sim.POLICIES):
            part = data[(data.policy == policy) & (data.timestamp <= t)]
            ax.scatter(part.timestamp, i + part.client/(config.clients*1.5), s=18,
                       c=[COLORS["passed"] if x else COLORS["retry"] for x in part.success])
            complete = part[part.success].client.nunique()
            ax.text(end+.1, i+.3, f"{len(part)} attempts\n{complete}/{config.clients} recovered", fontsize=9, va="center")
        ax.axvline(config.outage, color=COLORS["failed"], ls="--", label="Outage ends")
        ax.axvline(t, color=COLORS["external"], alpha=.5)
        ax.set(yticks=np.arange(4)+.3, yticklabels=sim.POLICIES, xlim=(-.2,end+end*.25), xlabel="Simulated timestamp")
        ax.text(.01,1.02,"Dashed red: outage ends | Green: recovered | Orange: failed attempt",transform=ax.transAxes,fontsize=9)
    save_gif(config, fig, update, frames, "09_backoff_and_jitter.gif")
    fig, ax = canvas("09  Retry traffic per 0.5 simulated time units",
                     "Identical outage and synchronized first requests; schedules stop on recovery or budget exhaustion.",
                     "The initial synchronized burst remains under every policy. Full jitter changes subsequent retry clustering.\nArrival traffic is measured in this simulator; upstream load feedback, queues and service capacity are absent.")
    bins = np.arange(0,end+.51,.5)
    for policy in sim.POLICIES:
        counts,_ = np.histogram(data[data.policy == policy].timestamp, bins=bins)
        ax.step(bins[:-1], counts, where="post", label=policy, linewidth=2)
    ax.axvline(config.outage,color=COLORS["failed"],ls="--")
    ax.set(xlabel="Simulated timestamp", ylabel="Requests per interval")
    ax.legend(ncol=2)
    save_png(config,fig,"09_retry_traffic_comparison.png")


def visualize_idempotency(config):
    records = sim.idempotency_simulation()
    repeat = 2 if config.quick else 10
    fig, ax = canvas("10  A lost response does not undo a committed side effect",
                     "Fictional balance 1000; debit 100; first acknowledgment is lost after commit; the client retries.",
                     "Green: server deduplicates a stable key   Red: the debit executes twice without a key\nIn-memory mock only. Production requires durability, atomic coordination, payload consistency and expiration rules.")

    def update(frame):
        step = frame // repeat + 1
        ax.clear()
        for i, enabled in enumerate((False, True)):
            row = records[(records.idempotent == enabled) & (records.attempt == step)].iloc[0]
            ax.barh(i,row.balance,color=COLORS["passed" if enabled else "failed"])
            ax.text(20,i,f"balance {row.balance} | executions {row.executions} | attempt {step}",color="white",va="center",fontsize=12)
            ax.text(0,i+.52,f"{row.response}; {'deduplicated' if row.deduplicated else 'debit committed'}",fontsize=11)
        ax.set(yticks=[0,1],yticklabels=["Without key","Stable key"],xlim=(0,1050),ylim=(-.6,1.8),xlabel="Fictional account units (not money)")
    save_gif(config,fig,update,2*repeat,"10_idempotency_and_side_effects.gif")


def visualize_tool_evaluation(config):
    cases,metrics,matrix,summary = sim.tool_evaluation(config.seed, 30 if config.quick else 100)
    cases.to_csv(config.path("data","11_synthetic_evaluation_results.csv"),index=False)
    config.path("data","11_metric_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    short = ["status","documents","deadline","statistics","no tool"]
    fig,ax = canvas("11  Synthetic tool routing confusion matrix",
                    f"{len(cases)} authored/sampled synthetic requests; accuracy {summary['accuracy']:.1%}. Rows: expected, columns: predicted.",
                    f"Unnecessary calls: {summary['unnecessary_call_rate']:.1%} of {summary['no_tool_denominator']} expected no-tool cases.\nMissed required calls: {summary['missed_required_call_rate']:.1%} of {summary['required_tool_denominator']} tool-required cases. No LLM evaluation.")
    image=ax.imshow(matrix,cmap="Purples")
    fig.colorbar(image,ax=ax,label="Synthetic cases")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=short,yticklabels=short,xlabel="Predicted tool",ylabel="Expected tool")
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>matrix.max()/2 else COLORS["ink"])
    save_png(config,fig,"11_tool_selection_confusion_matrix.png")
    fig,ax=canvas("11  Per-tool precision, recall and F1",
                  "Metrics use scikit-learn with every tool and the no-tool class explicitly included.",
                  "Precision = correct predictions / predictions of that class; recall = correct / expected in class.\nF1 is their harmonic mean; zero denominators map to zero. Synthetic routing does not demonstrate prompt improvement.")
    for offset,column in enumerate(("precision","recall","f1")):
        ax.bar(np.arange(5)+(offset-1)*.24,metrics[column],width=.24,label=column)
    ax.set(xticks=range(5),xticklabels=short,ylim=(0,1.05),ylabel="Score")
    ax.legend(ncol=3)
    save_png(config,fig,"11_tool_selection_metrics.png")


def visualize_production_tradeoffs(config):
    frame=sim.production_tradeoffs(config.seed,config.trials,config.failure_probability,
        config.attempt_duration,config.base_delay,config.max_delay,config.cost_per_attempt,config.deadline)
    frame.to_csv(config.path("data","12_retry_policy_comparison.csv"),index=False,na_rep="undefined")
    valid=frame[frame.successes>0]
    fig=go.Figure()
    for efficient,label,symbol in [(False,"Dominated configuration","circle"),(True,"Pareto-efficient","diamond")]:
        part=valid[valid.pareto==efficient]
        text=[f"{r.policy}; budget {r.max_attempts}<br>p={r.failure_probability}; duration={r.attempt_duration}; deadline={r.deadline}"
              f"<br>mean attempts={r.mean_attempts:.3f}; mean latency={r.mean_latency:.3f}"
              f"<br>mean cost={r.mean_cost:.5f}; base={r.base_delay}; cap={r.max_delay}" for r in part.itertuples()]
        fig.add_trace(go.Scatter3d(x=part.p95_latency.tolist(),y=part.cost_per_success.tolist(),z=part.completion_rate.tolist(),
            mode="markers",name=label,text=text,marker=dict(size=9 if efficient else 6,symbol=symbol,color=part.max_attempts.tolist(),
            colorscale="Viridis",cmin=1,cmax=5,showscale=efficient,
            colorbar=dict(title="Max attempts",x=1.03,y=.45,len=.65,tickvals=[1,2,3,5])),
            hovertemplate="%{text}<br>P95=%{x:.3f}<br>Cost/success=%{y:.5f}<br>Completion=%{z:.2%}<extra>%{fullData.name}</extra>"))
    fig.update_layout(title="12 · Reliability, latency and cost: controlled synthetic policies",
        legend=dict(x=0,y=1.02,yanchor="bottom",orientation="h"),
        scene=dict(xaxis_title="P95 latency (simulated)",yaxis_title="Cost / successful task",
                   zaxis=dict(title="Completion rate",tickformat=".0%")))
    save_html(config,fig,"12_reliability_latency_cost_tradeoff.html",
        f"Paired outcome draws across 16 configurations, {config.trials:,} trials each; p={config.failure_probability}, deadline={config.deadline}.",
        "Diamonds are not dominated on completion, P95 latency and cost per success. Latency includes failed requests; cost per success charges all attempts, including failures. Zero-success configurations have undefined cost/success, are omitted from the scatter and listed below. Independent failures have no load feedback, so immediate retry can dominate delayed policies here. This is not a production recommendation.",
        "<h2>All configurations (undefined means zero completed tasks)</h2>"+frame.to_html(index=False,na_rep="undefined",float_format=lambda x:f"{x:.5f}"))


GENERATORS={"lifecycle":visualize_tool_lifecycle,"selection":visualize_tool_selection,
    "constraints":visualize_constrained_decoding,"authorization":visualize_authorization_space,
    "security":visualize_validation_pipeline,"reliability":visualize_reliability_funnel,
    "retries":visualize_retry_probability,"execution":visualize_execution_strategies,
    "backoff":visualize_backoff_and_jitter,"idempotency":visualize_idempotency,
    "evaluation":visualize_tool_evaluation,"tradeoffs":visualize_production_tradeoffs}


def validate_artifacts(paths):
    """Decode images and check standalone HTML; browser rendering is a separate check."""
    records=[]
    for path in paths:
        info={"path":str(path),"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        if path.suffix in (".gif",".png"):
            with Image.open(path) as image:
                info.update(width=image.width,height=image.height,frames=getattr(image,"n_frames",1))
                if path.suffix==".gif" and image.n_frames<2:
                    raise ValueError(f"GIF has fewer than two frames: {path}")
                for i in range(getattr(image,"n_frames",1)):
                    image.seek(i); image.load()
                if max(ImageStat.Stat(image.convert("RGB")).stddev)<2:
                    raise ValueError(f"empty image: {path}")
        elif path.suffix==".html":
            text=path.read_text(encoding="utf-8")
            if "Plotly.newPlot" not in text or '<script src=' in text:
                raise ValueError(f"HTML is not a standalone Plotly export: {path}")
        records.append(info)
    return records


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--all",action="store_true")
    mode.add_argument("--only",choices=list(GENERATORS))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--trials",type=int,default=10000)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent/"outputs")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--show",action="store_true",help="Open the local generated index in the browser")
    parser.add_argument("--durations",nargs=3,type=float,default=(2.,3.,4.))
    parser.add_argument("--failure-probability",type=float,default=.5)
    parser.add_argument("--attempt-duration",type=float,default=.4)
    parser.add_argument("--base-delay",type=float,default=.5)
    parser.add_argument("--max-delay",type=float,default=4.)
    parser.add_argument("--cost-per-attempt",type=float,default=.01)
    parser.add_argument("--deadline",type=float,default=3.)
    parser.add_argument("--clients",type=int,default=24)
    parser.add_argument("--outage",type=float,default=5.)
    args=parser.parse_args(argv)
    if args.seed<0 or args.trials<100 or args.clients<1 or args.outage<0:
        parser.error("seed/outage must be nonnegative, trials >= 100 and clients >= 1")
    try:
        sim.probability(args.failure_probability)
        sim.execution_schedule(args.durations)
        if not (0 <= args.base_delay <= args.max_delay and args.deadline>=0 and args.attempt_duration>0 and args.cost_per_attempt>=0):
            raise ValueError("invalid cost, time or backoff bounds")
        if not np.isfinite([args.base_delay,args.max_delay,args.deadline,args.attempt_duration,args.cost_per_attempt,args.outage]).all():
            raise ValueError("parameters must be finite")
    except ValueError as error:
        parser.error(str(error))
    config=Config(output_dir=args.output_dir.resolve(),seed=args.seed,trials=min(args.trials,2000) if args.quick else args.trials,
        quick=args.quick,show=args.show,durations=tuple(args.durations),failure_probability=args.failure_probability,
        attempt_duration=args.attempt_duration,base_delay=args.base_delay,max_delay=args.max_delay,
        cost_per_attempt=args.cost_per_attempt,deadline=args.deadline,clients=min(args.clients,8) if args.quick else args.clients,outage=args.outage)
    selected=[args.only] if args.only else list(GENERATORS)
    before={p: p.stat().st_mtime_ns for folder in ("animations","figures","interactive","data") for p in (config.output_dir/folder).glob("*")}
    for name in selected:
        print(f"Generating {name}...",flush=True)
        GENERATORS[name](config)
    paths=sorted(p for folder in ("animations","figures","interactive","data") for p in (config.output_dir/folder).glob("*") if p.is_file() and before.get(p)!=p.stat().st_mtime_ns)
    manifest=validate_artifacts(paths)
    for record,path in zip(manifest,paths):
        record["path"]=path.relative_to(config.output_dir).as_posix()
    record={"executed_at_utc":datetime.now(timezone.utc).isoformat(),"config":{**asdict(config),"output_dir":str(config.output_dir)},
            "groups":selected,"versions":{p:importlib.metadata.version(p) for p in ("numpy","pandas","matplotlib","Pillow","plotly","scikit-learn","pydantic","httpx")},
            "artifacts":manifest,"interpretation_status":"author review required"}
    config.output_dir.mkdir(parents=True,exist_ok=True)
    (config.output_dir/"run_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    links="".join(f'<li><a href="{html.escape(r["path"])}">{html.escape(r["path"])}</a></li>' for r in manifest)
    (config.output_dir/"index.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 90 local gallery</title><body><h1>Synthetic Tool Calling Lab</h1><p>Seed {config.seed}; trials {config.trials}; author review required.</p><ul>{links}</ul></body></html>',encoding="utf-8")
    print(f"Validated {len(paths)} generated artifacts in {config.output_dir}",flush=True)
    if config.show:
        webbrowser.open((config.output_dir/"index.html").as_uri())
    return record


if __name__=="__main__":
    main()
