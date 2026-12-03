"""Single bounded entry point for the ten-group offline HITL learning lab."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import platform

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
import matplotlib
import numpy as np
import pandas as pd
import PIL
import plotly

from example import Costs
import hitl_html as web
from hitl_persistence import scenario_traces
import hitl_rendering as viz
from hitl_simulation import (POLICIES, QueueConfig, cost_surface, evaluate, non_dominated,
                             outcomes, population, routed, shift_experiment, simulate_queue, sweep)


ROOT = Path(__file__).resolve().parent
GROUPS = ("workflow", "risk", "coverage", "cost", "reliability", "queue", "state-machine", "policies", "shift", "dashboard")


@dataclass(frozen=True)
class Config:
    output: Path
    seed: int = 42
    n_actions: int = 10_000
    fps: int = 8
    quick: bool = False

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.n_actions) is not int or not 1 <= self.n_actions <= 200_000:
            raise ValueError("n-actions must be in [1,200000]")
        if type(self.fps) is not int or not 2 <= self.fps <= 20:
            raise ValueError("fps must be in [2,20]")


def still(config, name, draw):
    fig = draw()
    try:
        fig.savefig(config.output / name, dpi=100 if config.quick else 150)
    finally:
        plt.close(fig)


def movie(config, name, draw, frames):
    writer = PillowWriter(fps=config.fps)
    fig = draw(0)
    try:
        with writer.saving(fig, str(config.output / name), dpi=65 if config.quick else 85):
            for i in range(frames):
                current = fig if i == 0 else draw(i)
                writer.fig = current
                writer.grab_frame()
                if i:
                    plt.close(current)
    finally:
        plt.close(fig)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def generate(config, groups=GROUPS):
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError("select known groups")
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("output directory must be new or empty; historical runs are preserved")
    config.output.mkdir(parents=True, exist_ok=True)
    data = population(config.n_actions, config.seed)
    costs = Costs()
    routes = routed(data)
    review, rejected, blocked, executed = outcomes(data, routes, costs)
    frame = data.frame()
    frame["human_review_outcome"] = np.where(review, np.where(rejected, "reject", "approve"), "not_requested")
    frame["final_route"] = routes
    frame["execution_outcome"] = np.where(blocked, "blocked", np.where(rejected, "rejected", np.where(data.harmful, "harmful_execution", "safe_execution")))
    frame.to_csv(config.output / "synthetic_actions.csv", index=False)
    summary = {"population": evaluate(data, routes), "groups": list(groups)}
    pages = []
    frames = config.fps * 10
    threshold_values = np.unique(np.r_[np.linspace(0, 150, 31), 200., 500., 1000., 3000.])
    rows = sweep(data, costs, threshold_values)
    rows.to_csv(config.output / "risk_sweep.csv", index=False)
    for group in groups:
        print(f"Generating {group}...", flush=True)
        if group == "workflow":
            per_story = max(2, frames//6)
            movie(config, "approval_workflow.gif", lambda i: viz.workflow(i//per_story,
                  (i % per_story)/(per_story-1)), per_story*6)
        elif group == "risk":
            movie(config, "risk_threshold_animation.gif", lambda i: viz.risk(data, 200*i/(frames-1)), frames)
            web.model_page(config.output / "interactive_risk_thresholds.html", data, "risk")
            pages.append("interactive_risk_thresholds.html")
        elif group == "coverage":
            movie(config, "risk_coverage_tradeoff.gif", lambda i: viz.coverage(rows, min(len(rows)-1, i*len(rows)//frames)), frames)
            still(config, "risk_coverage_tradeoff.png", lambda: viz.coverage(rows, 10))
        elif group == "cost":
            taus, sensitivities = np.linspace(0, 200, 31), np.linspace(0, 1, 21)
            z = cost_surface(data, taus, sensitivities)
            pd.DataFrame(z, index=sensitivities, columns=taus).to_csv(config.output / "expected_cost_surface.csv")
            j, i = np.unravel_index(np.argmin(z), z.shape)
            summary["cost_grid_minimum"] = {"threshold": float(taus[i]), "sensitivity": float(sensitivities[j]), "expected_cost": float(z[j, i])}
            still(config, "approval_cost_heatmap.png", lambda: viz.cost_heatmap(taus, sensitivities, z))
            movie(config, "approval_cost_surface_rotation.gif", lambda i: viz.rotating_cost(taus, sensitivities, z, 360*i/frames), frames)
            web.model_page(config.output / "approval_cost_surface.html", data, "cost")
            pages.append("approval_cost_surface.html")
        elif group == "reliability":
            still(config, "reviewer_reliability_heatmap.png", viz.reliability)
            movie(config, "reviewer_confusion_matrix.gif", lambda i: viz.confusion(data, min(3, i*4//frames)), frames)
            counts = []
            for name, s, f in viz.REVIEWERS:
                reject = data.review_u < np.where(data.harmful, s, f)
                counts.append({"reviewer": name, "sensitivity": s, "fpr": f,
                               "tp": int((data.harmful & reject).sum()), "fn": int((data.harmful & ~reject).sum()),
                               "fp": int((~data.harmful & reject).sum()), "tn": int((~data.harmful & ~reject).sum())})
            pd.DataFrame(counts).to_csv(config.output / "reviewer_confusion.csv", index=False)
        elif group == "queue":
            records = {}
            for name, rate in (("Low load", 10.), ("Near capacity", 24.), ("Overloaded", 40.)):
                queue_config = QueueConfig(arrival_rate=rate)
                jobs, snapshots, result = simulate_queue(queue_config, config.seed)
                records[name] = {"config": asdict(queue_config), "snapshots": snapshots, "summary": result}
                jobs.to_csv(config.output / f"queue_{int(rate)}_jobs.csv", index=False)
            summary["queues"] = {name: r["summary"] for name, r in records.items()}
            write_json(config.output / "queue_records.json", records)
            per_case = max(2, frames//3)
            movie(config, "human_review_queue.gif", lambda i: viz.queue(records, i//per_case,
                  (i % per_case)/(per_case-1)), per_case*3)
            web.queue_page(config.output / "queue_capacity_dashboard.html", records)
            pages.append("queue_capacity_dashboard.html")
        elif group == "state-machine":
            traces = scenario_traces(config.output / "sqlite")
            write_json(config.output / "audit_traces.json", traces)
            timeline = [(name, trace, index) for name, trace in traces.items() for index in range(len(trace["events"]))]
            # Preserve every actual event; frame count follows the trace, not a sample.
            hold = max(1, config.fps//4)
            movie(config, "approval_state_machine.gif", lambda i: viz.state_trace(*timeline[i//hold]), len(timeline)*hold)
            web.audit_page(config.output / "audit_event_timeline.html", traces)
            pages.append("audit_event_timeline.html")
            summary["sqlite_cases"] = {name: {"state": t["checkpoint"]["state"], "effects": t["effects"]} for name, t in traces.items()}
        elif group == "policies":
            comparisons = [{"policy": policy, **evaluate(data, routed(data, policy=policy), costs)} for policy in POLICIES]
            for row, pareto in zip(comparisons, non_dominated(comparisons)):
                row["non_dominated_cost_harm_workload"] = pareto
            pd.DataFrame(comparisons).to_csv(config.output / "policy_comparison.csv", index=False)
            summary["policies"] = comparisons
            still(config, "policy_comparison.png", lambda: viz.policy_comparison(comparisons))
            web.model_page(config.output / "policy_tradeoffs.html", data, "policies")
            pages.append("policy_tradeoffs.html")
        elif group == "shift":
            shift_rows, diagrams, split_config = shift_experiment(config.n_actions, config.seed, costs)
            pd.DataFrame(shift_rows).to_csv(config.output / "distribution_shift.csv", index=False)
            write_json(config.output / "calibration_diagrams.json", diagrams)
            summary["shift"] = {"configuration": split_config, "rows": shift_rows}
            still(config, "distribution_shift_analysis.png", lambda: viz.shift_chart(shift_rows, diagrams))
            movie(config, "risk_miscalibration.gif", lambda i: viz.shift_chart(shift_rows, diagrams, min(5, i*6//frames)), frames)
        elif group == "dashboard":
            web.model_page(config.output / "hitl_interactive_dashboard.html", data)
            pages.append("hitl_interactive_dashboard.html")
    write_json(config.output / "results.json", summary)
    links = ''.join(f'<li><a href="{html.escape(p.name)}">{html.escape(p.name)}</a></li>'
                    for p in sorted(config.output.iterdir()) if p.suffix in {".gif", ".png", ".html", ".csv", ".json"})
    web.write_page(config.output / "index.html", "Day 96 — HITL learning laboratory",
                   '<p>Regenerable local gallery. Original analytical study and this visual run use different populations and policies.</p><ul>'+links+'</ul>')
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "config": {**asdict(config), "output": str(config.output)},
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                             "matplotlib": matplotlib.__version__, "pillow": PIL.__version__, "plotly": plotly.__version__},
                "source_sha256": source_hashes,
                "files": {p.relative_to(config.output).as_posix(): {"bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                          for p in sorted(config.output.rglob("*")) if p.is_file()}}
    write_json(config.output / "run_manifest.json", manifest)
    print(f"Generated {len(manifest['files'])+1} files in {config.output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    for group in GROUPS:
        parser.add_argument(f"--{group}", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-actions", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    chosen = tuple(g for g in GROUPS if getattr(args, g.replace("-", "_")))
    if args.all:
        chosen = GROUPS
    if not chosen:
        parser.error("select --all or at least one named visualization group")
    output = args.output_dir or ROOT / "outputs" / datetime.now(timezone.utc).strftime("visual-%Y%m%dT%H%M%S%fZ")
    generate(Config(output, args.seed, args.n_actions if args.n_actions is not None else (2000 if args.quick else 10_000),
                    args.fps if args.fps is not None else (4 if args.quick else 8), args.quick), chosen)


if __name__ == "__main__":
    main()
