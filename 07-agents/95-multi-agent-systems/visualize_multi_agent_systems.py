"""Generate the bounded offline Day 95 laboratory; never overwrite prior runs."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
import matplotlib
import networkx
import numpy as np
import pandas as pd
import PIL
import plotly

from from_scratch import simulate_agents
import multi_agent_html as web
from multi_agent_math import (TASK_NAMES, TASK_WEIGHTS, WORKER_SUCCESS, critic_probabilities,
                              topology_metrics, wilson_interval)
from multi_agent_simulation import (TradeConfig, critic_simulation, pipeline_simulation, routing_simulation,
                                    schedule, supervisor_story, tradeoffs, workflow_jobs)
import multi_agent_visuals as viz


ROOT = Path(__file__).resolve().parent
GROUPS = ("architecture", "majority", "correlation", "reliability", "critic", "routing", "scheduling", "tradeoffs")


@dataclass(frozen=True)
class Config:
    output: Path
    quick: bool = False
    seed: int = 42
    tasks: int | None = None
    trade: TradeConfig = TradeConfig()

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.tasks is not None and (type(self.tasks) is not int or self.tasks < 100_000):
            raise ValueError("quantitative experiments require at least 100000 tasks")

    @property
    def sample_size(self):
        return self.tasks if self.tasks is not None else (100_000 if self.quick else 200_000)


def still(config, name, draw):
    fig = draw()
    try:
        fig.savefig(config.output / name, dpi=100 if config.quick else 150)
    finally:
        plt.close(fig)


def movie(config, name, draw, frames, fps=3):
    """Draw all pedagogical states; quick mode reduces interpolation, not decisions."""
    fig = draw(0)
    writer = PillowWriter(fps=fps)
    try:
        with writer.saving(fig, str(config.output / name), dpi=65 if config.quick else 90):
            for index in range(frames):
                current = fig if index == 0 else draw(index)
                writer.fig = current
                writer.grab_frame()
                if index != 0:
                    plt.close(current)
    finally:
        plt.close(fig)


def voting_records(config, correlation=False):
    cases = ([(n, p, rho) for n in (3, 9, 21) for p in (0.55, 0.7, 0.8, 0.9) for rho in (0, 0.5, 1)]
             if correlation else [(n, p, 0) for n in (1, 3, 5, 9, 21) for p in (0, 0.2, 0.5, 0.55, 0.7, 0.8, 0.9, 1)])
    rows = []
    for n, p, rho in cases:
        result = simulate_agents(p, n, rho, config.sample_size, config.seed)
        row = asdict(result)
        count = int(round(result.majority * result.n_tasks))
        row["ci_low"], row["ci_high"] = wilson_interval(count, result.n_tasks)
        rows.append(row)
    return pd.DataFrame(rows)


def generate(config: Config, groups=GROUPS):
    if not groups or any(group not in GROUPS for group in groups):
        raise ValueError("select at least one known group")
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("output directory must be new or empty; previous runs are preserved")
    config.output.mkdir(parents=True, exist_ok=True)
    pages = {}
    summary = {}
    frames = 12 if config.quick else 30
    for group in groups:
        print(f"Generating {group}...", flush=True)
        before = {p.name for p in config.output.iterdir()}
        if group == "architecture":
            repair = supervisor_story("recoverable", 1)
            exhausted = supervisor_story("exhausted", 1)
            subdivisions = 2 if config.quick else 4
            for name, story in (("supervisor_worker.gif", repair), ("retry_and_escalation.gif", exhausted)):
                movie(config, name, lambda i, story=story: viz.supervisor_frame(
                    story, i // subdivisions, (i % subdivisions + 1) / subdivisions),
                    len(story) * subdivisions, fps=subdivisions * 1.5)
            still(config, "architecture_comparison.png", lambda: viz.architecture_frame(0.65))
            movie(config, "architecture_comparison.gif", lambda i: viz.architecture_frame(i / (frames - 1)), frames)
            # Every n=3..30 remains visible, including in quick mode.
            movie(config, "communication_topology.gif", lambda i: viz.topology_frame(i + 3), 28, fps=2)
            metrics = pd.DataFrame(topology_metrics(kind, n) for kind in ("star", "tree", "ring", "mesh") for n in range(3, 31))
            metrics.to_csv(config.output / "topology_metrics.csv", index=False)
            still(config, "communication_complexity.png", lambda: viz.complexity_plot(metrics))
            web.topology_page(config.output / "topology_metrics.html", metrics.to_dict("records"))
            stories = {mode: supervisor_story(mode, 3 if mode == "repeated" else 1)
                       for mode in ("success", "recoverable", "repeated", "exhausted")}
            movie(config, "agent_state_machine.gif", lambda i: viz.state_frame(repair, i), len(repair), fps=1.5)
            movie(config, "termination_and_budget.gif", lambda i: viz.termination_frame(stories, i / (frames - 1)), frames, fps=1.5)
            (config.output / "supervisor_traces.json").write_text(json.dumps(
                {mode: [asdict(e) for e in story] for mode, story in stories.items()}, indent=2), encoding="utf-8")
            summary[group] = {mode: {"state": s[-1].state, "reason": s[-1].reason,
                                     "calls": s[-1].calls, "tokens": s[-1].tokens} for mode, s in stories.items()}
        elif group == "majority":
            mc = voting_records(config)
            mc.to_csv(config.output / "majority_monte_carlo.csv", index=False)
            still(config, "majority_voting.png", lambda: viz.majority_plot(mc=mc))
            movie(config, "majority_voting_evolution.gif", lambda i: viz.majority_plot(
                counts=(1, 3, 5, 9, 21)[:min(5, i // 2 + 1)]), 10, fps=1.5)
            sample = np.random.default_rng(config.seed).random((3 if config.quick else 6, 5)) < 0.7
            movie(config, "collective_decision.gif", lambda i: viz.decision_frame(sample, i), sample.shape[0] * 6, fps=2)
            web.majority_page(config.output / "majority_voting_interactive.html", mc.to_dict("records"))
            summary[group] = {"rows": len(mc), "max_abs_mc_error": float(abs(mc.majority - mc.expected_majority).max())}
        elif group == "correlation":
            mc = voting_records(config, True)
            mc.to_csv(config.output / "correlation_monte_carlo.csv", index=False)
            still(config, "correlated_errors.png", lambda: viz.correlation_plot(mc))
            still(config, "collaboration_gain_heatmap.png", viz.gain_heatmap)
            movie(config, "collective_accuracy_surface.gif", lambda i: viz.correlation_surface(
                p=0.8, azimuth=20 + 360 * i / frames), frames, fps=3)
            web.correlation_page(config.output / "collective_accuracy_surface.html")
            summary[group] = {"rows": len(mc), "max_abs_mc_error": float(abs(mc.majority - mc.expected_majority).max()),
                              "fully_shared_max_paired_gain": float(abs(mc[mc.shared_probability == 1].paired_gain).max())}
        elif group == "reliability":
            movie(config, "error_propagation.gif", lambda i: viz.propagation_frame(min(i, 5)), 8, fps=1)
            still(config, "pipeline_reliability.png", viz.reliability_plot)
            still(config, "retry_reliability.png", lambda: viz.reliability_plot(True))
            web.reliability_page(config.output / "pipeline_reliability_surface.html")
            data = pd.DataFrame(pipeline_simulation(p, n, r, config.sample_size, config.seed)
                                for p in (0.8, 0.95) for n in (1, 10, 30) for r in (1, 2, 3))
            data.to_csv(config.output / "pipeline_monte_carlo.csv", index=False)
            summary[group] = {"method": "exact independent stages and retry attempts",
                              "rows": len(data), "max_abs_mc_error": float(abs(data.observed-data.expected).max())}
        elif group == "critic":
            data = critic_simulation(n_tasks=config.sample_size, seed=config.seed)
            cells = np.array([[np.mean(data.correct & data.accepted), np.mean(data.correct & ~data.accepted)],
                              [np.mean(~data.correct & data.accepted), np.mean(~data.correct & ~data.accepted)]])
            # Stratify the teaching sample so all four outcomes are visible.
            examples = [data[(data.correct == correct) & (data.accepted == accepted)].head(2)
                        for correct in (True, False) for accepted in (True, False)]
            animation = pd.concat([*examples, data.head(frames)], ignore_index=True).head(frames)
            movie(config, "generator_critic.gif", lambda i: viz.critic_frame(animation, i), frames, fps=1.5)
            still(config, "critic_confusion_matrix.png", lambda: viz.matrix_plot(cells,
                  "Critic decisions against synthetic correctness | joint proportions", ["Accepted", "Rejected"],
                  ["Correct", "Incorrect"], "Critic decision", "Oracle correctness"))
            still(config, "critic_accuracy_heatmap.png", viz.critic_heatmap)
            still(config, "critic_coverage_heatmap.png", lambda: viz.critic_heatmap(True))
            web.critic_page(config.output / "critic_reliability_surface.html")
            animation.to_csv(config.output / "critic_animation_sample.csv", index=False)
            accepted = int(data.accepted.sum())
            correct_accepted = int((data.accepted & data.correct).sum())
            ci = wilson_interval(correct_accepted, accepted) if accepted else (None, None)
            summary[group] = {"joint_observed": cells.tolist(), "coverage": accepted / len(data),
                              "accepted_accuracy": correct_accepted / accepted if accepted else None,
                              "accepted_accuracy_ci": ci,
                              "exact": {k: v.tolist() if isinstance(v, np.ndarray) else v
                                        for k, v in critic_probabilities(0.7, 0.2, 0.1).items()}}
        elif group == "routing":
            data, result = routing_simulation(n_tasks=config.sample_size, seed=config.seed)
            counts = np.zeros((3, 3))
            np.add.at(counts, (data.task_type, data.initial_worker), 1)
            matrix = counts / counts.sum(axis=1, keepdims=True)
            # Deliberately select both success and failure/reroute cases for teaching.
            sample = pd.concat([data[data.rerouted & data.success].head(1), data[data.human_review].head(1),
                                data[~data.rerouted & data.success].head(1)], ignore_index=True)
            if sample.empty:
                sample = data.head(1)
            sample.to_csv(config.output / "routing_animation_sample.csv", index=False)
            movie(config, "routing_simulation.gif", lambda i: viz.routing_frame(sample, i), len(sample) * 4, fps=1.5)
            still(config, "routing_confusion_matrix.png", lambda: viz.matrix_plot(matrix,
                  "Observed initial routing | row-normalized confusion matrix", TASK_NAMES, TASK_NAMES,
                  "Selected worker", "True task"))
            web.routing_page(config.output / "routing_accuracy.html", {"success": WORKER_SUCCESS,
                 "weights": TASK_WEIGHTS, "observed": result})
            pd.DataFrame(matrix, index=TASK_NAMES, columns=TASK_NAMES).to_csv(config.output / "routing_confusion.csv")
            summary[group] = result
        elif group == "scheduling":
            schedules = {}
            for deps in (0, 1):
                for overhead in (0, 1):
                    for concurrency in range(1, 7):
                        data, stats = schedule(workflow_jobs(bool(deps), bool(overhead)), concurrency)
                        schedules[f"{deps}-{overhead}-{concurrency}"] = {"rows": data.to_dict("records"), "stats": stats}
            selected = schedule(workflow_jobs(), 2)
            movie(config, "execution_timeline.gif", lambda i: viz.gantt_plot(*selected,
                  time=selected[1]["makespan"] * i / (frames - 1)), frames, fps=2)
            results = {"Serial independent": schedule(workflow_jobs(False, False), 1),
                       "Ideal independent": schedule(workflow_jobs(False, False), 3),
                       "Limited + overhead": schedule(workflow_jobs(False, True), 2),
                       "DAG + overhead": selected}
            still(config, "sequential_vs_parallel.png", lambda: viz.scheduling_plot(results))
            web.scheduling_page(config.output / "execution_gantt.html", schedules)
            pd.DataFrame({name: stats for name, (_, stats) in results.items()}).T.to_csv(config.output / "scheduling_metrics.csv")
            selected[0].to_csv(config.output / "scheduled_events.csv", index=False)
            summary[group] = {name: stats for name, (_, stats) in results.items()}
        elif group == "tradeoffs":
            data, assumptions = tradeoffs(config.trade, config.sample_size, config.seed)
            data.to_csv(config.output / "architecture_metrics.csv", index=False)
            still(config, "pareto_frontier.png", lambda: viz.tradeoff_plot(data))
            records = data.astype(object).where(pd.notna(data), None).to_dict("records")
            web.tradeoff_page(config.output / "architecture_tradeoffs.html", records, assumptions)
            summary[group] = {"rows": records, "assumptions": assumptions}
        pages[group] = sorted(p.name for p in config.output.iterdir() if p.name not in before)
    web.index_page(config.output / "index.html", pages)
    files = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(config.output.iterdir()) if p.is_file()}
    versions = {m.__name__: m.__version__ for m in (np, pd, matplotlib, networkx, PIL, plotly)}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "quick": config.quick,
                "seed": config.seed, "tasks_per_quantitative_configuration": config.sample_size,
                "python": platform.python_version(), "versions": versions, "groups": list(groups),
                "results": summary, "files": files,
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(ROOT.glob("*.py"))},
                "interpretation": "author review required; synthetic assumptions, no LLM benchmark"}
    (config.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Generated {len(files) + 1} files in {config.output}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--all", action="store_true", help="generate all eight groups (default)")
    choice.add_argument("--only", choices=GROUPS, help="generate one experiment group")
    parser.add_argument("--quick", action="store_true", help="smaller renders; 100k tasks instead of default full 200k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", type=int, help="override task count; minimum 100000")
    parser.add_argument("--output", type=Path, help="new/empty output directory")
    parser.add_argument("--input-tokens", type=int, default=800)
    parser.add_argument("--output-tokens", type=int, default=200)
    parser.add_argument("--input-price", type=float, default=0.000002, help="invented price per token")
    parser.add_argument("--output-price", type=float, default=0.000006, help="invented price per token")
    parser.add_argument("--tool-cost", type=float, default=0.0005)
    parser.add_argument("--worker-seconds", type=float, default=2)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--voters", type=int, default=5)
    parser.add_argument("--accuracy", type=float, default=0.8, help="synthetic generator correctness")
    parser.add_argument("--shared-probability", type=float, default=0.5)
    parser.add_argument("--routing-error", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--trade-config", type=Path, help="JSON object overriding any TradeConfig assumption")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    values = dict(input_tokens=args.input_tokens, output_tokens=args.output_tokens,
                  input_price=args.input_price, output_price=args.output_price, tool_cost=args.tool_cost,
                  worker_seconds=args.worker_seconds, attempts=args.attempts, concurrency=args.concurrency,
                  voters=args.voters, generator_accuracy=args.accuracy, shared_probability=args.shared_probability,
                  routing_error=args.routing_error, alpha=args.alpha, beta=args.beta)
    try:
        if args.trade_config:
            values.update(json.loads(args.trade_config.read_text(encoding="utf-8")))
        config = Config(args.output or ROOT / "outputs" / f"run_{stamp}", args.quick,
                        args.seed, args.tasks, TradeConfig(**values))
        generate(config, (args.only,) if args.only else GROUPS)
    except (ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
