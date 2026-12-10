"""Generate the Day 101 visual laboratory locally; all outputs default to ignored runs."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import webbrowser

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

from lab_experiments import RegistryLab, new_directory, train_experiments
from lab_rendering import (AMBER, BLUE, GRAY, GREEN, RED, animate, density_figure,
                           dependency_html, drift_figure, export_html, finish, gantt_figure,
                           lifecycle_draw, monitoring_figure, parallel_figure, pareto_figure,
                           pipeline_draw, pipeline_figure, plotly_style, selection_html,
                           style, tracking_figure)
from lab_statistics import SCENARIOS, drift_study, recovery_study
from lab_workflows import (STRATEGIES, automation_events, default_tasks, deployment,
                           lifecycle_events, promotion, schedule)

EXPERIMENTS = ("lifecycle", "tracking", "selection", "pipeline", "registry", "deployment",
               "drift", "monitoring", "quality-gates", "cicd", "dependencies")


def save_png(figure, path, dpi):
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def snapshots_draw(factory):
    """Render each computed scientific snapshot into a stable animation canvas."""
    def draw(fig, index):
        snapshot = factory(index)
        memory = BytesIO()
        snapshot.savefig(memory, format="png", dpi=90)
        plt.close(snapshot)
        memory.seek(0)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.imshow(np.asarray(Image.open(memory)))
        ax.axis("off")
    return draw


def card_draw(states, title):
    def draw(fig, index):
        state = states[index]
        ax = fig.add_subplot()
        ax.axis("off")
        ax.text(0.03, 0.94, state["event"], fontsize=15, weight="bold", transform=ax.transAxes)
        if "rows" in state:
            table = pd.DataFrame(state["rows"])
            table = table[[c for c in ("version", "status", "aliases", "serving", "auc") if c in table]]
            cell = ax.table(cellText=table.astype(str).values, colLabels=table.columns,
                            cellLoc="center", bbox=Bbox.from_bounds(0.03, 0.28, 0.94, 0.5))
            cell.auto_set_font_size(False)
            cell.set_fontsize(11)
        elif "checks" in state:
            for j, (key, passed) in enumerate(state["checks"].items()):
                ax.text(0.06, 0.75 - j * 0.11, ("PASS  " if passed else "FAIL  ") + key,
                        color=GREEN if passed else RED, fontsize=15, transform=ax.transAxes)
        else:
            for j, text in enumerate(state["steps"]):
                ax.text(0.06, 0.78 - j * 0.09, "→ " + text, fontsize=12, color=BLUE, transform=ax.transAxes)
        ax.text(0.03, 0.08, state.get("note", "Eligibility and approval do not deploy a service."), fontsize=11, wrap=True, transform=ax.transAxes)
        finish(fig, title, "Computed state transitions; infrastructure and approval actions are educational simulations")
    return draw


def registry_demo(report):
    lab = RegistryLab(report)
    eligible = sorted([r for r in report["rows"] if r["validation_auc"] >= 0.8], key=lambda r: r["validation_auc"])
    states = []
    for i in range(4):
        version = lab.register(eligible[min(i, len(eligible)-1)])
        states.append({"event": f"Register v{version}", "rows": lab.snapshot()})
    lab.review("1")
    lab.alias("1", "champion")
    lab.deploy("1")
    states.append({"event": "Approve and load v1 locally", "rows": lab.snapshot()})
    lab.review("2")
    lab.alias("2", "champion")
    states.append({"event": "Champion points to v2; serving is STILL v1", "rows": lab.snapshot()})
    lab.deploy("2")
    states.append({"event": "Explicit local load makes v2 active", "rows": lab.snapshot()})
    lab.alias("3")
    lab.review("4", False)
    states.append({"event": "v3 challenger; v4 rejected; serving unchanged", "rows": lab.snapshot()})
    lab.deploy("1")
    states.append({"event": "Rollback: explicitly reload v1; alias still v2", "rows": lab.snapshot()})
    return lab, states


def deployment_draw(cases):
    def draw(fig, index):
        case_index, progress = divmod(index, 4)
        name, result = cases[case_index]
        rows = result["rows"].iloc[:max(1, (progress + 1) * len(result["rows"]) // 4)]
        ax = fig.add_subplot()
        groups = rows.serving.value_counts()
        ax.barh(["Incumbent response", "Candidate response", "Mirrored candidate"],
                [groups.get("incumbent", 0), groups.get("candidate", 0), rows.mirrored.sum()], color=[BLUE, AMBER, GRAY])
        ax.set(xlim=(0, len(result["rows"])), xlabel="Simulated requests processed")
        ax.text(0.03, 0.9, f"{len(rows)} arrivals → router → model → response", transform=ax.transAxes, fontsize=13)
        ax.text(0.03, 0.8, f"User-facing error fraction: {rows.user_error.mean():.3f} · simulated p95: {rows.simulated_latency_ms.quantile(.95):.1f} ms", transform=ax.transAxes)
        ax.text(0.03, 0.7, f"Safety rollback active: {bool(rows.rollback_already_active.iloc[-1])}", transform=ax.transAxes)
        finish(fig, name, "Synthetic routing/errors/latencies · shadow predictions never control a user response")
    return draw


def drift_comparison(studies):
    style()
    table = pd.DataFrame([{**s["rows"].iloc[-1].to_dict(), "scenario": s["config"]["scenario"]} for s in studies])
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, metric in zip(axes.flat, ("max_mean_shift", "psi", "ks", "js_divergence", "wasserstein", "f1")):
        ax.barh(np.arange(6), table[metric], color=BLUE)
        ax.set(yticks=np.arange(6), yticklabels=[name.replace("covariate shift", "cov. shift") for name in table.scenario], xlabel=metric)
        ax.tick_params(labelsize=8)
    return finish(fig, "Different statistics answer different questions", "Final-window metrics · x1 for harmless shift, x0 otherwise · JS nats; Wasserstein feature units; axes differ")


def generate(directory=None, experiments=EXPERIMENTS, seed=101, quick=False,
             frames=24, fps=3, dpi=90, tracking_report=None, show=False):
    unknown = set(experiments) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"unknown experiments: {unknown}")
    if not 2 <= frames <= 160 or not 1 <= fps <= 20 or not 50 <= dpi <= 180:
        raise ValueError("invalid animation bounds")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("invalid random seed")
    output = new_directory() if directory is None else Path(directory).resolve()
    if directory is not None:
        output.mkdir(parents=True, exist_ok=False)
    report = json.loads(Path(tracking_report).read_text(encoding="utf-8")) if tracking_report else None
    needs_tracking = bool(set(experiments) & {"tracking", "selection", "registry"})
    if needs_tracking and report is None:
        report = train_experiments(output / "tracking", seed, quick)
    animations = {"frames": frames, "fps": fps, "dpi": dpi}
    evidence = {"seed": seed, "quick": quick, "experiments": list(experiments),
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("*.py")},
                "tracking_report_reused": str(tracking_report) if tracking_report else None,
                "interpretation_status": "author_review_required",
                "hypothesis": "Visual mechanisms distinguish measured model quality from simulated orchestration and release policy.",
                "configuration": animations, "limitation": "Synthetic local study, no deployed service or LLM."}
    if "lifecycle" in experiments:
        states = lifecycle_events(True) + lifecycle_events(False)
        metric_text = f"Tracked context: {report['selected']} · test AUC {report['test_quality']['auc']:.4f}" if report else "Illustrative gate replay; no tracked score loaded"
        animate(output / "mlops_lifecycle.gif", len(states), lifecycle_draw(states, metric_text), **animations)
    if "tracking" in experiments:
        assert report is not None
        save_png(tracking_figure(report), output / "experiment_comparison.png", dpi)
        export_html(parallel_figure(report), output / "hyperparameter_landscape.html")
        pd.DataFrame(report["rows"]).drop(columns="timing_samples_ms").to_csv(output / "experiment_runs.csv", index=False)
    if "selection" in experiments:
        selection_html(report, output / "model_selection_3d.html")
        save_png(pareto_figure(report), output / "pareto_front.png", dpi)
    if "pipeline" in experiments:
        result = schedule(failures={"train_B": 1})
        animate(output / "ml_pipeline_execution.gif", len(result["events"]), pipeline_draw(result), **animations)
        export_html(gantt_figure(result), output / "pipeline_gantt.html")
        save_png(pipeline_figure(result), output / "pipeline_critical_path.png", dpi)
        result["attempts"].to_csv(output / "pipeline_attempts.csv", index=False)
        evidence["pipeline"] = {"makespan": result["makespan"], **result["critical"], "statuses": result["statuses"]}
    if "registry" in experiments:
        registry, states = registry_demo(report)
        animate(output / "model_registry_lifecycle.gif", len(states), card_draw(states, "Registry alias ≠ loaded serving version"), **animations)
        evidence["registry"] = {"name": registry.name, "states": states, "events": registry.events}
    if "deployment" in experiments:
        cases = [(strategy, deployment(strategy, seed=seed, n=300)) for strategy in STRATEGIES]
        animate(output / "deployment_strategies.gif", len(cases) * 4, deployment_draw(cases), **animations)
        canary = [(f"Canary allocation {p:.0%}", deployment("Canary", p, seed=seed, n=300)) for p in (0.05, 0.1, 0.25, 0.5, 1.0)]
        animate(output / "canary_deployment.gif", len(canary) * 4, deployment_draw(canary), **animations)
        frames_by_strategy = []
        for strategy, case in cases:
            frame = case["rows"].copy()
            frame["strategy"] = strategy
            frames_by_strategy.append(frame)
        traffic = pd.concat(frames_by_strategy)
        export_html(plotly_style(px.scatter(traffic, x="request", y="simulated_latency_ms", color="serving",
                                             facet_row="strategy", hover_data=["user_error", "mirrored"]),
                                 "Routing changes who controls the response", "All request errors and latencies are simulated"), output / "deployment_simulator.html")
        traffic.to_csv(output / "deployment_requests.csv", index=False)
    if "drift" in experiments:
        studies = [drift_study(seed, name, n=300 if quick else 600) for name in SCENARIOS]
        for name, study in zip(("data_drift_animation", "concept_drift_animation", "training_serving_skew"),
                               (studies[2], studies[3], studies[5])):
            animate(output / (name + ".gif"), len(study["samples"]), snapshots_draw(lambda i, s=study: drift_figure(s, i)), **animations)
        export_html(density_figure(studies[4]), output / "drift_distribution_3d.html")
        save_png(drift_comparison(studies), output / "drift_metrics_comparison.png", dpi)
        tables = []
        for study in studies:
            frame = study["rows"].copy()
            frame["scenario"] = study["config"]["scenario"]
            tables.append(frame)
        pd.concat(tables).to_csv(output / "drift_windows.csv", index=False)
        evidence["drift"] = [{"config": s["config"], "final": {
            key: None if isinstance(value, float) and not np.isfinite(value) else value
            for key, value in s["rows"].iloc[-1].to_dict().items()}} for s in studies]
    if "monitoring" in experiments:
        recoveries = [recovery_study(seed, outcome, n=300 if quick else 500) for outcome in ("improves", "rejected", "rollback")]
        animate(output / "production_monitoring.gif", len(recoveries[0]["rows"]), snapshots_draw(lambda i: monitoring_figure(recoveries[0], i)), **animations)
        save_png(monitoring_figure(recoveries[2]), output / "monitoring_dashboard.png", dpi)
        table = pd.concat([study["rows"].assign(outcome=study["config"]["outcome"]) for study in recoveries])
        export_html(plotly_style(px.line(table, x="window", y="observed_f1", color="outcome", markers=True,
                                         hover_data=["version", "evidence_window", "simulated_error_rate", "simulated_p95_ms"]),
                                 "Recovery can succeed, fail its gate, or require rollback", "Measured synthetic delayed-label F1; operational values are simulated"), output / "model_recovery_timeline.html")
        table.to_csv(output / "recovery_windows.csv", index=False)
        evidence["recovery"] = [{"config": s["config"], "events": s["events"]} for s in recoveries]
    if "quality-gates" in experiments:
        fixtures = [{"auc": .96, "latency_ms": 180, "cost": .2, "error_rate": .01},
                    {"auc": .8, "latency_ms": 20, "cost": .05, "error_rate": .01},
                    {"auc": .88, "latency_ms": 40, "cost": .15, "error_rate": .01},
                    {"auc": .92, "latency_ms": 60, "cost": .25, "error_rate": .01}]
        states = [{"event": f"Hypothetical candidate {i+1}: AUC={row['auc']}, p95={row['latency_ms']} ms",
                   **promotion(row), "note": "All five mandatory gates must pass; eligibility is not authorization."} for i, row in enumerate(fixtures)]
        animate(output / "quality_gate_simulation.gif", len(states), card_draw(states, "Conjunctive eligibility under an explicit policy"), **animations)
        evidence["quality_gates"] = states
    if "cicd" in experiments:
        triggers = ("Code change", "New data", "Schedule", "Monitoring alert", "Manual approval")
        states = [{"event": trigger, "steps": automation_events(trigger),
                   "note": "Manual approval and continuous deployment are different release policies."} for trigger in triggers]
        animate(output / "continuous_ml_workflow.gif", len(states), card_draw(states, "CI / CD / CT / CM respond to different triggers"), **animations)
        style()
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis("off")
        ax.table(cellText=[["0: manual", "Operator runs jobs", "Operator checks/release"],
                           ["1: pipeline automation", "Data/schedule starts CT", "Gates + controlled release"],
                           ["2: CI/CD automation", "Code validates pipeline", "Versioned delivery; approval policy explicit"]],
                 colLabels=["Google Cloud reference level", "Training trigger", "Release mechanism"], cellLoc="left", bbox=Bbox.from_bounds(0.02, 0.2, .96, .6))
        save_png(finish(fig, "Choose automation for actual coordination needs", "Conceptual reference levels, not universal scores or measured repository maturity"), output / "mlops_maturity_comparison.png", dpi)
    if "dependencies" in experiments:
        dependency_html(output / "ai_system_dependencies.html")
        style()
        fig, axes = plt.subplots(1, 3, figsize=(13, 6))
        groups = [("DevOps", ["Code", "Configuration", "Dependencies", "Infrastructure"]),
                  ("MLOps adds", ["Training data", "Feature transforms", "Model artifact", "Evaluation", "Registry", "Statistical monitoring"]),
                  ("LLMOps adds", ["Foundation model", "Prompt", "Embedding model", "Vector index", "Knowledge snapshot", "Tools / agent policy", "Semantic + safety eval", "Token / cost monitoring"])]
        for ax, (title, names) in zip(axes, groups):
            ax.axis("off")
            ax.set_title(title, fontsize=14, weight="bold")
            for j, name in enumerate(names):
                ax.text(.05, .9 - j * .1, "→ " + name, fontsize=10, color=BLUE)
        save_png(finish(fig, "The operational unit expands beyond a model", "Inspect downstream consequences in ai_system_dependencies.html; conceptual dependencies, calculated traversal"), output / "devops_mlops_llmops_comparison.png", dpi)
    evidence["files"] = [{"name": str(p.relative_to(output)), "bytes": p.stat().st_size}
                         for p in output.iterdir() if p.is_file()]
    (output / "visual_report.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    if show:
        for html in output.glob("*.html"):
            webbrowser.open(html.as_uri())
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--experiment", choices=EXPERIMENTS, action="append", help="Repeat to generate several selected groups")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--tracking-report", type=Path, help="Reuse an existing real tracking.json instead of refitting")
    args = parser.parse_args()
    generate(args.output_dir, EXPERIMENTS if args.all else tuple(args.experiment), args.seed, args.quick,
             min(args.frames, 16) if args.quick else args.frames, args.fps, args.dpi,
             args.tracking_report, args.show)


if __name__ == "__main__":
    main()
