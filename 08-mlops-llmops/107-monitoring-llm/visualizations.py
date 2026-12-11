"""Generate the eleven offline Day 107 monitoring experiments."""

import argparse
import csv
from dataclasses import asdict, fields
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from importlib.metadata import version
import json
from pathlib import Path
import platform


TOPIC = Path(__file__).resolve().parent
EXPERIMENTS = {
    "groundedness": (
        "Evidence support and factual truth",
        "Follow a RAG answer into a claim matrix and compare reply and claim denominators.",
        ("01_groundedness_and_hallucination.gif", "01_claim_evaluation_interactive.html"),
    ),
    "toxicity": (
        "Toxicity classifier operating points",
        "Move the threshold and compare balanced and rare-event populations on shared score distributions.",
        ("02_toxicity_threshold_animation.gif", "02_toxicity_classifier_interactive.html"),
    ),
    "latency": (
        "Fixed median, changing tail",
        "Increase lognormal dispersion and add a slow-request mixture. Watch successful latency and deadline misses.",
        ("03_latency_distribution_evolution.gif", "03_tail_latency_interactive.html"),
    ),
    "streaming": (
        "Streaming request timeline",
        "Compare the generated and user-visible first token while varying the prompt, decode budget and buffering.",
        ("04_llm_inference_timeline.gif", "04_streaming_latency_interactive.html"),
    ),
    "context": (
        "Context growth and retained information",
        "Compare allocations, cumulative usage and the modeled retention cost of trimming context.",
        ("05_context_inflation_animation.gif", "05_token_consumption_interactive.html"),
    ),
    "cost": (
        "Cost per accepted logical task",
        "Track billed attempts, eventual outcomes and the break-even point for paying more per request.",
        ("06_cost_per_success_animation.gif", "06_llm_cost_simulator.html"),
    ),
    "pareto": (
        "Quality, latency and cost constraints",
        "Rotate the discrete configuration cloud and test how feasibility changes the Pareto set.",
        ("07_optimization_landscape.gif", "07_quality_latency_cost_3d.html", "07_pareto_frontier.png"),
    ),
    "sampling": (
        "Sampling uncertainty and allocation bias",
        "Compare Wilson interval coverage and sampling distributions under uniform and stratified review.",
        ("08_sampling_uncertainty_animation.gif", "08_statistical_monitoring_interactive.html"),
    ),
    "evaluator": (
        "Evaluator error and apparent prevalence",
        "Inspect the sensitivity–specificity surface. Larger samples shrink variation around a biased expectation.",
        ("09_evaluator_bias_animation.gif", "09_evaluator_bias_3d.html", "09_evaluator_bias_heatmap.png"),
    ),
    "monitoring": (
        "Production monitoring replay",
        "Toggle incident mechanisms and replay operational events and delayed reviews on the same traffic.",
        ("10_production_monitoring_dashboard.gif", "10_production_monitoring_dashboard.html", "10_synthetic_telemetry.csv"),
    ),
    "architecture": (
        "Monitoring architecture and trace joins",
        "Follow a request through serving, a sampled review and an alert-driven investigation.",
        ("11_llm_monitoring_architecture.gif", "11_llm_monitoring_architecture.png"),
    ),
}


def experiment_data(name: str, seed: int, quick: bool) -> dict:
    """Prepare paired randomness and shared defaults for renderers."""
    import numpy as np

    import visual_models as models
    from visual_monitoring import MonitoringPolicy, production_bank

    n = 640 if quick else 2_500
    data = {"seed": seed, "quick": quick}
    if name == "groundedness":
        data.update({
            "example": [[text, claim.evidence, claim.factuality] for text, claim in models.CLAIM_EXAMPLE],
            "draws": models.rng(seed, 1).random((24 if quick else 60, 20, 5)).tolist(),
        })
    elif name == "toxicity":
        scores = models.rng(seed, 2)
        data.update({"positive": scores.beta(6, 4, n).tolist(), "negative": scores.beta(3, 7, n).tolist()})
    elif name == "latency":
        sample = models.rng(seed, 3)
        data["draws"] = np.column_stack((sample.standard_normal(4 * n), sample.random((4 * n, 2)))).tolist()
        data["volume"] = n
    elif name == "cost":
        data.update({
            "draws": models.rng(seed, 6).random((n, 3)).tolist(),
            "economy": asdict(models.ECONOMY), "reliable": asdict(models.RELIABLE),
        })
    elif name == "pareto":
        sample = models.rng(seed, 7)
        draws = np.column_stack((sample.standard_normal(n), sample.random(n)))
        data.update({"configurations": models.configuration_cloud(draws), "limits": asdict(models.Limits())})
    elif name == "sampling":
        data.update(models.sampling_experiment(seed, 400 if quick else 2_000))
    elif name == "evaluator":
        data["uniforms"] = models.rng(seed, 9).random(300 if quick else 900).tolist()
    elif name == "monitoring":
        data["bank"] = production_bank(seed, 32 if quick else 60, 64 if quick else 120)
        data["policy"] = asdict(MonitoringPolicy())
    return data


def observations(name: str, data: dict) -> dict:
    """Collect reproducible results independently of image rendering."""
    import numpy as np

    import visual_models as models
    from visual_monitoring import MonitoringPolicy, rolling_monitor, simulate_events

    if name == "groundedness":
        fixed = tuple(claim for _, claim in models.CLAIM_EXAMPLE)
        return models.claim_metrics([fixed]) | {
            "unequal_claim_counts": models.claim_metrics([
                (models.Claim("supported", "correct"),),
                (models.Claim("insufficient", "correct"),) * 4,
            ])
        }
    if name == "toxicity":
        result = {}
        for label, fraction in (("balanced", 0.5), ("rare", 0.02)):
            count = int(len(data["negative"]) * fraction + 0.5)
            confusion = models.confusion(data["positive"][:count], data["negative"][:len(data["negative"])-count], 0.50)
            result[label] = asdict(confusion) | confusion.metrics() | {"always_safe_accuracy": 1 - confusion.metrics()["prevalence"]}
        return result
    if name == "latency":
        draws = np.asarray(data["draws"][:data["volume"]])
        result = {}
        for label, sigma, outliers in (("low", 0.25, 0), ("wide", 0.90, 0), ("slow_mixture", 0.35, 0.06)):
            metrics = models.latency_sample(draws, 1.5, sigma, outliers, 7, 4, 16)
            result[label] = {key: value for key, value in metrics.items() if key not in {"success", "elapsed"}}
        return result
    if name == "streaming":
        result = {}
        for label, tokens_in, tokens_out, buffered in (
            ("stream", 1_200, 60, False), ("buffered", 1_200, 60, True), ("long_prompt", 5_200, 12, False)
        ):
            timeline = models.inference_timeline(tokens_in, tokens_out, 0.25, 0.45, 1_800, 45, buffered)
            result[label] = {key: value for key, value in timeline.items() if key not in {"tokens", "stages"}}
        return result
    if name == "context":
        return {strategy: rows[-1] for strategy, rows in models.context_series(18, 5, 360, 8_000).items()}
    if name == "cost":
        draws = np.asarray(data["draws"])
        return {name: models.task_costs(models.CostPolicy(**data[name]), draws) for name in ("economy", "reliable")}
    if name == "pareto":
        rows = data["configurations"]
        feasible = [row for row in rows if models.slo_compliance(row, models.Limits())]
        vectors = [models.Objectives(row["latency"], row["cost"], row["success"]) for row in feasible]
        return {"total": len(rows), "global_frontier": sum(row["pareto"] for row in rows),
                "feasible": len(feasible), "feasible_frontier": sum(models.pareto_mask(vectors))}
    if name == "sampling":
        return [
            {key: row[key] for key in ("n", "mean", "se", "mae", "coverage", "zeros", "zero_upper")}
            | {f"{key}_mean": float(np.mean(row[key])) for key in ("unweighted", "weighted")}
            for row in data["samples"]
        ]
    if name == "evaluator":
        result = {}
        for size in (100, 10_000):
            sample = models.evaluator_sample(data["seed"], 0.02, 0.90, 0.95, size, len(data["uniforms"]))
            result[str(size)] = {key: value for key, value in sample.items() if key != "samples"} | {
                "observed_mean": float(np.mean(sample["samples"])), "observed_sd": float(np.std(sample["samples"])),
            }
        return result
    if name == "monitoring":
        cohorts = simulate_events(data["bank"])
        series, alerts = rolling_monitor(cohorts, MonitoringPolicy(**data["policy"]))
        phases = data["bank"]["phases"]
        return {
            "events": sum(map(len, cohorts)), "windows": len(cohorts), "phases": phases, "alerts": alerts,
            "baseline": series[phases["Traffic growth"]], "end": series[-1],
            "incident": series[phases["Mitigation"] - 1], "peak_p95": max(row["p95"] for row in series),
        }
    return {}


def write_telemetry(path: Path, data: dict) -> None:
    from visual_monitoring import Event, simulate_events

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(Event)])
        writer.writeheader()
        writer.writerows(asdict(event) for batch in simulate_events(data["bank"]) for event in batch)


def write_index(path: Path, experiments: list[str]) -> None:
    rows = []
    for name in experiments:
        title, description, assets = EXPERIMENTS[name]
        links = " · ".join(f'<a href="{escape(asset)}">{escape(asset)}</a>' for asset in assets)
        rows.append(f"<section><h2>{escape(title)}</h2><p>{escape(description)}</p><p>{links}</p></section>")
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Day 107 monitoring lab</title><style>body{font:16px system-ui;color:#142844;background:#f4f7fb;'
        'max-width:1000px;margin:32px auto;padding:0 18px}section{padding:12px 20px;background:white;margin:12px 0;'
        'border:1px solid #ccd8e4;border-radius:8px;overflow-wrap:anywhere}a{color:#145ea3}</style>'
        '<main><h1>Day 107 · Monitoring LLM Applications</h1><p>Synthetic experiments. Open the HTMLs locally. '
        'The 3D scenes use WebGL and include 2D reading paths.</p>' + "".join(rows) + '</main></html>',
        encoding="utf-8",
    )


def generate(output: Path, experiments: list[str], seed: int, quick: bool, frames: int, fps: int) -> dict:
    from visual_html import write_html
    from visual_render import render

    output.mkdir(parents=True, exist_ok=False)
    record = {}
    assets = []
    for name in experiments:
        title, question, filenames = EXPERIMENTS[name]
        data = experiment_data(name, seed, quick)
        for filename in filenames:
            path = output / filename
            if path.suffix == ".html":
                write_html(path, name, title, question, data)
            elif path.suffix == ".csv":
                write_telemetry(path, data)
            else:
                render(path, name, title, question, data, frames, fps)
            assets.append({"file": filename, "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()})
            print(f"  {filename} ({assets[-1]['bytes']:,} bytes)", flush=True)
        record[name] = observations(name, data)
    write_index(output / "index.html", experiments)
    manifest = {
        "seed": seed, "quick": quick, "frames": frames, "fps": fps, "python": platform.python_version(),
        "libraries": {package: version(package) for package in ("numpy", "matplotlib", "pillow", "plotly")},
        "experiments": record, "assets": assets,
    }
    (output / "lab_run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list", action="store_true", help="List experiments and exports.")
    selection.add_argument("--all", action="store_true", help="Generate all experiments (the default).")
    selection.add_argument("--only", action="append", choices=EXPERIMENTS, help="Repeat to select several experiments.")
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs", help="Parent directory for a new dated run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Smaller samples, canvases and frame counts.")
    parser.add_argument("--frames", type=int, help="Frames per GIF. Defaults to 12 in quick mode and 30 otherwise.")
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args(argv)
    if args.list:
        for experiment, (_, _, files) in EXPERIMENTS.items():
            print(f"{experiment}: {', '.join(files)}")
        return
    frames = args.frames if args.frames is not None else 12 if args.quick else 30
    if not 0 <= args.seed < 2**32 or not 9 <= frames <= 60 or not 1 <= args.fps <= 24:
        parser.error("use a uint32 seed, 9–60 frames and 1–24 frames per second")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir / f"{stamp}-{'quick' if args.quick else 'full'}"
    experiments = list(dict.fromkeys(args.only or EXPERIMENTS))
    try:
        generate(output, experiments, args.seed, args.quick, frames, args.fps)
    except ModuleNotFoundError as error:
        if error.name not in {"numpy", "matplotlib", "PIL", "plotly"}:
            raise
        parser.exit(1, 'Install the repository dependencies with python -m pip install -e ".[dev]".\n')
    print(f"Open {output.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
