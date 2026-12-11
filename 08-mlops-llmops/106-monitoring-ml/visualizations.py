
"""Generate reproducible, offline visual experiments for Day 106."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import webbrowser

TOPIC = Path(__file__).resolve().parent

EXPERIMENTS = {
    "data_drift": ("01_data_drift_evolution.gif",),
    "concept_drift": ("02_concept_drift_evolution.gif",),
    "prediction_drift": ("03_prediction_drift.gif",),
    "irrelevant_drift": ("04_irrelevant_feature_drift.gif",),
    "serving_skew": ("05_training_serving_skew.gif", "05_calibration_vs_discrimination.png"),
    "performance_surface": ("06_drift_performance_surface.html", "06_drift_performance_surface.png"),
    "multivariate_drift": ("07_multivariate_drift.gif", "07_joint_distribution_3d.html"),
    "metric_comparison": ("08_drift_metric_comparison.png", "08_sample_size_vs_significance.gif"),
    "label_shift": ("09_label_drift.gif",),
    "production_dashboard": ("10_production_monitoring_dashboard.gif", "10_production_monitoring_dashboard.html",
                             "10_production_monitoring_summary.png"),
    "temporal_patterns": ("11_temporal_drift_patterns.gif",),
    "playground": ("12_interactive_monitoring_playground.html",),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list", action="store_true", help="List experiments and available exports.")
    actions.add_argument("--all", action="store_true", help="Generate every experiment.")
    actions.add_argument("--experiment", choices=EXPERIMENTS, action="append", help="Repeat to select several.")
    parser.add_argument("--quick", action="store_true", help="Smaller samples, grids and animation canvases.")
    parser.add_argument("--output-dir", type=Path, default=TOPIC/"outputs", help="Directory for new dated runs.")
    parser.add_argument("--sample-size", type=int, help="Evaluation observations per window.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, help="Frames for trajectories. Dashboard uses one per window.")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--windows", type=int, help="Number of production dashboard cohorts.")
    parser.add_argument("--label-delay", type=int, default=5, help="Windows until ground truth is released.")
    parser.add_argument("--format", choices=("all", "gif", "png", "html"), default="all")
    parser.add_argument("--show", action="store_true", help="Open completed exports in the default browser.")
    args = parser.parse_args(argv)
    if args.sample_size is None:
        args.sample_size = 640 if args.quick else 5_000
    if args.frames is None:
        args.frames = 12 if args.quick else 72
    if args.windows is None:
        args.windows = 60 if args.quick else 84
    for key, lower, upper in (
        ("sample_size", 80, 12_000), ("frames", 6, 100), ("windows", 12, 100),
        ("fps", 1, 30), ("seed", 0, 2**32-1), ("label_delay", 0, 100),
    ):
        if not lower <= getattr(args, key) <= upper:
            parser.error(f"--{key.replace('_', '-')} must be between {lower} and {upper}.")
    return args


def paths_for(name, args, output):
    paths = [output / filename for filename in EXPERIMENTS[name]]
    return {path.suffix[1:]: path for path in paths
            if args.format == "all" or path.suffix[1:] == args.format}


def run_experiment(name, lab, args, paths):
    import visual_experiments as experiment
    import visual_html as html
    import visual_render as render

    gif, png, web = (paths.get(ext) for ext in ("gif", "png", "html"))
    if name in {"data_drift", "concept_drift", "prediction_drift", "irrelevant_drift", "serving_skew"}:
        frames = experiment.trajectory(lab, name)
        render.render_trajectory(name, lab, frames, gif, args.fps, png)
        return [dict(frame=i, **result.record()) for i, result in enumerate(frames)]
    if name == "performance_surface":
        means, concepts, metrics = experiment.performance_grid(lab)
        if web:
            html.surface(web, means, concepts, metrics, lab.size)
        if png:
            render.render_surface_preview(png, means, concepts, metrics)
        return [
            {"mean": means[col], "concept": concepts[row],
             **{key: values[row, col] for key, values in metrics.items()}}
            for row in range(len(concepts)) for col in range(len(means))
        ]
    if name == "multivariate_drift":
        reference, frames, aucs = experiment.multivariate_frames(lab)
        if gif:
            render.render_multivariate(lab, reference, frames, aucs, gif, args.fps)
        if web:
            html.joint_density(web, args.quick)
        import numpy as np

        return [dict(frame=i, domain_auc=auc, empirical_correlation=np.corrcoef(frame.window.raw.T)[0, 1],
                     **frame.record()) for i, (frame, auc) in enumerate(zip(frames, aucs, strict=True))]
    if name == "metric_comparison":
        comparison, sizes, d_values, p_values = experiment.metric_experiments(lab)
        if png:
            render.render_metric_comparison(png, comparison)
        if gif:
            render.render_significance(lab, gif, sizes, d_values, p_values, args.fps)
        records = [{"condition": title, **drift.metrics()} for title, drift in comparison]
        records.extend({"condition": "mean shift +0.18", "sample_size": size, "repeat": repetition,
                        "ks": d_values[i, repetition], "ks_p_nominal": p_values[i, repetition]}
                       for i, size in enumerate(sizes) for repetition in range(d_values.shape[1]))
        return records
    if name == "label_shift":
        reference, frames = experiment.label_frames(lab)
        if gif:
            render.render_label_shift(lab, reference, frames, gif, args.fps)
        return [dict(frame=i, **result.record()) for i, result in enumerate(frames)]
    if name == "production_dashboard":
        records, reference_brier = experiment.dashboard(lab, args.windows, args.label_delay)
        if gif or png:
            render.render_dashboard(lab, records, reference_brier, args.fps, gif, png)
        if web:
            html.dashboard_html(web, records, reference_brier, lab.size)
        at_end = experiment.monitor_as_of(records, len(records)-1, reference_brier)
        return [dict(record, brier_at_end=available["brier"], confirmed_at_end=available["confirmed"],
                     reference_brier=reference_brier)
                for record, available in zip(records, at_end, strict=True)]
    if name == "temporal_patterns":
        patterns = experiment.temporal_patterns(lab)
        if gif:
            render.render_temporal(lab, gif, patterns, args.fps)
        return [{"condition": pattern, "frame": i, "parameter": setting, **d.metrics()}
                for pattern, series in patterns.items() for i, (setting, _, d) in enumerate(series)]
    if name == "playground":
        html.playground(web, lab)
        return []
    raise ValueError(f"Unknown experiment {name!r}.")


def write_report(output: Path, records: list[dict], metadata: dict) -> None:
    from math import isfinite
    from numbers import Real

    if records:
        preferred = ("experiment", "condition", "frame", "window")
        all_fields = set().union(*(record.keys() for record in records))
        fields = [key for key in preferred if key in all_fields] + sorted(all_fields.difference(preferred))
        with (output/"scenario_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: None if isinstance(value, Real) and not isfinite(value) else value
                              for key, value in record.items()} for record in records)
    (output/"experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8",
    )


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        for name, files in EXPERIMENTS.items():
            print(f"{name:<22} {', '.join(files)}")
        return 0

    from visual_experiments import build_lab

    selection = tuple(EXPERIMENTS) if args.all else tuple(dict.fromkeys(args.experiment))
    selection = tuple(name for name in selection if paths_for(name, args, args.output_dir))
    if not selection:
        raise SystemExit(f"No selected experiment exports {args.format!r}.")

    lab = build_lab(args.seed, args.sample_size, args.frames, args.quick)
    started_at = datetime.now(timezone.utc)
    output = args.output_dir.resolve() / started_at.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "started_at_utc": started_at.isoformat(), "synthetic": True,
        "seed": args.seed, "sample_size": lab.size, "training_size": max(5_000, lab.size),
        "frames": lab.frames, "fps": args.fps, "quick": args.quick, "format": args.format,
        "dashboard_windows": args.windows, "label_delay": args.label_delay,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "matplotlib", "pillow", "plotly")},
        "frozen_model": {"coefficients": lab.model.coef_[0].tolist(), "intercept": float(lab.model.intercept_[0])},
        "experiments": [],
    }
    records, exports = [], []
    print(f"Synthetic monitoring lab | seed={args.seed} | output: {output}", flush=True)
    for name in selection:
        paths = paths_for(name, args, output)
        print(f"Running {name}...", flush=True)
        result = run_experiment(name, lab, args, paths)
        records.extend({"experiment": name, **row} for row in result)
        manifest = []
        for path in paths.values():
            manifest.append({"file": path.name, "bytes": path.stat().st_size,
                             "sha256": sha256(path.read_bytes()).hexdigest()})
            print(path, flush=True)
            exports.append(path)
        metadata["experiments"].append({"name": name, "metric_rows": len(result), "exports": manifest})

    write_report(output, records, metadata)
    print(output/"experiment_metadata.json")
    if records:
        print(output/"scenario_metrics.csv")
    if args.show:
        for path in exports:
            if not webbrowser.open(path.as_uri(), new=2):
                print(f"Open locally: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
