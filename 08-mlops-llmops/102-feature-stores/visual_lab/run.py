"""Generate dated, independent Day 102 visual runs."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import traceback


QUESTIONS = {
    "architecture": ("Which path owns history and which publishes online values?", "The simulated training join and snapshot expose different access patterns.", "No deployed services or measured throughput."),
    "point_in_time": ("Which revision was visible at prediction time?", "Joining the globally latest row can expose future state.", "Illustrative entities, fixed schedule and one synthetic history."),
    "arrivals": ("How much past data was actually visible?", "Increasing ingestion lag can widen the event-time-only overcount.", "One evaluation window and shared synthetic delay draws."),
    "skew": ("Which changes break paired feature parity?", "Check row-aligned values and missingness alongside population distributions.", "Designed perturbations and cohorts, with no diagnosis of a real system."),
    "freshness": ("When do age and freshness change after a refresh?", "Publication delay and failures can widen the gap from the half-interval ideal.", "Virtual one-minute reads, a regular source and fixed delay within each run."),
    "surface": ("Where does a given cadence fail a freshness limit?", "An acceptable interval depends on how old the source is before each refresh.", "One simulated day per cell and one shared failure stream. Job counts are a scheduling proxy."),
    "model": ("Can future inputs change offline model scores and valid replay?", "Use temporally valid holdout features before interpreting ranking or decision metrics.", "One synthetic temporal process, one split and a fixed threshold. No business impact estimate."),
    "availability": ("How does TTL affect coverage and the age of returned values?", "Short TTL can raise missing coverage even when the values still served are fresh.", "Small synthetic entity/time grid. Physical eviction is outside the simulation."),
    "reuse": ("Which consumers inherit a changed shared definition?", "Pinning versions allows a staged migration while retaining existing consumers.", "Toy declared lineage, no automatic detection of undocumented consumers."),
    "retrieval": ("What does each read path inspect?", "Precomputation shifts work from reads to publication, and results depend on the cutoff.", "Counts use different work units. No latency measurement or production extrapolation."),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group()
    selected.add_argument("--all", action="store_true", help="Generate all ten experiments (default)")
    selected.add_argument("--experiment", choices=QUESTIONS)
    parser.add_argument("--quick", action="store_true", help="Use a smaller fixture and fewer animation frames")
    parser.add_argument("--quality", choices=("standard", "high"), default="standard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int)
    parser.add_argument("--days", type=int)
    for flag in ("transactions-per-day", "median-amount", "ingestion-hours", "late-probability", "late-hours",
                 "missing-probability", "processing-hours", "snapshot-failure"):
        parser.add_argument(f"--{flag}", type=float)
    for flag in ("snapshot-hours", "materialization-hours", "ttl-hours", "freshness-hours", "frames", "fps", "dpi"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        from .exports import EXPERIMENTS, Gallery, RenderOptions
        from .offline import json_value
        from .simulation import Config, FeatureHistory, generate
    except ModuleNotFoundError as error:
        parser.exit(2, f"Missing visual dependency ({error.name}). From Day 102 run python -m pip install -e ../..\n"
                       "The standard-library study can still run with python example.py.\n")

    base = Config(customers=48, days=42) if args.quick else Config()
    overrides = {key: getattr(args, key) for key in asdict(base) if getattr(args, key) is not None}
    try:
        config = replace(base, **overrides)
        frames, fps, dpi = (12, 6, 75) if args.quick else (20, 8, 90)
        if args.quality == "high":
            frames, fps, dpi = 32, 10, 130
        render = RenderOptions(args.frames if args.frames is not None else frames,
                               args.fps if args.fps is not None else fps, args.dpi if args.dpi is not None else dpi)
        if not (4 <= render.frames <= 90 and 1 <= render.fps <= 24 and 50 <= render.dpi <= 180):
            raise ValueError("Use 4–90 frames, 1–24 fps and 50–180 dpi")
        dataset = generate(config)
    except ValueError as error:
        parser.error(str(error))

    now = datetime.now(timezone.utc)
    path = args.output_root / now.strftime("%Y-%m-%dT%H%M%S%fZ")
    path.mkdir(parents=True)
    print(f"Output directory: {path}", flush=True)
    gallery = Gallery(path, config, dataset, FeatureHistory(dataset.history), render)
    chosen = [args.experiment] if args.experiment else list(EXPERIMENTS)
    experiments = {}
    failures = {}
    for name in chosen:
        hypothesis, interpretation, limitations = QUESTIONS[name]
        try:
            result = EXPERIMENTS[name](gallery)
            experiments[name] = {"question": hypothesis, "result": result,
                                 "interpretation_candidate": interpretation, "limitations": limitations}
            print(f"Generated {name}", flush=True)
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
            print(f"Export failed for {name}: {error}", file=sys.stderr, flush=True)
            traceback.print_exc()

    files = {file.name: {"bytes": file.stat().st_size, "sha256": sha256(file.read_bytes()).hexdigest()}
             for file in sorted(path.iterdir()) if file.is_file()}
    report = {"executed_utc": now.isoformat(), "synthetic": True, "author_review": "pending",
              "config": asdict(config), "render": asdict(render),
              "environment": {"python": platform.python_version(), "platform": platform.platform(), **{
                  name: version(name) for name in ("numpy", "pandas", "scikit-learn", "matplotlib", "plotly", "pillow", "networkx")}},
              "dataset": {"accounts": len(dataset.accounts), "events": len(dataset.events),
                          "observed_events": int(dataset.events["observed"].sum()), "records_all_versions": len(dataset.history),
                          "requests": len(dataset.requests)}, "experiments": experiments, "failures": failures, "files": files}
    (path / "report.json").write_text(json.dumps(json_value(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                      encoding="utf-8")
    print(f"Generated {len(files)} files plus report.json. Failed experiments: {len(failures)}.", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
