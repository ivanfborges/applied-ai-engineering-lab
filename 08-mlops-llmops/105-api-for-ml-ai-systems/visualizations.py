"""Generate the Day 105 learning module without remote services."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys


CATALOG = {
    "lifecycle": "Trace a prediction through the service and two early exits.",
    "validation": "Compare real HTTP request validation with direct schema coercion.",
    "concurrency": "Measure schedules for four artificial I/O execution modes.",
    "queueing": "Compare stationary M/M/1 theory with finite FCFS simulation.",
    "little-law": "Explore how throughput and response time determine average work in flight.",
    "latency": "Compare averages and percentiles across paired synthetic workloads.",
    "retries": "Compare retry bursts, budgets and completion under a fixed outage.",
    "protocols": "Trace HTTP, gRPC and four RPC message patterns.",
    "failures": "Trace the origin, evidence and client action for six HTTP statuses.",
    "inference": "Explore the admitted feature space and synthetic score threshold.",
    "jobs": "Trace accepted document jobs through a two-worker simulation.",
    "production": "Explore compatibility, idempotency and service readiness.",
    "dashboard": "Adjust demand, capacity and retry policy in an offline service explorer.",
}
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "api-visual-lab"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--all", action="store_true", help="Generate every topic, including the dashboard.")
    select.add_argument("--topic", action="append", choices=CATALOG, help="Generate one topic. May be repeated.")
    select.add_argument("--list", action="store_true", help="List topics without importing plotting libraries.")
    parser.add_argument("--quick", action="store_true", help="Use fewer frames, observations and grid points.")
    parser.add_argument("--show", action="store_true", help="Open PNG and HTML output and GIF playback in a browser.")
    parser.add_argument("--seed", type=int, default=42, help="Nonnegative seed for synthetic experiments (default: 42).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Parent of a fresh, dated run directory.")
    options = parser.parse_args(argv)
    if options.seed < 0:
        parser.error("--seed must be nonnegative.")
    return options


def run(options):
    import matplotlib

    matplotlib.use("Agg")
    from visual_data import (
        FEATURES, RETRY_POLICIES, RetryConfig, contract_cases, execution_trials,
        failure_cases, observe_readiness, observed_inference, simulate_retries, synthetic_latencies,
    )
    from visual_flow import failures, jobs_visual, lifecycle, production_patterns, protocols, simulate_jobs, validation
    from visual_plots import concurrency, inference, latency, little_law_visual, queueing, retries_visual
    from visual_style import Render

    timestamp = datetime.now(timezone.utc)
    directory = options.output_dir / timestamp.strftime("run-%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    render = Render(directory, options.quick)
    topics = list(CATALOG) if options.all else list(dict.fromkeys(options.topic))
    recorded = {}
    print(f"Writing {directory.resolve()}", flush=True)
    for topic in topics:
        print(f"Generating {topic} · {CATALOG[topic]}", flush=True)
        match topic:
            case "lifecycle":
                lifecycle(render)
            case "validation":
                rows = contract_cases()
                validation(render, rows, FEATURES)
                recorded[topic] = rows
            case "concurrency":
                parameters = {"count": 5 if options.quick else 8, "delay": 0.025 if options.quick else 0.04, "limit": 2}
                recorded[topic] = {"configuration": parameters, "results": concurrency(render, execution_trials(**parameters))}
            case "queueing":
                recorded[topic] = queueing(render, options.seed)
            case "little-law":
                little_law_visual(render)
            case "latency":
                count = 500 if options.quick else 3000
                recorded[topic] = {"count_per_workload": count,
                                   "results": latency(render, synthetic_latencies(count, options.seed))}
            case "retries":
                cfg = RetryConfig(clients=24 if options.quick else 48)
                samples = {policy: simulate_retries(policy, cfg, options.seed) for policy in RETRY_POLICIES}
                recorded[topic] = {"configuration": vars(cfg), "results": retries_visual(render, samples, cfg)}
            case "protocols":
                protocols(render)
            case "failures":
                rows = failure_cases()
                failures(render, rows)
                recorded[topic] = rows
            case "inference":
                inference(render)
                recorded[topic] = observed_inference()
            case "jobs":
                jobs = simulate_jobs(options.seed)
                jobs_visual(render, jobs)
                recorded[topic] = [vars(job) for job in jobs]
            case "production":
                rows = observe_readiness()
                production_patterns(render, rows)
                recorded[topic] = rows
            case "dashboard":
                count = 160 if options.quick else 420
                dashboard_seed = options.seed % (2**32)
                template = Path(__file__).with_name("api_dashboard.html").read_text(encoding="utf-8")
                generated = template.replace("/* run seed */ 42", str(dashboard_seed))
                generated = generated.replace("/* run count */ 420", str(count))
                render.path("api_system_dashboard.html").write_text(generated, encoding="utf-8")
                recorded[topic] = {"seed_32_bit": dashboard_seed, "offered_operations": count}

    exports = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())
    versions = {p: version(p) for p in ("numpy", "matplotlib", "Pillow", "plotly", "fastapi", "starlette", "pydantic", "httpx")}
    metadata = {"utc": timestamp.isoformat(), "python": platform.python_version(),
                "platform": platform.system(), "versions": versions, "seed": options.seed, "quick": options.quick,
                "topics": topics, "exports": exports, "observations": recorded}
    (directory / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Generated {len(exports)} exports and run.json in {directory.resolve()}", flush=True)
    if options.show:
        open_gallery(directory, exports)
    return directory


def open_gallery(directory, exports):
    from html import escape
    import webbrowser

    # Keep displays lazy so opening a large all-topics run does not decode every image.
    body = "".join(
        f'<li><a href="{escape(path, quote=True)}">{escape(Path(path).name)}</a></li>'
        for path in exports if Path(path).suffix != ".csv"
    )
    gallery = directory / "gallery.html"
    gallery.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 105 exports</title>'
        '<body><h1>Day 105 exports</h1><ul>' + body + '</ul></body></html>',
        encoding="utf-8",
    )
    if not webbrowser.open(gallery.resolve().as_uri()):
        print(f"Open {gallery.resolve()} in a browser.", flush=True)


def main(argv=None):
    options = arguments(argv)
    if options.list:
        for key, description in CATALOG.items():
            print(f"{key:12} {description}")
        return 0
    try:
        run(options)
    except (ImportError, OSError, ValueError) as exc:
        if isinstance(exc, ImportError):
            print('Install the repository extra with python -m pip install -e ".[mlops]".', file=sys.stderr)
        print(f"Visual generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
