"""Generate the offline, synthetic Day 104 model-serving laboratory."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import tempfile
import webbrowser
from dataclasses import asdict
from html import escape
from pathlib import Path

EXPERIMENTS = {
    "patterns": ("Serving delivery patterns", "Compare four delivery contracts on the same classifier inputs."),
    "saturation": ("Queue growth and backpressure", "Watch load change queue depth, completions and rejections."),
    "queueing": ("Stationary M/M/1", "Compare formulas and repeated FCFS trials across utilization."),
    "surfaces": ("Latency and queue-length surfaces", "Rotate stable-region surfaces and select an operating point."),
    "batching": ("Static, dynamic and continuous batching", "Inspect queueing, batch formation and decode slots."),
    "latency": ("End-to-end latency decomposition", "Change stage durations and the model speedup."),
    "streaming": ("LLM token delivery", "Compare first output and completion on one synthetic generation schedule."),
    "async": ("Asynchronous jobs", "Follow receipts, duplicate deliveries, execution, retry and completion."),
    "autoscaling": ("Cold starts and scaling", "Compare four hypothetical capacity policies on one trace."),
    "container": ("Container rollout and rollback", "Follow readiness, health, version routing and restoration."),
    "cost": ("Cost and latency trade-offs", "Filter capacity options by cost, completions and latency SLO."),
    "architecture": ("Document intelligence and RAG", "Replay concurrent ingestion, queries and index maintenance."),
}
QUICK = ("patterns", "saturation", "queueing", "surfaces", "batching", "streaming", "autoscaling", "architecture")


def bounded(low, high, value_type=float):
    def parse(value):
        number = value_type(value)
        if not math.isfinite(number) or not low <= number <= high:
            raise argparse.ArgumentTypeError(f"expected a value in [{low}, {high}]")
        return number
    return parse


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="generate all twelve experiments")
    selection.add_argument("--experiment", choices=tuple(EXPERIMENTS), help="generate one named experiment")
    parser.add_argument("--quick", action="store_true",
                        help="use shorter replays and trials; alone, generate the eight core experiments")
    parser.add_argument("--seed", type=int, default=42, help="base seed for deterministic synthetic work")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs",
                        help="parent directory for a new isolated run")
    parser.add_argument("--show", action="store_true", help="open the generated index in a local browser")
    parser.add_argument("--traffic", choices=("constant", "poisson", "bursty", "time-varying"))
    for name, low, high, value_type, help_text in (
        ("arrival-rate", 0.1, 75, float, "nominal requests per simulated second"),
        ("service-rate", 0.1, 75, float, "mean service capacity per batch slot and second"),
        ("duration", 3, 75, float, "simulation horizon in seconds for workload sweeps"),
        ("workers", 1, 8, int, "initial worker count or minimum warm count"),
        ("concurrency", 1, 6, int, "parallel compute batch slots per worker"),
        ("queue-capacity", 0, 300, int, "waiting capacity in bounded comparison policies"),
        ("batch-size", 1, 24, int, "maximum dynamic batch size"),
        ("batch-delay", 0, 3, float, "maximum collection time in seconds while a worker is available"),
        ("overhead", 0.001, 3, float, "illustrative batch fixed overhead in seconds"),
        ("per-item", 0.001, 3, float, "illustrative marginal batch compute time in seconds"),
        ("deadline", 0.01, 75, float, "optional request deadline in seconds in admission and scaling experiments"),
        ("startup", 0, 10, float, "instance startup time in seconds"),
        ("model-load", 0, 10, float, "model initialization time in seconds"),
        ("scale-interval", 0.05, 10, float, "hypothetical scale check interval in seconds"),
        ("scale-threshold", 1, 100, int, "queue depth that triggers a scale check action"),
        ("idle-timeout", 0.05, 30, float, "scale-down cooldown after last busy period in seconds"),
        ("max-workers", 1, 8, int, "maximum worker count for capacity sweeps"),
        ("failure", 0, 1, float, "transient failure probability per async attempt"),
        ("permanent-failure", 0, 1, float, "async per-job permanent failure probability"),
        ("retries", 0, 5, int, "maximum retries after the first attempt"),
        ("backoff", 0.01, 10, float, "initial retry delay in seconds before jitter"),
        ("tokens", 1, 50, int, "number of unit synthetic tokens in the delivery scenario"),
        ("prefill", 0, 10, float, "prompt processing time (seconds)"),
        ("first-decode", 0, 5, float, "time from prefill to first token (seconds)"),
        ("token-interval", 0.005, 2, float, "base decode interval in seconds"),
        ("token-variability", 0, 0.98, float, "relative uniform jitter in token intervals"),
        ("active-cost", 0, 10, float, "hypothetical cost per busy slot-second"),
        ("idle-cost", 0, 10, float, "hypothetical cost per idle warm slot-second"),
        ("provisioned-cost", 0, 10, float, "hypothetical cost per provisioned instance-second"),
        ("storage-cost", 0, 10, float, "hypothetical storage cost per completion"),
        ("network-cost", 0, 10, float, "hypothetical network cost per submitted request"),
        ("api-cost", 0, 10, float, "hypothetical external API charge proxy per non-rejected request"),
        ("retry-cost", 0, 10, float, "hypothetical extra cost per retry attempt"),
    ):
        parser.add_argument(f"--{name}", type=bounded(low, high, value_type), help=help_text)
    options = parser.parse_args()
    if options.max_workers is not None and options.workers is not None and options.max_workers < options.workers:
        parser.error("--max-workers must be at least --workers")
    return options


def _index(sections, settings, mode, html_shell):
    cards = []
    for key, files in sections.items():
        title, description = EXPERIMENTS[key]
        items = "".join(
            f'<li><a href="{escape(file)}">{escape(Path(file).stem.replace("_", " "))}</a>'
            f' · {escape(Path(file).suffix[1:].upper())}</li>' for file in files
        )
        cards.append(f'<article class="card"><h2>{escape(title)}</h2><p>{escape(description)}</p><ul>{items}</ul></article>')
    content = (
        '<header><span class="kind">Applied AI Engineering Lab · Day 104</span>'
        '<h1>Model serving patterns</h1>'
        '<p>Compare delivery contracts, capacity policies and latency boundaries with a shared simulated clock.'
        ' Execution is offline. The gallery contains synthetic experiments and analytical reference curves.</p>'
        f'<p>{escape(mode.title())} run · seed {settings.seed} · {len(sections)} experiments · '
        '<a href="metrics/run.json">Run settings and artifact inventory</a></p></header>'
        '<section class="grid" aria-label="Experiments">' + "".join(cards) + "</section>"
    )
    return html_shell("Day 104 · Model serving patterns", content)


def main() -> None:
    args = arguments()
    try:
        from serving_delivery import asynchronous, latency_decomposition, streaming
        from serving_experiments import Settings, batching, queue_surfaces, queueing_theory, saturation, serving_patterns
        from serving_infrastructure import autoscaling, containerized, costs, enterprise_architecture
        from serving_render import Gallery, html_shell
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Install repository dependencies with python -m pip install -e \".[dev]\" ({exc}).") from exc

    renderers = {
        "patterns": serving_patterns, "saturation": saturation, "queueing": queueing_theory,
        "surfaces": queue_surfaces, "batching": batching, "latency": latency_decomposition,
        "streaming": streaming, "async": asynchronous, "autoscaling": autoscaling,
        "container": containerized, "cost": costs, "architecture": enterprise_architecture,
    }
    quick = args.quick or not (args.all or args.experiment)
    if args.all:
        names, mode = list(EXPERIMENTS), "all-quick" if quick else "full"
    elif args.experiment:
        names, mode = [args.experiment], f"{args.experiment}-quick" if quick else args.experiment
    else:
        names, mode = list(QUICK), "quick"
    changes = {key: value for key, value in vars(args).items()
               if key in Settings.__dataclass_fields__ and key not in {"seed", "quick"} and value is not None}
    settings = Settings(args.seed, quick, **changes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix=f"day104-{mode}-s{settings.seed}-", dir=args.output_dir))
    print(f"Run directory: {run_root}", flush=True)
    gallery = Gallery(run_root, quick)
    sections = {}
    for name in names:
        offset = len(gallery.files)
        print(f"Generating {name}...", flush=True)
        observations = renderers[name](gallery, settings)
        gallery.json(f"{name}.json", observations)
        sections[name] = gallery.files[offset:]
    inventory = {
        "mode": mode, "evidence": "synthetic scenarios and analytical formulas",
        "settings": asdict(settings),
        "versions": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name) for name in ("matplotlib", "numpy", "pillow", "plotly")
        }},
        "experiments": sections,
    }
    gallery.json("run.json", inventory)
    index = run_root / "index.html"
    index.write_text(_index(sections, settings, mode, html_shell), encoding="utf-8")
    print(f"Generated {len(gallery.files) + 1} files across {len(names)} experiments.", flush=True)
    print(f"Open locally: {index}", flush=True)
    if args.show:
        webbrowser.open(index.resolve().as_uri())


if __name__ == "__main__":
    main()
