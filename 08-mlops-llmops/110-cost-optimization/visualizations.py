"""Generate the ten offline GenAI cost optimization visual modules."""

import argparse
from dataclasses import asdict, replace
from html import escape
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visual_animations import (
    agent_animation, architecture_animation, batching_animation, break_even_animation, cache_animation,
    fallback_animation, pareto_animation, policy_animation, routing_animation, token_animation,
)
from visual_charts import (
    batching_charts, cache_charts, cascade_charts, heatmap, pareto_charts, policy_chart,
    routing_charts, sensitivity_charts, token_chart,
)
from visual_engine import Config, Policy, comparisons, make_tasks, metrics, policy_grid, simulate
from visual_operations import SCHEDULERS, agent_trace, schedule, scheduling_workload
from visual_render import Export, page, setup_style

MODULES = {
    "tokens": ("Token budgeting", "How much context can we remove before the task loses evidence?"),
    "caching": ("Caching mechanisms and economics", "What does each cache avoid, and how much reuse pays for overhead?"),
    "routing": ("Dynamic model routing", "How do complexity, risk and router errors change model choice and spend?"),
    "fallback": ("Model fallback", "When is another call worth its cost, and which errors escape validation?"),
    "batching": ("Batching and scheduling", "When do shared setup and available slots offset the cost of waiting?"),
    "agents": ("Agent cost amplification", "Which repeated operations consume the task budget?"),
    "policies": ("Cost per successful task", "Do the lowest per-request and per-success costs select the same policy?"),
    "pareto": ("Cost, quality and latency frontier", "Which policies are efficient, and which satisfy the limits?"),
    "sensitivity": ("Sensitivity analysis", "How do cache, context and validator settings interact?"),
    "architecture": ("End-to-end architecture", "How do routing, cache eligibility, authorization, deadlines and budget shape a request?"),
}


def gallery(export, files, count, seed):
    sections = []
    for key, names in files.items():
        title, question = MODULES[key]
        artifacts = " · ".join(f'<a href="{name}">{escape(name.partition("_")[2])}</a>' for name in names)
        png = next((name for name in names if name.endswith(".png")), None)
        preview = f'<img src="{png}" alt="{escape(title)} scientific plot" loading="lazy">' if png else ""
        sections.append(
            f'<section id="{key}"><h2>{escape(title)}</h2><p>{escape(question)}</p>'
            f'<p class="links">{artifacts}</p>{preview}</section>'
        )
    nav = " · ".join(f'<a href="#{key}">{escape(MODULES[key][0])}</a>' for key in files)
    head = (
        '<header><h1>GenAI cost optimization</h1>'
        f'<p>Day 110 lab · {count:,} synthetic tasks · seed {seed} · fictional USD</p>'
        f'<nav aria-label="Topics">{nav}</nav>'
        '<p><a href="run.json">Run configuration and numerical results</a></p></header>'
    )
    export.write("index.html", page("Day 110 cost optimization lab", head + "".join(sections)))


def generate(export, chosen, count, seed, cfg):
    tasks = make_tasks(count, seed, cfg)
    replay_sample = tasks.first(min(1_500, count))
    files = {}
    report = {"workload": {"type_counts": np.bincount(tasks.kind, minlength=3).tolist(),
                           "offline": int(tasks.offline.sum())}}
    for key in chosen:
        print("Generating", MODULES[key][0], flush=True)
        first = len(export.files)
        if key == "tokens":
            token_animation(export, cfg)
            token_chart(export, cfg)
        elif key == "caching":
            cache_animation(export)
            report[key] = cache_charts(export, cfg)
        elif key == "routing":
            base = simulate(tasks, Policy("Direct premium"), cfg)
            routed = simulate(tasks, Policy("Routed", route=True), cfg)
            routing_animation(export, tasks, base, routed)
            routing_charts(export, replay_sample, cfg)
            report[key] = {"premium": metrics(base), "routed": metrics(routed)}
        elif key == "fallback":
            result = simulate(tasks, Policy("Small-first", initial=0, cascade=True), cfg)
            fallback_animation(export, tasks, result, cfg)
            break_even_animation(export, cfg)
            ratio = cascade_charts(export, cfg)
            report[key] = {
                **metrics(result), "validation_premium_ratio": ratio,
                "first_incorrect_missed": int((result.validated & ~result.first_ok & ~result.rejected).sum()),
                "first_correct_rejected": int((result.validated & result.first_ok & result.rejected).sum()),
                "fallback_incorrect": int((result.fallback & ~result.premium_ok).sum()),
            }
        elif key == "batching":
            workload = scheduling_workload(64, seed)
            arrivals, lengths = workload
            schedules = [schedule(arrivals[:11] / cfg.arrival_rate, lengths[:11], 4, mode, cfg) for mode in SCHEDULERS]
            batching_animation(export, schedules)
            batching_charts(export, workload, cfg)
            report[key] = {label: run.metrics() for label, run in zip(SCHEDULERS, schedules)}
        elif key == "agents":
            scenario = replace(cfg, cap=min(cfg.cap, cfg.agent_cap))
            traces = (agent_trace(scenario, seed, False, iterations=max(8, cfg.iterations), retries=max(5, cfg.retry_limit)),
                      agent_trace(scenario, seed, True))
            agent_animation(export, traces, scenario)
            steps, retries = np.arange(1, 9), np.arange(0, 8)
            grid = np.array([[np.mean([sum(ev.model for ev in agent_trace(cfg, seed + k, False,
                                      iterations=int(i), retries=int(r))) for k in range(32)])
                              for i in steps] for r in retries])
            heatmap(export, "06_retry_amplification_heatmap.png", steps, retries, grid,
                    "Mean model calls across 32 seeded traces", "Maximum reasoning iterations",
                    "Maximum retries per tool step", "Mean model calls")
            report[key] = [
                {"cost": sum(ev.cost for ev in trace), "calls": sum(ev.model for ev in trace),
                 "seconds": sum(ev.seconds for ev in trace), "events": [asdict(ev) for ev in trace]}
                for trace in traces
            ]
        elif key == "policies":
            policies = comparisons(cfg)
            replays = [simulate(tasks, policy, cfg) for policy in policies]
            rows = [{"name": policy.name, **metrics(replay)} for policy, replay in zip(policies, replays)]
            policy_animation(export, policies, replays)
            policy_chart(export, rows, cfg)
            report[key] = rows
        elif key == "pareto":
            rows = policy_grid(tasks, cfg)
            report[key] = pareto_charts(export, rows, cfg)
            report["policy_grid"] = rows
            pareto_animation(export, rows)
        elif key == "sensitivity":
            sensitivity_charts(export, replay_sample, cfg)
        elif key == "architecture":
            policy = Policy("Architecture", route=True, input_budget=cfg.input_budget,
                            cache=True, batch=True, cascade=True, architecture=True)
            scenario = replace(cfg, cap=min(cfg.cap, cfg.architecture_cap))
            result = simulate(tasks, policy, scenario)
            architecture_animation(export, tasks, result, scenario)
            report[key] = {
                **metrics(result), "auth_denials": int(result.auth_blocked.sum()),
                "deadline_suppressed": int(result.deadline_blocked.sum()),
                "cap_violations": int((result.cost > scenario.cap + 1e-12).sum()),
                "effective_cap": scenario.cap,
            }
        if first != len(export.files):
            files[key] = export.files[first:]
    gallery(export, files, count, seed)
    return report, files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="generate all ten topics (also the default)")
    group.add_argument("--topic", choices=MODULES, action="append", help="repeat to select several topics")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--requests", type=int, default=10_000)
    parser.add_argument("--config", type=Path, help="JSON object with configuration overrides")
    parser.add_argument("--print-config", action="store_true", help="print the effective config and exit")
    parser.add_argument("--output-dir", type=Path, help="a new or empty directory")
    parser.add_argument("--quality", choices=("preview", "publication"), default="preview")
    parser.add_argument("--fps", type=int, help="override the animation frame rate")
    parser.add_argument("--duration", type=float, help="override the animation duration in seconds")
    parser.add_argument("--dpi", type=int, help="override GIF DPI and the minimum PNG DPI")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true", help="open the offline gallery after generation")
    args = parser.parse_args(argv)
    config = Config()
    if args.config is not None:
        try:
            config = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"invalid configuration: {exc}")
    if args.print_config:
        print(json.dumps(asdict(config), indent=2))
        return
    if args.seed < 0 or not 1 <= args.requests <= 100_000:
        parser.error("use a nonnegative seed and 1–100000 requests")
    publication = args.quality == "publication"
    fps = args.fps if args.fps is not None else (8 if publication else 4)
    duration = args.duration if args.duration is not None else (10 if publication else 8)
    dpi = args.dpi if args.dpi is not None else (128 if publication else 88)
    if not (1 <= fps <= 12 and 1 <= duration <= 20 and 60 <= dpi <= 160):
        parser.error("use fps 1–12, duration 1–20 seconds and dpi 60–160")
    if args.output_dir is None:
        root = Path(__file__).resolve().parent / "outputs"
        root.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="day110-", dir=root))
    else:
        directory = args.output_dir.resolve()
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            parser.error("--output-dir must name a new or empty directory")
        directory.mkdir(parents=True, exist_ok=True)
    setup_style()
    export = Export(directory, dpi, fps, duration, args.no_gif)
    chosen = tuple(dict.fromkeys(args.topic)) if args.topic else tuple(MODULES)
    report, files = generate(export, chosen, args.requests, args.seed, config)
    export.write("run.json", json.dumps({
        "synthetic": True, "seed": args.seed, "requests": args.requests,
        "python": platform.python_version(), "dependencies": {
            name: version(name) for name in ("numpy", "matplotlib", "Pillow", "plotly")
        },
        "render": {"fps": fps, "duration": duration, "dpi": dpi, "no_gif": args.no_gif},
        "configuration": asdict(config), "files": files, "results": report,
    }, indent=2, allow_nan=False))
    plt.close("all")
    print(f"Generated {len(export.files)} visuals in {directory}")
    if args.show:
        webbrowser.open((directory / "index.html").as_uri())


if __name__ == "__main__":
    main()
