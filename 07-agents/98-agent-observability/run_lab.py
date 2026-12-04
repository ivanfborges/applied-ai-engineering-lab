"""Generate bounded reproducible lab groups and preserve each dated run."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shutil
import sys

from lab_analysis import (aggregate, configuration_landscape, execution_variants, population,
                          reliability_monte_carlo, retry_monte_carlo, sampling_comparison)
from simulator import AgentConfig, demonstration_traces, scenarios, simulate
from visualizations import (RenderOptions, page, export_cost, export_dashboard, export_graph,
                            export_latency, export_parallel, export_pareto, export_retries,
                            export_sampling, export_semantic, export_tokens, export_trace)

GROUPS = ("trace", "graph", "parallel", "tokens", "latency", "retries", "cost", "pareto", "sampling", "semantic", "dashboard")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    choice = result.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="generate all eleven groups")
    choice.add_argument("--experiment", choices=GROUPS, action="append", help="repeat to select multiple groups")
    choice.add_argument("--refresh-html", type=Path, help="copy a completed run and rebuild HTML from its saved data; never rerender GIFs")
    result.add_argument("--quick", action="store_true", help="bounded smaller samples and 36 animation frames")
    result.add_argument("--seed", type=int, default=98)
    result.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    result.add_argument("--frames", type=int, help="override animation frames (6-240)")
    result.add_argument("--fps", type=int, default=12)
    result.add_argument("--no-gifs", action="store_true", help="export PNG and HTML only")
    result.add_argument("--show", action="store_true", help="open the completed local index in your browser")
    return result


def refresh_html(source: Path, output_parent: Path) -> Path:
    """Preserve the source run and validate its files before refreshing a new copy."""
    import html
    manifest = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("only a completed run can be refreshed")
    for item in manifest["artifacts"]:
        path = source / item["name"]
        if path.parent.resolve() != source.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("source artifact hash or path mismatch")
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    out = output_parent.resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    for item in manifest["artifacts"]:
        original, target = source / item["name"], out / item["name"]
        if original.suffix == ".html" and original.name != "index.html":
            text = original.read_text(encoding="utf-8")
            payload = json.loads(text.split("<script>window.LAB=", 1)[1].split(";</script>", 1)[0])
            title = html.unescape(re.search(r"<title>(.*?)</title>", text).group(1))
            page(target, title, payload["mode"], payload["data"])
        else:
            shutil.copy2(original, target)
    manifest.update(created_utc=stamp, refreshed_from=str(source.resolve()), refresh_scope="HTML only; simulation/PNG/GIF/SDK records preserved")
    manifest["report_source_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                        for name in ("visualizations.py", "lab_interactions.js")}
    manifest["artifacts"] = [{"name": p.name, "bytes": p.stat().st_size,
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in sorted(out.iterdir())]
    (out / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(out, flush=True)
    return out


def run(args: argparse.Namespace) -> Path:
    if args.refresh_html is not None:
        return refresh_html(args.refresh_html, args.output_dir)
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    groups = list(GROUPS) if args.all else list(dict.fromkeys(args.experiment))
    options = RenderOptions(frames=args.frames if args.frames is not None else (36 if args.quick else 120), fps=args.fps,
                            width=960 if args.quick else 1080, height=600 if args.quick else 680,
                            gifs=not args.no_gifs)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    out = args.output_dir.resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    run_record = {"status": "running", "created_utc": stamp, "seed": args.seed,
                  "quick": args.quick, "groups": groups, "render": asdict(options),
                  "python": sys.version, "platform": platform.platform(),
                  "versions": {p: version(p) for p in ("numpy", "pandas", "matplotlib", "Pillow", "plotly", "networkx", "opentelemetry-sdk")},
                  "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(Path(__file__).parent.iterdir()) if p.suffix in {".py", ".js"}},
                  "evidence": "synthetic virtual durations, tokens, quality and costs; SDK durations exported separately"}
    (out / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    traces = demonstration_traces(args.seed)
    (out / "demonstration_traces.json").write_text(json.dumps([t.record() for t in traces], indent=2), encoding="utf-8")
    n = 2000 if args.quick else 10000
    matched = scenarios(max(n, 10000 if "sampling" in groups else n), args.seed + 20)
    configs = {"balanced": AgentConfig(),
               "higher_retry": AgentConfig(name="higher_retry", tool_failure=.35, retries=3),
               "human_assisted": AgentConfig(name="human_assisted", human_escalation=True, tool_failure=.25)}
    populations = {}
    sampling_population = None
    summaries = {}
    needs_population = set(groups) & {"latency", "cost", "sampling", "semantic", "dashboard"}
    if needs_population:
        for name, config in configs.items():
            print(f"Simulating {name}", flush=True)
            count = max(n, 10000) if name == "balanced" and "sampling" in groups else n
            frame = population(config, matched[:count])
            if name == "balanced":
                sampling_population = frame
            populations[name] = frame.iloc[:n].copy()
            frame.to_csv(out / f"tasks_{name}.csv", index=False, lineterminator="\n")
            summaries[name] = aggregate(populations[name])
    try:
        for group in groups:
            print(f"Exporting {group}", flush=True)
            if group == "trace":
                export_trace(out, traces, options)
            elif group == "graph":
                export_graph(out, traces[1], options)
            elif group == "parallel":
                export_parallel(out, execution_variants(), options)
            elif group == "tokens":
                export_tokens(out, options)
            elif group == "latency":
                export_latency(out, populations, options)
            elif group == "retries":
                count = 20000 if args.quick else 100000
                retry, reliability = retry_monte_carlo(args.seed, count), reliability_monte_carlo(args.seed + 1, count)
                retry.to_csv(out / "retry_monte_carlo.csv", index=False, lineterminator="\n")
                reliability.to_csv(out / "reliability_monte_carlo.csv", index=False, lineterminator="\n")
                export_retries(out, retry, reliability, options)
                summaries["monte_carlo"] = {"n_per_cell": count,
                    "retry_max_success_abs_error": float(abs(retry.expected_success - retry.observed_success).max()),
                    "reliability_max_abs_error": float(abs(reliability.expected - reliability.observed).max())}
            elif group == "cost":
                export_cost(out, traces, populations["balanced"], options)
            elif group == "pareto":
                landscape = configuration_landscape(args.seed + 30, 48 if args.quick else 120, 80 if args.quick else 400)
                landscape.to_csv(out / "configuration_landscape.csv", index=False, lineterminator="\n")
                export_pareto(out, landscape, options)
                summaries["pareto"] = {"configurations": len(landscape), "tasks_per_configuration": 80 if args.quick else 400,
                                       "efficient": int(landscape.pareto.sum()), "zero_success": int((~landscape.pareto_eligible).sum())}
            elif group == "sampling":
                comparison, retained = sampling_comparison(sampling_population, args.seed)
                comparison.to_csv(out / "sampling_comparison.csv", index=False, lineterminator="\n")
                export_sampling(out, sampling_population, comparison, retained, options)
                summaries["sampling"] = comparison.to_dict("records")
            elif group == "semantic":
                # Add a deliberately rejected answer and a human-corrected answer.
                extra = simulate(AgentConfig(name="validation_rejected"),
                                 replace(matched[0], forced="validation", required_iterations=1))
                export_semantic(out, populations["balanced"], traces + [extra], options)
            elif group == "dashboard":
                trace_sets = {name: [simulate(config, s) for s in matched[:24]] for name, config in configs.items()}
                export_dashboard(out, populations, trace_sets)
        from otel_demo import run_otel_demo
        (out / "otel_measured_spans.json").write_text(json.dumps(run_otel_demo(), indent=2), encoding="utf-8")
        files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "run.json")
        links = "\n".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in files if p.suffix in {".html", ".png", ".gif"})
        (out / "index.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 98 lab</title><body style="font:18px system-ui;max-width:1000px;margin:40px auto"><h1>Day 98 — Agent Observability</h1><p>Synthetic virtual-time simulations; hypothetical USD; simulated semantic labels. Real local SDK timing is separate. Author interpretation review required.</p><ul>{links}</ul></body></html>', encoding="utf-8")
        files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "run.json")
        run_record.update(status="complete", summaries=summaries,
                          artifacts=[{"name": p.name, "bytes": p.stat().st_size,
                                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files])
    except Exception as exc:
        run_record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (out / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    print(out, flush=True)
    if args.show:
        import webbrowser
        webbrowser.open((out / "index.html").as_uri())
    return out


if __name__ == "__main__":
    run(parser().parse_args())
