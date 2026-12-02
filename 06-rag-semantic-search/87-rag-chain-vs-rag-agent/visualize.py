"""Generate the local Day 87 visual lab; all exports remain in ignored outputs/."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import platform
from time import perf_counter
import webbrowser

import matplotlib
import numpy as np
import pandas as pd
import PIL
import plotly
import sklearn

from lab_evaluation import (CASES, SUPPORT, CONFLICTING_SUPPORT, EVALUATION_POLICY,
                            deterministic_digest, experiment, failure_experiment)
from simulation import Backend, Config, corpus, run
import visual_rendering as render

TOPIC = Path(__file__).resolve().parent


def write_json(target, value):
    target.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def build(output: Path, *, seed=42, quick=False, scenario="all", no_gif=False) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    print("Executing synthetic experiment grid...", flush=True)
    frame, traces = experiment(seed, quick)
    failures, fault_traces = failure_experiment(seed, 12 if quick else 60)
    frame.to_csv(output/"experiment_results.csv", index=False)
    failures.to_csv(output/"controller_failure_results.csv", index=False)
    write_json(output/"execution_traces.json", traces)
    write_json(output/"controller_failure_traces.json", fault_traces)
    write_json(output/"evaluation_dataset.json", {"cases": CASES, "support_annotations": SUPPORT,
                                               "conflicting_annotations": CONFLICTING_SUPPORT,
                                               "policy": EVALUATION_POLICY})
    write_json(output/"synthetic_corpora.json", {f"noise={n},conflicts={c}": [asdict(d) for d in corpus(n, c)]
                                               for n in (False, True) for c in (False, True)})
    print(f"Executed {len(frame)} comparison rows and {len(failures)} faulty-controller runs.", flush=True)
    render.empirical_plots(frame, output)
    render.reliability_plots(failures, output, no_gif=no_gif or quick)
    backend = Backend(corpus())
    cases = {case["id"]: case for case in CASES}
    chosen = [scenario] if scenario != "all" else (["multihop"] if quick else ["greeting", "simple", "multihop"])
    if not no_gif:
        for name in chosen:
            print(f"Rendering execution animation: {name}", flush=True)
            render.side_by_side(cases[name], backend, output/f"rag_execution_{name}.gif")
    hop = run(cases["multihop"]["question"], backend, Config(seed=seed))
    unsuccessful = run(cases["unsupported"]["question"], backend, Config(seed=seed))
    print("Rendering evidence accumulation...", flush=True)
    render.evidence_animation(cases["multihop"], backend, output/"evidence_accumulation.gif",
                              output/"retrieval_evidence_matrix.png", output/"coverage_comparison.html", animate=not no_gif)
    if not quick:
        render.evidence_animation(cases["multi"], Backend(corpus(noise=True)), output/"evidence_noise_duplicates.gif",
                                  output/"evidence_noise_matrix.png", output/"coverage_noise_comparison.html", animate=not no_gif)
    if not no_gif:
        if not quick:
            print("Rendering state, latency and failure trajectories...", flush=True)
            render.state_graph([("successful", hop), ("unsuccessful", unsuccessful)], output/"agent_state_transitions.gif")
            render.latency_gif(traces, output/"latency_execution_timeline.gif")
            failures_to_show = render.failure_traces()
            write_json(output/"failure_mode_traces.json", [{"scenario": name, **result} for name, result in failures_to_show])
            render.failure_animation(failures_to_show, output/"agent_failure_modes.gif")
    projection = render.trajectory_3d(cases["multihop"], backend, hop, output/"retrieval_trajectory_3d.html", seed)
    rows = json.loads(frame.to_json(orient="records"))
    render.model_html("benchmark_dashboard", output, {"rows": rows, "traces": traces, "seed": seed})
    pages = ["latency_budget_simulator", "architecture_pareto_frontier", "architecture_selection_heatmap", "architecture_utility_surface_3d"]
    for name in pages if not quick else pages[:1]:
        render.model_html(name, output, {"rows": rows} if name in {"architecture_pareto_frontier", "architecture_selection_heatmap"} else {})
    artifacts = []
    for path in sorted(output.iterdir()):
        if path.suffix in {".gif", ".png", ".html"}:
            artifacts.append({"file": path.name, "bytes": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed, "quick": quick,
        "scenario": scenario, "no_gif": no_gif, "experiment_rows": len(frame), "failure_runs": len(failures),
        "mechanics_sha256": deterministic_digest(traces), "failure_mechanics_sha256": deterministic_digest(fault_traces),
        "comparison_metrics_sha256": deterministic_digest(rows), "evaluation_policy": EVALUATION_POLICY,
        "source_sha256": {name: hashlib.sha256((TOPIC/name).read_bytes()).hexdigest()
                          for name in ("simulation.py", "lab_evaluation.py", "visualize.py",
                                       "visual_rendering.py", "lab_controls.html", "lab_controls.js")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__, "Pillow": PIL.__version__, "plotly": plotly.__version__},
        "projection": projection, "artifacts": artifacts, "duration_seconds": perf_counter()-started,
        "hypothesis": "Stronger fixed breadth/routing can match adaptive evidence on predictable tasks; reference discovery and bounded recovery may help other tasks.",
        "configuration": "12 authored questions; top_k 1/2/4; call caps 1/2/4; common maximum 4 returned documents; adaptive reliability 1/.85; full mode crosses noise/conflicts off/on.",
        "result_summary": json.loads(frame[(frame.top_k == 1)&(frame.max_calls == 4)&(~frame.noise)&(~frame.conflicts_enabled)&(frame.reliability == 1)]
                                    .groupby("architecture")[["task_success", "fact_coverage", "retrieval_calls", "local_ms"]].mean().to_json(orient="index")),
        "interpretation_candidate": "Assess fixed k=4 under the same four-document cap before attributing any benefit to adaptive orchestration; inspect by category and failure mode.",
        "review_status": "author review required",
        "limitations": "Authored evaluation labels, transparent limited rules, tiny fixed corpus, single local timing per comparison cell, synthetic injected failures; no LLM or production evaluation.",
        "data_provenance": {"execution_gifs": "actual execution_traces / failure_mode_traces",
                            "evidence_plots": "actual trace states scored with independent fact annotations",
                            "trajectory_3d": "document-fitted SVD projection only; retrieval in original TF-IDF space",
                            "latency": "actual counts with explicit 120/600/800 ms assumptions; measured local_ms separate",
                            "reliability": "p^n theory separate from executed seeded controller_failure_results.csv",
                            "pareto_selection": "executed task_success plus modeled cost/latency/risk",
                            "utility_surface": "explicit synthetic mathematical equations, not empirical interpolation"}}
    write_json(output/"manifest.json", manifest)
    cards = []
    for artifact in artifacts:
        name = artifact["file"]
        preview = f'<img src="{escape(name)}" alt="{escape(name)}" loading="lazy">' if name.endswith((".gif", ".png")) else ""
        if name.startswith("rag_execution"):
            description = "Actual fixed/adaptive action traces, evidence and budgets side by side."
        elif "evidence" in name or "coverage" in name or "document_by" in name:
            description = "Independent fact coverage and document observations; wider fixed search remains a comparator."
        elif "latency" in name:
            description = "Declared latency assumptions and decision overhead, separate from actual Python time."
        elif "failure" in name or "reliability" in name or "error_" in name:
            description = "Executed faulty trajectories or the explicitly labeled independent-error mathematical model."
        elif "trajectory" in name:
            description = "Rotatable SVD projection with a trace-step slider; search scores stay in full TF-IDF space."
        elif "pareto" in name or "utility" in name or "selection" in name:
            description = "Adjust modeled trade-offs and hard constraints; empirical quality and theoretical assumptions are labeled."
        else:
            description = "Executed synthetic comparisons segmented by workload, configuration and stopping outcome."
        cards.append(f'<article><a href="{escape(name)}">{escape(name)}</a><p>{description}</p>{preview}</article>')
    index = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Day 87 visual learning lab</title>'
    index += '<style>body{font:16px system-ui;background:#f4f7fb;color:#172033;padding:30px;max-width:1450px;margin:auto}a{color:#2563eb}p{line-height:1.6}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:20px}article{background:white;padding:18px;border-radius:12px;overflow:hidden}img{width:100%;display:block;margin-top:10px}</style>'
    index += f'<h1>Day 87 · RAG orchestration visual lab</h1><p>Private, local synthetic learning lab. {len(frame)} comparison rows and {len(failures)} faulty-controller runs. Seed {seed}. No LLM, APIs, credentials or GPU required.</p>'
    index += '<p><a href="benchmark_dashboard.html">Start with query, top-k, call-budget, reliability, noise and conflict controls →</a></p><p>Execution GIFs use actual traces. Evidence uses independent annotations. Production cost, risk and latency are labeled models; local Python timings are actual single observations. The 3D projection distorts distances. Interpretations require author review.</p>'
    index += '<p>Experiments: <a href="experiment_results.csv">CSV</a> · <a href="execution_traces.json">JSON traces</a> · <a href="evaluation_dataset.json">independent answer keys</a> · <a href="manifest.json">versions, provenance and hashes</a></p><section>' + "".join(cards) + '</section></html>'
    (output/"index.html").write_text(index, encoding="utf-8")
    print(f"Generated {len(artifacts)} visual artifacts. Open {output/'index.html'}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Baseline corpus only, 12 failure replicates and fewer exports.")
    parser.add_argument("--scenario", choices=("all", "greeting", "simple", "multihop"), default="all")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true", help="Open the generated local HTML index.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="New output directory; existing directories are rejected.")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.out or TOPIC/"outputs"/f"visual_{stamp}"
    build(output, seed=args.seed, quick=args.quick, scenario=args.scenario, no_gif=args.no_gif)
    if args.show:
        webbrowser.open((output/"index.html").resolve().as_uri())


if __name__ == "__main__":
    main()
