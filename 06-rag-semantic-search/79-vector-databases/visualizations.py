"""Offline Day 79 visual laboratory. Default: a small metrics demonstration."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from threadpoolctl import threadpool_limits

import visual_render as render
from experiments import benchmark
from visual_html import gallery


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    selection = result.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="All 13 groups, including measured FAISS sweeps")
    selection.add_argument("--only", choices=[*render.GENERATORS, "benchmark"], action="append")
    result.add_argument("--benchmark", action="store_true", help="Include real FAISS measurements")
    result.add_argument("--interactive", action="store_true", help="HTML explorers only; benchmark requires --benchmark or --all")
    result.add_argument("--quick", action="store_true", help="Shorter educational animations; benchmark remains a real multi-axis sweep")
    result.add_argument("--extended", action="store_true", help="Explicit larger benchmark grid; implies --benchmark")
    result.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    result.add_argument("--seed", type=int, default=79)
    result.add_argument("--fps", type=int, default=4)
    result.add_argument("--dataset-size", type=int, default=2048, help="Benchmark corpus size; educational displays cap the visible count")
    result.add_argument("--repetitions", type=int, default=3)
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if not 0 <= args.seed < 2**31 or not 1 <= args.fps <= 20 or not 1 <= args.repetitions <= 20:
        arguments.error("seed must be in [0,2**31); fps and repetitions must be in [1,20]")
    if not 512 <= args.dataset_size <= (100000 if args.extended else 20000):
        arguments.error("dataset-size must be 512..20000 (up to 100000 with --extended)")
    if args.all:
        groups = list(render.GENERATORS) + ["benchmark"]
    elif args.only:
        groups = list(dict.fromkeys(args.only))
    elif args.interactive:
        groups = ["space", "metrics", "hnsw", "ivf", "pq", "dimension", "filter", "hybrid", "storage"]
    elif args.benchmark or args.extended:
        groups = ["benchmark"]
    else:
        groups = ["metrics"]
    if (args.benchmark or args.extended) and "benchmark" not in groups:
        groups.append("benchmark")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output_dir / f"visual-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "groups":groups,
              "seed":args.seed,"fps":args.fps,"quick":args.quick,"interactive_only":args.interactive,
              "dataset_size":args.dataset_size,"repetitions":args.repetitions,"extended":args.extended,
              "hypotheses":["Complete uncompressed IVF coverage recovers exact neighbors.",
                            "Quantization and candidate budgets can change neighbor coverage.",
                            "Index parameters and synthetic geometry affect measured work and recall."],
              "evidence_classes":{"traces":"educational simulations", "storage":"theoretical byte calculations",
                                  "faiss":"actual measured CPU experiments", "hybrid":"real TF-IDF, authored dense coordinates and relevance judgments"},
              "interpretation_status":"author review required","artifacts":[],
              "environment":{"python":platform.python_version(),"platform":platform.platform(),
                             "processor":platform.processor(),"numeric_threads":1,
                             "versions":{p:importlib.metadata.version(p) for p in
                                         ("numpy","scikit-learn","matplotlib","Pillow","plotly")}}}
    record["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(Path(__file__).parent.iterdir()) if p.suffix in (".py",".js")}
    # HTML-only mode bypasses raster work while retaining the data calculations.
    original_gif, original_png = render.gif, render.png
    if args.interactive:
        render.gif = lambda *a, **kw: None
        def close_png(folder, name, figure):
            render.plt.close(figure)
        render.png = close_png
    try:
        with threadpool_limits(limits=1):
            for group in groups:
                print(f"Generating {group}...", flush=True)
                if group == "benchmark":
                    rows, metadata = benchmark(folder, args.seed, args.dataset_size, args.repetitions, args.extended)
                    render.benchmark_plots(folder, rows, metadata)
                    record["benchmark_rows"] = len(rows)
                else:
                    render.GENERATORS[group](folder, args.seed, args.dataset_size, args.fps, args.quick)
    finally:
        render.gif, render.png = original_gif, original_png
    gallery(folder)
    for target in sorted(folder.iterdir()):
        if target.is_file():
            record["artifacts"].append({"name":target.name,"bytes":target.stat().st_size,
                                        "sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
    (folder / "visual_run.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(f"Completed groups: {', '.join(groups)}\nRun directory: {folder}",flush=True)
    return folder


if __name__ == "__main__":
    main()
