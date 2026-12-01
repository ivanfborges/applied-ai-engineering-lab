"""Generate the local Day 80 ANN laboratory; every run uses a new ignored directory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter
import webbrowser

from importlib.metadata import version
from threadpoolctl import threadpool_limits

import ann_visuals as visuals
from ann_benchmark import run_benchmark


TOPIC = Path(__file__).resolve().parent
SECTIONS = {"geometry": visuals.geometry, "exact": visuals.exact, "hnsw": visuals.hnsw,
            "ivf": visuals.ivf, "pq": visuals.pq, "scann": visuals.scann,
            "dimension": visuals.dimension, "rag": visuals.rag, "memory": visuals.memory}


def integers(value):
    try:
        result = tuple(int(v) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated positive integers") from exc
    if not result or any(v < 1 for v in result) or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("use distinct positive integers")
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--all", action="store_true")
    result.add_argument("--section", choices=[*SECTIONS, "benchmark"], action="append")
    result.add_argument("--quick", action="store_true", help="Smaller educational samples and shorter benchmark grid")
    result.add_argument("--smoke", action="store_true", help="Only geometry and PQ quick exports, before a full run")
    result.add_argument("--show", action="store_true", help="Open the completed local gallery in the default browser")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--output-dir", type=Path, default=TOPIC / "outputs")
    result.add_argument("--fps", type=int, default=4)
    for name in ("n", "dimension", "queries", "k", "repeats"):
        result.add_argument("--" + name, type=int)
    result.add_argument("--threads", type=int, default=1)
    result.add_argument("--hnsw-m", type=integers)
    result.add_argument("--ef-construction", type=integers)
    result.add_argument("--ef-search", type=integers)
    result.add_argument("--nlist", type=integers)
    result.add_argument("--nprobe", help="Comma-separated integers and/or all")
    result.add_argument("--pq-m", type=integers)
    result.add_argument("--pq-bits", type=integers)
    result.add_argument("--benchmark-record", type=Path, help="Replot a hash-verified prior benchmark directory without rerunning measurements")
    result.add_argument("--gallery-source", type=Path, action="append", default=[], help="Include unchanged artifacts from a prior run; repeated sources override earlier names")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.seed < 0 or args.fps <= 0 or args.threads <= 0:
        raise ValueError("seed must be nonnegative; fps and threads must be positive")
    if args.smoke and (args.all or args.section):
        raise ValueError("--smoke selects its own geometry/PQ sections")
    quick = args.quick or args.smoke
    sections = ["geometry", "pq"] if args.smoke else list(SECTIONS) + ["benchmark"] if args.all or not args.section else list(dict.fromkeys(args.section))
    run_id = datetime.now(timezone.utc).strftime("visual-%Y%m%dT%H%M%S%fZ")
    folder = args.output_dir / run_id
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), seed=args.seed, quick=quick,
                    sections=sections, status="running", outputs=[], review_status="author review required",
                    versions={p: version(p) for p in ("numpy", "matplotlib", "plotly", "scikit-learn", "pandas", "Pillow", "networkx")},
                    python=platform.python_version(), platform=platform.platform(),
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in TOPIC.glob("ann_*.*") if p.suffix in (".py", ".js")})
    manifest["source_sha256"]["visualize_ann.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest_path = folder / "manifest.json"
    visuals.save_json(manifest_path, manifest)
    print(f"Run folder: {folder}", flush=True)
    start = perf_counter()
    try:
        with threadpool_limits(limits=args.threads):
            for section in sections:
                print(f"Generating {section}...", flush=True)
                if section == "benchmark":
                    if args.benchmark_record:
                        import pandas as pd
                        source = args.benchmark_record
                        metadata = json.loads((source / "benchmark_metadata.json").read_text(encoding="utf-8"))
                        csv_path = source / "benchmark_results.csv"
                        if hashlib.sha256(csv_path.read_bytes()).hexdigest() != metadata["csv_sha256"]:
                            raise ValueError("benchmark CSV does not match recorded hash")
                        table = pd.read_csv(csv_path)
                        for name in ("benchmark_results.csv", "benchmark_metadata.json", "benchmark_timings.json"):
                            shutil.copy2(source / name, folder / name)
                        manifest["benchmark_replot_source"] = str(source.resolve())
                        visuals.benchmark_figures(folder, table, metadata)
                        continue
                    defaults = dict(n=4096 if quick else 20_000, dimension=32 if quick else 64,
                                    queries=48 if quick else 200, k=10, repeats=2 if quick else 3)
                    config = {name: getattr(args, name) if getattr(args, name) is not None else value for name, value in defaults.items()}
                    config.update(hnsw_m=args.hnsw_m or ((8,) if quick else (8, 16)),
                                  ef_construction=args.ef_construction or ((40,) if quick else (40, 100)),
                                  ef_search=args.ef_search or (16, 64) if quick else args.ef_search or (16, 64, 128),
                                  nlists=args.nlist or ((16,) if quick else (32, 64)),
                                  nprobes=tuple("all" if v == "all" else int(v) for v in args.nprobe.split(",")) if args.nprobe else ((1, 4, "all") if quick else (1, 4, 16, "all")),
                                  pq_m=args.pq_m or ((4,) if quick else (4, 8)), pq_bits=args.pq_bits or ((4,) if quick else (4, 8)))
                    table, metadata = run_benchmark(folder, seed=args.seed, threads=args.threads, **config)
                    visuals.benchmark_figures(folder, table, metadata)
                else:
                    SECTIONS[section](folder, seed=args.seed, quick=quick, fps=args.fps)
        gallery_sources = ([args.benchmark_record] if args.benchmark_record else []) + args.gallery_source + [folder]
        manifest["gallery_sources"] = [str(p.resolve()) for p in gallery_sources]
        visuals.gallery(folder, gallery_sources)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["elapsed_seconds"] = perf_counter() - start
        manifest["outputs"] = [dict(name=p.name, bytes=p.stat().st_size,
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                               for p in sorted(folder.iterdir()) if p.is_file() and p != manifest_path]
        visuals.save_json(manifest_path, manifest)
    print(f"Complete: {folder / 'index.html'}", flush=True)
    if args.show:
        webbrowser.open((folder / "index.html").resolve().as_uri())
    return folder


if __name__ == "__main__":
    main()
