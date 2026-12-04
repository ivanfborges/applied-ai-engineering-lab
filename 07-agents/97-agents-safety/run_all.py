"""Generate selected Day 97 visuals without APIs, FFmpeg or browser services."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visualization", nargs="+", type=int, choices=range(1, 14), help="IDs 01–13; default: all")
    parser.add_argument("--output-dir", type=Path, help="New run directory; default: outputs/<UTC run ID>")
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--quick", action="store_true", help="120 requests, 5,000 MC trajectories, fewer GIF frames")
    parser.add_argument("--skip-gifs", action="store_true")
    parser.add_argument("--html-only", action="store_true", help="HTML plus structured run/data records; no GIF or PNG")
    args = parser.parse_args(argv)
    try:
        from visualizations import (FIGURES, GIFS, HTMLS, NAMES, animation, build_data,
                                    static_figure, write_data, write_explorer)
    except ImportError as error:
        parser.error(f"Missing dependency: {error}. From the repository root run: "
                     'python -m pip install -e ".[dev]" (or python -m pip install -r requirements.txt).')
    output = (args.output_dir or Path(__file__).resolve().parent / "outputs" /
              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")).resolve()
    if (output / "run_manifest.json").exists():
        parser.error("This directory already contains a completed run. Choose a new output directory.")
    if output == Path(__file__).resolve().parent / "assets" or "assets" in output.parts:
        parser.error("Generate exploratory runs in outputs/, then deliberately select reviewed previews")
    for name in ("gifs", "figures", "interactive", "data"):
        (output / name).mkdir(parents=True, exist_ok=True)
    ids = sorted(set(args.visualization or range(1, 14)))
    print(f"Synthetic visual lab | seed={args.seed} | quick={args.quick} | output={output}", flush=True)
    data = build_data(args.seed, args.quick)
    artifacts = write_data(data, output)
    for number in ids:
        print(f"Generating {number:02d}: {NAMES[number]}", flush=True)
        if number in GIFS and not args.skip_gifs and not args.html_only:
            artifacts.append(animation(number, data, output, args.quick))
        if not args.html_only:
            for name in FIGURES.get(number, ()):
                artifacts.append(static_figure(number, name, data, output))
        for name in HTMLS.get(number, ()):
            artifacts.append(write_explorer(number, name, data, output))
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "matplotlib", "Pillow", "plotly", "networkx", "scikit-learn")}
    manifest = {"seed": args.seed, "quick": args.quick, "visualizations": ids,
                "python": platform.python_version(), "platform": platform.system(), "versions": versions,
                "request_count": data["count"], "mc_trials": data["mc"][0]["trials"],
                "metrics": {name: result["metrics"] for name, result in data["evaluation"].items()},
                "pareto_configurations": [r["configuration"] for r in data["tradeoffs"] if r["pareto"]],
                "correlated_control": data["correlated"],
                "artifacts": [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size,
                               "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts],
                "interpretation_status": "author_review_required"}
    manifest["sources"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                           for name in ("security_simulator.py", "visualizations.py", "lab_interactions.js", "run_all.py")}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    links = "\n".join(f'<li><a href="{p.relative_to(output).as_posix()}">{p.name}</a></li>'
                      for p in artifacts if p.suffix in {".html", ".png", ".gif"})
    (output / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
                                       '<title>Day 97 visual lab gallery</title><h1>Day 97 — Synthetic visual lab</h1>'
                                       '<p>Local, offline artifacts. Interpretation requires author review.</p><ul>'
                                       + links + '</ul></html>', encoding="utf-8")
    print(f"Generated {len(artifacts)} artifacts plus manifest and gallery.", flush=True)
    return manifest


if __name__ == "__main__":
    main()
