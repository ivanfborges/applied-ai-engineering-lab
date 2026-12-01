"""Generate the Day 84 offline visualization laboratory without paid APIs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

# Bound numerical pools before library imports; no global environment changes.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from lab_core import benchmark, metadata, prepare_data, serializable
from lab_render import GROUPS, generate
import pandas as pd


TOPIC = Path(__file__).resolve().parent


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "model"), default="synthetic")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--visualization", choices=list(GROUPS.values()))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--dense", action="store_true", help="Use the pinned locally cached bi-encoder in model mode")
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--lambda", dest="lambda_mult", type=float, default=.5)
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs" / "visual-lab")
    args = parser.parse_args(argv)
    if not 1 <= args.top_k <= args.candidates <= 60 or args.candidates < 3:
        parser.error("require 1 <= top-k <= candidates <= 60 and candidates >= 3")
    if not 0 <= args.lambda_mult <= 1 or not 1 <= args.fps <= 20 or args.budget < 0 or not 1 <= args.repeats <= 30:
        parser.error("lambda must be in [0,1], fps in [1,20], budget >= 0 and repeats in [1,30]")
    if args.dense and args.mode != "model":
        parser.error("--dense requires --mode model")
    return args


def main(argv=None):
    args = arguments(argv)
    groups = list(GROUPS) if args.all else [key for key, value in GROUPS.items() if value == args.visualization]
    errors = []
    try:
        data, backend = prepare_data(args.mode, args.seed, args.device, args.dense)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        if args.mode != "model":
            raise
        errors.append(f"Model mode failed: {type(error).__name__}: {error}")
        print(errors[-1]+"\nContinuing with explicitly labeled SYNTHETIC artifacts; no neural measurements.", file=sys.stderr)
        data, backend = prepare_data("synthetic", args.seed)
    data["benchmark"] = benchmark(data,backend,args.top_k,args.repeats) if 11 in groups else pd.DataFrame(
        columns=["depth","batch","repeat","total_ms","ndcg","reranking_ms"])
    config = {"seed": args.seed, "candidates": args.candidates, "top_k": args.top_k,
              "lambda_mult": args.lambda_mult, "budget": args.budget, "fps": args.fps,
              "repeats": args.repeats, "device": backend.device if backend else "cpu"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"{data['mode']}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    artifacts = generate(data,config,run_dir,groups)
    record = {"created_at_utc":datetime.now(timezone.utc).isoformat(), "requested_mode":args.mode,
              **metadata(data,backend), "config":config, "groups":[GROUPS[group] for group in groups], "errors":errors,
              "attention_kinds":sorted({a["kind"] for a in data["attentions"]}),
              "attention_errors":sorted({a["extraction_error"] for a in data["attentions"] if "extraction_error" in a}),
              "benchmark_warmup_per_configuration":1 if 11 in groups else 0,
              "artifacts":[{"path":str(path.relative_to(run_dir)),"bytes":path.stat().st_size,
                             "sha256":sha256(path.read_bytes()).hexdigest()} for path in artifacts]}
    (run_dir/"run.json").write_text(json.dumps(serializable(record),indent=2,allow_nan=False),encoding="utf-8")
    # Persist actual scores/spans so a result remains inspectable without rerunning a model.
    snapshot={key:value for key,value in data.items() if key not in ("attentions","benchmark","tfidf")}
    (run_dir/"calculated_data.json").write_text(json.dumps(serializable(snapshot),separators=(",",":"),allow_nan=False),encoding="utf-8")
    if not all(path.is_file() and path.stat().st_size for path in artifacts):
        raise RuntimeError("an expected artifact is missing or empty")
    print(f"Generated {len(artifacts)} artifacts across {len(groups)} groups in {data['mode']} mode")
    print(run_dir/"index.html")
    print("Author interpretation review required. No generated-answer evaluation.")
    return run_dir


if __name__ == "__main__":
    main()
