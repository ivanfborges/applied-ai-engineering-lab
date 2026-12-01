"""Generate the Day 86 offline visual lab without APIs, model downloads or servers."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import webbrowser

import pandas as pd

from visual_core import build_data
from visual_render import GROUPS, generate

TOPIC = Path(__file__).resolve().parent


def execute(args):
    now = datetime.now(timezone.utc)
    folder = args.output_dir / now.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    print("Building explicit synthetic annotations and numerical diagnostics", flush=True)
    data = build_data(args.seed)
    experiments = list(GROUPS) if args.experiment == "all" else [args.experiment]
    artifacts = generate(folder, data, experiments, quick=args.quick, no_gif=args.no_gif)
    golden = folder / "data/golden_dataset.jsonl"
    with golden.open("x", encoding="utf-8") as stream:
        for row in data["golden"]:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pd.DataFrame([{key: value for key, value in row.items() if key != "metrics"} | row["metrics"]
                  for row in data["rows"]]).to_csv(folder / "reports/scenario_metrics.csv", index=False)
    pd.DataFrame([{key: value for key, value in row.items() if key != "metrics"} | row["metrics"]
                  for row in data["comparison"]]).to_csv(folder / "reports/paired_configuration_metrics.csv", index=False)
    source_names = ("visualize.py", "visual_core.py", "visual_render.py", "visual_controls.js", "from_scratch.py", "example.py")
    record = {"executed_utc": now.isoformat(), "seed": args.seed, "mode": "quick" if args.quick else "full",
              "gif_enabled": not args.no_gif, "experiments": experiments,
              "versions": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "matplotlib", "Pillow", "plotly")}},
              "configuration": {"cases": len(data["golden"]), "paired_outputs": len(data["comparison"]),
                                "bootstrap_draws": 1000, "bootstrap_split": "held_out", "annotation_origin": "AI-assisted synthetic templates; no human labeling or LLM judge run",
                                "tokens": "assigned synthetic lengths, not tokenizer measurements", "inference": "none"},
              "code_sha256": {name: hashlib.sha256((TOPIC / name).read_bytes()).hexdigest() for name in source_names},
              "analytical_input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((TOPIC / "data").glob("*")) if path.is_file()},
              "golden_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
              "scenario_results": data["rows"], "statistics": data["statistics"],
              "evaluator_result": data["calibration"], "release_result": data["release"],
              "experiment_records": {key: {"hypothesis": GROUPS[key][1], "configuration": "See shared configuration, explicit data and controls",
                                            "result": {"pipeline": "scenario_results", "faithfulness": "F(U)=S/(S+U), controlled integer counts",
                                                       "relevance": data["relevance"], "precision": "label-derived rank contributions",
                                                       "recall": "ID/fact incidence controls", "retrieval": data["depth"],
                                                       "completeness": "10 required claim parameter grid", "diagnosis": "scenario_results",
                                                       "space": "custom aggregate grid with validated weights", "golden_dataset": "data/golden_dataset.jsonl",
                                                       "statistics": "statistics", "evaluator": "evaluator_result", "gates": "release_result"}[key],
                                            "interpretation_candidate": GROUPS[key][1] + " Inspect the exported controls and explicit counts.",
                                            "limitation": GROUPS[key][2], "status": "author review required"} for key in experiments},
              "interpretation_status": "author review required", "production_evidence": False}
    (folder / "reports/run_record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    artifacts += ["data/golden_dataset.jsonl", "reports/scenario_metrics.csv", "reports/paired_configuration_metrics.csv", "reports/run_record.json"]
    manifest = {name: {"bytes": (folder / name).stat().st_size, "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest()} for name in artifacts}
    (folder / "reports/artifact_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"Generated {len(artifacts)} artifacts plus manifest in {folder}", flush=True)
    print("Held-out statistics:", {name: row["mean"] for name, row in data["statistics"]["systems"].items()}, flush=True)
    print("Open gallery:", folder / "index.html", flush=True)
    if args.show:
        webbrowser.open((folder / "index.html").resolve().as_uri())
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Generate all thirteen groups (default)")
    selection.add_argument("--experiment", choices=list(GROUPS), default=None)
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Sample three animation states; not a full export")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--seed", type=int, default=86)
    parser.add_argument("--show", action="store_true", help="Explicitly open only the generated gallery")
    parser.add_argument("--output-dir", type=Path, default=TOPIC / "outputs/visual-lab")
    args = parser.parse_args()
    if args.list_experiments:
        for key, value in GROUPS.items():
            print(f"{key}: {value[1]}")
        return
    args.experiment = args.experiment or "all"
    execute(args)


if __name__ == "__main__":
    main()
