"""Export paired synthetic experiments and measured local runtime traces."""

from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
from uuid import uuid4

from lab_models import Config, build_experiments
from scenarios import SCENARIOS, run_scenario


def new_run(output):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(output) / f"run-{stamp}-{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    (path / ".gitignore").write_text("*\n", encoding="utf-8")
    return path


def save_experiments(lab, output, *, scenario=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in lab.items():
        if name != "config":
            table.to_csv(output / f"{name}.csv", index=name == "outcomes")
    selected = SCENARIOS if scenario is None else [s for s in SCENARIOS if s.name == scenario]
    if not selected:
        raise ValueError("unknown scenario")
    traces = [run_scenario(s) for s in selected]
    (output / "execution_traces.json").write_text(
        json.dumps(traces, indent=2, default=lambda value: value.isoformat()) + "\n", encoding="utf-8"
    )
    metadata = {
        "synthetic": True, "author_interpretation_review": "required",
        "configuration": lab["config"], "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "matplotlib", "plotly", "Pillow", "networkx", "streamlit")},
        "time_scope": "span seconds are locally measured; simulation milliseconds and costs are modeled",
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--quick", action="store_true", help="use 1000 tasks")
    parser.add_argument("--scenario", choices=[s.name for s in SCENARIOS])
    args = parser.parse_args()
    config = Config(tasks=1000 if args.quick else args.tasks, seed=args.seed)
    lab = build_experiments(config)
    output = new_run(args.output)
    save_experiments(lab, output, scenario=args.scenario)
    print(lab["summary"][["strategy", "accepted_rate", "correct_rate", "cost_per_success", "p95_latency"]].to_string(index=False))
    print(f"Saved synthetic experiments: {output}")


if __name__ == "__main__":
    main()
