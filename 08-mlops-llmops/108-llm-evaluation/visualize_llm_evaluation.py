"""Generate the Day 108 lab locally with no model calls or network dependencies."""

import argparse
from datetime import datetime, timezone
from html import escape
from importlib.metadata import version as package_version
import json
from pathlib import Path

import pandas as pd

import visual_cases
import visual_decisions
import visual_measurement
from synthetic_data import CANDIDATE, VERSIONS, build_cases, version
from visual_render import Exporter


EXPERIMENTS = {
    "pipeline": (visual_cases.pipeline, "Trace the same case through ten checks",
                 "Counts by stage and a deliberately missed contradiction.",
                 "A passed contract and a judge acceptance can coexist with a reference failure."),
    "coverage": (visual_cases.coverage, "Measure golden set coverage",
                 "Category by failure counts; compare equal row counts under duplication.",
                 "Production suites need task, risk and failure coverage as well as deduplication."),
    "grounding": (visual_cases.grounding, "Compare factual accuracy with evidence support",
                   "Reference truth, annotated claim support and required-fact coverage.",
                   "Verify evidence quality independently of whether the reply follows it."),
    "similarity": (visual_cases.similarity, "Stress-test lexical overlap",
                   "Original-space TF-IDF cosine and three SVD coordinates for display.",
                   "Use similarity as a diagnostic signal; validate negation with a semantic rubric."),
    "regression": (visual_cases.regression, "Compare five application versions",
                   "Join on case ID and count pass/fail transitions and critical regressions.",
                   "Keep paired failure IDs and dimension-specific denominators for release review."),
    "imbalance": (visual_cases.imbalance, "Reweight the routine workload",
                  "Repeat the same cases and recalculate micro and macro pass rates.",
                  "Changing the weight of easy requests can change the overall metric."),
    "quality_gates": (visual_cases.gates, "Visualize independent release floors",
                      "Convex weighted score and intersection of hard constraints.",
                      "Prespecify critical floors even when using aggregate scores."),
    "claims": (visual_cases.claims, "Audit predefined atomic assertions",
               "Supported/assessed claims and covered/required facts are separate ratios.",
               "Check citation membership and entailment independently."),
    "judge_calibration": (visual_measurement.judge_calibration, "Evaluate an automated judge",
                          "Confusion counts, recall, precision, specificity, F1 and kappa.",
                          "Measure missed failures with labeled accepts and report class prevalence."),
    "judge_biases": (visual_measurement.judge_biases, "Isolate four possible judge biases",
                     "A/B swaps, quality strata, synthetic family bonus and repeated noise.",
                     "Randomize ordering and audit possible judge-specific preferences."),
    "human_agreement": (visual_measurement.human_agreement, "Inspect annotator disagreement",
                        "Raw agreement and Cohen's kappa across simulated error rates.",
                        "Retain independent annotations and adjudicated references separately."),
    "uncertainty": (visual_measurement.uncertainty, "Compare binomial intervals",
                    "Wilson and untruncated normal bounds for integer successes.",
                    "Account for clustering when multiple questions share a source."),
    "bootstrap": (visual_decisions.bootstrap, "Estimate a paired delta and compare a release margin",
                  "Resample common case indices, estimate percentiles and compare independent draws.",
                  "An unresolved margin calls for additional evidence or a conservative decision."),
    "pairwise": (visual_decisions.pairwise, "Compare preference and acceptability",
                 "Half-credit ties; absolute pass/fail transitions from the same pairs.",
                 "A preference advantage does not satisfy an absolute risk floor."),
    "tradeoffs": (visual_decisions.tradeoffs, "Compare evaluation strategies",
                  "Pareto dominance minimizes hypothetical cost and maximizes coverage and failure recall.",
                  "Audit false acceptance and reviewer workload before changing routing."),
    "dashboard": (visual_decisions.dashboard, "Combine release evidence in one dashboard",
                  "Slices, transitions, agreement, judge errors, paired interval, costs and independent gates.",
                  "Treat the displayed release decisions as hypothetical consequences of selected policies."),
}
QUICK = ("pipeline", "regression", "quality_gates", "judge_calibration", "bootstrap", "dashboard")
INTERPRETATION_AND_LIMIT = {
    "pipeline": ("The automated checks and reference can disagree on the same reply.",
                 "D1 is a constructed counterexample selected on purpose."),
    "coverage": ("Compare unique case counts before trusting the raw row count.",
                 "Coverage is against invented task and failure categories."),
    "grounding": ("Inspect grounded replies whose correctness label fails, and the converse.",
                  "Claims are annotated by construction and scores are jittered only for display."),
    "similarity": ("Compare the scores of the negation and the paraphrases.",
                   "The fitted TF-IDF vocabulary and SVD use seven illustrative sentences."),
    "regression": ("Inspect newly failing IDs before adopting a version with a positive delta.",
                   "Version behavior was generated from shared random draws and fixed thresholds."),
    "imbalance": ("Compare the changing micro-rate with the fixed category and critical rates.",
                  "Repeated cases increase row count without adding independent evidence."),
    "quality_gates": ("Inspect versions above the weighted floor that violate an independent floor.",
                      "The selectable weights and thresholds are policy illustrations."),
    "claims": ("Inspect the completely supported but incomplete reply and the zero-claim case.",
               "Responses and claim labels are predefined; no model parsed or resolved their claims."),
    "judge_calibration": ("Compare false-negative counts across prevalence and operating points.",
                          "The judge's sensitivity and specificity are generator inputs."),
    "judge_biases": ("Compare the fixed-order rates with randomized order and the quality reference.",
                     "Every bias and noise term was injected into a synthetic scoring rule."),
    "human_agreement": ("Compare the agreement gap across the prevalence scenarios.",
                        "Simulated adjudication uses the generating label and assumes independent reviewer errors."),
    "uncertainty": ("Compare interval widths and inspect normal bounds near zero or one.",
                    "The interval calculation assumes independent, equally distributed cases."),
    "bootstrap": ("Read the interval relative to both zero and the prespecified loss margin.",
                  "Template repetition and the fixed fixture preclude a production coverage claim."),
    "pairwise": ("Check for A wins among pairs where both replies fail the absolute rubric.",
                 "A style bonus was injected into relative preference."),
    "tradeoffs": ("Inspect non-dominated routes, then compare their actual missed failures.",
                  "The frontier is discrete and the stage costs, recall and times are hypothetical."),
    "dashboard": ("Read the blocking gate and supporting counts for the chosen release policy.",
                  "All policies and evaluator outputs are simulated; a passing case is illustrative."),
}


class Lab:
    def __init__(self, output, *, n_cases, seed, quick, no_gif):
        self.seed = seed
        self.draws = 600 if quick else 4000
        self.export = Exporter(output, quick=quick, no_gif=no_gif)
        self.data = build_cases(n_cases, seed)
        self.baseline = version(self.data, VERSIONS[0])
        self.candidate = version(self.data, CANDIDATE)
        self.summary = {row["version"]: row for row in visual_cases.version_metrics(self.data)}


def _gallery(export):
    tiles = []
    for path in export.paths:
        if path.suffix not in {".png", ".gif", ".html"}:
            continue
        title = path.stem.replace("_", " ")
        relative = escape(path.relative_to(export.root).as_posix())
        tiles.append(f'<li><a href="{relative}">{escape(title)}</a><small>{path.suffix[1:].upper()}</small></li>')
    path = export.root / "index.html"
    path.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Day 108 · LLM evaluation</title><style>
body{margin:0;background:#f2f6fb;color:#172b46;font:16px Arial,sans-serif}
main{max-width:1060px;margin:0 auto;padding:48px 20px}
h1{margin-bottom:12px}p{max-width:680px;line-height:1.5}
ul{padding:0;list-style:none;display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px}
li{display:flex;justify-content:space-between;gap:10px;background:white;padding:16px;border:1px solid #c8d5e2;border-radius:8px}
a{color:#174d85}small{color:#475971}</style>
<main><h1>Day 108 · LLM evaluation</h1>
<p>Synthetic document QA experiments. Choose an export to inspect the cases, evaluator or release decision.</p>
<ul>""" + "".join(tiles) + "</ul></main></html>",
        encoding="utf-8",
    )
    export.paths.append(path)


def run(output, *, selection, n_cases=500, seed=42, quick=False, no_gif=False):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose an empty output directory to preserve existing runs")
    lab = Lab(output, n_cases=n_cases, seed=seed, quick=quick, no_gif=no_gif)
    baseline = lab.baseline["response"].rename("baseline_response")
    candidate = lab.candidate["response"].rename("candidate_response")
    exported = lab.data.join(baseline, on="case_id").join(candidate, on="case_id")
    lab.export.csv(exported, "synthetic_cases.csv")
    lab.export.csv(pd.json_normalize(list(lab.summary.values())), "version_metrics.csv")
    manifest = {"synthetic": True, "seed": seed, "n_cases": n_cases, "draws": lab.draws,
                "quick": quick, "no_gif": no_gif,
                "versions": {name: package_version(name) for name in
                             ("numpy", "pandas", "scikit-learn", "plotly", "matplotlib", "Pillow")},
                "experiments": {}}
    for name in selection:
        experiment, objective, method, relevance = EXPERIMENTS[name]
        print(f"\n[{name}] {objective}\nMethod: {method}\n"
              f"Parameters: {n_cases} shared synthetic cases, seed {seed}; {lab.draws} bootstrap draws if used.")
        before = len(lab.export.paths)
        result = experiment(lab)
        interpretation, limitation = INTERPRETATION_AND_LIMIT[name]
        artifacts = [path.relative_to(output).as_posix() for path in lab.export.paths[before:]]
        manifest["experiments"][name] = {
            "objective": objective, "method": method, "production_relevance": relevance,
            "interpretation_candidate": interpretation, "limitation": limitation,
            "computed": result, "artifacts": artifacts,
        }
        preview = json.dumps(result, allow_nan=False)
        if len(preview) > 650:
            preview = preview[:650] + " … (full result in lab_run.json)"
        print(f"Computed results: {preview}\n"
              f"Interpretation candidate for author review: {interpretation}\n"
              f"Limitation: {limitation}\nProduction relevance: {relevance}")
        for path in artifacts:
            print(f"  {output / path}")
    _gallery(lab.export)
    manifest["artifacts"] = [path.relative_to(output).as_posix() for path in lab.export.paths]
    run_file = output / "lab_run.json"
    run_file.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nOpen {output / 'index.html'} · full experiment results: {run_file}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true", help="Run all 16 experiments.")
    modes.add_argument("--quick", action="store_true", help="Run six experiments with reduced GIFs and bootstrap.")
    modes.add_argument("--experiment", choices=EXPERIMENTS, help="Run one named experiment.")
    modes.add_argument("--list", action="store_true", help="List available experiments.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cases", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, help="Write to a new or empty directory.")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIFs while retaining calculations and other exports.")
    args = parser.parse_args(argv)
    if args.list:
        for name, (_, objective, _, _) in EXPERIMENTS.items():
            print(f"{name:18} {objective}")
        return
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("--seed must be a nonnegative 32-bit integer")
    if not 200 <= args.n_cases <= 1000:
        parser.error("--n-cases must be between 200 and 1000")
    selection = tuple(EXPERIMENTS) if args.all else QUICK if args.quick else (args.experiment,)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = "all" if args.all else "quick" if args.quick else args.experiment
    output = args.output_dir or Path(__file__).resolve().parent / "outputs" / f"{stamp}-{name}"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be new or empty")
    run(output, selection=selection, n_cases=args.n_cases, seed=args.seed, quick=args.quick,
        no_gif=args.no_gif)


if __name__ == "__main__":
    main()
