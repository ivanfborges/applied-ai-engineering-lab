"""Generate the offline Day 85 visual learning laboratory without model downloads."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import webbrowser

import pandas as pd

from local_inference import DEFAULT_EMBEDDING_SNAPSHOT, nli_probabilities, sentence_embeddings
from synthetic_data import (
    ALL_CLAIMS, ALL_JUDGMENTS, ALL_SOURCES, ASSOCIATED_SOURCE, BASE_CLAIMS,
    BASE_JUDGMENTS, BASE_SOURCES, POLICIES, RISK_CATEGORIES, RISK_SUPPORT, RISK_WEIGHTS,
)
from visual_core import (
    attribution_states, metric_scenarios, pipeline_scenarios, removal_scenarios,
    representation_data, temporal_resolution, temporal_similarity, threshold_metrics,
    verifier_fixture,
    weighted_faithfulness,
)
from visual_render import GROUPS, generate


def labels_to_dict(judgments) -> dict:
    return {key: {"supporting": sorted(j.supporting), "contradicting": sorted(j.contradicting)}
            for key, j in judgments.items()}


def build_data(seed: int = 85, embeddings=None, nli=None) -> dict:
    """Keep the visual fixture, optional predictions and simulation provenance separate."""
    return {
        "sources": [asdict(s) for s in ALL_SOURCES],
        "claims": [asdict(c) for c in ALL_CLAIMS],
        "judgments": labels_to_dict(ALL_JUDGMENTS), "associated": ASSOCIATED_SOURCE,
        "baseline_sources": [asdict(s) for s in BASE_SOURCES],
        "baseline_claims": [asdict(c) for c in BASE_CLAIMS],
        "baseline_judgments": labels_to_dict(BASE_JUDGMENTS),
        "representations": representation_data(embeddings),
        "nli": nli.tolist() if nli is not None else None,
        "attribution": attribution_states(), "metrics": metric_scenarios(),
        "verifier": verifier_fixture(seed),
        "three_class": [[.9, .05, .05], [.1, .85, .05], [.3, .2, .5], [.55, .4, .05], [.45, .5, .05]],
        "three_class_origin": "synthetically simulated normalized E/C/N probabilities",
        "policies": [asdict(p) for p in POLICIES], "temporal_similarity": temporal_similarity(),
        "pipeline": pipeline_scenarios(), "removal": removal_scenarios(),
        "risk": {"categories": RISK_CATEGORIES, "weights": RISK_WEIGHTS, "support": RISK_SUPPORT},
    }


def run_summary(data: dict) -> dict:
    f = data["verifier"]
    return {
        "baseline": data["metrics"][0]["report"],
        "paired_similarity": [{"claim": c["claim_id"], "source": ASSOCIATED_SOURCE[c["claim_id"]],
                               "cosine": data["representations"]["associated_scores"][i]}
                              for i, c in enumerate(data["claims"])],
        "threshold_075": threshold_metrics(f["scores"], f["supported"], .75),
        "temporal_global_2026": temporal_resolution("2026-01-01"),
        "temporal_branch_2026": temporal_resolution("2026-01-01", "branch-A"),
        "final_attribution": data["attribution"][-1]["report"],
        "evidence_removal": data["removal"],
        "risk_scores": {name: {"ordinary": sum(flags) / len(flags),
                               "weighted": weighted_faithfulness(flags, RISK_WEIGHTS),
                               "critical_failures": sum(not flags[i] for i in (2, 4))}
                        for name, flags in RISK_SUPPORT.items()},
    }


def execute(args: argparse.Namespace) -> Path:
    now = datetime.now(timezone.utc)
    folder = args.output_dir / now.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    optional = {}
    vectors, probabilities = None, None
    for requested, name, path, function in (
        (args.with_embeddings, "embeddings", args.embedding_model_dir, sentence_embeddings),
        (args.with_nli, "nli", args.nli_model_dir, nli_probabilities),
    ):
        if not requested:
            optional[name] = {"status": "not requested"}
            continue
        try:
            if path is None:
                raise FileNotFoundError("Pass --nli-model-dir pointing to an explicitly prepared local snapshot; no download attempted")
            values, identity = function(path)
        except (ImportError, RuntimeError, OSError, ValueError) as error:
            optional[name] = {"status": "skipped", "reason": str(error), "replacement_predictions": False}
            print(f"Optional {name} SKIPPED: {error}", flush=True)
        else:
            optional[name] = {"status": "executed", **identity}
            if name == "embeddings":
                vectors = values
            else:
                probabilities = values
    data = build_data(args.seed, vectors, probabilities)
    experiments = list(GROUPS) if args.experiment == "all" else [args.experiment]
    artifacts = generate(folder, data, experiments, no_gif=args.no_gif, smoke=args.smoke_test)
    pd.DataFrame([{ "scenario": s["name"], **s["report"]["counts"], **s["report"]["metrics"],
                   "answer_coverage": s["answer_coverage"]} for s in data["metrics"]]).to_csv(folder / "metric_scenarios.csv", index=False)
    pd.DataFrame([threshold_metrics(data["verifier"]["scores"], data["verifier"]["supported"], i / 100)
                  for i in range(101)]).to_csv(folder / "threshold_sweep.csv", index=False)
    artifacts += ["metric_scenarios.csv", "threshold_sweep.csv"]
    sources = ["visualize.py", "synthetic_data.py", "visual_core.py", "visual_render.py", "visual_controls.js", "local_inference.py", "from_scratch.py"]
    record = {
        "executed_at_utc": now.isoformat(), "seed": args.seed, "mode": "smoke" if args.smoke_test else "full",
        "experiments": experiments, "gif_enabled": not args.no_gif,
        "versions": {"python": platform.python_version(), **{n: version(n) for n in
                     ("numpy", "pandas", "scikit-learn", "matplotlib", "Pillow", "plotly", "networkx")}},
        "optional_inference": optional, "data": data, "summary": run_summary(data),
        "fixture_sha256": hashlib.sha256(json.dumps({"sources": data["sources"], "claims": data["claims"],
                                                   "judgments": data["judgments"]}, sort_keys=True).encode()).hexdigest(),
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources},
        "experiment_contracts": {key: {
            "hypothesis": {
                "semantic-space": "Contradictory claims may remain near their evidence in a measured lexical representation.",
                "similarity": "High cosine need not imply entailment; a supported paraphrase can score lower.",
                "attribution": "Checking IDs then support reveals different citation failures; repairs trade coverage for support.",
                "metrics": "Citation interventions change link metrics without necessarily changing context support.",
                "threshold": "An imperfect simulated verifier trades coverage against non-monotone empirical risk.",
                "temporal": "Date/scope/authority filtering can change applicable evidence while raw similarity stays fixed.",
                "pipeline": "Different scripted failures become visible at different verification stages.",
                "evidence-removal": "Removing context can leave true fixture facts unsupported; abstention changes the answer denominator.",
                "risk-weighted": "Equal ordinary faithfulness can hide different critical-claim failures and weighted scores.",
            }[key], "configuration": "See complete shared data and settings in this record",
            "result_location": {"semantic-space": "data.representations", "similarity": "data.representations and data.nli",
                                "attribution": "data.attribution", "metrics": "data.metrics", "threshold": "data.verifier and threshold_sweep.csv",
                                "temporal": "summary.temporal_global_2026 and summary.temporal_branch_2026", "pipeline": "data.pipeline",
                                "evidence-removal": "data.removal", "risk-weighted": "data.risk"}[key],
            "interpretation_candidate": GROUPS[key][3], "limitation": GROUPS[key][3],
            "interpretation_status": "author review required"} for key in experiments},
        "interpretation_status": "author review required",
    }
    (folder / "run_record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    artifacts.append("run_record.json")
    manifest = {name: {"bytes": (folder / name).stat().st_size,
                       "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest()}
                for name in artifacts}
    (folder / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(artifacts)} artifacts + manifest in {folder}", flush=True)
    print("Baseline:", data["metrics"][0]["report"]["metrics"], flush=True)
    print("Open:", folder / "index.html", flush=True)
    if args.show:
        webbrowser.open((folder / "index.html").resolve().as_uri())
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", *GROUPS], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs" / "visual-lab")
    parser.add_argument("--seed", type=int, default=85, help="Verifier simulation seed; projection uses fixed seed 85")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true", help="Open the generated local index in the default browser")
    parser.add_argument("--smoke-test", action="store_true", help="Keep data and HTML complete; limit every animation to three frames")
    parser.add_argument("--with-nli", action="store_true")
    parser.add_argument("--nli-model-dir", type=Path)
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--embedding-model-dir", type=Path, default=DEFAULT_EMBEDDING_SNAPSHOT)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
