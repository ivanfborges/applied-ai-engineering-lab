"""Generate eleven offline CI/CD visual experiments for Day 109."""

import argparse
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import matplotlib

from visual_analysis import acceptance, behavior, bootstrap, confidence, gate, risk
from visual_data import (
    COST_LIMIT, LATENCY_LIMIT, QUALITY_FLOOR, REGRESSION_MARGIN, acceptance_population,
    application_evidence, bootstrap_scenarios, manifest_scenarios,
)
from visual_delivery import canary, manifests, pipeline, schedule, strategies
from visual_render import Export, configure_style, offline_page
from visual_rollout import simulate_canary

LAB = {
    "pipeline": ("Pipeline execution", "Where do healthy and regressed releases diverge?", pipeline),
    "behavior": ("Functional checks and behavioral evaluation", "Can both candidates pass basic checks while their answer behavior differs?", behavior),
    "gate": ("Quality decision boundaries", "Which is stricter, the quality floor or the relative regression limit?", gate),
    "bootstrap": ("Paired bootstrap", "When does a positive observed change give enough evidence of non-regression?", bootstrap),
    "acceptance-region": ("Multi-objective acceptance", "Can a safety violation block a point inside all three numeric limits?", acceptance),
    "canary": ("Canary decisions and rollback", "How do delayed evidence and operational budgets control traffic?", canary),
    "risk-surface": ("Deployment exposure", "How do traffic fraction and failure probability change expected failed requests?", risk),
    "strategies": ("Routing strategies", "Which requests are served, mirrored or assigned to fixed cohorts?", strategies),
    "confidence": ("Sample size and uncertainty", "How does sample size change interval width and the bound after zero observed failures?", confidence),
    "versioning": ("Release manifests", "Which dependency mismatches can survive a code-only rollback?", manifests),
    "schedule": ("Testing layers and scheduling", "Which checks fit each change and delivery milestone?", schedule),
}


def integer_between(lower, upper):
    def parse(value):
        number = int(value)
        if not lower <= number <= upper:
            raise argparse.ArgumentTypeError(f"expected an integer in [{lower}, {upper}]")
        return number
    return parse


def gallery(export):
    links, cards = [], []
    for key, (title, question, _) in LAB.items():
        paths = [artifact["path"] for artifact in export.artifacts if artifact["module"] == key]
        if not paths:
            continue
        links.append(f'<a href="#{key}">{title}</a>')
        downloads = " · ".join(f'<a href="{path}">{Path(path).name}</a>' for path in paths)
        preview = next((path for path in paths if path.endswith(".png")), "")
        if key == "pipeline":
            preview = next((path for path in paths if path.endswith(".gif")), preview)
        image = f'<img src="{preview}" alt="{title} preview" loading="lazy">' if preview else ""
        cards.append(
            f'<section id="{key}"><h2>{title}</h2><p>{question}</p>'
            f'<p>{downloads}</p>{image}<p><a href="#top">Back to contents</a></p></section>'
        )
    header = (
        '<header id="top"><h1>Day 109 · CI/CD for ML and LLM apps</h1>'
        '<p>Document QA responses and checks come from a fixed synthetic fixture. Latency, cost, '
        'deployment actions and production traffic are simulated.</p>'
        '<p>Effective quality floor = max(minimum quality, baseline − tolerance). '
        'Expected failures = request rate × traffic fraction × time × failure probability.</p>'
        f'<nav aria-label="Visual modules">{"".join(links)}'
        '<a href="reports/run.json">Run report</a></nav></header>'
    )
    (export.directory / "index.html").write_text(
        offline_page("Day 109 CI/CD visual lab", header + "".join(cards)), encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="run all modules (the default)")
    selection.add_argument("--only", choices=LAB, nargs="+", help="generate selected modules")
    parser.add_argument("--output-dir", type=Path, help="a new or empty output directory")
    parser.add_argument("--seed", type=integer_between(0, 2**32 - 1), default=42)
    parser.add_argument("--fps", type=integer_between(1, 12), default=4)
    parser.add_argument("--dpi", type=integer_between(60, 180), default=120)
    parser.add_argument("--bootstrap-iterations", type=integer_between(100, 20_000))
    parser.add_argument("--sample-size", type=integer_between(80, 5_000))
    parser.add_argument("--quick", action="store_true", help="use smaller simulations and shorter rotation sequences")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true", help="show saved static figures in a graphical session")
    args = parser.parse_args(argv)

    if not args.show:
        matplotlib.use("Agg")
    configure_style()
    if args.output_dir is None:
        root = Path(__file__).resolve().parent / "outputs"
        root.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="day109-", dir=root))
    else:
        directory = args.output_dir.resolve()
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            parser.error("--output-dir must be new or empty")
        directory.mkdir(parents=True, exist_ok=True)

    chosen = tuple(dict.fromkeys(args.only)) if args.only else tuple(LAB)
    samples = args.sample_size or (120 if args.quick else 480)
    draws = args.bootstrap_iterations or (600 if args.quick else 5_000)
    export = Export(directory, args.dpi, args.fps, args.quick, args.no_gif, args.show)
    report = {
        "synthetic": True, "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "matplotlib", "Pillow", "plotly")},
        "configuration": {
            "seed": args.seed, "sample_size": samples, "bootstrap_iterations": draws,
            "fps": args.fps, "dpi": args.dpi, "gif_dpi": min(args.dpi, 100),
            "quick": args.quick, "no_gif": args.no_gif, "modules": chosen,
        },
        "thresholds": {
            "quality_floor": QUALITY_FLOOR, "regression_margin": REGRESSION_MARGIN,
            "p95_seconds_ceiling": LATENCY_LIMIT, "mean_cost_usd_ceiling": COST_LIMIT,
            "maximum_critical_failures": 0,
        },
        "assumptions": [
            "Fixed hand-built document QA cases with shared knowledge and gold answers.",
            "Operational observations are synthetic, with separate in-process checks and canary traffic.",
            "Bootstrap resamples complete aligned pairs under case-level independence.",
            "Risk surfaces assume constant arrival rate and failure probability over the exposure window.",
        ],
        "experiments": {},
    }
    evidence = application_evidence(args.seed, samples)
    report["application"] = evidence
    inputs = {"behavior": evidence, "gate": evidence}
    if {"pipeline", "canary"}.intersection(chosen):
        healthy_rollout = simulate_canary("healthy", args.seed, samples)
        inputs["pipeline"] = {"application": evidence, "canary": healthy_rollout}
        if "canary" in chosen:
            inputs["canary"] = [healthy_rollout, simulate_canary("regressed", args.seed, samples)]
    if "bootstrap" in chosen:
        inputs["bootstrap"] = bootstrap_scenarios(args.seed, draws, samples)
    if "acceptance-region" in chosen:
        inputs["acceptance-region"] = acceptance_population(evidence, args.seed)
    if "versioning" in chosen:
        inputs["versioning"] = manifest_scenarios()

    print(f"Writing the synthetic visual lab to {directory}", flush=True)
    for key in chosen:
        title, _, run = LAB[key]
        print(f"  {title}", flush=True)
        export.module = key
        report["experiments"][key] = run(export, inputs.get(key))

    gallery(export)
    report["artifacts"] = export.artifacts + [
        {"module": "gallery", "path": "index.html"},
        {"module": "gallery", "path": "reports/run.json"},
    ]
    (directory / "reports" / "run.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Generated {len(report['artifacts'])} files. Open {directory / 'index.html'}", flush=True)
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
