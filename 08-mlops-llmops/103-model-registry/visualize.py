"""Generate the offline Day 103 gallery from a measured run and local simulations."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from registry_experiments import RUN_ROOT, dump_json, file_sha256, mirror_to_mlflow, run_experiments
from registry_lifecycle import default_thresholds, promotion_policy


PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}


def write_gallery_index(gallery):
    sections = []
    for directory, heading in (("interactive", "Interactive figures"), ("figures", "Still figures"),
                               ("animations", "Animations")):
        links = [
            f'<li><a href="{directory}/{path.name}">{path.stem[3:].replace("_", " ").capitalize()}</a></li>'
            for path in sorted((gallery / directory).iterdir())
        ]
        if links:
            sections.append(f"<section><h2>{heading}</h2><ul>{''.join(links)}</ul></section>")
    (gallery / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Day 103 · Model registry visual lab</title>
<style>
body {{margin:2rem auto;padding:0 1rem;max-width:48rem;font:1rem/1.6 system-ui;color:#17243b;background:#f4f6fa}}
a {{color:#285caa}} h2 {{margin-bottom:.25rem}} ul {{margin-top:0}}
</style>
<main><h1>Model registry visual lab</h1>
<p>Open a local export. Classification and retrieval use synthetic data. Deployment telemetry is simulated.</p>
{''.join(sections)}
</main></html>
""", encoding="utf-8")


def write_promotion_html(path, rows, thresholds):
    from registry_charts import promotion_figure, version_hover

    chart_rows = [
        {key: row[key] for key in ("version", "f1", "p95_ms", "size_kib")} | {"hover": version_hover(row)}
        for row in rows
    ]
    specs = [
        ("min_f1", "Minimum validation F1", 1),
        ("max_p95_ms", "Maximum p95 latency (ms)", max(r["p95_ms"] for r in rows) * 1.5),
        ("max_kib", "Maximum artifact size (KiB)", max(r["size_kib"] for r in rows) * 1.5),
    ]
    controls = "".join(
        f'<label for="{key}">{label}<output for="{key}" id="{key}-value"></output>'
        f'<input id="{key}" type="range" min="0" max="{limit}" value="{thresholds[key]}" step="any"></label>'
        for key, label, limit in specs
    )
    script = """
const rows = ROWS;
const ids = ["min_f1", "max_p95_ms", "max_kib"];
const chart = document.getElementById("{plot_id}");
const inputs = ids.map(id => document.getElementById(id));
function updatePolicy() {
    const [minimum, latency, size] = inputs.map(input => Number(input.value));
    const eligible = rows.filter(row => row.f1 >= minimum && row.p95_ms <= latency && row.size_kib <= size);
    const ordered = [...eligible].sort((a, b) =>
        b.f1 - a.f1 || a.p95_ms - b.p95_ms || a.size_kib - b.size_kib || a.version - b.version);
    const winner = ordered[0];
    const selected = new Set(eligible.map(row => row.version));
    const groups = [
        rows.filter(row => row.version === 1),
        eligible.filter(row => row.version !== 1),
        rows.filter(row => row.version !== 1 && !selected.has(row.version)),
        winner ? [winner] : [],
    ];
    Plotly.restyle(chart, {
        x: groups.map(group => group.map(row => row.p95_ms)),
        y: groups.map(group => group.map(row => row.size_kib)),
        z: groups.map(group => group.map(row => row.f1)),
        text: groups.map(group => group.map(row => "v" + row.version)),
        customdata: groups.map(group => group.map(row => row.hover +
            (selected.has(row.version) ? "<br>Eligible" : "<br>Ineligible"))),
    }, [0, 1, 2, 3]);
    inputs.forEach((input, i) => {
        document.getElementById(ids[i] + "-value").textContent = Number(input.value).toFixed(i === 0 ? 3 : 2);
    });
    const result = document.getElementById("policy-result");
    result.textContent = "Eligible: " + (eligible.map(row => "v" + row.version).join(", ") || "none") +
        " | Selected: " + (winner ? "v" + winner.version : "none");
}
inputs.forEach(input => input.addEventListener("input", updatePolicy));
updatePolicy();
""".replace("ROWS", json.dumps(chart_rows))
    chart = promotion_figure(rows, thresholds).to_html(
        full_html=False, div_id="promotion-chart", include_plotlyjs=True,
        post_script=script, config=PLOTLY_CONFIG,
    )
    path.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model promotion space</title>
<style>
body {{background:#f4f6fa;color:#17243b;font:15px system-ui;margin:0}}
section {{max-width:1080px;margin:1.25rem auto;padding:0 1.25rem}}
.controls {{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem}}
label {{background:white;border:1px solid #dbe2ec;padding:.8rem;border-radius:.5rem}}
output {{float:right;font-variant-numeric:tabular-nums}}
input {{width:100%;margin-top:.8rem;accent-color:#285caa}}
</style>
<section aria-label="Promotion thresholds">
<div class="controls">{controls}</div>
<p id="policy-result" role="status"></p>
<p>Drag to rotate. Caps are inclusive. Artifact bytes describe storage. Frontier markers
show nondominance across the measured objectives, independently of the gates.</p>
</section>
{chart}
</html>
""", encoding="utf-8")


def export_gallery(run, report, *, skip_gifs=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    import numpy as np
    from registry_charts import (
        INTEGRITY_STEPS, LINEAGE_STAGES, MUTED, comparison_html, comparison_png, headline, integrity_draw,
        lifecycle_draw, lineage_draw, lineage_graph, matrix_html, matrix_png, promotion_png, rag_draw,
        rag_html, repro_html, repro_panels, repro_png, repro_summary, telemetry_fig,
    )

    gallery = Path(mkdtemp(prefix="gallery-", dir=run))
    for name in ("figures", "interactive", "animations"):
        (gallery / name).mkdir()
    thresholds = default_thresholds(report["versions"])
    policy = promotion_policy(report["versions"], **thresholds)
    for name, fig in (
        ("02_model_version_comparison", comparison_png(report, policy)),
        ("03_model_promotion_space", promotion_png(report["versions"], thresholds)),
        ("05_reproducibility_analysis", repro_png(report)),
        ("07_release_version_matrix", matrix_png(report)),
    ):
        fig.savefig(gallery / "figures" / f"{name}.png", dpi=135, facecolor=fig.get_facecolor())
        plt.close(fig)
    for name, fig in (
        ("02_model_version_comparison", comparison_html(report, policy)),
        ("05_reproducibility_analysis", repro_html(report)),
        ("07_release_version_matrix", matrix_html(report)),
        ("08_production_regression", telemetry_fig(report["telemetry"])),
        ("09_rag_release_lineage", rag_html(report["rag"])),
    ):
        fig.write_html(
            gallery / "interactive" / f"{name}.html", full_html=True,
            include_plotlyjs=True, config=PLOTLY_CONFIG, div_id=name,
        )
    write_promotion_html(gallery / "interactive" / "03_model_promotion_space.html", report["versions"], thresholds)

    def animate(name, frames, draw, *, size=(11, 6.2), fps=1):
        fig = plt.figure(figsize=size)
        try:
            writer = PillowWriter(fps=fps)
            with writer.saving(fig, gallery / "animations" / f"{name}.gif", dpi=90):
                for step in frames:
                    fig.clear()
                    draw(fig, step)
                    writer.grab_frame(facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)

    def repro_draw(fig, step):
        item = report["reproducibility"][step]
        headline(fig, "Reproducibility · " + item["label"], repro_summary(item))
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=.085, right=.96, top=.73, bottom=.18, wspace=.37)
        repro_panels(*axes, np.asarray(report["reference_probabilities"]), item, legend=False)
        fig.text(.085, .057, "Same synthetic validation rows in every comparison.", fontsize=9, color=MUTED)

    if not skip_gifs:
        graph = lineage_graph(report)
        animate("01_model_lineage", range(len(LINEAGE_STAGES)), lambda f, s: lineage_draw(f, graph, s))
        animate("04_model_promotion_and_rollback", range(len(report["lifecycle"])),
                lambda f, s: lifecycle_draw(f, report, s))
        animate("05_reproducibility_evolution", range(len(report["reproducibility"])), repro_draw, fps=.65)
        animate("06_artifact_integrity", range(len(INTEGRITY_STEPS)),
                lambda f, s: integrity_draw(f, report["integrity"], s))
        animate("08_production_regression", range(len(report["telemetry"]["windows"])),
                lambda f, s: telemetry_fig(report["telemetry"], s, canvas=f), size=(12, 7), fps=2)
        animate("09_rag_release_lineage", range(len(report["rag"])),
                lambda f, s: rag_draw(f, report["rag"], s), fps=.48)
    write_gallery_index(gallery)
    gallery_files = sorted(path for path in gallery.rglob("*") if path.is_file())
    dump_json(gallery / "gallery.json", {
        "run_id": report["run_id"], "report_sha256": file_sha256(run / "data" / "report.json"),
        "thresholds": thresholds, "policy": policy,
        "files": {path.relative_to(gallery).as_posix(): file_sha256(path) for path in gallery_files},
    })
    return gallery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN_ROOT, help="Parent of dated, ignored run directories")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Use fewer rows and timing repetitions")
    parser.add_argument("--skip-gifs", action="store_true")
    parser.add_argument("--force-retrain", action="store_true", help="Keep prior runs and record a new fit")
    parser.add_argument("--mlflow", action="store_true", help="Also mirror the completed run to local MLflow/SQLite")
    args = parser.parse_args()
    run, report, reused = run_experiments(args.output_dir, seed=args.seed, quick=args.quick, force=args.force_retrain)
    gallery = export_gallery(run, report, skip_gifs=args.skip_gifs)
    print(f"{'Reused verified' if reused else 'Measured'} run: {run}", flush=True)
    print(f"Gallery: {gallery}", flush=True)
    print(f"Registered v1-v{len(report['versions'])}, holdout evaluated on v{report['validation_winner']}.", flush=True)
    if args.mlflow:
        print(f"MLflow mirror: {mirror_to_mlflow(run, report)}")


if __name__ == "__main__":
    main()
