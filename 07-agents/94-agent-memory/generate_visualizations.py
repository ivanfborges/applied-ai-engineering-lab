"""Generate bounded local visual runs. Every run keeps configuration and source hashes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np
import pandas as pd
import PIL
import plotly
import plotly.graph_objects as go
import sklearn

from evaluation import STRATEGIES, evaluate, latency_study, query_table, summary
from memory_engine import select_context
from simulation_data import ACCESS, NOW, SEED, context_candidates, fixture, session_story
import visualizations as viz

GROUPS = ("comparison", "lifecycle", "decay", "embedding", "ranking", "temporal",
          "consolidation", "context", "isolation", "evaluation")
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    output: Path
    quick: bool = False
    seed: int = SEED

    def path(self, kind: str, name: str) -> Path:
        path = self.output / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def still(config: Config, name: str, draw) -> None:
    fig = draw()
    fig.savefig(config.path("figures", name + ".png"), dpi=110 if config.quick else 150)
    plt.close(fig)


def movie(config: Config, name: str, draw, frames: int, fps: float = 2.0) -> None:
    """PillowWriter uses Matplotlib canvases directly; no FFmpeg or browser export."""
    first = draw(0)
    writer = PillowWriter(fps=fps)
    with writer.saving(first, str(config.path("animations", name + ".gif")), dpi=70 if config.quick else 100):
        for i in range(frames):
            fig = first if i == 0 else draw(i)
            writer.fig = fig
            writer.grab_frame()
            plt.close(fig)


def interactive(config: Config, name: str, fig: go.Figure) -> None:
    """Inline Plotly JS and no MathJax/CDN: files work offline."""
    fig.write_html(config.path("interactive", name + ".html"), include_plotlyjs=True,
                   include_mathjax=False, full_html=True, auto_play=False,
                   config={"displaylogo": False, "responsive": True})


def generate(config: Config, groups: tuple[str, ...] = GROUPS) -> dict:
    if any(group not in GROUPS for group in groups):
        raise ValueError("unknown experiment group")
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("choose an empty/new output directory to preserve previous runs")
    config.output.mkdir(parents=True, exist_ok=True)
    frames = 10 if config.quick else 24
    results: dict = {}
    for group in groups:
        print(f"Generating {group}...", flush=True)
        if group == "comparison":
            session_story().to_csv(config.path("metrics", "01_session_story.csv"), index=False)
            still(config, "01_agent_memory_comparison", lambda: viz.comparison_plot(6))
            movie(config, "01_agent_memory_comparison", viz.comparison_plot, 7, 1.0)
        elif group == "lifecycle":
            still(config, "02_memory_taxonomy", viz.taxonomy_plot)
            still(config, "02_memory_lifecycle", viz.lifecycle_plot)
            movie(config, "02_memory_lifecycle", viz.lifecycle_plot, 9, 1.5)
            movie(config, "02_memory_write_strategies", lambda i: viz.write_plot(i/(frames-1)), frames)
        elif group == "decay":
            still(config, "03_memory_decay_curves", viz.decay_plot)
            still(config, "03_decay_strategy_comparison", viz.decay_strategy_plot)
            movie(config, "03_memory_decay_animation", lambda i: viz.decay_plot(i*365/(frames-1)), frames)
            fig = viz.decay_surface()
            choices = (30, 90, 365)
            fig.frames = [go.Frame(name=str(age), data=viz.decay_surface(age).data) for age in choices]
            fig.update_layout(sliders=[dict(active=2, currentvalue=dict(prefix="Max age (days): "),
                steps=[dict(label=str(age), method="animate", args=[[str(age)], {"mode": "immediate", "frame": {"duration": 0}}]) for age in choices])])
            interactive(config, "03_memory_decay_surface", fig)
        elif group == "embedding":
            still(config, "04_memory_clusters", lambda: viz.cluster_plot(seed=config.seed))
            movie(config, "04_cosine_similarity_geometry", lambda i: viz.cosine_plot(180*i/(frames-1)), frames)
            movie(config, "04_dynamic_query_retrieval", lambda i: viz.cluster_plot(i % 6, 30+i*360/frames, config.seed), frames)
            fig, _ = viz.embedding_figure(seed=config.seed)
            names = ("Database", "Documents", "Cloud", "Preferences", "Languages", "Unrelated")
            fig.frames = [go.Frame(name=name, data=viz.embedding_figure(topic=i, seed=config.seed)[0].data) for i, name in enumerate(names)]
            fig.update_layout(updatemenus=[dict(type="dropdown", x=0, y=1.0, yanchor="top",
                buttons=[dict(label=name, method="animate", args=[[name], {"mode": "immediate", "frame": {"duration": 0}}]) for name in names])])
            interactive(config, "04_memory_embedding_space", fig)
        elif group == "ranking":
            still(config, "05_ranking_weight_sensitivity", viz.ranking_plot)
            still(config, "05_ranking_decision_regions", viz.decision_plot)
            movie(config, "05_memory_ranking_animation", lambda i: viz.ranking_plot((.8*(1-i/(frames-1)), .8*i/(frames-1), .1, .1)), frames)
            fig = viz.score_surface()
            fig.frames = [go.Frame(name=str(half), data=viz.score_surface(half_life=half).data) for half in (7, 30, 90)]
            fig.update_layout(sliders=[dict(active=1, currentvalue=dict(prefix="Half-life (days): "),
                steps=[dict(label=str(h), method="animate", args=[[str(h)], {"mode": "immediate", "frame": {"duration": 0}}]) for h in (7, 30, 90)])])
            interactive(config, "05_composite_score_surface", fig)
        elif group == "temporal":
            still(config, "06_temporal_validity", viz.temporal_plot)
            still(config, "06_temporal_leakage_comparison", viz.leakage_plot)
            days = [1, 10, 14, 15, 20, 29, 30, 40, 45, 50]
            movie(config, "06_memory_versioning", lambda i: viz.temporal_plot(days[i]), len(days), 1.5)
        elif group == "consolidation":
            still(config, "07_memory_consolidation_graph", viz.consolidation_plot)
            movie(config, "07_episodic_to_semantic", lambda i: viz.consolidation_plot(i == 6, min(5, i+1)), 7, 1.2)
        elif group == "context":
            candidates = context_candidates(seed=config.seed)
            still(config, "08_context_selection_comparison", lambda: viz.context_plot(data=candidates))
            still(config, "08_token_budget_optimization", lambda: viz.utility_curve_plot(candidates))
            movie(config, "08_context_budget_animation", lambda i: viz.context_plot(20+int(i*280/(frames-1)), data=candidates), frames)
            rows = []
            candidates = context_candidates(seed=config.seed)
            for budget in (40, 80, 120, 160, 240, 320):
                for strategy in ("score", "density", "exact", "diversity"):
                    selected = select_context(candidates, budget, strategy, redundancy=.5).query("selected")
                    rows.append({"budget": budget, "strategy": strategy, "utility": selected.score.sum(),
                                 "tokens": selected.token_count.sum(), "selected_ids": ";".join(selected.memory_id),
                                 "duplicate_groups": len(selected)-selected.group.nunique()})
            pd.DataFrame(rows).to_csv(config.path("metrics", "08_context_selection.csv"), index=False)
        elif group == "isolation":
            still(config, "09_memory_security_pipeline", viz.isolation_plot)
            movie(config, "09_memory_isolation", lambda i: viz.isolation_plot(i >= 2), 5, 1.2)
            movie(config, "09_memory_poisoning_feedback", viz.poisoning_plot, 5, 1.2)
        elif group == "evaluation":
            sizes = (32, 100, 500) if config.quick else (32, 100, 1000, 10000)
            measured = pd.concat([evaluate(size, config.seed) for size in sizes], ignore_index=True)
            measured.to_csv(config.path("metrics", "10_evaluation_results.csv"), index=False)
            query_table().to_csv(config.path("metrics", "10_labeled_queries.csv"), index=False)
            fixture(max(sizes), config.seed).table().to_csv(config.path("metrics", "10_synthetic_memories.csv"), index=False)
            latency = latency_study(sizes, 3 if config.quick else 7, config.seed)
            latency.to_csv(config.path("metrics", "10_latency_repeats.csv"), index=False)
            aggregated = summary(measured[measured["size"] == sizes[0]])
            aggregated.to_csv(config.path("metrics", "10_strategy_summary.csv"), index=False)
            still(config, "10_retrieval_strategy_comparison", lambda: viz.metric_plot(aggregated))
            still(config, "10_memory_evaluation_heatmap", lambda: viz.metric_plot(aggregated, True))
            still(config, "10_retrieval_latency", lambda: viz.latency_plot(latency))
            curves = []
            for k in (1, 2, 3, 5, 8):
                data = summary(evaluate(seed=config.seed, k=k))
                data["k"] = k
                curves.append(data)
            curves = pd.concat(curves, ignore_index=True)
            curves.to_csv(config.path("metrics", "10_precision_recall_at_k.csv"), index=False)
            def pr_plot():
                fig = viz.figure("10 / More retrieved memories can change precision and recall", "Actual synthetic output; precision denominator is the number actually returned, not a fixed K.")
                ax = fig.add_subplot(111)
                for strategy in (STRATEGIES[1], STRATEGIES[4], STRATEGIES[5]):
                    rows = curves[curves.strategy == strategy]
                    ax.plot(rows.k, rows.recall, marker="o", label=strategy + " recall")
                    ax.plot(rows.k, rows.precision, ls="--", label=strategy + " precision")
                ax.set(xlabel="Requested top-K", ylabel="Mean metric", ylim=(0, 1.05))
                ax.legend(fontsize=8)
                return fig
            still(config, "10_precision_recall_at_k", pr_plot)
            sensitivity = []
            for half in (1, 7, 30, 90, 365):
                for weight in (.2, .6, .9):
                    rows = evaluate(seed=config.seed, half_life=half, weights=(weight, 1-weight, 0, 0))
                    row = summary(rows)
                    value = row[row.strategy == STRATEGIES[4]].iloc[0]
                    sensitivity.append({"half_life": half, "similarity_weight": weight,
                                        "recall": value.recall, "ndcg": value.ndcg})
            sensitivity = pd.DataFrame(sensitivity)
            sensitivity.to_csv(config.path("metrics", "10_ranking_sensitivity.csv"), index=False)
            def sensitivity_plot():
                fig = viz.figure("10 / Sensitivity is descriptive, not held-out tuning", "Fixed defaults; held-out query results are not used to choose parameters. Flat curves are a valid observed outcome.")
                ax = fig.add_subplot(111)
                for weight, rows in sensitivity.groupby("similarity_weight"):
                    ax.plot(rows.half_life, rows.ndcg, marker="o", label=f"relevance weight={weight}")
                ax.set(xscale="log", xlabel="Half-life (days, log scale)", ylabel="Mean nDCG", ylim=(0, 1.05))
                ax.legend()
                return fig
            still(config, "10_ranking_sensitivity", sensitivity_plot)
            results["strategy_summary"] = json.loads(aggregated.to_json(orient="records"))
            results["latency_summary"] = latency.groupby("size").latency_ms.agg(["median", "min", "max"]).to_dict(orient="index")
            results["evaluation_rows"] = len(measured)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "synthetic": True,
                "quick": config.quick, "seed": config.seed, "groups": groups,
                "hypothesis": "Hard eligibility filters constrain synthetic retrieval independently of ranking weights; exact additive packing bounds greedy utility.",
                "configuration": {"current_day": NOW, "k": 3, "budget": 80, "weights": [.6, .2, .1, .1], "half_life": 30},
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                             "sklearn": sklearn.__version__, "plotly": plotly.__version__, "pillow": PIL.__version__},
                "environment": {"platform": platform.platform(), "processor": platform.processor(),
                                "logical_cpus": os.cpu_count(), "timing": "perf_counter wall time; includes TF-IDF refit; one warm-up per size"},
                "results": results, "interpretation_status": "candidate; author review required",
                "limitations": "Constructed labels, caller-supplied identity, synthetic token costs; no LLM accuracy or production capacity evidence.",
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")},
                "artifacts": {str(p.relative_to(config.output)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(config.output.rglob("*")) if p.is_file()}}
    config.path("", "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--experiment", choices=GROUPS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "outputs" / datetime.now(timezone.utc).strftime("visual-%Y%m%dT%H%M%S%fZ")
    manifest = generate(Config(output, args.quick, args.seed), (args.experiment,) if args.experiment else GROUPS)
    print(json.dumps({"output": str(output), "groups": manifest["groups"], "artifacts": len(manifest["artifacts"])}))


if __name__ == "__main__":
    main()
