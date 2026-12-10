"""Shared Plotly charts for the dashboard and local exports."""

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from .experiments import STATUS_ORDER, coverage_metrics, dependency_graph, parity_metrics
from .simulation import FEATURES, HOUR, FeatureHistory


INK = "#18304a"
BLUE = "#235c9f"
GREEN = "#007c65"
ORANGE = "#af5811"
RED = "#b83248"
GRAY = "#606e7e"
VIOLET = "#694b9a"
PAPER = "#f4f7fb"
COLORS = [BLUE, ORANGE, RED, GREEN, VIOLET, GRAY]
STATUS_COLORS = dict(zip(STATUS_ORDER, [GREEN, ORANGE, RED, "#b9c2ce", GRAY, VIOLET]))
ARCH_NODES = {
    "Raw events": (0, 1), "Feature computation": (1, 1), "Offline history": (2, 1),
    "Materialize": (3, 1), "Online snapshot": (4, 1), "Online inference": (5, 1),
    "Historical join": (3, 2), "Model training": (5, 2), "Feature registry": (1, 0),
}
ARCH_EDGES = (("Raw events", "Feature computation"), ("Feature computation", "Offline history"),
              ("Offline history", "Materialize"), ("Materialize", "Online snapshot"),
              ("Online snapshot", "Online inference"), ("Offline history", "Historical join"),
              ("Historical join", "Model training"), ("Feature registry", "Feature computation"),
              ("Feature registry", "Historical join"))


def style(fig: go.Figure, title: str, *, x: str = "", y: str = "", height: int = 500) -> go.Figure:
    fig.update_layout(template="none", height=height, title={"text": title, "x": .035, "xanchor": "left"},
                      font={"family": "Segoe UI, Arial, sans-serif", "color": INK, "size": 13},
                      paper_bgcolor=PAPER, plot_bgcolor="#ffffff", colorway=COLORS,
                      margin=dict(l=65, r=28, t=70, b=90),
                      legend=dict(orientation="h", y=-.22, x=0), hovermode="closest")
    fig.update_xaxes(gridcolor="#dce5ed", zeroline=False)
    fig.update_yaxes(gridcolor="#dce5ed", zeroline=False)
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


def graph_chart(nodes: dict, edges, selected: set[str], title: str, emphasis: str = GREEN) -> go.Figure:
    fig = go.Figure()
    for source, target in edges:
        x0, y0 = nodes[source]
        x1, y1 = nodes[target]
        color = emphasis if source in selected and target in selected else "#8b9bb0"
        if source == "Feature registry":
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(dash="dash", color=color),
                                     showlegend=False, hoverinfo="skip"))
            continue
        fig.add_annotation(x=x1 - .1, y=y1, ax=x0 + .1, ay=y0, showarrow=True,
                           xref="x", yref="y", axref="x", ayref="y", arrowcolor=color,
                           arrowsize=1.1, arrowwidth=1.5, arrowhead=3, standoff=5, startstandoff=4)
    labels = list(nodes)
    fig.add_trace(go.Scatter(x=[nodes[node][0] for node in labels], y=[nodes[node][1] for node in labels],
                             mode="markers+text", text=labels, textposition="top center", hovertext=labels,
                             hovertemplate="%{hovertext}<extra></extra>", showlegend=False,
                             marker=dict(size=21, color=[emphasis if node in selected else BLUE for node in labels],
                                         symbol=["diamond" if node in selected else "circle" for node in labels],
                                         line=dict(width=2, color="white"))))
    style(fig, title, height=470)
    fig.update_xaxes(visible=False, range=[-.5, max(x for x, _ in nodes.values()) + .5])
    fig.update_yaxes(visible=False, range=[min(y for _, y in nodes.values()) - .55, max(y for _, y in nodes.values()) + .6])
    return fig


def architecture_chart(mode: str) -> go.Figure:
    highlight = {"Historical join", "Model training", "Offline history"} if mode == "Training" else {
        "Feature computation", "Materialize", "Online snapshot", "Online inference", "Offline history",
    }
    return graph_chart(ARCH_NODES, ARCH_EDGES, highlight, f"{mode} path through the feature store")


def point_chart(history: FeatureHistory, entity: str, feature: str, cutoff: pd.Timestamp, ttl_hours: int,
                respect_availability: bool) -> tuple[go.Figure, dict]:
    history_frame = history.records(entity, "v1")
    frame = history_frame[(history_frame["event_time"] >= cutoff - 72 * HOUR) &
                          (history_frame["event_time"] <= cutoff + 48 * HOUR)]
    selection = history.inspect(entity, cutoff, ttl_hours * HOUR, respect_availability=respect_availability)
    naive = history_frame.loc[~history_frame["source_failed"]].tail(1)
    fig = go.Figure()
    for name, condition, color, symbol in (
        ("Eligible", (frame["available_at"] <= cutoff) & (cutoff - frame["event_time"] <= ttl_hours * HOUR), GREEN, "circle"),
        ("Future", frame["event_time"] > cutoff, RED, "x"),
        ("Delayed", (frame["event_time"] <= cutoff) & (frame["available_at"] > cutoff), ORANGE, "diamond"),
        ("Expired", (cutoff - frame["event_time"] > ttl_hours * HOUR) & (frame["available_at"] <= cutoff), GRAY, "triangle-up"),
    ):
        rows = frame[condition & ~frame["source_failed"]]
        fig.add_trace(go.Scatter(x=rows["event_time"], y=rows[feature], mode="markers", name=name,
                                 marker=dict(color=color, symbol=symbol, size=11),
                                 customdata=rows["available_at"].astype(str).tolist(),
                                 hovertemplate="Event %{x}<br>Available %{customdata}<br>Value %{y}<extra>%{fullData.name}</extra>"))
    fig.add_trace(go.Scatter(x=frame["available_at"].where(~frame["source_failed"]), y=frame[feature],
                             mode="markers", name="Publication clock", marker=dict(color=BLUE, symbol="circle-open", size=10)))
    fig.add_vline(x=cutoff.to_pydatetime(), line_dash="dash", line_color=INK)
    row = selection.record
    if row is not None:
        fig.add_trace(go.Scatter(x=[row["event_time"]], y=[row[feature]], mode="markers", name="Selected",
                                 marker=dict(color=GREEN if row["available_at"] <= cutoff else RED,
                                             symbol="star", size=18, line=dict(color=INK, width=1))))
    style(fig, f"{entity} · {feature}", x="Event and publication time (UTC)", y=FEATURES[feature].unit)
    return fig, {"status": selection.status, "selected": None if row is None else row[feature],
                 "event_time": None if row is None else str(row["event_time"]),
                 "available_at": None if row is None else str(row["available_at"]),
                 "latest": None if naive.empty else naive.iloc[0][feature],
                 "latest_time": None if naive.empty else str(naive.iloc[0]["event_time"])}


def arrivals_chart(events: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[go.Figure, dict]:
    fig = go.Figure()
    future = events["event_time"] >= cutoff
    available = ~future & events["observed"] & (events["available_at"] <= cutoff)
    pending = ~future & events["observed"] & ~available
    missing = ~future & ~events["observed"]
    for mask, name, color, symbol in ((available, "Available", GREEN, "circle"), (pending, "Delayed", ORANGE, "diamond"),
                                       (future, "Future", RED, "x"), (missing, "Missing source", GRAY, "square-open")):
        rows = events.loc[mask]
        fig.add_trace(go.Scatter(x=rows["event_time"], y=rows["available_at"], name=name, mode="markers",
                                 marker=dict(color=color, symbol=symbol, size=8),
                                 customdata=rows["ingestion_time"].astype(str).tolist(),
                                 hovertemplate="Event %{x}<br>Ingested %{customdata}<br>Available %{y}<extra>%{fullData.name}</extra>"))
    ends = [cutoff - HOUR, cutoff + HOUR] if events.empty else [events["event_time"].min(), events["event_time"].max()]
    fig.add_trace(go.Scatter(x=ends, y=ends, mode="lines", line=dict(dash="dot", color=GRAY), name="Immediate availability"))
    fig.add_hline(y=cutoff.to_pydatetime(), line_dash="dash", line_color=INK)
    fig.add_vline(x=cutoff.to_pydatetime(), line_dash="dash", line_color=INK)
    past_count = int((~future).sum())
    stats = {"available": int(available.sum()), "delayed": int(pending.sum()), "missing": int(missing.sum()),
             "future": int(future.sum()), "past": past_count, "coverage": float(available.sum() / past_count) if past_count else np.nan,
             "event_time_only": int((~future & events["observed"]).sum())}
    return style(fig, "Event time does not imply availability", x="Event time (UTC)", y="Availability (UTC)"), stats


def parity_chart(pairs: pd.DataFrame, case: str, tolerance: float, cohorts: dict) -> go.Figure:
    metrics = parity_metrics(pairs, tolerance)
    fig = make_subplots(rows=2, cols=3, subplot_titles=("Aligned pairs", "Value distributions", "Residuals",
                         "Mean absolute discrepancy by day", "Population drift · same transform", "Match and mismatch rates"))
    both = pairs.dropna(subset=["offline", "online"])
    fig.add_trace(go.Scatter(x=both["offline"], y=both["online"], mode="markers", marker=dict(size=5, opacity=.36),
                             name="Online vs offline"), row=1, col=1)
    ends = [float(both[["offline", "online"]].min().min()), float(both[["offline", "online"]].max().max())]
    fig.add_trace(go.Scatter(x=ends, y=ends, mode="lines", line=dict(dash="dash", color=GRAY), name="Identity"), row=1, col=1)
    for column, color in (("offline", BLUE), ("online", ORANGE)):
        fig.add_trace(go.Histogram(x=pairs[column].dropna(), name=column, opacity=.58, marker_color=color,
                                   histnorm="probability density"), row=1, col=2)
    delta = both["online"] - both["offline"]
    fig.add_trace(go.Histogram(x=delta, marker_color=ORANGE, showlegend=False), row=1, col=3)
    discrepancy = delta.abs().groupby(both["prediction_time"]).mean()
    fig.add_trace(go.Scatter(x=discrepancy.index, y=discrepancy.values, name="Daily MAE"), row=2, col=1)
    for (name, values), color in zip(cohorts.items(), (BLUE, VIOLET)):
        fig.add_trace(go.Histogram(x=values, name=name, opacity=.58, marker_color=color,
                                   histnorm="probability density"), row=2, col=2)
    names = ["Exact", "Tolerance", "Missing", "Version"]
    fig.add_trace(go.Bar(x=names, y=[metrics[k] for k in ("exact_match", "tolerance_match", "missing_mismatch", "version_mismatch")],
                         marker_color=[GREEN, GREEN, ORANGE, RED], showlegend=False), row=2, col=3)
    fig.update_yaxes(tickformat=".0%", range=[0, 1], row=2, col=3)
    fig.update_xaxes(title_text="Offline feature", row=1, col=1)
    fig.update_yaxes(title_text="Online feature", row=1, col=1)
    fig.update_xaxes(title_text="Online minus offline", row=1, col=3)
    fig.update_layout(barmode="overlay")
    return style(fig, f"Training–serving parity · {case}", height=685)


def freshness_chart(strategies: dict, threshold: int, *, stop: int | None = None) -> go.Figure:
    fig = go.Figure()
    for (name, (reads, jobs)), color in zip(strategies.items(), COLORS):
        shown = reads.iloc[:stop]
        at_publish = shown["minute"].eq(shown["publication"])
        plotted = shown[shown["minute"].mod(5).eq(0) | at_publish | at_publish.shift(-1, fill_value=False)]
        fig.add_trace(go.Scatter(x=plotted["minute"], y=plotted["age"], name=name, mode="lines", line=dict(color=color),
                                 customdata=plotted[["publication_age", "materialization_lag"]].to_numpy(),
                                 hovertemplate="Minute %{x}<br>Event age %{y} min<br>Since publication %{customdata[0]} min"
                                               "<br>Materialization lag %{customdata[1]} min<extra>%{fullData.name}</extra>"))
        if name in ("Delayed publish", "Failed jobs"):
            updates = jobs[(jobs["outcome"] == "Published") & (jobs["publication"] < len(shown))]
            fig.add_trace(go.Scatter(x=updates["publication"], y=updates["publication"] - updates["effective"],
                                     mode="markers", marker=dict(color=color, size=6, symbol="circle-open"),
                                     name=f"{name} publications"))
            failed = jobs[(jobs["outcome"] == "Failed") & (jobs["cutoff"] < len(shown))]["cutoff"]
            if not failed.empty:
                fig.add_trace(go.Scatter(x=failed, y=[threshold] * len(failed), mode="markers", name="Failed update",
                                         marker=dict(color=RED, symbol="x", size=10)))
    fig.add_hline(y=threshold, line_dash="dash", line_color=RED, annotation_text="Age limit")
    return style(fig, "Event age between publications", x="Virtual minute", y="Feature age (minutes)")


def surface_chart(grid: dict, threshold: int, view: str = "Surface") -> go.Figure:
    intervals, delays = grid["intervals"], grid["delays"]
    rates = np.asarray(grid["rates"][threshold])
    mean = view == "Mean age"
    z = np.asarray(grid["mean_age"]) if mean else rates
    jobs = np.broadcast_to(np.round(1440 / np.asarray(intervals), 2), z.shape)
    details = np.dstack([jobs, grid["missing"]])
    hover = ("Refresh %{x} min<br>Ingestion %{y} min<br>" + ("Mean age %{z:.1f} min" if mean else "Stale %{z:.1%}") +
             "<br>~%{customdata[0]:.1f} jobs/day<br>Missing %{customdata[1]:.1%}<extra></extra>")
    title = "Mean feature age (min)" if mean else "Stale among present reads"
    colorbar = dict(title=title, tickformat=None if mean else ".0%")
    if view == "Contour":
        fig = go.Figure(go.Contour(x=intervals, y=delays, z=z, customdata=details, hovertemplate=hover, colorscale="Viridis",
                                   zmin=0, zmax=1, colorbar=colorbar))
        return style(fig, f"Freshness contour · limit {threshold} min", x="Refresh interval (min)", y="Ingestion delay (min)")
    fig = go.Figure(go.Surface(x=intervals, y=delays, z=z, customdata=details, hovertemplate=hover, colorscale="Viridis",
                               cmin=0, cmax=None if mean else 1, colorbar=colorbar))
    style(fig, f"Freshness vs. refresh cadence · limit {threshold} min", height=620)
    fig.update_layout(uirevision="surface", scene=dict(xaxis_title="Refresh (min)", yaxis_title="Ingestion (min)",
                      zaxis=dict(title=title, tickformat=None if mean else ".0%", range=None if mean else [0, 1]),
                      camera=dict(eye=dict(x=1.55, y=-1.6, z=.85))))
    return fig


def availability_chart(rows: pd.DataFrame, ttl: int) -> go.Figure:
    status = rows.pivot(index="entity_id", columns="prediction_time", values="status")
    codes = status.apply(lambda column: column.map({name: i for i, name in enumerate(STATUS_ORDER)}))
    scale = [(edge / len(STATUS_ORDER), STATUS_COLORS[name]) for i, name in enumerate(STATUS_ORDER) for edge in (i, i + 1)]
    metrics = coverage_metrics(rows)
    fig = go.Figure(go.Heatmap(x=status.columns, y=status.index, z=codes.to_numpy(), text=status.to_numpy(),
                               zmin=-.5, zmax=len(STATUS_ORDER) - .5, colorscale=scale, xgap=2, ygap=2,
                               colorbar=dict(tickvals=list(range(len(STATUS_ORDER))), ticktext=list(STATUS_ORDER)),
                               hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>"))
    return style(fig, f"TTL {ttl} h · valid coverage {metrics['valid_coverage']:.1%}", x="Prediction time (UTC)", y="Customer")


def dependency_layout(graph: nx.DiGraph) -> dict:
    layers = list(nx.topological_generations(graph))
    return {node: (i, (len(layer) - 1) / 2 - j) for i, layer in enumerate(layers) for j, node in enumerate(layer)}


def dependency_chart(stage: str) -> tuple[go.Figure, dict]:
    graph, affected = dependency_graph(stage)
    direct = list(graph.successors("Activity v1"))
    consumers = [node for node in nx.descendants(graph, "Activity v1") if graph.out_degree(node) == 0]
    changed = [node for node in affected if graph.out_degree(node) == 0]
    return graph_chart(dependency_layout(graph), graph.edges, affected, stage,
                       RED if stage == "Breaking edit" else GREEN), {
        "direct_groups": len(direct), "v1_consumers": len(consumers), "affected_consumers": sorted(changed),
    }


def model_chart(summary: pd.DataFrame, scores: pd.DataFrame, context: dict) -> go.Figure:
    fig = make_subplots(rows=3, cols=2, subplot_titles=("ROC curves", "Precision–recall curves", "Predicted probabilities",
                         "Threshold and ranking metrics", "Confusion counts at 0.50", "Data split · UTC"))
    for name, color in zip(summary["scenario"], COLORS):
        x, y, _ = roc_curve(scores["target"], scores[name])
        p, r, _ = precision_recall_curve(scores["target"], scores[name])
        fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color)), row=1, col=1)
        fig.add_trace(go.Scatter(x=r, y=p, name=name, showlegend=False, line=dict(color=color)), row=1, col=2)
        fig.add_trace(go.Histogram(x=scores[name], name=name, showlegend=False, opacity=.50, marker_color=color,
                                   histnorm="probability"), row=2, col=1)
        row = summary.loc[summary["scenario"] == name].iloc[0]
        fig.add_trace(go.Bar(x=["ROC-AUC", "AP", "Precision", "Recall", "F1", "Brier"],
                             y=row[["roc_auc", "average_precision", "precision", "recall", "f1", "brier"]],
                             marker_color=color, name=name, showlegend=False, offsetgroup=name), row=2, col=2)
    cells = summary[["tn", "fp", "fn", "tp"]].to_numpy()
    fig.add_trace(go.Heatmap(x=["TN", "FP", "FN", "TP"], y=summary["scenario"], z=cells, text=cells,
                             texttemplate="%{text}", colorscale="Blues", showscale=False), row=3, col=1)
    for name, start, end, color in (("Train decisions", "train_start", "train_end", BLUE),
                                     ("Horizon gap", "train_end", "test_start", GRAY),
                                     ("Held-out decisions", "test_start", "test_end", GREEN)):
        fig.add_trace(go.Scatter(x=[context[start], context[end]], y=[name, name], mode="lines+markers", line=dict(color=color, width=8),
                                 showlegend=False), row=3, col=2)
    fig.add_hline(y=context["test_prevalence"], line_dash="dot", row=1, col=2)
    fig.update_xaxes(title_text="False-positive rate", row=1, col=1)
    fig.update_yaxes(title_text="True-positive rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_layout(barmode="overlay")
    return style(fig, "Temporal evaluation on identical held-out targets", height=880)
