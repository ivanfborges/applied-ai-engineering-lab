"""Render the ten visual experiments to bounded GIFs, PNGs and offline HTML."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from . import charts as chart
from .experiments import (PARITY_CASES, STATUS_ORDER, arrival_history, arrival_window, availability, coverage_metrics, dependency_graph,
                          drift_cohorts, freshness_grid, freshness_metrics, freshness_replay,
                          freshness_strategies, parity_fixture, parity_metrics, parity_pairs, retrieval_trace)
from .model_eval import evaluate, prepare_evaluation
from .offline import point_in_time_html, switchable_html
from .simulation import DAY, HOUR, START, Config, Dataset, FeatureHistory, with_arrival_clocks


@dataclass(frozen=True)
class RenderOptions:
    frames: int
    fps: int
    dpi: int


@dataclass(frozen=True)
class Gallery:
    path: Path
    config: Config
    data: Dataset
    history: FeatureHistory
    render: RenderOptions

    @property
    def entities(self) -> list[str]:
        return self.data.accounts["entity_id"].tolist()


def _canvas(size=(9, 5)):
    fig = plt.figure(figsize=size, facecolor=chart.PAPER)
    fig.subplots_adjust(left=.12, right=.95, bottom=.20, top=.76, hspace=.55, wspace=.32)
    return fig


def _title(fig, title: str, subtitle: str):
    fig.text(.075, .955, title, color=chart.INK, fontsize=19, weight="bold", va="top")
    fig.text(.075, .882, subtitle, color=chart.GRAY, fontsize=9.5, va="top")


def _decorate(ax, xlabel: str = "", ylabel: str = ""):
    ax.set(xlabel=xlabel, ylabel=ylabel, facecolor="white")
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=chart.INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _png(fig, gallery: Gallery, filename: str):
    try:
        fig.savefig(gallery.path / filename, dpi=gallery.render.dpi)
    finally:
        plt.close(fig)


def _gif(fig, gallery: Gallery, filename: str, draw, frames: int | None = None):
    try:
        animation = FuncAnimation(fig, draw, frames=frames or gallery.render.frames, cache_frame_data=False)
        animation.save(gallery.path / filename, writer=PillowWriter(fps=gallery.render.fps), dpi=gallery.render.dpi)
    finally:
        plt.close(fig)


def _diagram(ax, nodes: dict, edges, highlighted: set[str], *, emphasis=chart.GREEN):
    ax.axis("off")
    ax.set(xlim=(-.55, max(x for x, _ in nodes.values()) + .57),
           ylim=(min(y for _, y in nodes.values()) - .55, max(y for _, y in nodes.values()) + .5))
    for source, target in edges:
        a, b = nodes[source], nodes[target]
        color = emphasis if source in highlighted and target in highlighted else "#8195ab"
        dashed = source == "Feature registry"
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-" if dashed else "->", color=color,
                    linestyle="--" if dashed else "-", shrinkA=25, shrinkB=27, lw=1.35))
    for label, (x, y) in nodes.items():
        active = label in highlighted
        words = label.rsplit(" ", 1)
        ax.add_patch(FancyBboxPatch((x - .39, y - .23), .78, .46, boxstyle="round,pad=.03",
                     facecolor=emphasis if active else "white", edgecolor=emphasis if active else "#a9b8cb", zorder=3))
        ax.text(x, y, "\n".join(words), ha="center", va="center", color="white" if active else chart.INK,
                fontsize=8.5, weight="bold", zorder=4)


def architecture(g: Gallery) -> dict:
    cutoff = START + 6 * DAY
    received = g.data.events[g.data.events["available_at"].le(cutoff) & g.data.events["observed"]]
    records = g.history.rows.loc[lambda rows: rows["version"].eq("v1") & ~rows["source_failed"] & rows["available_at"].le(cutoff)]
    snapshot = g.history.materialize(cutoff, cutoff + HOUR, g.config.ttl_hours * HOUR)
    label_rows = g.data.requests[g.data.requests["prediction_time"].le(cutoff)]
    training = ("Raw events", "Feature computation", "Offline history", "Historical join", "Model training")
    serving = ("Raw events", "Feature computation", "Offline history", "Materialize", "Online snapshot", "Online inference")
    streaming_updates = received["available_at"].ge(cutoff - HOUR / 2).sum()
    captions = [f"{len(received):,} source observations have arrived", "Batch jobs build time-stamped aggregations",
                f"{len(records):,} published v1 historical records", f"{len(label_rows):,} entity/time requests build the training join",
                "Model fitting consumes the joined rows", f"A 30 min streaming-like slice delivers {streaming_updates} new observations",
                "Materialization reads source state at the job cutoff", f"{len(snapshot.records)} entity keys copied into a snapshot",
                "Inference reads only after snapshot publication"]
    highlights = [{training[0]}, set(training[:2]), set(training[:3]), set(training[:4]), set(training),
                  set(serving[:2]), set(serving[:4]), set(serving[:5]), set(serving)]
    for animate in (False, True):
        fig = _canvas()
        _title(fig, "From transaction to model input", f"Synthetic replay · {cutoff:%d %b %Y %H:%M} UTC · metadata follows dashed paths")
        ax = fig.add_subplot()
        footer = fig.text(.075, .055, "", fontsize=10, color=chart.INK)

        def draw(i):
            step = min(len(highlights) - 1, i * len(highlights) // g.render.frames)
            ax.clear()
            selected = highlights[step] if animate else {"Offline history", "Online snapshot", "Historical join"}
            _diagram(ax, chart.ARCH_NODES, chart.ARCH_EDGES, selected)
            footer.set_text(captions[step] if animate else "Training joins an entity and time. Online inference reads one published value per entity.")

        if animate:
            _gif(fig, g, "01_feature_store_architecture.gif", draw)
        else:
            draw(0)
            _png(fig, g, "01_feature_store_architecture.png")
    return {"source_observations": len(received), "history_records": len(records), "updates_last_30_min": streaming_updates,
            "online_keys": len(snapshot.records), "training_requests": len(label_rows)}


def pit_cutoffs(frames: int) -> pd.DatetimeIndex:
    return pd.date_range(START + DAY + HOUR / 4, START + 8 * DAY + HOUR / 4, periods=frames)


def point_in_time(g: Gallery) -> dict:
    entities = g.entities[:3]
    cutoffs = pit_cutoffs(g.render.frames)
    ttl = g.config.ttl_hours * HOUR
    point_in_time_html(g.path / "02_point_in_time_join.html", g.history, entities, cutoffs, g.config.ttl_hours)
    frame_data = {entity: g.history.records(entity, "v1") for entity in entities}
    anchor = cutoffs[len(cutoffs) // 2]
    results = {}
    for entity in entities:
        good = g.history.inspect(entity, anchor, ttl).record
        available_rows = frame_data[entity].loc[lambda frame: ~frame["source_failed"]]
        naive = None if available_rows.empty else available_rows.iloc[-1]
        results[entity] = {"selected_count_7d": None if good is None else good["count_7d"],
                           "selected_at": None if good is None else good["event_time"],
                           "naive_count_7d": None if naive is None else naive["count_7d"],
                           "naive_at": None if naive is None else naive["event_time"]}
    for animate in (False, True):
        fig = _canvas((9.2, 5.1))
        _title(fig, "Which record was knowable?", "Synthetic 7-day transaction counts · ● eligible   × future   ◇ delayed   △ expired   ☆ selected")
        ax = fig.add_subplot()
        footers = [fig.text(x, .061, "", color=chart.INK, fontsize=8.5) for x in (.075, .385, .695)]
        cutoff_text = fig.text(.075, .823, "", color=chart.INK, fontsize=9, weight="bold")

        def draw(i):
            cutoff = cutoffs[i]
            ax.clear()
            for lane, (entity, history) in enumerate(frame_data.items()):
                visible = history[(history["event_time"].between(cutoffs[0] - DAY, cutoffs[-1] + DAY)) & ~history["source_failed"]]
                for row in visible.itertuples(index=False):
                    if row.event_time > cutoff:
                        color, symbol = chart.RED, "x"
                    elif row.available_at > cutoff:
                        color, symbol = chart.ORANGE, "D"
                    elif cutoff - row.event_time > ttl:
                        color, symbol = chart.GRAY, "^"
                    else:
                        color, symbol = chart.GREEN, "o"
                    ax.plot([row.event_time, row.available_at], [lane, lane + .18], lw=.65, color=chart.BLUE, alpha=.5)
                    ax.scatter(row.available_at, lane + .18, facecolors="none", edgecolors=chart.BLUE, s=10)
                    ax.scatter(row.event_time, lane, c=color, marker=symbol, s=29, zorder=4)
                record = g.history.inspect(entity, cutoff, ttl).record
                selection = "missing"
                if record is not None:
                    ax.scatter(record["event_time"], lane, marker="*", s=152, c=chart.GREEN, edgecolors=chart.INK, zorder=5)
                    selection = f"{record['count_7d']} ({record['event_time']:%d %b %H:%M})"
                naive = results[entity]
                future = f"{naive['naive_count_7d']} ({naive['naive_at']:%d %b})" if naive["naive_at"] is not None else "missing"
                footers[lane].set_text(f"{entity}  ·  selected {selection}\nLatest overall {future}")
            ax.axvline(cutoff, linestyle="--", color=chart.INK)
            ax.set(yticks=list(range(len(entities))), yticklabels=entities, ylim=(-.35, len(entities) - .48),
                   xlim=(cutoffs[0] - DAY * 1.15, cutoffs[-1] + DAY * 1.15))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            _decorate(ax, "Event time (UTC) · blue open dot indicates availability", "Customer")
            cutoff_text.set_text(f"Prediction {cutoff:%d %b %H:%M} UTC  ·  inclusive TTL {g.config.ttl_hours} h")

        if animate:
            _gif(fig, g, "02_point_in_time_join.gif", draw)
        else:
            draw(len(cutoffs) // 2)
            _png(fig, g, "02_point_in_time_join.png")
    return {"prediction_time": anchor, "comparisons": results}


def arrivals(g: Gallery) -> dict:
    events = arrival_window(g.data)
    multipliers = [0, 1, 2, 4]
    cutoff_hours = [60, 72, 84, 96, 108]
    figures = {}
    results = {}
    for delay in multipliers:
        source = with_arrival_clocks(events, g.config, delay)
        entity, history = arrival_history(g.data, g.config, delay)
        for hour in cutoff_hours:
            cutoff = START + hour * HOUR
            figure, metrics = chart.arrivals_chart(source, cutoff)
            record = history.inspect(entity, cutoff, g.config.ttl_hours * HOUR).record
            count = None if record is None else record["count_24h"]
            metrics["historical_count_24h"] = count
            metrics["feature_entity"] = entity
            coverage = f"{metrics['coverage']:.1%} raw coverage" if metrics["past"] else "no past events"
            figures[f"{delay}|{hour}"] = (figure, f"{metrics['available']} available · {metrics['delayed']} delayed · "
                                         f"{metrics['missing']} missing source · {coverage}\n"
                                         f"Customer {entity} historical 24-hour count {count if count is not None else 'missing'}")
            if hour == 84:
                results[str(delay)] = metrics
    switchable_html(g.path / "03_late_arriving_events.html", "Three clocks for a transaction",
                    "Synthetic event time appears on the horizontal axis. Hover to see ingestion time. The diagonal is immediate availability.",
                    [("Ingestion delay multiplier", multipliers, 1), ("Cutoff (hours since Jan 1 UTC)", cutoff_hours, 84)], figures)
    fig = _canvas()
    _title(fig, "Event, ingestion and availability", "Synthetic raw events · segments span ingestion and processing time · dashed line marks the cutoff")
    fig.text(.075, .065, "● available     ◇ delayed     × future     □ missing source", color=chart.INK, fontsize=8.5)
    ax = fig.add_subplot()
    source = with_arrival_clocks(events, g.config).sort_values("event_time").iloc[::4].head(40)
    times = pd.date_range(START + 48 * HOUR, START + 120 * HOUR, periods=g.render.frames)

    def draw(i):
        ax.clear()
        cutoff = times[i]
        for lane, row in enumerate(source.itertuples(index=False)):
            color = chart.RED if row.event_time >= cutoff else chart.GRAY if not row.observed else chart.GREEN if row.available_at <= cutoff else chart.ORANGE
            ax.plot([row.event_time, row.available_at], [lane, lane], color=color, lw=1.6)
            marker = {chart.RED: "x", chart.GRAY: "s", chart.GREEN: "o", chart.ORANGE: "D"}[color]
            ax.scatter([row.event_time, row.ingestion_time, row.available_at], [lane] * 3, c=color, s=[15, 10, 21], marker=marker)
        ax.axvline(cutoff, color=chart.INK, linestyle="--")
        latest = times[-1] if source.empty else max(source["available_at"].max(), times[-1])
        ax.set(xlim=(START + 47 * HOUR, latest + HOUR), title=f"Prediction {cutoff:%d %b %H:%M} UTC")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        _decorate(ax, "UTC time", "Transaction index")

    _gif(fig, g, "03_late_arriving_events.gif", draw)
    return {"cutoff": START + 84 * HOUR, "coverage_by_delay_multiplier": results}


def skew(g: Gallery) -> dict:
    fixture = parity_fixture(g.data, g.history, g.config.ttl_hours)
    cohorts = drift_cohorts(g.data, fixture)
    figures = {}
    rows = []
    for case in PARITY_CASES:
        for severity in (0, .5, 1):
            pairs = parity_pairs(fixture, case, severity)
            metrics = parity_metrics(pairs, .25)
            figures[f"{case}|{severity:g}"] = (chart.parity_chart(pairs, case, .25, cohorts),
                    f"{metrics['both_present']} paired values · MAE {metrics['mae']:.3f} · RMSE {metrics['rmse']:.3f} · tolerance 0.25")
            if severity == 1:
                rows.append({"case": case, **metrics})
    switchable_html(g.path / "04_training_serving_skew.html", "Training–serving parity",
                    "Compare aligned rows. The separate population plot applies the same definition to customers with different activity rates.",
                    [("Scenario", list(PARITY_CASES), "Window"), ("Fraction exposed", ["0", "0.5", "1"], "1")], figures)
    pd.DataFrame(rows).to_csv(g.path / "parity_metrics.csv", index=False)
    fig = _canvas()
    _title(fig, "Which changes break feature parity?", "Synthetic comparisons · tolerance 0.25 on paired present rows; missing/version rates use all requests")
    ax = fig.add_subplot()
    metrics = pd.DataFrame(rows).set_index("case")
    x = np.arange(len(metrics))
    ax.bar(x - .27, metrics["tolerance_match"], width=.27, color=chart.GREEN, label="Within tolerance")
    ax.bar(x, metrics["missing_mismatch"], width=.27, color=chart.ORANGE, label="Missing mismatch")
    ax.bar(x + .27, metrics["version_mismatch"], width=.27, color=chart.RED, label="Version mismatch")
    ax.set(xticks=x, xticklabels=[name.replace(" ", "\n") for name in metrics.index], ylim=(0, 1.06))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=3, frameon=False, fontsize=8)
    _decorate(ax, ylabel="Fraction")
    _png(fig, g, "04_feature_parity_metrics.png")

    fig = _canvas()
    _title(fig, "Increasing aggregation-window skew", "Seven days offline, three days on the modified serving path · same customers and UTC cutoffs")
    ax = fig.add_subplot()
    footer = fig.text(.075, .058, "", fontsize=9, color=chart.INK)
    xmax = max(1, fixture["count"].max())

    def draw(i):
        ax.clear()
        rate = i / (g.render.frames - 1)
        pairs = parity_pairs(fixture, "Window", rate)
        metrics = parity_metrics(pairs, .25)
        ax.scatter(pairs["offline"], pairs["online"], s=11, alpha=.21, color=chart.ORANGE)
        ax.plot([0, xmax], [0, xmax], color=chart.BLUE, lw=1, linestyle="--", label="Identity")
        ax.set(xlim=(-1, xmax + 1), ylim=(-1, xmax + 1))
        _decorate(ax, "Offline count", "Serving count")
        footer.set_text(f"Exposure probability {rate:.0%}   ·   match {metrics['exact_match']:.1%}   ·   MAE {metrics['mae']:.2f}   ·   RMSE {metrics['rmse']:.2f}")

    _gif(fig, g, "04_training_serving_skew.gif", draw)
    return {"parity": rows, "cohort_means": {name: values.mean() for name, values in cohorts.items()}}


def freshness(g: Gallery) -> dict:
    interval = g.config.materialization_hours * 60
    delay = round(g.config.ingestion_hours * 60)
    threshold = 150
    period = max(1440, interval * 6)
    strategies = freshness_strategies(interval, delay, .25, g.config.seed, period=period)
    summary = {name: freshness_metrics(reads, jobs, threshold) for name, (reads, jobs) in strategies.items()}
    ideal, ideal_jobs = freshness_replay(interval, 0, source_interval=1, period=interval * 8)
    ideal_metrics = freshness_metrics(ideal, ideal_jobs, threshold)
    variants = {}
    for refresh in sorted({30, 60, 90, 120, interval}):
        options = freshness_strategies(refresh, delay, .25, g.config.seed, period=max(1440, refresh * 6))
        for limit in (90, 150, 210):
            variants[f"{refresh}|{limit}"] = (chart.freshness_chart(options, limit), "Stale rate is evaluated among reads with a published record. Failure markers show job cutoffs.")
    switchable_html(g.path / "05_feature_freshness.html", "Feature age between successful publications",
                    "All clocks are simulated in minutes. Hover to distinguish event age, time since publication, and lag after source availability.",
                    [("Batch interval (min)", sorted({30, 60, 90, 120, interval}), interval),
                     ("Age limit (min)", [90, 150, 210], threshold)], variants)

    def plot(ax, stop):
        for (name, (reads, jobs)), color in zip(strategies.items(), chart.COLORS):
            visible = reads.iloc[:stop]
            ax.plot(visible["minute"], visible["age"], label=name, lw=1.35, color=color)
            if name == "Failed jobs":
                failed = jobs.loc[jobs["outcome"].eq("Failed") & jobs["cutoff"].lt(stop), "cutoff"]
                ax.scatter(failed, [threshold] * len(failed), s=31, marker="x", color=chart.RED, zorder=5)
                updates = jobs[jobs["outcome"].eq("Published") & jobs["publication"].lt(stop)]
                ax.scatter(updates["publication"], updates["publication"] - updates["effective"], s=19,
                           edgecolors=color, facecolors="none", zorder=5)
        ax.axhspan(threshold, max_age, color=chart.RED, alpha=.08)
        ax.axhline(threshold, color=chart.RED, linestyle="--", linewidth=1)
        ax.set(xlim=(0, horizon), ylim=(0, max_age))
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=5, fontsize=7.5, frameon=False)
        _decorate(ax, "Virtual minute", "Age since feature event (min)")

    horizon = period
    observed_max = [reads["age"].iloc[:horizon].max() for reads, _ in strategies.values()]
    max_age = max([threshold + 30, *(age * 1.08 for age in observed_max if pd.notna(age))])
    for animate in (False, True):
        fig = _canvas()
        _title(fig, "Refreshing changes the age of served data", f"Synthetic one-minute reads · source delay {delay} min · ○ published · × failed job")
        ax = fig.add_subplot()
        footer = fig.text(.075, .04, "", color=chart.INK, fontsize=9)

        def draw(i):
            ax.clear()
            stop = round(horizon * (i + 1) / g.render.frames)
            plot(ax, stop)
            reads, jobs = strategies["Failed jobs"]
            observed = freshness_metrics(reads.iloc[:stop], jobs[jobs["cutoff"] < stop], threshold)
            stale = f"{observed['stale_rate']:.1%}" if observed["present_reads"] else "no published values"
            footer.set_text(f"Failed-job path through minute {stop}  ·  stale {stale}  ·  missing {observed['missing_rate']:.1%}")

        if animate:
            _gif(fig, g, "05_feature_freshness.gif", draw)
        else:
            draw(g.render.frames - 1)
            _png(fig, g, "05_materialization_comparison.png")
    return {"interval": interval, "delay": delay, "threshold": threshold, "window_minutes": period,
            "source_interval_minutes": 30, "failed_path_probability": .25, "ideal_half_interval": interval / 2,
            "ideal_empirical_age": ideal_metrics["mean_age"], "strategies": summary}


def surface(g: Gallery) -> dict:
    thresholds = [60, 120, 180, 240]
    grid = freshness_grid(list(range(30, 301, 30)), list(range(0, 181, 20)), thresholds, seed=g.config.seed, failure=.1)
    default = 120
    switchable_html(g.path / "06_freshness_tradeoff_3d.html", "Freshness trade-off surface",
                    "Each point replays one virtual day with the same minute-indexed failure draws. Jobs per day is a scheduling proxy.",
                    [("Freshness threshold (min)", thresholds, default), ("View", ["Surface", "Contour", "Mean age"], "Surface")],
                    {f"{limit}|{view}": (chart.surface_chart(grid, limit, view), "Age is measured from effective event time. Empty reads are counted separately.")
                     for limit in thresholds for view in ("Surface", "Contour", "Mean age")}, scroll_zoom=True)
    x, y = np.meshgrid(grid["intervals"], grid["delays"])
    z = np.asarray(grid["rates"][default])
    for animate in (False, True):
        fig = _canvas((9, 5.7))
        _title(fig, "A freshness budget constrains cadence", "Simulated stale rate among present reads · 120 min age limit · 10% job failure probability")
        ax = fig.add_subplot(projection="3d")
        ax.set_position([.11, .16, .78, .65])
        ax.set_box_aspect((1.2, 1, .8))
        ax.plot_surface(x, y, z, cmap="viridis", vmin=0, vmax=1, linewidth=.25, edgecolor="#3e596b", antialiased=True)
        ax.set(xlabel="Refresh interval (min)", ylabel="Ingestion delay (min)", zlabel="Stale fraction", zlim=(0, 1))
        ax.tick_params(labelsize=8)
        fig.text(.075, .055, "Each cell uses a one-day replay. Approximate refresh jobs/day = 1,440 ÷ interval.", color=chart.GRAY, fontsize=9)
        if animate:
            _gif(fig, g, "06_freshness_tradeoff_rotation.gif", lambda i: ax.view_init(elev=25, azim=-110 + 360 * i / g.render.frames))
        else:
            ax.view_init(elev=26, azim=-125)
            _png(fig, g, "06_freshness_tradeoff_surface.png")
    fig = _canvas()
    _title(fig, "Where does the stale rate accelerate?", "Simulated contour · same grid, failure draws and age limit as the 3D view")
    ax = fig.add_subplot()
    contour = ax.contourf(x, y, z, levels=np.linspace(0, 1, 11), cmap="viridis")
    fig.colorbar(contour, ax=ax, label="Stale fraction among present reads")
    _decorate(ax, "Refresh interval (min)", "Ingestion delay (min)")
    _png(fig, g, "06_freshness_contour.png")
    return {"thresholds": thresholds, "default_threshold": default, "failure_probability": .1, **grid}


def model(g: Gallery) -> dict:
    summary, scores, context = evaluate(prepare_evaluation(g.data, g.history, g.config.ttl_hours))
    summary.to_csv(g.path / "model_metrics.csv", index=False)
    scores.to_csv(g.path / "model_predictions.csv", index=False)
    switchable_html(g.path / "07_temporal_model_evaluation.html", "Temporal leakage and model evaluation",
                    "Synthetic next-day failed-transaction target. A fitted model uses valid history. B uses future rows, then is replayed with valid inputs. C reuses A with mismatched serving features.",
                    [], {"": (chart.model_chart(summary, scores, context),
                              f"{context['train_rows']:,} training rows · {context['test_rows']:,} held out · {context['test_prevalence']:.1%} held-out positive")})
    fig = _canvas((9, 5.6))
    _title(fig, "The same holdout, different feature evidence", "Synthetic next-day transaction failure · temporal split · threshold 0.50 for precision, recall and F1")
    ax = fig.add_subplot()
    metrics = [("roc_auc", "ROC-AUC"), ("average_precision", "Average precision"), ("f1", "F1")]
    bins = np.arange(len(summary))
    labels = ["A\nCorrect", "B\nFuture offline", "B\nValid replay", "C\nSkewed serving"]
    for i, ((metric, name), color) in enumerate(zip(metrics, [chart.BLUE, chart.GREEN, chart.ORANGE])):
        bars = ax.bar(bins + (i - 1) * .25, summary[metric], width=.23, color=color, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(xticks=bins, xticklabels=labels, ylim=(0, 1.08))
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.16), fontsize=9)
    _decorate(ax, ylabel="Holdout score")
    fig.text(.075, .043, f"{context['train_rows']:,} train · {context['test_rows']:,} test · {context['test_prevalence']:.1%} positives in holdout", fontsize=9, color=chart.GRAY)
    _png(fig, g, "07_temporal_leakage_model_comparison.png")
    for is_roc in (True, False):
        fig = _canvas()
        _title(fig, "ROC curves on a common holdout" if is_roc else "Precision–recall on a common holdout",
               "Synthetic model probabilities · future-information arm is intentionally invalid")
        ax = fig.add_subplot()
        for name, color in zip(summary["scenario"], chart.COLORS):
            if is_roc:
                x, y, _ = roc_curve(scores["target"], scores[name])
            else:
                y, x, _ = precision_recall_curve(scores["target"], scores[name])
            ax.plot(x, y, label=name, color=color, lw=2)
        if is_roc:
            ax.plot([0, 1], [0, 1], linestyle="--", color=chart.GRAY, lw=1, label="Random rank")
        else:
            ax.axhline(context["test_prevalence"], linestyle="--", color=chart.GRAY, lw=1, label="Positive prevalence")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=3, frameon=False, fontsize=7.5)
        _decorate(ax, "False-positive rate" if is_roc else "Recall", "True-positive rate" if is_roc else "Precision")
        _png(fig, g, "07_roc_curves.png" if is_roc else "07_precision_recall_curves.png")
    return {"evaluation": context, "metrics": summary.to_dict("records")}


def availability_views(g: Gallery) -> dict:
    entities = g.entities[:9]
    cutoffs = pd.date_range(START - 2 * HOUR, START + 59 * HOUR, periods=22)
    limits = sorted({1, 4, 8, 12, 18, 24, 36, 48, 72, g.config.ttl_hours})
    matrices = {ttl: availability(g.history, entities, cutoffs, ttl, g.config.freshness_hours) for ttl in limits}
    metrics = {ttl: coverage_metrics(rows) for ttl, rows in matrices.items()}
    switchable_html(g.path / "08_feature_availability_heatmap.html", "Which requests have a usable feature?",
                    "Synthetic entity/time requests. Hover to read a cell's status. Staleness begins above the configured target and expiry above TTL.",
                    [("TTL (hours)", limits, g.config.ttl_hours)],
                    {str(ttl): (chart.availability_chart(rows, ttl), f"{metrics[ttl]['requests']} requests · "
                                f"{metrics[ttl]['valid_coverage']:.1%} valid · {metrics[ttl]['stale_rate']:.1%} stale · "
                                f"{metrics[ttl]['expiration_rate']:.1%} expired") for ttl, rows in matrices.items()})
    fig = _canvas()
    _title(fig, "TTL controls what the reader can use", "Each cell is one synthetic customer–prediction pair · feature freshness and storage retention are separate policies")
    ax = fig.add_subplot()
    legend = "  •  ".join(f"{i + 1} {status}" for i, status in enumerate(STATUS_ORDER))
    fig.text(.075, .048, legend, color=chart.INK, fontsize=8)
    headline = fig.text(.075, .823, "", color=chart.INK, fontsize=10)
    colors = matplotlib.colors.ListedColormap([chart.STATUS_COLORS[key] for key in STATUS_ORDER])

    def draw(i):
        ax.clear()
        ttl = limits[min(len(limits) - 1, i * len(limits) // g.render.frames)]
        pivot = matrices[ttl].pivot(index="entity_id", columns="prediction_time", values="status")
        codes = pivot.apply(lambda col: col.map({key: j for j, key in enumerate(STATUS_ORDER)})).to_numpy(dtype=int)
        ax.imshow(codes, cmap=colors, vmin=-.5, vmax=len(STATUS_ORDER) - .5, aspect="auto", interpolation="nearest")
        for (r, c), code in np.ndenumerate(codes):
            ax.text(c, r, str(code + 1), color=chart.INK if code == 3 else "white", fontsize=6, ha="center", va="center")
        ticks = np.arange(0, len(cutoffs), 4)
        ax.set(yticks=np.arange(len(entities)), yticklabels=entities, xticks=ticks,
               xticklabels=[f"{cutoffs[t]:%d %b %H:%M}" for t in ticks], xlabel="Prediction time (UTC)")
        ax.tick_params(labelsize=7)
        headline.set_text(f"TTL {ttl} h · valid coverage {metrics[ttl]['valid_coverage']:.1%} · expiration {metrics[ttl]['expiration_rate']:.1%}")

    _gif(fig, g, "08_feature_ttl_simulation.gif", draw)
    fig = _canvas()
    _title(fig, "Coverage improves as expiry relaxes", "Same customer–time grid at every TTL · age averaged over the values still served")
    ax = fig.add_subplot()
    ax.plot(limits, [metrics[ttl]["availability_rate"] for ttl in limits], marker="o", color=chart.BLUE, label="All served")
    ax.plot(limits, [metrics[ttl]["valid_coverage"] for ttl in limits], marker="s", color=chart.GREEN, label="Fresh and valid")
    ax.plot(limits, [metrics[ttl]["expiration_rate"] for ttl in limits], marker="^", color=chart.ORANGE, label="Expired")
    age = ax.twinx()
    age.plot(limits, [metrics[ttl]["mean_age_hours"] for ttl in limits], marker="D", color=chart.VIOLET, label="Mean served age")
    age.set_ylabel("Mean served age (h)", color=chart.VIOLET)
    handles, labels = ax.get_legend_handles_labels()
    other, other_labels = age.get_legend_handles_labels()
    ax.legend(handles + other, labels + other_labels, loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=4,
              fontsize=8, frameon=False)
    _decorate(ax, "Retrieval TTL (h)", "Fraction of all requests")
    _png(fig, g, "08_ttl_coverage_tradeoff.png")
    return {"freshness_hours": g.config.freshness_hours, "ttl_metrics": metrics}


def reuse(g: Gallery) -> dict:
    stages = ["Baseline", "Breaking edit", "Versioned migration"]
    info = {}
    figures = {}
    for stage in stages:
        figure, metrics = chart.dependency_chart(stage)
        figures[stage] = (figure, f"Activity v1: {metrics['direct_groups']} direct groups · {metrics['v1_consumers']} transitive consumers · "
                          f"affected consumers {', '.join(metrics['affected_consumers']) or 'none'}")
        info[stage] = metrics
    switchable_html(g.path / "09_feature_dependency_graph.html", "Feature reuse and dependency changes",
                    "A graph edge means a declared dependency. Follow transitive paths from shared features to models and AI consumers.",
                    [("Contract change", stages, "Baseline")], figures)
    for animate in (False, True):
        fig = _canvas((11, 6))
        _title(fig, "A shared feature has downstream consumers", "Synthetic dependency graph · source → pipeline → version → feature group → consumer")
        ax = fig.add_subplot()
        footer = fig.text(.075, .05, "", color=chart.INK, fontsize=9)

        def draw(i):
            ax.clear()
            stage = stages[min(len(stages) - 1, i * len(stages) // g.render.frames)]
            graph, changed = dependency_graph(stage)
            _diagram(ax, chart.dependency_layout(graph), graph.edges, changed,
                     emphasis=chart.RED if stage == "Breaking edit" else chart.GREEN)
            affected = info[stage]["affected_consumers"]
            footer.set_text(f"{stage}  ·  {len(affected)} affected consumers  ·  " + (", ".join(affected) or "No contract change"))

        if animate:
            _gif(fig, g, "09_feature_versioning.gif", draw)
        else:
            draw(g.render.frames - 1)
            _png(fig, g, "09_feature_reuse.png")
    return info


def retrieval(g: Gallery) -> dict:
    entity = g.entities[0]
    cutoff = START + 6 * DAY
    trace = retrieval_trace(g.data, g.history, entity, cutoff, g.config.ttl_hours * HOUR)
    counts = trace["counts"]
    labels = ["Entity rows", "Event cutoff", "Available", "Within TTL", "Latest selected", "Online probe", "Raw entity rows"]
    values = [counts[key] for key in ("entity", "event_time", "availability", "ttl", "selected", "snapshot_probes", "raw_scanned")]
    for animate in (False, True):
        fig = _canvas()
        _title(fig, "What work does a feature read do?", f"Synthetic counts · {entity} · cutoff {cutoff:%d %b %H:%M} UTC · work units are rows or dictionary probes")
        ax = fig.add_subplot()
        footer = fig.text(.075, .045, "", color=chart.INK, fontsize=9)

        def draw(i):
            ax.clear()
            shown = min(len(values), (i * len(values) // g.render.frames) + 1)
            bars = ax.barh(labels, [value if j < shown else 0 for j, value in enumerate(values)],
                           color=[chart.BLUE] * 5 + [chart.GREEN, chart.ORANGE])
            ax.set_xlim(0, max(values) * 1.15)
            ax.invert_yaxis()
            ax.bar_label(bars, labels=[str(value) if j < shown else "" for j, value in enumerate(values)],
                         padding=4, fontsize=8)
            _decorate(ax, "Rows remaining after each filter, or work units for alternate paths")
            footer.set_text(f"7-day counts  ·  historical {trace['historical_count_7d']}  ·  published {trace['online_count_7d']}  ·  raw recompute {trace['raw_count_7d']}\n"
                            f"The raw table filter checked {trace['raw_rows_checked_for_entity']:,} event rows before finding this entity.")

        if animate:
            _gif(fig, g, "10_feature_retrieval_mechanics.gif", draw)
        else:
            draw(g.render.frames - 1)
            _png(fig, g, "10_retrieval_comparison.png")
    return trace


EXPERIMENTS = {
    "architecture": architecture, "point_in_time": point_in_time, "arrivals": arrivals,
    "skew": skew, "freshness": freshness, "surface": surface, "model": model,
    "availability": availability_views, "reuse": reuse, "retrieval": retrieval,
}
