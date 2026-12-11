"""Measured execution timelines, synthetic plots and offline analytical surfaces."""

import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap

from visual_data import (
    EXECUTION_MODES, RETRY_POLICIES, STAGES, execution_snapshot, inference_grid, little_law,
    mm1, queue_metrics, retry_bins, retry_delay, retry_metrics, simulate_queue, summarize_latency,
)
from visual_style import (
    BLUE, GRAY, GREEN, MUTED, ORANGE, PALETTE, PURPLE, RED, TEXT,
    figure, legend, style_axis, time_frames,
)


def concurrency(render, trials):
    end = max(row.finish_s for records in trials.values() for row in records)
    fig, axes = figure("Where do requests wait?", "Local perf_counter timestamps",
                       "Sleep stands in for I/O wait. The observed schedule does not characterize CPU or GPU inference.",
                       rows=2, cols=2, size=(10.9, 6.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.16, hspace=0.61, wspace=0.32)

    def draw(now):
        for ax, mode in zip(axes.flat, EXECUTION_MODES):
            ax.clear()
            style_axis(ax)
            records = trials[mode]
            for row in records:
                y = row.request + 1
                if now >= row.enqueued_s:
                    ax.barh(y, min(now, row.start_s) - row.enqueued_s, height=0.52, color=ORANGE)
                if now >= row.start_s:
                    ax.barh(y, min(now, row.finish_s) - row.start_s, left=row.start_s, height=0.52, color=BLUE)
                if now >= row.finish_s:
                    ax.plot(row.finish_s, y, "D", color=GREEN, markersize=3)
            completed, active, waiting = execution_snapshot(records, now)
            duration = max(row.finish_s for row in records)
            elapsed = min(now, duration)
            observed_rate = completed / elapsed if elapsed > 0 else 0
            ax.set(xlim=(0, end * 1.045), ylim=(0.5, len(records) + 0.5), ylabel="Request",
                   xlabel="Elapsed time (ms)")
            ax.set_title(mode, loc="left", pad=16, fontsize=11, color=TEXT)
            ax.xaxis.set_major_formatter(lambda value, position: f"{value * 1000:.0f}")
            ax.text(0, 1.02,
                    f"Done {completed}  |  Active {active}  |  Waiting {waiting}  |  {observed_rate:.1f}/s",
                    color=MUTED, transform=ax.transAxes, fontsize=7.8)
        fig.texts[-1].set_text(
            f"At {now * 1000:.0f} ms. Orange = scheduled wait   Blue = simulated I/O wait   Diamond = completed.\n"
            "Sleep models I/O wait. These timings do not characterize CPU or GPU inference."
        )

    draw(end)
    render.finish(fig, "execution_timeline.png", layout=False)
    render.animate(fig, "async_concurrency.gif", time_frames(end, render.quick), draw)
    report = []
    rows = []
    for mode, records in trials.items():
        elapsed = max(row.finish_s for row in records)
        report.append({"mode": mode, "completed": len(records), "elapsed_s": elapsed,
                       "requests_per_s": len(records) / elapsed})
        rows.extend({**vars(row), "mode_elapsed_s": elapsed, "mode_requests_per_s": len(records) / elapsed}
                    for row in records)
    render.csv("concurrency_results.csv", rows)
    return report


def queueing(render, seed):
    mu = 10.0
    rho = np.linspace(0, 0.96, 110)
    theory = [mm1(float(r * mu), mu) for r in rho]
    response = [row["mean_response_s"] for row in theory]
    wait = [row["mean_wait_s"] for row in theory]
    fig, axs = figure("Queue delay rises near saturation", "Analytical M/M/1",
                      "For a fixed service rate, mean total time is 1 / (μ − λ). Shaded configurations have no stationary mean.")
    ax = axs[0, 0]
    ax.plot(rho, response, color=BLUE, linewidth=2.3, label="Mean response time")
    ax.axvspan(1, 1.10, color=RED, alpha=0.18)
    ax.axvline(1, linestyle="--", color=RED, linewidth=1)
    ax.text(1.045, max(response) * 0.52, "Unstable", rotation=90, color=RED, ha="center")
    ax.set(xlabel="Utilization λ/μ", ylabel="Expected response time (s)", xlim=(0, 1.10), ylim=(0, None))
    legend(ax, loc="upper left", title="Service rate = 10 req/s", title_fontproperties={"size": 8})
    render.finish(fig, "queueing_latency.png")

    fig, axs = figure("Most delay can come from the queue", "Analytical M/M/1",
                      "Execution stays constant at mean 1 / μ. Queue waiting accounts for the increase.")
    ax = axs[0, 0]
    ax.stackplot(rho, np.full(rho.shape, 1 / mu), wait, colors=(PURPLE, ORANGE), alpha=0.85,
                 labels=("Mean service", "Mean queue wait"))
    ax.set(xlabel="Utilization λ/μ (stationary range)", ylabel="Components of mean response time (s)")
    legend(ax, loc="upper left")
    render.finish(fig, "queueing_waiting_vs_service.png")

    rates = np.linspace(0, 25, 65)
    service = np.linspace(3, 28, 65)
    xx, yy = np.meshgrid(rates, service)
    stable = xx < yy
    zz = np.full(xx.shape, np.nan)
    np.divide(1, yy - xx, out=zz, where=stable)
    surface = go.Figure(
        go.Surface(x=rates, y=service, z=zz, colorscale="Viridis", name="Stationary mean",
                   colorbar={"title": "Response (s)"},
                   hovertemplate="Arrival %{x:.2f} req/s<br>Service %{y:.2f} req/s<br>Mean %{z:.3f} s<extra></extra>")
    )
    boundary = np.linspace(3, 25, 50)
    surface.add_trace(go.Scatter3d(
        x=boundary, y=boundary, z=np.zeros_like(boundary), mode="lines",
        line={"color": RED, "width": 7}, name="λ = μ demarcation",
        hovertemplate="Capacity boundary<br>No stationary latency<extra></extra>",
    ))
    grid = np.s_[::4, ::4]
    invalid = ~stable[grid]
    surface.add_trace(go.Scatter3d(
        x=xx[grid][invalid], y=yy[grid][invalid], z=np.zeros_like(xx[grid][invalid]),
        mode="markers", marker={"color": ORANGE, "size": 2}, name="Unstable region marker",
        hovertemplate="Arrival %{x:.2f} req/s<br>Service %{y:.2f} req/s<br>No stationary latency<extra></extra>",
    ))
    surface.update_layout(
        title_text="M/M/1 mean response time",
        scene={"xaxis_title": "Arrival rate λ (req/s)", "yaxis_title": "Service rate μ (req/s)",
               "zaxis_title": "Expected response time (s)",
               "camera": {"eye": {"x": 1.55, "y": -1.45, "z": 0.95}}},
        legend={"orientation": "h", "y": -0.02},
    )
    render.html(surface, "queueing_surface_3d.html", "Analytical • floor markers flag undefined configurations")

    count, warmup = (5000, 500) if render.quick else (40000, 4000)
    comparisons = []
    for arrival in (4.0, 8.0, 12.0):
        trace = simulate_queue(arrival, mu, count, seed)
        comparisons.append(queue_metrics(trace, warmup, arrival, mu, seed))
    render.csv("queueing_results.csv", comparisons)
    traces = [(value, simulate_queue(value, mu, 45 if render.quick else 100, seed))
              for value in (4.0, 8.0, 12.0)]
    fig, axs = figure("Queues form as arrivals consume service capacity", "Synthetic FCFS replay",
                      "Each panel replays a finite arrival window. Unstable operation has no stationary latency estimate.",
                      rows=3, size=(9.9, 7.1))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.14, top=0.85, hspace=0.62)
    # Normalize only the animation clock. Each panel displays its own seconds.
    top = max(int(np.max(np.arange(1, len(t.arrival) + 1)
                         - np.searchsorted(t.start, t.arrival, side="right"))) for _, t in traces)

    def draw(fraction):
        for ax, (arrival, trace) in zip(axs.flat, traces):
            ax.clear()
            style_axis(ax)
            time = fraction * trace.arrival[-1]
            arrivals = np.searchsorted(trace.arrival, time, side="right")
            starts = np.searchsorted(trace.start, time, side="right")
            departures = np.searchsorted(trace.end, time, side="right")
            waiting = arrivals - starts
            busy = starts - departures
            events = np.unique(np.r_[0, trace.arrival, trace.start])
            clips = np.append(events[events < time], time)
            backlog = np.searchsorted(trace.arrival, clips, side="right") - np.searchsorted(trace.start, clips, side="right")
            ax.step(clips, backlog, where="post", color=ORANGE, linewidth=2)
            ax.fill_between(clips, 0, backlog, step="post", color=ORANGE, alpha=0.27)
            ax.plot(time, waiting, "o", color=PURPLE if busy else BLUE)
            ax.set(xlim=(0, trace.arrival[-1]), ylim=(0, max(2, top + 1)), ylabel="Waiting",
                   xlabel="Local simulated time (s)")
            ax.set_title(f"λ={arrival:g}, μ={mu:g}  |  {'stable' if arrival < mu else 'UNSTABLE'}  |  "
                         f"arrived {arrivals}  ·  queued {waiting}  ·  in service {busy}  ·  left {departures}", fontsize=10.2)

    render.animate(fig, "queue_saturation.gif", time_frames(1.0, render.quick), draw)
    return comparisons


def little_law_visual(render):
    rates, times = np.linspace(0, 220, 57), np.linspace(0, 1.1, 46)
    xx, yy = np.meshgrid(rates, times)
    z = little_law(xx, yy)
    points = ((10, 0.1), (100, 0.4), (200, 1.0))
    f = go.Figure(go.Surface(
        x=rates, y=times, z=z, colorscale="Viridis", colorbar={"title": "In flight"},
        hovertemplate="Throughput %{x:.1f} req/s<br>Response %{y:.3f} s<br>In flight %{z:.2f}<extra></extra>",
    ))
    f.add_trace(go.Scatter3d(
        x=[r for r, _ in points], y=[s for _, s in points],
        z=[float(little_law(r, s)) for r, s in points], mode="markers",
        marker={"color": ORANGE, "size": 8}, name="Example operating points",
        hovertemplate="Throughput %{x} req/s<br>Response %{y} s<br>In flight %{z}<extra></extra>",
    ))
    f.update_layout(
        title_text="Little’s Law  ·  L = λ W",
        scene={"xaxis_title": "Throughput (req/s)", "yaxis_title": "Mean response time (s)",
               "zaxis_title": "Average in-flight requests",
               "camera": {"eye": {"x": 1.55, "y": -1.6, "z": 1.25}}},
    )
    render.html(
        f, "little_law_surface_3d.html",
        "Analytical • hover over the three operating points at 1, 40 and 200 average requests in flight",
    )
    fig, axs = figure("Throughput and latency jointly determine work in flight", "Analytical Little’s Law",
                      "The average includes waiting and execution. It does not size worker threads, GPUs or replicas.")
    ax = axs[0, 0]
    image = ax.contourf(xx, yy, z, levels=17, cmap="viridis")
    for rate, time in points:
        ax.plot(rate, time, "D", markerfacecolor=ORANGE, markeredgecolor=TEXT)
        ax.annotate(f"{little_law(rate, time):g} in flight", (rate, time), xytext=(-8, 9),
                    textcoords="offset points", ha="right" if rate > 180 else "left", color=TEXT, fontsize=9)
    ax.set(xlabel="Throughput (req/s)", ylabel="Mean response time (s)")
    cb = fig.colorbar(image, ax=ax)
    cb.set_label("Average requests in the system", color=TEXT)
    cb.ax.tick_params(colors=MUTED)
    render.finish(fig, "little_law_heatmap.png")


def latency(render, scenarios):
    names = list(scenarios)
    totals = {name: values.sum(axis=1) for name, values in scenarios.items()}
    stats = {name: summarize_latency(total) for name, total in totals.items()}
    fig, axs = figure("Mean latency is a sum of stage costs", "Synthetic paired workloads",
                      "Each bar averages every request in one scenario. Percentiles of stages cannot be added.")
    ax = axs[0, 0]
    base = np.zeros(len(names))
    stage_colors = (BLUE, ORANGE, "#efd58e", "#8cd5e9", PURPLE, "#a1c0da", GRAY)
    for index, stage in enumerate(STAGES):
        values = [scenarios[n][:, index].mean() for n in names]
        ax.barh(names, values, left=base, color=stage_colors[index], label=stage)
        base += values
    ax.set(xlabel="Mean latency (ms)")
    ax.invert_yaxis()
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4)
    render.finish(fig, "latency_decomposition.png")

    bins = np.linspace(0, max(v.max() for v in totals.values()), 55)
    fig, axs = figure("Rare slow paths can hide behind a similar mean", "Synthetic distributions",
                      "Histograms have shared bin edges. Dashed vertical lines mark sample p95 for the selected contrast.",
                      size=(10.3, 5.5))
    ax = axs[0, 0]
    for i, (name, values) in enumerate(totals.items()):
        ax.hist(values, bins, histtype="step", density=True, linewidth=1.7, color=PALETTE[i], label=name)
        if name in ("Slower inference", "Cold starts"):
            ax.axvline(stats[name]["p95"], linestyle="--", color=PALETTE[i], linewidth=1.2)
    ax.set(xlabel="Total latency (ms)", ylabel="Density (1/ms)")
    legend(ax)
    render.finish(fig, "latency_distribution.png")

    fig, axs = figure("Read the latency tail from the empirical CDF", "Synthetic observations",
                      "Each curve shows the fraction of its own requests at or below a latency. The view focuses on the 80–100% tail.")
    ax = axs[0, 0]
    for i, (name, values) in enumerate(totals.items()):
        ordered = np.sort(values)
        ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=PALETTE[i], where="post", label=name)
    ax.axhline(0.95, linestyle="--", color=MUTED, linewidth=1)
    ax.set(xlabel="Total latency (ms)", ylabel="Cumulative fraction", ylim=(0.8, 1.005))
    legend(ax, loc="lower right")
    render.finish(fig, "latency_ecdf.png")

    fig, axs = figure("The median and tail answer different SLO questions", "Synthetic observations",
                      "NumPy linear sample percentiles. Boxplots show quartiles and 1.5 × IQR whiskers, plus outlier dots.",
                      cols=2, size=(13.1, 5.8))
    ax, boxes = axs[0]
    keys = ("mean", "p50", "p90", "p95", "p99")
    for index, (name, row) in enumerate(stats.items()):
        ax.plot(keys, [row[key] for key in keys], marker="o", markersize=4, color=PALETTE[index], label=name)
    ax.set(ylabel="Total latency (ms)", title="Means and percentiles")
    legend(ax, loc="upper left")
    boxes.boxplot(
        list(totals.values()), patch_artist=True,
        boxprops={"facecolor": PURPLE, "edgecolor": GRAY},
        medianprops={"color": TEXT}, whiskerprops={"color": MUTED}, capprops={"color": MUTED},
        flierprops={"marker": ".", "markersize": 2, "markerfacecolor": ORANGE, "markeredgecolor": ORANGE},
    )
    boxes.set(xticks=range(1, len(names) + 1), xticklabels=names, ylabel="Total latency (ms)", title="Boxplots")
    boxes.tick_params(axis="x", labelrotation=24)
    render.finish(fig, "latency_percentiles.png")

    render.csv(
        "latency_observations.csv",
        [
            {"workload": name, "paired_sample": index, **dict(zip((f"{p.lower()}_ms" for p in STAGES), row)),
             "total_ms": totals[name][index]}
            for name, values in scenarios.items() for index, row in enumerate(values)
        ],
    )
    return stats


def retries_visual(render, policies, config):
    fig, axs = figure("Capped backoff schedules the next attempt", "Analytical delay bounds",
                      "Full jitter samples uniformly from zero to the capped delay. The band is a support interval, not uncertainty.")
    ax = axs[0, 0]
    k = np.arange(config.max_retries)
    delay = [retry_delay(int(index), config.initial_delay, config.cap) for index in k]
    ax.plot(k, delay, "o-", color=PURPLE, label="Exponential without jitter")
    ax.fill_between(k, 0, delay, color=BLUE, alpha=0.28, label="Full jitter support")
    ax.axhline(config.immediate_interval, linestyle="--", color=ORANGE, label="Immediate retry interval")
    ax.set(xlabel="Retry index k (starts at zero)", ylabel="Delay (s)")
    legend(ax)
    render.finish(fig, "exponential_backoff.png")
    fig, axs = figure("Does recovery trigger a burst of retries?", "Synthetic attempts",
                      "Cross = failed attempt. Diamond = success. Retry bins exclude the initial attempt. Green line = recovery.",
                      rows=3, cols=2, size=(12.1, 7.6))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.15, top=0.83, hspace=0.61, wspace=0.24)
    series = [retry_bins(policies[key], config) for key in RETRY_POLICIES]
    maximum = max(int(counts.max()) for counts, _ in series)
    metrics = [retry_metrics(policies[key], config) for key in RETRY_POLICIES]

    def draw(now):
        for (timeline, ax), key, record in zip(axs, RETRY_POLICIES, metrics):
            for panel in (timeline, ax):
                panel.clear()
                style_axis(panel)
                panel.axvline(config.recovery, color=GREEN, linestyle="--")
                panel.axvline(now, color=BLUE, linewidth=1)
            rows = [r for r in policies[key] if r["time_s"] <= now]
            for succeeded, marker, tint in ((False, "x", RED), (True, "D", GREEN)):
                points = [row for row in rows if row["success"] == succeeded]
                timeline.scatter([row["time_s"] for row in points], [row["client"] + 1 for row in points],
                                 marker=marker, color=tint, s=10, linewidths=0.65)
            timeline.set(xlabel="Simulated time (s)", ylabel="Client",
                         xlim=(-0.025, config.deadline + 0.03), ylim=(0, config.clients + 1))
            timeline.set_title(key, fontsize=10.3)
            partial, edges = retry_bins(rows, config)
            ax.bar(edges[:-1], partial, width=config.bin_s * 0.9, align="edge", color=ORANGE)
            ax.set(xlabel="Simulated time (s)", ylabel="Retries / bin", xlim=(0, config.deadline + 0.03),
                   ylim=(0, maximum * 1.12))
            successes = sum(row["success"] for row in rows)
            ax.set_title(f"Attempts {len(rows)}   ·   Succeeded {successes}"
                         + (f"   ·   Failed {record['failures']}" if now == config.deadline else ""), fontsize=10.3)

    draw(config.deadline)
    render.finish(fig, "retry_traffic_comparison.png", layout=False)
    render.animate(fig, "retry_strategies.gif", time_frames(config.deadline, render.quick), draw)
    render.csv("retry_results.csv", metrics)
    render.csv("retry_attempts.csv", [row for group in policies.values() for row in group])
    return metrics


def inference(render):
    debt = np.linspace(0, 1, 41 if render.quick else 61)
    scores = np.linspace(300, 850, 35 if render.quick else 55).round().astype(int)
    incomes = [2000, 8000, 18000, 35000, 65000] if render.quick else [
        2000, 5000, 8000, 12000, 18000, 26000, 35000, 48000, 65000
    ]
    grids = {value: inference_grid(debt, scores, value) for value in incomes}
    reference = grids[8000]
    threshold = np.full_like(reference, 0.5)
    hover = "Debt ratio %{x:.2f}<br>Credit score %{y:d}<br>Synthetic score %{z:.3f}<extra></extra>"
    f = go.Figure(
        [
            go.Surface(x=debt, y=scores, z=reference, name="Synthetic score", colorscale="Viridis",
                       cmin=0, cmax=1, colorbar={"title": "Score"}, hovertemplate=hover),
            go.Surface(x=debt, y=scores, z=threshold, name="Decision threshold", opacity=0.24,
                       colorscale=[[0, ORANGE], [1, ORANGE]], showscale=False, hoverinfo="skip"),
        ]
    )
    steps = [
        {"label": f"{income:,}", "method": "restyle", "args": [{"z": [values]}, [0]]}
        for income, values in grids.items()
    ]
    f.update_layout(
        title_text="Synthetic inference surface",
        scene={"xaxis_title": "Debt ratio", "yaxis_title": "Credit score", "zaxis_title": "Synthetic score",
               "zaxis": {"range": [0, 1]}, "camera": {"eye": {"x": 1.55, "y": -1.6, "z": 1.25}}},
        sliders=[{"active": incomes.index(8000), "currentvalue": {"prefix": "Monthly income (BRL): "},
                  "steps": steps, "pad": {"t": 20}}],
    )
    render.html(f, "inference_surface_3d.html", "Deterministic scoring • orange plane is the 0.5 decision threshold")
    cmap = ListedColormap([BLUE, PURPLE])

    for name, regions in (("inference_decision_regions.png", True), ("inference_contour.png", False)):
        fig, axs = figure(
            "The 0.5 threshold divides the admitted feature space" if regions else "Equal-score contours reveal sensitivity",
            "Deterministic synthetic scorer", "Income fixed at 8,000 BRL/month. The input bounds come from the actual request schema."
        )
        ax = axs[0, 0]
        if regions:
            ax.contourf(debt, scores, reference, [0, 0.5, 1], cmap=cmap, alpha=0.78)
            ax.contour(debt, scores, reference, levels=[0.5], colors=[ORANGE], linewidths=2)
            ax.text(0.15, 760, "Low risk", color=TEXT, weight="bold")
            ax.text(0.85, 370, "High risk", color=TEXT, weight="bold", ha="center")
        else:
            colors = (BLUE, "#88cafc", "#9ad9f0", "#88ebdc", ORANGE, "#b0ebbb", "#d2ed9b", "#f8e89b", "#fff2c1")
            lines = ax.contour(debt, scores, reference, levels=np.arange(0.1, 1, 0.1), colors=colors, linewidths=2)
            ax.clabel(lines, inline=True, colors=TEXT, fontsize=8, fmt="%.1f")
        ax.set(xlabel="Debt ratio", ylabel="Credit score")
        render.finish(fig, name)

    fig, axs = figure("The sigmoid bends each feature slice", "Deterministic synthetic scorer",
                      "Each curve varies debt ratio at a fixed credit score and income. A bounded score supplies no calibration evidence.")
    ax = axs[0, 0]
    for index, credit in enumerate((400, 600, 800)):
        ax.plot(debt, inference_grid(debt, [credit], 8000)[0], color=PALETTE[index], label=f"Credit score {credit}")
    ax.axhline(0.5, color=ORANGE, linestyle="--", label="Decision threshold")
    ax.set(xlabel="Debt ratio", ylabel="Synthetic risk score", ylim=(0, 1))
    legend(ax)
    render.finish(fig, "inference_sigmoid.png")

    fig, axs = figure("Income shifts the synthetic decision boundary", "Deterministic synthetic scorer",
                      "Blue = low risk. Purple = high risk. Orange marks score 0.5 within the admitted feature grid.")
    ax = axs[0, 0]
    fig.subplots_adjust(left=0.10, right=0.96, top=0.80, bottom=0.19)

    def draw(income):
        ax.clear()
        style_axis(ax)
        values = grids[income]
        ax.contourf(debt, scores, values, [0, 0.5, 1], cmap=cmap, alpha=0.78)
        if values.min() < 0.5 < values.max():
            ax.contour(debt, scores, values, levels=[0.5], colors=[ORANGE], linewidths=2)
        ax.set(xlabel="Debt ratio", ylabel="Credit score", title=f"Monthly income  ·  {income:,} BRL")

    render.animate(fig, "inference_boundary_animation.gif",
                   [v for v in incomes for _ in range(2 if render.quick else 4)], draw, fps=5)
