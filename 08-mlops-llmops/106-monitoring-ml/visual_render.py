
"""Matplotlib renders for the synthetic monitoring experiments."""

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse
from scipy.special import expit
from sklearn.metrics import roc_curve

from example import THRESHOLD
from visual_data import BETA, Window, confusion, reliability
from visual_experiments import BRIER_INCREASE, PSI_ALERT, Frame, Lab, monitor_as_of

REF = "#2769ad"
CURRENT = "#c8681e"
MODEL = "#14766e"
ERROR = "#af3349"
NEUTRAL = "#69778a"
PURPLE = "#7054a2"
PALETTE = (REF, CURRENT, MODEL, ERROR, PURPLE, NEUTRAL)

plt.rcParams.update({
    "figure.facecolor": "#eff3f8",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#a4afbf",
    "axes.titleweight": "bold",
    "axes.labelcolor": "#233a56",
    "text.color": "#162b45",
    "xtick.color": "#405573",
    "ytick.color": "#405573",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dce4ed",
    "grid.alpha": 0.68,
    "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "legend.fontsize": 7,
    "legend.frameon": False,
})


def figure(shape: tuple[int, int], wide: bool = False):
    fig, axes = plt.subplots(*shape, layout="constrained", squeeze=False,
                             figsize=(12.5 if wide else 10.6, 6.8))
    return fig, list(axes.flat)


def animation(path: Path, title: Callable[[int], str], count: int,
              draw: Callable, fps: int, quick: bool, shape=(2, 2)) -> None:
    fig, axes = figure(shape, wide=shape[1] == 3)

    def update(index):
        for axis in axes:
            axis.clear()
        fig.suptitle(title(index), fontsize=16, fontweight="bold", ha="left", x=0.02)
        draw(axes, index)

    try:
        movie = FuncAnimation(fig, update, frames=count, cache_frame_data=False, repeat=False)
        movie.save(path, writer=PillowWriter(fps=fps), dpi=72 if quick else 96)
    finally:
        plt.close(fig)


def screenshot(path: Path, title: str, draw: Callable, shape=(2, 2)) -> None:
    fig, axes = figure(shape, wide=shape[1] == 3)
    try:
        fig.suptitle(title, fontsize=16, fontweight="bold", ha="left", x=0.02)
        draw(axes)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)


def fmt(value: float | None, digits=3) -> str:
    return "unavailable" if value is None else f"{value:.{digits}f}"


def density_grid(samples: Sequence[np.ndarray], unit_interval=False) -> tuple[np.ndarray, float]:
    if unit_interval:
        edges = np.linspace(0, 1, 31)
    else:
        low = min(sample.min() for sample in samples)
        high = max(sample.max() for sample in samples)
        pad = max((high-low)*0.04, 0.05)
        edges = np.linspace(low-pad, high+pad, 35)
    high = max(np.histogram(sample, bins=edges, density=True)[0].max() for sample in samples)
    return edges, 1.14*high


def density(ax, ref, production, grid, title, label, *, names=("Reference", "Production")):
    edges, ymax = grid
    for sample, name, color in zip((ref, production), names, (REF, CURRENT), strict=True):
        counts, _ = np.histogram(sample, bins=edges, density=True)
        ax.stairs(counts, edges, label=name, color=color, linewidth=1.7)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, ymax), title=title, xlabel=label, ylabel="Density")
    ax.legend(loc="upper right")


def ecdf(ax, reference, production, xlim, frame):
    for sample, name, color in ((reference, "Reference", REF), (production, "Production", CURRENT)):
        values = np.sort(sample)
        ax.step(np.r_[xlim[0], values, xlim[-1]], np.r_[0, np.arange(1, len(values)+1)/len(values), 1],
                where="post", color=color, label=name)
    location = frame.signal.ks_x
    endpoints = [np.searchsorted(np.sort(sample), location, side="right")/len(sample)
                 for sample in (reference, production)]
    ax.vlines(location, *sorted(endpoints), color=ERROR, linewidth=3,
              label=f"KS D = {frame.signal.ks:.3f}")
    ax.set(xlim=xlim, ylim=(0, 1.02), xlabel="Signal feature", ylabel="Cumulative fraction",
           title="ECDF and maximum gap")
    ax.legend(loc="lower right")


def curves(ax, lab: Lab, frame: Frame, limits):
    condition = frame.condition
    x = np.linspace(limits[0], limits[1], 240)
    weights = lab.model.coef_[0]
    intercept = lab.model.intercept_[0]
    offset = condition.serving_offset
    ax.plot(x, expit(BETA*x), color=REF, label="Original P(Y=1 | X1)", linestyle="--")
    ax.plot(x, expit(BETA*condition.concept*x + condition.intercept),
            color=CURRENT, label="Current P(Y=1 | X1)")
    ax.plot(x, expit(weights[0]*(x+offset) + intercept), color=MODEL,
            label="Frozen model at X2=0")
    ax.axhline(THRESHOLD, color=NEUTRAL, linestyle=":", linewidth=1)
    if abs(weights[0]) > 1e-12:
        boundary = -intercept/weights[0] - offset
        if limits[0] <= boundary <= limits[1]:
            ax.axvline(boundary, color=ERROR, linestyle=":", label="Decision boundary at X2=0")
    ax.set(xlim=limits, ylim=(0, 1.02), title="Conditional probabilities", xlabel="Raw signal feature",
           ylabel="Positive probability")
    ax.legend(loc="upper left")


def history(ax, values, names, index, title, ylim, *, unit="Metric", threshold=None,
            normalize=False):
    for series, name, color in zip(values, names, PALETTE):
        data = np.array([np.nan if value is None else value for value in series])
        label = f"{name} {fmt(series[index])}"
        if normalize:
            peak = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 0
            if peak > 0:
                data = data/peak
        ax.plot(np.arange(index+1), data[:index+1], color=color, label=label, linewidth=1.5)
        if np.isfinite(data[index]):
            ax.scatter(index, data[index], color=color, s=10)
    if threshold is not None:
        ax.axhline(threshold, color=ERROR, linestyle=":", linewidth=1, label="Illustrative threshold")
    ax.set(title=title, xlim=(0, len(values[0])-1), ylim=ylim, xlabel="Frame", ylabel=unit)
    ax.legend(loc="best", ncol=2 if len(names) > 3 else 1)


def quality_history(ax, frames, index, keys, title, ylim=(0, 1.05), normalize=False):
    values = [[frame.quality[key] for frame in frames] for key in keys]
    labels = {"auc": "ROC-AUC", "brier": "Brier", "log_loss": "Log loss",
              "average_precision": "Average precision", "positive_rate": "Predicted +",
              "prevalence": "Observed +", "mean_score": "Mean score",
              "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall"}
    history(ax, values, [labels[key] for key in keys], index, title, ylim,
            normalize=normalize, unit="Fraction of own peak" if normalize else "Rate / score")


def quality_limit(frames, keys):
    values = [frame.quality[key] for frame in frames for key in keys if frame.quality[key] is not None]
    return (0, max(1.0, 1.07*max(values, default=1.0)))


def reliability_plot(ax, baseline: Window, current: Window, baseline_name="Reference"):
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle=":", label="Perfect reliability")
    for window, color, label in ((baseline, REF, baseline_name), (current, CURRENT, "Current")):
        predicted, observed, count = reliability(window.labels, window.scores)
        ax.plot(predicted, observed, color=color, label=label, linewidth=1.2)
        ax.scatter(predicted, observed, s=13+42*np.sqrt(count/count.max()), color=color)
    ax.set(xlim=(0, 1), ylim=(0, 1.03), title="Reliability · marker size reflects bin count",
           xlabel="Mean predicted probability", ylabel="Observed positive fraction")
    ax.legend(loc="upper left")


def render_trajectory(name, lab: Lab, frames: list[Frame], gif: Path | None,
                      fps: int, static: Path | None = None) -> None:
    reference = lab.reference
    signal_grid = density_grid([reference.served[:, 0], *[f.window.served[:, 0] for f in frames]])
    noise_grid = density_grid([reference.served[:, 1], *[f.window.served[:, 1] for f in frames]])
    score_grid = density_grid([reference.scores, *[f.window.scores for f in frames]], True)
    limits = (signal_grid[0][0], signal_grid[0][-1])
    quality_keys = ("accuracy", "auc", "brier", "log_loss", "precision", "recall")
    quality_ylim = quality_limit(frames, quality_keys)
    ref_signal = reference.served[:, 0]
    data_keys = ("psi", "ks", "wasserstein", "js", "p_value")
    data_series = [[getattr(f.signal, key) for f in frames] for key in data_keys[:-1]]
    data_series.append([-np.log10(max(f.signal.p_value, np.finfo(float).tiny)) for f in frames])
    data_labels = ("PSI", "KS D", "W1", "JS bits", "−log10 nominal p")
    bin_peak = max(max(f.signal.p.max(), f.signal.q.max()) for f in frames) if name == "data_drift" else 1
    term_peak = max(f.signal.psi_terms.max() for f in frames) if name == "data_drift" else 1
    start = frames[0].window
    titles = {
        "data_drift": "Data drift · changing location and spread",
        "concept_drift": "Concept drift · fixed inputs and frozen scores",
        "prediction_drift": "Prediction drift · same signal, different causes",
        "irrelevant_drift": "Irrelevant feature drift · unchanged target mechanism",
        "serving_skew": "Training-serving skew · ranking and calibration",
    }

    def draw(axes, i):
        f = frames[i]
        w = f.window
        a, b, c, d = axes[:4]
        if name == "data_drift":
            density(a, ref_signal, w.served[:, 0], signal_grid, "Feature density", "Signal feature")
            ecdf(b, ref_signal, w.served[:, 0], limits, f)
            indices = np.arange(len(f.signal.p))
            c.bar(indices-0.22, f.signal.p, width=0.21, color=REF, label="Reference fraction")
            c.bar(indices, f.signal.q, width=0.21, color=CURRENT, label="Current fraction")
            c.bar(indices+0.22, f.signal.psi_terms*bin_peak/max(term_peak, 1e-15),
                  width=0.21, color=ERROR, label=f"PSI terms · scale max {term_peak:.3f}")
            c.set(title=f"Fixed quantile bins · PSI {f.signal.psi:.3f}",
                  xlabel="Reference bin index (open outer bins)", ylabel="Fraction / scaled PSI term",
                  ylim=(0, 1.2*bin_peak), xticks=indices)
            c.legend(loc="upper right")
            history(d, data_series, data_labels, i, f"Drift statistics · p={f.signal.p_value:.2g}",
                    (0, 1.09), normalize=True, unit="Fraction of own peak")
        elif name == "concept_drift":
            density(a, ref_signal, w.raw[:, 0], signal_grid, "Input density", "Signal feature")
            curves(b, lab, f, limits)
            density(c, reference.scores, w.scores, score_grid,
                    f"Score density · W1 {f.prediction.wasserstein:.3f}", "Predicted probability")
            quality_history(d, frames, i, quality_keys, "Outcome metrics", quality_ylim)
        elif name == "prediction_drift":
            density(a, reference.scores, w.scores, score_grid,
                    f"Score distribution · W1 {f.prediction.wasserstein:.3f}", "Predicted probability")
            a.axvline(THRESHOLD, color=NEUTRAL, linestyle=":")
            curves(b, lab, f, limits)
            quality_history(c, frames, i, ("positive_rate", "prevalence", "mean_score"),
                            "Decisions, labels and mean probabilities")
            quality_history(d, frames, i, ("accuracy", "auc", "brier", "log_loss"),
                            "Predictive quality", quality_ylim)
        elif name == "irrelevant_drift":
            density(a, ref_signal, w.served[:, 0], signal_grid,
                    f"Informative feature · PSI {fmt(f.signal.psi)}", "Signal feature")
            density(b, reference.served[:, 1], w.served[:, 1], noise_grid,
                    f"Irrelevant feature · PSI {fmt(f.noise.psi)}", "Noise feature")
            density(c, reference.scores, w.scores, score_grid,
                    f"Score W1 {f.prediction.wasserstein:.3f} · fitted weights "
                    f"{lab.model.coef_[0, 0]:+.3f}, {lab.model.coef_[0, 1]:+.3f}",
                    "Predicted probability")
            quality_history(d, frames, i, ("accuracy", "auc", "brier"),
                            "Realized quality on unchanged outcomes")
        else:
            density(a, w.raw[:, 0], w.served[:, 0], signal_grid, "Raw versus served inputs",
                    "Signal feature", names=("Raw", "Received by model"))
            curves(b, lab, f, limits)
            matrix = confusion(w.labels, w.scores)
            c.imshow(matrix, cmap="Blues", vmin=0, vmax=len(w.labels))
            for (row, col), n in np.ndenumerate(matrix):
                c.text(col, row, str(n), ha="center", va="center", fontweight="bold",
                       color="white" if n > 0.62*len(w.labels) else "#162b45")
            c.set(title="Decision confusion matrix", xlabel="Predicted class", ylabel="Observed class",
                  xticks=[0, 1], yticks=[0, 1])
            c.grid(False)
            d.plot([0, 1], [0, 1], color=NEUTRAL, linestyle=":")
            for lab_window, color, label in ((start, REF, "Zero offset"), (w, CURRENT, "Current offset")):
                if np.unique(lab_window.labels).size == 2:
                    x, y, _ = roc_curve(lab_window.labels, lab_window.scores)
                    d.plot(x, y, label=label, color=color, linewidth=1.4)
            d.set(xlim=(0, 1), ylim=(0, 1.02), title="ROC · paired labels",
                  xlabel="False positive rate", ylabel="True positive rate")
            d.legend(loc="lower right")
            reliability_plot(axes[4], start, w, "Zero offset")
            quality_history(axes[5], frames, i, ("accuracy", "auc", "brier", "log_loss"),
                            "Ranking, loss and decisions", quality_ylim)

    shape = (2, 3) if name == "serving_skew" else (2, 2)
    if gif is not None:
        animation(gif, lambda i: f"{titles[name]}\n{frames[i].title} · n={lab.size:,} · synthetic",
                  len(frames), draw, fps, lab.quick, shape)
    if static is not None:
        screenshot(static, f"{titles[name]}\n{frames[-1].title} · paired observations · synthetic",
                   lambda axes: draw(axes, len(frames)-1), shape)


def correlation_ellipse(ax, features, color):
    values, vectors = np.linalg.eigh(np.cov(features, rowvar=False))
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    width, height = 4*np.sqrt(np.maximum(values[::-1], 0))
    ax.add_patch(Ellipse(features.mean(axis=0), width, height, angle=angle,
                         fill=False, linewidth=2, edgecolor=color))


def render_multivariate(lab, reference, frames, aucs, path, fps):
    grid = density_grid([reference.raw[:, 1], *[f.window.raw[:, 1] for f in frames]])
    xgrid = density_grid([reference.raw[:, 0], *[f.window.raw[:, 0] for f in frames]])
    statistics = [[getattr(getattr(f, feature), metric) for f in frames]
                  for feature in ("signal", "noise") for metric in ("ks", "psi")]
    statistics.append(aucs)
    empirical = [np.corrcoef(f.window.raw.T)[0, 1] for f in frames]

    def draw(axes, i):
        a, b, c, d = axes
        f = frames[i]
        for window, color, label in ((reference, REF, "Reference"), (f.window, CURRENT, "Production")):
            points = window.raw[:min(380, lab.size)]
            a.scatter(*points.T, color=color, alpha=0.26, s=8, label=label)
            correlation_ellipse(a, window.raw, color)
        a.set(xlim=(xgrid[0][0], xgrid[0][-1]), ylim=(grid[0][0], grid[0][-1]),
              title="Joint samples and empirical 2 SD ellipses", xlabel="Feature X1", ylabel="Feature X2")
        a.set_aspect("equal", adjustable="box")
        a.legend(loc="upper left")
        density(b, reference.raw[:, 1], f.window.raw[:, 1], grid,
                "Marginals · X1 shares the same normal law", "Feature value")
        for sample, color, label in ((reference.raw[:, 0], REF, "Reference X1"),
                                     (f.window.raw[:, 0], CURRENT, "Production X1")):
            counts, _ = np.histogram(sample, bins=grid[0], density=True)
            b.stairs(counts, grid[0], linestyle=":", color=color, label=label)
        b.legend(loc="upper right", ncol=2)
        b.set_ylim(0, max(grid[1], xgrid[1]))
        matrix = np.corrcoef(f.window.raw.T)
        c.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        for (row, col), value in np.ndenumerate(matrix):
            c.text(col, row, f"{value:+.2f}", ha="center", va="center", fontweight="bold",
                   color="white" if abs(value) > .62 else "#102345")
        c.set(title=f"Production correlation · reference {np.corrcoef(reference.raw.T)[0, 1]:+.2f}",
              xticks=[0, 1], yticks=[0, 1], xticklabels=["X1", "X2"], yticklabels=["X1", "X2"])
        c.grid(False)
        history(d, statistics + [empirical], ("X1 KS", "X1 PSI", "X2 KS", "X2 PSI", "Domain AUC", "Corr."),
                i, "Marginal statistics and held-out domain AUC", (-1, 1.09), unit="Statistic")

    animation(path, lambda i: f"Hidden multivariate drift\n{frames[i].title} · n={lab.size:,} per domain · synthetic",
              len(frames), draw, fps, lab.quick)


def render_label_shift(lab, reference, frames, path, fps):
    signal_grid = density_grid([reference.raw[:, 0], *[f.window.raw[:, 0] for f in frames]])
    noise_grid = density_grid([reference.raw[:, 1], *[f.window.raw[:, 1] for f in frames]])
    quality_keys = ("auc", "average_precision", "precision", "recall", "brier")

    def draw(axes, i):
        a, b, c, d = axes
        f = frames[i]
        density(a, reference.raw[:, 0], f.window.raw[:, 0], signal_grid,
                "Marginal feature density under class mixture", "Signal feature X1")
        for window, color, label in ((reference, REF, "Ref X2"), (f.window, CURRENT, "Current X2")):
            counts, _ = np.histogram(window.raw[:, 1], bins=noise_grid[0], density=True)
            a.stairs(counts, noise_grid[0], linestyle=":", color=color, label=label)
        a.set_ylim(0, max(signal_grid[1], noise_grid[1]))
        a.legend(loc="upper right", ncol=2)
        quality_history(b, frames, i, ("prevalence", "positive_rate", "mean_score"),
                        "Class mix versus positive decisions")
        reliability_plot(c, reference, f.window)
        quality_history(d, frames, i, quality_keys, "Ranking, decisions and probability quality")

    animation(path, lambda i: f"Label shift · fixed P(X | Y)\n{frames[i].title} · n={lab.size:,} · synthetic",
              len(frames), draw, fps, lab.quick)


def render_metric_comparison(path, comparison):
    labels = [name for name, _ in comparison]
    stats = [statistic for _, statistic in comparison]
    series = (
        ("PSI · Jeffreys divergence, nats", [d.psi for d in stats]),
        ("KS D · CDF gap [0, 1]", [d.ks for d in stats]),
        ("−log10 nominal KS p · p in [0, 1]", [-np.log10(max(d.p_value, 1e-300)) for d in stats]),
        ("KL(reference ∥ current) · nats", [d.kl for d in stats]),
        ("Jensen–Shannon divergence · bits [0, 1]", [d.js for d in stats]),
        ("Wasserstein-1 · feature units", [d.wasserstein for d in stats]),
    )

    def draw(axes):
        for axis, (title, values) in zip(axes, series, strict=True):
            axis.barh(labels[::-1], values[::-1], color=PALETTE[:len(values)][::-1])
            axis.set(title=title, xlabel="Independent scale")
            axis.grid(axis="y", visible=False)

    screenshot(path, "Drift statistics respond differently to distribution changes\nSynthetic samples · shared reference bins",
               draw, (2, 3))


def render_significance(lab, path, sizes, d_values, p_values, fps):
    p_plot = np.maximum(p_values, 1e-300)
    bounds = [(0, min(1.0, 1.15*d_values.max())), (max(1e-300, p_plot.min()/4), 1.05)]

    def draw(axes, i):
        for j, (axis, values, name) in enumerate(zip(
            axes, (d_values, p_plot), ("KS statistic D", "Nominal KS p-value"), strict=True
        )):
            low, med, hi = np.quantile(values, (0.1, 0.5, 0.9), axis=1)
            axis.fill_between(sizes[:i+1], low[:i+1], hi[:i+1], alpha=.20, color=REF,
                              label="10th–90th percentile across repeats")
            axis.plot(sizes[:i+1], med[:i+1], marker=".", color=REF, label="Median across repeats")
            if j == 1:
                axis.set_yscale("log")
                axis.axhline(.05, color=ERROR, linestyle=":", label="0.05 for illustration")
            axis.set(xscale="log", xlim=(sizes[0]*.85, sizes[-1]*1.15), ylim=bounds[j],
                     xlabel="Observations per sample", ylabel=name, title=name)
            axis.legend(loc="best")

    animation(path, lambda i: f"Sample size and statistical significance\nN(0, 1) vs N(0.18, 1) · n={sizes[i]:,} · {d_values.shape[1]} repeats",
              len(sizes), draw, fps, lab.quick, (1, 2))


def render_surface_preview(path, means, concepts, metrics):
    fig = plt.figure(figsize=(11, 5.8), layout="constrained")
    fig.suptitle("Frozen-model response to joint population and concept changes\nSynthetic grid · shaded by realized outcome metric",
                 fontsize=16, fontweight="bold", ha="left", x=.03)
    xx, yy = np.meshgrid(means, concepts)
    try:
        for index, (key, label, color) in enumerate(
            (("brier", "Brier score", "magma"), ("auc", "ROC-AUC", "viridis")), start=1
        ):
            axis = fig.add_subplot(1, 2, index, projection="3d")
            surface = axis.plot_surface(xx, yy, metrics[key], cmap=color, linewidth=0.25)
            axis.set(xlabel="Mean shift", ylabel="Concept coefficient", zlabel=label, title=label)
            axis.view_init(elev=28, azim=-52)
            fig.colorbar(surface, ax=axis, shrink=.55, pad=.09, label=label)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)


def dashboard_draw(axes, records, reference_brier, now):
    operational = monitor_as_of(records, now, reference_brier)
    cohort = [row["window"] for row in operational]
    row = operational[-1]
    phase_starts = [item["window"] for index, item in enumerate(operational)
                    if index == 0 or item["event"] != operational[index-1]["event"]]

    def line(ax, key, label, color, style="-"):
        ax.plot(cohort, [item[key] for item in operational], label=label,
                color=color, linestyle=style, linewidth=1.45, marker=".", markersize=2)

    bounds = len(records)-1
    a, b, c, d, e, status = axes
    for axis in axes[:5]:
        for start in phase_starts:
            axis.axvline(start, linewidth=.7, color=NEUTRAL, alpha=.5)
        axis.axvline(now, linewidth=1, color=NEUTRAL, linestyle="--")
        axis.set(xlim=(0, bounds), xlabel="Original prediction window")
    for reference, color in (("fixed", REF), ("rolling", CURRENT), ("seasonal", MODEL)):
        line(a, f"{reference}_psi_x1", reference.title(), color)
    line(a, "fixed_psi_x2", "Fixed X2", PURPLE, "--")
    a.axhline(PSI_ALERT, color=ERROR, linestyle=":", label="Illustrative PSI trigger")
    a.set(title="Feature PSI · reference policy", ylabel="PSI (nats)", ylim=(0, max(3, max(
        item["fixed_psi_x2"] for item in records)*1.1, max(item["fixed_psi_x1"] for item in records)*1.1)))
    for key, label, color in (("fixed_ks", "Max feature KS D", REF),
                              ("fixed_score_w1", "Score W1", CURRENT),
                              ("positive_rate", "Predicted positive fraction", MODEL)):
        line(b, key, label, color)
    b.set(title="Immediate monitoring signals · fixed baseline", ylabel="Statistic / fraction", ylim=(0, 1.04))
    for metric, title, color in (("auc", "ROC-AUC", MODEL), ("accuracy", "Accuracy", REF),
                                   ("brier", "Brier", ERROR)):
        line(c, metric, title, color)
    c.axhline(reference_brier+BRIER_INCREASE, color=ERROR, linestyle=":", label="Brier trigger")
    c.set(title="Released cohort metrics", ylabel="Metric", ylim=(0, 1.03))
    line(d, "parity_error", "Mean absolute X1 parity error", ERROR)
    line(d, "missing_rate", "Missing fraction", NEUTRAL)
    d.set(title="Input quality and matched parity", ylabel="Feature units / fraction", ylim=(-.04, 2.05))
    line(e, "fixed_alert", "Distribution alert", CURRENT)
    line(e, "confirmed", "Confirmed Brier breach", ERROR)
    e.set(title="Alerts available as of this window", ylabel="Triggered", ylim=(-.10, 1.10), yticks=[0, 1])
    for axis in axes[:5]:
        axis.legend(loc="upper left", ncol=2 if axis is a else 1)
    status.set_axis_off()
    mature = sum(item["label_available_at"] <= now for item in operational)
    status.text(.02, .92, f"WINDOW {now} · {row['event']}", fontsize=12, fontweight="bold",
                transform=status.transAxes)
    status.text(.02, .74, f"{mature} of {len(operational)} cohorts have labels\n"
                          f"Delay: {row['label_available_at'] - row['window']} windows\n\n"
                          "Performance appears at its original cohort.\n"
                          "Gaps indicate labels pending at the replay time.\n\n"
                          "Thresholds are illustrative.",
                transform=status.transAxes, fontsize=9, va="top")


def render_dashboard(lab, records, reference_brier, fps, gif=None, static=None):
    if gif is not None:
        # Animate every cohort, including the first time each event or label becomes available.
        animation(gif, lambda i: f"Production monitoring · delayed labels\nWindow {i} · {records[i]['event']} · synthetic",
                  len(records), lambda axes, i: dashboard_draw(axes, records, reference_brier, i),
                  fps, lab.quick, (2, 3))
    if static is not None:
        screenshot(static, "Production monitoring · last replay window\nSynthetic events and delayed cohort metrics",
                   lambda axes: dashboard_draw(axes, records, reference_brier, len(records)-1), (2, 3))


def render_temporal(lab, path, patterns, fps):
    reference = lab.reference.raw[:, 0]
    grid = density_grid([reference, *[sample for steps in patterns.values() for _, sample, _ in steps]])
    first = {name: next((i for i, (_, _, d) in enumerate(steps)
                         if d.psi is not None and d.psi > PSI_ALERT), None)
             for name, steps in patterns.items()}

    def draw(axes, i):
        for axis, (name, steps) in zip(axes, patterns.items(), strict=True):
            parameter, sample, d = steps[i]
            detected = first[name]
            timing = f"first breach {detected}" if detected is not None and detected <= i else "no breach yet"
            density(axis, reference, sample, grid,
                    f"{name} · {parameter} · PSI {fmt(d.psi)}", "Feature value")
            axis.text(.02, .96, f"KS {d.ks:.3f} · {timing}", transform=axis.transAxes,
                      va="top", fontsize=8, color=ERROR if detected is not None and detected <= i else NEUTRAL)

    animation(path, lambda i: f"Temporal patterns · same baseline, different mechanisms\nFrame {i} · PSI > {PSI_ALERT:g} for illustration · synthetic",
              lab.frames, draw, fps, lab.quick)
