"""Headless image export and self-contained Plotly presentation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import plotly.graph_objects as go

BLUE = "#2166ac"
PURPLE = "#7845a8"
GREEN = "#008479"
RED = "#b63d52"
ORANGE = "#ab5b00"
GRAY = "#59697c"
INK = "#172b46"
PAPER = "#f2f6fb"
PALETTE = [BLUE, PURPLE, GREEN, RED, ORANGE, GRAY, "#0e789c", "#a05c92", "#505b25"]


class Exporter:
    def __init__(self, root, *, quick=False, no_gif=False):
        self.root = Path(root)
        self.quick = quick
        self.no_gif = no_gif
        self.paths = []

    def path(self, folder, name):
        path = self.root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def csv(self, table, name):
        path = self.path("metrics", name)
        table.to_csv(path, index=False)
        self.paths.append(path)

    def html(self, figure, name, title, subtitle, *, height=620):
        figure.update_layout(
            title=dict(text=f"{title}<br><sup>{subtitle} · Synthetic data</sup>", x=0.04),
            template="plotly_white", height=height, colorway=PALETTE,
            paper_bgcolor=PAPER, plot_bgcolor="white", font=dict(family="Arial", color=INK, size=13),
            margin=dict(l=72, r=44, t=118, b=72), hoverlabel=dict(namelength=-1),
        )
        path = self.path("interactive", name)
        figure.write_html(
            path, include_plotlyjs=True, full_html=True, div_id=path.stem,
            config={"displaylogo": False, "responsive": True, "scrollZoom": True},
        )
        self.paths.append(path)

    def image(self, name, draw):
        with plt.rc_context(_STYLE):
            fig = plt.figure(figsize=(9.5, 5.4), dpi=100, layout="constrained")
            try:
                draw(fig)
                path = self.path("figures", name)
                fig.savefig(path, dpi=125, facecolor=fig.get_facecolor())
                self.paths.append(path)
            finally:
                plt.close(fig)

    def gif(self, name, frames, draw):
        if self.no_gif:
            return
        fps = 8 if self.quick else 10
        holds = 3 if self.quick else 6
        timeline = [frame for frame in frames for _ in range(holds)]
        timeline.extend([frames[-1]] * fps)
        with plt.rc_context(_STYLE):
            fig = plt.figure(figsize=(8.5, 4.8), dpi=90, layout="constrained")

            def render(frame):
                fig.clear()
                draw(fig, frame)

            try:
                animation = FuncAnimation(fig, render, frames=timeline, interval=1000 / fps)
                path = self.path("animations", name)
                animation.save(path, writer=PillowWriter(fps=fps), dpi=90)
                self.paths.append(path)
            finally:
                plt.close(fig)


_STYLE = {
    "axes.edgecolor": "#a4b4c6", "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 12, "figure.facecolor": PAPER, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "font.size": 10, "grid.alpha": 0.22,
}


def caption(fig, title, subtitle):
    fig.suptitle(f"{title}\n{subtitle} | SYNTHETIC", fontsize=13, fontweight="bold")


def choose_scenario(figure, groups, *, title="Scenario"):
    """Display one group of adjacent traces for each selectable scenario."""
    buttons = []
    start = 0
    for label, count in groups:
        visible = [start <= i < start + count for i in range(len(figure.data))]
        buttons.append(dict(label=label, method="update", args=[{"visible": visible}]))
        start += count
    if not buttons or start != len(figure.data):
        raise ValueError("Scenario group sizes must partition Plotly traces")
    for i, visible in enumerate(buttons[0]["args"][0]["visible"]):
        figure.data[i].visible = visible
    figure.update_layout(updatemenus=[dict(
        type="dropdown", buttons=buttons, x=1, xanchor="right", y=1.08, yanchor="bottom"
    )])
    figure.add_annotation(x=1, y=1.07, xref="paper", yref="paper", text=title, showarrow=False,
                          xanchor="right", yanchor="top", font=dict(size=11))


def bars(ax, names, values, *, color=BLUE, label=None):
    ax.bar(names, values, color=color, label=label)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def plotly_bars(names, values, *, name, color=BLUE, row_text=None):
    return go.Bar(x=list(names), y=list(values), name=name, marker_color=color,
                  text=row_text, hovertemplate="%{x}<br>%{y:.3g}<extra>%{fullData.name}</extra>")


def classification_heatmap(matrix, *, metrics):
    labels = ["Pass", "Failure"]
    details = " · ".join(f"{key} {value:.2f}" if value is not None else f"{key} undefined"
                         for key, value in metrics.items())
    return go.Heatmap(
        x=labels, y=labels, z=matrix, texttemplate="%{z}",
        colorscale=[[0, PAPER], [1, BLUE]],
        hovertemplate=f"Reference %{{y}} / judged %{{x}}: %{{z}}<extra>{details}</extra>",
        colorbar=dict(title="Cases"),
    )


def mpl_confusion(ax, matrix):
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pass", "Failure"],
           yticklabels=["Pass", "Failure"], xlabel="Judged label", ylabel="Reference label")
    max_count = np.max(matrix)
    for (r, c), key in np.ndenumerate(np.array([["TN", "FP"], ["FN", "TP"]])):
        value = matrix[r][c]
        ax.text(c, r, f"{key}\n{value}", ha="center", va="center", fontsize=13,
                color="white" if value > 0.55 * max_count else INK)
