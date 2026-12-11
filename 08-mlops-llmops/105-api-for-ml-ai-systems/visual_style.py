"""Shared offline render settings, evidence labels and bounded GIF writing."""

from dataclasses import dataclass
from html import escape
from pathlib import Path
import csv
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np


BG = "#101925"
PANEL = "#182535"
TEXT = "#eef5ff"
MUTED = "#b5c6d9"
GRAY = "#60748b"
BLUE = "#56b4ef"
GREEN = "#65d3aa"
RED = "#ff8492"
ORANGE = "#ffb35c"
PURPLE = "#c0a9ff"
PALETTE = (BLUE, PURPLE, ORANGE, GREEN, RED, "#8cd5e9", GRAY)


@dataclass
class Render:
    root: Path
    quick: bool

    @property
    def dpi(self):
        return 86 if self.quick else 120

    def path(self, name):
        folder = {".gif": "animations", ".png": "plots", ".html": "interactive", ".csv": "data"}[
            Path(name).suffix
        ]
        destination = self.root / folder / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        return destination

    def finish(self, fig, name, layout=True):
        if layout:
            fig.tight_layout(rect=(0.02, 0.105, 0.98, 0.865))
        fig.savefig(self.path(name), dpi=self.dpi, facecolor=BG)
        plt.close(fig)

    def animate(self, fig, name, frames, draw, fps=7):
        writer = PillowWriter(fps=fps)
        with writer.saving(fig, self.path(name), dpi=self.dpi):
            for frame in frames:
                draw(frame)
                writer.grab_frame(facecolor=BG)
        plt.close(fig)

    def html(self, fig, name, evidence):
        fig.update_layout(
            template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
            font={"color": TEXT, "family": "Arial, sans-serif"}, height=710,
            margin={"l": 35, "r": 35, "t": 100, "b": 72},
        )
        title = fig.layout.title.text
        fig.update_layout(title_text=f"{title}<br><sup>{evidence}</sup>")
        chart = fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False})
        self.path(name).write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><style>body{{margin:0;background:{BG}}}</style>'
            f'<body>{chart}</body></html>',
            encoding="utf-8",
        )

    def csv(self, name, rows):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with self.path(name).open("w", encoding="utf-8", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=keys)
            table.writeheader()
            table.writerows(rows)


def style_axis(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRAY)
    ax.grid(color=GRAY, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def figure(title, evidence, caption, *, rows=1, cols=1, size=(9.4, 5.0)):
    fig, axes = plt.subplots(rows, cols, figsize=size, facecolor=BG, squeeze=False)
    heading(fig, title, evidence, caption)
    for ax in axes.flat:
        style_axis(ax)
    return fig, axes


def heading(fig, title, evidence, caption):
    fig.text(0.055, 0.963, title, color=TEXT, size=17, weight="bold", va="top")
    fig.text(0.945, 0.897, evidence.upper(), color=BLUE, size=8.5, weight="bold", ha="right", va="center")
    wrapped = fill(caption, width=int(fig.get_figwidth() * 12))
    fig.text(0.055, 0.05, wrapped, color=MUTED, size=9, va="center", linespacing=1.25)


def legend(ax, **kwargs):
    result = ax.legend(facecolor=BG, edgecolor=GRAY, labelcolor=TEXT, fontsize=8.5, **kwargs)
    result.get_title().set_color(TEXT)
    return result


def canvas(title, evidence, caption, *, size=(9.4, 5.0)):
    fig = plt.figure(figsize=size, facecolor=BG)
    heading(fig, title, evidence, caption)
    ax = fig.add_axes((0.055, 0.1, 0.89, 0.77))
    reset_canvas(ax)
    return fig, ax


def reset_canvas(ax):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def table(render, filename, title, evidence, caption, columns, rows, widths):
    fig, ax = canvas(title, evidence, caption, size=(11.6, 5.5))
    matrix = ax.table(
        cellText=rows, colLabels=columns, colWidths=widths, cellLoc="left",
        bbox=(0.02, 0.12, 0.96, 0.76),
    )
    matrix.auto_set_font_size(False)
    matrix.set_fontsize(9.5)
    for (row, _), cell in matrix.get_celld().items():
        cell.set_facecolor(BLUE if row == 0 else PANEL if row % 2 else BG)
        cell.set_edgecolor(GRAY)
        cell.set_linewidth(0.55)
        cell.set_text_props(color=BG if row == 0 else TEXT, weight="bold" if row == 0 else "normal")
    render.finish(fig, filename, layout=False)


def time_frames(end, quick):
    return np.linspace(0, end, 16 if quick else 40)
