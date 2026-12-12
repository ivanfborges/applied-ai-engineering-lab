"""Consistent offline Plotly, Matplotlib and Pillow exports."""

from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.io as pio

INK = "#152641"
MUTED = "#526580"
BLUE = "#2866b0"
TEAL = "#087d73"
GOLD = "#b75420"
RED = "#a53c58"
PALE = "#e7edf5"
TIER_COLORS = (TEAL, BLUE, RED)

CSS = """
body{background:#f4f7fb;color:#152641;font:16px system-ui,sans-serif;margin:24px auto;padding:0 18px;max-width:1440px}
a{color:#164e91} header,p{max-width:100ch} nav{display:flex;flex-wrap:wrap;gap:.8rem}
section,article,.controls{background:white;padding:14px 18px;border:1px solid #d6dfeb;border-radius:8px;margin:12px 0}
.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center}
.controls label{display:flex;gap:7px;align-items:center}
input[type=number]{width:6em} output{font-weight:650}
img{max-width:100%;height:auto} summary{cursor:pointer} .links{line-height:1.85}
@media(max-width:680px){body{margin:8px auto}.controls label{flex-wrap:wrap}}
"""


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": "#a3b4c9",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": PALE, "grid.alpha": 1.0,
        "figure.facecolor": "#f4f7fb", "savefig.facecolor": "#f4f7fb",
    })


def page(title, body):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'
    )


class Export:
    def __init__(self, directory, dpi, fps, duration, no_gif):
        self.directory = Path(directory)
        self.dpi = dpi
        self.fps = fps
        self.frames = max(2, round(fps * duration))
        self.no_gif = no_gif
        self.files = []

    def write(self, name, content):
        (self.directory / name).write_text(content, encoding="utf-8")

    def png(self, name, fig):
        fig.savefig(self.directory / name, dpi=max(135, self.dpi), bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        self.files.append(name)

    def gif(self, name, fig, render):
        if not self.no_gif:
            animation = FuncAnimation(fig, render, frames=self.frames, cache_frame_data=False)
            animation.save(self.directory / name, writer=PillowWriter(fps=self.fps), dpi=self.dpi)
            self.files.append(name)
        plt.close(fig)

    def html(self, name, fig, title, explanation, *, controls="", script=""):
        fig.update_layout(
            template="plotly_white", font={"family": "system-ui, sans-serif", "color": INK, "size": 14},
            paper_bgcolor="#ffffff", margin={"l": 65, "r": 35, "t": 55, "b": 65},
            colorway=[BLUE, TEAL, GOLD, RED, "#7756a5"], height=650,
        )
        chart = pio.to_html(
            fig, full_html=False, include_plotlyjs=True, div_id="chart",
            default_width="100%", config={"responsive": True, "displaylogo": False},
            post_script=script or None,
        )
        body = (
            f"<header><h1>{escape(title)}</h1><p>{escape(explanation)}</p>"
            '<p>Synthetic workload and fictional prices</p><p><a href="index.html">Lab contents</a></p></header>'
            f"{controls}{chart}"
        )
        self.write(name, page(title, body))
        self.files.append(name)
