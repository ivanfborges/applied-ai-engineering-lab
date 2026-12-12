"""Shared styling and offline export helpers."""

from html import escape

import matplotlib.pyplot as plt
import plotly.io as pio
from matplotlib.animation import FuncAnimation, PillowWriter

PALETTE = {
    "ink": "#18253a", "muted": "#506178", "grid": "#dce4ee", "paper": "#f5f8fc",
    "stable": "#58677a", "healthy": "#087856", "regressed": "#b63b4d",
    "active": "#235bc4", "holding": "#ad571a",
}
VERSION_COLORS = [PALETTE[key] for key in ("stable", "healthy", "regressed")]
HTML_STYLE = """
:root{color:#18253a;background:#f5f8fc;font-family:system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}main{width:min(1280px,96%);margin:2rem auto}
header,section{background:white;border:1px solid #dce4ee;border-radius:14px;padding:1rem 1.35rem;margin-bottom:1rem}
h1,h2{margin:.25em 0 .45em}p{max-width:76ch;line-height:1.55}a{color:#174dab}
nav{display:flex;gap:.5rem 1rem;flex-wrap:wrap;margin:1.2rem 0}img{display:block;max-width:100%;height:auto}
.fields{display:flex;gap:1rem;flex-wrap:wrap;align-items:start}label{display:grid;gap:.3rem;font-weight:550}
input,select{font:inherit;max-width:13rem}input[type=range]{width:11.5rem}output{display:block;margin-top:.8rem;font-weight:600}
@media(max-width:600px){main{width:98%;margin:.4rem auto}header,section{padding:.65rem}}
"""


def configure_style():
    plt.rcParams.update({
        "figure.facecolor": PALETTE["paper"], "axes.facecolor": "white",
        "axes.edgecolor": PALETTE["grid"], "grid.color": PALETTE["grid"],
        "axes.labelcolor": PALETTE["ink"], "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["muted"], "ytick.color": PALETTE["muted"],
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "legend.frameon": False,
    })


def offline_page(title, body):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{HTML_STYLE}</style></head>'
        f'<body><main>{body}</main></body></html>'
    )


class Export:
    def __init__(self, directory, dpi, fps, quick, no_gif, show):
        self.directory = directory
        self.dpi = dpi
        self.fps = fps
        self.quick = quick
        self.no_gif = no_gif
        self.show = show
        self.artifacts = []
        self.module = ""
        for folder in ("figures", "animations", "interactive", "reports"):
            (directory / folder).mkdir()

    def record(self, path):
        self.artifacts.append({"module": self.module, "path": path.relative_to(self.directory).as_posix()})

    def png(self, name, figure):
        path = self.directory / "figures" / f"{name}.png"
        figure.savefig(path, dpi=self.dpi)
        self.record(path)
        if not self.show:
            plt.close(figure)

    def gif(self, name, figure, draw, frames):
        if not self.no_gif:
            path = self.directory / "animations" / f"{name}.gif"
            frames = list(frames)
            frames.extend([frames[-1]] * self.fps)
            animation = FuncAnimation(figure, draw, frames=frames, repeat=True, cache_frame_data=False)
            animation.save(path, writer=PillowWriter(fps=self.fps), dpi=min(100, self.dpi))
            self.record(path)
        plt.close(figure)

    def html(self, name, title, description, chart, controls="", script=""):
        chart.update_layout(
            template="plotly_white", paper_bgcolor="white", font_color=PALETTE["ink"],
            margin={"l": 60, "r": 36, "t": 48, "b": 68},
        )
        fragment = pio.to_html(
            chart, full_html=False, include_plotlyjs=True, div_id="plot",
            config={"responsive": True, "displaylogo": False},
            post_script=script or None, default_height="620px",
        )
        body = f'<header><h1>{escape(title)}</h1><p>{escape(description)}</p>{controls}</header>'
        body += f"<section>{fragment}</section>"
        path = self.directory / "interactive" / f"{name}.html"
        path.write_text(offline_page(title, body), encoding="utf-8")
        self.record(path)
