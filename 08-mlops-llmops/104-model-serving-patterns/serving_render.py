"""Offline HTML, static figures, and lightweight GIF rendering for Day 104."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.animation import PillowWriter
from plotly.io import to_html

INK = "#14283c"
MUTED = "#486079"
BG = "#f3f7fb"
LINE = "#d8e4ee"
COLORS = {
    "online": "#1865be", "stream": "#008071", "async": "#7744b4",
    "wait": "#b65a16", "batch": "#50657b", "error": "#b52f43",
    "done": "#17784a", "warm": "#156b87", "cold": "#98428c",
}

CSS = """
:root{color-scheme:light;--ink:#14283c;--muted:#486079;--line:#d8e4ee;--blue:#185da8}
*{box-sizing:border-box}
body{margin:0;background:#f3f7fb;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:2rem clamp(1rem,4vw,3rem) 4rem}
h1,h2{line-height:1.15;letter-spacing:-.035em}h1{font-size:clamp(2.15rem,5vw,3.75rem);margin:.5rem 0 1rem}
h2{font-size:1.28rem;margin:.25rem 0 .65rem}p{max-width:78ch;margin:.7rem 0}
a{color:var(--blue)}a:focus-visible,input:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid #1865be;outline-offset:4px}
figure,.card,.controls{margin:1.2rem 0;background:white;border:1px solid var(--line);border-radius:14px;padding:1rem}
figure{overflow:auto}figure img{display:block;max-width:100%;height:auto;margin:auto}
.controls,.grid{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr))}
.controls label{display:grid;align-content:start;gap:.3rem;font-weight:600}
input,select,button{font:inherit;max-width:100%}input[type=range]{width:100%;accent-color:var(--blue)}
.controls output{grid-column:1/-1;color:var(--muted);font-variant-numeric:tabular-nums}
.card{margin:0}.card ul{margin:0;padding-left:1.3rem}.card li{margin:.25rem 0}
.kind{display:block;color:var(--muted);font-variant-numeric:tabular-nums;font-weight:650}
"""

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
    "axes.grid": True, "grid.color": LINE, "axes.axisbelow": True,
})


def chart(fig: go.Figure, title: str, *, height: int = 520) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 21}},
        template="plotly_white", height=height, autosize=True,
        margin={"l": 58, "r": 35, "t": 85, "b": 62},
        colorway=list(COLORS.values()), paper_bgcolor="white", plot_bgcolor="#f8fafc",
        font={"family": "system-ui, sans-serif", "color": INK},
    )
    return fig


def html_shell(title: str, content: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{CSS}</style></head>"
        f"<body><main>{content}</main></body></html>"
    )


class Gallery:
    def __init__(self, root: Path, quick: bool):
        self.root = root
        self.frames = 26 if quick else 44
        self.fps = 7 if quick else 9
        self.files: list[str] = []

    def path(self, name: str) -> Path:
        kind = {".png": "figures", ".gif": "animations", ".html": "interactive",
                ".csv": "metrics", ".json": "metrics"}[Path(name).suffix]
        path = self.root / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.files.append(f"{kind}/{name}")
        return path

    def html(self, name: str, title: str, kind: str, explanation: str,
             fig=None, *, controls: str = "", script: str = "", gif: str = "") -> None:
        content = (
            '<nav><a href="../index.html">All experiments</a></nav>'
            f'<span class="kind">{escape(kind)}</span><h1>{escape(title)}</h1>'
            f"<p>{escape(explanation)}</p>{controls}"
        )
        if fig is not None:
            content += "<figure>" + to_html(
                fig, full_html=False, include_plotlyjs=True, include_mathjax=False,
                div_id="experiment-chart", post_script=script or None, config={"responsive": True, "displaylogo": False},
            ) + "</figure>"
        if gif:
            content += f'<figure><img src="../animations/{escape(gif)}" alt="{escape(title)} replay"></figure>'
        if script and fig is None:
            content += f"<script>{script}</script>"
        self.path(name).write_text(html_shell(title, content), encoding="utf-8")

    def png(self, name: str, figure) -> None:
        try:
            figure.savefig(self.path(name), dpi=135, bbox_inches="tight")
        finally:
            plt.close(figure)

    def gif(self, name: str, figure, draw, times) -> None:
        try:
            writer = PillowWriter(fps=self.fps)
            with writer.saving(figure, self.path(name), dpi=82):
                for now in times:
                    draw(float(now))
                    writer.grab_frame()
                for _ in range(3):
                    writer.grab_frame()
        finally:
            plt.close(figure)

    def csv(self, name: str, rows: list[dict]) -> None:
        with self.path(name).open("w", encoding="utf-8", newline="") as target:
            fields = list(dict.fromkeys(field for row in rows for field in row))
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def json(self, name: str, payload) -> None:
        self.path(name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Span:
    row: str
    start: float
    end: float
    color: str
    label: str


@dataclass(frozen=True)
class Panel:
    title: str
    rows: list[str]
    spans: list[Span]


def timeline_gif(gallery: Gallery, name: str, title: str, subtitle: str, panels: list[Panel],
                 end: float, *, stats=None) -> None:
    columns = 2 if len(panels) >= 2 else 1
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(11, 5.8 if rows == 2 else 4.6), squeeze=False)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.13, top=0.79, wspace=0.29, hspace=0.49)
    fig.text(0.05, 0.947, title, size=20, color=INK, weight="bold")
    fig.text(0.05, 0.887, subtitle, size=9, color=MUTED)
    clock = fig.text(0.95, 0.947, "", ha="right", size=11, color=INK, family="monospace")
    moving = []
    for axis, panel in zip(axes.flat, panels):
        coordinates = {row: len(panel.rows) - index - 1 for index, row in enumerate(panel.rows)}
        axis.set(xlim=(0, end), ylim=(-0.7, len(panel.rows) - 0.3),
                 yticks=list(coordinates.values()), yticklabels=panel.rows, xlabel="Simulated time (s)")
        axis.set_title(panel.title, loc="left", y=1.15 if stats else 1.03, pad=0, fontsize=11, weight="semibold")
        axis.tick_params(axis="both", labelsize=8)
        axis.grid(axis="x")
        axis.grid(axis="y", visible=False)
        cursor = axis.axvline(0, color=INK, alpha=0.65, lw=1)
        counter = axis.text(0, 1.045, "", transform=axis.transAxes, ha="left", size=7, color=MUTED)
        artists = []
        for span in panel.spans:
            row = coordinates[span.row]
            bar = axis.barh(row, 0, left=span.start, color=COLORS[span.color], height=0.59, alpha=0.94)[0]
            head, = axis.plot([], [], marker="o", markersize=4, color=COLORS[span.color], zorder=5)
            label = axis.text((span.start + span.end) / 2, row, span.label, color="white",
                              ha="center", va="center", size=6.4, visible=False)
            artists.append((span, bar, head, label, row))
        moving.append((cursor, counter, artists))
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)

    def draw(now):
        clock.set_text(f"t = {now:5.2f} s")
        for index, (cursor, counter, artists) in enumerate(moving):
            cursor.set_xdata([now, now])
            if stats is not None:
                counter.set_text(stats(index, now))
            for span, bar, head, label, row in artists:
                width = max(0, min(now, span.end) - span.start)
                bar.set_width(width)
                head.set_data([now], [row]) if span.start <= now < span.end else head.set_data([], [])
                label.set_visible(bool(span.label) and now >= span.end and (span.end - span.start) / end > 0.12)

    gallery.gif(name, fig, draw, np.linspace(0, end, gallery.frames))


def timeline_html(gallery: Gallery, name: str, title: str, explanation: str,
                  panels: list[Panel], end: float, *, stats=None, gif: str = "",
                  kind: str = "Simulated event replay") -> None:
    fig = go.Figure()
    ordered_rows = [f"{panel.title} / {row}" for panel in panels for row in panel.rows]
    for color in COLORS:
        spans = [(panel, span) for panel in panels for span in panel.spans if span.color == color]
        if spans:
            fig.add_bar(
                name=color.title(), orientation="h", marker_color=COLORS[color],
                x=[span.end - span.start for _, span in spans],
                y=[f"{panel.title} / {span.row}" for panel, span in spans],
                base=[span.start for _, span in spans],
                customdata=[[span.start, span.end, span.label] for _, span in spans],
                hovertemplate="%{y}<br>%{customdata[2]}<br>%{customdata[0]:.3f} → %{customdata[1]:.3f} s<extra></extra>",
            )
    fig.update_layout(barmode="overlay", xaxis_title="Simulated time (s)")
    fig.update_yaxes(categoryorder="array", categoryarray=ordered_rows, autorange="reversed")
    fig.add_vline(x=0, line_color=INK, line_width=2)
    samples = [round(float(t), 6) for t in np.linspace(0, end, 101)]
    labels = [[stats(i, t) for i in range(len(panels))] for t in samples] if stats else [[] for _ in samples]
    controls = (
        '<div class="controls"><label>Replay position<input id="clock" type="range" min="0" max="100" '
        'value="0" step="1"></label><div><button id="play" type="button">Play</button></div>'
        '<output id="readout" aria-live="off"></output></div>'
    )
    script = "const times=" + json.dumps(samples) + ";const labels=" + json.dumps(labels) + ";" + """
const clock=document.querySelector('#clock'), play=document.querySelector('#play');
const out=document.querySelector('#readout'), plot=document.querySelector('#experiment-chart');
let timer=null;
function update(){
  const i=Number(clock.value), time=times[i];
  out.textContent='t = '+time.toFixed(2)+' s'+(labels[i].length ? ' · '+labels[i].join(' | ') : '');
  Plotly.relayout(plot, {'shapes[0].x0':time, 'shapes[0].x1':time});
}
function pause(){clearInterval(timer);timer=null;play.textContent='Play'}
clock.addEventListener('input', update);
play.addEventListener('click', ()=>{
  if(timer){pause();return}
  if(Number(clock.value)===100) clock.value=0;
  play.textContent='Pause';update();
  timer=setInterval(()=>{clock.value=Number(clock.value)+1;update();if(Number(clock.value)===100)pause()},75);
});
update();
"""
    gallery.html(name, title, kind, explanation, chart(fig, title, height=max(490, 26 * len(ordered_rows) + 140)),
                 controls=controls, script=script, gif=gif)


def path_gif(gallery: Gallery, name: str, title: str, caption: str,
             routes: list[tuple[list[str], str, list[tuple[float, float]]]], end: float,
             *, status=None, node_colors: dict[str, str] | None = None) -> None:
    """Animate multiple timed items along labeled component paths."""
    node_colors = node_colors or {}
    fig, axis = plt.subplots(figsize=(12, 5 if len(routes) >= 3 else 4.4))
    fig.subplots_adjust(left=0.035, right=0.98, top=0.8, bottom=0.08)
    fig.text(0.05, 0.935, title, size=20, color=INK, weight="bold")
    fig.text(0.05, 0.868, caption, size=9, color=MUTED)
    clock = fig.text(0.95, 0.935, "", ha="right", family="monospace", size=10, color=INK)
    axis.set(xlim=(0, 1), ylim=(-0.55, len(routes) - 0.15))
    axis.axis("off")
    dots = []
    for index, (nodes, category, jobs) in enumerate(routes):
        coordinates = np.linspace(0.05, 0.95, len(nodes))
        y = len(routes) - index - 1
        axis.plot([coordinates[0], coordinates[-1]], [y, y], color=LINE, lw=4)
        shades = [COLORS[node_colors.get(node, category)] for node in nodes]
        axis.scatter(coordinates, [y] * len(nodes), s=100, color=shades, zorder=4)
        for x, node in zip(coordinates, nodes):
            axis.text(x, y + 0.15, node, ha="center", va="bottom", size=8, color=INK)
        for job_index, (start, duration) in enumerate(jobs):
            dot, = axis.plot([], [], marker="o", markersize=8, color=COLORS[category],
                             markeredgecolor="white", zorder=6)
            dots.append((dot, y - 0.07 - (job_index % 3) * 0.065, start, duration, coordinates, shades))
    status_text = axis.text(0.05, -0.48, "", fontsize=9, color=MUTED)

    def draw(now):
        clock.set_text(f"t = {now:5.2f} s")
        for dot, y, start, duration, coordinates, shades in dots:
            if start <= now <= start + duration:
                progress = (now - start) / duration * len(coordinates)
                position = np.interp(progress - 0.5, np.arange(len(coordinates)), coordinates)
                dot.set_color(shades[min(int(progress), len(shades) - 1)])
                dot.set_data([position], [y])
            else:
                dot.set_data([], [])
        if status:
            status_text.set_text(status(now))

    gallery.gif(name, fig, draw, np.linspace(0, end, gallery.frames))
