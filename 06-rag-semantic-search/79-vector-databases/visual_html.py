"""Standalone offline Plotly pages with real local controls and embedded data."""

import html
import json
import os
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def page(path, mode, title, description, payload):
    payload = json.dumps(payload, default=json_default, allow_nan=False).replace("</", "<\\/")
    source = Path(__file__).with_name("visual_controls.js").read_text(encoding="utf-8")
    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>''' + html.escape(title) + '''</title>
<style>body{font:16px system-ui,sans-serif;color:#172b4d;background:#f3f6fa;margin:0;padding:24px;max-width:1440px;margin:auto}
h1{margin:4px 0 12px;font-size:30px}p{max-width:1050px;line-height:1.55}#controls{display:flex;flex-wrap:wrap;gap:14px;margin:18px 0}
label{display:grid;gap:6px;font-weight:600;font-size:14px}input,select,button{font:inherit;padding:7px;max-width:180px}
input[type=range]{width:170px}#status{display:block;padding:14px;background:white;border-left:5px solid #0072B2;white-space:pre-wrap}
#plot{background:white;min-height:580px;margin:16px 0}table{background:white;border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:9px;border-bottom:1px solid #cbd5e1}small{display:block;margin:10px 0;color:#475569}
@media(max-width:600px){body{padding:10px}h1{font-size:24px}#plot{min-height:460px}table{font-size:12px}}
</style><script>''' + get_plotlyjs() + '''</script></head><body><h1>''' + html.escape(title) + '''</h1><p>''' + html.escape(description) + '''</p>
<div id="controls"></div><output id="status" role="status"></output><div id="plot"></div><div id="table"></div>
<small>Offline educational laboratory · synthetic data or explicit theoretical calculations · author interpretation review required.</small>
<script>const MODE=''' + json.dumps(mode) + ";const DATA=" + payload + ";\n" + source + "</script></body></html>"
    Path(path).write_text(document, encoding="utf-8")


def gallery(folder, sources=None):
    """Index all artifact types; later source folders override revised filenames."""
    sources = [folder] if sources is None else sources
    files = {}
    for source in sources:
        for path in sorted(source.iterdir()):
            if path.is_file() and path.name[:2].isdigit() and path.suffix in (".html", ".gif", ".png", ".csv", ".json"):
                files[path.name] = path
    questions = ["Vector space", "Metrics and normalization", "Exhaustive search", "Hierarchical graph",
                 "IVF partitions", "Product quantization", "Compare search work", "Measured FAISS sweeps",
                 "Dimensionality and projection", "Metadata eligibility", "Hybrid rank fusion",
                 "Retrieval architecture", "Storage calculator"]
    sections = []
    for number, title in enumerate(questions, 1):
        items = []
        for name, path in sorted(files.items()):
            if name.startswith(f"{number:02d}_"):
                target = Path(os.path.relpath(path, folder)).as_posix()
                items.append(f'<li><a href="{html.escape(target)}">{html.escape(name)}</a> <small>{path.stat().st_size:,} B</small></li>')
        if items:
            sections.append(f'<section><h2>{number:02d} · {title}</h2><ul>{"".join(items)}</ul></section>')
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 79 lab</title><style>body{font:16px system-ui;max-width:1150px;margin:35px auto;padding:16px;background:#f3f6fa;color:#172b4d}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}section{background:white;padding:16px;border:1px solid #dce4ef}li{margin:12px 0;overflow-wrap:anywhere}small{color:#64748b}h2{font-size:20px}</style><body><h1>Day 79 · Vector retrieval laboratory</h1><p>Choose a learning question. HTMLs are offline explorers; GIFs replay educational states; CSVs contain calculated or measured results. All semantic coordinates are authored or synthetic. FAISS measurements are separate from educational traces. Interpretation review remains pending.</p><main>' + ''.join(sections) + '</main></body></html>'
    (folder / "index.html").write_text(document, encoding="utf-8")
