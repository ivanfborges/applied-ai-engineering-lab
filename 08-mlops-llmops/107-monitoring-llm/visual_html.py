"""Package interactive controls, data and Plotly into self-contained local HTML."""

from html import escape
import json
from pathlib import Path

from plotly.offline import get_plotlyjs


TOPIC = Path(__file__).resolve().parent
STYLE = """
:root{color-scheme:light;--paper:#f3f6fb;--panel:#fff;--ink:#142844;--muted:#465e76;
      --line:#d3deea;--accent:#175ca6}*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,sans-serif;margin:0}
main{max-width:1460px;margin:auto;padding:24px clamp(12px,3vw,42px) 40px}
header{max-width:960px;border-left:4px solid var(--accent);padding-left:16px;margin:0 0 20px}
h1{font-size:clamp(1.7rem,4vw,2.7rem);letter-spacing:-.04em;margin:0}h2{font-size:1.12rem;margin:0 0 6px}
p{margin:6px 0 12px}.muted{color:var(--muted)}.source{color:var(--muted);font-size:.85rem}
.controls,.panel,.metrics{background:var(--panel);border:1px solid var(--line);border-radius:10px}
.controls{padding:12px 15px;display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(155px,1fr))}
.field{display:flex;flex-direction:column;gap:3px;font-weight:620;min-width:0}.tick{flex-direction:row;align-items:center}
input,select,button{font:inherit;accent-color:var(--accent)}input[type=range]{width:100%}
select,button,input[type=number]{background:white;border:1px solid #9db1c6;border-radius:5px;color:var(--ink);padding:5px 8px}
button{cursor:pointer;color:var(--accent);font-weight:650}button:hover{background:#e8f3ff}
input:focus-visible,select:focus-visible,button:focus-visible,a:focus-visible{outline:3px solid #a45b12;outline-offset:2px}
output{font-weight:500;color:var(--muted);font-variant-numeric:tabular-nums}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:14px 0;padding:12px 15px}
.metrics>div{min-width:0;border-left:2px solid var(--line);padding-left:8px}.metrics dt{font-size:.84rem;color:var(--muted)}
.metrics dd{margin:0;font-size:1.08rem;font-weight:700;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.panel{padding:12px;min-width:0}
.panel.wide{grid-column:1/-1}.chart{width:100%;min-height:300px}.chart:empty{min-height:0}.large{min-height:510px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:650}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}
.table-wrap{overflow:auto}.narrative{display:grid;grid-template-columns:1fr 1.4fr;gap:12px;margin:12px 0}
.matrix{position:relative;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}
.matrix div{min-height:92px;background:#edf4fb;border:1px solid var(--line);padding:4px 7px;border-radius:5px}
.matrix b,.matrix span{display:block}.matrix small{display:block;color:var(--muted)}
.claim-notes{min-height:215px}.claim-line{padding:2px 5px;border-left:2px solid #2f79ad;margin:7px 0}
.claim-flight{position:fixed;z-index:3;background:#185b94;color:white;padding:3px 8px;border-radius:5px;
  pointer-events:none;transition:transform .40s ease,opacity .38s ease}
.events{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}.event{background:#edf4fb;border:1px solid var(--line);padding:4px 8px;border-radius:5px}
.event.alert{background:#fff0da;border-color:#c57b24}.event.recovered{background:#e8f5ef;border-color:#5d947a}
#status{margin-top:14px}.legend-note{padding-left:10px;border-left:3px solid #7a92aa}
@media(max-width:850px){.grid,.narrative{grid-template-columns:1fr}.large{min-height:440px}}
@media(prefers-reduced-motion:reduce){.claim-flight{transition:none}}
"""


def write_html(path: Path, name: str, title: str, question: str, data: dict) -> None:
    payload = json.dumps({"experiment": name, **data}, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    common = (TOPIC / "visual_interactive.js").read_text(encoding="utf-8")
    controller = (TOPIC / ("visual_dashboard.js" if name == "monitoring" else "visual_charts.js")).read_text(encoding="utf-8")
    path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)} · Day 107</title><style>{STYLE}</style></head>'
        '<body><main><header><p class="source">Day 107 · Monitoring LLM Applications · Synthetic lab</p>'
        f'<h1>{escape(title)}</h1><p>{escape(question)}</p></header>'
        '<section id="controls" class="controls" aria-label="Experiment controls"></section>'
        '<dl id="metrics" class="metrics" aria-label="Current metrics"></dl><div id="details"></div>'
        '<div id="plots" class="grid"></div><p id="status" role="status" class="muted">Loading local charts…</p>'
        '</main><script id="lab-data" type="application/json">' + payload + '</script>'
        '<script>' + get_plotlyjs() + '</script><script>"use strict";\n' + common + '\n' + controller
        + '\n</script></body></html>',
        encoding="utf-8",
    )
