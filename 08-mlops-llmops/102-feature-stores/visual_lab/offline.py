"""Standalone Plotly pages with native controls and no external assets."""

import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
from plotly.offline import get_plotlyjs

from .simulation import FEATURES, HOUR, FeatureHistory


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _safe_json(value) -> str:
    return json.dumps(json_value(value), allow_nan=False, ensure_ascii=True).replace("</", "<\\/")


def _write(path: Path, title: str, description: str, controls: str, script: str) -> None:
    path.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
body {{ margin:0; background:#eaf0f6; color:#18304a; font:16px/1.45 system-ui,sans-serif }}
main {{ max-width:1230px; margin:auto; padding:32px clamp(12px,4vw,42px) }}
h1 {{ font-size:clamp(24px,4vw,40px); letter-spacing:-.035em; margin:0 }}
p {{ max-width:85ch; margin:12px 0 22px }}
form {{ display:flex; gap:14px; flex-wrap:wrap; padding:14px; background:white; border:1px solid #b8c8d7 }}
form:empty {{ display:none }} label {{ display:grid; gap:4px; font-size:.88rem; font-weight:650 }}
select {{ color:#18304a; background:white; padding:5px 8px; font:inherit; max-width:100% }}
select:focus-visible {{ outline:3px solid #235c9f; outline-offset:2px }}
#lab-plot {{ margin-top:14px; border:1px solid #b8c8d7; background:white }}
output {{ display:block; margin:12px 0; white-space:pre-wrap }}
</style><script>{get_plotlyjs()}</script></head><body><main><h1>{html.escape(title)}</h1>
<p>{html.escape(description)}</p><form id="controls">{controls}</form>
<output id="status" aria-live="polite"></output><div id="lab-plot" aria-label="{html.escape(title)}"></div>
</main><script>{script}</script></body></html>""", encoding="utf-8")


def _controls(options: list[tuple[str, list, object]]) -> str:
    return "".join(f'<label>{html.escape(label)}<select id="control-{i}">' + "".join(
        f'<option{" selected" if item == default else ""}>{html.escape(str(item))}</option>' for item in values
    ) + "</select></label>" for i, (label, values, default) in enumerate(options))


def switchable_html(path: Path, title: str, description: str, options: list,
                    figures: dict[str, tuple], *, scroll_zoom: bool = False) -> None:
    plots = {}
    for key, (figure, status) in figures.items():
        plots[key] = [json.loads(pio.to_json(figure, remove_uids=True)), status]
    script = "const plots = " + _safe_json(plots) + ";\n" + f"const scrollZoom = {json.dumps(scroll_zoom)};\n" + """
const controls = document.querySelector('#controls');
function update() {
  const key = [...controls.querySelectorAll('select')].map(node => node.value).join('|');
  const [fig, status] = plots[key];
  document.querySelector('#status').textContent = status;
  Plotly.react('lab-plot', fig.data, fig.layout, {responsive:true, displaylogo:false, scrollZoom});
}
controls.addEventListener('change', update);
update();
"""
    _write(path, title, description, _controls(options), script)


def point_in_time_html(path: Path, history: FeatureHistory, entities: list[str],
                       cutoffs: pd.DatetimeIndex, ttl_hours: int) -> None:
    limits = sorted({4, 12, 24, 48, 72, ttl_hours})
    payload = {}
    for entity in entities:
        rows = history.records(entity, "v1").loc[lambda frame: ~frame["source_failed"]]
        window = rows[rows["event_time"].between(cutoffs[0] - 72 * HOUR, cutoffs[-1] + 48 * HOUR)]
        columns = ["event_time", "available_at", *FEATURES]
        last = None if rows.empty else rows.iloc[-1][columns].to_dict()
        selected = {}
        for cutoff in cutoffs:
            policies = {}
            for label, respect in (("Required", True), ("Ignored", False)):
                row = history.inspect(entity, cutoff, max(limits) * HOUR, respect_availability=respect).record
                policies[label] = None if row is None else row[columns].to_dict()
            selected[cutoff.isoformat()] = policies
        payload[entity] = {"rows": window[columns].to_dict("records"), "naive": last, "selected": selected}
    options = [("Entity", entities, entities[0]), ("Feature", list(FEATURES), "count_7d"),
               ("Prediction cutoff (UTC)", [value.isoformat() for value in cutoffs], cutoffs[len(cutoffs) // 2].isoformat()),
               ("TTL (hours)", limits, ttl_hours), ("Availability filter", ["Required", "Ignored"], "Required")]
    script = "const entities = " + _safe_json(payload) + ";\n" + """
const controls = document.querySelector('#controls');
const hours = 3600000;
const statuses = [['Eligible','#007c65','circle'], ['Future','#b83248','x'],
                  ['Delayed','#af5811','diamond'], ['Expired','#606e7e','triangle-up']];
function update() {
  const [entity, feature, time, ttl, policy] = [...controls.querySelectorAll('select')].map(node => node.value);
  const {rows, naive, selected} = entities[entity];
  const cutoff = Date.parse(time);
  const age = row => (cutoff - Date.parse(row.event_time)) / hours;
  const category = row => age(row) < 0 ? 'Future' : Date.parse(row.available_at) > cutoff ? 'Delayed' :
                          age(row) > Number(ttl) ? 'Expired' : 'Eligible';
  const traces = statuses.map(([name,color,symbol]) => {
    const records = rows.filter(row => category(row) === name);
    return {name, x:records.map(row=>row.event_time), y:records.map(row=>row[feature]),
      text:records.map(row=>`Available ${row.available_at}`), type:'scatter', mode:'markers',
      marker:{color,symbol,size:10}, hovertemplate:'%{x}<br>%{y}<br>%{text}<extra>%{fullData.name}</extra>'};
  });
  traces.push({name:'Publication clock', x:rows.map(row=>row.available_at), y:rows.map(row=>row[feature]),
    type:'scatter', mode:'markers', marker:{color:'#235c9f',symbol:'circle-open',size:9}});
  const candidate = selected[time][policy];
  const winner = candidate && age(candidate) <= Number(ttl) ? candidate : null;
  if (winner) traces.push({name:'Selected',x:[winner.event_time],y:[winner[feature]],type:'scatter',mode:'markers',
    marker:{color:category(winner)==='Delayed'?'#b83248':'#007c65',size:19,symbol:'star'}});
  const describe = row => row ? `${row[feature] ?? 'missing value'} · event ${row.event_time} · available ${row.available_at}` : 'missing record';
  document.querySelector('#status').textContent = `Selected ${describe(winner)}\nLatest overall ${describe(naive)}`;
  const layout = {title:{text:`${entity} · ${feature}`}, xaxis:{title:'UTC time', type:'date'},
    yaxis:{title:feature}, paper_bgcolor:'#f4f7fb', height:510, font:{color:'#18304a'},
    shapes:[{type:'line',x0:time,x1:time,yref:'paper',y0:0,y1:1,line:{color:'#18304a',dash:'dash'}}],
    legend:{orientation:'h',y:-0.2}};
  Plotly.react('lab-plot',traces,layout,{responsive:true,displaylogo:false});
}
controls.addEventListener('change',update);
update();
"""
    _write(path, "Point-in-time retrieval",
           "Synthetic feature history. Change the prediction cutoff and availability filter to see which revision a training row could have used.",
           _controls(options), script)
