
"""Standalone Plotly exports for the visual monitoring lab."""

from html import escape
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from visual_data import BETA, draws
from visual_experiments import BRIER_INCREASE, PSI_ALERT, SCORE_ALERT

COLORS = ("#2769ad", "#c8681e", "#14766e", "#af3349", "#7054a2", "#667587")
CONFIG = {"responsive": True, "displaylogo": False, "scrollZoom": True}


def surface(path, means, concepts, metrics, size):
    labels = {
        "accuracy": ("Accuracy", "Viridis"), "auc": ("ROC-AUC", "Viridis"),
        "brier": ("Brier score", "Magma"), "log_loss": ("Log loss", "Magma"),
        "score_wasserstein": ("Score W1 (probability units)", "Cividis"),
        "feature_wasserstein": ("Feature W1 (feature units)", "Cividis"),
    }
    fig = go.Figure()
    buttons = []
    for name, values in metrics.items():
        title, scale = labels[name]
        fig.add_surface(
            x=means.tolist(), y=concepts.tolist(), z=values.tolist(), visible=name=="brier",
            colorscale=scale, colorbar={"title": title, "len": .65},
            hovertemplate="Mean shift %{x:+.2f}<br>Concept %{y:+.2f}<br>"+title+" %{z:.4f}<extra></extra>",
            name=title,
        )
        buttons.append(dict(label=title, method="update",
                            args=[{"visible": [key == name for key in metrics]}, {"scene.zaxis.title.text": title}]))
    fig.update_layout(
        template="plotly_white",
        title={"text": f"Drift and performance · frozen synthetic model<br><sup>{size:,} paired rows per condition</sup>"},
        margin={"t": 120, "l": 10, "r": 15, "b": 10},
        paper_bgcolor="#eff3f8",
        scene={
            "xaxis_title": "Feature mean shift", "yaxis_title": "Concept coefficient",
            "zaxis_title": "Brier score", "uirevision": "monitoring-camera",
            "camera": {"eye": {"x": 1.5, "y": -1.65, "z": 1.12}},
        },
        updatemenus=[{"buttons": buttons, "active": list(metrics).index("brier"),
                      "x": .035, "y": 1.0, "xanchor": "left", "yanchor": "top"}],
        uirevision="monitoring-camera",
        autosize=True,
    )
    fig.write_html(path, include_plotlyjs=True, config=CONFIG, default_height="95vh")


def joint_density(path, quick):
    axis = np.linspace(-3.4, 3.4, 55 if quick else 70)
    x, y = np.meshgrid(axis, axis)
    correlations = np.linspace(.8, -.8, 9 if quick else 17)
    fig = go.Figure()
    steps = []
    for index, rho in enumerate(correlations):
        variance = 1-rho**2
        density = np.exp(-(x*x-2*rho*x*y+y*y)/(2*variance))/(2*np.pi*np.sqrt(variance))
        fig.add_surface(
            x=axis.tolist(), y=axis.tolist(), z=density.tolist(), visible=index==0,
            colorscale="Cividis", cmin=0, cmax=1/(2*np.pi*.6),
            colorbar={"title": "Density", "len": .62},
            hovertemplate="X1 %{x:.2f}<br>X2 %{y:.2f}<br>Joint density %{z:.4f}<extra></extra>",
        )
        steps.append({"label": f"{rho:+.2f}", "method": "update",
                      "args": [{"visible": [i == index for i in range(len(correlations))]}]})
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#eff3f8", uirevision="joint-camera",
        title={"text": "Joint Gaussian density<br><sup>Each marginal stays N(0, 1) · reference correlation +0.80</sup>"},
        sliders=[{"currentvalue": {"prefix": "Production correlation "}, "steps": steps, "pad": {"t": 25}}],
        margin={"t": 83, "l": 10, "r": 10, "b": 48},
        scene={"xaxis_title": "Feature X1", "yaxis_title": "Feature X2", "zaxis_title": "Joint density",
               "zaxis": {"range": [0, .28]}, "uirevision": "joint-camera",
               "camera": {"eye": {"x": 1.3, "y": -1.65, "z": 1.04}}},
    )
    fig.write_html(path, include_plotlyjs=True, config=CONFIG, default_height="95vh")


CSS = """
:root{color-scheme:light;--paper:#eff3f8;--ink:#172e4c;--text:#405873;--line:#d6e0eb;
      --white:#fff;--blue:#2769ad;--teal:#14766e;--red:#af3349}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);
     font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
main{max-width:1370px;margin:auto;padding:24px 28px 36px}
header{margin:0 0 20px}
h1{font-size:clamp(24px,3.7vw,39px);line-height:1.15;letter-spacing:-.03em;margin:0 0 8px}
h2{font-size:16px;margin:0 0 12px}
p{margin:0;color:var(--text);max-width:85ch}
.controls,.panel,.stat{background:var(--white);border:1px solid var(--line);border-radius:10px}
.controls{padding:16px 19px;margin-bottom:14px}
.controls-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px 20px}
label{display:block;font-weight:600;font-size:13px}
label input[type=range]{display:block;width:100%;margin:7px 0;accent-color:var(--blue)}
output{font-weight:550;font-variant-numeric:tabular-nums;color:#214b73}
select,button{font:inherit;border:1px solid #839ab4;border-radius:6px;color:var(--ink);background:white;padding:6px 9px}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--blue);outline-offset:3px}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.panel{padding:12px 8px 0;min-width:0}
.panel h2{padding:0 10px;margin:0}
.plot{height:286px;min-width:0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:8px;margin-bottom:14px}
.stat{padding:8px 10px;font-size:12px;color:var(--text)}
.stat strong{display:block;color:var(--ink);font-size:20px;font-variant-numeric:tabular-nums;line-height:1.15}
.note{margin-top:12px;font-size:13px}
#status{min-height:1.5em;margin-top:10px;color:var(--ink)}
@media(max-width:750px){main{padding:18px 12px}.charts{grid-template-columns:1fr}.plot{height:266px}}
"""

PLOT_HELPERS = """
const colors = PAYLOAD.colors;
const $ = id => document.getElementById(id);
const config = {responsive:true, displaylogo:false, modeBarButtonsToRemove:['lasso2d','select2d']};
function line(name, x, y, color, dash='solid') {
  return {type:'scatter',mode:'lines',name,x,y,connectgaps:false,line:{color,width:2,dash},
          hovertemplate:'%{x:.2f} · %{y:.4f}<extra>'+name+'</extra>'};
}
function plot(id, traces, xLabel, yLabel, extra={}) {
  return Plotly.react(id,traces,{
    margin:{l:62,r:20,b:54,t:20}, font:{color:'#233c5a',size:12},
    legend:{orientation:'h',y:1.17,x:0,font:{size:10}},
    xaxis:{title:{text:xLabel},gridcolor:'#e7eef5',automargin:true,...extra.xaxis},
    yaxis:{title:{text:yLabel},gridcolor:'#e7eef5',automargin:true,...extra.yaxis},
    shapes:extra.shapes||[], annotations:extra.annotations||[], uirevision:id,
    paper_bgcolor:'white',plot_bgcolor:'white',hovermode:'closest'
  },config);
}
function stats(items) {
  const cells = items.map(([label,value])=>{
    const cell = document.createElement('div'); cell.className='stat';
    const number=document.createElement('strong'); number.textContent=value;
    cell.append(number,label); return cell;
  });
  $('summary').replaceChildren(...cells);
}
const fmt = value => value==null ? 'Pending' : value.toFixed(3);
"""


def page(path: Path, title: str, description: str, controls: str, charts: tuple,
         note: str, payload: dict, script: str) -> None:
    panels = "".join(
        f'<section class="panel"><h2>{escape(label)}</h2><div class="plot" id="{name}"></div></section>'
        for name, label in charts
    )
    data = json.dumps({**payload, "colors": COLORS}, allow_nan=False, separators=(",", ":"))
    safe_data = data.replace("<", "\\u003c")
    path.write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{CSS}</style>'
        f'<body><main><header><h1>{escape(title)}</h1><p>{escape(description)}</p></header>'
        f'<section class="controls" aria-label="Simulation controls">{controls}'
        f'<p id="status" role="status"></p></section><div class="stats" id="summary"></div>'
        f'<div class="charts">{panels}</div><p class="note">{escape(note)}</p></main>'
        f'<script>{get_plotlyjs()}</script><script>const PAYLOAD={safe_data};'
        f'{PLOT_HELPERS}{script}</script></body></html>\n',
        encoding="utf-8",
    )


DASHBOARD_SCRIPT = """
const rows = PAYLOAD.rows;
const time = $('time');
const baseline = $('baseline');
let scheduled = false;
function update(){
  scheduled=false;
  const now=Number(time.value);
  const policy=baseline.value;
  const chartRows=rows.slice(0,now+1);
  const x=chartRows.map(r=>r.window);
  const released=r=>r.label_available_at<=now;
  const values=(key, labeled=false)=>chartRows.map(r=>!labeled||released(r)?r[key]:null);
  const current=chartRows.at(-1);
  const matured=chartRows.filter(released);
  const latest=matured.at(-1);
  $('time-value').value=now;
  $('status').textContent='Window '+now+' · '+current.event+' · '+matured.length+
    ' of '+chartRows.length+' prediction windows have labels.';
  stats([['Latest distribution alert',current[policy+'_alert']==null?'No baseline':
              current[policy+'_alert']?'Triggered':'Clear'],
         ['Latest labeled cohort',latest ? latest.window : 'Pending'],
         ['Latest available Brier',fmt(latest?.latent_brier)],
         ['Current X1 parity error',fmt(current.parity_error)]]);
  const changes=chartRows.filter((r,i)=>i>0&&r.event!==chartRows[i-1].event);
  const shapes=changes.map(r=>({type:'line',x0:r.window,x1:r.window,y0:0,y1:1,yref:'paper',
         line:{color:'#aab8c8',width:1,dash:'dot'}}));
  const extra={xaxis:{range:[0,rows.length-1]},shapes};
  const baselineSeries=['fixed','rolling','seasonal'].map((name,j)=>
    line(name[0].toUpperCase()+name.slice(1),x,values(name+'_psi_x1'),colors[j]));
  plot('feature', [...baselineSeries,line('Selected X2',x,values(policy+'_psi_x2'),colors[4],'dash'),
       line('PSI trigger',x,x.map(()=>PAYLOAD.psi),colors[3],'dot')],
       'Prediction window','PSI (nats)',extra);
  plot('immediate',[line('Max input KS D',x,values(policy+'_ks'),colors[0]),
       line('Score W1',x,values(policy+'_score_w1'),colors[1]),
       line('Predicted positive rate',x,values('positive_rate'),colors[2])],
       'Prediction window','Statistic / fraction',{...extra,yaxis:{range:[0,1.04]}});
  plot('outcomes',[line('ROC-AUC',x,values('latent_auc',true),colors[2]),
       line('Accuracy',x,values('latent_accuracy',true),colors[0]),
       line('Brier',x,values('latent_brier',true),colors[3]),
       line('Brier trigger',x,x.map(()=>PAYLOAD.brier),colors[3],'dot')],
       'Prediction window','Outcome metric',{...extra,yaxis:{range:[0,1.04]}});
  plot('quality',[line('X1 mean absolute parity gap',x,values('parity_error'),colors[3]),
       line('Missing fraction',x,values('missing_rate'),colors[5])],
       'Prediction window','Feature units / fraction',extra);
  plot('alerts',[line('Distribution alert',x,values(policy+'_alert').map(v=>v===null?null:+v),colors[1]),
       line('Confirmed Brier breach',x,chartRows.map(r=>released(r)?+(r.latent_brier>PAYLOAD.brier):null),
            colors[3],'dash')],
       'Prediction window','Triggered',{...extra,yaxis:{range:[-.12,1.15],tickvals:[0,1]}});
}
function requestUpdate(){if(!scheduled){scheduled=true;requestAnimationFrame(update);}}
time.addEventListener('input',requestUpdate);
baseline.addEventListener('change',requestUpdate);
$('advance').addEventListener('click',()=>{time.value=Math.min(Number(time.value)+1,Number(time.max));requestUpdate();});
$('restart').addEventListener('click',()=>{time.value=0;requestUpdate();});
update();
"""


def dashboard_html(path, records, reference_brier, size):
    controls = f"""
    <div class="controls-grid">
      <label for="time">As of window <output id="time-value" for="time"></output>
        <input type="range" id="time" min="0" max="{len(records)-1}" value="0" step="1"></label>
      <label for="baseline">Alert reference<br>
        <select id="baseline"><option value="fixed">Fixed</option><option value="rolling">Rolling</option>
        <option value="seasonal">Seasonal</option></select></label>
      <div><button id="advance">Next window</button> <button id="restart">Reset replay</button></div>
    </div>
    """
    page(
        path, "Monitoring with delayed ground truth",
        f"{len(records)} synthetic prediction windows · {size:,} observations per cohort. "
        "Move the replay clock to see when scores, labels and alerts become available.",
        controls, (("feature", "Population stability"), ("immediate", "Immediate signals"),
                   ("outcomes", "Released outcome metrics"), ("quality", "Data quality and parity"),
                   ("alerts", "Alerts and confirmed breaches")),
        f"Illustrative triggers use X1 or X2 PSI > {PSI_ALERT:g}, score W1 > {SCORE_ALERT:g}, "
        f"or Brier worsening by {BRIER_INCREASE:g}. A rolling baseline uses up to five past windows. "
        "Seasonal references come from an independent healthy cycle. Gaps in outcome metrics are "
        "unreleased cohorts. Dotted vertical lines mark event starts.",
        {"rows": records, "psi": PSI_ALERT, "brier": reference_brier+BRIER_INCREASE},
        DASHBOARD_SCRIPT,
    )


def playground(path, lab):
    sample = draws(lab.rng(10), lab.size)
    controls = []
    fields = (
        ("mean", "Mean shift", -2.5, 2.5, .1, 0),
        ("sd", "Feature standard deviation", .4, 2.2, .05, 1),
        ("concept", "Concept coefficient", -1.2, 1.2, .05, 1),
        ("offset", "Serving offset", -2.5, 2.5, .1, 0),
        ("rho", "Feature correlation", -.9, .9, .05, 0),
        ("prior", "Expected positive prevalence", .05, .95, .01, .5),
        ("n", "Observations", 80, lab.size, 1, lab.size),
    )
    for key, title, low, high, step, default in fields:
        controls.append(
            f'<label for="{key}">{title} <output for="{key}" id="{key}-value"></output>'
            f'<input id="{key}" type="range" min="{low}" max="{high}" step="{step}" value="{default}"></label>'
        )
    html_controls = (
        '<div class="controls-grid">'+"".join(controls)+
        '<div><button id="reset">Reset controls</button></div></div>'
    )
    payload = {
        "w": lab.model.coef_[0].tolist(), "bias": float(lab.model.intercept_[0]), "beta": BETA,
        "draws": np.column_stack((sample.normal, sample.uniform)).tolist(),
        "reference": np.column_stack(
            (lab.reference.served[:, 0], lab.reference.scores, lab.reference.labels)
        ).tolist(),
    }
    script = Path(__file__).with_name("visual_playground.js").read_text(encoding="utf-8")
    page(
        path, "Monitoring playground",
        "Explore synthetic populations and score them with a frozen logistic regression. "
        "The controls recompute distributions and outcome metrics locally.",
        html_controls, (("density", "Model inputs and raw population"),
                        ("conditional", "Conditional probability and model slice"),
                        ("scores", "Model score distributions"),
                        ("reliability", "Reliability of predicted probabilities")),
        "Expected prevalence is set by solving for the target intercept over the current sample. "
        "This conditional intervention differs from the fixed P(X | Y) label-shift experiment. "
        "The model curve holds X2 at zero. Input drift compares served X1 with reference X1.",
        payload, script,
    )
