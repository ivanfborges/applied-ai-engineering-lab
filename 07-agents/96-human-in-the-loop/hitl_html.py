"""Standalone Plotly pages with native controls and no runtime network access."""

import html
import json
from pathlib import Path

from plotly.offline import get_plotlyjs


STYLE = """
body{font:16px system-ui,sans-serif;color:#172b3a;background:#f4f7fb;margin:0}
main{max-width:1400px;margin:auto;padding:24px}h1{font-size:30px;margin-bottom:8px}
nav a{margin-right:18px;color:#225b93}aside{background:#e9e1f2;padding:12px;border-left:5px solid #7e57a3}
.controls{display:flex;flex-wrap:wrap;gap:14px;background:white;padding:16px;margin:16px 0}
label{display:flex;flex-direction:column;min-width:170px}input,select,button{font:inherit;padding:5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px}
.chart{height:430px;background:white}.wide{height:560px;background:white}
#metrics{white-space:pre-wrap;background:#172b3a;color:white;padding:16px;line-height:1.7}
table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border:1px solid #ccd5df;text-align:left}
small{display:block;margin:10px 0}#error{color:#ad2c36;font-weight:bold}
@media(max-width:650px){.grid{display:block}.chart{height:400px}main{padding:12px}}
"""


def write_page(path, title, content, script="", payload=None):
    encoded = json.dumps(payload or {}, allow_nan=False).replace("</", "<\\/")
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{STYLE}</style><script>{get_plotlyjs()}</script></head><body><main>
<nav><a href="index.html">Lab index</a><a href="hitl_interactive_dashboard.html">Control panel</a></nav>
<h1>{html.escape(title)}</h1><aside>Synthetic educational model · no real people, LLMs or external effects.
Interpretations require author review. Hard authorization is independent of economic optimization.</aside>
{content}<script>const DATA={encoded};\n{script}</script></main></body></html>'''
    Path(path).write_text(document, encoding="utf-8")


CONTROLS = (
    ("t1", "Automatic threshold (loss units)", 0, 3000, 5, 25),
    ("t2", "Escalation threshold (loss units)", 0, 6000, 50, 3000),
    ("s", "Reviewer detection", 0, 1, .05, .9),
    ("f", "False rejection probability", 0, 1, .01, .05),
    ("ch", "Review cost (loss units)", 0, 100, 1, 10),
    ("cb", "Safe rejection cost (loss units)", 0, 200, 5, 30),
    ("impact", "Impact multiplier", .25, 4, .25, 1),
    ("arrival", "Incoming requests/hour", 1, 100, 1, 28),
    ("reviewers", "Available reviewers", 1, 12, 1, 3),
    ("minutes", "Mean review time (minutes)", 1, 30, 1, 9),
    ("bias", "Estimation bias (probability)", -.2, .2, .01, 0),
)


def controls():
    return '<div class="controls">' + ''.join(
        f'<label for="{key}">{label}<output id="{key}-value">{value}</output>'
        f'<input id="{key}" type="range" min="{low}" max="{high}" step="{step}" value="{value}"></label>'
        for key, label, low, high, step, value in CONTROLS) + '''
<label for="preset">Parameter preset<select id="preset"><option value="default">Default</option>
<option value="expensive">Expensive review</option><option value="weak">Low detection</option>
<option value="high">High impact</option></select></label><button id="reset">Reset</button></div>'''


MODEL_JS = r'''
const colors={auto:'#2b8a62',review:'#d28b22',escalate:'#8653a1',blocked:'#bd3945'};
const names=['auto','review','escalate','blocked'];
const ids=['t1','t2','s','f','ch','cb','impact','arrival','reviewers','minutes','bias'];
const defaults=[25,3000,.9,.05,10,30,1,28,3,9,0];
const cfg={responsive:true,displaylogo:false,toImageButtonOptions:{format:'png'}};
function parameters(){return Object.fromEntries(ids.map(id=>[id,Number(document.getElementById(id).value)]));}
function routes(p,policy='guarded'){
 return DATA.p.map((_,i)=>{
  if(!DATA.eligible[i])return 'blocked';
  if(policy==='autonomous')return 'auto';
  if(policy==='full_review')return 'review';
  const risk=Math.max(0,Math.min(1,DATA.estimated_p[i]+p.bias))*DATA.impact[i]*p.impact;
  if(risk>=p.t2)return 'escalate';
  if(risk>=p.t1 || (policy==='guarded'&&DATA.mandatory[i]))return 'review';
  return 'auto';
 });
}
function evaluate(p,policy='guarded'){
 const rs=routes(p,policy),n=rs.length;
 let auto=0,review=0,esc=0,blocked=0,harm=0,exec=0,real=0,expected=0,autoHarm=0,selective=0,safeReject=0,expectedHarm=0;
 rs.forEach((r,i)=>{
  const pr=DATA.p[i],L=DATA.impact[i]*p.impact,h=DATA.harmful[i];
  const reviewed=r==='review'||r==='escalate',isAuto=r==='auto',isBlocked=r==='blocked';
  const rejected=reviewed&&DATA.review_u[i]<(h?p.s:p.f),executed=!isBlocked&&!rejected;
  auto+=isAuto;review+=reviewed;esc+=r==='escalate';blocked+=isBlocked;exec+=executed;
  harm+=executed&&h;autoHarm+=isAuto&&h;selective+=isAuto&&h?L:0;safeReject+=rejected&&!h;
  real+=(reviewed?p.ch:0)+(executed&&h?L:0)+((isBlocked||rejected)&&!h?p.cb:0);
  const loss=pr*L*(isAuto?1:reviewed?1-p.s:0);expectedHarm+=loss;
  expected+=loss+(reviewed?p.ch+(1-pr)*p.f*p.cb:0)+(isBlocked?(1-pr)*p.cb:0);
 });
 return {routes:rs,coverage:auto/n,review:review/n,escalation:esc/n,blocked:blocked/n,
  harmful:harm/n,harmfulExecuted:exec?harm/exec:null,harmfulAuto:autoHarm/n,
  selective:auto?selective/auto:null,realized:real/n,expected:expected/n,
  residual:expectedHarm/n,execution:exec/n,safeRejection:safeReject/n,workload:review};
}
function layout(title,x,y){return {title:{text:title},xaxis:{title:{text:x}},yaxis:{title:{text:y}},
 margin:{t:60,r:25,b:65,l:80},font:{family:'system-ui',size:13},paper_bgcolor:'#fff'};}
function scatter(p,m){
 const traces=names.map((name,k)=>{const indices=m.routes.map((r,i)=>r===name?i:-1).filter(i=>i>=0).slice(0,220);
 return {type:'scatter',mode:'markers',name:name,x:indices.map(i=>Math.max(0,Math.min(1,DATA.estimated_p[i]+p.bias))),
 y:indices.map(i=>DATA.impact[i]*p.impact),marker:{color:colors[name],symbol:['circle','square','diamond','x'][k],size:6},
 text:indices.map(i=>`action ${i}; mandatory=${DATA.mandatory[i]}; true p=${DATA.p[i].toFixed(3)}`)};});
 const x=Array.from({length:120},(_,i)=>(i+1)/400),maxL=DATA.impact.reduce((m,v)=>Math.max(m,v),0)*p.impact;
 [p.t1,p.t2].forEach((t,i)=>traces.push({x,y:x.map(v=>t/v),mode:'lines',name:`L = threshold ${i+1} / p`,line:{dash:i?'dot':'dash',color:'#172b3a'}}));
 const l=layout('Risk routing: sampled points; metrics use all actions','Estimated failure probability','Potential impact (loss units)');
 l.yaxis.range=[0,maxL*1.05];l.xaxis.range=[0,.35];l.legend={orientation:'h',y:-.23};
 Plotly.react('risk',traces,l,cfg);
}
function coverage(p){
 const thresholds=Array.from({length:31},(_,i)=>Math.min(p.t2,150)*i/30);
 const values=thresholds.map(t=>evaluate({...p,t1:t}));
 Plotly.react('coverage',[
  {x:values.map(v=>v.coverage),y:values.map(v=>v.selective),mode:'lines+markers',name:'Realized selective loss',connectgaps:false},
  {x:values.map(v=>v.coverage),y:values.map(v=>v.harmful),yaxis:'y2',mode:'lines',name:'Harm / all requests'}],
 {...layout('Coverage and selective loss (undefined at zero coverage)','Autonomous coverage','Loss / autonomous action'),
 yaxis2:{title:{text:'Harm / all requests'},overlaying:'y',side:'right'},margin:{t:60,l:70,r:70,b:65},legend:{orientation:'h',y:-.23}},cfg);
 Plotly.react('economics',[
 {x:thresholds,y:values.map(v=>v.expected),name:'Analytical expectation',mode:'lines'},
 {x:thresholds,y:values.map(v=>v.realized),name:'Realized Monte Carlo',mode:'lines'},
 {x:thresholds,y:values.map(v=>v.review),name:'Review fraction',mode:'lines',yaxis:'y2'}],
 {...layout('Frozen population; threshold exploration is not validation selection','Automatic threshold (loss units)','Cost / incoming action'),
 yaxis2:{title:{text:'Review fraction'},overlaying:'y',side:'right',range:[0,1]},legend:{orientation:'h',y:-.23},margin:{t:60,l:70,r:70,b:65}},cfg);
}
function policyChart(p){
 const policies=['autonomous','full_review','selective','guarded'],values=policies.map(k=>evaluate(p,k));
 Plotly.react('policies',values.map((v,i)=>({x:[v.realized],y:[v.harmful],mode:'markers+text',
 name:policies[i]+(i===0||i===2?' (unsafe counterfactual)':''),text:[policies[i]],textposition:'top center',
 marker:{size:8+24*v.review,color:['#2874a6','#d28b22','#8653a1','#2b8a62'][i]}})),
 {...layout('Shared authorization; first/third may violate mandatory approval','Realized cost / incoming action','Harmful executions / all requests'),legend:{orientation:'h',y:-.23}},cfg);
 return values;
}
function surface(p){
 const taus=Array.from({length:21},(_,i)=>Math.min(p.t2,200)*i/20),ss=Array.from({length:11},(_,i)=>i/10);
 const z=ss.map(s=>taus.map(t=>evaluate({...p,t1:t,s}).expected));
 let best={x:0,y:0,z:Infinity};z.forEach((row,j)=>row.forEach((v,i)=>{if(v<best.z)best={x:taus[i],y:ss[j],z:v};}));
 Plotly.react('surface',[{type:'surface',x:taus,y:ss,z,colorscale:'Viridis',name:'Expected cost',colorbar:{title:{text:'Loss units'}}},
 {type:'scatter3d',mode:'markers',x:[best.x],y:[best.y],z:[best.z],marker:{size:6,color:'#bd3945'},name:'Grid minimum (detection is an assumption)'}],
 {title:{text:'Analytical population mean; grid minimum may be on boundary'},scene:{xaxis:{title:{text:'Automatic threshold'}},yaxis:{title:{text:'Reviewer detection'}},zaxis:{title:{text:'Expected cost / action'}}},
 margin:{t:60,l:0,r:0,b:0},font:{family:'system-ui'}},cfg);
 document.getElementById('minimum').textContent=`Candidate grid minimum: threshold ${best.x.toFixed(1)}, detection ${best.y.toFixed(2)}, expected cost ${best.z.toFixed(2)}. This is a scenario assumption, not a learned reviewer capability.`;
}
function update(){
 const p=parameters();ids.forEach(id=>document.getElementById(id+'-value').textContent=p[id]);
 if(p.t1>p.t2){document.getElementById('error').textContent='Require automatic threshold ≤ escalation threshold.';return;}
 document.getElementById('error').textContent='';
 const m=evaluate(p),rho=p.arrival*m.review*p.minutes/(60*p.reviewers);
 document.getElementById('metrics').textContent=`All ${DATA.p.length} synthetic actions | guarded policy\n`+
 `Autonomous ${(100*m.coverage).toFixed(1)}% | Human review ${(100*m.review).toFixed(1)}% | Escalated ${(100*m.escalation).toFixed(1)}% | Blocked ${(100*m.blocked).toFixed(1)}%\n`+
 `Harm / all requests ${(100*m.harmful).toFixed(2)}% | Harm / executed ${m.harmfulExecuted===null?'undefined':(100*m.harmfulExecuted).toFixed(2)+'%'}\n`+
 `Expected residual loss ${m.residual.toFixed(2)} | Expected cost ${m.expected.toFixed(2)} | Realized cost ${m.realized.toFixed(2)} loss units per incoming action\n`+
 `Offered reviewer utilization ρ=${rho.toFixed(2)} | ${rho<1?'Demand below average capacity; latency SLA not established':'Demand at/above capacity; expiry can bound backlog by dropping work'}`;
 if(document.getElementById('risk'))scatter(p,m);
 if(document.getElementById('coverage'))coverage(p);
 if(document.getElementById('policies'))policyChart(p);
 if(document.getElementById('surface'))surface(p);
 window.lastMetrics=m;window.lastParameters=p;window.updateCount=(window.updateCount||0)+1;
}
ids.forEach(id=>document.getElementById(id).addEventListener('change',update));
document.getElementById('reset').onclick=()=>{ids.forEach((id,i)=>document.getElementById(id).value=defaults[i]);document.getElementById('preset').value='default';update();};
document.getElementById('preset').onchange=e=>{ids.forEach((id,i)=>document.getElementById(id).value=defaults[i]);
 if(e.target.value==='expensive')document.getElementById('ch').value=80;
 if(e.target.value==='weak')document.getElementById('s').value=.5;
 if(e.target.value==='high')document.getElementById('impact').value=4;update();};
window.hitlModel={routes,evaluate,parameters};update();
'''


def model_page(path, data, kind="dashboard"):
    titles = {"dashboard": "HITL interactive control panel", "risk": "Dynamic risk thresholds",
              "cost": "Expected-cost surface", "policies": "Policy trade-offs"}
    if kind not in titles:
        raise ValueError("unknown model page")
    charts = {"dashboard": ("risk", "coverage", "economics", "policies"), "risk": ("risk",),
              "cost": ("surface",), "policies": ("policies",)}[kind]
    content = '''<p>Explore a fixed population using common reviewer random numbers.
Controls commit on release. Expected costs use known synthetic probabilities;
realized costs use sampled harmful outcomes. At p=0 a positive threshold has no finite
impact boundary; mandatory approval still applies. All escalation cases are reviewed
by an identical hypothetical reviewer model; no specialist performance advantage is assumed.</p>'''
    content += controls() + '<p id="error" role="alert"></p><div id="metrics" aria-live="polite"></div>'
    content += '<div class="grid">' + ''.join(f'<div id="{c}" class="{"wide" if c=="surface" else "chart"}"></div>' for c in charts) + '</div>'
    if kind == "cost":
        content += '<p id="minimum"></p>'
    content += '<small>Queue planning uses ρ = arrival × review fraction × mean service / reviewers. This page does not simulate queue latency. Use the recorded queue dashboard for discrete-event outcomes. Scatter points are sampled for legibility; metrics use the entire population.</small>'
    payload = {name: getattr(data, name).tolist() for name in data.__dataclass_fields__}
    write_page(path, titles[kind], content, MODEL_JS, payload)


def queue_page(path, records):
    content = '''<p>Recorded finite-horizon discrete-event simulations. Select a scenario to inspect
actual arrivals, expirations and unfinished work. Completion latency excludes unfinished
and expired requests; the backlog and expiration counters are always shown separately.</p>
<label for="scenario">Recorded scenario<select id="scenario">''' + ''.join(
        f'<option value="{i}">{html.escape(name)}</option>' for i, name in enumerate(records)) + '''</select></label>
<div id="metrics"></div><div class="grid"><div id="queue" class="chart"></div><div id="counts" class="chart"></div>
<div id="busy" class="chart"></div><div id="wait" class="chart"></div></div>'''
    script = r'''
function update(){const r=Object.values(DATA)[Number(document.getElementById('scenario').value)],s=r.snapshots,c=r.summary;
 document.getElementById('metrics').textContent=`Offered ρ=${c.rho.toFixed(2)}; simulated busy fraction=${c.busy_fraction.toFixed(2)}. Completed=${c.completed}; expired=${c.expired}; unfinished=${c.backlog}; completed mean latency=${c.mean_completed_latency===null?'undefined':(60*c.mean_completed_latency).toFixed(1)+' min'}. Escalated labels=${c.escalated} (shared pool).`;
 function plot(id,title,series,y){Plotly.react(id,series.map(([key,label])=>({x:s.map(x=>x.time),y:s.map(x=>x[key]),mode:'lines',name:label,line:{shape:'hv'}})),
 {title:{text:title},xaxis:{title:{text:'Time (hours)'}},yaxis:{title:{text:y}},margin:{t:60,l:65,b:60,r:25},legend:{orientation:'h',y:-.2}},{responsive:true,displaylogo:false});}
 plot('queue','Waiting queue at event times',[['queue','Waiting']],'Requests');
 plot('counts','Completion and expiry are different outcomes',[['completed','Completed'],['expired','Expired']],'Requests');
 plot('busy','Busy reviewers; offered ρ is not actual occupancy',[['busy','Busy']],'Reviewers');
 plot('wait','Started waiting and completed latency',[['mean_wait_started','Mean wait among started'],['completed_latency','Mean latency among completed']],'Hours');
 window.queueSummary=c;window.updateCount=(window.updateCount||0)+1;}
 document.getElementById('scenario').onchange=update;update();'''
    write_page(path, "Human review queue capacity", content, script, records)


def audit_page(path, traces):
    content = '''<p>Actual SQLite traces. Each scenario has an independent database. Reviewer IDs
are trusted application fixtures, not authenticated people. All effects update only
a local SQLite balance. Select a case and advance through its committed audit events.</p>
<div class="controls"><label for="scenario">Scenario<select id="scenario">''' + ''.join(
        f'<option value="{html.escape(name)}">{html.escape(name)}</option>' for name in traces) + '''</select></label>
<button id="previous">Previous event</button><button id="next">Next event</button><button id="reset">Reset event</button></div>
<div id="metrics" aria-live="polite"></div><div id="timeline" class="chart"></div>
<table><thead><tr><th>Tick</th><th>Event</th><th>State</th><th>Actor</th><th>Reason</th></tr></thead><tbody id="events"></tbody></table>'''
    script = r'''
let step=0;
function update(){const r=DATA[document.getElementById('scenario').value],events=r.events;
 step=Math.max(0,Math.min(step,events.length-1));const visible=events.slice(0,step+1),e=events[step];
 document.getElementById('metrics').textContent=`Event ${step+1}/${events.length}: ${e.state}. Committed mock receipts for entire scenario: ${r.effects}. Checkpoint final state: ${r.checkpoint.state}.`;
 const body=document.getElementById('events');body.replaceChildren();visible.forEach(v=>{const row=document.createElement('tr');['tick','event','state','actor','reason'].forEach(k=>{const td=document.createElement('td');td.textContent=v[k];row.appendChild(td);});body.appendChild(row);});
 Plotly.react('timeline',[{x:visible.map((v,i)=>i+1),y:visible.map(v=>v.state),text:visible.map(v=>v.reason),mode:'lines+markers',marker:{size:12,color:visible.map(v=>v.event==='denied'?'#bd3945':'#8653a1')}}],
 {title:{text:'Committed audit event order (ticks may repeat)'},xaxis:{title:{text:'Event sequence in scenario'},dtick:1},yaxis:{title:{text:'Persisted state'}},margin:{l:180,b:65,t:60,r:20}},{responsive:true,displaylogo:false});
 window.auditPosition=step;window.updateCount=(window.updateCount||0)+1;}
 document.getElementById('scenario').onchange=()=>{step=0;update();};document.getElementById('next').onclick=()=>{step++;update();};
 document.getElementById('previous').onclick=()=>{step--;update();};document.getElementById('reset').onclick=()=>{step=0;update();};update();'''
    write_page(path, "Approval state and audit timeline", content, script, traces)
