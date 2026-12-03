"""Self-contained Plotly pages with native, keyboard-accessible controls."""

from html import escape
import json
from pathlib import Path

from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder


STYLE = """
body{font:16px system-ui,sans-serif;color:#15243b;background:#f3f6fa;margin:0}
main{max-width:1250px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}
p{max-width:1050px;line-height:1.6}.note{border-left:4px solid #0072b2;padding:12px;background:white}
.controls{display:flex;flex-wrap:wrap;gap:18px;padding:18px;background:white;border-radius:8px}
label{display:flex;flex-direction:column;gap:8px;min-width:180px;font-weight:600}
input,select,button{font:inherit}input[type=range]{width:210px;accent-color:#0072b2}
select,button{padding:8px;border:1px solid #64748b;border-radius:4px;background:white}
#status{padding:14px;background:#e7f3f8;min-height:30px;line-height:1.5}
.plot{height:580px;background:white;margin:14px 0;border-radius:8px}
nav a{display:inline-block;margin:5px 16px 5px 0}a{color:#005b91}
section{background:white;margin:18px 0;padding:18px;border-radius:8px}img{max-width:100%;height:auto}
@media(max-width:700px){main{padding:12px}.plot{height:500px}h1{font-size:23px}}
"""


COMMON_JS = r"""
const el=id=>document.getElementById(id), value=id=>Number(el(id).value);
const base={paper_bgcolor:'#ffffff',plot_bgcolor:'#ffffff',font:{family:'Arial',size:13,color:'#15243b'},
 margin:{l:75,r:80,t:65,b:70},uirevision:'preserve-camera',legend:{orientation:'h',y:-.2},
 colorway:['#0072B2','#009E73','#E69F00','#CC79A7','#D55E00']};
const config={responsive:true,displaylogo:false};
const range=(a,b,step)=>Array.from({length:Math.round((b-a)/step)+1},(_,i)=>Number((a+i*step).toFixed(8)));
function majority(n,p,rho=0){let tail=0;for(let k=(n+1)/2;k<=n;k++){let c=1;for(let j=1;j<=k;j++)c=c*(n-j+1)/j;tail+=c*Math.pow(p,k)*Math.pow(1-p,n-k);}return rho*p+(1-rho)*tail;}
function critic(q,a,b){const coverage=q*(1-b)+(1-q)*a;return {coverage,accuracy:coverage>0?q*(1-b)/coverage:null};}
function publish(state,text){window.labState=state;el('status').textContent=text;for(const x of document.querySelectorAll('[data-readout]'))x.textContent=el(x.dataset.readout).value;}
function plot(id,data,layout){return Plotly.react(id,data,{...base,...layout},config);}
function scene(x,y,z){return {xaxis:{title:{text:x}},yaxis:{title:{text:y}},zaxis:{title:{text:z},range:[0,1]},camera:{eye:{x:1.5,y:1.5,z:1.1}}};}
"""


def slider(identifier, label, start, stop, step, default):
    return (f'<label for="{identifier}">{escape(label)}: <output data-readout="{identifier}">{default}</output>'
            f'<input id="{identifier}" type="range" min="{start}" max="{stop}" step="{step}" value="{default}"></label>')


def select(identifier, label, choices, default):
    options = "".join(f'<option value="{value}" {"selected" if value == default else ""}>{escape(str(text))}</option>'
                      for value, text in choices)
    return f'<label for="{identifier}">{escape(label)}<select id="{identifier}">{options}</select></label>'


def write_page(path: Path, title: str, note: str, controls: str, script: str,
               payload=None, second=True):
    data = json.dumps(payload, cls=PlotlyJSONEncoder, allow_nan=False).replace("</", "<\\/")
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)} | Day 95 laboratory</title><style>{STYLE}</style>'
            f'<script>{get_plotlyjs()}</script></head><body><main><nav><a href="index.html">Laboratory index</a></nav>'
            f'<h1>{escape(title)}</h1><p class="note">{escape(note)}</p>'
            f'<div class="controls">{controls}</div><p id="status" role="status" aria-live="polite"></p>'
            f'<div id="plot" class="plot" aria-label="Interactive scientific figure"></div>'
            + ('<div id="plot2" class="plot" aria-label="Complementary 2D figure"></div>' if second else '')
            + '<p>All data and assumptions are synthetic. No model inference, network service or measured production performance. '
              'Use the controls, hover, legend and Plotly camera tools. Scientific interpretation requires author review.</p>'
            + f'</main><script>const payload={data};\n{COMMON_JS}\n{script}\n'
              "for(const control of document.querySelectorAll('input,select'))control.addEventListener('input',update);update();"
              '</script></body></html>')
    path.write_text(page, encoding="utf-8")


def majority_page(path, records):
    controls = (slider("n", "Voters (odd)", 1, 31, 2, 9)
                + slider("p", "Individual correctness p", 0, 1, 0.01, 0.8))
    script = r"""
function update(){const n=value('n'),p=value('p'),xs=range(0,1,.01),ns=[1,3,5,9,21];
 const traces=ns.map(k=>({x:xs,y:xs.map(x=>majority(k,x)),name:k+' voter(s)',type:'scatter',mode:'lines'}));
 traces.push({x:[p],y:[majority(n,p)],name:'Selected n='+n,type:'scatter',mode:'markers',marker:{size:13,color:'#111827'}});
 const sample=payload.filter(r=>r.n_agents===9&&r.shared_probability===0);
 traces.push({x:sample.map(r=>r.accuracy),y:sample.map(r=>r.majority),name:'9 voters: executed MC, 95% Wilson CI',mode:'markers',
  error_y:{type:'data',array:sample.map(r=>r.ci_high-r.majority),arrayminus:sample.map(r=>r.majority-r.ci_low),symmetric:false}});
 plot('plot',traces,{title:{text:'Independent binary voting: below chance can amplify errors'},xaxis:{title:{text:'Individual accuracy p'},range:[0,1]},yaxis:{title:{text:'Majority accuracy'},range:[0,1]}});
 publish({n,p,majority:majority(n,p)},'Exact selected majority accuracy: '+majority(n,p).toFixed(5)+'. '+n+' worker outcomes per task; no orchestration cost included.');}
"""
    write_page(path, "Majority voting", "Exact independent, identical binary correctness. Quantitative Monte Carlo uses at least 100,000 tasks per point; illustrative GIFs use small samples.", controls, script, records, False)


def correlation_page(path):
    controls = (select("p", "Individual accuracy p", [(p, p) for p in (0.55, 0.7, 0.8, 0.9)], 0.8)
                + slider("n", "Selected voters", 1, 31, 2, 9)
                + slider("rho", "Selected shared probability", 0, 1, 0.05, 0.5))
    script = r"""
function update(){const p=value('p'),n=value('n'),rho=value('rho'),ns=range(1,31,2),rs=range(0,1,.05);
 const z=rs.map(r=>ns.map(k=>majority(k,p,r))),gain=z.map(row=>row.map(v=>v-p));
 const selected=majority(n,p,rho);
 plot('plot',[{type:'surface',x:ns,y:rs,z,surfacecolor:gain,cmin:0,cmax:.45,colorscale:'Viridis',colorbar:{title:{text:'Gain over p'}}},
  {type:'scatter3d',x:[n],y:[rho],z:[selected],mode:'markers',name:'Selected',marker:{color:'#D55E00',size:6}}],
  {title:{text:'Collective accuracy | p='+p},scene:scene('Voters (odd n)','Shared probability rho','Collective accuracy')});
 plot('plot2',[{type:'heatmap',x:ns,y:rs,z:gain,zmin:0,zmax:.45,colorscale:'Viridis',colorbar:{title:{text:'Gain'}}}],
  {title:{text:'2D view: gain over the single-voter baseline'},xaxis:{title:{text:'Voters (odd n)'}},yaxis:{title:{text:'Shared probability rho'}}});
 publish({p,n,rho,accuracy:selected,gain:selected-p},'Selected accuracy='+selected.toFixed(5)+'; gain='+(selected-p).toFixed(5)+'. Rho=1 eliminates voting gain.');}
"""
    write_page(path, "Correlated errors and collective accuracy", "A task uses one shared Bernoulli outcome with probability rho, otherwise independent outcomes. All marginals remain p. Pairwise correlation equals rho only in this construction for 0<p<1.", controls, script)


def reliability_page(path):
    controls = (slider("stages", "Mandatory stages", 1, 30, 1, 10)
                + slider("p", "Stage reliability", 0.8, 1, 0.005, 0.95)
                + slider("attempts", "Total attempts per stage", 1, 3, 1, 1))
    script = r"""
function update(){const n=value('stages'),p=value('p'),r=value('attempts'),ns=range(1,30,1),ps=range(.8,1,.005);
 const recover=x=>1-Math.pow(1-x,r),z=ps.map(x=>ns.map(k=>Math.pow(recover(x),k)));
 plot('plot',[{type:'surface',x:ns,y:ps,z,colorscale:'Viridis',cmin:0,cmax:1,colorbar:{title:{text:'Success'}}}],
  {title:{text:'Mandatory pipeline with '+r+' total attempt(s)/stage'},scene:scene('Stages','Per-attempt reliability','End-to-end reliability')});
 plot('plot2',[1,2,3].map(k=>({type:'scatter',mode:'lines',x:ns,y:ns.map(s=>Math.pow(1-Math.pow(1-p,k),s)),name:k+' total attempt(s)/stage'})),
  {title:{text:'2D comparison at per-attempt p='+p},xaxis:{title:{text:'Mandatory stages'}},yaxis:{title:{text:'End-to-end success'},range:[0,1]}});
 const success=Math.pow(recover(p),n);publish({n,p,r,success},'Selected end-to-end success='+success.toFixed(6)+'. Attempts and stages are assumed independent and identically reliable.');}
"""
    write_page(path, "Sequential reliability and bounded retries", "P(system)=[1-(1-p)^r]^n. r includes the initial attempt. Every mandatory stage must succeed; retries in actual LLM systems need not be independent.", controls, script)


def critic_page(path):
    controls = (select("q", "Generator correctness q", [(q, q) for q in (0.0, 0.5, 0.7, 0.9, 1.0)], 0.7)
                + slider("alpha", "False acceptance alpha", 0, 1, 0.02, 0.2)
                + slider("beta", "False rejection beta", 0, 1, 0.02, 0.1))
    script = r"""
function update(){const q=value('q'),a=value('alpha'),b=value('beta'),xs=range(0,1,.025),ys=range(0,1,.025);
 const z=ys.map(beta=>xs.map(alpha=>critic(q,alpha,beta).accuracy)),coverage=ys.map(beta=>xs.map(alpha=>critic(q,alpha,beta).coverage));
 plot('plot',[{type:'surface',x:xs,y:ys,z,surfacecolor:coverage,cmin:0,cmax:1,colorscale:'Viridis',connectgaps:false,colorbar:{title:{text:'Coverage'}}}],
  {title:{text:'Correctness among accepted candidates | q='+q},scene:scene('False acceptance alpha','False rejection beta','Accepted accuracy')});
 plot('plot2',[{type:'heatmap',x:xs,y:ys,z:coverage,zmin:0,zmax:1,colorscale:'Viridis',colorbar:{title:{text:'Coverage'}}}],
  {title:{text:'2D coverage: how many outputs are accepted?'},xaxis:{title:{text:'False acceptance alpha'}},yaxis:{title:{text:'False rejection beta'}}});
 const selected=critic(q,a,b);publish({q,alpha:a,beta:b,...selected},'Selected accepted accuracy='+
 (selected.accuracy===null?'UNDEFINED (zero acceptance)':selected.accuracy.toFixed(5))+'; coverage='+selected.coverage.toFixed(5)+'. Approval does not guarantee correctness.');}
"""
    write_page(path, "Generator-critic reliability", "Single-pass conditional probability model. False acceptance and false rejection are conditional rates. Zero coverage leaves accepted-output accuracy undefined, represented by gaps in the surface.", controls, script)


def topology_page(path, records):
    controls = (slider("n", "Total participants", 3, 30, 1, 8)
                + select("metric", "Metric", [(x, x.replace('_', ' ')) for x in ("edges", "mean_degree", "density", "diameter", "mean_path", "max_degree")], "edges"))
    script = r"""
function update(){const n=value('n'),metric=el('metric').value,kinds=['star','tree','ring','mesh'];
 const traces=kinds.map(kind=>{const rows=payload.filter(r=>r.topology===kind);return {type:'scatter',mode:'lines',name:kind,x:rows.map(r=>r.nodes),y:rows.map(r=>r[metric])};});
 plot('plot',traces,{title:{text:'Graph metric: '+metric},xaxis:{title:{text:'Total participants (including supervisor)'}},yaxis:{title:{text:metric.replaceAll('_',' ')}}});
 const selected=payload.filter(r=>r.nodes===n);
 publish({n,metric,selected},'At n='+n+': '+selected.map(r=>r.topology+'='+Number(r[metric]).toFixed(3)).join('; ')+'. Permitted undirected channels are not runtime messages.');}
"""
    write_page(path, "Topology and communication complexity", "Connected undirected graphs: star/tree n-1 pairs, ring n pairs, mesh n(n-1)/2. Tree uses parent floor((i-1)/2). Max degree describes structural concentration, not measured throughput.", controls, script, records, False)


def routing_page(path, payload):
    controls = (slider("error", "Routing error probability", 0, 1, 0.02, 0.25)
                + slider("detection", "Misroute detection probability", 0, 1, 0.05, 0.8)
                + select("reroute", "Permit one correct reroute", [(0, "No"), (1, "Yes")], 1))
    script = r"""
function expected(e,d,reroute){let out=0;for(let t=0;t<3;t++)for(let w=0;w<3;w++){
 const route=t===w?1-e:e/2;let worker=payload.success[t][w];if(reroute&&t!==w)worker=d*payload.success[t][t]+(1-d)*worker;
 out+=payload.weights[t]*route*worker;}return out;}
function update(){const e=value('error'),d=value('detection'),reroute=value('reroute'),xs=range(0,1,.02),acc=expected(e,d,reroute);
 plot('plot',[{type:'scatter',x:xs,y:xs.map(x=>expected(x,d,0)),name:'No reroute'},
  {type:'scatter',x:xs,y:xs.map(x=>expected(x,d,1)),name:'One reroute if detected'},
  {type:'scatter',x:[e],y:[acc],mode:'markers',marker:{size:13},name:'Selected exact expectation'},
  {type:'scatter',x:[.25],y:[payload.observed.observed],mode:'markers',name:'Executed MC: e=.25,d=.8,reroute=yes',
   error_y:{type:'data',array:[payload.observed.ci_high-payload.observed.observed],arrayminus:[payload.observed.observed-payload.observed.ci_low],symmetric:false}}],
  {title:{text:'Expected task success integrates routing and worker specialization'},xaxis:{title:{text:'Routing error probability'}},yaxis:{title:{text:'Unconditional success rate'},range:[0,1]}});
 const names=['Research','Calculation','Data analysis'],matrix=names.map((_,t)=>names.map((_,w)=>t===w?1-e:e/2));
 plot('plot2',[{type:'heatmap',x:names,y:names,z:matrix,zmin:0,zmax:1,colorscale:'Blues',text:matrix.map(row=>row.map(v=>v.toFixed(2))),texttemplate:'%{text}'}],
  {title:{text:'Initial routing: each true-task row sums to one'},xaxis:{title:{text:'Selected worker'}},yaxis:{title:{text:'True task'}}});
 publish({error:e,detection:d,reroute,expected:acc,matrix},'Exact task success='+acc.toFixed(5)+'. MC dot is a fixed recorded configuration, not a new simulation after moving controls.');}
"""
    write_page(path, "Router and delegation failures", "Task mixture: research .40, calculation .35, analysis .25. Conditional worker success is an explicit synthetic 3x3 table. Detection can reroute a mismatch once to its correct specialist; it does not repair a correctly routed worker's mistake.", controls, script, payload)


def scheduling_page(path, payload):
    controls = (slider("workers", "Worker concurrency", 1, 6, 1, 2)
                + select("dependencies", "Dependency structure", [(0, "Independent worker tasks"), (1, "Research/calculation -> analysis -> draft")], 1)
                + select("overhead", "Supervisor and aggregation overhead", [(0, "Exclude"), (1, "Include 0.6 + 0.4 seconds")], 1))
    script = r"""
function update(){const c=value('workers'),deps=value('dependencies'),over=value('overhead'),r=payload[`${deps}-${over}-${c}`];
 const traces=r.rows.map(row=>({type:'bar',orientation:'h',x:[row.duration],base:[row.start],y:[row.task],name:row.task,
  marker:{color:row.overhead?'#E69F00':r.stats.critical_tasks.includes(row.task)?'#CC79A7':'#0072B2'},
  hovertemplate:`${row.task}<br>slot=${row.slot+1}<br>start=${row.start}s<br>duration=${row.duration}s<br>resource wait=${row.resource_wait}s<extra></extra>`}));
 plot('plot',traces,{title:{text:'Deterministic event schedule (no sleep calls)'},barmode:'overlay',showlegend:false,
  xaxis:{title:{text:'Simulated seconds'},range:[0,13]},yaxis:{autorange:'reversed'}});
 const keys=[1,2,3,4,5,6],times=keys.map(k=>payload[`${deps}-${over}-${k}`].stats.makespan);
 plot('plot2',[{type:'scatter',x:keys,y:times,name:'Scheduled makespan'},
  {type:'scatter',x:keys,y:keys.map(()=>r.stats.critical_path),name:'Critical path lower bound',line:{dash:'dash'}}],
  {title:{text:'More workers cannot break dependencies'},xaxis:{title:{text:'Worker concurrency'},dtick:1},yaxis:{title:{text:'Simulated seconds'}}});
 publish({workers:c,dependencies:deps,overhead:over,...r.stats},'Makespan='+r.stats.makespan.toFixed(2)+'s; work='+r.stats.total_work.toFixed(2)+
 ' slot-s; idle='+r.stats.idle_slot_seconds.toFixed(2)+' slot-s; speedup='+r.stats.speedup.toFixed(2)+'x; critical path='+r.stats.critical_path.toFixed(2)+
 's; overhead work='+r.stats.overhead_work.toFixed(2)+' slot-s. Overhead occupies the same resource pool in this model.');}
"""
    write_page(path, "Sequential and parallel execution", "Nonpreemptive list scheduling uses input-order ties and the lowest free slot. Durations are synthetic. Work is the sum of durations; idle capacity is c*makespan-work. Critical path is a lower bound, not always an achievable schedule.", controls, script, payload)


def tradeoff_page(path, records, assumptions):
    controls = select("latency", "Latency objective", [("mean_latency", "Mean latency"), ("p95_latency", "P95 latency")], "mean_latency")
    script = r"""
function efficient(rows,key){return rows.map((r,i)=>!rows.some((s,j)=>j!==i&&s.expected_cost<=r.expected_cost&&s[key]<=r[key]&&s.success_rate>=r.success_rate&&
 (s.expected_cost<r.expected_cost||s[key]<r[key]||s.success_rate>r.success_rate)));}
function update(){const key=el('latency').value,rows=payload.rows,front=efficient(rows,key);
 const traces=rows.map((r,i)=>({type:'scatter3d',mode:'markers',x:[r.expected_cost],y:[r[key]],z:[r.success_rate],name:r.family+(front[i]?' (Pareto)':''),
  marker:{size:4+r.mean_calls*1.7,symbol:front[i]?'diamond':'circle',color:['#0072B2','#009E73','#E69F00','#CC79A7','#D55E00','#555555'][i]},
  hovertemplate:`${r.family}<br>cost=${r.expected_cost.toFixed(6)}<br>latency=${r[key].toFixed(3)}s<br>success=${r.success_rate.toFixed(5)}<br>mean calls=${r.mean_calls.toFixed(3)}<br>escalated=${r.escalation_rate.toFixed(3)}<extra></extra>`}));
 plot('plot',traces,{title:{text:'Executed synthetic replay: cost, latency and success'},scene:scene('Synthetic currency/task',key==='mean_latency'?'Mean latency (s)':'P95 latency (s)','Task success rate')});
 plot('plot2',rows.map((r,i)=>({type:'scatter',mode:'markers+text',x:[r.expected_cost],y:[r.success_rate],text:[r.family],textposition:'top center',name:r.family,
   error_y:{type:'data',array:[r.ci_high-r.success_rate],arrayminus:[r.success_rate-r.ci_low],symmetric:false},marker:{size:front[i]?14:9}})),
  {title:{text:'2D comparison with 95% Wilson success intervals'},xaxis:{title:{text:'Expected cost (synthetic currency/task)'}},yaxis:{title:{text:'Success rate'},range:[0,1]},showlegend:false});
 publish({latency:key,pareto:rows.filter((r,i)=>front[i]).map(r=>r.family)},'Pareto set for '+key+': '+rows.filter((r,i)=>front[i]).map(r=>r.family).join(', ')+
 '. Families use unequal, explicitly recorded compute budgets. Prices are invented, not provider quotes.');}
"""
    note = ("Fixed executed replay; choosing the latency objective recomputes the Pareto set, not a new simulation. "
            f"Per-call input/output tokens={assumptions['input_tokens']}/{assumptions['output_tokens']}; "
            f"synthetic per-token prices={assumptions['input_price']}/{assumptions['output_price']}; "
            f"tool cost/worker={assumptions['tool_cost']}; base correctness={assumptions['generator_accuracy']}; "
            f"voters={assumptions['voters']}, rho={assumptions['shared_probability']}, refinement attempts={assumptions['attempts']}. "
            "See run_manifest.json for all assumptions. Incorrect outputs and unaccepted runs count as failures.")
    write_page(path, "Architectural trade-offs", note, controls, script, {"rows": records})


def index_page(path: Path, groups: dict):
    sections = []
    for group, files in groups.items():
        links = " ".join(f'<a href="{escape(name)}">{escape(name)}</a>' for name in files)
        sections.append(f'<section><h2>{escape(group.title())}</h2><nav>{links}</nav></section>')
    path.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>Day 95 — Multi-Agent Scientific Laboratory</title><style>{STYLE}</style></head>'
                    '<body><main><h1>Day 95 — Multi-Agent Scientific Laboratory</h1>'
                    '<p class="note">Open any page offline. Controls cover agent count, individual correctness, shared outcomes, '
                    'stages, retries, critic errors and worker concurrency. All simulations use synthetic assumptions; '
                    'none measure LLM or production performance. Author interpretation review is pending.</p>'
                    '<p>The seven learning sections span topology, collective intelligence, correlated failures, '
                    'error propagation, critic reliability, execution efficiency and architectural trade-offs. '
                    'Additional groups expose state/termination and routing. GIFs show small illustrative samples; '
                    'CSV tables and the manifest preserve quantitative runs and configurations.</p>'
                    + ''.join(sections) + '<p><a href="run_manifest.json">Run manifest and source hashes</a></p></main></body></html>', encoding="utf-8")
