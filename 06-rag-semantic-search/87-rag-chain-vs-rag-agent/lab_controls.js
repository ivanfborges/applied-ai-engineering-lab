/* Offline controls over executed records or explicit mathematical models. */
"use strict";
const ARCH = ["Fixed", "Routed", "Corrective", "Adaptive"];
const COLOR = {Fixed:"#2563eb",Routed:"#0d9488",Corrective:"#ea8a16",Adaptive:"#8b5cf6"};
const control = document.getElementById("controls");
const summary = document.getElementById("summary");
const mean = values => {const a=values.filter(x=>x!==null && Number.isFinite(x));return a.length?a.reduce((s,x)=>s+x,0)/a.length:null;};
function select(id,label,options,value){
  const wrapper=document.createElement("label");wrapper.textContent=label;
  const field=document.createElement("select");field.id=id;
  options.forEach(x=>{const option=document.createElement("option");option.value=String(x);option.textContent=String(x);field.append(option);});
  field.value=String(value??options[0]);wrapper.append(field);control.append(wrapper);field.addEventListener("change",update);return field;
}
function number(id,label,value,min,max,step=1){
  const wrapper=document.createElement("label");wrapper.textContent=label;
  const field=document.createElement("input");Object.assign(field,{id,type:"number",value:String(value),min:String(min),max:String(max),step:String(step)});
  wrapper.append(field);control.append(wrapper);field.addEventListener("input",update);return field;
}
const val=id=>document.getElementById(id)?.value;
const num=id=>Number(val(id));
function plot(id,traces,layout={}){
  // Plotly 6 JavaScript expects title objects; Python converts shorthand for us.
  if(typeof layout.title==="string")layout.title={text:layout.title};
  for(const key of ["xaxis","yaxis"]){
    if(typeof layout[key]?.title==="string")layout[key].title={text:layout[key].title};
  }
  if(layout.scene){
    for(const key of ["xaxis","yaxis","zaxis"]){
      if(typeof layout.scene[key]?.title==="string")layout.scene[key].title={text:layout.scene[key].title};
    }
  }
  return Plotly.react(id,traces,{template:"plotly_white",height:530,margin:{t:75,b:100,l:75,r:50},font:{size:14},...layout},{responsive:true,displaylogo:false});
}
function title(text,note){document.getElementById("heading").textContent=text;document.getElementById("explanation").textContent=note;}
function validInputs(){return [...control.querySelectorAll("input")].every(x=>x.checkValidity());}
function filters(){
  return DATA.rows.filter(r=>(val("category")==="all"||r.category===val("category")) && r.top_k===num("k") &&
    r.max_calls===num("budget") && r.noise===(val("noise")==="on") && r.conflicts_enabled===(val("conflicts")==="on") &&
    (r.architecture!=="Adaptive"||r.reliability===num("reliability")));
}
function workloadControls(){
  select("category","Query category",["all",...new Set(DATA.rows.map(r=>r.category))],"all");
  select("k","Top-k",[1,2,4],1);select("budget","Retrieval call cap",[1,2,4],4);
  select("reliability","Injected controller reliability",[1,.85],1);
  const levels=[...new Set(DATA.rows.map(r=>r.noise))];
  select("noise","Retrieval noise",levels.includes(true)?["off","on"]:["off"],"off");
  select("conflicts","Active conflicting source",levels.includes(true)?["off","on"]:["off"],"off");
}
function group(rows,keys){
  const out=new Map();rows.forEach(r=>{const key=keys.map(k=>r[k]).join("|");if(!out.has(key))out.set(key,[]);out.get(key).push(r);});return [...out.values()];
}
function aggregate(rows){return group(rows,["architecture","category","top_k","max_calls","reliability","noise","conflicts_enabled"]).map(g=>({
  ...g[0],task_success:mean(g.map(r=>r.task_success)),fact_coverage:mean(g.map(r=>r.fact_coverage)),
  modeled_cost:mean(g.map(r=>r.modeled_cost)),modeled_ms:mean(g.map(r=>r.modeled_ms)),
  modeled_risk:mean(g.map(r=>r.modeled_risk)),evidence_precision:mean(g.map(r=>r.evidence_precision)),
  max_modeled_ms:Math.max(...g.map(r=>r.modeled_ms)),max_modeled_cost:Math.max(...g.map(r=>r.modeled_cost)),
  max_retrieval_calls:Math.max(...g.map(r=>r.retrieval_calls)),
  min_fact_coverage:Math.min(1,...g.filter(r=>!r.abstention_expected).map(r=>r.fact_coverage??1)),
  required_abstention_success:Math.min(1,...g.filter(r=>r.abstention_expected).map(r=>r.task_success))}));}
function utility(r){return r.task_success-num("wc")*r.modeled_cost-num("wt")*r.modeled_ms/1000-num("wr")*r.modeled_risk;}
function weights(){number("wc","Cost weight (quality / illustrative $)",1,0,100,.5);number("wt","Latency weight (quality / second)",.05,0,10,.01);number("wr","Risk weight (quality / risk unit)",.3,0,10,.1);}
function nondominated(rows){return rows.map((r,i)=>!rows.some((p,j)=>j!==i && p.modeled_cost<=r.modeled_cost && p.modeled_ms<=r.modeled_ms && p.task_success>=r.task_success && (p.modeled_cost<r.modeled_cost||p.modeled_ms<r.modeled_ms||p.task_success>r.task_success)));}

if(MODE==="benchmark_dashboard"){
  title("Experimental benchmark dashboard","Executed local synthetic experiments. Filters select recorded runs, not new browser-side retrieval. Every path shares TF-IDF, corpus variant and a maximum of four returned documents (duplicates consume slots). A call cap is an upper bound; the fixed chain still makes only one call.");
  workloadControls();
  select("metric","Primary metric",["task_success","fact_coverage","evidence_recall","evidence_precision","retrieval_calls","duplicate_rate","appropriate_abstention","controller_error_rate","budget_exhaustion"],"fact_coverage");
  select("diagnostic","Distribution / failures",["local_ms","retrieval_calls","termination_reason"],"local_ms");
  select("case","Trace case",[...new Set(DATA.rows.map(r=>r.case_id))],"multihop");
  select("traceArch","Trace architecture",ARCH,"Adaptive");
} else if(MODE==="latency_budget_simulator"){
  title("Latency and execution budget model","Illustrative sequential decomposition; no measured service latency. Parallel mode overlaps only the retrieval tool batch, assumes queries are already known, and is not a faithful schedule for dependent reference-following. The controller always pays an initial decision unless an external deterministic router is selected.");
  number("calls","Requested retrieval calls",2,0,12);number("decisions","Controller decisions",3,0,20);
  number("retrieval","Retrieval latency (ms)",120,0,3000,20);number("controller","Controller latency (ms)",600,0,5000,50);
  number("generation","Generation latency (ms)",800,0,10000,100);number("steps","Maximum retrieval steps",4,0,12);
  select("parallel","Tool schedule",["sequential","parallel"],"sequential");select("router","External deterministic router",["no","yes"],"no");
} else if(MODE==="architecture_pareto_frontier"){
  title("Cost–latency–quality trade-offs","Quality is observed task success on authored questions. Cost, risk and production latency are synthetic assumptions. Cost = $0.0002 × retrieval calls + $0.002 × decisions + $0.004 per constructed answer; latency uses 120/600/800 ms tool/controller/generation assumptions. Compare categories separately; a frontier is workload- and assumption-dependent.");
  select("category","Query category",[...new Set(DATA.rows.map(r=>r.category))],"multihop");
  select("noise","Retrieval noise",["off","on"],"off");select("conflicts","Active conflicting source",["off","on"],"off");
  select("reliability","Injected controller reliability",[1,.85],1);weights();
} else if(MODE==="architecture_selection_heatmap"){
  title("Architecture selection under hard constraints","Cells choose the highest-utility feasible configuration among executed top-k values. All have the same four-document maximum. Hard latency, cost, recall-completeness and retrieval limits reject configurations before utility scoring. Ties use the displayed architecture order. Categories are workload segments, not a universal complexity scale.");
  weights();number("latencyCap","Hard modeled latency cap (ms)",4000,0,20000,100);
  number("costCap","Hard modeled cost cap ($)",.05,0,1,.001);
  number("coverageMin","Minimum fact coverage (supported tasks)",.5,0,1,.1);
  number("callCap","Hard retrieval-call cap",4,0,4);
  select("reliability","Controller reliability",[1,.85],1);select("noise","Retrieval noise",["off","on"],"off");
  select("conflicts","Active conflicting source",["off","on"],"off");
} else if(MODE==="architecture_utility_surface_3d"){
  title("Illustrative utility surface — mathematical assumptions","This is a synthetic response model, not interpolated experimental performance. Define Q(c,b)=1−exp(−b/(1+c)), cost=.002b+.004, latency=.8+.72b seconds, risk=1−p^(b+1). c is an illustrative difficulty parameter and b the retrieval budget. The model is for exploring weights, not selecting an architecture from measured evidence.");
  weights();number("p","Illustrative per-decision reliability",.95,.5,1,.01);
}

function update(){
  if(!validInputs()){summary.textContent="Choose finite values within the displayed ranges.";return;}
  if(MODE==="benchmark_dashboard"){
    const rows=filters(),metric=val("metric"),categories=[...new Set(rows.map(r=>r.category))];
    const traces=ARCH.map(a=>({type:"bar",name:a,marker:{color:COLOR[a]},x:categories,
      y:categories.map(c=>mean(rows.filter(r=>r.architecture===a&&r.category===c).map(r=>r[metric])))}));
    plot("plot",traces,{title:`Executed metric: ${metric}`,barmode:"group",yaxis:{title:metric}});
    const diagnostic=val("diagnostic");
    if(diagnostic==="termination_reason"){
      const reasons=[...new Set(rows.map(r=>r.termination_reason))];
      plot("plot2",ARCH.map(a=>({type:"bar",name:a,marker:{color:COLOR[a]},x:reasons,y:reasons.map(reason=>rows.filter(r=>r.architecture===a&&r.termination_reason===reason).length)})),{title:"Observed termination categories",barmode:"stack",yaxis:{title:"Executed runs"}});
    }else{
      plot("plot2",ARCH.map(a=>({type:"box",name:a,y:rows.filter(r=>r.architecture===a).map(r=>r[diagnostic]),marker:{color:COLOR[a]},boxpoints:"all"})),{title:diagnostic==="local_ms"?"Actual local Python time — single observation per cell":"Actual retrieval-call distribution",yaxis:{title:diagnostic==="local_ms"?"Measured local milliseconds":"Retrieval calls"}});
    }
    summary.textContent=`${rows.length} executed rows selected. Null metrics are excluded, never filled with zeros. Appropriate abstention is conditional on tasks requiring abstention. No LLM or production benchmark. Seed ${DATA.seed}.`;
    const selected=rows.find(r=>r.case_id===val("case")&&r.architecture===val("traceArch"));
    const trace=DATA.traces.find(t=>t.run_id===selected?.run_id);
    const pre=document.getElementById("trace");pre.hidden=false;pre.textContent=trace?JSON.stringify(trace,null,2):"No trace for this category/case combination.";
  }else if(MODE==="latency_budget_simulator"){
    const n=Math.min(num("calls"),num("steps")),d=val("router")==="yes"?0:Math.max(1,num("decisions"));
    const tr=(val("parallel")==="parallel"?(n?1:0):n)*num("retrieval"),tc=d*num("controller"),tg=num("generation"),total=tr+tc+tg,chain=num("retrieval")+tg;
    const starts=[0,tc,tc+tr];
    plot("plot",[{type:"bar",orientation:"h",y:["Controller","Retrieval","Generation"],x:[tc,tr,tg],base:starts,marker:{color:[COLOR.Adaptive,"#0891b2","#15803d"]},text:[`${d} decisions`,`${n} tool calls`,"answer construction"],textposition:"auto"}],{title:"Modeled adaptive timeline (ms)",xaxis:{title:"Modeled milliseconds"}});
    plot("plot2",[{type:"bar",x:["Fixed chain","Adaptive / routed model"],y:[chain,total],marker:{color:[COLOR.Fixed,COLOR.Adaptive]}}],{title:"Modeled total latency",yaxis:{title:"Milliseconds"}});
    summary.textContent=`Adaptive total ${total.toFixed(0)} ms = ${tc} decision + ${tr} retrieval + ${tg} generation. Fixed chain ${chain} ms. Ratio ${chain?(total/chain).toFixed(2):"n/a"}. ${num("calls")>num("steps")?"Requested retrievals truncated by budget; evidence sufficiency is unknown.":"Within retrieval-step cap."} ${n===0&&d>0?"Initial decision overhead is included.":""}`;
  }else if(MODE==="architecture_pareto_frontier"){
    const rows=aggregate(DATA.rows.filter(r=>r.category===val("category")&&r.noise===(val("noise")==="on")&&r.conflicts_enabled===(val("conflicts")==="on")&&(r.architecture!=="Adaptive"||r.reliability===num("reliability"))));
    const mask=nondominated(rows),labels=rows.map((r,i)=>`${r.architecture}, k=${r.top_k}, cap=${r.max_calls}<br>quality=${r.task_success.toFixed(2)}<br>utility=${utility(r).toFixed(3)}<br>${mask[i]?"non-dominated":"dominated"}`);
    const cloud=ARCH.map(a=>{
      const indices=rows.map((r,i)=>r.architecture===a?i:-1).filter(i=>i>=0);
      return {type:"scatter3d",mode:"markers",name:a,
        x:indices.map(i=>rows[i].modeled_cost),y:indices.map(i=>rows[i].modeled_ms/1000),
        z:indices.map(i=>rows[i].task_success),text:indices.map(i=>labels[i]),hovertemplate:"%{text}<extra></extra>",
        marker:{color:COLOR[a],size:indices.map(i=>mask[i]?9:4),symbol:indices.map(i=>mask[i]?"diamond":"circle")}};
    });
    plot("plot",cloud,{title:"Non-dominated configurations use larger diamonds",scene:{xaxis:{title:"Modeled cost ($)"},yaxis:{title:"Modeled latency (s)"},zaxis:{title:"Observed task success"}}});
    const sorted=rows.map(r=>({...r,u:utility(r)})).sort((a,b)=>b.u-a.u).slice(0,12);
    plot("plot2",[{type:"bar",x:sorted.map(r=>`${r.architecture} k${r.top_k}/b${r.max_calls}`),y:sorted.map(r=>r.u),marker:{color:sorted.map(r=>COLOR[r.architecture])}}],{title:"Utility under selected conversion weights",yaxis:{title:"Quality-equivalent units"}});
    summary.textContent=`${rows.length} observed configuration cells; ${mask.filter(Boolean).length} are non-dominated, including ties. Frontier membership ignores utility weights; the utility ranking changes with weights. Risk model = 1−reliability^(decision count).`;
  }else if(MODE==="architecture_selection_heatmap"){
    const rows=aggregate(DATA.rows.filter(r=>r.noise===(val("noise")==="on")&&r.conflicts_enabled===(val("conflicts")==="on")&&(r.architecture!=="Adaptive"||r.reliability===num("reliability"))));
    const categories=[...new Set(rows.map(r=>r.category))],budgets=[1,2,4],z=[],text=[];
    categories.forEach(category=>{const codes=[],labels=[];budgets.forEach(budget=>{
      const feasible=rows.filter(r=>r.category===category&&r.max_calls===budget&&r.max_retrieval_calls<=num("callCap")&&r.max_modeled_ms<=num("latencyCap")&&r.max_modeled_cost<=num("costCap")&&r.required_abstention_success===1&&r.min_fact_coverage>=num("coverageMin"));
      feasible.sort((a,b)=>utility(b)-utility(a)||ARCH.indexOf(a.architecture)-ARCH.indexOf(b.architecture)||a.top_k-b.top_k);
      const best=feasible[0];codes.push(best?ARCH.indexOf(best.architecture)+1:0);labels.push(best?`${best.architecture} k=${best.top_k}<br>U=${utility(best).toFixed(3)}`:"No feasible configuration");
    });z.push(codes);text.push(labels);});
    plot("plot",[{type:"heatmap",x:budgets.map(b=>`cap=${b}`),y:categories,z,text,texttemplate:"%{text}",hovertemplate:"%{y} %{x}<br>%{text}<extra></extra>",zmin:0,zmax:4,colorscale:[[0,"#cbd5e1"],[.1249,"#cbd5e1"],[.125,COLOR.Fixed],[.3749,COLOR.Fixed],[.375,COLOR.Routed],[.6249,COLOR.Routed],[.625,COLOR.Corrective],[.8749,COLOR.Corrective],[.875,COLOR.Adaptive],[1,COLOR.Adaptive]],colorbar:{tickvals:[0,1,2,3,4],ticktext:["Infeasible",...ARCH]}}],{title:"Highest feasible utility from executed configurations",xaxis:{title:"Maximum tool-call budget"}});
    document.getElementById("plot2").style.display="none";
    summary.textContent="Hard constraints applied before ranking. No feasible cell means abstaining from architecture selection. Completeness applies to answerable tasks; every case requiring abstention must succeed before a configuration is feasible, including disputed facts in otherwise simple questions.";
  }else if(MODE==="architecture_utility_surface_3d"){
    const complexity=Array.from({length:15},(_,i)=>i/2),budget=Array.from({length:12},(_,i)=>i/2);
    const z=complexity.map(c=>budget.map(b=>(1-Math.exp(-b/(1+c)))-num("wc")*(.002*b+.004)-num("wt")*(.8+.72*b)-num("wr")*(1-num("p")**(b+1))));
    plot("plot",[{type:"surface",x:budget,y:complexity,z,colorscale:"Viridis"}],{title:"Explicit mathematical utility model (not measured)",scene:{xaxis:{title:"Retrieval budget b"},yaxis:{title:"Illustrative difficulty c"},zaxis:{title:"Modeled utility"}}});
    document.getElementById("plot2").style.display="none";summary.textContent="Smoothness comes from the declared equations only. No empirical benchmark values were fitted or invented.";
  }
}
update();
