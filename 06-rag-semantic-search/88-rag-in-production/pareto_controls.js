/* Constraints operate on the exported simulation objectives, never made-up points. */
"use strict";
const controls=document.createElement("section");
controls.style.cssText="display:flex;gap:20px;flex-wrap:wrap;padding:20px;background:white";
document.getElementById("chart").before(controls);
const definitions=[["quality","Minimum useful fraction",0,0,1,.05],["latency","Maximum P95 ms",2500,0,20000,100],["availability","Minimum availability",0,0,1,.05],["stale","Maximum stale fraction",1,0,1,.05]];
definitions.forEach(([id,label,value,min,max,step])=>{const wrapper=document.createElement("label");wrapper.textContent=label+" ";const input=document.createElement("input");Object.assign(input,{id,type:"number",value:String(value),min:String(min),max:String(max),step:String(step)});wrapper.append(input);controls.append(wrapper);input.addEventListener("input",update);});
const status=document.createElement("p");status.id="constraint-status";controls.after(status);
function dominance(rows){return rows.map((r,i)=>!rows.some((q,j)=>i!==j&&q.mean_cost<=r.mean_cost&&q.p95_ms<=r.p95_ms&&q.useful_rate>=r.useful_rate&&(q.mean_cost<r.mean_cost||q.p95_ms<r.p95_ms||q.useful_rate>r.useful_rate)));}
function update(){
 if(![...controls.querySelectorAll("input")].every(e=>e.checkValidity())){status.textContent="Choose valid finite constraint values.";return;}
 const n=id=>Number(document.getElementById(id).value);
 const feasible=OBJECTIVES.filter(r=>r.useful_rate>=n("quality")&&r.p95_ms<=n("latency")&&r.availability>=n("availability")&&r.stale_rate<=n("stale"));
 const front=dominance(feasible),names=new Set(feasible.filter((r,i)=>front[i]).map(r=>r.name)),eligible=new Set(feasible.map(r=>r.name));
 const groups=[OBJECTIVES.filter(r=>names.has(r.name)),OBJECTIVES.filter(r=>eligible.has(r.name)&&!names.has(r.name)),OBJECTIVES.filter(r=>!eligible.has(r.name))];
 const traces=groups.map((g,i)=>({type:"scatter3d",mode:"markers",name:["Feasible Pareto","Feasible dominated","Infeasible"][i],x:g.map(r=>r.mean_cost),y:g.map(r=>r.p95_ms),z:g.map(r=>r.useful_rate),text:g.map(r=>`${r.name}, cache=${r.cache}, k=${r.top_k}, ${r.model}<br>availability=${r.availability.toFixed(3)}, stale=${r.stale_rate.toFixed(3)}`),hovertemplate:"%{text}<extra></extra>",marker:{color:["#15803d","#64748b","#b91c1c"][i],size:i===0?9:4,symbol:i===0?"diamond":"circle"}}));
 const chart=document.getElementById("chart");Plotly.react(chart,traces,chart.layout,{responsive:true,displaylogo:false});
 status.textContent=`${feasible.length}/${OBJECTIVES.length} feasible configurations; ${names.size} non-dominated among feasible. Ties remain non-dominated. Hard constraints precede selection.`;
}
update();
