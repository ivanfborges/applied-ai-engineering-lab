/* Offline controls. Manual labels, measured representations and simulated scores stay separate. */
(function (root) {
  "use strict";
  const palette = {evidence: "#2868b2", entailment: "#18835e", contradiction: "#cb394b",
    neutral: "#c97913", verification: "#7955b5", inactive: "#8995a5"};
  const metricKeys = ["faithfulness", "citation_completeness", "citation_precision", "citation_validity", "risk_weighted_faithfulness"];
  const metricNames = ["Faithfulness", "Citation completeness", "Citation precision", "ID validity", "Weighted faithfulness"];
  function thresholdMetrics(scores, labels, threshold) {
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1 || scores.length !== labels.length)
      throw new Error("Threshold must be in [0,1] and labels must align.");
    let tp = 0, fp = 0, tn = 0, fn = 0;
    scores.forEach((score, i) => {
      if (!Number.isFinite(score) || score < 0 || score > 1 || typeof labels[i] !== "boolean")
        throw new Error("Scores require finite [0,1] values and boolean labels.");
      if (score >= threshold) { if (labels[i]) tp++; else fp++; }
      else { if (labels[i]) fn++; else tn++; }
    });
    const accepted = tp + fp, n = scores.length;
    return {threshold, tp, fp, tn, fn, candidates: n, accepted,
      coverage: n ? accepted / n : null, acceptance_rate: n ? accepted / n : null,
      abstention_rate: n ? (n - accepted) / n : null,
      selective_risk: accepted ? fp / accepted : null, precision: accepted ? tp / accepted : null,
      false_acceptance_rate: fp + tn ? fp / (fp + tn) : null};
  }
  function weighted(support, weights) {
    if (support.length !== weights.length || weights.some(w => !Number.isFinite(w) || w < 0)
        || support.some(v => typeof v !== "boolean")) throw new Error("Weights must be finite, nonnegative and aligned with boolean support.");
    const total = weights.reduce((a, b) => a + b, 0);
    return total ? weights.reduce((sum, w, i) => sum + (support[i] ? w : 0), 0) / total : null;
  }
  function temporal(policies, when, scope) {
    const eligible = policies.filter(p => p.effective <= when && (!p.until || when < p.until) && (p.scope === "all" || p.scope === scope));
    if (!eligible.length) return {eligible: [], selected: [], decision: "abstain: no applicable evidence", days: null};
    const authority = Math.max(...eligible.map(p => p.authority));
    const revision = Math.max(...eligible.filter(p => p.authority === authority).map(p => p.revision));
    const winners = eligible.filter(p => p.authority === authority && p.revision === revision);
    const values = [...new Set(winners.map(p => p.carryover_days))];
    return {eligible: eligible.map(p => p.source_id), selected: winners.map(p => p.source_id),
      decision: values.length === 1 ? "accept metadata-selected version" : "abstain: unresolved authority/version tie",
      days: values.length === 1 ? values[0] : null};
  }
  function threeClass(probabilities, entailment, contradiction) {
    if (!(entailment > .5 && entailment <= 1 && contradiction > .5 && contradiction <= 1))
      throw new Error("Three-class thresholds must be greater than 0.5 and at most 1.");
    return probabilities.map(p => {
      if (p.length !== 3 || p.some(v => !Number.isFinite(v) || v < 0 || v > 1) || Math.abs(p.reduce((a, b) => a + b, 0) - 1) > 1e-8)
        throw new Error("Require normalized E/C/N probabilities.");
      return p[0] >= entailment ? "accept" : p[1] >= contradiction ? "reject" : "abstain";
    });
  }
  const api = {thresholdMetrics, weighted, temporal, threeClass, state: null};
  root.Lab85 = api;
  if (typeof module !== "undefined") module.exports = api;
  if (typeof document === "undefined") return;

  const payload = JSON.parse(document.getElementById("lab-data").textContent);
  const d = payload.data, kind = payload.kind;
  const value = id => document.getElementById(id).value;
  const num = id => Number(value(id));
  const pct = v => v === null ? "N/A" : (100 * v).toFixed(1) + "%";
  const config = {responsive: true, displaylogo: false, scrollZoom: true};
  const base = {paper_bgcolor: "white", plot_bgcolor: "#f4f7fb", font: {family: "system-ui", color: "#182b45", size: 13},
    margin: {l: 85, r: 40, t: 65, b: 75}, legend: {orientation: "h", y: -0.2}, uirevision: "day85"};
  async function plot(id, traces, layout = {}) {
    const el = document.getElementById(id);
    el.style.display = "block";
    // Plotly.js requires a title object; the Python wrapper's string coercion is absent here.
    const title=typeof layout.title==="string"?{text:layout.title,x:0,xanchor:"left",font:{size:17}}:layout.title;
    await Plotly.react(el, traces, {...base, height: 480, ...layout, title}, config);
  }
  function detail(obj) { document.getElementById("detail").textContent = JSON.stringify(obj, null, 2); }
  function hide(id) { document.getElementById(id).style.display = "none"; }
  function manualRelation(claim, source) {
    const annotation = d.judgments[claim];
    return annotation.supporting.includes(source) ? "entailment" : annotation.contradicting.includes(source) ? "contradiction" : "neutral";
  }
  function fractions(state) {
    const c = state.report.counts, w = state.report.weighted_counts;
    return [[c.supported_claims, c.claims], [c.sufficiently_cited_claims, c.claims], [c.supporting_links, c.citation_links],
      [c.valid_links, c.citation_links], [w.supported_weight, w.total_weight]].map(([a, b]) => b ? a + "/" + b : "N/A (0 denominator)");
  }
  async function semantic() {
    const points = d.representations.projection, ns = d.sources.length, traces = [], filter = value("category");
    const category = i => i < ns ? "evidence" : manualRelation(d.claims[i - ns].claim_id, d.associated[d.claims[i - ns].claim_id]);
    for (const label of ["evidence", "entailment", "contradiction", "neutral"]) {
      const ids = points.map((_, i) => i).filter(i => category(i) === label && (filter === "all" || filter === label));
      traces.push({type: "scatter3d", mode: "markers+text", name: label,
        x: ids.map(i => points[i][0]), y: ids.map(i => points[i][1]), z: ids.map(i => points[i][2]),
        text: ids.map(i => i < ns ? d.sources[i].source_id : d.claims[i - ns].claim_id), textposition: "top center",
        hovertext: ids.map(i => i < ns ? d.sources[i].source_id + " · " + d.sources[i].text : (() => {
          const c = d.claims[i - ns], si = d.sources.findIndex(s => s.source_id === d.associated[c.claim_id]);
          return c.claim_id + ": " + c.text + "<br>Associated " + d.sources[si].source_id + ": " + d.sources[si].text
            + "<br>Original-space cosine=" + d.representations.cosine[i - ns][si].toFixed(4) + "<br>Manual label=" + label;
        })()), hoverinfo: "text", marker: {size: label === "evidence" ? 8 : 6, color: palette[label], symbol: label === "evidence" ? "circle" : "diamond", line: {color: "white", width: 1}}});
    }
    d.claims.forEach((c, i) => {
      const label = category(ns + i);
      if (filter !== "all" && filter !== label) return;
      const j = d.sources.findIndex(s => s.source_id === d.associated[c.claim_id]);
      traces.push({type: "scatter3d", mode: "lines", showlegend: false, hoverinfo: "skip", line: {color: palette[label], width: 2},
        x: [points[j][0], points[ns+i][0]], y: [points[j][1], points[ns+i][1]], z: [points[j][2], points[ns+i][2]]});
    });
    const range = axis => {
      const vals=points.map(p=>p[axis]),lo=Math.min(...vals),hi=Math.max(...vals),margin=Math.max((hi-lo)*.12,.05);
      return [lo-margin,hi+margin];
    };
    await plot("chart", traces, {height: 690, title: d.representations.method + " · actual coordinates, no jitter",
      scene: {xaxis: {range:range(0),title: {text: "Projection 1"}}, yaxis: {range:range(1),title: {text: "Projection 2"}}, zaxis: {range:range(2),title: {text: "Projection 3"}}, aspectmode: "data"}});
    detail({origin: "Measured representations; manual logical labels; projection distances may distort", category: filter,
      explained_variance_ratio: d.representations.explained_variance_ratio, associated_scores: d.claims.map((c,i) => ({claim: c.claim_id, source: d.associated[c.claim_id], cosine: d.representations.associated_scores[i], label: manualRelation(c.claim_id, d.associated[c.claim_id])}))});
    return {category: filter, displayed_categories: traces.filter(t => t.name).map(t => t.name)};
  }
  async function similarity() {
    const categorical = value("heatmap") === "labels", ci = d.claims.findIndex(c => c.claim_id === value("claim"));
    const z = categorical ? d.representations.labels.map(row => row.map(v => ({neutral:0,contradiction:1,entailment:2})[v])) : d.representations.cosine;
    const hover = d.claims.map((c,i) => d.sources.map((s,j) => c.claim_id + ": " + c.text + "<br>" + s.source_id + ": " + s.text + "<br>Cosine=" + d.representations.cosine[i][j].toFixed(4) + "<br>Manual=" + d.representations.labels[i][j]));
    await plot("chart", [{type:"heatmap", x:d.sources.map(s=>s.source_id), y:d.claims.map(c=>c.claim_id), z, zmin: categorical ? 0 : -1, zmax: categorical ? 2 : 1,
      colorscale:categorical ? [[0,palette.neutral],[.25,palette.neutral],[.26,palette.contradiction],[.74,palette.contradiction],[.75,palette.entailment],[1,palette.entailment]] : [[0,"#eef4fc"],[1,palette.evidence]],
      hovertext:hover, hoverinfo:"text", colorbar: categorical ? {tickvals:[0,1,2],ticktext:["Neutral","Contradiction","Entailment"]} : {title:{text:"Cosine"}}}],
      {height:650,title:categorical ? "Manual relationships (categorical, not probabilities)" : "Measured cosine in the original representation space", yaxis:{autorange:"reversed"}});
    const traces = [{type:"bar",name:"Original-space cosine",x:d.sources.map(s=>s.source_id),y:d.representations.cosine[ci],
      text:d.representations.labels[ci],textposition:"outside",marker:{color:palette.evidence}}];
    if (d.nli) for (let k=0;k<3;k++) traces.push({type:"bar",name:["NLI entailment","NLI contradiction","NLI neutral"][k],
      x:d.sources.map(s=>s.source_id),y:d.nli[ci].map(p=>p[k]),marker:{color:[palette.entailment,palette.contradiction,palette.neutral][k]}});
    await plot("aux",traces,{barmode:"group",title:d.claims[ci].claim_id + ": " + d.claims[ci].text,yaxis:{range:[-0.1,1.2],title:{text:d.nli?"Cosine / uncalibrated NLI probabilities":"Cosine; text gives manual relation"}}});
    if(d.nli) await plot("extra",[{type:"scatter",mode:"markers",x:d.representations.cosine.flat(),y:d.nli.flat().map(p=>p[0]),
      text:hover.flat(),hoverinfo:"text",marker:{color:d.representations.labels.flat().map(v=>palette[v]),symbol:"diamond",size:8}}],
      {title:"Actual local NLI inference against measured cosine",xaxis:{title:{text:"Original-space cosine"}},yaxis:{title:{text:"NLI entailment probability (uncalibrated)"},range:[0,1]}});
    detail({claim:d.claims[ci],labels:d.representations.labels[ci],cosine:d.representations.cosine[ci],nli:d.nli?d.nli[ci]:"Unavailable/not requested: manual categories only"});
    return {claim:d.claims[ci].claim_id,heatmap:categorical?"labels":"cosine",nli:!!d.nli};
  }
  async function attribution() {
    const step=num("step"), s=d.attribution[step], traces=[], active=new Set(s.claims.map(c=>c.claim_id));
    const positions={C1:[0,3],C2:[0,2],C3:[0,1],C4:[0,0],S1:[1,3],S2:[1,2],S3:[1,1],S9:[1,0]};
    const edge=(a,b,color,dash,label)=>traces.push({type:"scatter",mode:"lines",x:[positions[a][0],positions[b][0]],y:[positions[a][1],positions[b][1]],name:label,
      showlegend:false,hovertemplate:a+" → "+b+"<br>"+label+"<extra></extra>",line:{color,width:3,dash}});
    if(step>=2) for(const c of s.claims){
      for(const sid of new Set(c.citations)){
        const correct=d.baseline_judgments[c.claim_id].supporting.includes(sid);
        edge(c.claim_id,sid,step<4&&sid!=="S9"?palette.inactive:correct?palette.entailment:palette.contradiction,sid==="S9"?"dash":"solid",
          sid==="S9"?"Nonexistent source":correct?"Supporting citation":"Contradictory or irrelevant citation");
      }
      if(step>=4) for(const sid of d.baseline_judgments[c.claim_id].supporting) if(!c.citations.includes(sid)) edge(c.claim_id,sid,palette.neutral,"dash","Missing supporting citation");
    }
    traces.push({type:"scatter",mode:"markers+text",name:"Claims",x:[0,0,0,0],y:[3,2,1,0],text:d.baseline_claims.map(c=>c.claim_id),
      hovertext:d.baseline_claims.map(c=>c.claim_id+": "+c.text+(active.has(c.claim_id)?"":" (withheld)")),hoverinfo:"text",textposition:"middle left",
      marker:{size:27,symbol:"square",color:d.baseline_claims.map(c=>!active.has(c.claim_id)?palette.inactive:c.claim_id==="C2"&&step>=5?palette.contradiction:palette.verification)}});
    if(step>=1) traces.push({type:"scatter",mode:"markers+text",name:"Evidence / missing placeholder",x:[1,1,1,1],y:[3,2,1,0],text:["S1","S2","S3","S9 (NONEXISTENT)"],textposition:"middle right",
      hovertext:d.baseline_sources.map(s=>s.text).concat(["S9 does not exist; this node is a fabricated-ID placeholder"]),hoverinfo:"text",
      marker:{size:28,symbol:["circle","circle","circle","x-open"],color:[palette.evidence,palette.evidence,palette.evidence,palette.contradiction]}});
    await plot("chart",traces,{height:530,title:(step+1)+"/10 · "+s.name,xaxis:{range:[-.4,1.6],visible:false},yaxis:{range:[-.5,3.5],visible:false},showlegend:false});
    detail({step:step+1,explanation:s.note,edge_legend:{"solid green":"Supporting","solid red":"Wrong existing source","dashed orange":"Missing supporting link","dashed red + X":"Nonexistent source"},
      claims:s.claims,metrics:s.report.metrics,answer_coverage:s.answer_coverage,final_snapshot_references:s.references||[]});
    return {step,claims:s.claims.map(c=>c.claim_id),coverage:s.answer_coverage};
  }
  async function metrics() {
    const i=num("scenario"),s=d.metrics[i],values=metricKeys.map(k=>s.report.metrics[k]);
    await plot("chart",[{type:"bar",x:metricNames,y:values,text:values.map((v,j)=>fractions(s)[j]+" · "+pct(v)),textposition:"outside",marker:{color:palette.verification}}],
      {title:s.name+" · retained baseline claim coverage "+pct(s.answer_coverage),yaxis:{range:[0,1.25],title:{text:"Calculated metric; N/A values omitted"}}});
    await plot("aux",metricKeys.map((k,j)=>({type:"scatter",mode:"lines+markers",name:metricNames[j],x:d.metrics.map(s=>s.name),y:d.metrics.map(s=>s.report.metrics[k])})),
      {height:530,title:"Independent interventions from baseline; not a cumulative trajectory",yaxis:{range:[0,1.05]},xaxis:{tickangle:-25},shapes:[{type:"line",xref:"x",x0:i,x1:i,y0:0,y1:1,line:{color:palette.verification,dash:"dot"}}]});
    detail({explanation:s.note,metrics:s.report.metrics,numerator_denominator:Object.fromEntries(metricNames.map((k,j)=>[k,fractions(s)[j]])),counts:s.report.counts,claims:s.claims,available_sources:s.source_ids,answer_coverage:s.answer_coverage});
    return {scenario:i,...s.report.metrics,answer_coverage:s.answer_coverage};
  }
  async function threshold() {
    const t=num("threshold"),split=value("split"),f=d.verifier;
    const ids=f.scores.map((_,i)=>i).filter(i=>split==="all"||f.split[i]===split),scores=ids.map(i=>f.scores[i]),labels=ids.map(i=>f.supported[i]);
    const r=thresholdMetrics(scores,labels,t),sweep=Array.from({length:101},(_,i)=>thresholdMetrics(scores,labels,i/100));
    await plot("chart",[true,false].map(flag=>({type:"histogram",name:flag?"Supported":"Unsupported",x:scores.filter((_,i)=>labels[i]===flag),
      xbins:{start:0,end:1,size:.05},opacity:.55,marker:{color:flag?palette.entailment:palette.contradiction}})),
      {title:"Synthetic confidence distributions · threshold "+t.toFixed(2),barmode:"overlay",xaxis:{range:[0,1],title:{text:"Simulated verifier confidence"}},yaxis:{title:{text:"Count"}},shapes:[{type:"line",x0:t,x1:t,y0:0,y1:1,yref:"paper",line:{color:palette.verification,width:3}}]});
    await plot("aux",[{type:"heatmap",x:["Accept","Withhold"],y:["Supported","Unsupported"],z:[[r.tp,r.fn],[r.fp,r.tn]],text:[["TP "+r.tp,"FN "+r.fn],["FP "+r.fp,"TN "+r.tn]],texttemplate:"%{text}",colorscale:[[0,"#f2edf9"],[1,palette.verification]],showscale:false,xaxis:"x",yaxis:"y"},
      ...[true,false].map(flag=>({type:"scatter",mode:"markers",name:flag?"Supported scores":"Unsupported scores",x:scores.filter((_,i)=>labels[i]===flag),y:scores.filter((_,i)=>labels[i]===flag).map(()=>flag?1:0),
        marker:{size:10,color:scores.filter((_,i)=>labels[i]===flag).map(v=>v>=t?(flag?palette.entailment:palette.contradiction):palette.inactive),symbol:scores.filter((_,i)=>labels[i]===flag).map(v=>v>=t?"circle":"circle-open")},xaxis:"x2",yaxis:"y2"}))],
      {title:"Confusion matrix and per-claim decisions · coverage "+pct(r.coverage)+" · risk "+pct(r.selective_risk),xaxis:{domain:[0,.35]},yaxis:{domain:[0,1],autorange:"reversed"},xaxis2:{domain:[.52,1],range:[0,1],title:{text:"Simulated score; hollow = withheld"}},yaxis2:{anchor:"x2",tickvals:[0,1],ticktext:["Unsupported","Supported"],range:[-.4,1.4]}});
    await plot("extra",[{type:"scatter",mode:"lines",name:"Coverage",x:sweep.map(r=>r.threshold),y:sweep.map(r=>r.coverage),line:{color:palette.evidence}},
      {type:"scatter",mode:"lines",name:"Selective risk",x:sweep.map(r=>r.threshold),y:sweep.map(r=>r.selective_risk),line:{color:palette.contradiction}},
      {type:"scatter",mode:"lines+markers",name:"Risk–coverage",x:sweep.map(r=>r.coverage),y:sweep.map(r=>r.selective_risk),xaxis:"x2",yaxis:"y2",line:{color:palette.verification}},
      {type:"scatter",mode:"markers",name:"Current",x:[r.coverage],y:[r.selective_risk],xaxis:"x2",yaxis:"y2",marker:{size:14,symbol:"diamond",color:palette.neutral}}],
      {title:"Coverage can decrease while empirical risk changes non-monotonically",xaxis:{domain:[0,.42],range:[0,1],title:{text:"Threshold"}},yaxis:{range:[0,1]},xaxis2:{domain:[.59,1],range:[0,1],title:{text:"Coverage"}},yaxis2:{anchor:"x2",range:[0,1],title:{text:"Selective risk"}}});
    const decisions=threeClass(d.three_class,num("entailment"),num("contradiction"));
    let div=document.getElementById("three");
    if(!div){div=document.createElement("div");div.id="three";div.className="chart";document.getElementById("extra").after(div);}
    await plot("three",[0,1,2].map(k=>({type:"bar",name:["Entailment","Contradiction","Neutral"][k],x:decisions.map((v,i)=>"T"+(i+1)+": "+v),y:d.three_class.map(p=>p[k]),marker:{color:[palette.entailment,palette.contradiction,palette.neutral][k]}})),
      {title:"Separate three-class probability SIMULATION · accept / reject / abstain",barmode:"stack",yaxis:{range:[0,1],title:{text:"Synthetic normalized probabilities"}}});
    detail({...r,score_origin:f.score_origin,formulas:{false_acceptance_rate:"FP/(FP+TN)",selective_risk:"FP/(TP+FP)",coverage:"accepted/candidates"},split,three_class:{probabilities:d.three_class,decisions},warning:"Exploration only; no threshold selected or held-out benchmark claimed."});
    return {...r,split,three_class_decisions:decisions};
  }
  async function temporalView() {
    const when=value("date"),scope=value("scope");
    if(!when) throw new Error("Choose a reference date.");
    const r=temporal(d.policies,when,scope),raw=d.temporal_similarity;
    await plot("chart",[{type:"bar",x:raw.map(s=>s.source_id),y:raw.map(s=>s.cosine),text:raw.map(s=>r.selected.includes(s.source_id)?"winning metadata candidate":r.eligible.includes(s.source_id)?"eligible, lower priority":"filtered out"),textposition:"outside",
      marker:{color:raw.map(s=>r.selected.includes(s.source_id)?(r.days===null?palette.neutral:palette.entailment):r.eligible.includes(s.source_id)?palette.evidence:palette.inactive)}}],
      {title:"Similarity-only ranking is fixed; applicability changes as of "+when,yaxis:{range:[0,1.25],title:{text:"Measured lexical cosine"}}});
    await plot("aux",d.policies.map(p=>({type:"bar",orientation:"h",name:p.source_id,x:[Date.parse(p.until||"2028-12-31")-Date.parse(p.effective)],base:[p.effective],y:[p.source_id],
      text:[p.carryover_days+" days · authority "+p.authority+" · rev "+p.revision+" · "+p.scope],textposition:"inside",marker:{color:r.selected.includes(p.source_id)?palette.entailment:palette.inactive},hovertemplate:p.source_id+": "+p.text+"<extra></extra>"})),
      {title:r.decision+" · applicable days="+(r.days===null?"unresolved":r.days),barmode:"overlay",xaxis:{type:"date",range:["2023-01-01","2029-01-01"],title:{text:"Validity [effective, until)"}},shapes:[{type:"line",x0:when,x1:when,y0:0,y1:1,yref:"paper",line:{color:palette.verification,width:3}}],showlegend:false});
    detail({reference_date:when,scope,raw_similarity_ranking:raw,post_filter_ranking:raw.filter(p=>r.eligible.includes(p.source_id)),...r,
      fifteen_day_claim:r.days===null?"withhold: applicability unresolved":r.days===15?"consistent with selected policy":"contradicted by selected five-day policy",
      policy:"Date/scope eligibility; highest authority, then revision; conflicting tied winners => abstain. This is metadata selection, not NLI."});
    return {reference_date:when,scope,...r};
  }
  async function pipeline() {
    const scenario=num("scenario"),stage=num("stage"),s=d.pipeline[scenario],pos=Array.from({length:12},(_,i)=>[Math.floor(i/4)%2?3-i%4:i%4,2-Math.floor(i/4)]);
    const traces=[{type:"scatter",mode:"lines",x:pos.map(p=>p[0]),y:pos.map(p=>p[1]),line:{color:"#bcc6d2"},hoverinfo:"skip",showlegend:false},
      {type:"scatter",mode:"markers+text",x:pos.map(p=>p[0]),y:pos.map(p=>p[1]),text:s.stages.map((name,i)=>(i+1)+". "+name.replaceAll(" ","<br>")),textposition:"middle center",textfont:{color:"white",size:11},hovertext:s.stages,hoverinfo:"text",
        marker:{size:110,symbol:"square",color:pos.map((_,i)=>s.failures.includes(i)&&i<=stage?palette.contradiction:i===stage?palette.verification:i<stage?palette.evidence:palette.inactive)},showlegend:false}];
    await plot("chart",traces,{height:650,title:s.name+" · "+(stage+1)+"/12 · "+s.stages[stage],xaxis:{range:[-.7,3.7],visible:false},yaxis:{range:[-.6,2.6],visible:false}});
    detail({origin:s.origin,explanation:s.note,current_stage:s.stages[stage],decision:stage>=10?s.decision:"pending",final_answer:stage===11?s.final_claims:"Advance to stage 12",provenance:stage===11?s.references:[]});
    return {scenario,stage,decision:stage>=10?s.decision:"pending",final_claim_count:stage===11?s.final_claims.length:null};
  }
  async function removal() {
    const level=num("level"),policy=num("policy"),s=d.removal[level*3+policy];
    const colors=d.baseline_sources.map(src=>s.source_ids.includes(src.source_id)?palette.evidence:palette.inactive);
    await plot("chart",[{type:"bar",x:d.baseline_sources.map(s=>s.source_id),y:d.baseline_sources.map(()=>1),marker:{color:colors},text:d.baseline_sources.map(src=>s.initial_context.includes(src.source_id)?"initial context":s.source_ids.includes(src.source_id)?"ORACLE recovery":"unavailable"),textposition:"inside"}],
      {title:s.name+" · initial retrieval recall "+pct(s.retrieval_recall),yaxis:{visible:false,range:[0,1.1]}});
    const vals=[s.report.metrics.faithfulness,s.report.metrics.citation_completeness,s.report.metrics.citation_validity,s.corpus_citation_validity,s.answer_coverage,s.retrieval_recall,s.final_retrieval_recall];
    await plot("aux",[{type:"bar",x:["Faithfulness","Citation completeness","Context ID validity","Authoritative KB ID validity","Answer coverage","Initial evidence recall","Final evidence recall"],y:vals,text:vals.map(pct),textposition:"outside",marker:{color:palette.verification}}],
      {title:"Returned claim denominator="+s.report.counts.claims+" · unsupported count="+s.unsupported_claims,yaxis:{range:[0,1.2]}});
    detail({...s,authoritative_kb:d.baseline_sources,policy_limit:"Recovery uses authoritative oracle access. Support is annotated, not semantically predicted."});
    return {level,policy,...s.report.metrics,answer_coverage:s.answer_coverage,unsupported_claims:s.unsupported_claims};
  }
  async function risk() {
    const name=value("riskScenario"),weights=d.risk.weights.map((_,i)=>num("weight"+i)),support=d.risk.support[name],ordinary=support.filter(Boolean).length/support.length;
    const score=weighted(support,weights),critical=[2,4].filter(i=>!support[i]);
    await plot("chart",[{type:"bar",x:d.risk.categories,y:weights,name:"Assigned weight",marker:{color:palette.inactive}},
      {type:"bar",x:d.risk.categories,y:weights.map((w,i)=>support[i]?w:0),name:"Supported weight",marker:{color:palette.entailment}}],
      {title:name+" · hypothetical business weights",barmode:"group",yaxis:{title:{text:"Illustrative weight"}}});
    await plot("aux",[{type:"bar",x:["Unweighted faithfulness","Risk-weighted faithfulness"],y:[ordinary,score],text:[pct(ordinary),pct(score)],textposition:"outside",marker:{color:[palette.evidence,palette.verification]}}],
      {title:"Critical failures="+critical.length+" · hard gate: "+(critical.length?"FAIL / WITHHOLD":"pass"),yaxis:{range:[0,1.25]}});
    detail({scenario:name,support,weights,ordinary_faithfulness:ordinary,weighted_faithfulness:score,supported_weight:weights.reduce((sum,w,i)=>sum+(support[i]?w:0),0),total_weight:weights.reduce((a,b)=>a+b,0),
      critical_failures:critical.map(i=>d.risk.categories[i]),hard_gate:critical.length?"fail: withhold or review":"pass",warning:"Weights are configurable hypothetical business choices, not universal risk estimates. Zero total weight yields N/A."});
    return {scenario:name,ordinary_faithfulness:ordinary,weighted_faithfulness:score,critical_failures:critical.length,weights};
  }
  async function render() {
    root.labReady=false;
    document.getElementById("status").textContent="Calculating…";
    hide("aux");hide("extra");
    const methods={"semantic-space":semantic,similarity,attribution,metrics,threshold,temporal:temporalView,pipeline,"evidence-removal":removal,"risk-weighted":risk};
    try {
      api.state=await methods[kind]();
      document.getElementById("status").textContent="Ready · "+kind+" · values calculated from the displayed inputs";
      root.labReady=true;
    } catch(error) {
      document.getElementById("status").textContent="Input or rendering error: "+error.message;
      throw error;
    }
  }
  let pending=Promise.resolve();
  function schedule(){pending=pending.then(render).catch(error=>console.error(error));return pending;}
  api.render=render;
  document.querySelectorAll("input,select").forEach(el=>el.addEventListener("input",schedule));
  schedule();
})(typeof window !== "undefined" ? window : globalThis);
