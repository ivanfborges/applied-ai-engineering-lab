/* Offline companion to lab_core.py. Browser parity is checked against Python. */
const byId = id => document.getElementById(id);
const COLORS = {dense:'#2563eb',sparse:'#e58b20',hybrid:'#8252b8',eligible:'#22845a',query:'#d23f40'};
const docs = DATA.documents, ids = docs.map(d=>d.document_id), vocabulary = DATA.vocabulary;
const label = d => `${d.document_id} · ${d.topic} · ${d.variant}`;
const rank = (values,pool,depth,positive=false) => pool.filter(i=>!positive||values[i]>0).sort((a,b)=>values[b]-values[a]||ids[a].localeCompare(ids[b])).slice(0,depth);
const token = text => [...text.toLowerCase().matchAll(/\w+/g)].map(m=>m[0]);
const lengths = DATA.counts.map(row=>row.reduce((a,b)=>a+b,0));
const avgLength = lengths.reduce((a,b)=>a+b,0)/docs.length;
const df = vocabulary.map((_,j)=>DATA.counts.reduce((n,row)=>n+(row[j]>0),0));
const idf = df.map(n=>Math.log1p((docs.length-n+.5)/(n+.5)));
const termsFor = q => [...new Set(token(q.text))].map(t=>vocabulary.indexOf(t)).filter(j=>j>=0);
const factor=(f,r,k1,b)=>f*(k1+1)/(f+k1*(1-b+b*r));
function bm25(q,k1,b){return DATA.counts.map((row,i)=>termsFor(q).reduce((s,j)=>s+idf[j]*factor(row[j],lengths[i]/avgLength,k1,b),0));}
function normalize(v,pool){const a=pool.map(i=>v[i]),lo=Math.min(...a),hi=Math.max(...a);return pool.length&&hi>lo?v.map(x=>(x-lo)/(hi-lo)):v.map(()=>0);}
function config(){return {q:+byId('query').value,k:+byId('topk').value,L:+byId('depth').value,k1:+byId('k1').value,b:+byId('b').value,alpha:+byId('alpha').value,c:+byId('c').value,strategy:byId('strategy').value,mode:byId('mode').value,p:+byId('probability').value};}
function eligible(q){
 const lo=Number(byId('year_min').value),hi=Number(byId('year_max').value);
 if(!Number.isInteger(lo)||!Number.isInteger(hi)||lo<2020||hi>2029||lo>hi)throw Error('Year range must satisfy 2020 ≤ minimum ≤ maximum ≤ 2029.');
 return docs.map((d,i)=>i).filter(i=>{
 const d=docs[i];
 return ['tenant_id','jurisdiction','status','document_type'].every(key=>{
  const v=q.constraints[key]||byId(key).value;return v==='all'||d[key]===v;
 })&&d.year>=+byId('year_min').value&&d.year<=+byId('year_max').value;
});}
function metrics(r,candidates,pool,q,k){
 const relevant=pool.filter(i=>(q.qrels[ids[i]]||0)>0),hits=r.filter(i=>relevant.includes(i)).length;
 const first=r.findIndex(i=>relevant.includes(i));
 const dcg=r.reduce((s,i,j)=>s+((2**(q.qrels[ids[i]]||0)-1)/Math.log2(j+2)),0);
 const ideal=pool.map(i=>2**(q.qrels[ids[i]]||0)-1).sort((a,b)=>b-a).slice(0,k).reduce((s,g,j)=>s+g/Math.log2(j+2),0);
 return {precision_at_k:hits/k,recall_at_k:relevant.length?hits/relevant.length:null,rr_at_k:relevant.length?(first<0?0:1/(first+1)):null,ndcg_at_k:ideal?dcg/ideal:null,hit_at_k:relevant.length?+(hits>0):null,candidate_coverage:relevant.length?candidates.filter(i=>relevant.includes(i)).length/relevant.length:null,returned:r.length,relevant_count:relevant.length};
}
function calculate(cfg=config()){
 const q=DATA.queries[cfg.q],pool=eligible(q),dense=DATA.dense[cfg.q],sparse=bm25(q,cfg.k1,cfg.b);
 const dn=normalize(dense,pool),sn=normalize(sparse,pool),weighted=dn.map((x,i)=>cfg.alpha*x+(1-cfg.alpha)*sn[i]);
 const search=cfg.mode==='post'?ids.map((_,i)=>i):[...pool];
 const dl=rank(dense,[...search],cfg.L),sl=rank(sparse,[...search],cfg.L,true),union=[...new Set([...dl,...sl])];
 const contributions=ids.map((_,i)=>[dl.indexOf(i),sl.indexOf(i)].map(r=>r<0?0:1/(cfg.c+r+1)));
 const rrf=contributions.map(row=>row[0]+row[1]);
 const ranked=cfg.strategy==='dense'?dl:cfg.strategy==='sparse'?sl:rank(cfg.strategy==='weighted'?weighted:rrf,[...union],union.length);
 const candidates=ranked.filter(i=>pool.includes(i)),returned=candidates.slice(0,cfg.k);
 return {cfg,q,pool,dense,sparse,dn,sn,weighted,dl,sl,union,contributions,rrf,ranked,candidates,returned,metrics:metrics(returned,candidates,pool,q,cfg.k)};
}
const layout=(title,x='',y='')=>({title:{text:title},paper_bgcolor:'#fff',plot_bgcolor:'#f7f9fc',font:{family:'Arial',size:13,color:'#223248'},margin:{l:80,r:35,t:65,b:65},xaxis:{title:{text:x}},yaxis:{title:{text:y}},uirevision:'day83',height:520});
const bar=(x,y,name,color)=>({type:'bar',x,y,name,orientation:'h',marker:{color}});
function geo(s,filtering=false){
 const top=new Set(s.returned),traces=[];
 for(const topic of [...new Set(docs.map(d=>d.topic))]){
  const group=docs.map((d,i)=>i).filter(i=>docs[i].topic===topic);
  // Eligible and ineligible points use separate traces so opacity is truthful.
  for(const yes of [true,false]){
   const indices=group.filter(i=>s.pool.includes(i)===yes);if(!indices.length)continue;
   traces.push({type:'scatter3d',mode:'markers',name:topic+(yes?'':' · ineligible'),
    x:indices.map(i=>DATA.projection[i][0]),y:indices.map(i=>DATA.projection[i][1]),z:indices.map(i=>DATA.projection[i][2]),
    text:indices.map(i=>`${label(docs[i])}<br>${docs[i].text}<br>tenant=${docs[i].tenant_id}, jurisdiction=${docs[i].jurisdiction}, type=${docs[i].document_type}, year=${docs[i].year}, status=${docs[i].status}<br>original cosine=${s.dense[i].toFixed(5)}; returned rank=${s.returned.indexOf(i)+1||'absent'}`),hovertemplate:'%{text}<extra></extra>',
    marker:{size:indices.map(i=>top.has(i)?9:4),symbol:yes?'circle':'x',opacity:yes?.85:.22,color:yes?undefined:'#888'}});
  }
 }
 const q=DATA.query_projection[s.cfg.q];
 traces.push({type:'scatter3d',mode:'markers+text',name:'Query · diamond (3D star unsupported)',x:[q[0]],y:[q[1]],z:[q[2]],text:['★ Query'],textposition:'top center',marker:{size:10,color:COLORS.query,symbol:'diamond'}});
 for(const i of s.returned)traces.push({type:'scatter3d',mode:'lines',showlegend:false,x:[q[0],DATA.projection[i][0]],y:[q[1],DATA.projection[i][1]],z:[q[2],DATA.projection[i][2]],line:{color:COLORS.dense,width:4},hoverinfo:'skip'});
 return [traces,{...layout(filtering?'Eligibility and semantic proximity':'Real MiniLM embeddings · fixed document-fit PCA'),scene:{xaxis:{title:{text:'PC1'}},yaxis:{title:{text:'PC2'}},zaxis:{title:{text:'PC3'}}},legend:{font:{size:10}}}];
}
function probability(L,p,k){let sum=0;for(let j=k;j<=L;j++){let comb=1;for(let a=1;a<=j;a++)comb*=((L-a+1)/a);sum+=comb*p**j*(1-p)**(L-j);}return sum;}
async function update(){
 document.body.dataset.ready='false';
 byId('error').textContent='';
 const s=calculate(),module=byId('module').value;let main,secondary;
 const all=ids.map((_,i)=>i),denseTop=rank(s.dense,[...s.pool],s.cfg.k),sparseTop=rank(s.sparse,[...s.pool],s.cfg.k,true);
 if(module==='dense'||module==='filtering') main=geo(module==='dense'?calculate({...s.cfg,strategy:'dense',mode:'pre'}):s,module==='filtering');
 if(module==='sparse'){
  const js=[...new Set([...termsFor(s.q),...['err','417','appeal','fine','sanction'].map(t=>vocabulary.indexOf(t))])].filter(j=>j>=0).slice(0,14);
  const rows=s.sl.slice(0,12);main=[[{type:'heatmap',x:js.map(j=>vocabulary[j]),y:rows.map(i=>ids[i]),z:rows.map(i=>js.map(j=>DATA.counts[i][j])),colorscale:'Oranges',hovertemplate:'%{y}, %{x}: TF=%{z}<extra></extra>'}],layout('Raw term frequencies · activated postings','Query and contrast terms','Candidate document')];
  byId('detail').textContent=`Basic: ${token('ERR-417').join(' | ')}. Identifier-preserving: ${('ERR-417'.toLowerCase().match(/\w+(?:-\w+)*/g)||[]).join(' | ')}. Posting candidates are the union of nonzero query-term columns.`;
 }
 if(module==='bm25'){
  const x=Array.from({length:40},(_,i)=>i),y=Array.from({length:30},(_,i)=>.15+i*.15);
  main=[[{type:'surface',x,y,z:y.map(r=>x.map(f=>factor(f,r,s.cfg.k1,s.cfg.b))),colorscale:'Oranges'}],{...layout(`BM25 TF factor · k1=${s.cfg.k1}, b=${s.cfg.b} · IDF excluded`),scene:{xaxis:{title:{text:'Term frequency'}},yaxis:{title:{text:'Length / mean length'}},zaxis:{title:{text:'TF factor'}}}}];
 }
 if(module==='comparison'){
  main=[[{type:'scatter',mode:'markers',x:s.sn,y:s.dn,text:docs.map((d,i)=>`${label(d)}<br>${d.text}<br>raw BM25=${s.sparse[i].toFixed(4)}; cosine=${s.dense[i].toFixed(4)}<br>grade=${s.q.qrels[ids[i]]||0}`),hovertemplate:'%{text}<extra></extra>',marker:{color:all.map(i=>(s.q.qrels[ids[i]]||0)>0?COLORS.eligible:'#97a3b1'),symbol:all.map(i=>s.pool.includes(i)?'circle':'x'),size:all.map(i=>s.returned.includes(i)?15:7)}}],layout('Dense versus lexical signals · normalization population: eligible documents','Min-max BM25 (not probability)','Min-max cosine (not probability)')];
  secondary=[[bar(denseTop.map(i=>s.dense[i]),denseTop.map(i=>'Dense '+ids[i]),'Dense',COLORS.dense),bar(sparseTop.map(i=>s.sparse[i]),sparseTop.map(i=>'BM25 '+ids[i]),'BM25',COLORS.sparse)],layout('Separate raw score scales · compare ranks, not magnitudes','Raw branch score','Ranked document')];
 }
 if(module==='hybrid'){
  const top=rank(s.weighted,[...s.pool],s.cfg.k);
  main=[[bar(top.map(i=>s.cfg.alpha*s.dn[i]),top.map(i=>ids[i]),'α × dense',COLORS.dense),bar(top.map(i=>(1-s.cfg.alpha)*s.sn[i]),top.map(i=>ids[i]),'(1−α) × sparse',COLORS.sparse)],{...layout(`Weighted score contributions · α=${s.cfg.alpha}`,'Normalized contribution','Document'),barmode:'stack'}];
  const grid=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1];secondary=[s.union.slice(0,12).map(i=>({type:'scatter',mode:'lines',name:ids[i],x:grid,y:grid.map(a=>a*s.dn[i]+(1-a)*s.sn[i])})),layout('Candidate score crossovers · crossing lines exchange score order','Alpha','Weighted normalized score')];
 }
 if(module==='rrf'){
  const top=rank(s.rrf,[...s.union],Math.min(12,s.union.length));
  main=[[bar(top.map(i=>s.contributions[i][0]),top.map(i=>ids[i]),'Dense rank contribution',COLORS.dense),bar(top.map(i=>s.contributions[i][1]),top.map(i=>ids[i]),'Sparse rank contribution',COLORS.sparse)],{...layout(`RRF · c=${s.cfg.c}, depth=${s.cfg.L} · absence contributes zero`,'Reciprocal-rank contribution','Deduplicated document'),barmode:'stack'}];
  secondary=[[1,10,30,60,100].map(c=>({type:'scatter',mode:'lines',name:'c='+c,x:Array.from({length:40},(_,i)=>i+1),y:Array.from({length:40},(_,i)=>1/(c+i+1))})),layout('Smoothing changes rank contrast','One-based rank','1 / (c + rank)')];
 }
 if(module==='starvation'){
  const x=[5,10,20,40,80],y=[.05,.1,.25,.5,.8];main=[[{type:'surface',x,y,z:y.map(p=>x.map(L=>probability(L,p,s.cfg.k))),colorscale:'Viridis',cmin:0,cmax:1}],{...layout(`P(Binomial(L,p) ≥ ${s.cfg.k}) · independent eligibility only`),scene:{xaxis:{title:{text:'Candidate budget L'}},yaxis:{title:{text:'Eligibility probability p'}},zaxis:{title:{text:'Success probability'}}}}];
  const rows=DATA.starvation.filter(r=>r.p===s.cfg.p);
  secondary=[[{type:'scatter',mode:'lines+markers',name:'Independent theory',x:rows.map(r=>r.budget),y:rows.map(r=>r.theory_success)},{type:'scatter',mode:'markers',name:'Independent Monte Carlo',x:rows.map(r=>r.budget),y:rows.map(r=>r.observed_success),error_y:{type:'data',array:rows.map(r=>1.96*r.mc_se)}},{type:'scatter',mode:'lines+markers',name:'Rank-correlated simulation',x:rows.map(r=>r.budget),y:rows.map(r=>r.correlated_success)}],layout(`Stored simulation at k=${DATA.defaults.top_k}, p=${s.cfg.p} · seeded; bars ±1.96 MC SE`,'Candidate budget L','P(return at least stored k)')];
 }
 if(module==='evaluation'){
  const strategies=[...new Set(DATA.evaluation.map(r=>r.strategy))],held=DATA.queries.filter(q=>q.split==='held-out');
  main=[[{type:'heatmap',x:strategies,y:held.map(q=>q.query_id),z:held.map(q=>strategies.map(t=>DATA.evaluation.find(r=>r.query_id===q.query_id&&r.strategy===t).recall_at_k)),zmin:0,zmax:1,colorscale:'Viridis',hoverongaps:false}],layout('Recorded held-out Recall@k · null no-positive query is blank','Measured strategy','Reserved query')];
  secondary=[strategies.map(t=>({type:'box',name:t,y:DATA.latency.filter(r=>r.strategy===t).map(r=>r.scored_pipeline_ms)})),layout('Warm scored-pipeline samples · encoding excluded · includes metrics','Strategy','Milliseconds')];
 }
 if(module==='pipeline'){
  const stages=['Query + trusted constraints','Dense / BM25','Deduplicate candidates','Fuse eligible IDs','Rerank · conceptual','Validate eligibility','Assemble context','LLM · conceptual'];
  main=[[{type:'scatter',mode:'lines+markers+text',x:stages.map((_,i)=>i),y:stages.map(()=>0),text:stages.map((v,i)=>v+'<br>'+([s.q.query_id,`${s.dl.length} / ${s.sl.length}`,s.union.length,s.candidates.length,'not executed',s.returned.length,s.returned.map(i=>ids[i]).join(', '),'not executed'][i])),textposition:stages.map((_,i)=>i%2?'bottom center':'top center'),marker:{size:22,color:stages.map((_,i)=>i===4||i===7?'#999':COLORS.hybrid)}}],{...layout('Retrieval changes candidate sets; reranking and generation remain conceptual'),xaxis:{visible:false},yaxis:{range:[-.4,.4],visible:false}}];
 }
 if(!secondary){const r=s.returned;secondary=[[bar(r.map(i=>s.dense[i]),r.map(i=>ids[i]),'Original cosine',COLORS.dense)],layout('Final eligible results · cosine shown for inspection','Original-space cosine','Returned ID')];}
 await Plotly.react('plot',main[0],main[1],{responsive:true,displaylogo:false});
 await Plotly.react('secondary',secondary[0],secondary[1],{responsive:true,displaylogo:false});
 const m=s.metrics;byId('metrics').textContent=`Eligible ${s.pool.length}/${docs.length} | Returned ${m.returned}/${s.cfg.k} | P@k ${m.precision_at_k.toFixed(3)} | R@k ${m.recall_at_k===null?'undefined':m.recall_at_k.toFixed(3)} | RR@k ${m.rr_at_k===null?'undefined':m.rr_at_k.toFixed(3)} | nDCG@k ${m.ndcg_at_k===null?'undefined':m.ndcg_at_k.toFixed(3)} | Candidate coverage ${m.candidate_coverage===null?'undefined':m.candidate_coverage.toFixed(3)}`;
 byId('ranking').replaceChildren();
 for(const [position,i] of s.returned.entries()){
  const tr=document.createElement('tr');for(const value of [position+1,label(docs[i]),docs[i].text,`${docs[i].tenant_id} / ${docs[i].jurisdiction} / ${docs[i].document_type} / ${docs[i].year} / ${docs[i].status}`,s.dense[i].toFixed(5),s.sparse[i].toFixed(5),s.dn[i].toFixed(5),s.sn[i].toFixed(5),s.q.qrels[ids[i]]||0]){const td=document.createElement('td');td.textContent=value;tr.appendChild(td);}byId('ranking').appendChild(tr);
 }
 byId('formula').textContent=`BM25 = Σ IDF × f(k1+1)/(f+k1(1−b+b·length/mean)); weighted = ${s.cfg.alpha}·dense_norm + ${1-s.cfg.alpha}·sparse_norm; RRF = Σ 1/(${s.cfg.c}+rank). Normalization uses all eligible documents. Policy overrides from the selected query remain mandatory.`;
 byId('explanation').textContent=EXPLANATIONS[module];
 for(const input of document.querySelectorAll('input[type=range]'))byId(input.id+'Value').textContent=input.value;
 window.labState={module,config:s.cfg,ids:s.returned.map(i=>ids[i]),candidate_ids:s.candidates.map(i=>ids[i]),eligible_ids:s.pool.map(i=>ids[i]),metrics:s.metrics,dense:s.dense,sparse:s.sparse,normalized_dense:s.dn,normalized_sparse:s.sn};
 document.body.dataset.ready='true';
}
const EXPLANATIONS={dense:'Retrieval uses original high-dimensional cosine; PCA is fitted on documents once. Projection can distort distances, neighborhoods and apparent clusters. The red query uses a diamond plus ★ text because Plotly 3D has no star marker.',sparse:'Occurrence and frequency determine posting lists. Tokenization can split identifiers. These lexical matches are candidates, not proof that a passage answers the question.',bm25:'The surface isolates term frequency and length ratio; IDF is excluded. Increasing k1 weakens saturation; b=0 removes length normalization.',comparison:'Compare both signals and the independent relevance labels. Crosses indicate ineligible documents. Values outside [0,1] can occur for ineligible points because normalization is fitted only on eligible documents.',hybrid:'Normalization is not calibration. Crossovers can change the ranking. Weighted retrieval scores only the union of depth-limited branch lists; the contribution chart shows the eligible full-score landscape.',rrf:'RRF combines one-based rank contributions, ignores score margins and deduplicates IDs. Candidate depth and c can change the order. Agreement can reinforce an irrelevant document.',filtering:'Pre-filter ranks eligible documents; post-filter first takes unrestricted branch lists then removes ineligible IDs after fusion. Final context always contains eligible IDs. This educational control is not authorization infrastructure.',starvation:'The surface is analytical. Points and error bars are actual seeded Monte Carlo observations; the correlated model reduces eligibility near the top of a fixed 100-rank population. Neither model evaluates ANN behavior.',evaluation:'Recorded metrics use development-selected fusion parameters and six reserved queries. Five have relevant eligible documents; the sixth has no positives and remains visible separately. RR is per-query; MRR averages answerable queries. Latency includes scoring, sorting, fusion and metric bookkeeping, with loading and embedding timed separately.',pipeline:'Candidate IDs and counts come from the current retrieval result. Optional reranking and LLM generation are conceptual; context assembly here is only the returned eligible document set.'};
for(const [i,q] of DATA.queries.entries())byId('query').add(new Option(`${q.query_id} · ${q.kind} · ${q.text}`,i));
for(const key of ['tenant_id','jurisdiction','status','document_type'])for(const v of ['all',...new Set(docs.map(d=>d[key]))])byId(key).add(new Option(v,v));
for(const key of ['tenant_id','jurisdiction','status','document_type'])byId(key).value=DATA.filters[key];
byId('topk').value=DATA.defaults.top_k;byId('depth').value=DATA.defaults.candidate_k;
let pending=Promise.resolve();function schedule(){pending=pending.then(update).catch(error=>{
 byId('error').textContent=String(error);byId('metrics').textContent='Invalid constraints. Correct the year range to retrieve again.';byId('ranking').replaceChildren();
 Plotly.purge('plot');Plotly.purge('secondary');window.labState={error:String(error),ids:[],candidate_ids:[],eligible_ids:[]};document.body.dataset.ready='error';
});}
document.querySelectorAll('select,input').forEach(input=>input.addEventListener('change',schedule));
byId('module').value=INITIAL_MODULE;schedule();
