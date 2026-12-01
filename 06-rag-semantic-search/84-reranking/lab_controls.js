/* Offline controls. Python numerical oracles are checked against these browser states. */
const $ = id => document.getElementById(id);
const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
const stableOrder = a => a.map((v,i)=>i).sort((i,j)=>a[j]-a[i] || i-j);
const scale = a => {const lo=Math.min(...a),hi=Math.max(...a);return a.map(v=>hi===lo?0:(v-lo)/(hi-lo));};
const colors=['#8794a8','#d59e36','#3479b7','#20a18c'];
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const layout = title => ({title:{text:title,font:{size:19}},paper_bgcolor:'#ffffff',plot_bgcolor:'#f4f7fb',font:{family:'Arial',color:'#172b45'},margin:{t:70,l:75,r:35,b:70},height:530,uirevision:'camera'});
function plot(traces,title,extra={}) {return Plotly.react('plot',traces,{...layout(title),...extra},{responsive:true,displaylogo:false});}
function mmr(rel,ids,k,w) {
  const chosen=[stableOrder(rel)[0]], trace=[];
  while(chosen.length<k) {
    const red=ids.map(i=>Math.max(...chosen.map(j=>dot(DATA.vectors[i],DATA.vectors[ids[j]]))));
    const obj=rel.map((r,i)=>w*r-(1-w)*red[i]);
    const next=stableOrder(obj).find(i=>!chosen.includes(i));
    trace.push({chosen:[...chosen],redundancy:red,objective:obj,next});chosen.push(next);
  }
  return {selected:chosen.map(i=>ids[i]),trace};
}
function select(q,depth,k,w,method) {
 const ids=stableOrder(DATA.retrieval[q]).slice(0,depth);
 const neural=method.includes('cross_encoder');
 const raw=ids.map(i=>(neural?DATA.scores[q]:DATA.retrieval[q])[i]);
 if(method.includes('mmr'))return {candidates:ids,...mmr(scale(raw),ids,k,w)};
 return {candidates:ids,selected:stableOrder(raw).slice(0,k).map(i=>ids[i]),trace:[]};
}
function measure(q,selected,k) {
 const grades=DATA.grades[q],relevant=grades.filter(g=>g>0).length;
 const ideal=[...grades].sort((a,b)=>b-a).slice(0,k);
 const dcg=selected.slice(0,k).reduce((s,i,r)=>s+(2**grades[i]-1)/Math.log2(r+2),0);
 const idcg=ideal.reduce((s,g,r)=>s+(2**g-1)/Math.log2(r+2),0);
 const first=selected.slice(0,k).findIndex(i=>grades[i]>0);
 const pair=[];selected.forEach((a,i)=>selected.slice(i+1).forEach(b=>pair.push(dot(DATA.vectors[a],DATA.vectors[b]))));
 return {precision:selected.filter(i=>grades[i]>0).length/k,recall:selected.filter(i=>grades[i]>0).length/relevant,rr:first<0?0:1/(first+1),dcg,ndcg:dcg/idcg,redundancy:pair.length?pair.reduce((a,b)=>a+b,0)/pair.length:0};
}
function compress(q,selected,budget,preserve) {
 const spans=DATA.sentences[q], allowed=spans.map((s,i)=>i).filter(i=>selected.includes(spans[i].doc_index));
 const kept=new Set();let remaining=budget;
 allowed.sort((i,j)=>spans[j].score-spans[i].score || i-j).forEach(i=>{
  const group=preserve?allowed.filter(j=>spans[j].doc_index===spans[i].doc_index&&Math.abs(spans[j].sentence_index-spans[i].sentence_index)<=1):[i];
  const added=group.filter(j=>!kept.has(j)),cost=added.reduce((s,j)=>s+spans[j].cost,0);
  if(added.length&&cost<=remaining){added.forEach(j=>kept.add(j));remaining-=cost;}
 });
 const ordered=[...kept].sort((i,j)=>selected.indexOf(spans[i].doc_index)-selected.indexOf(spans[j].doc_index)||spans[i].start-spans[j].start);
 const needed=spans.filter(s=>s.essential).length;
 return {spans:ordered.map(i=>spans[i]),size:budget-remaining,coverage:ordered.filter(i=>spans[i].essential).length/needed};
}
function whole(q,selected,budget){let remaining=budget,kept=[];selected.forEach(di=>{const s=DATA.sentences[q].filter(x=>x.doc_index===di),cost=s.reduce((a,x)=>a+x.cost,0);if(cost<=remaining){kept.push(...s);remaining-=cost;}});return {spans:kept,size:budget-remaining,coverage:kept.filter(s=>s.essential).length/DATA.sentences[q].filter(s=>s.essential).length};}
function option(id,values){$(id).innerHTML=values.map(([v,t])=>`<option value="${esc(v)}">${esc(t)}</option>`).join('');}
option('query',DATA.queries.map((q,i)=>[i,q.id]));
option('doc',DATA.attentions.length?[...new Set(DATA.attentions.map(a=>a.doc_index))].map(i=>[i,DATA.documents[i].id]):[[0,DATA.documents[0].id]]);
option('method',[['retrieval','Retrieval only'],['cross_encoder','Retrieval + reranker'],['mmr','Retrieval + MMR'],['cross_encoder_mmr','Reranker + MMR'],['cross_encoder_mmr_compression','Reranker + MMR + compression']]);
$('section').value=String(START_SECTION);$('depth').value=String(CONFIG.candidates);$('k').value=String(CONFIG.top_k);$('lambda').value=String(CONFIG.lambda_mult);$('budget').value=String(CONFIG.budget);
$('method').value='cross_encoder_mmr';
function render(){
 const q=Number($('query').value),depth=Number($('depth').value),k=Math.min(Number($('k').value),depth),w=Number($('lambda').value),budget=Number($('budget').value),section=Number($('section').value);
 let method=$('method').value;
 if((section===5||section===6)&&!method.includes('mmr')){method=method.includes('cross_encoder')?'cross_encoder_mmr':'mmr';$('method').value=method;}
 $('k').max=String(depth);$('k').value=String(k);$('step').max=String(section===5?k:6);
 ['depth','k','lambda','budget','step','layer','head'].forEach(id=>$(id+'Value').textContent=$(id).value);
 const state=select(q,depth,k,w,method),m=measure(q,state.selected,k),context=compress(q,state.selected,budget,$('preserve').checked);
 window.labState={q,depth,k,lambda:w,method,...state,metrics:m,context};
 $('queryText').textContent=DATA.queries[q].text;
 $('summary').textContent=`${DATA.mode.toUpperCase()} | ${DATA.score_label} | P@${k} ${m.precision.toFixed(3)} · Recall ${m.recall.toFixed(3)} · RR ${m.rr.toFixed(3)} · nDCG ${m.ndcg.toFixed(3)} · redundancy ${m.redundancy.toFixed(3)} · compressed source coverage ${context.coverage.toFixed(3)}`;
 $('details').innerHTML='';$('context').innerHTML='';
 const ids=state.candidates, selected=state.selected;
 const gradeColors=ids.map(i=>colors[DATA.grades[q][i]]);
 const names=ids.map(i=>DATA.documents[i].id);
 const notes={1:DATA.geometry_label+'; geometry is distinct from usefulness. Scores are not probabilities.',2:'Schematic architecture, not measured attention. Independent document embeddings can be precomputed; joint states depend on the query.',3:'Attention weights are not necessarily faithful explanations of predictions. Cross-block weights are subsets of a full self-attention row and need not sum to one.',4:'Actual score sorting for this mode; grade colors do not determine model ranking.',5:'Maximum relevance seeds MMR for every lambda. Signed cosine is preserved; novelty can be irrelevant.',6:'The first-step lines are linear; full greedy paths can change non-monotonically. Qrels evaluate the selection; they are not passed to MMR.',7:'Final recall cannot exceed candidate recall; the oracle also obeys the fixed final k.',8:'All methods share queries, candidates and cutoff. IDCG uses the full corpus qrels. MRR is the mean of per-query RR.',9:'Fictional rules. Compare naive extraction with adjacent-sentence atomic groups. Neither strategy guarantees complete evidence.',10:'Current applicability, negation and entity matching are not guaranteed by a high model score.',11:'Measured warm local timings, not production SLAs. Synthetic reranking timing is array lookup, not neural inference.',12:'Fixed context budget. Whole documents and sentence extraction admit different evidence. No LLM generation or faithfulness claim.'};
 $('note').textContent=notes[section];
 if(section===5)$('note').textContent+=' '+DATA.geometry_label+'. Cosine redundancy uses the original vectors.';
 if(section===1){
  const points=DATA.projection.slice(0,DATA.documents.length),qp=DATA.projection[DATA.documents.length+q];
  if($('space').value==='scores')plot([{x:ids.map(i=>DATA.retrieval[q][i]),y:ids.map(i=>DATA.scores[q][i]),text:names,mode:'markers+text',textposition:'top center',marker:{color:gradeColors,size:12},name:'grade-colored documents'}],'Similarity versus relevance score',{xaxis:{title:{text:DATA.dense?'dense cosine':'TF-IDF cosine'}},yaxis:{title:{text:DATA.score_label}}});
  else plot([{type:'scatter3d',x:points.map(v=>v[0]),y:points.map(v=>v[1]),z:points.map(v=>v[2]),text:DATA.documents.map(d=>d.id),mode:'markers',marker:{color:DATA.grades[q].map(g=>colors[g]),size:5},name:'documents'}, {type:'scatter3d',x:[0,qp[0]],y:[0,qp[1]],z:[0,qp[2]],mode:'lines+markers',line:{width:8,color:'#b14b78'},name:'query'}],'Embedding geometry',{scene:{xaxis:{title:'x'},yaxis:{title:'y'},zaxis:{title:'z'}}});
 } else if(section===2){
  const stage=Number($('step').value)%6;
  plot([{x:[0,1,2,3,4],y:[1,1,1,1,1],text:['Query / document','Independent encoder','Precomputed doc vector','Cosine similarity','Retrieval score'],mode:'lines+markers+text',textposition:'top center',name:'bi-encoder',marker:{size:18,color:'#3479b7'}},{x:[0,1,2,3,4],y:[0,0,0,0,0],text:['Query / document','[CLS] q [SEP] d [SEP]','Joint Transformer','Cross-text interactions','Relevance logit'],mode:'lines+markers+text',textposition:'bottom center',name:'cross-encoder',marker:{size:18,color:'#20a18c'}}],`Architectural sequence · stage ${stage+1}`,{xaxis:{visible:false,range:[-.4,4.4]},yaxis:{visible:false,range:[-.6,1.6]},shapes:[{type:'rect',x0:Math.max(0,stage-1)-.2,x1:Math.max(0,stage-1)+.2,y0:-.35,y1:1.35,line:{color:'#d59e36',width:4}}]});
 } else if(section===3){
  const a=DATA.attentions.find(a=>a.query_index===q&&a.doc_index===Number($('doc').value));
  if(!a){$('note').textContent+=' Attention data is available only in the attention artifact or central index.';plot([],'Attention data not included in this artifact');}
  else {const layers=a.q_to_d.length,heads=a.q_to_d[0].length;$('layer').max=String(layers-1);$('head').max=String(heads-1);const l=Math.min(Number($('layer').value),layers-1),h=Math.min(Number($('head').value),heads-1);$('layer').value=l;$('head').value=h;$('layerValue').textContent=l;$('headValue').textContent=h;
   const reverse=$('direction').value==='reverse',z=(reverse?a.d_to_q:a.q_to_d)[l][h];window.labState.attention={layer:l,head:h,kind:a.kind,doc:a.doc_index,direction:reverse?'d_to_q':'q_to_d'};
   plot([{type:'heatmap',z,x:reverse?a.query_tokens:a.document_tokens,y:reverse?a.document_tokens:a.query_tokens,colorscale:'Viridis',zmin:0,colorbar:{title:{text:'attention'}}}],`${a.kind} · layer ${l+1}, head ${h+1}`,{height:660,margin:{t:85,l:150,r:80,b:165},xaxis:{tickangle:-55},yaxis:{autorange:'reversed'}});$('note').textContent+=` ${a.kind}${a.extraction_error?' | Extraction failed: '+a.extraction_error:''}`;
  }
 } else if(section===4){
  const initial=ids,final=[...ids].sort((a,b)=>DATA.scores[q][b]-DATA.scores[q][a]||ids.indexOf(a)-ids.indexOf(b));
  plot(initial.map((i,r)=>({x:[0,1],y:[r+1,final.indexOf(i)+1],text:[DATA.documents[i].id,DATA.documents[i].id],mode:'lines+markers+text',textposition:'middle right',line:{color:colors[DATA.grades[q][i]]},name:DATA.documents[i].id,hovertemplate:`${esc(DATA.documents[i].id)}<br>initial rank ${r+1}<br>new rank ${final.indexOf(i)+1}<br>delta ${r-final.indexOf(i)}<extra></extra>`})),'Rank transitions from computed scores',{xaxis:{tickvals:[0,1],ticktext:['Initial retrieval','Reranker']},yaxis:{title:{text:'Rank'},autorange:'reversed'}});
 } else if(section===5){
  const rel=scale(ids.map(i=>(method.includes('cross_encoder')?DATA.scores[q]:DATA.retrieval[q])[i])),trace=mmr(rel,ids,k,w);const step=Math.min(Number($('step').value),k),active=trace.selected.slice(0,step),points=DATA.projection;
  plot([{type:'scatter3d',x:ids.map(i=>points[i][0]),y:ids.map(i=>points[i][1]),z:ids.map(i=>points[i][2]),text:names,mode:'markers+text',textposition:'top center',marker:{color:ids.map(i=>colors[DATA.grades[q][i]]),size:ids.map(i=>active.includes(i)?11:5),symbol:ids.map(i=>active.includes(i)?'diamond':'circle')},name:'candidate documents'},{type:'scatter3d',x:[0,points[DATA.documents.length+q][0]],y:[0,points[DATA.documents.length+q][1]],z:[0,points[DATA.documents.length+q][2]],mode:'lines+markers',line:{color:'#b14b78',width:7},name:'query'}],`Greedy MMR · λ=${w} · ${step}/${k} picks`,{scene:{xaxis:{title:'x'},yaxis:{title:'y'},zaxis:{title:'z'}}});
  const selectedLocal=trace.selected.slice(0,Math.min(step,k)).map(i=>ids.indexOf(i));
  const red=ids.map(i=>selectedLocal.length?Math.max(...selectedLocal.map(j=>dot(DATA.vectors[i],DATA.vectors[ids[j]]))):0);
  $('details').innerHTML='<table><tr><th>ID</th><th>Relevance [0,1]</th><th>Max redundancy</th><th>MMR score</th><th>Status</th></tr>'+ids.map((i,j)=>`<tr><td>${esc(DATA.documents[i].id)}</td><td>${rel[j].toFixed(3)}</td><td>${red[j].toFixed(3)}</td><td>${(w*rel[j]-(1-w)*red[j]).toFixed(3)}</td><td>${active.includes(i)?'selected':trace.selected[step]===i?'NEXT':'remaining'}</td></tr>`).join('')+'</table>';
  window.labState.mmrSelected=trace.selected;
 } else if(section===6){
  const x=Array.from({length:101},(_,i)=>i/100),rel=scale(ids.map(i=>(method.includes('cross_encoder')?DATA.scores[q]:DATA.retrieval[q])[i])),first=stableOrder(rel)[0];
  if(CONFIG.variant.includes('surface')){const redundancy=Array.from({length:41},(_,i)=>-1+i/20);plot([{type:'surface',x,y:redundancy,z:redundancy.map(r=>x.map(w=>w*.75-(1-w)*r)),colorscale:'Viridis'}],'Analytical MMR surface · fixed relevance = 0.75',{scene:{xaxis:{title:'Lambda'},yaxis:{title:'Signed cosine redundancy'},zaxis:{title:'MMR objective'}}});}
  else if($('space').value==='scores'||CONFIG.variant.includes('score_vs')){
   const remaining=ids.map((_,j)=>j).filter(j=>j!==first),red=ids.map(i=>dot(DATA.vectors[i],DATA.vectors[ids[first]]));
   plot(remaining.map(j=>({x,y:x.map(w=>w*rel[j]-(1-w)*red[j]),name:DATA.documents[ids[j]].id,mode:'lines'})),'MMR score after fixed first pick',{xaxis:{title:{text:'Lambda'}},yaxis:{title:{text:'MMR objective'}}});
   const winners=x.map(w=>remaining.reduce((best,j)=>w*rel[j]-(1-w)*red[j]>w*rel[best]-(1-w)*red[best]?j:best,remaining[0]));
   const regions=[];winners.forEach((j,i)=>{if(i===0||j!==winners[i-1])regions.push(`λ≈${x[i].toFixed(2)}: ${DATA.documents[ids[j]].id}`);});$('details').textContent='Winning candidate regions (grid resolution 0.01): '+regions.join(' → ');
  }
  else {const vals=x.map(w=>{const sel=mmr(rel,ids,k,w).selected;return {w,...measure(q,sel,k),mean:sel.reduce((s,i)=>s+DATA.grades[q][i]/3,0)/sel.length};});plot(['mean','redundancy','recall','ndcg'].map(key=>({x,y:vals.map(v=>v[key]),mode:'lines',name:key})),'Complete greedy MMR sweep (101 lambda values)',{xaxis:{title:{text:'Lambda'}},yaxis:{title:{text:'Metric (different definitions)'}}});}
 } else if(section===7){
  const rows=DATA.candidate_rows.filter(r=>r.query===DATA.queries[q].id&&r.k===CONFIG.top_k);
  plot(['candidate_recall','before','after','oracle'].map(key=>({x:rows.map(r=>r.depth),y:rows.map(r=>r[key]),mode:'lines+markers',name:key})),`Candidate ceiling · fixed final k=${CONFIG.top_k}`,{xaxis:{title:{text:'Candidate K'}},yaxis:{title:{text:'Recall'},range:[0,1.05]}});
  const missed=DATA.documents.filter((d,i)=>DATA.grades[q][i]>0&&!ids.includes(i)).map(d=>d.id);$('details').textContent=`Relevant IDs absent at current K=${depth}: ${missed.join(', ')||'none'}. Pure reranking cannot recover them.`;
 } else if(section===8){
  const methods=['retrieval','cross_encoder','mmr','cross_encoder_mmr'];
  const rows=methods.map(method=>{const r=select(q,depth,k,w,method);return {method,...measure(q,r.selected,k)};});
  plot(['precision','recall','rr','ndcg'].map(key=>({type:'bar',x:methods,y:rows.map(r=>r[key]),name:key})),'Compatible query-level metrics',{barmode:'group',yaxis:{title:{text:'Metric'},range:[0,1.05]}});
  const aggregate=methods.map(method=>{const rows=DATA.queries.map((_,qi)=>measure(qi,select(qi,depth,k,w,method).selected,k));return {method,MRR:rows.reduce((s,r)=>s+r.rr,0)/rows.length,nDCG:rows.reduce((s,r)=>s+r.ndcg,0)/rows.length};});$('details').innerHTML='<h3>All four fixture queries (same settings)</h3><pre>'+esc(JSON.stringify(aggregate,null,2))+'</pre>';
 } else if(section===9){
  const doc=Number($('doc').value),all=DATA.sentences[q].filter(s=>s.doc_index===doc),naive=compress(q,[doc],budget,false),preserved=compress(q,[doc],budget,true),keep=($('preserve').checked?preserved:naive).spans.map(s=>s.sentence_id);
  plot([{type:'bar',x:all.map(s=>s.sentence_id),y:all.map(s=>s.score),marker:{color:all.map(s=>keep.includes(s.sentence_id)?'#20a18c':s.essential?'#bd4358':'#a5afbc')}}],`${DATA.documents[doc].id} · sentence scores (${DATA.mode==='model'?'raw logits':'TF-IDF cosine'})`,{yaxis:{title:{text:'Sentence score'}},xaxis:{title:{text:'Stable sentence ID'}}});
  $('context').innerHTML=all.map(s=>`<p class="span ${keep.includes(s.sentence_id)?'kept':s.essential?'lost':'removed'}"><b>${esc(s.sentence_id)} [${s.start},${s.end})</b> · ${s.cost} units<br>${esc(s.text)}</p>`).join('');$('details').textContent=`Naive: size ${naive.size}, required-source coverage ${naive.coverage.toFixed(3)}. Neighbor groups: size ${preserved.size}, coverage ${preserved.coverage.toFixed(3)}. Unit: ${DATA.size_unit}. Red marks removed required evidence; green retained; gray other removed sentences.`;
 } else if(section===10){
  if($('space').value==='scores'||CONFIG.variant.includes('pairwise')){const x=Array.from({length:201},(_,i)=>-10+i/10),delta=20*w-10;plot([{x,y:x.map(d=>Math.max(0,-d)+Math.log1p(Math.exp(-Math.abs(d)))),mode:'lines',name:'logaddexp(0, -delta)'},{x:[delta],y:[Math.max(0,-delta)+Math.log1p(Math.exp(-Math.abs(delta)))],mode:'markers',marker:{size:14,color:'#bd4358'},name:'delta = 20 × slider − 10'}],'Pairwise logistic ranking loss',{xaxis:{title:{text:'Positive score − negative score'}},yaxis:{title:{text:'Loss'}}});}
  else plot([{type:'heatmap',z:DATA.scores.map(r=>r.slice(0,12)),x:DATA.documents.slice(0,12).map(d=>d.id),y:DATA.queries.map(q=>q.id),colorscale:'Viridis',colorbar:{title:{text:DATA.mode==='model'?'logit':'synthetic'}}}],`Query/document scores · ${DATA.score_label}`,{margin:{t:75,l:100,r:80,b:100}});
 } else if(section===11){
  const rows=DATA.benchmark_rows;
  if(CONFIG.variant.includes('compression_tradeoff')){const budgets=Array.from({length:25},(_,i)=>i*10);plot([false,true].map(preserve=>{const vals=budgets.map(b=>compress(q,selected,b,preserve));return {x:vals.map(c=>1-c.size/DATA.sentences[q].filter(s=>selected.includes(s.doc_index)).reduce((a,s)=>a+s.cost,0)),y:vals.map(c=>c.coverage),mode:'lines+markers',name:preserve?'neighbor groups':'naive extraction'};}),'Compression versus evidence preservation',{xaxis:{title:{text:'Compression ratio (1 − retained/original)'}},yaxis:{title:{text:'Required-source coverage'}}});}
  else {const keys=[...new Set(rows.map(r=>r.depth+':'+r.batch))],median=a=>{a.sort((a,b)=>a-b);return a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2;};const points=keys.map(key=>{const s=rows.filter(r=>r.depth+':'+r.batch===key);return {key,x:median(s.map(r=>r.total_ms)),y:median(s.map(r=>r.ndcg))};});const frontier=points.filter(p=>!points.some(o=>o.x<=p.x&&o.y>=p.y&&(o.x<p.x||o.y>p.y))).sort((a,b)=>a.x-b.x);
   plot([{x:points.map(p=>p.x),y:points.map(p=>p.y),mode:'markers',text:points.map(p=>p.key),name:'Median measured configuration',marker:{size:10}},{x:frontier.map(p=>p.x),y:frontier.map(p=>p.y),mode:'lines+markers',name:'Observed Pareto frontier',line:{color:'#20a18c'}}],'Measured local quality / latency',{xaxis:{title:{text:'Sum of separately measured stages, median ms'}},yaxis:{title:{text:'nDCG@'+CONFIG.top_k}}});
  }
  $('details').textContent=DATA.mode==='synthetic'?'Reranking is a score-array lookup in this mode. No neural throughput was measured.':'Warm-up excluded; model loading separate; device '+CONFIG.device+'. Measurements include pair tokenization and scoring; no production SLA.';
 } else {
  const methods=['retrieval','cross_encoder','mmr','cross_encoder_mmr','cross_encoder_mmr_compression'];
  const rows=methods.map(method=>{const sel=select(q,depth,k,w,method).selected;const c=method.includes('compression')?compress(q,sel,budget,$('preserve').checked):whole(q,sel,budget);return {method,selected:sel,...measure(q,sel,k),context:c};});
  plot([{type:'bar',x:methods,y:rows.map(r=>r.ndcg),name:'nDCG before context admission'},{type:'bar',x:methods,y:rows.map(r=>r.context.coverage),name:'required-source coverage inside budget'}],`End-to-end evidence · budget ${budget} (${DATA.mode==='model'?'tokens per sentence':'words'})`,{barmode:'group',xaxis:{tickangle:-20},yaxis:{range:[0,1.05]}});
  const c=method.includes('compression')?context:whole(q,selected,budget);$('context').innerHTML=`<h3>Final context · ${c.size} units · source coverage ${c.coverage.toFixed(3)}</h3>`+c.spans.map(s=>`<p class="span kept"><b>${esc(s.sentence_id)} [${s.start},${s.end})</b><br>${esc(s.text)}</p>`).join('');window.labState.finalContext=c;
 }
 $('status').textContent='Ready';
}
document.querySelectorAll('select,input').forEach(el=>el.addEventListener('input',render));
let timer=null;$('play').addEventListener('click',()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play steps';}else{timer=setInterval(()=>{$('step').value=(Number($('step').value)+1)%(Number($('step').max)+1);render();},900);$('play').textContent='Pause';}});
render();
