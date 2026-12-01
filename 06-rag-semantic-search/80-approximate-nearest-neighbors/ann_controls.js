/* Local calculations for the two continuously configurable explorers. */
const colors={query:'#D62728',gray:'#A8AFB8',blue:'#0072B2',green:'#009E73',orange:'#E69F00',purple:'#8A5AA5'};
const controls=document.getElementById('controls'), status=document.getElementById('status');
const inputs={};
function input(name,value,type='number',options=null){
  const label=document.createElement('label');label.textContent=name;
  const element=document.createElement(options?'select':'input');
  element.setAttribute('aria-label',name);
  if(options){for(const [value,text] of options){const o=document.createElement('option');o.value=value;o.textContent=text;element.appendChild(o);}}
  else{element.type=type;if(type==='number')element.step='any';}
  if(type==='checkbox')element.checked=value;else element.value=String(value);
  label.appendChild(element);controls.appendChild(label);inputs[name]=element;
  return element;
}
const norm=v=>Math.sqrt(v.reduce((s,x)=>s+x*x,0));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const number=name=>{const v=Number(inputs[name].value);if(inputs[name].value===''||!Number.isFinite(v))throw Error(name+' must be finite');return v;};
const positive=name=>{const v=number(name);if(!Number.isSafeInteger(v)||v<=0)throw Error(name+' must be a positive safe integer');return v;};
function scatter(vectors,name,color,size,ids,text){return {type:'scatter3d',mode:'markers',name,
  x:vectors.map(v=>v[0]),y:vectors.map(v=>v[1]),z:vectors.map(v=>v[2]),marker:{color,size},
  text:text||ids.map(i=>'ID '+i),hovertemplate:'%{text}<br>(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra>%{fullData.name}</extra>'};}
if(MODE==='geometry'){
  ['x','y','z'].forEach((a,i)=>input('Query '+a,DATA.query[i]));input('Top k',5);
  input('Metric','l2','text',[['l2','Euclidean distance'],['cosine','Cosine similarity'],['inner','Inner product']]);
  input('Normalize vectors and query',false,'checkbox');
}else{
  input('Indexed vectors',1000000);input('Dimensions',768);input('Bytes per coordinate','4','text',[['4','float32 (4 bytes)'],['2','float16 (2 bytes)']]);
  input('HNSW M',16);input('PQ code bytes',64);input('Replicas',1);input('Retain original vectors',false,'checkbox');
}
let generation=0;
async function render(){
  const current=++generation;document.body.dataset.ready='false';
  try{
    let traces,layout={template:'plotly_white',height:680,margin:{t:70,b:110,l:90,r:30},font:{family:'Arial',size:13},uirevision:'camera'};
    if(MODE==='geometry'){
      let q=['x','y','z'].map(a=>number('Query '+a)), x=DATA.vectors.map(v=>v.slice());
      const k=positive('Top k'), metric=inputs['Metric'].value, normalize=inputs['Normalize vectors and query'].checked;
      if(k>x.length)throw Error('Top k exceeds corpus size');
      if(norm(q)===0)throw Error('Zero query has no cosine direction; enter a nonzero vector');
      if(normalize){q=q.map(a=>a/norm(q));x=x.map(v=>v.map(a=>a/norm(v)));}
      const rows=x.map((v,i)=>({id:i,l2:norm(v.map((a,j)=>a-q[j])),cosine:dot(v,q)/(norm(v)*norm(q)),inner:dot(v,q),magnitude:norm(v)}));
      const ranked=rows.slice().sort((a,b)=>(metric==='l2'?a.l2-b.l2:b[metric]-a[metric])||a.id-b.id);
      const ids=ranked.slice(0,k).map(r=>r.id), text=rows.map(r=>`ID ${r.id}<br>L2 ${r.l2.toFixed(4)}<br>cos ${r.cosine.toFixed(4)}<br>inner ${r.inner.toFixed(4)}<br>norm ${r.magnitude.toFixed(4)}`);
      traces=[scatter(x,'Indexed vectors',colors.gray,4,rows.map(r=>r.id),text),
              scatter(ids.map(i=>x[i]),'Exact top-k',colors.green,8,ids,ids.map(i=>text[i])),
              scatter([q],'Query',colors.query,10,['query'])];
      for(const i of ids)traces.push({type:'scatter3d',mode:'lines',showlegend:false,line:{color:colors.blue,width:2},x:[q[0],x[i][0]],y:[q[1],x[i][1]],z:[q[2],x[i][2]]});
      layout.scene={xaxis:{title:{text:'Vector x'}},yaxis:{title:{text:'Vector y'}},zaxis:{title:{text:'Vector z'}},aspectmode:'data'};
      layout.title={text:'Exact metric ranking in genuine 3D vector coordinates'};
      window.labState={ids,metric,normalize,query:q,rows:ranked.slice(0,k)};
      status.textContent=`Metric: ${metric}; normalized: ${normalize}; query norm: ${norm(q).toFixed(4)}\nTop-${k} IDs: ${ids.join(', ')}\n`+ranked.slice(0,k).map(r=>`ID ${r.id}: L2=${r.l2.toFixed(4)}, cos=${r.cosine.toFixed(4)}, inner=${r.inner.toFixed(4)}, norm=${r.magnitude.toFixed(4)}`).join('\n')+'\nSynthetic vectors; rankings are not relevance judgments.';
    }else{
      const n=positive('Indexed vectors'), d=positive('Dimensions'), bytes=positive('Bytes per coordinate'), M=positive('HNSW M'), code=positive('PQ code bytes'), replicas=positive('Replicas'), retain=inputs['Retain original vectors'].checked;
      if(M<2)throw Error('HNSW M must be at least two');
      const graph=n*4*(2*M+M/(M-1))*replicas;
      const values={raw_float32:n*d*4*replicas,raw_float16:n*d*2*replicas,pq_codes:n*code*replicas,
                    illustrative_graph:graph,hnsw_selected_raw:n*d*bytes*replicas+graph,
                    pq_optional_originals:n*(code+(retain?d*bytes:0))*replicas};
      if(Object.values(values).some(v=>!Number.isSafeInteger(Math.floor(v))))throw Error('Storage estimate exceeds safe numeric range');
      traces=[{type:'bar',x:Object.keys(values).map(s=>s.replaceAll('_',' ')),y:Object.values(values).map(v=>v/1e9),marker:{color:[colors.gray,colors.blue,colors.green,colors.purple,colors.orange,colors.green]},text:Object.values(values).map(v=>(v/1e9).toFixed(3)+' GB'),textposition:'auto'}];
      layout.yaxis={title:{text:'Theoretical decimal GB'}};layout.title={text:'Storage model; not measured process memory'};
      window.labState={n,d,bytes,M,code,replicas,retain,values};
      status.textContent=`N=${n.toLocaleString()}, d=${d}, replicas=${replicas}; original retention=${retain}\nGraph estimate: 4-byte IDs × [2M base capacity + M/(M−1) expected upper capacity] × N.\nExcludes offsets, allocator overhead, centroids, PQ codebooks, document IDs, metadata and replicas beyond the selected multiplier.\nThese assumptions are illustrative and implementation-dependent. float16 storage does not imply this FAISS index uses float16 search.`;
    }
    await Plotly.react('plot',traces,layout,{displaylogo:false,responsive:true});
  }catch(error){window.labState={error:String(error.message||error)};status.textContent=window.labState.error;}
  if(current===generation)document.body.dataset.ready='true';
}
Object.values(inputs).forEach(el=>el.addEventListener('change',render));
render();
