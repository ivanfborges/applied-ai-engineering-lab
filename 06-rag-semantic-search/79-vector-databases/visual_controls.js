/* Offline calculations use the same metric, eligibility and missing-ID contracts as Python. */
const C={gray:'#94a3b8',blue:'#0072B2',orange:'#E69F00',green:'#009E73',purple:'#8856a7',red:'#D55E00'};
const $=id=>document.getElementById(id), sum=a=>a.reduce((s,v)=>s+v,0), dot=(a,b)=>sum(a.map((v,i)=>v*b[i]));
const norm=a=>Math.hypot(...a), unit=a=>{const n=norm(a);if(!n)throw Error('Zero vectors have no cosine direction.');return a.map(v=>v/n);};
const dist=(a,b)=>norm(a.map((v,i)=>v-b[i]));
const rank=(x,q,k,metric='euclidean',normalized=false)=>{
 if(normalized){x=x.map(unit);q=unit(q);}
 const values=x.map(v=>metric==='cosine'?dot(unit(v),unit(q)):metric==='dot'?dot(v,q):dist(v,q));
 const ids=x.map((_,i)=>i).sort((a,b)=>(metric==='euclidean'?values[a]-values[b]:values[b]-values[a])||a-b).slice(0,k);
 return {ids,values:ids.map(i=>values[i]),x,q};
};
function control(id,label,type,value,settings={}){
 const labelNode=document.createElement('label');labelNode.textContent=label;
 const input=document.createElement(type==='select'?'select':'input');input.id=id;
 if(type==='select')for(const [v,text] of settings.options){const option=document.createElement('option');option.value=v;option.textContent=text;input.append(option);}
 else input.type=type;
 for(const key of ['min','max','step'])if(settings[key]!==undefined)input[key]=settings[key];
 if(type==='checkbox')input.checked=value;else input.value=value;
 labelNode.append(input);$('controls').append(labelNode);input.addEventListener('input',update);input.addEventListener('change',update);
}
const number=(id,min,max)=>{const raw=$(id).value;const value=Number(raw);if(raw.trim()===''||!Number.isFinite(value)||value<min||value>max)throw Error(`${id} must be in [${min}, ${max}].`);return value;};
const integer=(id,min,max)=>{const value=number(id,min,max);if(!Number.isInteger(value))throw Error(`${id} must be an integer.`);return value;};
const escapeText=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function table(headers,rows){$('table').innerHTML='<table><thead><tr>'+headers.map(h=>'<th>'+escapeText(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+escapeText(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function scatter(x,ids,name,color,three=false,size=8){const t={type:three?'scatter3d':'scatter',mode:'markers',name,x:ids.map(i=>x[i][0]),y:ids.map(i=>x[i][1]),text:ids.map(i=>'ID '+i),marker:{color,size},hovertemplate:'%{text}<br>x=%{x:.3f}, y=%{y:.3f}<extra>%{fullData.name}</extra>'};if(three)t.z=ids.map(i=>x[i][2]);return t;}
function setup(){
 if(MODE==='space'){for(const [i,a] of ['x','y','z'].entries())control(a,'Query '+a,'number',DATA.centers[0][i],{min:-7,max:7,step:.2});control('k','Top k','number',5,{min:1,max:20});control('metric','Metric','select','euclidean',{options:[['euclidean','Euclidean'],['cosine','Cosine'],['dot','Inner product']]});control('unit','Normalize vectors and query','checkbox',false);}
 if(MODE==='metrics'){control('angle','Angle (degrees)','range',45,{min:0,max:180,step:1});control('magnitude','Magnitude B','number',2,{min:.05,max:4,step:.05});control('unit','Normalize B','checkbox',false);}
 if(MODE==='graph'){control('ef','Base search breadth ef','select','3',{options:[['3','Narrow: ef=3'],['12','Broad: ef=12']]});control('step','Recorded step','range',0,{min:0,max:DATA.runs['3'].frames.length-1,step:1});const b=document.createElement('button');b.textContent='Play trace';b.onclick=()=>{if(window.traceTimer){clearInterval(window.traceTimer);window.traceTimer=null;return;}window.traceTimer=setInterval(()=>{const input=$('step');input.value=(Number(input.value)+1)%(Number(input.max)+1);update();},450);};$('controls').append(b);}
 if(MODE==='ivf'){control('case','Dataset','select','clustered',{options:[['clustered','Clustered vectors'],['boundary','Adjacent-partition counterexample']]});control('nprobe','nprobe','number',1,{min:1,max:4});}
 if(MODE==='pq')control('config','PQ configuration','select','0',{options:DATA.configs.map((r,i)=>[String(i),`m=${r.m}, codewords=${r.codewords}`])});
 if(MODE==='benchmark'){control('distribution','Distribution','select','gaussian',{options:[['gaussian','Independent Gaussian'],['clustered','Clustered']]});control('n','Database vectors','select',String(DATA.sizes.at(-1)),{options:DATA.sizes.map(n=>[String(n),String(n)])});control('dimension','Dimensions','select',String(DATA.dimensions.at(-1)),{options:DATA.dimensions.map(d=>[String(d),String(d)])});}
 if(MODE==='dimension')control('dimension','Dimensions','select','32',{options:DATA.rows.map(r=>[String(r.dimension),String(r.dimension)])});
 if(MODE==='filter'){control('selectivity','Eligible fraction','select','0.1',{options:[['1','100%'],['0.1','10%'],['0.01','1%']]});control('budget','Global candidate budget','number',10,{min:1,max:DATA.vectors.length});}
 if(MODE==='hybrid'){control('query','Authored query','select','0',{options:DATA.queries.map((r,i)=>[String(i),r.query])});control('constant','RRF smoothing c','number',60,{min:.1,max:200,step:.1});}
 if(MODE==='storage'){for(const [id,label,v,min,max] of [['n','Vector count',1000000,1,1e9],['d','Dimensions',768,1,10000],['replicas','Replicas',1,1,10],['m','PQ subvectors',8,1,1024],['codewords','PQ codewords',256,2,65536],['graph','Graph bytes/vector (assumption)',0,0,10000],['metadata','Metadata bytes/vector (assumption)',0,0,10000]])control(id,label,'number',v,{min,max,step:1});control('precision','Representation','select','float32',{options:[['float32','Float32'],['float16','Float16'],['int8','Int8 payload only'],['pq','PQ packed codes + codebooks']]});}
}
let revision=0;
async function update(){
 const currentRevision=++revision;document.body.dataset.ready='false';let traces=[],layout={template:'plotly_white',height:620,margin:{t:55,r:30,b:60,l:65},legend:{orientation:'h'},uirevision:MODE,xaxis:{title:{text:'x'}},yaxis:{title:{text:'y'},scaleanchor:'x'}};let state={},message='';$('table').textContent='';
 try{
 if(MODE==='space'){
  const q=['x','y','z'].map(id=>number(id,-7,7)),k=integer('k',1,20),metric=$('metric').value,normalized=$('unit').checked;
  const r=rank(DATA.vectors,q,k,metric,normalized);state={...r,k,metric,normalized};
  for(let group=0;group<DATA.domains.length;group++)traces.push(scatter(r.x,DATA.labels.map((v,i)=>v===group?i:-1).filter(i=>i>=0),DATA.domains[group],['#0072B2','#8856a7','#009E73','#cc79a7','#a6761d'][group],true,4));
  traces.push(scatter(r.x,r.ids,'Retrieved',C.green,true,8),scatter([r.q],[0],'Query',C.orange,true,10));
  traces.push(scatter(normalized?DATA.centers.map(unit):DATA.centers,DATA.centers.map((_,i)=>i),'Generator centers',C.purple,true,7));
  for(const id of r.ids)traces.push({type:'scatter3d',x:[r.q[0],r.x[id][0]],y:[r.q[1],r.x[id][1]],z:[r.q[2],r.x[id][2]],mode:'lines',line:{color:C.green,width:3},showlegend:false,hoverinfo:'skip'});
  layout.scene={xaxis:{title:'x'},yaxis:{title:'y'},zaxis:{title:'z'},aspectmode:'cube'};
  message=`Synthetic named clusters; ${metric}; normalization=${normalized}; ${r.ids.length} returned.`;table(['Rank','ID','Named group','Value'],r.ids.map((id,i)=>[i+1,id,DATA.domains[DATA.labels[id]],r.values[i].toFixed(5)]));
 }
 if(MODE==='metrics'){
  const angle=number('angle',0,180),input=number('magnitude',.05,4),magnitude=$('unit').checked?1:input,t=angle*Math.PI/180;
  const b=[magnitude*Math.cos(t),magnitude*Math.sin(t)],cosine=Math.cos(t),inner=dot([1,0],b),distance=dist([1,0],b);
  state={angle,magnitude,cosine,inner,distance,unit:$('unit').checked};
  traces=[{x:[0,1],y:[0,0],mode:'lines+markers',name:'A=(1,0)',line:{color:C.blue,width:5}},{x:[0,b[0]],y:[0,b[1]],mode:'lines+markers',name:'B',line:{color:C.orange,width:5}},{x:[1,b[0]],y:[0,b[1]],mode:'lines',name:'Euclidean separation',line:{color:C.red,dash:'dot'}}];
  layout.xaxis.range=[-4.3,4.3];layout.yaxis.range=[-1,4.3];
  message=`angle=${angle}° | norm B=${magnitude.toFixed(3)}\ncosine=(A·B)/(|A||B|)=${cosine.toFixed(5)} | dot=A·B=${inner.toFixed(5)} | Euclidean=|A−B|=${distance.toFixed(5)}\nFor unit vectors only: squared L2 = 2 − 2 cosine.`;
  table(['Fixed counterexample q=(1,0)','Raw rank IDs','Unit-normalized rank IDs'],['cosine','dot','euclidean'].map(metric=>[metric,rank(DATA.counterexample,[1,0],3,metric).ids.join(', '),rank(DATA.counterexample,[1,0],3,metric,true).ids.join(', ')]));
 }
 if(MODE==='graph'){
  const ef=$('ef').value,run=DATA.runs[ef];$('step').max=run.frames.length-1;if(Number($('step').value)>Number($('step').max))$('step').value=$('step').max;
  const step=integer('step',0,run.frames.length-1),frame=run.frames[step];state={ef:Number(ef),step,...frame,final:run.ids,truth:DATA.truth};
  for(let layer=0;layer<3;layer++){
   const graph=run.layers[layer],ids=Object.keys(graph).map(Number),xs=[],ys=[],zs=[];
   for(const i of ids)for(const j of graph[i])if(i<j){xs.push(DATA.vectors[i][0],DATA.vectors[j][0],null);ys.push(DATA.vectors[i][1],DATA.vectors[j][1],null);zs.push(layer*3,layer*3,null);}
   traces.push({type:'scatter3d',x:xs,y:ys,z:zs,mode:'lines',line:{color:'#d6dce5',width:2},showlegend:false,hoverinfo:'skip'});
   traces.push({type:'scatter3d',x:ids.map(i=>DATA.vectors[i][0]),y:ids.map(i=>DATA.vectors[i][1]),z:ids.map(()=>layer*3),mode:'markers+text',text:ids.map(String),textposition:'top center',name:'Layer '+layer,marker:{size:ids.map(i=>i===frame.current?10:6),color:ids.map(i=>frame.rejected.includes(i)?C.red:frame.candidates.includes(i)?C.green:frame.evaluated.includes(i)?C.blue:C.gray)}});
  }
  const edges=frame.edges.slice(-8);for(const [a,b] of edges)traces.push({type:'scatter3d',x:[DATA.vectors[a][0],DATA.vectors[b][0]],y:[DATA.vectors[a][1],DATA.vectors[b][1]],z:[frame.layer*3,frame.layer*3],mode:'lines',line:{color:C.orange,width:5},showlegend:false});
  traces.push({type:'scatter3d',x:[DATA.query[0]],y:[DATA.query[1]],z:[0],mode:'markers',name:'Query',marker:{color:C.orange,size:10}});
  layout.scene={xaxis:{title:'x'},yaxis:{title:'y'},zaxis:{title:'Graph layer',tickvals:[0,3,6],ticktext:['base','middle','upper']}};
  message=`HNSW-inspired trace; ef=${ef}; step ${step+1}/${run.frames.length}; current layer=${frame.layer}\nUnique vectors evaluated=${frame.calculations}; current=${frame.current}; candidates=${frame.candidates.join(', ')}\nBlue=evaluated; green=candidate; red=rejected; orange=recent examined edges. Graph construction is simplified.`;
  table(['Final approximate IDs','Exact IDs','Current provisional best IDs'],[[run.ids.join(', '),DATA.truth.join(', '),frame.ids.join(', ')]]);
 }
 if(MODE==='ivf'){
  const fixture=DATA[$('case').value],max=fixture.centers.length;$('nprobe').max=max;if(Number($('nprobe').value)>max)$('nprobe').value=max;
  const nprobe=integer('nprobe',1,max),selected=rank(fixture.centers,fixture.query,nprobe).ids,candidates=fixture.labels.map((v,i)=>selected.includes(v)?i:-1).filter(i=>i>=0);
  const local=rank(candidates.map(i=>fixture.vectors[i]),fixture.query,fixture.k),ids=local.ids.map(i=>candidates[i]),truth=rank(fixture.vectors,fixture.query,fixture.k).ids,recall=ids.filter(i=>truth.includes(i)).length/truth.length;
  state={nprobe,selected,candidates,ids,truth,recall,case:$('case').value};
  for(let group=0;group<max;group++)traces.push(scatter(fixture.vectors,fixture.labels.map((v,i)=>v===group?i:-1).filter(i=>i>=0),'List '+group,['#0072B2','#8856a7','#009E73','#cc79a7'][group],false,7));
  traces.push(scatter(fixture.vectors,candidates,'Scanned candidates',C.blue,false,10),scatter(fixture.centers,selected,'Probed centroids',C.purple,false,16),scatter(fixture.vectors,ids,'Returned',C.green,false,13),scatter([fixture.query],[0],'Query',C.orange,false,16));
  message=`nprobe=${nprobe}/${max} | centroid comparisons=${max} | vector comparisons=${candidates.length}/${fixture.vectors.length}\nCandidate coverage=${(100*candidates.length/fixture.vectors.length).toFixed(1)}% | neighbor recall=${recall.toFixed(3)}. Coverage is not recall.`;
  table(['Returned IDs','Exact IDs','Missed IDs'],[[ids.join(', '),truth.join(', '),truth.filter(i=>!ids.includes(i)).join(', ')]]);
 }
 if(MODE==='pq'){
  const config=DATA.configs[integer('config',0,DATA.configs.length-1)];state=config;
  traces=[scatter(DATA.vectors,DATA.vectors.map((_,i)=>i),'Original (first 2 dimensions)',C.blue),scatter(config.reconstructed,DATA.vectors.map((_,i)=>i),'Reconstruction',C.red)];
  traces.push(scatter([DATA.queries[0]],[0],'First held-out query (first 2 dimensions)',C.orange,false,13));
  for(let i=0;i<Math.min(40,DATA.vectors.length);i++)traces.push({x:[DATA.vectors[i][0],config.reconstructed[i][0]],y:[DATA.vectors[i][1],config.reconstructed[i][1]],mode:'lines',line:{color:C.gray},showlegend:false});
  layout.xaxis.title.text='Dimension 1 (display only)';layout.yaxis.title.text='Dimension 2 (display only)';
  message=`PQ m=${config.m}; codewords=${config.codewords}; full-space MSE=${config.mse.toFixed(5)}; neighbor recall=${config.recall.toFixed(3)}\nRaw float32=${config.raw_bytes} B | theoretical packed codes=${config.code_bytes} B | codebooks=${config.book_bytes} B\nPayload ratio=${(config.raw_bytes/config.code_bytes).toFixed(2)}×; including codebooks=${(config.raw_bytes/(config.code_bytes+config.book_bytes)).toFixed(2)}×. This is not runtime RAM. Rankings use all ${DATA.dimension} dimensions.`;
  message+=`\nFirst query exact top-5=${config.exact_first_query_ids.join(', ')}; reconstructed top-5=${config.quantized_first_query_ids.join(', ')}.`;
  table(['First vector subvector','Stored codeword ID'],config.codes[0].map((code,i)=>[i,code]));
 }
 if(MODE==='benchmark'){
  const rows=DATA.rows.filter(r=>r.distribution===$('distribution').value&&r.n===Number($('n').value)&&r.dimension===Number($('dimension').value));state={rows};
  for(const family of ['Flat','HNSW','IVF']){const selected=rows.filter(r=>r.family===family);traces.push({x:selected.map(r=>r.p95_ms),y:selected.map(r=>r.recall),mode:'markers',name:family,text:selected.map(r=>JSON.stringify({M:r.M,ef:r.efSearch,nlist:r.nlist,nprobe:r.nprobe,bytes:r.serialized_bytes})),marker:{size:11},hovertemplate:'p95=%{x:.5f} ms<br>Recall=%{y:.3f}<br>%{text}<extra>%{fullData.name}</extra>'});}
  const front=rows.filter(r=>r.pareto).sort((a,b)=>a.p95_ms-b.p95_ms);traces.push({x:front.map(r=>r.p95_ms),y:front.map(r=>r.recall),mode:'lines',name:'Observed Pareto frontier',line:{color:C.gray,dash:'dot'}});
  layout.xaxis={title:{text:'Measured p95 single-query latency (ms)'}};layout.yaxis={title:{text:'Mean neighbor Recall@5'},range:[0,1.04]};
  message=`${rows.length} measured configurations in this matched distribution/n/d slice. Warm serial CPU calls; p95 is descriptive, no uncertainty interval. Bytes are serialized index size, not RAM.`;
  table(['Index','M / ef','nlist / nprobe','Recall','p50 ms','p95 ms','Train s','Add s','Serialized B'],rows.map(r=>[r.family,`${r.M} / ${r.efSearch}`,`${r.nlist} / ${r.nprobe}`,r.recall.toFixed(3),r.p50_ms.toFixed(5),r.p95_ms.toFixed(5),r.training_s.toFixed(4),r.add_s.toFixed(4),r.serialized_bytes]));
 }
 if(MODE==='dimension'){
  const row=DATA.rows.find(r=>r.dimension===Number($('dimension').value));state=row;
  traces=[{x:row.cosine,type:'histogram',nbinsx:30,name:'Observed cosine',marker:{color:C.blue}}];
  layout.xaxis={title:{text:'Cosine between independent Gaussian vectors'},range:[-1,1]};layout.yaxis={title:{text:'Sampled pair count'}};
  message=`d=${row.dimension}; Euclidean distance CV=${row.distance_cv.toFixed(4)}; nearest=${row.nearest.toFixed(3)}; farthest=${row.farthest.toFixed(3)}\n128 float32 vectors occupy ${row.raw_bytes} raw bytes. Distribution-specific geometry, not real embedding quality.`;
 }
 if(MODE==='filter'){
  const fraction=Number($('selectivity').value),budget=integer('budget',1,DATA.vectors.length),eligible=DATA.eligibility[String(fraction)],k=5;
  const global=rank(DATA.vectors,DATA.query,budget).ids,eligibleIds=eligible.map((yes,i)=>yes?i:-1).filter(i=>i>=0),truth=rank(eligibleIds.map(i=>DATA.vectors[i]),DATA.query,k).ids.map(i=>eligibleIds[i]);
  const post=global.filter(i=>eligible[i]).slice(0,k),recall=truth.length?post.filter(i=>truth.includes(i)).length/truth.length:null;
  state={fraction,budget,eligibleIds,global,post,truth,recall};
  traces=[scatter(DATA.vectors,DATA.vectors.map((_,i)=>i),'All vectors',C.gray),scatter(DATA.vectors,eligibleIds,'Eligible',C.purple),scatter(DATA.vectors,global,'Global candidates',C.blue,false,9),scatter(DATA.vectors,global.filter(i=>!eligible[i]),'Discarded',C.red,false,10),scatter(DATA.vectors,post,'Post-filtered',C.green,false,14),scatter([DATA.query],[0],'Query',C.orange,false,16)];
  const metadata=DATA.metadata[fraction===1?'1.0':String(fraction)];
  traces[0].customdata=metadata.map(r=>[r.tenant,r.category,r.version,r.access]);traces[0].hovertemplate='%{text}<br>tenant=%{customdata[0]}<br>category=%{customdata[1]}<br>version=%{customdata[2]}<br>access=%{customdata[3]}<extra>Record metadata</extra>';
  message=`Eligible=${eligibleIds.length}/${DATA.vectors.length}; global budget=${budget}; returned=${post.length}/${Math.min(k,eligibleIds.length)}\nEligible neighbor recall=${recall===null?'undefined':recall.toFixed(3)}. Exact eligible baseline is shown below. Synthetic policy mask, not authorization implementation.`;
  table(['Global candidates','Post-filtered IDs','Eligible exact IDs'],[[global.join(', '),post.join(', '),truth.join(', ')]]);
 }
 if(MODE==='hybrid'){
  const query=DATA.queries[integer('query',0,DATA.queries.length-1)],c=number('constant',.1,200),contributions={};
  for(const [column,list] of [query.lexical,query.dense].entries())list.forEach((id,i)=>{contributions[id]??=[0,0];contributions[id][column]=1/(c+i+1);});
  const ids=Object.keys(contributions).map(Number).sort((a,b)=>sum(contributions[b])-sum(contributions[a])||a-b);state={ids,contributions,c,relevant:query.relevant};
  traces=[{type:'bar',x:ids.map(String),y:ids.map(i=>contributions[i][0]),name:'TF-IDF rank contribution',marker:{color:C.blue}},{type:'bar',x:ids.map(String),y:ids.map(i=>contributions[i][1]),name:'Authored dense rank contribution',marker:{color:C.purple}}];
  layout.barmode='stack';layout.xaxis={type:'category',title:{text:'Document ID in fused rank order'}};layout.yaxis={title:{text:'RRF score (not probability)'}};
  message=`RRF=sum 1/(c+rank), one-based ranks, c=${c}. Absent documents contribute zero. TF-IDF fitted only on documents; dense vectors and relevance labels are manually authored.`;
  table(['Fused rank','ID','TF-IDF contribution','Dense contribution','Synthetic relevant?','Document'],ids.map((id,i)=>[i+1,id,contributions[id][0].toFixed(6),contributions[id][1].toFixed(6),query.relevant.includes(id),DATA.documents[id]]));
 }
 if(MODE==='storage'){
  const n=integer('n',1,1e9),d=integer('d',1,10000),replicas=integer('replicas',1,10),m=integer('m',1,1024),codewords=integer('codewords',2,65536),graph=number('graph',0,10000),metadata=number('metadata',0,10000),precision=$('precision').value;
  if(precision==='pq'&&d%m)throw Error('PQ dimensions must be divisible by subvectors.');
  const payload=precision==='pq'?n*Math.ceil(m*Math.ceil(Math.log2(codewords))/8):n*d*({float32:4,float16:2,int8:1}[precision]);
  const books=precision==='pq'?codewords*d*4:0,overhead=n*(graph+metadata),total=replicas*(payload+books+overhead);
  state={n,d,replicas,m,codewords,precision,payload,codebooks:books,overhead_assumption:overhead,replicated_total:total};
  traces=[{type:'bar',x:['Vector/code payload','PQ codebooks','Assumed graph+metadata','Replicated total'],y:[payload,books,overhead,total].map(v=>v/1e9),marker:{color:[C.blue,C.purple,C.orange,C.green]},name:'Theoretical bytes'}];
  layout.xaxis={title:{text:'Theoretical storage component'}};layout.yaxis={title:{text:'Decimal GB'}};
  message=`Total=${(total/1e9).toFixed(4)} GB = ${(total/2**30).toFixed(4)} GiB (${total.toLocaleString('en-US')} bytes)\nGB=10^9 B; GiB=2^30 B. All values are theoretical, not database RAM. Int8 excludes quantizer scales; PQ uses per-vector byte-rounded packed codes and float32 codebooks. Overheads and replicas are explicit assumptions.`;
  table(['Component','Bytes (one copy unless total)'],[['Payload',payload],['Codebooks',books],['Assumed overhead',overhead],['Replicated total',total]]);
 }
 layout.title={text:MODE==='graph'?'HNSW-inspired recorded search':$('title')?.textContent||''};
 window.labState=state;$('status').textContent=message;await Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false});if(currentRevision===revision)document.body.dataset.ready='true';
 }catch(error){window.labState={error:String(error.message)};$('status').textContent='Invalid input: '+error.message;document.body.dataset.ready='true';}
}
setup();update();
