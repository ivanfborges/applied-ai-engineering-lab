
const controls = [...document.querySelectorAll('input[type=range]')];
const sigmoid = x => 1/(1+Math.exp(-x));
const average = values => values.reduce((total,value)=>total + value,0)/values.length;
const numeric = (a,b) => a-b;

function distances(reference, current) {
  const a = [...reference].sort(numeric);
  const b = [...current].sort(numeric);
  let wa = 0, i = 0, j = 0, ks = 0;
  for (let k=0; k<a.length; k++) wa += Math.abs(a[k]-b[k]);
  while (i<a.length || j<b.length) {
    const point = Math.min(a[i] ?? Infinity, b[j] ?? Infinity);
    while (i<a.length && a[i]<=point) i++;
    while (j<b.length && b[j]<=point) j++;
    ks = Math.max(ks, Math.abs(i/a.length-j/b.length));
  }
  const cuts = [...new Set(Array.from({length:9},(_,k)=>a[Math.ceil((k+1)*(a.length-1)/10)]))]
    .filter(cut=>cut>a[0]);
  const counts = values => {
    const counts = Array(cuts.length+1).fill(0);
    for (const value of values) {
      const index = cuts.findIndex(cut=>value<cut);
      counts[index<0 ? cuts.length : index]++;
    }
    return counts.map(n=>(n/values.length+1e-6)/(1+counts.length*1e-6));
  };
  const p=counts(a), q=counts(b);
  const psi=cuts.length ? p.reduce((v,x,k)=>v+(x-q[k])*(Math.log(x)-Math.log(q[k])),0) : null;
  return {ks, psi, w1:wa/a.length};
}

function outcomes(scores, labels) {
  let positives=0, correct=0, predicted=0, squared=0, logLoss=0;
  const pairs = scores.map((p,i)=>[p,labels[i]]).sort((a,b)=>a[0]-b[0]);
  for (let i=0; i<scores.length; i++) {
    const label=labels[i], probability=scores[i];
    correct += +(+(probability>=.5)===label);
    predicted += +(probability>=.5);
    squared += (probability-label)**2;
    const bounded = Math.min(1-Number.EPSILON,Math.max(Number.EPSILON,probability));
    logLoss += label ? -Math.log(bounded) : -Math.log1p(-bounded);
    positives += label;
  }
  let rankSum=0;
  for (let i=0; i<pairs.length;) {
    let end=i+1, tiedPositives=pairs[i][1];
    while(end<pairs.length && pairs[i][0]===pairs[end][0]) tiedPositives+=pairs[end++][1];
    rankSum+=tiedPositives*(i+1+end)/2;
    i=end;
  }
  const n=scores.length;
  return {
    prevalence:positives/n, positiveRate:predicted/n, accuracy:correct/n,
    brier:squared/n, logLoss:logLoss/n,
    auc:positives>0&&positives<n ?
      (rankSum-positives*(positives+1)/2)/(positives*(n-positives)) : null
  };
}

function histogram(values, low, high, bins) {
  const width=(high-low)/bins;
  const count=Array(bins).fill(0);
  for (const value of values) count[Math.min(bins-1,Math.max(0,Math.floor((value-low)/width)))]++;
  return {
    edges:Array.from({length:bins},(_,i)=>low+i*width),
    y:count.map(n=>n/(values.length*width))
  };
}
function density(name, values, low, high, bins, color) {
  const {edges,y}=histogram(values,low,high,bins);
  const trace=line(name,[...edges,high],[...y,y.at(-1)],color);
  trace.line.shape='hv';
  return trace;
}

function reliability(scores, labels) {
  const bins=Array.from({length:8},()=>({score:0,label:0,n:0}));
  scores.forEach((p,i)=>{
    const bin=bins[Math.min(7,Math.floor(p*8))];
    bin.n++; bin.score+=p; bin.label+=labels[i];
  });
  const present=bins.filter(bin=>bin.n);
  return {x:present.map(b=>b.score/b.n),y:present.map(b=>b.label/b.n)};
}

function targetIntercept(signal, concept, prior) {
  let low=-100, high=100;
  for (let step=0; step<36; step++) {
    const middle=(low+high)/2;
    if (average(signal.map(x=>sigmoid(PAYLOAD.beta*concept*x+middle)))<prior) low=middle;
    else high=middle;
  }
  return (low+high)/2;
}

function update() {
  scheduled=false;
  const p=Object.fromEntries(controls.map(input=>[input.id,Number(input.value)]));
  for(const input of controls) $(input.id+'-value').value=Number(input.value).toFixed(input.id==='n'?0:2);
  const sample = PAYLOAD.draws.slice(0,p.n);
  const reference = PAYLOAD.reference.slice(0,p.n);
  const raw = sample.map(row=>p.mean+p.sd*row[0]);
  const served = raw.map(x=>x+p.offset);
  const score = (x,z)=>sigmoid(PAYLOAD.w[0]*x+PAYLOAD.w[1]*z+PAYLOAD.bias);
  const intercept=targetIntercept(raw,p.concept,p.prior);
  const labels=sample.map((row,i)=>+(row[2]<sigmoid(PAYLOAD.beta*p.concept*raw[i]+intercept)));
  const scores = sample.map((row,i)=>score(served[i],p.rho*row[0]+Math.sqrt(1-p.rho*p.rho)*row[1]));
  const refX = reference.map(row=>row[0]);
  const refScores = reference.map(row=>row[1]);
  const refLabels = reference.map(row=>row[2]);
  const signal = distances(refX,served), prediction = distances(refScores,scores);
  const q = outcomes(scores,labels);
  $('status').textContent='Computed '+p.n+' paired observations · target intercept '+intercept.toFixed(2)+
    ' · frozen decision threshold 0.50.';
  stats([
    ['Input PSI',fmt(signal.psi)], ['Input KS D',fmt(signal.ks)], ['Input W1',fmt(signal.w1)],
    ['Score W1',fmt(prediction.w1)], ['Observed positive',fmt(q.prevalence)],
    ['Predicted positive',fmt(q.positiveRate)], ['ROC-AUC',q.auc===null?'One class':fmt(q.auc)],
    ['Accuracy',fmt(q.accuracy)], ['Brier',fmt(q.brier)], ['Log loss',fmt(q.logLoss)]
  ]);
  const xLow = Math.floor(Math.min(-4,...refX,...raw,...served));
  const xHigh = Math.ceil(Math.max(4,...refX,...raw,...served));
  plot('density',[density('Reference',refX,xLow,xHigh,42,colors[0]),
       density('Production raw',raw,xLow,xHigh,42,colors[1]),
       density('Production served',served,xLow,xHigh,42,colors[2])],
       'Signal feature X1','Density',{xaxis:{range:[xLow,xHigh]}});
  const curve=Array.from({length:160},(_,i)=>xLow+i*(xHigh-xLow)/159);
  plot('conditional',[line('Original truth',curve,curve.map(x=>sigmoid(PAYLOAD.beta*x)),colors[0],'dot'),
       line('Current truth',curve,curve.map(x=>sigmoid(PAYLOAD.beta*p.concept*x+intercept)),colors[1]),
       line('Frozen model at X2=0',curve,curve.map(x=>score(x+p.offset,0)),colors[2])],
       'Raw signal feature X1','Probability',{xaxis:{range:[xLow,xHigh]},yaxis:{range:[0,1]}});
  const threshold={type:'line',x0:.5,x1:.5,y0:0,y1:1,yref:'paper',line:{color:colors[3],dash:'dot'}};
  plot('scores',[density('Reference',refScores,0,1,30,colors[0]),
       density('Production',scores,0,1,30,colors[1])],
       'Predicted probability','Density',{xaxis:{range:[0,1]},shapes:[threshold]});
  const refRel=reliability(refScores,refLabels), currentRel=reliability(scores,labels);
  plot('reliability',[line('Perfect reliability',[0,1],[0,1],colors[5],'dot'),
       line('Reference',refRel.x,refRel.y,colors[0]),line('Production',currentRel.x,currentRel.y,colors[1])],
       'Mean forecast','Observed positive fraction',{xaxis:{range:[0,1]},yaxis:{range:[0,1]}});
}

let scheduled=false;
function queue(){if(!scheduled){scheduled=true;requestAnimationFrame(update);}}
for(const input of controls) input.addEventListener('input',queue);
$('reset').addEventListener('click',()=>{for(const input of controls) input.value=input.defaultValue;queue();});
update();
