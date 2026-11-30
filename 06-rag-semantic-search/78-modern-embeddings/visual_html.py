"""Offline Plotly exports and small native controls for calculated experiments."""

from __future__ import annotations

import html
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from from_scratch import normalize_rows, pairwise_scores, rank_scores
from visual_data import CATEGORY_COLORS, CORPUS, JUDGED_QUERIES, PROBES

BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def write_html(path, figure, title, description, controls="", script=""):
    figure.update_layout(template="plotly_white", font=dict(size=14), margin=dict(l=65, r=35, t=80, b=65))
    if not figure.layout.title.text:
        figure.update_layout(title=title)
    fragment = figure.to_html(full_html=False, include_plotlyjs=True, include_mathjax=False,
                              div_id="plot", config={"responsive": True, "displaylogo": False},
                              post_script=script + ";document.body.dataset.ready='true';")
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>{html.escape(title)}</title><style>body{{font:16px system-ui;color:#243746;background:#f6f8fb;'
        'max-width:1280px;margin:24px auto;padding:16px}h1{font-size:25px}label{display:inline-grid;gap:6px;'
        'margin:8px 18px 8px 0}input,select,button{font:inherit;padding:5px}#metrics{font-variant-numeric:tabular-nums;'
        'padding:12px;background:white;border:1px solid #cbd5e1}p{line-height:1.55}.plotly-graph-div{min-height:590px}'
        '</style><h1>' + html.escape(title) + '</h1><p>' + html.escape(description) + '</p>' + controls +
        '<output id="metrics" role="status">Calculated values appear below.</output>' + fragment + '</html>', encoding="utf-8")


def sphere():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 28), np.linspace(0, np.pi, 18))
    return go.Surface(x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), z=np.cos(v),
                      opacity=0.12, colorscale=[[0, BLUE], [1, BLUE]], showscale=False,
                      hoverinfo="skip", name="Unit sphere")


def scene_axes(limit=3):
    return dict(xaxis=dict(title="x", range=[-limit, limit]), yaxis=dict(title="y", range=[-limit, limit]),
                zaxis=dict(title="z", range=[-limit, limit]), aspectmode="cube")


def vector_trace(vector, name, color):
    return go.Scatter3d(x=[0, vector[0]], y=[0, vector[1]], z=[0, vector[2]],
                        mode="lines+markers", name=name, line=dict(color=color, width=7))


def geometry_html(folder, dimensions=2):
    if dimensions == 2:
        figure = go.Figure()
        controls = ('<label>Angle (degrees)<input id="angle" type="number" min="0" max="180" step="1" value="35"></label>'
                    '<label>Magnitude B<input id="magnitude" type="number" min="0.05" max="3" step="0.05" value="1.4"></label>'
                    '<label><input id="unit" type="checkbox">Normalize B</label>')
        script = r"""
const update=()=>{
 const angle=Number(document.getElementById('angle').value), input=Number(document.getElementById('magnitude').value);
 if(!Number.isFinite(angle)||angle<0||angle>180||!Number.isFinite(input)||input<=0||input>3){document.getElementById('metrics').textContent='Invalid input: angle 0..180, magnitude 0..3 (positive).';return;}
 const r=document.getElementById('unit').checked?1:input,t=angle*Math.PI/180,x=r*Math.cos(t),y=r*Math.sin(t);
 const theta=Array.from({length:181},(_,i)=>i*2*Math.PI/180),arc=Array.from({length:40},(_,i)=>i*t/39);
 const traces=[{x:theta.map(Math.cos),y:theta.map(Math.sin),mode:'lines',name:'Unit circle',line:{color:'#aab8c5',dash:'dot'}},
 {x:[0,1],y:[0,0],mode:'lines+markers',name:'A',line:{color:'#0072B2',width:5}},
 {x:[0,x],y:[0,y],mode:'lines+markers',name:'B',line:{color:'#D55E00',width:5}},
 {x:[0,x,x],y:[0,0,y],mode:'lines',name:'Projection onto A',line:{color:'#009E73',dash:'dash'}},
 {x:arc.map(a=>.3*Math.cos(a)),y:arc.map(a=>.3*Math.sin(a)),mode:'lines',name:'Angle arc'}];
 window.labState={angle,inputMagnitude:input,magnitude:r,cosine:Math.cos(t),dot:x,cosineDistance:1-Math.cos(t),euclidean:Math.hypot(1-x,y),coordinates:[x,y]};
 const s=window.labState;document.getElementById('metrics').textContent=`angle=${angle}° | |A|=1 | |B|=${r.toFixed(3)} | B=(${x.toFixed(3)},${y.toFixed(3)}) | dot=${x.toFixed(6)} | cosine=${s.cosine.toFixed(6)} | cosine distance=${s.cosineDistance.toFixed(6)} | Euclidean=${s.euclidean.toFixed(6)}`;
 Plotly.react('plot',traces,{title:'Analytical geometry: dot=r cos(θ); cosine=cos(θ); distance=√(1+r²−2r cos(θ))',xaxis:{title:'x',range:[-3.2,3.2]},yaxis:{title:'y',range:[-3.2,3.2],scaleanchor:'x'},template:'plotly_white',height:620});
};for(const id of ['angle','magnitude','unit'])document.getElementById(id).addEventListener('input',update);update();
"""
        write_html(folder / "01_cosine_similarity_interactive.html", figure, "Cosine similarity geometry",
                   "Analytical mathematical visualization. A=(1,0). Change direction and positive length independently; normalizing B removes length, not angle. Zero magnitude is undefined for cosine.", controls, script)
    else:
        figure = go.Figure([sphere(), vector_trace([1, 0, 0], "Reference A", BLUE),
                            vector_trace([0, 1.5, 0.5], "Fixed candidate C", GREEN)])
        figure.update_layout(scene=scene_axes())
        controls = ('<label>Azimuth (degrees)<input id="azimuth" type="number" min="0" max="180" value="45"></label>'
                    '<label>Elevation (degrees)<input id="elevation" type="number" min="-90" max="90" value="30"></label>'
                    '<label>Magnitude B<input id="magnitude" type="number" min="0.05" max="3" step="0.05" value="1.6"></label>')
        script = r"""
const fixed=document.getElementById('plot').data.slice(0,3);
const update=()=>{const az=Number(document.getElementById('azimuth').value),el=Number(document.getElementById('elevation').value),r=Number(document.getElementById('magnitude').value);
if(![az,el,r].every(Number.isFinite)||az<0||az>180||el< -90||el>90||r<=0||r>3){document.getElementById('metrics').textContent='Invalid orientation or magnitude';return;}
const a=az*Math.PI/180,e=el*Math.PI/180,b=[r*Math.cos(e)*Math.cos(a),r*Math.cos(e)*Math.sin(a),r*Math.sin(e)],cosine=b[0]/r;
window.labState={azimuth:az,elevation:el,magnitude:r,b,cosine,angle:Math.acos(Math.max(-1,Math.min(1,cosine)))*180/Math.PI,distance:Math.hypot(b[0]-1,b[1],b[2])};
document.getElementById('metrics').textContent=`B=(${b.map(x=>x.toFixed(3)).join(',')}) | |B|=${r} | angle to A=${window.labState.angle.toFixed(3)}° | cosine=${cosine.toFixed(6)} | dot=${b[0].toFixed(6)} | endpoint distance=${window.labState.distance.toFixed(6)}`;
const v={x:[0,b[0]],y:[0,b[1]],z:[0,b[2]],type:'scatter3d',mode:'lines+markers',name:'Candidate B',line:{color:'#D55E00',width:8}};
const projection={x:[0,b[0],b[0]],y:[0,0,b[1]],z:[0,0,b[2]],type:'scatter3d',mode:'lines',name:'Orthogonal projection onto A',line:{dash:'dash',color:'#777'}};
const distance={x:[1,b[0]],y:[0,b[1]],z:[0,b[2]],type:'scatter3d',mode:'lines',name:'Endpoint distance',line:{color:'#CC79A7'}};
Plotly.react('plot',[...fixed,v,projection,distance],{title:'Analytical 3D vectors; rotate the scene',scene:{xaxis:{title:'x',range:[-3.2,3.2]},yaxis:{title:'y',range:[-3.2,3.2]},zaxis:{title:'z',range:[-3.2,3.2]},aspectmode:'cube'},height:640,uirevision:'keep',template:'plotly_white'});};
for(const id of ['azimuth','elevation','magnitude'])document.getElementById(id).addEventListener('input',update);update();
"""
        write_html(folder / "02_vector_geometry_3d.html", figure, "Three-dimensional vector geometry",
                   "Analytical mathematical visualization, not a complete model of learned high-dimensional geometry. The sphere has radius one; dotted segments show projection and endpoint distance.", controls, script)


def metric_surfaces(folder):
    angle, radius = np.meshgrid(np.linspace(0, 180, 65), np.linspace(0.1, 3, 45))
    cosine = np.cos(np.deg2rad(angle))
    metrics = {"cosine_similarity": cosine, "dot_product": radius * cosine,
               "euclidean_distance": np.sqrt(1 + radius ** 2 - 2 * radius * cosine), "cosine_distance": 1 - cosine}
    for name, values in metrics.items():
        fig = go.Figure(go.Surface(x=angle, y=radius, z=values, colorscale="Viridis"))
        fig.update_layout(scene=dict(xaxis_title="Angle (degrees)", yaxis_title="Original magnitude B", zaxis_title=name))
        normalized = {"cosine_similarity": cosine, "dot_product": cosine,
                      "euclidean_distance": np.sqrt(2 * (1 - cosine)), "cosine_distance": 1 - cosine}[name]
        payload = json.dumps({"raw": values.tolist(), "unit": normalized.tolist()})
        script = ("const values=" + payload + ";document.getElementById('unit').addEventListener('change',e=>{"
                  "const unit=e.target.checked;Plotly.restyle('plot',{z:[unit?values.unit:values.raw]},[0]);"
                  "window.labState={unit};document.getElementById('metrics').textContent=unit?'Normalized: magnitude removed':'Raw: original magnitude';});window.labState={unit:false};")
        write_html(folder / f"03_{name}_surface.html", fig, name.replace("_", " ").capitalize(),
                   "Analytical mathematical surface, with |A|=1 and positive |B|. Normalize to compare the same directions on the unit sphere; the y-axis retains the original magnitude as a control label.",
                   '<label><input id="unit" type="checkbox">Normalize both vectors</label>', script)


def normalization_html(folder, vectors, frame_count):
    fig = go.Figure([sphere()] + [vector_trace(row, f"V{i+1}", BLUE) for i, row in enumerate(vectors)])
    fig.update_layout(scene=scene_axes(3))
    payload = json.dumps(vectors.tolist())
    script = """const original=PAYLOAD,base=document.getElementById('plot').data.slice(0,1);
const update=()=>{const alpha=Number(document.getElementById('alpha').value);const vectors=original.map(v=>{const r=Math.hypot(...v);return v.map(x=>x*((1-alpha)+alpha/r));});
window.labState={alpha,norms:vectors.map(v=>Math.hypot(...v))};document.getElementById('metrics').textContent='α='+alpha+' | norms: '+window.labState.norms.map(x=>x.toFixed(3)).join(', ');
Plotly.react('plot',[...base,...vectors.map((v,i)=>({x:[0,v[0]],y:[0,v[1]],z:[0,v[2]],type:'scatter3d',mode:'lines+markers',name:'V'+(i+1)}))],{scene:{xaxis:{title:'x',range:[-3,3]},yaxis:{title:'y',range:[-3,3]},zaxis:{title:'z',range:[-3,3]},aspectmode:'cube'},height:620,template:'plotly_white',uirevision:'keep'});};document.getElementById('alpha').addEventListener('input',update);update();""".replace("PAYLOAD", payload)
    write_html(folder / "04_unit_sphere_interactive.html", fig, "Radial L2 normalization",
               "Synthetic controlled experiment. Interpolate v(α)=(1−α)v+α v/||v||; directions remain fixed and final norms equal one. Zero/nonfinite inputs are rejected in Python.",
               '<label>Normalization α<input id="alpha" type="range" min="0" max="1" step="0.02" value="0"></label>', script)


def ranking_html(folder):
    from from_scratch import geometry_experiment
    experiment = geometry_experiment()["result"]
    rows = []
    for stage in ("raw", "unit"):
        for metric in ("cosine", "dot", "euclidean"):
            rows.append((stage, metric, " → ".join(experiment[stage][metric]["ranking"])))
    fig = go.Figure(go.Table(header=dict(values=["Vectors", "Metric", "Exact ranking"]), cells=dict(values=list(zip(*rows)))))
    write_html(folder / "05_ranking_comparison.html", fig, "Exact ranking before and after normalization",
               "Synthetic controlled experiment. Cosine/dot maximize; Euclidean minimizes. Unit-vector scores obey d²=2(1−cos). Exact ties retain input order; near ties and ANN candidates may differ.")


def embedding_scatter(semantic, *, probes=False):
    coordinates = semantic["probe_coordinates"] if probes else semantic["coordinates"]
    rows = ([{"id": f"P{i+1:02}", "text": text, "category": group} for i, (group, text) in enumerate(PROBES)]
            if probes else CORPUS)
    vectors = semantic["probes"] if probes else semantic["vectors"]
    fig = go.Figure()
    groups = list(dict.fromkeys(row["category"] for row in rows))
    for index, group in enumerate(groups):
        selection = [i for i, row in enumerate(rows) if row["category"] == group]
        xyz = coordinates[selection]
        custom = [[rows[i]["id"], rows[i]["text"], group, vectors.shape[1], float(np.linalg.norm(vectors[i]))] for i in selection]
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers+text",
                                  text=[rows[i]["id"] for i in selection], name=group, customdata=custom,
                                  marker=dict(size=5, color=CATEGORY_COLORS.get(group, list(CATEGORY_COLORS.values())[index])),
                                  hovertemplate="%{customdata[0]} | %{customdata[1]}<br>Manual group: %{customdata[2]}<br>D=%{customdata[3]}, norm=%{customdata[4]:.4f}<br>PCA=(%{x:.3f},%{y:.3f},%{z:.3f})<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data"))
    return fig


def semantic_html(folder, semantic):
    scores = semantic["probe_scores"]
    labels = [f"P{i+1:02}" for i in range(len(PROBES))]
    custom = [[[PROBES[i][1], PROBES[j][1]] for j in range(len(PROBES))] for i in range(len(PROBES))]
    fig = go.Figure(go.Heatmap(z=scores, x=labels, y=labels, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                              customdata=custom, hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>Original cosine=%{z:.5f}<extra></extra>"))
    write_html(folder / "07_semantic_similarity_interactive.html", fig, "Measured sentence-pair cosine similarities",
               "Real pretrained model output. Hover for both full sentences. Negation, identifiers and polysemy are probes, not assumptions about their scores. Similarity is not relevance, entailment, logical equivalence or factual correctness.")
    write_html(folder / "07_semantic_relationships_3d.html", embedding_scatter(semantic, probes=True), "Sentence probes: separate lossy PCA projection",
               "Real pretrained model output. This PCA is fit on the 12 probes, independently of the 48-document PCA. Colors are manual groups. Read actual original-space pair scores in the companion heatmap.")
    pairs = sorted([(float(scores[i, j]), f"P{i+1:02} / P{j+1:02}") for i in range(len(PROBES)) for j in range(i+1, len(PROBES))], reverse=True)
    fig = go.Figure(go.Bar(x=[v for v, _ in pairs], y=[name for _, name in pairs], orientation="h"))
    fig.update_layout(height=1400, xaxis_title="Original-space cosine", yaxis=dict(autorange="reversed", title="All distinct pairs"))
    write_html(folder / "07_ranked_pairs.html", fig, "Every distinct sentence pair, ranked by measured cosine",
               "Real pretrained model output; 66 unordered pairs, no self-matches. The highest cosine does not establish equivalence or correctness.")


def contrastive_html(folder, training, frames):
    run = training["runs"][1]
    steps = np.unique(np.linspace(0, training["steps"], frames).astype(int))
    fig = go.Figure()
    def traces(points):
        return [go.Scatter3d(x=points[:3, 0], y=points[:3, 1], z=points[:3, 2], mode="markers+text", text=["A1", "A2", "A3"], name="Anchors", marker=dict(color=BLUE, size=7)),
                go.Scatter3d(x=points[3:, 0], y=points[3:, 1], z=points[3:, 2], mode="markers+text", text=["P1", "P2 / hard for A1", "P3"], name="Positives / other-anchor negatives", marker=dict(color=ORANGE, size=7))]
    fig.add_traces(traces(run["states"][0]))
    fig.frames = [go.Frame(name=str(step), data=traces(run["states"][step]), layout=dict(title=f"SGD step {step}; τ={run['temperature']}; actual loss={run['loss'][step]:.5f}")) for step in steps]
    fig.update_layout(scene=scene_axes(1.1), sliders=[dict(steps=[dict(label=str(step), method="animate", args=[[str(step)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]) for step in steps])],
                      updatemenus=[dict(type="buttons", buttons=[dict(label="Play actual optimization", method="animate", args=[None, {"frame": {"duration": 180, "redraw": True}}])])])
    write_html(folder / "09_contrastive_learning_3d.html", fig, "Actual optimization of synthetic 3D representations",
               "Synthetic controlled experiment. CPU SGD optimizes normalized learnable vectors with InfoNCE, not predefined animation destinations. It does not reproduce Transformer training. The middle temperature is animated; PNG curves compare all three matched initializations.")


def concentration_html(folder, experiment):
    centers = (experiment["bins"][:-1] + experiment["bins"][1:]) / 2
    fig = go.Figure([go.Scatter(x=centers, y=row["density"], mode="lines", line=dict(shape="hv"), name=f"{row['dimension']}D", visible=i == 0)
                     for i, row in enumerate(experiment["rows"])])
    fig.update_layout(xaxis=dict(title="Cosine of independent normalized Gaussian vectors", range=[-1, 1]), yaxis_title="Density; identical bins")
    choices = "".join(f'<option value="{i}">{row["dimension"]}D</option>' for i, row in enumerate(experiment["rows"]))
    payload = json.dumps([{key: row[key] for key in ["dimension", "mean", "std", "theoretical_std"]} for row in experiment["rows"]])
    script = "const rows=" + payload + ";const update=()=>{const i=Number(document.getElementById('dimension').value);Plotly.restyle('plot',{visible:rows.map((_,j)=>i===j)});window.labState=rows[i];document.getElementById('metrics').textContent=JSON.stringify(rows[i]);};document.getElementById('dimension').addEventListener('change',update);update();"
    write_html(folder / "10_high_dimensional_geometry.html", fig, "Independent random directions and concentration",
               f"Synthetic controlled experiment: {experiment['samples']} pairs per dimension, fixed seed, shared histogram boundaries. Theory SD=1/√d assumes independent isotropic directions; trained embeddings need not obey it.",
               '<label>Dimensions<select id="dimension">' + choices + '</select></label>', script)


def anisotropy_html(folder, experiment):
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]], subplot_titles=["Isotropic: own PCA", "Shared direction: own PCA"])
    for col, name in enumerate(("isotropic", "shared_direction"), 1):
        row = experiment[name]
        xyz = row["coordinates"]
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", marker=dict(color=row["counts"], colorscale="Viridis", size=4), name=name,
                                  customdata=row["counts"], hovertemplate="PCA=(%{x:.3f},%{y:.3f},%{z:.3f})<br>kNN occurrences=%{customdata}<extra></extra>"), row=1, col=col)
    fig.update_layout(scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"), scene2=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"))
    summary = {name: {"mean_cosine": experiment[name]["mean_pairwise_cosine"], "hub_skewness": experiment[name]["hub_skewness"], "pca_ratio": experiment[name]["pca_explained_variance_ratio"].tolist()} for name in ("isotropic", "shared_direction")}
    write_html(folder / "11_anisotropy_comparison.html", fig, "Normalization alone does not impose isotropy",
               f"Synthetic matched n={experiment['sample_size']}, d={experiment['dimension']}, k={experiment['k']}; identical Gaussian draws, shared offset added in the second condition. All vectors normalized. Self-matches excluded. Separate PCA bases; statistics use original dimensions. " + json.dumps(summary))


def search_html(folder, semantic):
    fig = embedding_scatter(semantic)
    payload = json.dumps({"documents": CORPUS, "coordinates": semantic["coordinates"].tolist(),
                          "queries": [q["text"] for q in JUDGED_QUERIES], "scores": semantic["dense_scores"].tolist(),
                          "queryCoordinates": semantic["query_coordinates"].tolist()})
    controls = '<label>Precomputed query<select id="query">' + "".join(f'<option value="{i}">{html.escape(q["text"])}</option>' for i, q in enumerate(JUDGED_QUERIES)) + '</select></label>'
    controls += '<label>Top K<input id="topk" type="number" min="1" max="48" value="5"></label><label>Cosine threshold<input id="threshold" type="number" min="-1" max="1" step="0.05" value="-1"></label>'
    controls += '<label>Category<select id="category"><option>All</option>' + "".join(f'<option>{html.escape(c)}</option>' for c in CATEGORY_COLORS) + '</select></label>'
    script = r"""const data=PAYLOAD;const update=()=>{
const qi=Number(document.getElementById('query').value),k=Number(document.getElementById('topk').value),threshold=Number(document.getElementById('threshold').value),category=document.getElementById('category').value;
if(!Number.isInteger(k)||k<1||k>48||!Number.isFinite(threshold)||threshold< -1||threshold>1){document.getElementById('metrics').textContent='Invalid K or threshold';return;}
const scores=data.scores[qi],order=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]||a-b).filter(i=>scores[i]>=threshold&&(category==='All'||data.documents[i].category===category)).slice(0,k),q=data.queryCoordinates[qi];
window.labState={query:qi,k,threshold,category,indices:order,ids:order.map(i=>data.documents[i].id),scores:order.map(i=>scores[i])};
document.getElementById('metrics').textContent=order.length?order.map((i,r)=>(r+1)+'. '+data.documents[i].id+' cosine='+scores[i].toFixed(6)+' | '+data.documents[i].text).join(' || '):'No matches satisfy the filter and threshold.';
const traces=[{x:data.coordinates.map(p=>p[0]),y:data.coordinates.map(p=>p[1]),z:data.coordinates.map(p=>p[2]),type:'scatter3d',mode:'markers',name:'Documents',text:data.documents.map((d,i)=>d.id+' | '+d.text+' | cosine='+scores[i].toFixed(5)),hoverinfo:'text',marker:{size:data.documents.map((_,i)=>order.includes(i)?8:4),color:data.documents.map((_,i)=>order.includes(i)?'#D55E00':'#aab8c5')}},
{x:[q[0]],y:[q[1]],z:[q[2]],type:'scatter3d',mode:'markers',name:'Query',marker:{size:10,color:'#0072B2',symbol:'diamond'}}];
for(const i of order){const p=data.coordinates[i];traces.push({x:[q[0],p[0]],y:[q[1],p[1]],z:[q[2],p[2]],type:'scatter3d',mode:'lines',name:data.documents[i].id+' score='+scores[i].toFixed(3),line:{width:3}});}
Plotly.react('plot',traces,{title:'Original-space ranking; lossy PCA coordinates',height:660,scene:{xaxis:{title:'PC1'},yaxis:{title:'PC2'},zaxis:{title:'PC3'},aspectmode:'data'},template:'plotly_white',uirevision:'keep'});};for(const id of ['query','topk','threshold','category'])document.getElementById(id).addEventListener('input',update);update();""".replace("PAYLOAD", payload)
    write_html(folder / "12_semantic_search_preview.html", fig, "Precomputed semantic search preview",
               "Real pretrained model output. Only the listed queries are supported in this static file. Arbitrary live text requires app.py. PCA was fit on documents only, then queries transformed with that fixed basis. Lines show retrieved IDs, not shortest projected distances.", controls, script)


def retrieval_html(folder, semantic):
    rows = []
    for result in semantic["retrieval"]:
        k=result["k"]
        for name, key in [("Dense", "dense_order"), ("TF-IDF", "sparse_order"), ("RRF", "hybrid_order")]:
            metrics = result["metrics"][{"Dense": "dense", "TF-IDF": "sparse", "RRF": "RRF"}[name]]
            rows.append([result["query"]["text"], result["query"]["kind"], name,
                         ", ".join(CORPUS[i]["id"] for i in result[key][:k]), metrics["precision"], metrics["recall"]])
    k=semantic["retrieval"][0]["k"]
    fig = go.Figure(go.Table(header=dict(values=["Query", "Probe", "Method", f"Top {k}", f"Precision@{k}", f"Recall@{k}"]),
                             cells=dict(values=list(zip(*rows)), height=45)))
    fig.update_layout(height=1500)
    write_html(folder / "13_retrieval_comparison.html", fig, "Dense, sparse and rank-fusion retrieval",
               "Real model outputs and corpus-fitted lexical scores. Binary judgments are manually authored demonstration hypotheses requiring author review. RRF uses 1/(60+rank), not an average of incompatible scores. Tiny synthetic fixture, not a held-out benchmark.")


def reranking_html(folder, semantic, reranking):
    initial = reranking["candidate_indices"].tolist()
    final = reranking["reranked_indices"].tolist()
    rows = [[CORPUS[i]["id"], CORPUS[i]["text"], rank+1, float(semantic["dense_scores"][0, i]),
             float(reranking["logits"][rank]), final.index(i)+1] for rank, i in enumerate(initial)]
    fig = go.Figure(go.Table(header=dict(values=["ID", "Text", "Dense rank", "Cosine", "Cross-encoder logit", "Final rank"]), cells=dict(values=list(zip(*rows)), height=65)))
    write_html(folder / "14_reranking_comparison.html", fig, "Measured cross-encoder reranking of retrieved candidates",
               "Real pretrained model output. MiniLM cross-encoder jointly scores the query and each retrieved passage. Identity activation preserves raw logits; they are not calibrated probabilities and are incomparable to cosine. Only the initial candidates can be reranked.")


def engineering_html(folder):
    counts, dimensions = np.meshgrid(np.geomspace(1e3, 1e7, 35), np.array([128, 384, 768, 1536, 3072]))
    fig = go.Figure(go.Surface(x=counts, y=dimensions, z=counts * dimensions * 4 / 1e9, colorscale="Viridis"))
    fig.update_layout(scene=dict(xaxis=dict(title="Number of vectors", type="log"), yaxis_title="Dimensions", zaxis_title="Raw decimal GB"))
    payload = json.dumps({"counts": counts.tolist(), "dimensions": dimensions.tolist()})
    script = "const data=" + payload + ";const update=()=>{const bytes=Number(document.getElementById('precision').value),n=Number(document.getElementById('count').value),d=Number(document.getElementById('dimensions').value);if(!Number.isInteger(n)||n<1||!Number.isInteger(d)||d<1){document.getElementById('metrics').textContent='Positive integer count/dimensions required';return;}const size=n*d*bytes;window.labState={bytes:n*d*bytes,GB:size/1e9,GiB:size/2**30};Plotly.restyle('plot',{z:[data.counts.map((row,i)=>row.map((x,j)=>x*data.dimensions[i][j]*bytes/1e9))]},[0]);document.getElementById('metrics').textContent=JSON.stringify(window.labState);};for(const id of ['precision','count','dimensions'])document.getElementById(id).addEventListener('input',update);update();"
    controls = '<label>Storage precision<select id="precision"><option value="4">float32</option><option value="2">float16</option><option value="1">int8</option></select></label><label>Vector count<input id="count" type="number" min="1" value="1000000"></label><label>Dimensions<input id="dimensions" type="number" min="1" value="768"></label>'
    write_html(folder / "15_embedding_storage_surface.html", fig, "Raw vector storage: N × d × bytes",
               "Analytical mathematical estimate. Decimal GB uses 10^9 bytes; GiB uses 2^30. Excludes index, metadata, replication, quantization scales and operations overhead. Int8 size does not establish retained retrieval quality.", controls, script)
    fig = go.Figure(go.Surface(x=counts, y=dimensions, z=counts * dimensions, colorscale="Viridis"))
    fig.update_layout(scene=dict(xaxis=dict(title="Corpus size N", type="log"), yaxis_title="Dimensions d", zaxis_title="N×d scalar products per query"))
    write_html(folder / "15_search_complexity.html", fig, "Theoretical exhaustive similarity-search work",
               "Analytical mathematical visualization: N×d component multiplications per query, approximately twice as many scalar multiply/add operations. Not a latency, throughput or ANN benchmark; hardware, layout and batching are excluded.")
