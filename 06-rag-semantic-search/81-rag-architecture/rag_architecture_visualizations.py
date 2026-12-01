"""Bounded, offline exports computed from the shared Day 81 synthetic corpus."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from sklearn.decomposition import PCA

import rag_visual_core as core
from visual_corpus import CORPUS, QUESTIONS, NOISY_SOURCE


COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#5D6472", "#8C6000"]
CATEGORIES = tuple(dict.fromkeys(d.category for d in CORPUS))
PALETTE = dict(zip(CATEGORIES, COLORS))
BG, INK, MUTED, GREEN, RED = "#F3F6FA", "#172B46", "#526680", "#007C65", "#BE4936"
STAGES = ("Documents", "Ingestion", "Preprocessing", "Chunking", "Embedding", "Indexing",
          "User query", "Query representation", "Retrieval", "Context", "Generation")


def font(size=24, bold=False):
    for path in (f"C:/Windows/Fonts/segoeui{'b' if bold else ''}.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(draw, box, title, content, color=INK, size=22):
    x, y, right, bottom = box
    draw.rounded_rectangle(box, radius=14, fill="white", outline="#D8E0EC", width=2)
    draw.text((x + 20, y + 15), title, fill=color, font=font(25, True))
    width = max(15, int((right - x - 40) / (size * .54)))
    lines = []
    for line in str(content).splitlines():
        lines.extend(textwrap.wrap(line, width=width, replace_whitespace=False) or [""])
    limit = int((bottom - y - 65) / (size * 1.38))
    if len(lines) > limit:
        lines = lines[:max(1, limit - 1)] + ["… excerpt; inspect full artifact in dashboard"]
    draw.multiline_text((x + 20, y + 60), "\n".join(lines), fill=INK, font=font(size), spacing=7)


def canvas(title, subtitle):
    image = Image.new("RGB", (1440, 900), BG)
    draw = ImageDraw.Draw(image)
    draw.text((42, 24), title, font=font(34, True), fill=INK)
    draw.text((42, 75), subtitle, font=font(20), fill=MUTED)
    draw.text((42, 863), "DAY 81   /   SYNTHETIC DATA   /   LOCAL COMPUTATION   /   AUTHOR REVIEW REQUIRED", font=font(17), fill=MUTED)
    return image, draw


def gif(path, stages, render, quick=False):
    frames = []
    steps = 2 if quick else 4
    for stage in range(stages):
        for sub in range(steps):
            frame = render(stage, sub / steps)
            frames.append(frame)
    duration = max(80, int(14000 / len(frames)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0,
                   optimize=False, disposal=2)


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def record_preview(chunk, vector):
    return (f"ID: {chunk.chunk_id}\nSource: {chunk.source}\nVersion: {chunk.version} · category: {chunk.category}\n"
            f"Word interval: [{chunk.start}, {chunk.end})\nText: {chunk.text}\n"
            f"Vector dimension: {len(vector)}\nFirst coordinates: {np.round(vector[:8], 3)}")


def pipeline_figure(index, query, active=0):
    """Native Plotly diagram used interactively by the dashboard."""
    fig = go.Figure()
    xs = list(range(6)) + list(range(5))
    ys = [1] * 6 + [0] * 5
    fig.add_trace(go.Scatter(x=xs[:6], y=ys[:6], mode="lines+markers+text", text=STAGES[:6],
                            textposition="top center", marker=dict(size=25, color=[COLORS[0] if i != active else COLORS[1] for i in range(6)]), name="Offline"))
    fig.add_trace(go.Scatter(x=xs[6:], y=ys[6:], mode="lines+markers+text", text=STAGES[6:],
                            textposition="bottom center", marker=dict(size=25, color=[COLORS[2] if i + 6 != active else COLORS[1] for i in range(5)]), name="Online"))
    fig.add_trace(go.Scatter(x=[5, 2], y=[1, 0], mode="lines", line=dict(dash="dot", color=MUTED), name="Index → retrieval"))
    fig.update_layout(height=370, title=f"Prepared index: {len(index.chunks)} chunks · active: {STAGES[active]}",
                      xaxis=dict(visible=False, range=[-.5, 5.5]), yaxis=dict(visible=False, range=[-.6, 1.6]), template="plotly_white")
    return fig


def export_pipeline(out, index, quick=False):
    query = QUESTIONS[2]
    hits = index.retrieve(query.text)
    chunks = [index.chunks[i] for i, _ in hits]
    context = core.context_assemble(chunks, query.text, index.config)
    response = core.simulate(query, context["passages"])
    doc = next(d for d in CORPUS if d.document_id == "run-02")
    example_row = next(i for i, c in enumerate(index.chunks) if c.document_id == doc.document_id)
    representations = [doc.text, json.dumps(asdict(doc), indent=2), core.preprocess(doc.text)[0][-2][1],
        "\n\n".join(f"{c.chunk_id}\n{c.text}" for c in index.chunks if c.document_id == doc.document_id),
        f"Backend: {index.config.backend}\nVector dimension: {index.vectors.shape[1]}\nFirst coordinates: {np.round(index.vectors[example_row,:12],3)}",
        record_preview(index.chunks[example_row], index.vectors[example_row]), query.text,
        str(np.round(index.query_vector(query.text)[:16], 3)),
        "\n".join(f"{index.chunks[i].chunk_id}: {score:.4f}" for i, score in hits),
        context["prompt"], json.dumps(response, indent=2)]
    responsibilities = ["Start with versioned sources.", "Preserve source identity and structure.", "Remove explicit boilerplate; preserve uncertain OCR.",
        "Create retrievable units with source positions.", "Represent text numerically: sparse TF-IDF is lexical.", "Keep representations aligned with metadata.",
        "Receive an information need.", "Use the same fitted feature space.", "Compute original-space cosine and stable top-k.",
        "Budget instructions, evidence, metadata and output.", "Extract annotated supported spans; no LLM was called."]
    def frame(stage, progress):
        image, draw = canvas("01 / From source to response", "Two lifecycles · actual intermediate artifacts · deterministic extractive simulator")
        for i, name in enumerate(STAGES):
            row, col = (0, i) if i < 6 else (1, i - 6)
            x, y = 40 + col * 232, 145 + row * 105
            draw.rounded_rectangle((x, y, x + 212, y + 64), radius=10, fill=COLORS[1] if i == stage else COLORS[0] if row == 0 else COLORS[2])
            draw.text((x + 10, y + 19), name, font=font(19, True), fill="white")
        draw.line((1308, 212, 1308, 235, 610, 235, 610, 248), fill=MUTED, width=3)
        draw.text((750, 213), "Prepared index feeds retrieval", font=font(17), fill=MUTED)
        panel(draw, (40, 360, 1400, 825), f"{stage + 1}/11 · {STAGES[stage]} · {responsibilities[stage]}", representations[stage], size=23)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "01_rag_pipeline.gif", 11, frame, quick)


def export_ingestion(out, quick=False):
    stages, metadata = core.preprocess()
    def frame(stage, progress):
        image, draw = canvas("02 / Ingestion without invented repairs", stages[stage][0])
        panel(draw, (40, 130, 700, 735), "Original noisy source", NOISY_SOURCE, size=22)
        panel(draw, (725, 130, 1400, 735), "Current representation", stages[stage][1], color=GREEN, size=22)
        draw.text((50, 760), "Removed: known boilerplate   |   Normalized: whitespace   |   Preserved: ART-17, ART-I7, Amount USD", font=font(20), fill=GREEN)
        draw.text((50, 800), "Aggressive cleanup can destroy articles, identifiers or table context. OCR uncertainty is not corrected.", font=font(20), fill=RED)
        draw.rectangle((40, 835, 40 + (stage + progress + 1) / len(stages) * 1320, 844), fill=COLORS[1])
        return image
    gif(out / "02_document_ingestion.gif", len(stages), frame, quick)


def chunking_figure(size=16, overlap=4, strategy="sliding"):
    doc = CORPUS[2]
    chunks = core.chunks_for([doc], size, overlap, strategy)
    fig = go.Figure()
    for i, chunk in enumerate(chunks):
        fig.add_trace(go.Bar(x=[len(chunk.words)], y=[f"chunk {i + 1}"], base=[chunk.start], orientation="h",
                            name=chunk.chunk_id, text=chunk.text, hovertemplate="%{text}<extra>%{fullData.name}</extra>", marker_color=COLORS[i % 8]))
    fig.update_layout(template="plotly_white", barmode="overlay", height=380, title="Actual word intervals [start, end) · JOB-42 crosses two sentences",
                      xaxis_title="Original word position", yaxis_title="Retrieval unit", showlegend=False)
    return fig, core.chunk_statistics(chunks, [doc])


def export_chunking(out, quick=False):
    doc = CORPUS[2]
    chunks = core.chunks_for([doc], 16, 6, "sliding")
    words = doc.text.split()
    def frame(stage, progress):
        chunk = chunks[stage]
        image, draw = canvas("03 / Sliding windows preserve positions", "Words, not model tokens · size 16 · overlap 6 · stride 10")
        for i, word in enumerate(words):
            x, y = 45 + (i % 8) * 174, 145 + (i // 8) * 84
            inside = chunk.start <= i < chunk.end
            overlapping = inside and stage > 0 and i < chunks[stage - 1].end
            draw.rounded_rectangle((x, y, x + 165, y + 72), radius=8, fill=COLORS[1] if overlapping else COLORS[0] if inside else "white")
            draw.text((x + 8, y + 7), f"{i}: {word}", font=font(17), fill="white" if inside else INK)
        stats = core.chunk_statistics(chunks, [doc])
        panel(draw, (40, 595, 1400, 825), f"Chunk {stage + 1}: [{chunk.start}, {chunk.end}) · orange = copied overlap", f"{chunk.text}\n\nComputed workload: {stats}", size=22)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "03_chunking_animation.gif", len(chunks), frame, quick)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, strategy in zip(axes.flat, core.STRATEGIES):
        cc = core.chunks_for([doc], 16, 6, strategy)
        for i, chunk in enumerate(cc):
            ax.broken_barh([(chunk.start, len(chunk.words))], (i, .75), facecolors=COLORS[i % 8])
        stats = core.chunk_statistics(cc, [doc])
        ax.set(title=f"{strategy}: {len(cc)} chunks; redundancy {stats['redundancy_pct']:.1f}%", xlabel="Original word position", ylabel="Chunk row", xlim=(0, len(words)))
        ax.set_yticks(range(len(cc)))
    fig.suptitle("Actual boundaries: sentence/paragraph policies pack units up to 16 words; no overlap in these modes")
    save_figure(fig, out / "03_chunking_comparison.png")


def ranking_figure(index, query, question=None, config=None):
    config = config or index.config
    scores = index.scores(query)
    ranking = [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")
               if config.category in ("All", index.chunks[i].category)]
    selected = {i for i, _ in index.rank(query, category=config.category, threshold=config.threshold)[:config.k]}
    relevant = core.relevant_indices(question, index.chunks)
    fig = go.Figure(go.Bar(x=[score for _, score in ranking], y=[index.chunks[i].chunk_id for i, _ in ranking], orientation="h",
                           marker_color=["#CFD8E6" if i not in selected else COLORS[2] if i in relevant else COLORS[0] for i, _ in ranking],
                           customdata=[[index.chunks[i].document_id, index.chunks[i].text, rank + 1,
                                        "annotated overlap" if i in relevant else "no label" if question is None else "no evidence overlap"]
                                       for rank, (i, _) in enumerate(ranking)],
                           hovertemplate="%{y}<br>score=%{x:.4f}<br>source=%{customdata[0]}<br>rank=%{customdata[2]}<br>%{customdata[3]}<br>%{customdata[1]}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=max(400, 22 * len(ranking)), yaxis=dict(autorange="reversed"),
                      title=f"Original-space cosine · k={config.k}, threshold>{config.threshold:.2f} · gray = not selected", xaxis_title="Cosine similarity")
    if ranking:
        fig.add_hline(y=len(selected) - .5, line_dash="dash", line_color=RED)
    return fig


def export_search(out, index, quick=False):
    query = QUESTIONS[2]
    scores = index.scores(query.text)
    ranked = index.rank(query.text)
    steps = ["Receive query", "Transform in the fitted feature space", "Compare against each indexed row", "Compute cosine similarities", "Sort with stable ties", "Return top-k with provenance"]
    def frame(stage, progress):
        image, draw = canvas("05 / Index records and exact search", steps[stage])
        first = index.chunks[ranked[0][0]]
        panel(draw, (40, 140, 700, 600), "Indexed record", record_preview(first, index.vectors[ranked[0][0]]), size=20)
        content = query.text if stage == 0 else str(np.round(index.query_vector(query.text)[:12], 4)) if stage == 1 else "\n".join(f"{index.chunks[i].chunk_id}: {score:.4f}" for i, score in (list(enumerate(scores)) if stage < 4 else ranked)[:12])
        panel(draw, (730, 140, 1400, 600), steps[stage], content, size=23)
        panel(draw, (40, 625, 1400, 825), "Separate responsibilities", "Representation model: encode text. Index: organize vectors. Database: persistence and lifecycle. Retriever: filter, score, rank and select. This baseline uses an in-memory exact index; no ANN benchmark is implied.", size=24)
        draw.rectangle((40, 835, 40 + (stage + progress + 1) / 6 * 1320, 844), fill=COLORS[1])
        return image
    gif(out / "05_indexing_and_search.gif", 6, frame, quick)
    matrix = np.array([index.scores(q.text) for q in QUESTIONS])
    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(matrix, aspect="auto", cmap="cividis", vmin=0, vmax=1)
    ax.set(yticks=range(len(QUESTIONS)), yticklabels=[q.query_id + " / " + q.kind for q in QUESTIONS], xlabel="Chunk row; inspect full IDs and scores in the dashboard", title="Computed query-to-chunk cosine matrix · sparse TF-IDF")
    fig.colorbar(im, ax=ax, label="Cosine similarity; not probability")
    save_figure(fig, out / "05_similarity_matrix.png")


def export_retrieval(out, index, quick=False):
    question = QUESTIONS[2]
    ranking = index.rank(question.text)
    relevant = core.relevant_indices(question, index.chunks)
    def frame(stage, progress):
        k = stage + 1
        image, draw = canvas("06 / Top-k is a selection policy", f"{question.text} · threshold > 0 · green = canonical evidence overlap")
        maxscore = ranking[0][1] if ranking else 1
        for rank, (i, score) in enumerate(ranking[:12]):
            y = 150 + rank * 42
            draw.text((45, y), f"{rank + 1:02}  {index.chunks[i].document_id}", font=font(22), fill=INK)
            color = COLORS[2] if i in relevant else COLORS[0]
            draw.rectangle((340, y, 340 + 850 * score / maxscore, y + 28), fill=color if rank < k else "#CFD8E6")
            draw.text((1210, y), f"{score:.3f}", font=font(21), fill=INK)
        metrics = core.metrics(question, index.chunks, [i for i, _ in ranking], k)
        selected = [index.chunks[i] for i, _ in ranking[:k]]
        panel(draw, (40, 690, 1400, 825), f"Requested k={k} · returned={len(selected)}", f"P@k={metrics['precision']:.3f}   R@k={metrics['recall']:.3f}   RR@k={metrics['rr']:.3f}   evidence-word coverage={core.coverage(question, selected):.3f}\nPartial evidence overlap is relevant for these metrics; complete answer support is a separate check.", size=22)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "06_retrieval_ranking.gif", 6, frame, quick)


def export_context(out, index, quick=False):
    q = QUESTIONS[2]
    chunks = [index.chunks[i] for i, _ in index.retrieve(q.text)]
    contexts = [core.context_assemble(chunks, q.text, replace(index.config, budget=115, reserve=30, context_strategy=s)) for s in core.CONTEXT_STRATEGIES]
    def frame(stage, progress):
        context = contexts[stage]
        image, draw = canvas("07 / Retrieval is not the final context", f"{core.CONTEXT_STRATEGIES[stage]} · total capacity 115 approximate words · includes overhead and reserve")
        values = [context["base_words"], context["metadata_words"], context["evidence_words"], context["reserved_words"]]
        x = 45
        for value, name, color in zip(values, ("Instructions + query", "Source metadata", "Evidence", "Reserved output"), COLORS):
            width = value / 115 * 1320
            draw.rectangle((x, 155, x + width, 225), fill=color)
            draw.text((x + 3, 235), f"{value}", font=font(22, True), fill=color)
            x += width
        panel(draw, (40, 300, 700, 825), "Candidate decisions", "\n".join(f"{d['chunk_id']}\n{d['status']} · {d['words']} words · overlap removed {d['removed_overlap']}" for d in context["decisions"]), size=21)
        panel(draw, (725, 300, 1400, 825), f"Assembled prompt · coverage {core.coverage(q, context['passages']):.3f}", context["prompt"], size=20)
        draw.text((45, 110), "Blue: instructions/query   Orange: metadata   Green: evidence   Purple: output reserve", font=font(19), fill=MUTED)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "07_context_assembly.gif", 3, frame, quick)


def generation_scenarios():
    q = QUESTIONS[2]
    oracle = core.oracle_context(q)
    irrelevant = core.chunks_for([CORPUS[11]], 80, 0)
    incomplete = [core.Passage(oracle[0].chunk, oracle[0].positions[:5], oracle[0].words[:5], "truncated")]
    conflict = core.failure_run("conflicting versions")
    return [("No context", q, []), ("Correct annotated context", q, oracle),
            ("Irrelevant context", q, [core.Passage(c, c.positions, c.words) for c in irrelevant]),
            ("Incomplete context", q, incomplete), ("Conflicting versions", q, conflict["context"]["passages"])]


def export_generation(out, quick=False):
    scenarios = generation_scenarios()
    def frame(stage, progress):
        label, question, passages = scenarios[stage]
        response = core.simulate(question, passages)
        image, draw = canvas("08 / Evidence-conditioned response simulation", "Annotation-aware extractive simulator · no LLM · no semantic generalization claim")
        panel(draw, (40, 140, 700, 455), label + " · question and evidence", question.text + "\n\n" + "\n\n".join(p.text for p in passages), size=21)
        prompt = core.SYSTEM + "\nQuestion: " + question.text + "\nEvidence:\n" + "\n".join(core.metadata_text(p.chunk) + "\n" + p.text for p in passages)
        panel(draw, (40, 480, 700, 825), "Augmented prompt (actual passage selection)", prompt, size=19)
        content = response["status"] + "\n\n" + "\n\n".join(f"{claim['text']}\nSupported: {claim['supported']}\nCitations: {claim['citations']}" for claim in response["claims"])
        panel(draw, (725, 140, 1400, 825), "Simulator result", content, color=GREEN if response["complete"] else RED, size=23)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "08_grounded_generation.gif", len(scenarios), frame, quick)
    preview = Image.new("RGB", (2880, 2700), BG)
    for stage in range(len(scenarios)):
        preview.paste(frame(stage, 0), ((stage % 2) * 1440, (stage // 2) * 900))
    preview.save(out / "08_generation_scenarios.png")


def embedding_html(out, index, include_dense=False):
    """Self-contained JS recomputes exact ranking in the original feature space."""
    datasets = {}
    for backend in (("tfidf", "dense") if include_dense else ("tfidf",)):
        current = index if index.config.backend == backend else core.Index(replace(index.config, backend=backend))
        pca = PCA(n_components=3, svd_solver="full").fit(current.vectors)
        dataset = {"vectors": current.vectors.tolist(), "points": pca.transform(current.vectors).tolist(),
                   "components": pca.components_.tolist(), "mean": pca.mean_.tolist(),
                   "explained": float(pca.explained_variance_ratio_.sum()),
                   "queries": [current.query_vector(q.text).tolist() for q in QUESTIONS]}
        if backend == "tfidf":
            dataset.update(vocabulary=current.encoder.vocabulary_, idf=current.encoder.idf_.tolist(),
                           stopwords=sorted(current.encoder.get_stop_words()))
        datasets[backend] = dataset
    data = {"datasets": datasets, "chunks": [{**asdict(c), "text": c.text} for c in index.chunks],
            "questions": [q.text for q in QUESTIONS], "colors": PALETTE}
    # Escape HTML-sensitive characters in serialized payloads, including future corpus edits.
    payload = json.dumps(data, default=lambda obj: int(obj)).replace("<", "\\u003c")
    controls = '''<h1>04 / Original-space retrieval, projected view</h1><p>Synthetic data. TF-IDF is lexical, not a learned semantic embedding. PCA can distort neighborhoods; lines use original-space cosine rankings.</p>
<label>Mode <select id="mode"><option>Corpus PCA</option><option>Synthetic geometry</option></select></label>
<label>Backend <select id="backend"></select></label><label>Annotated query <select id="query"></select></label>
<label>Query text (TF-IDF) <input id="queryText" size="65"></label><label>Top-k <input id="topk" type="number" min="1" max="20" value="4"></label>
<label>Category <select id="category"><option>All</option></select></label>
<fieldset><legend>Synthetic query coordinates (authored 3D vectors)</legend><label>X<input id="gx" type="range" min="-2" max="2" step="0.1" value="1"></label><label>Y<input id="gy" type="range" min="-2" max="2" step="0.1" value="0.2"></label><label>Z<input id="gz" type="range" min="-2" max="2" step="0.1" value="0"></label><label><input id="normalize" type="checkbox">Normalize displayed vectors</label></fieldset>
<p id="status" role="status"></p><div id="plot" style="height:650px"></div><pre id="ranking"></pre>'''
    script = r'''
const data=PAYLOAD;const $=id=>document.getElementById(id);const norm=a=>Math.hypot(...a);const unit=a=>norm(a)?a.map(x=>x/norm(a)):a.map(()=>0);const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);const cosine=(a,b)=>norm(a)&&norm(b)?dot(unit(a),unit(b)):0;
Object.keys(data.datasets).forEach(v=>$('backend').add(new Option(v,v)));data.questions.forEach((q,i)=>$('query').add(new Option(q,i)));Object.keys(data.colors).forEach(c=>$('category').add(new Option(c,c)));$('queryText').value=data.questions[0];
function queryVector(ds){if($('backend').value==='dense')return ds.queries[+$('query').value];const v=ds.mean.map(()=>0),words=$('queryText').value.toLowerCase().match(/\b\w\w+\b/g)||[];for(const w of words){if(!ds.stopwords.includes(w)&&Object.hasOwn(ds.vocabulary,w))v[ds.vocabulary[w]]++;}return unit(v.map((x,i)=>x*ds.idf[i]));}
function update(){const geometric=$('mode').value==='Synthetic geometry', ds=data.datasets[$('backend').value];$('queryText').disabled=$('backend').value==='dense';let vectors,points,q,qpoint,labels,categories;
if(geometric){vectors=[[1,0,0],[0,1,0],[0,0,1],[1,1,0],[-1,0,1]];q=[+$('gx').value,+$('gy').value,+$('gz').value];points=$('normalize').checked?vectors.map(unit):vectors;qpoint=$('normalize').checked?unit(q):q;labels=vectors.map((_,i)=>'Authored vector '+(i+1));categories=labels.map(()=>'Cloud');}
else{vectors=ds.vectors;points=ds.points;q=queryVector(ds);qpoint=ds.components.map(c=>dot(c,q.map((x,i)=>x-ds.mean[i])));labels=data.chunks.map(c=>c.chunk_id);categories=data.chunks.map(c=>c.category);}
const order=vectors.map((v,i)=>({i,score:cosine(q,v),distance:Math.hypot(...q.map((x,j)=>x-v[j]))})).filter(r=>geometric||$('category').value==='All'||categories[r.i]===$('category').value).sort((a,b)=>b.score-a.score||a.i-b.i);const selected=order.filter(r=>r.score>0).slice(0,+$('topk').value),ranks=new Map(order.map((r,i)=>[r.i,i+1]));
const traces=[];for(const category of [...new Set(categories)]){const ids=points.map((_,i)=>i).filter(i=>categories[i]===category&&(geometric||$('category').value==='All'||category===$('category').value));traces.push({type:'scatter3d',mode:'markers',name:geometric?'Authored vectors':category,x:ids.map(i=>points[i][0]),y:ids.map(i=>points[i][1]),z:ids.map(i=>points[i][2]),marker:{size:ids.map(i=>selected.some(r=>r.i===i)?9:4),color:data.colors[category]},text:ids.map(i=>{const r=order.find(r=>r.i===i);return labels[i]+'<br>Rank '+ranks.get(i)+' · cosine '+r.score.toFixed(4)+(geometric?'<br>Magnitude '+norm(vectors[i]).toFixed(3)+' · Euclidean '+r.distance.toFixed(3):'<br>'+data.chunks[i].document_id+' · '+category+'<br>'+data.chunks[i].text)}),hovertemplate:'%{text}<extra></extra>'});}
if(geometric){for(const point of points)traces.push({type:'scatter3d',mode:'lines',showlegend:false,x:[0,point[0]],y:[0,point[1]],z:[0,point[2]],line:{color:'#526680',width:2}});}
traces.push({type:'scatter3d',mode:'markers',name:'Query',x:[qpoint[0]],y:[qpoint[1]],z:[qpoint[2]],marker:{size:10,color:'#BE4936',symbol:'diamond'}});for(const r of selected)traces.push({type:'scatter3d',mode:'lines',showlegend:false,x:[qpoint[0],points[r.i][0]],y:[qpoint[1],points[r.i][1]],z:[qpoint[2],points[r.i][2]],line:{width:3,color:'#BE4936'}});
Plotly.react('plot',traces,{template:'plotly_white',uirevision:'retain-camera',margin:{l:0,r:0,b:0,t:45},title:geometric?'Synthetic geometric intuition — no encoder':$('backend').value+' · PCA fitted on corpus only',scene:{xaxis:{title:geometric?'x':'PC1'},yaxis:{title:geometric?'y':'PC2'},zaxis:{title:geometric?'z':'PC3'}}},{responsive:true,displaylogo:false});$('status').textContent=norm(q)?(geometric?'Magnitude '+norm(q).toFixed(3):'PCA variance retained '+(ds.explained*100).toFixed(1)+'%; ranking uses '+q.length+' original dimensions.'):'Zero query vector: no positive-score selection; cosine assigned zero by search convention.';$('ranking').textContent=order.slice(0,20).map((r,i)=>(i+1)+'. '+labels[r.i]+'   cosine='+r.score.toFixed(4)+(geometric?'   Euclidean='+r.distance.toFixed(4):'')).join('\n');window.labState={mode:$('mode').value,queryVector:q,ranking:order,selected:selected.map(r=>r.i),dimensions:q.length};}
$('query').addEventListener('change',()=>{$('queryText').value=data.questions[+$('query').value];update()});document.querySelectorAll('input,select').forEach(e=>e.addEventListener('input',update));update();
'''.replace("PAYLOAD", payload)
    write_html(out / "04_embedding_space_3d.html", controls, script)


def write_html(path, body, script):
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 81 RAG laboratory</title><style>body{font:17px Segoe UI,sans-serif;color:#172B46;background:#F3F6FA;max-width:1400px;margin:28px auto;padding:18px}label{display:inline-block;margin:8px}select,input{font:inherit;padding:5px}pre{white-space:pre-wrap;background:white;padding:20px}fieldset{border:1px solid #AAB9CB}h1{font-size:30px}</style><script>' + get_plotlyjs() + '</script><body>' + body + '<script>' + script + '</script></body></html>', encoding="utf-8")


def metrics_plots(out, results):
    frame = results[(results.backend == "tfidf") & (results.strategy == "sliding")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    specifications = [("k", "precision", "Precision@k and Recall@k"), ("size", "rr", "MRR@k versus chunk size"),
                      ("overlap", "chunks", "Chunk count versus overlap"), ("k", "context_words", "Prompt words versus top-k"),
                      ("k", "coverage_after", "Evidence coverage before / after context"), ("k", "retrieval_ms", "Warm serial retrieval median (ms)"),
                      ("overlap", "redundancy_pct", "Indexed word-copy redundancy (%)"), ("backend", "recall", "Actual retrieval backend comparison")]
    for ax, (x, y, title) in zip(axes.flat, specifications):
        if x == "backend":
            for backend, group in results.groupby("backend"):
                ax.bar(backend, group[y].mean(), color=COLORS[0] if backend == "tfidf" else COLORS[2])
            if results.backend.nunique() == 1:
                ax.text(.5, .5, "Dense not requested / not measured", transform=ax.transAxes, ha="center")
        else:
            for size, group in frame.groupby("size"):
                grouped = group.groupby(x)[y].mean()
                ax.plot(grouped.index, grouped, marker="o", label=f"size {size}")
                if y == "precision":
                    other = group.groupby(x).recall.mean()
                    ax.plot(other.index, other, "--", alpha=.7, label=f"recall / size {size}")
                if y == "coverage_after":
                    other = group.groupby(x).coverage_before.mean()
                    ax.plot(other.index, other, "--", alpha=.7, label=f"before / size {size}")
            ax.legend(fontsize=8)
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=.18)
    fig.suptitle("Measured synthetic grid · means across displayed nuisance settings · 10 answerable queries; timing/context across 12")
    save_figure(fig, out / "09_retrieval_metrics.png")


def tradeoff_plots(out, results):
    subset = results[(results.backend == "tfidf") & (results.strategy == "sliding") & (results.k == 3)]
    pivot = subset.pivot(index="overlap", columns="size", values="coverage_after")
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad("#E2E7EE")
    ax.imshow(pivot, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    for row in range(len(pivot)):
        for col in range(len(pivot.columns)):
            value = pivot.iloc[row, col]
            ax.text(col, row, "not run" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", color="black")
    ax.set(xticks=range(len(pivot.columns)), xticklabels=pivot.columns, yticks=range(len(pivot.index)), yticklabels=pivot.index,
           xlabel="Chunk size (words)", ylabel="Overlap (words)", title="Measured context evidence coverage · TF-IDF / sliding / k=3\nGray cells explicitly indicate missing combinations")
    save_figure(fig, out / "10_configuration_heatmap.png")
    mask = core.pareto_mask(results.coverage_after.to_numpy(), results.context_words.to_numpy())
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(results.context_words, results.coverage_after, c=results.k, cmap="viridis", alpha=.55, label="Evaluated configurations")
    ax.scatter(results.loc[mask, "context_words"], results.loc[mask, "coverage_after"], facecolors="none", edgecolors=RED, s=150, label="Nondominated for these two objectives")
    ax.set(xlabel="Mean serialized prompt words (reserve excluded)", ylabel="Evidence-word coverage after assembly", title="Synthetic Pareto set: maximize evidence coverage, minimize prompt words")
    ax.legend()
    save_figure(fig, out / "10_quality_cost_tradeoff.png")
    body = '''<h1>10 / Measured configuration trade-offs</h1><p>Discrete measured points only. No interpolation. Missing grid cells are labeled. No universally optimal configuration follows from this synthetic grid.</p><label>Metric<select id="metric"></select></label><label>Top-k<select id="k"></select></label><label>Backend<select id="backend"></select></label><label>Strategy<select id="strategy"></select></label><div id="surface" style="height:550px"></div><div id="heatmap" style="height:500px"></div><div id="pareto" style="height:500px"></div><pre id="status"></pre>'''
    payload = json.dumps(results.to_dict("records"), allow_nan=False)
    script = r'''
const rows=PAYLOAD,$=id=>document.getElementById(id);const metrics=['recall','precision','rr','context_words','coverage_after','redundancy_pct'];for(const v of metrics)$('metric').add(new Option(v,v));for(const [key,column] of [['k','k'],['backend','backend'],['strategy','strategy']])for(const v of [...new Set(rows.map(r=>r[column]))])$(key).add(new Option(v,v));
function update(){const metric=$('metric').value,subset=rows.filter(r=>r.k===+$('k').value&&r.backend===$('backend').value&&r.strategy===$('strategy').value),xs=[...new Set(rows.map(r=>r.size))].sort((a,b)=>a-b),ys=[...new Set(rows.map(r=>r.overlap))].sort((a,b)=>a-b);const z=ys.map(y=>xs.map(x=>{const r=subset.find(r=>r.size===x&&r.overlap===y);return r?r[metric]:null}));
Plotly.react('surface',[{type:'scatter3d',mode:'markers',x:subset.map(r=>r.size),y:subset.map(r=>r.overlap),z:subset.map(r=>r[metric]),marker:{size:8,color:subset.map(r=>r[metric]),colorscale:'Cividis'},text:subset.map(r=>JSON.stringify({size:r.size,overlap:r.overlap,k:r.k,metric:r[metric]})),hovertemplate:'%{text}<extra></extra>'}],{title:'Measured points — '+metric,scene:{xaxis:{title:'Chunk words'},yaxis:{title:'Overlap words'},zaxis:{title:metric}}},{responsive:true});
Plotly.react('heatmap',[{type:'heatmap',x:xs,y:ys,z:z,colorscale:'Cividis',hoverongaps:false},{type:'scatter',mode:'text',x:ys.flatMap(y=>xs.filter(x=>!subset.some(r=>r.size===x&&r.overlap===y))),y:ys.flatMap(y=>xs.filter(x=>!subset.some(r=>r.size===x&&r.overlap===y)).map(()=>y)),text:ys.flatMap(y=>xs.filter(x=>!subset.some(r=>r.size===x&&r.overlap===y)).map(()=>'not run')),textfont:{color:'#6B7280'},showlegend:false}],{title:'Missing combinations remain missing',xaxis:{title:'Chunk words'},yaxis:{title:'Overlap words'}},{responsive:true});
const direction=['context_words','redundancy_pct'].includes(metric)?-1:1;const front=subset.map(r=>!subset.some(s=>direction*s[metric]>=direction*r[metric]&&s.context_words<=r.context_words&&(direction*s[metric]>direction*r[metric]||s.context_words<r.context_words)));Plotly.react('pareto',[{type:'scatter',mode:'markers',x:subset.map(r=>r.context_words),y:subset.map(r=>r[metric]),marker:{size:subset.map((r,i)=>front[i]?15:8),color:front.map(v=>v?'#BE4936':'#0072B2')},text:subset.map(r=>'size='+r.size+' overlap='+r.overlap),hovertemplate:'%{text}<br>prompt=%{x}<br>metric=%{y}<extra></extra>'}],{title:'Red: nondominated for selected metric direction and minimum prompt words',xaxis:{title:'Prompt words'},yaxis:{title:metric}},{responsive:true});$('status').textContent='Objectives: '+(direction>0?'maximize ':'minimize ')+metric+' and minimize prompt words. Only measured configurations are compared.';window.tradeoffState={metric,points:subset.length,missing:z.flat().filter(v=>v===null).length,front:front.filter(Boolean).length};}
document.querySelectorAll('select').forEach(e=>e.addEventListener('change',update));update();
'''.replace("PAYLOAD", payload)
    write_html(out / "10_configuration_surface_3d.html", body, script)


def export_failures(out, quick=False):
    scenarios = [core.failure_run(name) for name in core.FAILURES]
    def frame(stage, progress):
        result = scenarios[stage]
        image, draw = canvas("11 / Diagnose where evidence was lost", result["scenario"] + " · origin: " + result["origin"])
        origin_map = {"Ingestion": 1, "Preprocessing": 2, "Chunking": 3, "Indexing": 5, "Query representation": 7, "Retrieval": 8, "Context": 9, "Generation": 10}
        origin = origin_map.get(result["origin"], 11)
        for i, name in enumerate(STAGES):
            x = 40 + i * 124
            draw.rounded_rectangle((x, 125, x + 118, 182), radius=6, fill=RED if i == origin else "#F7DDA5" if i > origin else "#D8E7F2")
            draw.multiline_text((x + 5, 133), "\n".join(textwrap.wrap(name, 13)), font=font(14), fill=INK)
        expected = "\n".join(text for _, text in result["question"].evidence)
        panel(draw, (40, 205, 700, 455), "Expected evidence / failure explanation", expected + "\n\n" + result["explanation"], size=19)
        panel(draw, (725, 205, 1400, 455), "Actual retrieved evidence", "\n\n".join(c.text for c in result["retrieved"]), size=19)
        panel(draw, (40, 480, 700, 825), "Final prompt evidence", "\n\n".join(p.text for p in result["context"]["passages"]) or "No admitted evidence", size=21)
        panel(draw, (725, 480, 1400, 825), "Response and oracle-context control", result["response"]["status"] + "\n" + json.dumps(result["response"]["claims"]) + "\n\nOracle: " + result["oracle"]["status"] + "\nUnsupported-generation injection persists with oracle evidence.", size=21)
        draw.ellipse((40 + int(progress * 1320), 835, 53 + int(progress * 1320), 848), fill=COLORS[1])
        return image
    gif(out / "11_failure_propagation.gif", len(scenarios), frame, quick)


def run(out, selected="all", experiments=False, dense=False, quick=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty; preserve earlier run records")
    config = core.Config()
    index = core.Index(config)
    results = None
    if selected in ("all", "evaluation", "tradeoffs") or experiments:
        results, detail = core.experiment_grid(("tfidf", "dense") if dense else ("tfidf",), quick)
        results.to_csv(out / "09_experiment_results.csv", index=False)
        detail.to_csv(out / "09_query_results.csv", index=False)
        # Plots read back the saved CSV, making the CSV the numerical source of truth.
        results = pd.read_csv(out / "09_experiment_results.csv")
        metrics_plots(out, results)
        tradeoff_plots(out, results)
    exporters = {"pipeline": lambda: export_pipeline(out, index, quick), "ingestion": lambda: export_ingestion(out, quick),
                 "chunking": lambda: export_chunking(out, quick), "embeddings": lambda: embedding_html(out, index, dense),
                 "indexing": lambda: export_search(out, index, quick), "retrieval": lambda: export_retrieval(out, index, quick),
                 "context": lambda: export_context(out, index, quick), "generation": lambda: export_generation(out, quick),
                 "failures": lambda: export_failures(out, quick)}
    for name, exporter in exporters.items():
        if selected in ("all", name):
            print("Exporting", name, flush=True)
            exporter()
    manifest = {"executed_utc": datetime.now(timezone.utc).isoformat(), "corpus_sha256": core.corpus_hash(),
                "versions": core.versions(), "baseline_configuration": asdict(config),
                "quick": quick, "dense_requested": dense, "measured_configurations": len(results) if results is not None else 0,
                "hypothesis": "Evidence availability, retrieval and budgeted context coverage can diverge; lexical and dense representations may rank differently.",
                "interpretation_candidate": "Inspect measured component metrics and failure controls before attributing answer failure to generation. Author review required.",
                "limitations": "Authored synthetic fixtures; annotation-aware simulator, no LLM; approximate word budget; local warm serial timing is not a production benchmark.",
                "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))},
                "artifacts": [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
                              for p in sorted(out.iterdir()) if p.is_file()]}
    if dense:
        manifest["dense_model"] = {"id": "sentence-transformers/all-MiniLM-L6-v2",
                                   "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                                   "dimension": 384, "token_limit": 256, "seed": 81,
                                   "device": "cpu", "threads": 1, "local_files_only": True}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--visualization", choices=("pipeline", "ingestion", "chunking", "embeddings", "indexing", "retrieval", "context", "generation", "evaluation", "tradeoffs", "failures"))
    parser.add_argument("--experiments", action="store_true")
    parser.add_argument("--dense", action="store_true", help="use explicitly prepared local MiniLM cache")
    parser.add_argument("--quick", action="store_true", help="smaller grid and fewer animation subframes")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs" / datetime.now(timezone.utc).strftime("visual-%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if not (args.all or args.visualization or args.experiments):
        parser.error("select --all, --visualization or --experiments")
    try:
        result = run(args.output_dir, "all" if args.all else args.visualization or "evaluation", args.experiments, args.dense, args.quick)
    except (ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output_dir": str(args.output_dir), "artifacts": len(result["artifacts"]), "configurations": result["measured_configurations"]}))


if __name__ == "__main__":
    main()
