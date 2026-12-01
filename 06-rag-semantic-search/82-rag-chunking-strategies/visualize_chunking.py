"""Generate the Day 82 offline visualization laboratory from actual core outputs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import textwrap
import webbrowser

# Bound numerical work before importing NumPy/BLAS in standalone runs.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

import chunking_lab as core


COLORS = dict(evidence="#008978", chunk="#0072B2", overlap="#D97706", missing="#C23B43",
              parent="#8064A2", ordinary="#CED6DE", ink="#233444", background="#F6F8FB")
TOPIC_COLORS = ["#0072B2", "#008978", "#D97706", "#8064A2", "#C23B43", "#657534", "#7C5340"]
NAMES = {
    "sliding-window": "01_sliding_window", "granularity": "02_chunk_granularity",
    "hierarchy": "03_document_hierarchy", "semantic-boundaries": "04_semantic_boundaries",
    "embedding-space": "05_chunk_embedding_space", "dilution": "06_semantic_dilution",
    "parent-child": "07_parent_child_retrieval", "metadata": "08_metadata_filtering",
    "coverage": "09_evidence_coverage", "heatmaps": "10_chunking_heatmaps",
    "amplification": "11_overlap_amplification", "tradeoffs": "12_chunking_tradeoffs",
    "pipeline": "13_end_to_end_pipeline",
}


def metric_label(chunks, gold):
    m = core.coverage(chunks, gold)
    recall = f"{m['evidence_recall']:.3f}" if m["evidence_recall"] is not None else "undefined"
    precision = f"{m['context_precision']:.3f}" if m["context_precision"] is not None else "undefined"
    return (f"Evidence recall {recall}   |   Context precision {precision}\n"
            f"Body {m['body_words']} words   |   Unique {m['unique_words']}   |   Repeated {m['repeated_words']}")


def strip(ax, doc, chunks=(), gold=(), limit=90, title="Source word positions", labels=False):
    """Show original-source coordinates, with overlap counts independent of gold coverage."""
    length = min(len(doc.text.split()), limit)
    counts = np.zeros(length, dtype=int)
    for c in chunks:
        if c.document_id == doc.document_id and c.version == doc.version:
            counts[max(0, c.start):min(length, c.end)] += 1
    gold_indices = {i for d, v, i in gold if d == doc.document_id and v == doc.version}
    for i in range(length):
        color = COLORS["overlap"] if counts[i] > 1 else COLORS["chunk"] if counts[i] else COLORS["ordinary"]
        ax.add_patch(Rectangle((i, 0), .93, .75, facecolor=color, linewidth=0))
        if i in gold_indices:
            ax.add_patch(Rectangle((i, .86), .93, .18,
                                   facecolor=COLORS["evidence"] if counts[i] else COLORS["missing"]))
        if labels and length <= 50:
            ax.text(i+.45, -.04, doc.text.split()[i], rotation=70, ha="right", va="top", fontsize=8)
    ax.set(xlim=(-1, max(1, length)), ylim=(-.2 if not labels else -1.2, 1.3), title=title,
           xlabel=f"Source word index (half-open offsets; showing first {length} of {len(doc.text.split())})")
    ax.set_yticks([])


def text_rows(ax, chunks, scores=None, maximum=5, title="Selected passages"):
    ax.axis("off")
    ax.set_title(title, loc="left")
    if not chunks:
        ax.text(.01, .85, "No context admitted.", color=COLORS["missing"], transform=ax.transAxes)
    for i, c in enumerate(chunks[:maximum]):
        score = f"   cosine {scores[i]:.3f}" if scores is not None else ""
        label = f"{c.document_id} / {c.version}  [{c.start}, {c.end}){score}"
        preview = textwrap.fill(c.text[:210] + ("..." if len(c.text) > 210 else ""), 104)
        ax.text(.01, .98-i*(.96/maximum), label + "\n" + preview,
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=.4", fc="white", ec=COLORS["ordinary"]))


def simple_figure(title, rows=2, ratios=None):
    fig, axes = plt.subplots(rows, 1, figsize=(14, 8.8), squeeze=False,
                             gridspec_kw={"height_ratios": ratios or [1]*rows})
    fig.suptitle(title, x=.04, ha="left", fontsize=18, weight="bold", color=COLORS["ink"])
    return fig, axes[:, 0]


def offline_html(path, title, controls, payload, script, note):
    """Self-contained Plotly plus native accessible controls; no external resources."""
    data = json.dumps(payload, default=core.json_safe, allow_nan=False).replace("</", "<\\/")
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>body{font:16px system-ui;margin:24px;background:#f6f8fb;color:#233444}h1{font-size:26px}
label{display:inline-block;margin:8px 18px 8px 0}select,input,button{font:inherit;padding:6px}
#plot{background:white;min-height:640px}#status{white-space:pre-wrap;padding:12px;background:#e8eef4}
p{max-width:1100px;line-height:1.5}</style>
<h1>__TITLE__</h1><p>__NOTE__</p><div>__CONTROLS__</div><div id="status" role="status"></div>
<div id="plot" aria-label="Interactive scientific visualization"></div>
<script>__PLOTLY__</script><script>const DATA=__DATA__;
const plot=document.getElementById('plot'), status=document.getElementById('status');
const base={paper_bgcolor:'#f6f8fb',plot_bgcolor:'white',font:{family:'Arial',color:'#233444'},margin:{t:70,b:70,l:80,r:40}};
function publish(s){window.labState=s;document.body.dataset.ready='true';}
__SCRIPT__
</script></html>"""
    replacements = {"__TITLE__": html.escape(title), "__NOTE__": html.escape(note),
                    "__CONTROLS__": controls, "__PLOTLY__": get_plotlyjs(), "__DATA__": data,
                    "__SCRIPT__": script}
    for marker, value in replacements.items():
        document = document.replace(marker, value)
    Path(path).write_text(document, encoding="utf-8")


def plotly_html(path, figure):
    figure.update_layout(template="plotly_white", font=dict(size=14), margin=dict(t=110, b=80))
    # Native Plotly controls remain available offline; no MathJax/CDN dependency.
    Path(path).write_text(to_html(figure, include_plotlyjs=True, full_html=True,
                                  config={"displaylogo": False}), encoding="utf-8")


class VisualLab:
    def __init__(self, output_dir, quick=False, embedding="tfidf", cache_dir=core.DEFAULT_CACHE):
        self.output = Path(output_dir)
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError("Output directory must be empty; choose a new directory to preserve dated runs")
        self.quick = quick
        self.lab = core.Laboratory(embedding, cache_dir)
        for name in ("animations", "figures", "interactive", "results"):
            (self.output/name).mkdir(parents=True, exist_ok=True)
        self.files = []
        self.measurements = {}
        self.frame = None
        self.doc = self.lab.documents[0]
        self.query = self.lab.queries[2]
        self.gold = self.lab.gold(self.query)
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.titleweight": "bold", "axes.titlesize": 12, "figure.facecolor": COLORS["background"],
                             "axes.facecolor": "white", "savefig.facecolor": COLORS["background"]})

    def path(self, kind, name):
        return self.output/kind/name

    def png(self, name, figure):
        target = self.path("figures", name+".png")
        figure.savefig(target, dpi=130 if self.quick else 180, bbox_inches="tight")
        plt.close(figure)
        self.files.append(target)
        print("PNG", target, flush=True)

    def gif(self, name, states, draw):
        fig = plt.figure(figsize=(14, 8.8))
        def update(i):
            fig.clear()
            draw(fig, states[i])
            fig.text(.035, .018, "Synthetic educational corpus | Actual calculated values | Words are not model tokens",
                     fontsize=9, color=COLORS["ink"])
            left = .19 if name.startswith("08_") else .17 if name.startswith("09_") else .065
            fig.subplots_adjust(top=.86, bottom=.14, hspace=.65, left=left, right=.96)
        target = self.path("animations", name+".gif")
        animation = FuncAnimation(fig, update, frames=len(states), interval=800, repeat=True)
        # A minimum 16-second loop leaves enough reading time even for a few states.
        fps = min(2 if self.quick else 3, len(states)/16)
        animation.save(target, writer=PillowWriter(fps=fps), dpi=90 if self.quick else 130)
        plt.close(fig)
        self.files.append(target)
        print("GIF", target, "states", len(states), flush=True)

    def html(self, name, figure):
        target = self.path("interactive", name+".html")
        plotly_html(target, figure)
        self.files.append(target)
        print("HTML", target, flush=True)

    def filtered_eval(self, **kwargs):
        return self.lab.evaluate(filters={"version": "v2", "access_group": "public"}, **kwargs)

    def sliding_window(self):
        # A short exact source excerpt makes every word readable in the moving-window view.
        doc = core.LabDocument("excerpt", "synthetic://excerpt", "v2", self.doc.text.split("\n\n")[1])
        gold = core.evidence_positions(doc, (core.RULE, core.EXCEPTION))
        states = []
        for size, overlap in ((24, 0), (8, 0), (8, 2), (8, 6)):
            chunks, _, _ = core.chunk_documents((doc,), "overlap" if overlap else "fixed", size, overlap)
            for i in range(len(chunks)):
                states.append((size, overlap, chunks, i))
        def draw(fig, state):
            size, overlap, chunks, i = state
            current = chunks[i]
            indexed = sum(c.end-c.start for c in chunks[:i+1])
            unique = len(core.position_set(chunks[:i+1]))
            ax = fig.add_subplot(211)
            strip(ax, doc, chunks[:i+1], gold, limit=50, labels=True,
                  title=f"Current [{current.start}, {current.end})  |  Chunk {i+1}/{len(chunks)}")
            ax.add_patch(Rectangle((current.start, -.08), current.end-current.start, .9,
                                   fc="none", ec=COLORS["parent"], lw=3))
            ax.legend(handles=[Patch(color=COLORS[x], label=y) for x,y in
                      (("chunk","Indexed"),("overlap","Repeated"),("evidence","Covered gold"),("missing","Missing gold"))],
                      loc="upper right", ncol=4, fontsize=9)
            panel = fig.add_subplot(212); panel.axis("off")
            panel.text(.02,.92, f"Chunk size {size} words    Overlap {overlap}    Stride {size-overlap}\n"
                       f"Chunk ID: {current.chunk_id}\n"
                       f"Indexed so far {indexed} words    Repeated {indexed-unique}    Covered {unique}\n"
                       f"Final indexed {sum(c.end-c.start for c in chunks)}    "
                       f"Final overhead {(sum(c.end-c.start for c in chunks)/len(doc.text.split())-1)*100:.1f}%\n\n"
                       "stride = chunk_size - overlap\n"
                       "N = max(1, 1 + ceil((L - C) / stride)) for L > 0; N = 0 when empty\n\n"
                       "Teal/red strip marks rule and exception. Purple outline is the current window.\n"
                       "Overlapping windows may contain boundary evidence together, at extra indexing work.",
                       va="top", fontsize=13, linespacing=1.55)
            fig.suptitle("01 | Sliding windows: boundary protection versus repeated work", x=.04, ha="left", fontsize=18)
        self.gif(NAMES["sliding-window"], states, draw)

    def granularity(self):
        states = [(label, self.filtered_eval(strategy=strategy, size=size, top_k=1, budget=160))
                  for label,strategy,size in (("Small: 8 words","fixed",8),("Medium: 32 words","fixed",32),
                                              ("Large: 128 words","fixed",128),("Section aware: 64-word cap","structure",64))]
        def draw(fig, state):
            label,r = state
            axes=fig.subplots(3,1,gridspec_kw={"height_ratios":[1,1.3,1.4]})
            strip(axes[0],self.doc,r["selected"],self.gold,title=label+" | original source and admitted evidence")
            ax=axes[1]
            local=[c for c in r["chunks"] if c.document_id==self.doc.document_id][:12]
            for i,c in enumerate(local):
                ax.broken_barh([(c.start,c.end-c.start)],(i-.35,.7),facecolors=COLORS["chunk"])
            ax.set(xlim=(0,max((c.end for c in local),default=1)),xlabel="Source word index",ylabel="Chunk index",title="Actual generated chunk intervals (first 12)")
            text_rows(axes[2],r["hits"],r["scores"],maximum=2,title=metric_label(r["selected"],self.gold))
            missing=len(self.gold-core.position_set(r["selected"]))
            irrelevant=len(core.position_set(r["selected"])-self.gold)
            fig.suptitle(f"02 | {label} — missing gold {missing}; outside gold {irrelevant}", x=.04,ha="left",fontsize=17)
        self.gif(NAMES["granularity"],states,draw)

    def hierarchy(self):
        ranges,trace=core.recursive_ranges(self.doc,32)
        stages=[("Section", [t for t in trace if t["level"]=="section"]),
                ("Paragraph",[t for t in trace if t["level"]=="paragraph"]),
                ("Sentence",[t for t in trace if t["level"]=="sentence"]),
                ("Final chunks",ranges)]
        self.measurements["recursive_trace"]=trace
        def draw(fig,state):
            stage,items=state
            axes=fig.subplots(2,1,gridspec_kw={"height_ratios":[1.4,1]})
            ax=axes[0]; ax.axis("off")
            ax.set(xlim=(0,1),ylim=(0,1))
            active={"Section":1,"Paragraph":2,"Sentence":3,"Final chunks":4}[stage]
            def node(label,x,y,level,parent=None):
                if parent:
                    ax.plot([parent[0],x],[parent[1]-.035,y+.045],color=COLORS["ordinary"],zorder=0)
                ax.text(x,y,label,ha="center",va="center",fontsize=9,
                        bbox=dict(boxstyle="round,pad=.4",fc=COLORS["parent"] if level==active else "#E6EDF4",ec="white"),
                        color="white" if level==active else COLORS["ink"])
            node("Document: penalties",.47,.96,0)
            sections=core.section_ranges(self.doc)
            for x,(a,b,h) in zip((.12,.36,.60,.84),sections):
                node(textwrap.fill(h,21)+f"\n[{a}, {b})",x,.76,1,(.47,.96))
            first_end=sections[0][1]
            paragraphs=[t for t in trace if t["level"]=="paragraph" and t["start"]<first_end][:3]
            for x,t in zip((.12,.36,.60),paragraphs):
                node(f"Paragraph [{t['start']}, {t['end']})\n{t['words']} words: {t['decision']}",x,.53,2,(.12,.76))
            sentences=[t for t in trace if t["level"]=="sentence" and t["start"]<first_end][:3]
            for x,t in zip((.12,.36,.60),sentences):
                node(f"Sentence [{t['start']}, {t['end']})\n{t['words']} words",x,.29,3,(.60,.53))
            if sentences:
                start=sentences[0]["start"]
                for x,index in zip((.07,.25,.43),range(start,start+3)):
                    node(f"{self.doc.text.split()[index]}\nword {index}",x,.07,4,(.12,.29))
            ax.text(.77,.55,"Word cap: 32\nSeparators: headings,\nblank lines, punctuation,\nthen word fallback.\n\nFirst-section branch\nshown in detail.\nOffsets are calculated.\nStructure is not meaning.",va="top",fontsize=10)
            ax=axes[1]
            for row,(strategy,size) in enumerate((("fixed",32),("recursive",32),("structure",32))):
                chunks,_,_=core.chunk_documents((self.doc,),strategy,size)
                for c in chunks:
                    if c.start<150:
                        ax.broken_barh([(c.start,min(c.end,150)-c.start)],(row-.3,.6),facecolors=COLORS["parent"] if strategy!="fixed" else COLORS["chunk"],edgecolor="white")
            ax.set(yticks=[0,1,2],yticklabels=["Fixed","Recursive","Structure"],xlim=(0,150),xlabel="Source word index (first 150)",title="Actual final boundaries: rules and exceptions are in the first section")
            fig.suptitle("03 | Document hierarchy: "+stage+" decisions",x=.04,ha="left",fontsize=18)
        self.gif(NAMES["hierarchy"],stages,draw)

    def semantic_document(self):
        # Sequential domain blocks provide authored topic labels independent of calculated distances.
        sentences=[]; topics=[]
        for _,topic,_,rule,background in core.DOMAINS[3:]:
            for text in (rule,*background.split(". ")):
                sentences.append(text.rstrip(".")+".");topics.append(topic)
        return core.LabDocument("multi-topic","synthetic://multi-topic","v2"," ".join(sentences)),sentences,topics

    def semantic_states(self):
        doc,sentences,topics=self.semantic_document()
        states=[]
        settings=[("fixed",x) for x in (.25,.45,.65,.85,.95)] + [("percentile",x) for x in (50,75,90)]
        for mode,value in settings:
            ranges,info=core.semantic_ranges(doc,self.lab.representation,64,8,value,mode,1)
            states.append(dict(mode=mode,value=value,ranges=ranges,info=info))
        return doc,sentences,topics,states

    def semantic_boundaries(self):
        doc,sentences,topics,states=self.semantic_states()
        self.measurements["semantic_states"]=states
        def draw(fig,state):
            axes=fig.subplots(3,2,gridspec_kw={"width_ratios":[1.4,1]})
            axes[0,0].axis("off");axes[0,0].set_title("A | Sequential sentences (authored topic labels)")
            for i,(sentence,topic) in enumerate(zip(sentences,topics)):
                axes[0,0].text(0,1-i/len(sentences),f"{i:02d}  {topic}: {textwrap.shorten(sentence,64)}",fontsize=8.5,va="top")
            info=state["info"];x=np.arange(len(info["distances"]))
            axes[0,1].plot(x,info["similarities"],"o-",color=COLORS["chunk"])
            axes[0,1].set(title="B | Adjacent cosine similarity",ylim=(-.05,1.05),xlabel="Sentence boundary index")
            axes[1,0].bar(x,info["distances"],color=COLORS["chunk"])
            axes[1,0].axhline(info["threshold"],color=COLORS["missing"],label=f"Threshold {info['threshold']:.3f}")
            axes[1,0].set(title="C | Distance = 1 - similarity",xlabel="Sentence boundary index",ylim=(0,1.1));axes[1,0].legend()
            for i,(a,b,reason) in enumerate(state["ranges"]):
                axes[1,1].broken_barh([(a,b-a)],(i-.35,.7),facecolors=COLORS["overlap"] if reason=="max size" else COLORS["evidence"])
            axes[1,1].set(title="D | Chunks: orange = size-forced",xlabel="Source word index",ylabel="Chunk index")
            axes[2,0].bar(np.arange(len(state["ranges"])),[b-a for a,b,_ in state["ranges"]],color=COLORS["parent"])
            axes[2,0].set(title="E | Chunk lengths",xlabel="Chunk index",ylabel="Words")
            axes[2,1].axis("off");axes[2,1].text(0,.9,f"Mode: {state['mode']}\nSetting: {state['value']}\nCap 64 words; soft minimum 8\nSentence window radius: 1\n\nBlue vectors are computed, not authored.\nTF-IDF detects lexical transitions.\nCoherence does not imply relevance.\nShort final chunks are allowed.",va="top",fontsize=11)
            label="Lexical similarity segmentation" if self.lab.representation.mode=="tfidf" else "Dense similarity segmentation"
            fig.suptitle("04 | "+label,x=.04,ha="left",fontsize=18)
        self.gif(NAMES["semantic-boundaries"],states,draw)
        target=self.path("interactive",NAMES["semantic-boundaries"]+".html")
        controls='''<label>Threshold mode <select id="mode"><option value="fixed">Fixed distance</option><option value="percentile">Percentile</option></select></label>
<label>Threshold <input id="threshold" type="number" value="0.65" step="0.05" min="0" max="2"></label>
<label>Minimum words <input id="minimum" type="number" value="8" min="1" max="128"></label>
<label>Maximum words <input id="maximum" type="number" value="64" min="1" max="256"></label>
<label>Sentence window <select id="window"><option>1</option><option>2</option><option>3</option></select></label>'''
        vectors={str(w):core.semantic_ranges(doc,self.lab.representation,64,8,.65,"fixed",w)[1] for w in (1,2,3)}
        payload=dict(vectors=vectors,sentences=sentences,topics=topics,words=doc.text.split())
        script=r"""
function update(){document.body.dataset.ready='false';
const mode=document.getElementById('mode').value, raw=+document.getElementById('threshold').value,
 minimum=+document.getElementById('minimum').value, maximum=+document.getElementById('maximum').value,
 windowSize=document.getElementById('window').value, info=DATA.vectors[windowSize], ds=info.distances;
if(!Number.isInteger(minimum)||!Number.isInteger(maximum)||!Number.isFinite(raw)||minimum<1||maximum<minimum||raw<0||raw>(mode==='fixed'?2:100)){status.textContent='Invalid threshold or word limits';publish({error:true});return;}
let cutoff=raw;if(mode==='percentile'){const sorted=[...ds].sort((a,b)=>a-b),pos=(sorted.length-1)*raw/100,lo=Math.floor(pos),hi=Math.ceil(pos);cutoff=sorted[lo]+(sorted[hi]-sorted[lo])*(pos-lo);}
let start=0,ranges=[];info.sentence_ranges.forEach(([a,end],i)=>{while(end-start>maximum){const prior=info.sentence_ranges.slice(0,i).map(x=>x[1]).filter(b=>b>start&&b<=start+maximum);const stop=prior.length?Math.max(...prior):start+maximum;ranges.push([start,stop,'max size']);start=stop;}
 if(i<ds.length&&end-start>=minimum&&ds[i]>cutoff){ranges.push([start,end,'distance']);start=end;}});
if(start<DATA.words.length)ranges.push([start,DATA.words.length,'document end']);
const indices=ds.map((_,i)=>i),lengths=ranges.map(([a,b])=>b-a);
const traces=[{type:'table',columnwidth:[30,100,240],domain:{x:[0,.5],y:[.7,1]},header:{values:['A | Sentence','Authored topic','Original text'],fill:{color:'#E1E8EF'}},cells:{values:[DATA.sentences.map((_,i)=>i),DATA.topics,DATA.sentences],height:25}},
{x:indices,y:info.similarities,type:'scatter',mode:'lines+markers',name:'B | Similarity',xaxis:'x',yaxis:'y',line:{color:'#0072B2'}},
{x:indices,y:ds,type:'bar',name:'C | Distance',xaxis:'x2',yaxis:'y2',marker:{color:'#0072B2'}},
{x:[0,ds.length-1],y:[cutoff,cutoff],mode:'lines',name:'Threshold',xaxis:'x2',yaxis:'y2',line:{color:'#C23B43'}},
{x:lengths,base:ranges.map(r=>r[0]),y:ranges.map((_,i)=>i),type:'bar',orientation:'h',name:'D | Chunk intervals',xaxis:'x3',yaxis:'y3',marker:{color:ranges.map(r=>r[2]==='max size'?'#D97706':'#008978')},text:ranges.map(r=>r[2]),hovertemplate:'%{text}<br>Start %{base}<br>Words %{x}<extra></extra>'},
{x:ranges.map((_,i)=>i),y:lengths,type:'bar',name:'E | Chunk lengths',xaxis:'x4',yaxis:'y4',marker:{color:'#8064A2'}}];
Plotly.react(plot,traces,{...base,height:1100,title:{text:'Actual vectors | Orange boundaries are forced by size'},
xaxis:{domain:[.60,1],anchor:'y',title:{text:'B | Sentence boundary'}},yaxis:{domain:[.72,1],anchor:'x',title:{text:'Cosine similarity'},range:[-.05,1.05]},
xaxis2:{domain:[0,.44],anchor:'y2',title:{text:'C | Sentence boundary'}},yaxis2:{domain:[.35,.61],anchor:'x2',title:{text:'1 - similarity'}},
xaxis3:{domain:[.60,1],anchor:'y3',title:{text:'D | Source word index'}},yaxis3:{domain:[.35,.61],anchor:'x3',title:{text:'Chunk index'}},
xaxis4:{domain:[0,1],anchor:'y4',title:{text:'E | Chunk index'}},yaxis4:{domain:[0,.21],anchor:'x4',title:{text:'Chunk words'}},legend:{orientation:'h',y:-.12}}).then(()=>{
status.textContent='Threshold '+cutoff.toFixed(4)+' | '+ranges.length+' chunks | window '+windowSize+'\n'+ranges.map(([a,b,why])=>'['+a+','+b+') '+why+': '+DATA.words.slice(a,b).join(' ')).join('\n');
publish({mode,threshold:cutoff,minimum,maximum,windowSize,ranges,distances:ds});});}
for(const el of document.querySelectorAll('input,select'))el.addEventListener('change',update);
document.getElementById('mode').addEventListener('change',()=>{const e=document.getElementById('threshold');e.max=document.getElementById('mode').value==='fixed'?2:100;e.value=e.max==100?75:.65;update();});update();
"""
        offline_html(target,f"04 | {self.lab.representation.mode} similarity boundary explorer",controls,payload,script,
                     "Actual precomputed vectors for three sentence windows. TF-IDF mode is lexical segmentation. Minimum is soft at forced boundaries and the final tail.")
        self.files.append(target)

    def embedding_payload(self):
        configs=[("Small","fixed",16),("Medium","fixed",64),("Large","fixed",256),
                 ("Similarity","semantic",64),("Structure","structure",64)]
        all_chunks=[];labels=[]
        for label,strategy,size in configs:
            chunks,_,_=core.chunk_documents(self.lab.documents,strategy,size,representation=self.lab.representation)
            all_chunks.extend(chunks);labels.extend([label]*len(chunks))
        vectors=self.lab.representation.encode([c.text for c in all_chunks])
        query_vectors=self.lab.representation.encode([q.text for q in self.lab.queries])
        coords,variance=core.projection(np.vstack([vectors,query_vectors]))
        scores=query_vectors@vectors.T
        payload=dict(points=coords[:len(vectors)],queries=coords[len(vectors):],variance=variance,
                     scores=scores,strategies=labels,query_labels=[q.text for q in self.lab.queries],
                     chunks=[dict(**asdict(c),chunk_id=c.chunk_id,topic=dict(c.metadata)["topic"]) for c in all_chunks])
        return payload

    def embedding_space(self):
        payload=self.embedding_payload()
        target=self.path("interactive",NAMES["embedding-space"]+".html")
        controls='''<label>Chunking strategy <select id="strategy"><option>All</option><option>Small</option><option>Medium</option><option>Large</option><option>Similarity</option><option>Structure</option></select></label>
<label>Query <select id="query">'''+"".join(f'<option value="{i}">{html.escape(q.text)}</option>' for i,q in enumerate(self.lab.queries))+'''</select></label>
<label>Retrieval depth <input id="k" type="number" value="3" min="1" max="12"></label>'''
        script=r"""
function update(){document.body.dataset.ready='false';const strategy=document.getElementById('strategy').value,q=+document.getElementById('query').value,k=+document.getElementById('k').value;
if(!Number.isInteger(k)||k<1||k>12){status.textContent='Retrieval depth must be 1 to 12';publish({error:true});return;}
const visible=DATA.chunks.map((_,i)=>i).filter(i=>strategy==='All'||DATA.strategies[i]===strategy);
const rank=(ids)=>[...ids].filter(i=>DATA.scores[q][i]>1e-12).sort((a,b)=>DATA.scores[q][b]-DATA.scores[q][a]||DATA.chunks[a].chunk_id.localeCompare(DATA.chunks[b].chunk_id)).slice(0,k);
let top=[];for(const s of [...new Set(visible.map(i=>DATA.strategies[i]))])top.push(...rank(visible.filter(i=>DATA.strategies[i]===s)));
const topicNames=[...new Set(DATA.chunks.map(c=>c.topic))],palette=['#0072B2','#008978','#D97706','#8064A2','#C23B43','#657534','#7C5340'],symbols={Small:'circle',Medium:'square',Large:'diamond',Similarity:'cross',Structure:'x'},traces=[];
for(const s of [...new Set(visible.map(i=>DATA.strategies[i]))]){const ids=visible.filter(i=>DATA.strategies[i]===s);traces.push({type:'scatter3d',mode:'markers',name:s,x:ids.map(i=>DATA.points[i][0]),y:ids.map(i=>DATA.points[i][1]),z:ids.map(i=>DATA.points[i][2]),marker:{size:ids.map(i=>top.includes(i)?8:3),symbol:symbols[s],opacity:.8,color:ids.map(i=>palette[topicNames.indexOf(DATA.chunks[i].topic)%palette.length])},text:ids.map(i=>{const c=DATA.chunks[i],rank=top.filter(j=>DATA.strategies[j]===s).indexOf(i)+1;return c.chunk_id+'<br>'+c.topic+' | '+s+' | '+(c.end-c.start)+' words<br>parent '+(c.parent_id||'none')+'<br>cosine '+DATA.scores[q][i].toFixed(4)+' rank '+(rank||'outside top-k')+'<br>'+c.text.slice(0,200);}),hoverinfo:'text'});}
const point=DATA.queries[q];traces.push({type:'scatter3d',mode:'markers',name:'Query',x:[point[0]],y:[point[1]],z:[point[2]],marker:{size:11,color:'#C23B43',symbol:'diamond'}});
top.forEach(i=>traces.push({type:'scatter3d',mode:'lines',showlegend:false,hoverinfo:'skip',x:[point[0],DATA.points[i][0]],y:[point[1],DATA.points[i][1]],z:[point[2],DATA.points[i][2]],line:{color:'#008978',width:3}}));
Plotly.react(plot,traces,{...base,uirevision:'shared-pca',title:{text:'One shared PCA fit | original-space top-k within each strategy'},scene:{xaxis:{title:{text:'PC 1'}},yaxis:{title:{text:'PC 2'}},zaxis:{title:{text:'PC 3'}}}}).then(()=>{status.textContent='Explained variance: '+DATA.variance.map(v=>(100*v).toFixed(1)+'%').join(' / ')+' | '+visible.length+' chunks | '+top.length+' highlighted hits. Coordinates can distort distances.\nTopic colors: '+topicNames.join(' | ');publish({strategy,query:q,k,top,ids:top.map(i=>DATA.chunks[i].chunk_id),scores:top.map(i=>DATA.scores[q][i]),variance:DATA.variance});});}
for(const e of document.querySelectorAll('input,select'))e.addEventListener('change',update);update();
"""
        offline_html(target,f"05 | {self.lab.representation.mode} shared chunk embedding space",controls,payload,script,
                     "All strategies use one frozen vector space and one PCA fit including queries. Rankings use original-space cosine, never 3D distances. No metadata filters are applied in this geometry view; versions are separate sources.")
        self.files.append(target)
        self.measurements["projection_variance"]=payload["variance"]

    def dilution(self):
        relevant=core.RULE+" "+core.EXCEPTION
        additions=[core.DOMAINS[0][4]]*4
        unrelated=[d[4] for d in core.DOMAINS[3:]]
        texts=[];labels=[];lengths=[];steps=[]
        for branch,parts in (("Related additions",additions),("Unrelated additions",unrelated)):
            text=relevant
            for i in range(5):
                texts.append(text);labels.append(branch);lengths.append(len(text.split()));steps.append(i)
                if i<4:text+=" "+parts[i]
        vectors=self.lab.representation.encode(texts)
        q=self.lab.representation.encode([self.query.text])[0]
        coords,variance=core.projection(np.vstack([vectors,q]),2)
        similarities=vectors@q
        frame=pd.DataFrame(dict(branch=labels,step=steps,words=lengths,cosine=similarities,x=coords[:-1,0],y=coords[:-1,1]))
        frame.to_csv(self.path("results","semantic_dilution.csv"),index=False)
        self.measurements["dilution"]=frame.to_dict("records")
        def draw(fig,step):
            axes=fig.subplots(1,2)
            for branch,color in (("Related additions",COLORS["evidence"]),("Unrelated additions",COLORS["overlap"])):
                indices=[i for i,(b,s) in enumerate(zip(labels,steps)) if b==branch and s<=step]
                axes[0].plot(coords[indices,0],coords[indices,1],"o-",color=color,label=branch)
                axes[1].plot(np.array(lengths)[indices],similarities[indices],"o-",color=color,label=branch)
                i=indices[-1];axes[0].annotate(str(lengths[i])+" words",coords[i],xytext=(6,8),textcoords="offset points")
            axes[0].scatter(*coords[-1],marker="*",s=160,color=COLORS["missing"],label="Query")
            pad=.1
            axes[0].set(xlim=(coords[:,0].min()-pad,coords[:,0].max()+pad),ylim=(coords[:,1].min()-pad,coords[:,1].max()+pad),xlabel="Shared PC 1",ylabel="Shared PC 2",title=f"Shared PCA variance {sum(variance)*100:.1f}%")
            axes[1].set(xlim=(0,max(lengths)+10),ylim=(min(-.05,float(similarities.min())-.05),min(1.05,float(similarities.max())+.1)),xlabel="Context length (words)",ylabel="Original-space query cosine",title="Actual measured trajectories; no monotonicity assumed")
            for ax in axes:ax.legend(fontsize=9)
            fig.suptitle(f"06 | Representation dilution — addition step {step} | {self.lab.representation.mode}",x=.04,ha="left",fontsize=18)
            fig.text(.08,.048,"TF-IDF trajectories do not establish dense-embedding behavior or answer quality. Related additions are also templated.",fontsize=10)
        self.gif(NAMES["dilution"],list(range(5)),draw)

    def parent_child(self):
        r=self.filtered_eval(strategy="parent-child",size=8,parent_size=96,top_k=2,budget=96)
        stages=[("Source",[]),("Children indexed",r["chunks"]),("Query encoded",[]),
                ("Top child hits",r["hits"]),("Resolve parent IDs",r["candidates"]),
                ("Unique parents",r["unique"]),("Budgeted final context",r["selected"])]
        self.measurements["parent_child"]=dict(retrieval=r["retrieval_metrics"],context=r["metrics"],
                                              parent_duplicates=len(r["candidates"])-len(r["unique"]),skipped=r["skipped"])
        def draw(fig,state):
            label,chunks=state
            axes=fig.subplots(3,1,gridspec_kw={"height_ratios":[1,1.2,1.4]})
            strip(axes[0],self.doc,chunks,self.gold,title=label+" | first 90 source positions")
            ax=axes[1];ax.axis("off")
            ax.text(.01,.95,"Child search → parent lookup → deduplication → whole-unit packing\n\n"
                    f"Indexed children {len(r['chunks'])}; parent store {len(r['parents'])}; hits {len(r['hits'])}\n"
                    f"Raw parent references {len(r['candidates'])}; unique {len(r['unique'])}; budget omissions {len(r['skipped'])}\n\n"
                    "Child-only: "+metric_label(r["hits"],self.gold)+"\n\nCurrent: "+metric_label(chunks,self.gold),
                    va="top",fontsize=12)
            text_rows(axes[2],chunks,maximum=2,title="Current units (first two; offsets remain citation coordinates)")
            fig.suptitle("07 | Parent-child retrieval: "+label,x=.04,ha="left",fontsize=18)
        self.gif(NAMES["parent-child"],stages,draw)

    def metadata(self):
        settings=[("No constraints",None,False),("Applicable version",{"version":"v2","effective_on":"2026-12-01"},False),
                  ("Authorized group",{"version":"v2","access_group":"public","effective_on":"2026-12-01"},False),
                  ("Legal department",{"version":"v2","access_group":"public","department":"legal"},False),
                  ("Same eligibility + heading enrichment",{"version":"v2","access_group":"public","department":"legal"},True)]
        states=[]
        for label,filters,enrich in settings:
            r=self.lab.evaluate(strategy="parent-child",size=24,parent_size=128,top_k=3,budget=160,
                                filters=filters,enrich=enrich)
            states.append((label,filters,enrich,r))
        self.measurements["metadata"]= [dict(stage=label,filters=f,enrichment=e,candidates=r["candidate_count"],
                                             metrics=r["metrics"],hits=[dict(document=c.document_id,version=c.version,score=s) for c,s in zip(r["hits"],r["scores"])]) for label,f,e,r in states]
        def draw(fig,state):
            label,filters,enrich,r=state;axes=fig.subplots(2,1,gridspec_kw={"height_ratios":[1,1.2]})
            docs=self.lab.documents; allowed=[core.eligible(d,filters) for d in docs]
            axes[0].barh([d.document_id+" / "+d.version for d in docs],[len(d.text.split()) for d in docs],color=[COLORS["chunk"] if yes else COLORS["ordinary"] for yes in allowed])
            axes[0].set(xlabel="Source words; gray documents are excluded",title=f"{r['candidate_count']} eligible child candidates | heading enrichment {enrich}")
            text_rows(axes[1],r["hits"],r["scores"],maximum=3,title=metric_label(r["selected"],self.gold))
            fig.suptitle("08 | "+label+" — eligibility before search and parent access",x=.04,ha="left",fontsize=17)
            fig.text(.07,.07,"Educational authorization simulation. A heading changes embedding input; it does not grant access.",fontsize=11)
        self.gif(NAMES["metadata"],states,draw)

    def evidence_coverage(self):
        states=[]
        for strategy,overlap in (("fixed",0),("overlap",8),("structure",0),("parent-child",0)):
            r=self.filtered_eval(strategy=strategy,size=16,overlap=overlap,parent_size=96,top_k=4,budget=96)
            for i in range(len(r["selected"])+1):states.append((strategy,r,r["selected"][:i]))
        def draw(fig,state):
            strategy,r,selected=state;axes=fig.subplots(3,1,gridspec_kw={"height_ratios":[1,1,1.1]})
            strip(axes[0],self.doc,selected,self.gold,title="Gold coverage: teal = covered, red = missing, orange = repeated")
            m=core.coverage(selected,self.gold)
            missing=len(self.gold-core.position_set(selected))
            axes[1].barh(["Covered gold","Missing gold","Outside gold","Repeated body words"],
                         [len(self.gold)-missing,missing,m["unique_words"]-(len(self.gold)-missing),m["repeated_words"]],
                         color=[COLORS["evidence"],COLORS["missing"],COLORS["ordinary"],COLORS["overlap"]])
            axes[1].set(xlabel="Word positions (unique unless marked repeated)")
            text_rows(axes[2],selected,maximum=2,title=metric_label(selected,self.gold))
            fig.suptitle(f"09 | {strategy}: admit {len(selected)} of {len(r['selected'])} context units",x=.04,ha="left",fontsize=18)
            fig.text(.07,.07,"Gold is independent of chunks. Unsupported queries have undefined recall and separate irrelevant-context counts.",fontsize=10)
        self.gif(NAMES["coverage"],states,draw)

    def ensure_experiments(self):
        if self.frame is None:
            self.frame,details=core.experiments(self.lab)
            self.frame.to_csv(self.path("results","chunking_experiments.csv"),index=False)
            core.write_json(self.path("results","query_measurements.json"),details)
            print("Measured",len(self.frame),"configurations;",len(details),"window/query records",flush=True)
        return self.frame

    def heatmaps(self):
        frame=self.ensure_experiments().iloc[:25]
        metrics=[("mean_evidence_recall","Mean evidence recall"),("mean_context_precision","Mean context precision"),
                 ("index_chunks","Indexed chunk count"),("indexed_words","Indexed words"),
                 ("index_amplification","Indexing amplification"),("mean_context_words","Mean context words"),
                 ("duplicate_context_ratio","Duplicate context ratio")]
        fig,axes=plt.subplots(2,4,figsize=(17,9))
        interactive=make_subplots(rows=2,cols=4,subplot_titles=[m[1] for m in metrics]+["Policies"])
        for i,(key,label) in enumerate(metrics):
            grid=frame.pivot(index="size",columns="requested_overlap_ratio",values=key)
            ax=axes.flat[i];im=ax.imshow(grid.to_numpy(),cmap="viridis",aspect="auto")
            ax.set(title=label,xticks=range(5),xticklabels=["0%","10%","20%","30%","50%"],yticks=range(5),yticklabels=grid.index,xlabel="Requested overlap",ylabel="Cap (words)")
            for row in range(5):
                for col in range(5):
                    value=grid.iloc[row,col];ax.text(col,row,f"{value:.2f}" if abs(value)<10 else f"{value:.0f}",ha="center",va="center",fontsize=8,color="white" if value<grid.to_numpy().mean() else "black")
            fig.colorbar(im,ax=ax,shrink=.7)
            interactive.add_trace(go.Heatmap(z=grid.to_numpy(),x=["0%","10%","20%","30%","50%"],y=[str(x) for x in grid.index],colorscale="Viridis",showscale=False,hovertemplate="Overlap %{x}<br>Words %{y}<br>Value %{z}<extra>"+label+"</extra>"),row=i//4+1,col=i%4+1)
        axes.flat[-1].axis("off");axes.flat[-1].text(0,.9,f"Actual {self.lab.representation.mode} measurements\nTop-k 3; body cap 160 words\nWhole-unit greedy admission\nEligibility: v2 and public\nOverlap words = floor(size × ratio)\nEmpty context precision → 0 in mean\nUnsupported recall excluded\nNo optimal setting claimed",va="top",linespacing=1.7)
        fig.suptitle("10 | Executed chunking sweep — same corpus, queries and final word cap",fontsize=18)
        fig.tight_layout(rect=(0,0,1,.94));self.png(NAMES["heatmaps"],fig)
        interactive.update_layout(height=850,title="10 | Actual measured sweep; 160-word cap, top-k 3; overlap rounded down")
        self.html(NAMES["heatmaps"],interactive)

    def amplification(self):
        rows=[core.amplification(length,size,int(size*ratio)) for length in (300,1600,10000)
              for size in (32,128,256) for ratio in np.linspace(0,.85,18)]
        frame=pd.DataFrame(rows);frame.to_csv(self.path("results","overlap_amplification.csv"),index=False)
        def draw(fig,selection):
            ax,bottom=fig.subplots(2,1,gridspec_kw={"height_ratios":[1.5,1]})
            x=np.linspace(0,.85,100);ax.plot(x,1/(1-x),color=COLORS["ink"],label="Long-source theory 1 / (1 - r)")
            for length in (300,1600,10000):
                group=frame[(frame.length==length)&(frame["size"]==selection)]
                ax.plot(group.overlap_ratio,group.measured_amplification,"o-",label=f"Exact source length {length}",markersize=4)
            ax.set(xlabel="Overlap / chunk size",ylabel="Indexed words / source words",title=f"Chunk size {selection} words");ax.legend(fontsize=10)
            group=frame[(frame.length==1600)&(frame["size"]==selection)]
            bottom.axis("off")
            rows_text=[f"{r.overlap_ratio:5.0%}   {int(r.chunks):5} chunks    {int(r.repeated_words):6} repeated words    {int(r.estimated_raw_vector_bytes):8} raw bytes" for r in group.iloc[[0,5,10,17]].itertuples()]
            bottom.text(.01,.95,"Finite-source calculations for 1600 words\n\n"+"\n".join(rows_text)+"\n\nStorage estimate = vectors × 384 × 4 bytes. Dense float32 estimate only.\nNot measured RAM; excludes ANN, database, metadata, text and replication.",va="top",fontsize=12,linespacing=1.6)
            fig.suptitle("11 | Overlap amplification: exact finite counts versus approximation",x=.04,ha="left",fontsize=17)
        fig=plt.figure(figsize=(14,8.8));draw(fig,128);fig.subplots_adjust(hspace=.5,top=.87,bottom=.1);self.png(NAMES["amplification"],fig)
        self.gif(NAMES["amplification"],[32,128,256],draw)

    def tradeoffs(self):
        frame=self.ensure_experiments()
        fig,ax=plt.subplots(figsize=(13,8))
        for i,(strategy,group) in enumerate(frame.groupby("strategy",sort=False)):
            ax.scatter(group.mean_evidence_recall,group.mean_context_precision,
                       s=30+group.index_chunks/4,c=TOPIC_COLORS[i%len(TOPIC_COLORS)],label=strategy,alpha=.8)
        frontier=frame[frame.pareto]
        ax.scatter(frontier.mean_evidence_recall,frontier.mean_context_precision,s=220,facecolors="none",edgecolors=COLORS["ink"],label="Non-dominated in recall / precision / amplification")
        ax.set(xlabel="Mean evidence recall",ylabel="Mean context precision",title="12 | Quality trade-offs; marker size = indexed vector count")
        ax.legend(fontsize=10,loc="best");fig.text(.12,.025,"Pareto checks maximize recall and precision, minimize amplification. This synthetic frontier is not a production optimum.",fontsize=10)
        self.png(NAMES["tradeoffs"],fig)
        plot=go.Figure()
        for i,(strategy,group) in enumerate(frame.groupby("strategy",sort=False)):
            custom=group.astype(object).where(group.notna(),None).to_dict("records")
            plot.add_trace(go.Scatter3d(x=group.mean_evidence_recall,y=group.mean_context_precision,z=group.index_amplification,mode="markers",name=strategy,
                           marker=dict(size=4+np.sqrt(group.index_chunks)/2,color=TOPIC_COLORS[i%len(TOPIC_COLORS)],symbol=["diamond" if b else "circle" for b in group.pareto]),
                           text=[html.escape(json.dumps(c)) for c in custom],hovertemplate="%{text}<extra></extra>"))
        plot.update_layout(title="12 | Executed quality-cost surface — diamonds are Pareto non-dominated<br><sup>Maximize recall and precision; minimize indexed-word amplification. No latency measured.</sup>",scene=dict(xaxis_title="Evidence recall",yaxis_title="Context precision",zaxis_title="Index amplification"),height=850)
        self.html(NAMES["tradeoffs"],plot)

    def pipeline(self):
        child=self.filtered_eval(strategy="parent-child",size=8,parent_size=96,top_k=1,budget=96)
        stages=["Original document","Parse supplied structure","Extract sections","Chunk children","Assign metadata",
                "Generate child vectors","Build in-memory index","Generate query vector","Filter eligible children",
                "Search cosine neighbors","Select child","Resolve and expand parent","Deduplicate parent IDs",
                "Enforce context budget","Final evidence context"]
        units=[[],[],[],child["chunks"],child["chunks"],child["chunks"],child["chunks"],[],[],
               child["hits"],child["hits"],child["candidates"],child["unique"],child["selected"],child["selected"]]
        vectors=self.lab.representation.encode([c.text for c in child["chunks"]])
        def draw(fig,index):
            axes=fig.subplots(2,1,gridspec_kw={"height_ratios":[1.2,1]})
            ax=axes[0];ax.axis("off")
            for j,name in enumerate(stages):
                col,row=j%5,j//5;x=.02+col*.2;y=.9-row*.32
                ax.text(x,y,textwrap.fill(name,18),ha="left",va="top",fontsize=10,
                        bbox=dict(boxstyle="round,pad=.5",fc=COLORS["chunk"] if j==index else "#E1E8EF",ec="none"),color="white" if j==index else COLORS["ink"])
            current=units[index]
            detail=f"Corpus {len(self.lab.documents)} documents; children {len(child['chunks'])}; matrix {vectors.shape}\n"
            detail+=f"Eligible candidates {child['candidate_count']}; child-only {child['retrieval_metrics']['evidence_recall']:.3f} recall\n"
            detail+=metric_label(current,self.gold)
            text_rows(axes[1],current,maximum=2,title=detail)
            fig.suptitle(f"13 | {index+1:02d}/{len(stages)} — {stages[index]}",x=.04,ha="left",fontsize=18)
            fig.text(.07,.07,"Final context is an LLM input candidate. No generator, answer-quality evaluation or hallucination measurement is executed.",fontsize=10)
        self.gif(NAMES["pipeline"],list(range(len(stages))),draw)

    def finish(self):
        metadata=core.run_metadata(self.lab)
        metadata.update(quick=self.quick,configuration=dict(top_k=3,context_body_words=160,
                        default_filters={"version":"v2","access_group":"public"}),measurements=self.measurements,
                        source_sha256={name:core.sha256((core.TOPIC/name).read_bytes()).hexdigest()
                                       for name in ("chunking_lab.py","visualize_chunking.py","example.py","from_scratch.py")})
        metadata["visual_configuration"] = {
            "01": {"size_overlap_pairs": [[24,0],[8,0],[8,2],[8,6]], "source": "20-word rule/exception excerpt"},
            "02": {"window_sizes": [8,32,128], "structure_cap":64, "top_k":1, "budget":160},
            "03": {"cap_words":32, "document":"penalties"},
            "04": {"fixed_thresholds":[.25,.45,.65,.85,.95],"percentiles":[50,75,90],"cap":64,"minimum":8,"window":1,"html_windows":[1,2,3]},
            "05": {"window_sizes":[16,64,256],"semantic_cap":64,"structural_cap":64,"joint_pca":True,"filters":None},
            "06": {"addition_steps":4,"query":"rule-exception","shared_pca_components":2},
            "07": {"child_words":8,"parent_words":96,"top_k":2,"budget":96},
            "08": {"child_words":24,"parent_words":128,"top_k":3,"budget":160,"staged_filters":True},
            "09": {"size":16,"overlap":8,"parent_words":96,"top_k":4,"budget":96},
            "10_12": {"sizes":[16,32,64,128,256],"requested_overlap_ratios":[0,.1,.2,.3,.5],"top_k":3,"budget":160},
            "11": {"lengths":[300,1600,10000],"sizes":[32,128,256],"dense_dimension_estimate":384},
            "13": {"child_words":8,"parent_words":96,"top_k":1,"budget":96},
        }
        manifest=[]
        for path in sorted(self.output.rglob("*")):
            if path.is_file():manifest.append(dict(path=path.relative_to(self.output).as_posix(),bytes=path.stat().st_size,sha256=core.sha256(path.read_bytes()).hexdigest()))
        metadata["artifacts"]=manifest
        core.write_json(self.path("results","run_record.json"),metadata)
        links="".join(f'<li><a href="{p.relative_to(self.output).as_posix()}">{html.escape(p.name)}</a></li>' for p in self.files)
        (self.output/"index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 82 visual laboratory</title><h1>Day 82 — synthetic chunking laboratory</h1><p>Actual calculated diagnostics; author interpretation review required. Full configuration and corpus are in results/run_record.json.</p><ul>'+links+'</ul></html>',encoding="utf-8")
        print("Run record:",self.path("results","run_record.json"),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--animation",choices=NAMES)
    parser.add_argument("--embedding",choices=("tfidf","dense"),default="tfidf")
    parser.add_argument("--experiments",action="store_true",help="Run and save the 29 measured configurations without requiring rendering")
    parser.add_argument("--quick",action="store_true",help="Lower raster DPI; same corpus, measurements and numerical policies")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--model-cache",type=Path,default=core.DEFAULT_CACHE)
    parser.add_argument("--prepare-model",action="store_true",help="Explicit first download; ordinary runs remain local-only")
    parser.add_argument("--show",action="store_true",help="Open the generated local gallery in the default browser")
    args=parser.parse_args()
    try:
        if args.prepare_model:
            try:from huggingface_hub import snapshot_download
            except ImportError as error:raise RuntimeError('Install python -m pip install -e ".[dev,embeddings]"') from error
            print(snapshot_download(core.MODEL_ID,revision=core.MODEL_REVISION,cache_dir=args.model_cache,token=False,
                                    allow_patterns=list(core.MODEL_FILES)))
            return
        stamp=datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
        output=args.output_dir or core.TOPIC/"visualizations"/stamp
        suite=VisualLab(output,args.quick,args.embedding,args.model_cache)
        if args.experiments:suite.ensure_experiments()
        keys=list(NAMES) if args.all or not (args.animation or args.experiments) else ([args.animation] if args.animation else [])
        methods=dict(zip(NAMES,(suite.sliding_window,suite.granularity,suite.hierarchy,suite.semantic_boundaries,
                                suite.embedding_space,suite.dilution,suite.parent_child,suite.metadata,
                                suite.evidence_coverage,suite.heatmaps,suite.amplification,suite.tradeoffs,suite.pipeline)))
        for key in keys:
            print("Generating",key,"with",args.embedding,flush=True);methods[key]()
        suite.finish()
        print("Limitations: synthetic templated data; word budgets; approximate projections; no LLM, latency or production claims.")
        if args.show:webbrowser.open((output/"index.html").resolve().as_uri())
    except (ValueError,RuntimeError,OSError) as error:
        parser.exit(2,f"error: {error}\n")


if __name__=="__main__":
    main()
