"""Bounded scientific exports and an offline Plotly gallery for all ten groups."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from lab_core import (Settings, bm25_components, eligible_mask, identifier_tokens,
                      retrieve, term_factor)
from from_scratch import reciprocal_rank_fusion, tokenize


BLUE, ORANGE, PURPLE, GREEN, GRAY, RED = "#2563eb", "#df861f", "#8052ad", "#23815c", "#a6adb5", "#ce3d42"
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .16,
         "figure.facecolor": "white", "axes.facecolor": "#f8fafc"}


def save(fig, output, name):
    fig.tight_layout(rect=(0, .04, 1, .96))
    fig.text(.015, .012, "Day 83 · synthetic fixture / educational calculation · author interpretation review required", fontsize=8, color="#526072")
    fig.savefig(output / name, dpi=115, facecolor="white")
    plt.close(fig)


def animate(output, name, draw, *, quick=False):
    fig = plt.figure(figsize=(10, 5.5), dpi=90)
    frames = 12 if quick else 30

    def update(frame):
        fig.clear()
        draw(fig, frame / (frames - 1))
        fig.text(.015, .012, "Synthetic data · actual model scores where shown · author review required", fontsize=8)
        fig.subplots_adjust(left=.11, right=.96, bottom=.15, top=.85, wspace=.55)

    animation = FuncAnimation(fig, update, frames=frames, interval=160, repeat=True)
    animation.save(output / name, writer=PillowWriter(fps=6))
    plt.close(fig)


def rankings(ax, result, documents, values, title, color=BLUE, count=8):
    ids = [doc["document_id"] for doc in documents]
    ranked = result["candidates"][:count]
    positions = [ids.index(doc_id) for doc_id in ranked]
    ax.barh(range(len(ranked)), np.asarray(values)[positions], color=color)
    ax.set_yticks(range(len(ranked)), [f"{doc_id} · grade {result['_query']['qrels'].get(doc_id,0)}" for doc_id in ranked])
    ax.invert_yaxis()
    ax.set_title(title)


def write_gallery(data, output, initial):
    controls = []
    options = [("module", "Visual module", [(v, v.title()) for v in ("dense", "sparse", "bm25", "comparison", "hybrid", "rrf", "filtering", "starvation", "evaluation", "pipeline")]),
               ("query", "Evaluation query", []),
               ("strategy", "Retrieval strategy", [(v,v) for v in ("dense", "sparse", "weighted", "rrf")]),
               ("mode", "Filtering strategy", [("pre","Pre-filter"),("post","Post-filter")]),
               *[(key,label,[]) for key,label in (("tenant_id","Tenant"),("jurisdiction","Jurisdiction"),("document_type","Document type"),("status","Status"))],
               ("probability", "Simulation probability p", [(str(p),str(p)) for p in (.05,.1,.25,.5,.8)])]
    for key,label,values in options:
        controls.append(f'<label>{label}<select id="{key}">'+''.join(f'<option value="{value}">{text}</option>' for value,text in values)+'</select></label>')
    for key,label,lo,hi,step,value in (("topk","Final top-K",1,20,1,data["defaults"]["top_k"]),("depth","Candidate depth L",1,100,1,data["defaults"]["candidate_k"]),("k1","BM25 k1",.2,3,.1,1.5),("b","BM25 b",0,1,.05,.75),("alpha","Hybrid alpha",0,1,.05,.5),("c","RRF constant c",1,100,1,60)):
        controls.append(f'<label>{label} <output id="{key}Value">{value}</output><input id="{key}" aria-label="{label}" type="range" min="{lo}" max="{hi}" step="{step}" value="{value}"></label>')
    for key,label,value in (("year_min","Minimum year",2020),("year_max","Maximum year",2029)):
        controls.append(f'<label>{label}<input id="{key}" type="number" min="2020" max="2029" value="{value}"></label>')
    js = (Path(__file__).parent / "lab_ui.js").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 83 · Retrieval laboratory</title>
<style>body{font:15px Arial,sans-serif;color:#223248;background:#edf2f7;margin:0}header,main{max-width:1480px;margin:auto;padding:20px}header{background:#142b48;color:white}h1{margin:0 0 10px}h2{font-size:20px}.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;background:white;padding:16px;border-radius:10px}label{font-size:13px;font-weight:bold}select,input{display:block;max-width:100%;width:100%;margin-top:8px}input[type=number]{width:90%}output{float:right}#plot,#secondary{background:white;margin-top:18px;min-height:520px}.note,#formula,#metrics{background:white;border-left:4px solid #8052ad;padding:14px;margin:15px 0;line-height:1.6}#metrics{border-color:#22845a;font-weight:bold}table{width:100%;border-collapse:collapse;background:white;font-size:12px}th,td{text-align:left;padding:10px;border-bottom:1px solid #ccd6df}#error{color:#a11}.table-wrap{overflow:auto}footer{padding:20px;color:#536176}a{color:inherit}@media(max-width:700px){main{padding:8px}}</style></head><body><header><h1>Day 83 · Retrieval Strategies</h1><p>Constrained ranking · lexical evidence · dense geometry · fusion</p><p>100 fictional documents · real local encoder · exact original-space search · no LLM · author review required</p></header><main>
<div class="controls">__CONTROLS__</div><p id="error" role="alert"></p><div id="metrics" aria-live="polite"></div><p class="note" id="explanation"></p><div id="formula"></div><p id="detail"></p><div id="plot"></div><div id="secondary"></div><h2>Current final eligible results</h2><p>Metrics follow the global strategy controls. Module-specific charts explain their named mechanism; the measured evaluation panel is a frozen run, independent of interactive changes.</p><div class="table-wrap"><table><thead><tr><th>Rank</th><th>Document</th><th>Text</th><th>Metadata</th><th>Raw cosine</th><th>Raw BM25</th><th>Norm dense</th><th>Norm sparse</th><th>Grade</th></tr></thead><tbody id="ranking"></tbody></table></div><footer>PCA distorts geometry. Normalized scores are not probabilities. Reranking and generation remain conceptual. Mandatory query constraints override conflicting UI document-type selections.</footer></main><script>__PLOTLY__</script><script>const DATA=__DATA__;const INITIAL_MODULE=__INITIAL__;</script><script>__LOGIC__</script></body></html>'''
    html = html.replace("__CONTROLS__", ''.join(controls)).replace("__PLOTLY__",get_plotlyjs()).replace("__DATA__",payload).replace("__INITIAL__",json.dumps(initial)).replace("__LOGIC__",js)
    (output / "index.html").write_text(html, encoding="utf-8")


def render(data, output, modules, *, quick=False, gifs=True):
    plt.rcParams.update(STYLE)
    docs, queries = data["documents"], data["queries"]
    dense = np.asarray(data["dense"])
    settings = Settings(**data["defaults"])
    q_index = 0
    query = queries[q_index]
    base = retrieve(docs, query, dense[q_index], "rrf", settings)
    base["_query"] = query
    ids = [doc["document_id"] for doc in docs]
    eligible = np.array(base["mask"])
    points = np.asarray(data["projection"])
    qpoint = data["query_projection"][q_index]
    write_gallery(data, output, modules[0])
    for module in modules:
        print("Rendering:", module, flush=True)
        if module == "dense":
            result = retrieve(docs, query, dense[0], "dense", settings)
            result["_query"] = query
            fig,ax=plt.subplots(figsize=(10,5));rankings(ax,result,docs,dense[0],"Original-space dense cosine · Q01")
            ax.set_xlabel("Cosine similarity · not relevance probability")
            save(fig,output,"01_dense_similarity_scores.png")
            def draw(fig,t):
                ax=fig.add_subplot(121,projection="3d");right=fig.add_subplot(122)
                ax.scatter(*points.T,c=np.repeat(np.arange(10),10),cmap="tab10",s=12,alpha=.45)
                stage=min(4,int(t*5));top=result["ranking"]
                if stage>=1:ax.scatter(*qpoint,c=RED,s=130,marker="*",label="Query")
                if stage>=2:
                    shown=top[:max(1,int((stage-1)/3*len(top)))];idx=[ids.index(v) for v in shown]
                    ax.scatter(*points[idx].T,c=BLUE,s=55)
                    for i in idx:ax.plot([qpoint[0],points[i,0]],[qpoint[1],points[i,1]],[qpoint[2],points[i,2]],c=BLUE,alpha=.7)
                ax.set(xlabel="PC1",ylabel="PC2",zlabel="PC3",title="Document-fit PCA · distorted geometry")
                ax.view_init(22,35)
                rankings(right,result,docs,dense[0],"Original-space ranking",count=5)
                right.set_xlim(0,1)
                fig.suptitle(["1 · Document collection","2 · Query projected using fixed PCA","3 · Calculate original-space cosine","4 · Admit eligible nearest candidates","5 · Final eligible dense ranking"][stage])
            if gifs:animate(output,"01_dense_retrieval.gif",draw,quick=quick)
        elif module == "sparse":
            matrix=np.asarray(data["counts"]);vocab=data["vocabulary"]
            terms=[term for term in ("appeal","fine","sanction","err","417","encoding","database","habitat","invoice") if term in vocab]
            columns=[vocab.index(term) for term in terms];rows=[20,21,22,40,70,71,72,80,90]
            fig,axs=plt.subplots(1,2,figsize=(12,5))
            for ax,values,title in zip(axs,[(matrix>0).astype(int),matrix],["Binary occurrence","Raw term frequency"]):
                image=ax.imshow(values[np.ix_(rows,columns)],aspect="auto",cmap="Oranges");fig.colorbar(image,ax=ax)
                ax.set(xticks=range(len(terms)),xticklabels=terms,yticks=range(len(rows)),yticklabels=[ids[i] for i in rows],title=title)
                ax.tick_params(axis="x",rotation=45)
            save(fig,output,"02_sparse_representation.png")
            idf=np.log((1+len(docs))/(1+(matrix>0).sum(axis=0)))+1
            tfidf=matrix*idf;tfidf/=np.maximum(np.linalg.norm(tfidf,axis=1,keepdims=True),1e-12)
            fig,ax=plt.subplots(figsize=(10,5));image=ax.imshow(tfidf[np.ix_(rows,columns)],aspect="auto",cmap="Blues");fig.colorbar(image,ax=ax,label="L2-normalized TF-IDF")
            ax.set(xticks=range(len(terms)),xticklabels=terms,yticks=range(len(rows)),yticklabels=[ids[i] for i in rows],title="TF-IDF · smoothed sklearn convention, not BM25 IDF")
            save(fig,output,"02_tfidf_heatmap.png")
            fig,axs=plt.subplots(1,2,figsize=(11,4));order=np.argsort(idf)[-15:];axs[0].barh(np.array(vocab)[order],idf[order],color=ORANGE);axs[0].set_title("Vocabulary IDF · smoothed TF-IDF")
            axs[1].axis("off");axs[1].text(0,.95,"Identifier analysis\n\nBasic: "+" | ".join(tokenize("ERR-417"))+"\nPreserved: "+" | ".join(identifier_tokens("ERR-417"))+"\n\nWeak lexical overlap, same intent:\n"+docs[20]["text"]+"\n\n"+docs[21]["text"],va="top",wrap=True,fontsize=10)
            save(fig,output,"02_identifier_and_idf.png")
            def draw(fig,t):
                ax=fig.add_subplot(111);ax.axis("off");stage=min(6,int(t*7));q=queries[1];terms=sorted(set(tokenize(q["text"])));postings={term:[d["document_id"] for d in docs if term in tokenize(d["text"])] for term in terms}
                ax.text(.02,.92,["1 · Tokenize documents","2 · Form vocabulary","3 · Highlight query terms","4 · Activate posting lists","5 · Union candidates","6 · Calculate BM25","7 · Rank eligible candidates"][stage],fontsize=19,color=ORANGE)
                lines=["Query: ERR-417","Basic tokenizer: "+" | ".join(terms),"Identifier-preserving: err-417"]
                if stage>=3:lines += [f"{term} → {', '.join(values[:12])}" for term,values in postings.items()]
                if stage>=5:
                    r=retrieve(docs,q,dense[1],"sparse",settings);lines += ["BM25 positive candidates: "+", ".join(r["candidates"][:10]),"Final IDs: "+", ".join(r["ranking"])]
                ax.text(.02,.72,"\n\n".join(lines),va="top",fontsize=12)
            if gifs:animate(output,"02_inverted_index.gif",draw,quick=quick)
            def heatmap_draw(fig,t):
                stage=min(3,int(t*4));ax=fig.add_subplot(111)
                active_terms=set(tokenize(queries[1]["text"]))
                values=[(matrix>0).astype(float),matrix,tfidf,matrix*(np.array([term in active_terms for term in vocab])[None,:])][stage]
                image=ax.imshow(values[np.ix_(rows,columns)],aspect="auto",cmap="Oranges" if stage!=2 else "Blues")
                fig.colorbar(image,ax=ax)
                ax.set(xticks=range(len(terms)),xticklabels=terms,yticks=range(len(rows)),yticklabels=[ids[i] for i in rows],title=["Binary sparse occurrence","Raw term-frequency vectors","Smoothed normalized TF-IDF","ERR-417 query columns activate postings"][stage])
            if gifs:animate(output,"02_sparse_retrieval.gif",heatmap_draw,quick=quick)
        elif module == "bm25":
            fig,ax=plt.subplots(figsize=(10,5));f=np.linspace(0,30,250)
            for k1 in (.2,.5,1.2,1.5,3):
                line,=ax.plot(f,term_factor(f,1,k1,0),label=f"k1={k1}");ax.axhline(k1+1,color=line.get_color(),ls=":",alpha=.5)
            ax.plot(f,f,color=GRAY,ls="--",label="Linear TF");ax.set(xlim=(0,30),ylim=(0,5),xlabel="Raw term frequency",ylabel="TF factor · IDF excluded",title="BM25 saturation · dotted asymptotes k1 + 1; linear TF clipped at 5");ax.legend(ncol=3)
            save(fig,output,"03_bm25_saturation.png")
            fig,ax=plt.subplots(figsize=(10,5));ratio=np.linspace(.1,5,200)
            for b in (0,.25,.75,1):ax.plot(ratio,term_factor(3,ratio,1.5,b),label=f"b={b}")
            ax.set(xlabel="Document length / mean document length",ylabel="TF factor at frequency=3",title="Identical term frequency · different lengths");ax.legend()
            save(fig,output,"03_bm25_length_normalization.png")
            fig,axs=plt.subplots(1,2,figsize=(12,4.8))
            for k1 in (.2,.5,1.2,1.5,3):
                line,=axs[0].plot(f,term_factor(f,1,k1,0),label=f"k1={k1}")
                axs[0].axhline(k1+1,color=line.get_color(),ls=":",alpha=.5)
            axs[0].set(xlabel="Term frequency",ylabel="TF factor",title="Saturation · asymptotes k1 + 1",ylim=(0,4.3));axs[0].legend(fontsize=8)
            for b in (0,.25,.75,1):axs[1].plot(ratio,term_factor(3,ratio,1.5,b),label=f"b={b}")
            axs[1].set(xlabel="Length / mean length",ylabel="TF factor · fixed frequency 3",title="Length normalization · IDF excluded");axs[1].legend(fontsize=8)
            save(fig,output,"03_bm25_foundations.png")
            fig,ax=plt.subplots(figsize=(10,5));df=np.arange(1,101);ax.plot(df,np.log1p((100-df+.5)/(df+.5)),color=ORANGE)
            for value,label in ((2,"Rare identifier"),(30,"Domain term"),(95,"Common term")):ax.scatter(value,np.log1p((100-value+.5)/(value+.5)),s=60);ax.annotate(label,(value,np.log1p((100-value+.5)/(value+.5))),xytext=(10,12),textcoords="offset points")
            ax.set(xlabel="Document frequency",ylabel="Positive BM25 IDF",title="Term rarity · fixed corpus N=100")
            save(fig,output,"03_bm25_idf.png")
            components=bm25_components(query["text"],[doc["text"] for doc in docs]);chosen=[ids.index(v) for v in base["candidates"][:7]]
            def draw(fig,t):
                ax=fig.add_subplot(111);bottom=np.zeros(len(chosen));terms=list(components);visible=max(1,int(t*len(terms))+1)
                for term in terms[:visible]:
                    values=components[term][chosen];ax.barh([ids[i] for i in chosen],values,left=bottom,label=term);bottom+=values
                maximum = max(1, float(np.array(list(components.values())).sum(axis=0).max()))
                ax.set(xlim=(0,maximum),xlabel="Additive BM25 contribution",title=f"Each query term adds a score · {min(visible,len(terms))}/{len(terms)} terms");ax.legend(loc="lower right")
            if gifs:animate(output,"03_bm25_scoring.gif",draw,quick=quick)
        elif module == "comparison":
            fig,axs=plt.subplots(1,2,figsize=(12,5))
            for ax,strategy,color in zip(axs,("dense","sparse"),(BLUE,ORANGE)):
                r=retrieve(docs,query,dense[0],strategy,settings);r["_query"]=query
                rankings(ax,r,docs,r["raw_dense"] if strategy=="dense" else r["raw_sparse"],strategy.upper(),color)
            save(fig,output,"04_ranking_comparison.png")
            def draw(fig,t):
                qi=min(len(queries)-1,int(t*len(queries)));r=retrieve(docs,queries[qi],dense[qi],"rrf",settings)
                ax=fig.add_subplot(111);colors=[GREEN if queries[qi]["qrels"].get(doc["document_id"],0)>0 else GRAY for doc in docs]
                ax.scatter(r["normalized_sparse"],r["normalized_dense"],c=colors,s=35,alpha=.7);ax.set(xlim=(-.2,1.5),ylim=(-.2,1.5),xlabel="Min-max BM25 · eligible population",ylabel="Min-max cosine · eligible population",title=queries[qi]["query_id"]+" · "+queries[qi]["text"])
            if gifs:animate(output,"04_dense_vs_sparse.gif",draw,quick=quick)
        elif module == "hybrid":
            fig,ax=plt.subplots(figsize=(10,5));alphas=np.linspace(0,1,101)
            for i in [ids.index(v) for v in base["candidates"][:10]]:ax.plot(alphas,alphas*np.array(base["normalized_dense"])[i]+(1-alphas)*np.array(base["normalized_sparse"])[i],label=ids[i])
            ax.set(xlabel="Alpha",ylabel="Weighted normalized score",title="Candidate crossover points · lines cross when order changes");ax.legend(ncol=2)
            save(fig,output,"05_fusion_sensitivity.png")
            # Keep a fixed union and interpolate positions between alpha knots.
            dn=np.asarray(base["normalized_dense"]);sn=np.asarray(base["normalized_sparse"])
            candidates=[ids.index(v) for v in base["candidates"][:10]];knots=np.linspace(0,1,9)
            positions=np.array([np.argsort(np.argsort(-(a*dn[candidates]+(1-a)*sn[candidates]),kind="stable"),kind="stable") for a in knots])
            def draw(fig,t):
                ax=fig.add_subplot(111);values=t*dn[candidates]+(1-t)*sn[candidates]
                y=np.array([np.interp(t,knots,positions[:,j]) for j in range(len(candidates))])
                ax.barh(y,t*dn[candidates],color=BLUE,label="α × dense");ax.barh(y,(1-t)*sn[candidates],left=t*dn[candidates],color=ORANGE,label="(1−α) × sparse")
                for j,i in enumerate(candidates):ax.text(values[j]+.01,y[j],ids[i],va="center",fontsize=10)
                ax.set(xlim=(0,1.2),ylim=(len(candidates),-1),xlabel="Weighted score · normalized on eligible documents",title=f"Rank motion under α={t:.2f} · fixed 10-ID inspection subset",yticks=[]);ax.legend(loc="lower right")
            if gifs:animate(output,"05_hybrid_ranking_animation.gif",draw,quick=quick)
        elif module == "rrf":
            fig,ax=plt.subplots(figsize=(10,5));ranks=np.arange(1,51)
            for c in (1,10,30,60,100):ax.plot(ranks,1/(c+ranks),label=f"c={c}")
            ax.set(xlabel="One-based rank",ylabel="Reciprocal contribution",title="RRF smoothing · absent documents contribute zero");ax.legend()
            save(fig,output,"06_rrf_rank_contribution.png")
            fig,ax=plt.subplots(figsize=(10,5))
            rrf=retrieve(docs,query,dense[0],"rrf",settings);weighted=retrieve(docs,query,dense[0],"weighted",settings)
            for n,(name,r) in enumerate((("RRF",rrf),("Weighted",weighted))):ax.bar(np.arange(3)+n*.35,[r["metrics"][key] for key in ("precision_at_k","recall_at_k","ndcg_at_k")],width=.35,label=name)
            ax.set(xticks=np.arange(3)+.175,xticklabels=["P@k","R@k","nDCG@k"],ylim=(0,1.1),title="Q01 · same candidate budget, different fusion rules");ax.legend()
            save(fig,output,"06_rrf_vs_weighted_fusion.png")
            case_lists=[["A","B","NOISE","C"],["NOISE","B","D","A"]]
            case_scores=reciprocal_rank_fusion(case_lists,c=60)
            fig,ax=plt.subplots(figsize=(10,5))
            case_ids=[doc_id for doc_id,_ in case_scores]
            contributions=[[1/(60+ranking.index(doc_id)+1) if doc_id in ranking else 0 for doc_id in case_ids] for ranking in case_lists]
            ax.barh(case_ids,contributions[0],color=BLUE,label="Dense");ax.barh(case_ids,contributions[1],left=contributions[0],color=ORANGE,label="Sparse");ax.invert_yaxis()
            ax.set(xlabel="RRF contribution",title="Constructed rank control · NOISE is irrelevant despite agreement")
            ax.text(.99,.08,"Dense: A, B, NOISE, C\nSparse: NOISE, B, D, A\nA: first / fourth · C,D: one branch only",transform=ax.transAxes,ha="right",fontsize=10);ax.legend(loc="lower left")
            save(fig,output,"06_rrf_cases.png")
            def draw(fig,t):
                stage=min(5,int(t*6));ax=fig.add_subplot(111);ranked=rrf["candidates"][:8];left=[];right=[]
                for doc_id in ranked:
                    dl=rrf["dense_list"];sl=rrf["sparse_list"]
                    left.append(1/(settings.c+dl.index(doc_id)+1) if doc_id in dl and stage>=3 else 0)
                    right.append(1/(settings.c+sl.index(doc_id)+1) if doc_id in sl and stage>=4 else 0)
                ax.barh(ranked,left,color=BLUE,label="Dense rank");ax.barh(ranked,right,left=left,color=ORANGE,label="Sparse rank");ax.set(xlim=(0,.035),title=["1 · Dense ranking: "+", ".join(rrf["dense_list"][:5]),"2 · Sparse ranking: "+", ".join(rrf["sparse_list"][:5]),"3 · Deduplicate IDs in union","4 · Compute dense contributions","5 · Add sparse contributions","6 · Final RRF order; absence = zero"][stage],xlabel="1/(60+rank) contributions");ax.legend()
                ax.invert_yaxis()
            if gifs:animate(output,"06_rrf_ranking_flow.gif",draw,quick=quick)
        elif module == "filtering":
            demo_filters={"year_min":2024}
            pre=retrieve(docs,query,dense[0],"hybrid-pre",settings,demo_filters);post=retrieve(docs,query,dense[0],"hybrid-post",settings,demo_filters)
            fig,ax=plt.subplots(figsize=(10,5));ax.bar(["Pre-filter","Post-filter"],[len(pre["ranking"]),len(post["ranking"])],color=[GREEN,GRAY]);ax.axhline(settings.top_k,c=RED,ls="--",label="Requested K");ax.set(ylabel="Returned eligible documents",title="Same scores and depth · active alpha / region-a / year ≥ 2024");ax.legend()
            save(fig,output,"07_filtered_ranking.png")
            def draw(fig,t):
                depth=max(1,round(1+t*24));config=replace(settings,candidate_k=depth);pre=retrieve(docs,query,dense[0],"hybrid-pre",config,demo_filters);post=retrieve(docs,query,dense[0],"hybrid-post",config,demo_filters)
                ax=fig.add_subplot(111);ax.barh(["Pre-filter","Post-filter"],[len(pre["ranking"]),len(post["ranking"])],color=[GREEN,GRAY]);ax.set(xlim=(0,settings.top_k+1),xlabel="Final eligible results",title=f"Year ≥ 2024 · candidate depth L={depth}, final K={settings.top_k} · fixed scores")
                for y,r in enumerate((pre,post)):ax.text(.1,y,", ".join(r["ranking"]),va="center",fontsize=11,color="#111")
            if gifs:animate(output,"07_pre_vs_post_filtering.gif",draw,quick=quick)
        elif module == "starvation":
            rows=pd.DataFrame(data["starvation"])
            for metric,name,title in (("expected","08_candidate_starvation_heatmap.png","Analytical E[eligible count] = Lp"),("theory_success","08_filter_success_probability.png","Analytical P(Binomial(L,p) ≥ K) · independence assumption")):
                matrix=rows.pivot(index="p",columns="budget",values=metric)
                fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(matrix,origin="lower",aspect="auto",cmap="viridis");fig.colorbar(im,ax=ax)
                ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,yticks=range(len(matrix.index)),yticklabels=matrix.index,xlabel="Candidate budget L",ylabel="Eligibility probability p",title=title)
                for y in range(matrix.shape[0]):
                    for x in range(matrix.shape[1]):ax.text(x,y,f"{matrix.iloc[y,x]:.2f}",ha="center",va="center",color="white" if matrix.iloc[y,x]<matrix.values.max()*.6 else "black")
                save(fig,output,name)
            def draw(fig,t):
                p=[.05,.1,.25,.5,.8][min(4,int(t*5))];group=rows[rows.p==p];ax=fig.add_subplot(111)
                ax.plot(group.budget,group.theory_success,label="Independent binomial",color=BLUE);ax.errorbar(group.budget,group.observed_success,yerr=1.96*group.mc_se,fmt="o",label="Independent MC ±1.96 SE",c=GREEN);ax.plot(group.budget,group.correlated_success,"s-",label="Rank-correlated MC",c=ORANGE)
                ax.set(xlim=(0,85),ylim=(-.05,1.05),xlabel="Candidate budget L",ylabel="P(at least K eligible)",title=f"Actual seeded simulation · p={p}, K={settings.top_k}, trials={int(group.iloc[0].trials)}");ax.legend()
            if gifs:animate(output,"08_filtering_simulation.gif",draw,quick=quick)
        elif module == "evaluation":
            frame=pd.DataFrame(data["evaluation"]);answerable=frame[(frame.split=="held-out")&(frame.relevant_count>0)]
            summary=answerable.groupby("strategy",sort=False)[["precision_at_k","recall_at_k","hit_at_k","rr_at_k","ndcg_at_k","candidate_coverage"]].mean()
            fig,ax=plt.subplots(figsize=(12,5));summary.plot.bar(ax=ax,color=[BLUE,ORANGE,GREEN,PURPLE,"#b35079","#6795a7"]);ax.set(ylim=(0,1.15),ylabel="Mean across five answerable reserved queries",xlabel="Strategy",title="Measured synthetic evaluation · development-selected fusion parameters");ax.tick_params(axis="x",rotation=0);ax.legend(fontsize=8,ncol=3)
            save(fig,output,"09_retrieval_evaluation.png")
            matrix=frame[frame.split=="held-out"].pivot(index="query_id",columns="strategy",values="recall_at_k")
            fig,ax=plt.subplots(figsize=(11,5));im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap="viridis",aspect="auto");fig.colorbar(im,ax=ax,label="Recall@k");ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,yticks=range(len(matrix.index)),yticklabels=matrix.index,title="Query-strategy recall · unsupported query blank")
            save(fig,output,"09_query_strategy_heatmap.png")
            sensitivity=pd.DataFrame(data["sensitivities"])
            for axis,name,title in (("top_k","09_recall_at_k.png","Held-out Recall@K · fusion parameters frozen"),("candidate_k","09_candidate_depth.png","Held-out candidate-depth sensitivity"),("alpha","09_fusion_weight.png","Held-out alpha diagnostic · not parameter selection")):
                group=sensitivity[(sensitivity.axis==axis)&(sensitivity.relevant_count>0)].groupby(["strategy","value"]).recall_at_k.mean().unstack(0)
                fig,ax=plt.subplots(figsize=(10,5));group.plot(ax=ax,marker="o");ax.set(xlabel=axis,ylabel="Mean answerable Recall@K",ylim=(0,1.05),title=title)
                save(fig,output,name)
            fig,axs=plt.subplots(1,2,figsize=(12,5));latency=pd.DataFrame(data["latency"]);strategies=list(frame.strategy.unique())
            axs[0].boxplot([latency[latency.strategy==s].scored_pipeline_ms for s in strategies],tick_labels=strategies,showfliers=False);axs[0].tick_params(axis="x",rotation=25);axs[0].set(ylabel="Warm milliseconds",title="Cosine + BM25 + fusion + metrics; shared diagnostic path")
            axs[1].bar(["Model load","Embed 112 texts"],[data["record"]["model_loading_seconds"],data["record"]["embedding_generation_seconds"]],color=[GRAY,BLUE]);axs[1].set(ylabel="Seconds · single observed run",title="Separate loading and encoding · not warm query latency")
            save(fig,output,"09_latency_comparison.png")
        elif module == "pipeline":
            stages=["Query + trusted policy","Dense / sparse branches","Candidate ID union","Rank / score fusion","Rerank (conceptual)","Validate eligibility","Context ID assembly","LLM (conceptual)"]
            values=[query["query_id"],f"{len(base['dense_list'])} / {len(base['sparse_list'])}",str(len(set(base["dense_list"]+base["sparse_list"]))),str(len(base["candidates"])),"not executed",", ".join(base["ranking"]),", ".join(base["ranking"]),"not executed"]
            def draw(fig,t):
                ax=fig.add_subplot(111);ax.axis("off");active=min(7,int(t*8))
                for i,(name,value) in enumerate(zip(stages,values)):
                    x=.02+(i%4)*.25;y=.72-(i//4)*.48;color=GRAY if i in (4,7) else (PURPLE if i<=active else "#dae0e8")
                    ax.text(x,y,name+"\n\n"+value,fontsize=10,va="top",bbox={"boxstyle":"round,pad=.5","facecolor":color,"alpha":.25,"edgecolor":color})
                ax.set_title("Hybrid retrieval pipeline · actual IDs; downstream model stages conceptual",pad=30)
            fig=plt.figure(figsize=(12,5));draw(fig,1);save(fig,output,"10_hybrid_rag_architecture.png")
            if gifs:animate(output,"10_hybrid_rag_pipeline.gif",draw,quick=quick)
