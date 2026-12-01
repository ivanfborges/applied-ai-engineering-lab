"""Scientific PNG/GIF exports and standalone offline Plotly learning surfaces."""

from __future__ import annotations

import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from plotly.offline import get_plotlyjs

from from_scratch import minmax_scores, ranking_metrics
from lab_core import (METHODS, candidate_analysis, compress, metric_table, metrics,
                      mmr_trace, pairwise_loss, pareto_mask, ranking, serializable, whole_context)


COLORS = ["#8794a8", "#d59e36", "#3479b7", "#20a18c"]
GROUPS = {1: "similarity", 2: "architecture", 3: "attention", 4: "reranking", 5: "mmr",
          6: "mmr-math", 7: "candidates", 8: "metrics", 9: "compression", 10: "hard-negatives",
          11: "tradeoffs", 12: "pipeline"}
PNG_FILES = {
    1: ["01_similarity_vs_relevance.png", "01_score_disagreement.png"],
    3: ["03_token_attention_comparison.png"], 4: ["04_before_after_ranking.png"],
    5: ["05_mmr_lambda_comparison.png"], 6: ["06_mmr_parameter_sweep.png", "06_mmr_relevance_diversity.png"],
    7: ["07_candidate_pool_analysis.png"], 8: ["08_metrics_comparison.png"],
    9: ["09_evidence_preservation.png"], 10: ["10_hard_negative_comparison.png", "10_hard_negative_retrieval.png"],
    11: ["11_latency_vs_candidates.png", "11_batch_throughput.png", "11_quality_vs_candidates.png"]}
GIF_FILES = {2: "02_biencoder_vs_crossencoder.gif", 3: "03_attention_layers.gif",
             4: "04_reranking_animation.gif", 5: "05_mmr_selection_animation.gif",
             7: "07_candidate_recall_ceiling.gif", 8: "08_ranking_metrics_animation.gif",
             9: "09_contextual_compression.gif", 12: "12_end_to_end_rag_pipeline.gif"}
HTML_FILES = {
    1: ["01_embedding_space_3d.html"], 3: ["03_token_attention.html"],
    4: ["04_rank_transitions.html"], 5: ["05_mmr_3d_interactive.html"],
    6: ["06_mmr_score_vs_lambda.html", "06_mmr_objective_surface_3d.html"],
    7: ["07_recall_ceiling.html"], 8: ["08_evaluation_dashboard.html"],
    9: ["09_compression_interactive.html"], 10: ["10_query_document_heatmap.html", "10_pairwise_ranking_loss.html"],
    11: ["11_quality_latency_pareto.html", "11_compression_tradeoff.html"], 12: ["12_pipeline_comparison.html"]}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.facecolor": "#f4f7fb", "figure.facecolor": "white",
                         "axes.labelcolor": "#172b45", "text.color": "#172b45", "axes.titleweight": "bold"})


def sweep(data, depth, k):
    rows = []
    for weight in np.linspace(0, 1, 101):
        _, selected = ranking(data, 0, depth, k, float(weight), "cross_encoder_mmr")
        rows.append({"lambda": float(weight), **metrics(data, 0, selected, k)})
    return rows


def static_figure(data, group, config, variant=0):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    ax, bx = axes
    depth, k, weight = config["candidates"], config["top_k"], config["lambda_mult"]
    ids, selected = ranking(data, 0, depth, k, weight, "cross_encoder_mmr")
    docs = data["documents"]
    colors = [COLORS[int(g)] for g in data["grades"][0]]
    if group == 1:
        points = data["projection"]
        ax.scatter(points[:len(docs), 0], points[:len(docs), 1], c=colors, s=35)
        ax.scatter(*points[len(docs), :2], marker="*", color="#b14b78", s=170, label="query")
        for i in range(12):
            ax.annotate(docs[i]["id"], points[i, :2], fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax.set(xlabel="Embedding / projection x", ylabel="Embedding / projection y", title="Geometry does not certify usefulness")
        ax.legend()
        bx.scatter(data["retrieval"][0], data["scores"][0], c=colors)
        for i in (0, 2, 3, 5, 8):
            bx.annotate(docs[i]["id"], (data["retrieval"][0, i], data["scores"][0, i]), fontsize=8)
        bx.set(xlabel="Initial retrieval cosine", ylabel=data["score_label"], title="Initial similarity versus second-stage score")
        if variant:
            ax.clear()
            initial=np.argsort(-data["retrieval"][0],kind="stable")[:depth]
            final=initial[np.argsort(-data["scores"][0,initial],kind="stable")]
            delta=[i-int(np.where(final==di)[0][0]) for i,di in enumerate(initial)]
            ax.barh(range(len(initial)),delta,color=[colors[i] for i in initial])
            ax.set_yticks(range(len(initial)),[docs[i]["id"] for i in initial])
            ax.axvline(0,color="#172b45",linewidth=.8)
            ax.set(xlabel="Initial rank − reranked rank (positive = promotion)",title="Computed ranking disagreements")
            ax.invert_yaxis()
    elif group == 3:
        for axx, di in zip(axes, (0, 2)):
            attn = next(a for a in data["attentions"] if a["query_index"] == 0 and a["doc_index"] == di)
            z = np.asarray(attn["q_to_d"])[-1, 0]
            image = axx.imshow(z, aspect="auto", cmap="viridis", vmin=0)
            axx.set(title=f"{docs[di]['id']} · last layer, head 1", xlabel="Document token position", ylabel="Query token position")
            fig.colorbar(image, ax=axx, label="Attention weight / schematic weight")
    elif group == 4:
        after = ids[np.argsort(-data["scores"][0, ids], kind="stable")]
        for axx, order, values, label in ((ax, ids, data["retrieval"][0], "Initial retrieval cosine"),
                                          (bx, after, data["scores"][0], data["score_label"])):
            axx.barh(np.arange(len(order)), values[order], color=[colors[i] for i in order])
            axx.set_yticks(np.arange(len(order)), [docs[i]["id"] for i in order])
            axx.invert_yaxis()
            axx.set(xlabel=label, title=label)
    elif group == 5:
        selections = [ranking(data, 0, depth, k, weight, "cross_encoder_mmr")[1] for weight in (0,.25,.5,.75,1)]
        ax.imshow(np.array([[data["grades"][0,i] for i in chosen] for chosen in selections]),aspect="auto",vmin=0,vmax=3,cmap="YlGnBu")
        for row, chosen in enumerate(selections):
            for col, di in enumerate(chosen):
                ax.text(col,row,docs[di]["id"],ha="center",va="center",fontsize=8,color="white" if data["grades"][0,di]>=2 else "#172b45")
        ax.set_yticks(range(5),["λ=0","λ=.25","λ=.5","λ=.75","λ=1"])
        ax.set_xticks(range(k),range(1,k+1))
        ax.set(xlabel="Greedy selection step",title="Selected IDs; cell shade is fixture grade")
        rows = [metrics(data, 0, ranking(data, 0, depth, k, w, "cross_encoder_mmr")[1], k) for w in (0, .25, .5, .75, 1)]
        bx.plot([0, .25, .5, .75, 1], [r["mean_relevance"] for r in rows], "o-", label="Mean qrel / 3")
        bx.plot([0, .25, .5, .75, 1], [r["redundancy"] for r in rows], "s-", label="Mean cosine redundancy")
        bx.set(xlabel="Lambda", ylabel="Value", title="Relevance and redundancy are distinct")
        bx.legend()
    elif group == 6:
        rows = sweep(data, depth, k)
        x = [r["lambda"] for r in rows]
        for key in ("mean_relevance", "redundancy", "max_redundancy"):
            ax.plot(x, [r[key] for r in rows], label=key)
        ax.set(xlabel="Lambda", ylabel="Value", title="Full greedy paths need not be monotone")
        ax.legend(fontsize=8)
        if variant:
            points = bx.scatter([r["redundancy"] for r in rows], [r["mean_relevance"] for r in rows], c=x, cmap="viridis")
            fig.colorbar(points, ax=bx, label="Lambda")
            bx.set(xlabel="Mean pairwise cosine", ylabel="Mean qrel / 3", title="Relevance / diversity outcomes")
        else:
            for key in ("recall", "ndcg", "evidence_coverage"):
                bx.plot(x, [r[key] for r in rows], label=key)
            bx.plot(x, [r["categories"] / k for r in rows], label="distinct categories / k", linestyle="--")
            bx.set(xlabel="Lambda", ylabel="Metric", title="Qrels and evidence evaluate different goals")
            bx.legend(fontsize=8)
    elif group == 7:
        rows = candidate_analysis(data, k)
        for axx, query in zip(axes, ("deadline", "exception")):
            sub = rows[rows["query"] == query]
            for key in ("candidate_recall", "before", "after", "oracle"):
                axx.plot(sub["depth"], sub[key], "o-", label=key)
            axx.set(xlabel="Candidate pool K", ylabel="Recall", ylim=(0, 1.05), title=f"{query} · final k={k}")
            axx.legend(fontsize=8)
    elif group == 8:
        table = metric_table(data, depth, k, weight)
        means = table.groupby("method", sort=False).mean(numeric_only=True)
        for axx, keys in ((ax, ("precision", "recall", "rr", "ndcg")), (bx, ("evidence_coverage", "redundancy"))):
            x = np.arange(len(METHODS))
            for offset, key in enumerate(keys):
                axx.bar(x + offset * .17, means.loc[list(METHODS), key], .16, label="MRR" if key == "rr" else key)
            axx.set_xticks(x + .2, METHODS, rotation=20, ha="right")
            axx.set(ylabel="Mean over all four queries", title="Same queries, candidates and cutoff")
            axx.legend(fontsize=8)
    elif group == 9:
        for preserve, label in ((False, "naive sentences"), (True, "neighbor groups")):
            rows = [compress(data, 0, [0, 3, 6], budget, preserve) for budget in range(10, 131, 5)]
            ax.plot([r["compressed_size"] for r in rows], [r["evidence_retention"] for r in rows], "o-", label=label)
            bx.plot([r["compression_ratio"] for r in rows], [r["evidence_retention"] for r in rows], "o-", label=label)
        ax.set(xlabel=f"Retained {data['size_unit'].split(' (')[0]}", ylabel="Required-source interval retention", title="Shorter does not mean sufficient")
        bx.set(xlabel="1 − retained / original size", ylabel="Required-source interval retention", title="Compression and preservation")
        ax.legend(); bx.legend()
    elif group == 10:
        pairs = data["queries"][0]["pairs"]
        mapping = {d["id"]: i for i, d in enumerate(docs)}
        labels, positive, negative, deltas = [], [], [], []
        for qi, query in enumerate(data["queries"]):
            for pos, neg in query["pairs"]:
                deltas.append(data["scores"][qi, mapping[pos]] - data["scores"][qi, mapping[neg]])
        values = data["retrieval"] if variant else data["scores"]
        for pos, neg in pairs:
            labels.append(f"{pos} / {neg}")
            positive.append(values[0, mapping[pos]])
            negative.append(values[0, mapping[neg]])
        x = np.arange(len(labels))
        ax.bar(x - .18, positive, .35, label="positive")
        ax.bar(x + .18, negative, .35, label="hard negative")
        ax.set_xticks(x, labels, rotation=20)
        ax.set(ylabel="Initial retrieval cosine" if variant else data["score_label"], title="Controlled subtle differences")
        ax.legend()
        bx.hist(deltas, bins=8, color="#3479b7", edgecolor="white")
        bx.axvline(0, color="#bd4358", linestyle="--")
        bx.set(xlabel="Positive score − hard-negative score", ylabel="Pair count", title="All defined query/pair margins")
    elif group == 11:
        rows = data["benchmark"]
        means = rows.groupby(["depth", "batch"]).median(numeric_only=True).reset_index()
        for batch, sub in means.groupby("batch"):
            ax.plot(sub["depth"], sub["reranking_ms"], "o-", label=f"batch {batch}")
        ax.set(xlabel="Candidate pool K", ylabel="Warm reranking stage (ms)", title="Local measured time; loading excluded")
        ax.legend()
        for key in ("retrieval_ms", "mmr_ms", "compression_ms"):
            sub = means.groupby("depth")[key].median()
            bx.plot(sub.index, sub.values, "o-", label=key)
        bx.set(xlabel="Candidate pool K", ylabel="Warm stage latency (ms)", title="Separate stage measurements")
        bx.legend(fontsize=8)
        if variant == 1:
            bx.clear()
            for pool, sub in means.groupby("depth"):
                bx.plot(sub["batch"],sub["pairs_per_second"],"o-",label=f"K={pool}")
            bx.set(xlabel="Batch size",ylabel="Pairs / second",title="Neural throughput" if data["mode"]=="model" else "Array lookup throughput; NOT neural")
            bx.legend(fontsize=8)
        elif variant == 2:
            bx.clear()
            for batch, sub in means.groupby("batch"):
                bx.plot(sub["depth"],sub["ndcg"],"o-",label=f"batch {batch}")
            bx.set(xlabel="Candidate K",ylabel=f"nDCG@{k}",title="Measured configuration ranking quality")
            bx.legend(fontsize=8)
    fig.suptitle(f"Day 84 · {GROUPS[group]} · {data['mode'].upper()} mode", fontsize=16)
    footer = data["geometry_label"] if group == 1 else (data["attentions"][0]["kind"] + "; attention is not a faithful explanation" if group == 3 else "Synthetic fictional corpus and AI-assisted fixture qrels; author review required. No LLM evaluation.")
    if group == 11 and data["mode"] == "synthetic":
        footer = "Synthetic reranking measures array lookup, NOT neural inference. Warm local microbenchmarks are not service SLAs."
    fig.text(.02, .02, textwrap.fill(footer, 145), fontsize=8)
    fig.tight_layout(rect=(0, .08, 1, .93))
    return fig


def gif(data, group, config, path):
    style()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    depth, k = config["candidates"], config["top_k"]
    ids, chosen = ranking(data, 0, depth, k, config["lambda_mult"], "cross_encoder_mmr")
    final = ids[np.argsort(-data["scores"][0, ids], kind="stable")]
    frames = 18
    if group == 3:
        frames = len(data["attentions"][0]["q_to_d"]) * 3
    def draw(frame):
        ax.clear()
        fraction = min(1, max(0, (frame - 3) / (frames - 7)))
        ax.set_title(f"{GROUPS[group].replace('-', ' ').title()} · {data['mode'].upper()} · step {frame+1}/{frames}", fontsize=14, pad=16)
        if group == 2:
            ax.set(xlim=(0, 10), ylim=(0, 5))
            ax.axis("off")
            stage = min(4, frame // 3)
            cosine=float(data["query_vectors"][0] @ data["vectors"][0])
            labels = [["Query q\n\nDocument d", "f(q) separately\nf(d) separately", "Query vector u\nReusable doc vector v", "u · v / (|u||v|)", f"Cosine = {cosine:.3f}"],
                      ["Query q\n\nDocument d", "[CLS] q [SEP] d [SEP]", "Query ↔ document tokens", "Joint Transformer", f"Score = {data['scores'][0,0]:.3f}"]]
            for row in range(2):
                ax.text(.1, 4-row*2.2, "BI-ENCODER" if row == 0 else "CROSS-ENCODER", weight="bold")
                for i in range(stage+1):
                    ax.text(.7+i*1.85, 3.1-row*2.2, textwrap.fill(labels[row][i], 15), ha="center", va="center", fontsize=9,
                            bbox={"boxstyle": "round,pad=.5", "facecolor": "#d9eee9" if row else "#dce8f5", "edgecolor": "#3479b7"})
            ax.text(.1, -.1, "Schematic process; joint states depend on the query. Displayed scores use this run's geometry/scorer.", fontsize=9)
        elif group == 3:
            attn = data["attentions"][0]
            layer = min(len(attn["q_to_d"])-1, frame // 3)
            ax.imshow(np.asarray(attn["q_to_d"])[layer, 0], aspect="auto", cmap="viridis", vmin=0)
            ax.set(xlabel="Document token position", ylabel="Query token position", title=f"{attn['kind']} · layer {layer+1}, head 1")
        elif group == 4:
            for i, di in enumerate(ids):
                new = int(np.where(final == di)[0][0])
                y = (1-fraction)*i+fraction*new
                ax.barh(y, .6, color=COLORS[int(data["grades"][0, di])], height=.65)
                ax.text(.62, y, f"{data['documents'][di]['id']}  {i+1} → {new+1}  Δ={i-new:+d}", va="center", fontsize=9)
            ax.set(xlim=(0, 1.7), ylim=(len(ids)-.4, -.8), xlabel="Position interpolation only; final order uses actual mode scores")
            ax.set_xticks([]); ax.set_yticks([])
        elif group == 5:
            step = min(k, int(fraction*(k+1)))
            rel = minmax_scores(data["scores"][0, ids])
            local, trace = mmr_trace(rel, data["vectors"][ids], k, config["lambda_mult"])
            t = trace[min(step, k-1)]
            remaining = [i for i in range(len(ids)) if i not in local[:step]]
            ax.barh(range(len(remaining)), [t["objective"][i] for i in remaining], color=[COLORS[int(data["grades"][0, ids[i]])] for i in remaining])
            ax.set_yticks(range(len(remaining)), [data["documents"][ids[i]]["id"] for i in remaining])
            ax.set(xlabel="λ relevance − (1−λ) max cosine redundancy", title=f"MMR λ={config['lambda_mult']} · selected: {', '.join(data['documents'][ids[i]]['id'] for i in local[:step]) or 'none (seed by relevance)'}")
        elif group == 7:
            rows = candidate_analysis(data, k)
            sub = rows[rows["query"] == "deadline"]
            current = min(len(sub)-1, int(fraction*len(sub)))
            row = sub.iloc[current]
            values = [1, row["candidate_recall"], row["after"], row["oracle"]]
            ax.barh(["Full relevant set", f"Candidates K={int(row['depth'])}", f"Reranked final k={k}", f"Oracle final k={k}"], values, color=["#8794a8", "#3479b7", "#20a18c", "#d59e36"])
            ax.set(xlim=(0,1.1), xlabel="Recall against full corpus qrels")
            missing = [data["documents"][i]["id"] for i in np.flatnonzero(data["grades"][0]>0)
                       if i not in ranking(data,0,int(row["depth"]),k,.5,"retrieval")[0]]
            ax.text(.03, .04, "Missing relevant IDs: "+(", ".join(missing) or "none"), transform=ax.transAxes, fontsize=9)
        elif group == 8:
            grades = np.array([0,0,3,2,0])
            position = max(0, 3-int(fraction*4))
            order = list(range(5));order.remove(2);order.insert(position,2)
            labels = [f"d{i}: grade {grades[i]}" for i in order]
            result = ranking_metrics([str(i) for i in order], {str(i):int(g) for i,g in enumerate(grades)},5)
            ax.barh(range(5), grades[order], color=[COLORS[g] for g in grades[order]])
            ax.set_yticks(range(5),labels);ax.invert_yaxis()
            ax.set(xlabel="Relevance grade", title=f"Toy rank intervention · RR={result['rr']:.3f} · nDCG@5={result['ndcg']:.3f}")
        elif group == 9:
            selected = [0,3,6]
            budget = int(15+fraction*100)
            preserve = frame >= frames//2
            result = compress(data,0,selected,budget,preserve)
            kept = {s["sentence_id"] for s in result["spans"]}
            spans = [s for s in data["sentences"][0] if s["doc_index"] == 3]
            ax.axis("off")
            ax.set_title(f"{'Neighbor groups' if preserve else 'Naive extraction'} · budget {budget} · source coverage {result['evidence_retention']:.2f}")
            y = .85
            for span in spans:
                color = "#20a18c" if span["sentence_id"] in kept else "#bd4358" if span["essential"] else "#8794a8"
                ax.text(.03,y,textwrap.fill(f"{span['sentence_id']} [{span['start']},{span['end']})  {span['text']}",100),
                        transform=ax.transAxes, fontsize=10,color=color,va="top")
                y -= .2
            ax.text(.03,.03,f"Size unit: {data['size_unit']}. Green retained; red removed required evidence.",transform=ax.transAxes,fontsize=9)
        elif group == 12:
            stage = min(4,int(fraction*5))
            method = ["retrieval","cross_encoder","mmr","cross_encoder_mmr","cross_encoder_mmr"][stage]
            _, selected = ranking(data,0,depth,k,config["lambda_mult"],method)
            result = compress(data,0,selected,config["budget"],True) if stage==4 else whole_context(data,0,selected,config["budget"])
            ax.axis("off")
            ax.set_title(f"{method}{' + compression' if stage==4 else ''} · fixed budget {config['budget']}")
            ax.text(.02,.84,"Selected: "+", ".join(data["documents"][i]["id"] for i in selected),transform=ax.transAxes)
            score_values=data["scores"][0] if 'cross_encoder' in method else data["retrieval"][0]
            ax.text(.02,.75,"Scores: "+", ".join(f"{data['documents'][i]['id']}={score_values[i]:.3f}" for i in selected),transform=ax.transAxes,fontsize=9)
            ax.text(.02,.66,f"Ranking nDCG={metrics(data,0,selected,k)['ndcg']:.3f} · admitted source coverage={result['evidence_retention']:.3f}",transform=ax.transAxes)
            snippets=[f"{s['sentence_id']} [{s['start']},{s['end']}) {s['text']}" for s in result["spans"]]
            ax.text(.02,.55,textwrap.fill("  ".join(snippets) or "No complete units fit this budget.",110),transform=ax.transAxes,va="top",fontsize=9)
            ax.text(.02,.04,"Evidence pipeline only; no generated answer or answer-faithfulness evaluation.",transform=ax.transAxes,fontsize=9)
        fig.texts.clear()
        fig.text(.02,.015,f"Day 84 · fictional synthetic corpus · {data['mode']} scoring · author interpretation review required",fontsize=8)
        if group in (2,4,5,7,9,12):
            fig.text(.02,.97,textwrap.fill("Query: "+data['queries'][0]['text'],130),fontsize=8,va="top")
        fig.tight_layout(rect=(0,.05,1,.89 if group in (2,4,5,7,9,12) else 1))
    animation = FuncAnimation(fig, draw, frames=frames, interval=1000/config["fps"], repeat=True)
    animation.save(path, writer=PillowWriter(fps=config["fps"]), dpi=90)
    plt.close(fig)


def html_export(data, config, path, group=5, index=False):
    payload = {key: value for key, value in data.items() if key not in ("benchmark", "tfidf", "synthetic_scores")}
    payload["benchmark_rows"] = data["benchmark"].to_dict("records")
    payload["candidate_rows"] = candidate_analysis(data, config["top_k"]).to_dict("records")
    if group != 3 and not index:
        payload["attentions"] = []
    else:
        payload["attentions"] = [{**a, "q_to_d": np.round(a["q_to_d"],5), "d_to_q": np.round(a["d_to_q"],5)} for a in data["attentions"]]
    encoded = json.dumps(serializable(payload), separators=(",",":"), allow_nan=False).replace("</", "<\\/")
    cfg = {**config, "variant": path.stem}
    sections = "".join(f'<option value="{key}">{key:02d} · {value}</option>' for key,value in GROUPS.items())
    script = (Path(__file__).parent/"lab_controls.js").read_text(encoding="utf-8")
    controls = f'''<label>Section<select id="section">{sections}</select></label>
<label>Query<select id="query"></select></label><label>Ranking method<select id="method"></select></label>
<label>Candidate K <output id="depthValue"></output><input id="depth" aria-label="Candidate K" type="range" min="3" max="60" value="10"></label>
<label>Final top-k <output id="kValue"></output><input id="k" aria-label="Final top-k" type="range" min="1" max="10" value="3"></label>
<label>MMR lambda <output id="lambdaValue"></output><input id="lambda" aria-label="MMR lambda" type="range" min="0" max="1" step=".01" value=".5"></label>
<label>Compression budget <output id="budgetValue"></output><input id="budget" aria-label="Compression budget" type="range" min="0" max="240" value="60"></label>
<label>Selection / architecture step <output id="stepValue"></output><input id="step" aria-label="Selection step" type="range" min="0" max="6" value="3"></label>
<label>Candidate document<select id="doc"></select></label><label>View<select id="space"><option value="geometry">Geometry / sweep / heatmap</option><option value="scores">Scores / objective lines / pairwise loss</option></select></label>
<label>Attention layer (zero based) <output id="layerValue"></output><input id="layer" aria-label="Attention layer" type="range" min="0" max="5" value="0"></label>
<label>Attention head (zero based) <output id="headValue"></output><input id="head" aria-label="Attention head" type="range" min="0" max="11" value="0"></label>
<label>Attention direction<select id="direction"><option value="forward">Query → document</option><option value="reverse">Document → query</option></select></label>
<label><input id="preserve" type="checkbox"> Preserve neighboring sentences as atomic groups</label><button id="play">Play steps</button>'''
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Day 84 — Reranking laboratory · {data['mode']}</title>
<style>body{{margin:0;background:#edf2f8;color:#172b45;font:16px Arial,sans-serif}}header,main{{max-width:1320px;margin:auto;padding:24px}}h1{{margin:0 0 12px}}.badge{{background:#dbe7f4;padding:12px;border-radius:8px}}.controls{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;background:white;padding:20px;border-radius:12px;margin:20px 0}}label{{display:flex;flex-direction:column;gap:7px;font-size:14px;font-weight:bold}}select,input,button{{font:inherit;padding:6px;min-width:0}}input[type=checkbox]{{align-self:flex-start}}button{{background:#174f77;color:white;border:0;border-radius:6px;cursor:pointer}}#plot{{background:white;border-radius:12px;overflow:hidden}}#note{{border-left:5px solid #d59e36;background:#fff7e5;padding:15px;line-height:1.5}}#summary,#queryText{{line-height:1.6}}table{{border-collapse:collapse;width:100%;background:white;margin:15px 0}}td,th{{padding:9px;border-bottom:1px solid #d1dce9;text-align:left}}pre{{white-space:pre-wrap}}.span{{padding:14px;background:white;border-left:5px solid #8794a8;line-height:1.5}}.kept{{border-color:#20a18c}}.lost{{border-color:#bd4358;background:#fff0f1}}.removed{{color:#67758a}}footer{{padding:20px;font-size:13px}}output{{font-weight:normal}}@media(max-width:650px){{header,main{{padding:12px}}}}</style><script>{get_plotlyjs()}</script></head><body>
<header><h1>Day 84 — Reranking laboratory</h1><p class="badge">{data['mode'].upper()} MODE · Fictional procedures, explicit AI-assisted fixture qrels. Scores are not probabilities. No LLM generation.</p><p>Explore evidence availability, relevance, diversity and preservation as separate decisions. All artifacts run offline after generation.</p><p>Grade colors: <span style="color:#8794a8">0 irrelevant</span> · <span style="color:#a37112">1 partial</span> · <span style="color:#3479b7">2 complementary</span> · <span style="color:#14826f">3 direct</span>. Selected 3D points are larger diamonds.</p></header>
<main><div class="controls">{controls}</div><p id="queryText"></p><p id="summary"></p><p id="note"></p><div id="plot"></div><div id="details"></div><div id="context"></div><p id="status" role="status">Loading</p></main>
<footer>Character offsets are [start,end). Word or token-packing budgets exclude prompt overhead. Attention is not a faithful explanation. Local timing is not a service SLA. Author review required.</footer>
<script>const DATA={encoded};const CONFIG={json.dumps(cfg)};const START_SECTION={group};{script}</script></body></html>'''
    path.write_text(document, encoding="utf-8")


def generate(data, config, destination, groups):
    destination = Path(destination)
    for name in ("static", "animations", "interactive", "metrics"):
        (destination/name).mkdir(parents=True, exist_ok=True)
    artifacts = []
    for group in groups:
        for variant, name in enumerate(PNG_FILES.get(group, [])):
            path = destination/"static"/name
            fig = static_figure(data,group,config,variant)
            fig.savefig(path,dpi=110)
            plt.close(fig)
            artifacts.append(path)
        if group in GIF_FILES:
            path = destination/"animations"/GIF_FILES[group]
            gif(data,group,config,path)
            artifacts.append(path)
        for name in HTML_FILES.get(group, []):
            path=destination/"interactive"/name
            html_export(data,config,path,group)
            artifacts.append(path)
    if 8 in groups:
        path=destination/"metrics"/"08_evaluation_results.csv"
        table=metric_table(data,config["candidates"],config["top_k"],config["lambda_mult"])
        table.to_csv(path,index=False)
        artifacts.append(path)
        path=destination/"metrics"/"08_aggregate_results.csv"
        table.groupby("method",sort=False).mean(numeric_only=True).rename(columns={"rr":"mrr"}).to_csv(path)
        artifacts.append(path)
    if 9 in groups or 11 in groups:
        rows=[]
        for qi in range(len(data["queries"])):
            _,chosen=ranking(data,qi,config["candidates"],config["top_k"],config["lambda_mult"],"cross_encoder_mmr")
            for budget in (15,30,60,90,120):
                for preserve in (False,True):
                    result=compress(data,qi,chosen,budget,preserve)
                    rows.append({"query":data["queries"][qi]["id"],"size_unit":data["size_unit"],**{key:value for key,value in result.items() if key!="spans"}})
        import pandas as pd
        path=destination/"metrics"/"09_compression_results.csv"
        pd.DataFrame(rows).to_csv(path,index=False);artifacts.append(path)
    if 11 in groups:
        path=destination/"metrics"/"11_benchmark_results.csv"
        data["benchmark"].to_csv(path,index=False);artifacts.append(path)
    if 6 in groups:
        import pandas as pd
        path=destination/"metrics"/"06_mmr_sweep.csv"
        pd.DataFrame(sweep(data,config["candidates"],config["top_k"])).to_csv(path,index=False);artifacts.append(path)
    if 12 in groups:
        import pandas as pd
        rows=[]
        for qi,query in enumerate(data["queries"]):
            for method in (*METHODS,"cross_encoder_mmr_compression"):
                base=method.replace("_compression","")
                _,selected=ranking(data,qi,config["candidates"],config["top_k"],config["lambda_mult"],base)
                context=compress(data,qi,selected,config["budget"],True) if method.endswith("compression") else whole_context(data,qi,selected,config["budget"])
                rows.append({"query":query["id"],"method":method,"budget":config["budget"],"selected_ids":"|".join(data["documents"][i]["id"] for i in selected),
                             **metrics(data,qi,selected,config["top_k"]),"context_size":context["compressed_size"],"context_evidence_coverage":context["evidence_retention"]})
        path=destination/"metrics"/"12_pipeline_results.csv"
        pd.DataFrame(rows).to_csv(path,index=False);artifacts.append(path)
    path=destination/"index.html"
    html_export(data,config,path,5,index=True);artifacts.append(path)
    return artifacts
