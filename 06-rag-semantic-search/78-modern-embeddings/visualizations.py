"""Generate 15 bounded Day 78 visual experiments and immutable local evidence records."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np

from example import MODEL_ID, MODEL_REVISION, TOPIC, load_encoder, model_snapshot
from from_scratch import normalize_rows, pairwise_scores, rank_scores
from visual_core import (anisotropy, concentration, contrastive_training, pooling_experiment,
                         prepare_reranker, rerank, semantic_experiment)
from visual_data import CORPUS, JUDGED_QUERIES, PROBES
import visual_html as interactive
import visual_render as raster

DEMOS = {
    "geometry": (1, "How do angle and magnitude affect vector comparisons?", "analytical"),
    "geometry-3d": (2, "How do orientation and projections generalize to 3D?", "analytical"),
    "surfaces": (3, "Which metric surfaces depend on positive magnitude?", "analytical"),
    "normalization": (4, "What does radial normalization preserve and remove?", "synthetic"),
    "ranking": (5, "When do exact metric rankings become equivalent?", "synthetic"),
    "semantic-space": (6, "Which original-space relationships survive lossy PCA?", "real model"),
    "semantic-similarity": (7, "How are paraphrases, negation and identifiers actually scored?", "real model"),
    "pooling": (8, "How do contextual tokens and masks yield a sentence vector?", "real model"),
    "contrastive-learning": (9, "How do actual SGD trajectories change with temperature?", "synthetic"),
    "concentration": (10, "How does random-direction cosine variability shrink with dimension?", "synthetic"),
    "anisotropy": (11, "Does unit normalization remove a shared dominant direction or hubs?", "synthetic"),
    "semantic-search": (12, "Which original-space neighbors answer each query?", "real model"),
    "dense-sparse": (13, "Where do lexical, dense and rank-fused retrieval disagree?", "real model"),
    "reranking": (14, "What can a real pairwise reranker change inside a candidate set?", "real model / architecture"),
    "engineering": (15, "How do N, dimensions and precision change raw storage and exact work?", "analytical"),
}
MODEL_DEMOS = {name for name, (_, _, kind) in DEMOS.items() if "real model" in kind}
HYPOTHESES = {
    "geometry": "Positive radial scaling preserves cosine while dot and Euclidean scores can change.",
    "geometry-3d": "Orientation relative to the reference, rather than the camera, determines cosine.",
    "surfaces": "Unit normalization removes positive radial dependence from all four metric surfaces.",
    "normalization": "Radial interpolation preserves direction and ends with unit norms.",
    "ranking": "Unit cosine, dot and Euclidean exact rankings agree apart from ties/roundoff.",
    "semantic-space": "Three PCA components lose information and can distort selected pair similarities.",
    "semantic-similarity": "A learned cosine score need not distinguish every negation or exact identifier.",
    "pooling": "Masked mean plus the pinned Normalize module agrees with the sentence encoder output.",
    "contrastive-learning": "Matched synthetic vector initializations follow different SGD trajectories under different temperatures.",
    "concentration": "Independent isotropic unit-vector cosine standard deviation approaches 1/sqrt(d).",
    "anisotropy": "A shared dominant direction survives normalization and changes neighborhood statistics in this controlled fixture.",
    "semantic-search": "Original-space cosine rankings can disagree with projected Euclidean neighborhoods.",
    "dense-sparse": "Dense, lexical and reciprocal-rank-fused retrieval can disagree on authored query probes.",
    "reranking": "Joint pair scoring can reorder the retrieved candidates without changing candidate membership.",
    "engineering": "Raw storage scales as N*d*bytes while exhaustive component work scales as N*d.",
}


@dataclass(frozen=True)
class Settings:
    seed: int = 78
    samples: int = 10000
    frames: int = 36
    fps: int = 8
    dpi: int = 96
    top_k: int = 5
    steps: int = 180
    model: str = MODEL_ID
    revision: str = MODEL_REVISION


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def installed_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def configured_encoder(cfg):
    if cfg.model == MODEL_ID and cfg.revision == MODEL_REVISION:
        return load_encoder()
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    return SentenceTransformer(cfg.model, revision=cfg.revision, device="cpu", local_files_only=True,
                               trust_remote_code=False, token=False, model_kwargs={"attn_implementation": "eager"})


def compute(selected, cfg):
    lab = {}
    if "normalization" in selected:
        rng = np.random.default_rng(cfg.seed)
        lab["normalization"] = normalize_rows(rng.normal(size=(7,3))) * np.linspace(.3,2.6,7)[:,None]
        unit = normalize_rows(lab["normalization"])
        assert np.allclose(np.linalg.norm(unit, axis=1),1)
        assert np.allclose(pairwise_scores(lab["normalization"],lab["normalization"]),pairwise_scores(unit,unit))
    if "concentration" in selected:
        lab["concentration"] = concentration(cfg.seed, cfg.samples)
    if "anisotropy" in selected:
        lab["anisotropy"] = anisotropy(cfg.seed, min(cfg.samples,256), k=cfg.top_k if cfg.top_k < min(cfg.samples,256) else 5)
    if "contrastive-learning" in selected:
        lab["contrastive"] = contrastive_training(cfg.seed, cfg.steps)
    if MODEL_DEMOS & set(selected):
        encoder = configured_encoder(cfg)
        lab["semantic"] = semantic_experiment(encoder, TOPIC / "outputs" / "embedding-cache", cfg.model, cfg.revision, cfg.top_k)
        if "pooling" in selected:
            if cfg.model != MODEL_ID or cfg.revision != MODEL_REVISION:
                raise ValueError("Pooling equivalence demo requires the documented pinned MiniLM module chain")
            lab["pooling"] = pooling_experiment(encoder)
        if "reranking" in selected:
            lab["reranking"] = rerank(lab["semantic"], cfg.top_k)
    return lab


def render_demo(name, folder, lab, cfg):
    if name == "geometry":
        interactive.geometry_html(folder); raster.geometry_gif(folder,cfg)
    elif name == "geometry-3d":
        interactive.geometry_html(folder,3)
    elif name == "surfaces":
        interactive.metric_surfaces(folder); raster.surface_gif(folder,cfg)
    elif name == "normalization":
        interactive.normalization_html(folder,lab["normalization"],cfg.frames); raster.normalization(folder,lab["normalization"],cfg)
    elif name == "ranking":
        interactive.ranking_html(folder); raster.ranking(folder,cfg)
    elif name == "semantic-space":
        interactive.write_html(folder / "06_semantic_embedding_space_3d.html",interactive.embedding_scatter(lab["semantic"]),"Real semantic embedding space",
                               f"48 synthetic sentences; manual category colors. PCA explained variance ratios: {lab['semantic']['explained_variance_ratio'].tolist()}. Lossy projection; retrieval uses original dimensions.")
        raster.semantic_space(folder,lab["semantic"],cfg)
    elif name == "semantic-similarity":
        interactive.semantic_html(folder,lab["semantic"])
        raster.semantic_heatmap(folder,lab["semantic"],cfg)
    elif name == "pooling":
        raster.pooling(folder,lab["pooling"],cfg)
    elif name == "contrastive-learning":
        interactive.contrastive_html(folder,lab["contrastive"],cfg.frames); raster.contrastive(folder,lab["contrastive"],cfg)
    elif name == "concentration":
        interactive.concentration_html(folder,lab["concentration"]); raster.concentration(folder,lab["concentration"],cfg)
    elif name == "anisotropy":
        interactive.anisotropy_html(folder,lab["anisotropy"]); raster.anisotropy(folder,lab["anisotropy"],cfg)
    elif name == "semantic-search":
        interactive.search_html(folder,lab["semantic"]); raster.search_animation(folder,lab["semantic"],cfg)
    elif name == "dense-sparse":
        interactive.retrieval_html(folder,lab["semantic"]); raster.sparse_dense(folder,lab["semantic"],cfg)
    elif name == "reranking":
        interactive.reranking_html(folder,lab["semantic"],lab["reranking"]); raster.architecture(folder,lab["reranking"],cfg)
    elif name == "engineering":
        interactive.engineering_html(folder); raster.storage(folder,cfg)


def measured_summary(lab):
    summary = {}
    if "normalization" in lab:
        values = lab["normalization"]
        summary["normalization"] = {"initial_norms": np.linalg.norm(values,axis=1), "final_norms": np.linalg.norm(normalize_rows(values),axis=1)}
    if "concentration" in lab:
        summary["concentration"] = [{k:v for k,v in row.items() if k != "density"} for row in lab["concentration"]["rows"]]
    if "anisotropy" in lab:
        summary["anisotropy"] = {name: {key:lab["anisotropy"][name][key] for key in ["mean_pairwise_cosine","hub_skewness","max_occurrences","pca_explained_variance_ratio"]} for name in ["isotropic","shared_direction"]}
    if "contrastive" in lab:
        summary["contrastive"] = [{"temperature":run["temperature"],"initial_loss":run["loss"][0],"final_loss":run["loss"][-1],"final_positive":run["positive"][-1],"final_negative":run["negative"][-1],"final_hard_negative":run["hard_negative"][-1]} for run in lab["contrastive"]["runs"]]
    if "semantic" in lab:
        data=lab["semantic"]
        original=pairwise_scores(data["vectors"],data["vectors"])
        projected=pairwise_scores(data["coordinates"],data["coordinates"])
        pairs=[(6,7),(24,25),(27,28),(0,43)]
        summary["semantic"]={"shape":data["vectors"].shape,"pca_explained_variance_ratio":data["explained_variance_ratio"],
                             "selected_pairs":[{"ids":[CORPUS[i]["id"],CORPUS[j]["id"]],"original_cosine":original[i,j],"projected_cosine":projected[i,j]} for i,j in pairs],
                             "probe_scores":data["probe_scores"],"retrieval":data["retrieval"],
                             "dense_zero_fraction":np.mean(data["vectors"]==0),"tfidf_shape":data["sparse"].shape,
                             "tfidf_zero_fraction":1-data["sparse"].nnz/(data["sparse"].shape[0]*data["sparse"].shape[1])}
    if "pooling" in lab:
        data=lab["pooling"]
        summary["pooling"]={"max_absolute_error":data["max_absolute_error"],"modules":data["modules"],"tokens":data["tokens"],"ids":data["ids"],"mask":data["mask"],"masked_unmasked_l2":np.linalg.norm(data["pooled"]-data["unmasked"],axis=1)}
    if "reranking" in lab:
        summary["reranking"]=lab["reranking"]
    return jsonable(summary)


def gallery(root, artifacts):
    cards=[]
    for item in artifacts:
        relative=item["path"]
        safe=html.escape(relative,quote=True)
        content=(f'<img loading="lazy" src="{safe}" alt="{safe.replace("_"," ")}">' if relative.endswith((".gif",".png")) else f'<a href="{safe}">Open offline interactive view</a>')
        cards.append(f'<article><h2>{safe}</h2>{content}<p>{item["bytes"]:,} bytes</p></article>')
    (root / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 78 visual laboratory</title><style>body{font:16px system-ui;max-width:1280px;margin:30px auto;padding:15px;color:#243746}img{max-width:100%;height:auto}article{border-top:1px solid #ccd7e0;padding:14px}h2{font-size:18px}</style><h1>Modern embeddings: visual laboratory</h1><p>Analytical geometry, controlled synthetic experiments, real pretrained outputs and architecture. Author interpretation review required.</p>'+''.join(cards)+'</html>',encoding="utf-8")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--all",action="store_true")
    choice.add_argument("--demo",choices=DEMOS,action="append")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--skip-model",action="store_true")
    parser.add_argument("--prepare-model",action="store_true",help="Explicit online preparation of pinned encoder and reranker; then exit")
    parser.add_argument("--model",default=MODEL_ID,help="Prepared local or cached SentenceTransformer model; no implicit download")
    parser.add_argument("--model-revision",default=MODEL_REVISION)
    parser.add_argument("--seed",type=int,default=78)
    parser.add_argument("--samples",type=int)
    parser.add_argument("--frames",type=int)
    parser.add_argument("--fps",type=int,default=8)
    parser.add_argument("--resolution",type=int,help="Raster DPI; 96 full / 72 quick by default")
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--output-dir",type=Path,help="New directory; relative paths resolve against topic directory")
    args=parser.parse_args(argv)
    if args.list:
        print('\n'.join(f'{name}: {question} [{kind}]' for name,(_,question,kind) in DEMOS.items()));return
    if args.prepare_model:
        print(model_snapshot(download=True));print(prepare_reranker(download=True));return
    if not args.all and not args.demo:
        parser.error("Select --all or --demo NAME, or use --list")
    if args.model != MODEL_ID and args.model_revision == MODEL_REVISION:
        parser.error("Provide --model-revision explicitly when choosing another prepared encoder")
    cfg=Settings(args.seed,args.samples if args.samples is not None else (1500 if args.quick else 10000),
                 args.frames if args.frames is not None else (15 if args.quick else 36),args.fps,
                 args.resolution if args.resolution is not None else (72 if args.quick else 96),
                 args.top_k,60 if args.quick else 180,args.model,args.model_revision)
    if not 0<=cfg.seed<=2**32-1 or not 100<=cfg.samples<=50000 or not 9<=cfg.frames<=120 or not 1<=cfg.fps<=30 or not 60<=cfg.dpi<=180 or not 1<=cfg.top_k<=48:
        parser.error("Bounds: seed 0..2^32−1, samples 100..50000, frames 9..120, fps 1..30, DPI 60..180, K 1..48")
    selected=list(dict.fromkeys(args.demo or DEMOS))
    skipped=[name for name in selected if args.skip_model and name in MODEL_DEMOS]
    selected=[name for name in selected if name not in skipped]
    if not selected:
        parser.error("No experiments remain after --skip-model")
    root=args.output_dir or TOPIC / "outputs" / ("visual-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if not root.is_absolute(): root=TOPIC/root
    if root.exists(): parser.error("Output directory already exists; choose a new directory to preserve historical runs")
    root.mkdir(parents=True)
    print("Compute selected experiments: "+', '.join(selected),flush=True)
    lab=compute(selected,cfg)
    for name in selected:
        number=DEMOS[name][0]
        folder=root/f"{number:02}-{name}"
        folder.mkdir()
        print("Render "+name,flush=True)
        render_demo(name,folder,lab,cfg)
    artifacts=[{"path":str(path.relative_to(root)).replace('\\','/'),"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
               for path in sorted(root.rglob('*')) if path.is_file()]
    gallery(root,artifacts)
    record={"executed_at_utc":datetime.now(timezone.utc).isoformat(),"configuration":cfg.__dict__,"quick":args.quick,
            "versions":{"python":platform.python_version(),"platform":platform.platform(),**{name:installed_version(name) for name in ["numpy","scikit-learn","matplotlib","Pillow","plotly","torch","sentence-transformers","transformers"]}},
            "corpus":CORPUS,"probes":PROBES,"judgments":JUDGED_QUERIES,"judgment_status":"manually authored provisional demonstration labels; author review required",
            "experiments":[{"name":name,"question":DEMOS[name][1],"hypothesis":HYPOTHESES[name],"evidence_type":DEMOS[name][2],"interpretation_candidate":"Inspect calculated results and assumptions in VISUAL_LAB.md; author review required",
                            "limitation":"Controlled educational fixture; no production, general retrieval-quality or latency claim"} for name in selected],
            "skipped":skipped,"results":measured_summary(lab),"artifacts":artifacts,"review_status":"author review required"}
    with (root / "experiment.json").open('x',encoding='utf-8') as handle:
        json.dump(record,handle,indent=2,allow_nan=False)
    print(f"Generated {len(artifacts)} artifacts, {sum(item['bytes'] for item in artifacts):,} bytes. Gallery: {root / 'index.html'}",flush=True)
    return root


if __name__=="__main__":
    main()
