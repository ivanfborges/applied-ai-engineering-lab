"""Generate the Day 88 offline visual lab; default builds all thirteen groups."""
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import platform
from time import perf_counter
import webbrowser

import matplotlib
import numpy as np
import pandas as pd
import PIL
import plotly

from production_rag_simulator import generate_workload, metrics, deterministic_digest, records
from visual_experiments import run_suite, rolling_metrics
import visual_rendering as render

TOPIC=Path(__file__).resolve().parent
GROUPS=("lifecycle","cache","semantic-cache","ttl","parallel","latency","cost","fallback","deadlines","pareto","monitoring","evaluation","playground")
SOURCES=("production_rag_simulator.py","from_scratch.py","visual_experiments.py","visual_rendering.py","visualize.py","pareto_controls.js","playground.py")


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def build(output,*,seed=42,requests=1500,quick=False,groups=None,no_gif=False):
    groups=tuple(groups or GROUPS)
    if not groups or not set(groups)<=set(GROUPS):
        raise ValueError("unknown visualization group")
    workload=generate_workload(requests,seed)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=perf_counter();print(f"Executing shared workload: {requests} requests; groups {', '.join(groups)}",flush=True)
    suite=run_suite(workload,quick,groups)
    summaries=pd.DataFrame([{"configuration":name,**metrics(sim.frame)} for name,sim in suite["simulations"].items()])
    summaries.to_csv(output/"scenario_summary.csv",index=False)
    pd.concat([sim.frame for sim in suite["simulations"].values()],ignore_index=True).to_csv(output/"request_results.csv",index=False)
    write_json(output/"workload.json",asdict(workload))
    write_json(output/"configurations.json",[asdict(s.config) for s in suite["simulations"].values()])
    write_json(output/"execution_traces.json",{name:sim.traces for name,sim in suite["simulations"].items()})
    write_json(output/"lifecycle_traces.json",suite["lifecycle"].traces)
    suite["lifecycle"].frame.to_csv(output/"lifecycle_outcomes.csv",index=False)
    suite["grid"].to_csv(output/"10_configuration_comparison.csv",index=False)
    suite["deadlines"].to_csv(output/"09_timeout_results.csv",index=False)
    write_json(output/"deadline_traces.json",suite["deadline_traces"])
    suite["hits"].to_csv(output/"02_cache_mixture_results.csv",index=False)
    suite["pairs"].to_json(output/"03_labeled_pairs.json",orient="records",indent=2)
    suite["thresholds"].to_csv(output/"03_threshold_results.csv",index=False)
    if suite["freshness"]:
        pd.concat([s.frame for s in suite["freshness"].values()],ignore_index=True).to_csv(output/"04_freshness_requests.csv",index=False)
    trace_rows=[dict(configuration=name,**event) for name,sim in suite["simulations"].items() for events in sim.traces.values() for event in events]
    pd.DataFrame(trace_rows).to_csv(output/"11_request_traces.csv",index=False)
    for window in (20,50,100):
        rolling_metrics(suite["simulations"]["ingestion lag"].frame,window).to_csv(output/f"11_monitoring_window_{window}.csv",index=False)
    if suite["evaluation"]:
        e=suite["evaluation"]
        e["summary"].to_csv(output/"12_evaluation_results.csv",index=False)
        e["requests"].to_csv(output/"12_evaluation_requests.csv",index=False)
        write_json(output/"12_golden_workload.json",asdict(e["golden"]))
        write_json(output/"12_golden_labels.json",e["golden_labels"])
        e["calibration_pairs"].to_json(output/"12_calibration_pairs.json",orient="records",indent=2)
        e["calibration"].to_csv(output/"12_calibration_thresholds.csv",index=False)
        write_json(output/"12_calibration_decision.json",{"selected_threshold":e["selected_threshold"],"policy":e["policy"]})
    for group in groups:
        print(f"Rendering {group}...",flush=True)
        if group=="lifecycle":
            if not no_gif: render.lifecycle(suite["lifecycle"],output)
        elif group=="parallel":render.parallel_plots(output,no_gif)
        elif group=="playground":render.playground_export(suite,output)
        else:
            function={"cache":render.cache_plots,"semantic-cache":render.semantic_plots,"ttl":render.freshness_plots,
                      "latency":render.latency_plots,"cost":render.cost_plots,"fallback":render.resilience_plots,
                      "deadlines":render.deadline_plots,"pareto":render.pareto_plots,"monitoring":render.monitoring_plots,"evaluation":render.evaluation_plots}[group]
            function(suite,output,no_gif)
    artifacts=[{"file":p.name,"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(output.iterdir()) if p.suffix in {".gif",".png",".html"}]
    index='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Day 88 production RAG lab</title><style>body{font:16px system-ui;background:#f5f7fb;color:#172033;max-width:1400px;margin:auto;padding:28px}a{color:#2563eb}p{line-height:1.6}article{background:white;border-radius:12px;padding:18px;margin:16px 0}img{max-width:100%}</style><h1>Production RAG: the local visual lab</h1><p>Synthetic, paired workloads. No LLM, model download, database server or API. Service latency, token prices and fault behavior are assumptions; Python execution timing is measured separately. Author review required.</p><p><a href="scenario_summary.csv">Scenario summary</a> · <a href="request_results.csv">Request outcomes</a> · <a href="execution_traces.json">Sample traces</a> · <a href="manifest.json">Manifest and provenance</a></p>'
    for a in artifacts:
        name=escape(a["file"])
        image=f'<img loading="lazy" src="{name}" alt="{name}">' if name.endswith((".gif",".png")) else ''
        index+=f'<article><a href="{name}">{name}</a>{image}</article>'
    index+='</html>'; (output/"index.html").write_text(index,encoding="utf-8")
    digest_data={name:records(sim.frame) for name,sim in suite["simulations"].items()}
    manifest={"recorded_utc":datetime.now(timezone.utc).isoformat(),"seed":seed,"requests":requests,"quick":quick,"groups":groups,"no_gif":no_gif,
              "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"matplotlib":matplotlib.__version__,"Pillow":PIL.__version__,"plotly":plotly.__version__},
              "source_sha256":{name:hashlib.sha256((TOPIC/name).read_bytes()).hexdigest() for name in SOURCES},
              "mechanics_sha256":deterministic_digest(digest_data),
              "trace_sha256":deterministic_digest({name:s.traces for name,s in suite["simulations"].items()}),
              "grid_sha256":deterministic_digest(records(suite["grid"])),"configurations":len(suite["grid"]),
              "scenario_summary":records(summaries),"evaluation_summary":records(suite["evaluation"]["summary"]) if suite["evaluation"] else [],
              "artifacts":artifacts,"duration_seconds":perf_counter()-start,
              "hypothesis":"Reuse, resilience and parallelism trade computation against freshness, supported correctness, queueing and deadlines; healthy delivery can mask semantic regression.",
              "interpretation_candidate":"Compare useful outcomes and source age alongside technical availability and cost; inspect controlled ablations before generalizing.",
              "review_status":"author review required",
              "provenance":{"01":"controlled serving traces","02":"counterfactual mixture of executed hit/miss paths","03":"constructed labeled 3D vector pairs","04":"clean paired freshness workloads","05":"explicit DAG timing model","06":"executed distributions plus labeled equal-mean construction","07":"token-price arithmetic and charged execution records","08":"executed failures, retries, fallback, breaker transitions","09":"executed timeout policies","10":"computed objective values and explicit dominance","11":"rolling synthetic serving traces","12":"fixed independent golden split and separate calibration pairs","13":"same Python serving core, optional local app"},
              "limitations":"Synthetic labels/behavior, idealized permission fingerprints, a single-server queue, no real LLM/retrieval/semantic verifier, hypothetical billing, no deployment or production benchmark."}
    write_json(output/"manifest.json",manifest)
    print(f"Generated {len(artifacts)} visuals; {len(suite['grid'])} grid configurations. Open {output/'index.html'}",flush=True)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visualization",choices=GROUPS,action="append")
    p.add_argument("--all",action="store_true");p.add_argument("--quick",action="store_true")
    p.add_argument("--no-gif",action="store_true");p.add_argument("--show",action="store_true")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--requests",type=int)
    p.add_argument("--out",type=Path)
    args=p.parse_args();n=args.requests if args.requests is not None else 250 if args.quick else 1500
    if not 5<=n<=10000 or args.seed<0:p.error("requests must be 5..10000 and seed nonnegative")
    output=args.out or TOPIC/"outputs"/datetime.now(timezone.utc).strftime("visual-%Y%m%dT%H%M%S%fZ")
    manifest=build(output,seed=args.seed,requests=n,quick=args.quick,groups=GROUPS if args.all else args.visualization,no_gif=args.no_gif)
    if args.show:webbrowser.open((output/"index.html").resolve().as_uri())
    return manifest


if __name__=="__main__":main()
