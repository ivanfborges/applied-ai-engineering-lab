"""Offline plots from executed serving records or explicitly named numeric models."""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from production_rag_simulator import COST_PARTS, metrics, pipeline_schedule, token_cost
from visual_experiments import rolling_metrics

COLORS = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9"]
GREEN, RED, GRAY = "#15803d", "#b91c1c", "#64748b"
CONFIG_COLORS={"no resilience":"#0072B2","bounded retry":"#E69F00","deadline fallback":"#009E73",
               "breaker + fallback":"#CC79A7","versioned exact + fallback":"#56B4E9","semantic cache":"#D55E00",
               "no expiry / no version":"#b91c1c","short TTL":"#6d28d9","long TTL":"#ea8a16",
               "cache disabled":"#64748b","shared dependency outage":"#7c2d12","ingestion lag":"#be185d"}
plt.rcParams.update({"font.size":10, "figure.facecolor":"#f5f7fb", "axes.facecolor":"white",
                     "axes.spines.top":False,"axes.spines.right":False})


def save_html(fig, target, note):
    fig.update_layout(template="plotly_white", font_size=13, height=fig.layout.height or 800,
                      margin=dict(t=110,b=100,l=80,r=70), legend=dict(orientation="h",y=-.16))
    body = fig.to_html(include_plotlyjs=True,full_html=False,div_id="chart",config={"displaylogo":False,"responsive":True})
    target = Path(target)
    target.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                      '<style>body{font:16px system-ui;color:#172033;background:#f5f7fb;margin:24px}p{line-height:1.6;max-width:1250px}a{color:#2563eb}</style>'
                      '<a href="index.html">← Lab index</a><p>'+note+'</p>'+body+'</html>',encoding="utf-8")


def animate(target, draw, frames, *, size=(11,6), fps=1.5, note="Synthetic educational simulation; author review required"):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(top=.84,bottom=.20,left=.11,right=.94)
    fig.text(.04,.035,textwrap.fill(note,130),fontsize=9,color=GRAY)
    animation = FuncAnimation(fig,lambda i:draw(ax,i),frames=frames,interval=1000/fps)
    animation.save(target,writer=PillowWriter(fps=fps),dpi=100)
    plt.close(fig)


def lifecycle(result,out):
    stages = ["authorization","cache_lookup","embedding","retrieval","reranking","context","primary","fallback","validation","response"]
    positions = {stage:(i%5,1-i//5) for i,stage in enumerate(stages)}
    sequence = [(int(key),event) for key,events in result.traces.items() for event in events
                if event["stage"] not in {"evaluation","cache_write"}]
    descriptions = ["Uncached answer","Exact cache hit","Primary failure, successful fallback","Retrieval failure, abstention","Fixed stage budgets exceed global deadline"]
    def draw(ax,index):
        ax.clear(); ax.axis("off"); ax.set(xlim=(-.7,4.7),ylim=(-1.8,1.8))
        request,event = sequence[index]
        active = "cache_lookup" if event["stage"] in {"cache_hit","cache_miss"} else event["stage"]
        for a,b in zip(stages,stages[1:]):
            ax.annotate("",xy=positions[b],xytext=positions[a],arrowprops=dict(arrowstyle="->",color="#cbd5e1"))
        for stage,(x,y) in positions.items():
            color = RED if event["outcome"] in {"failure","timeout","budget_rejected","abstain"} and stage==active else GREEN if stage=="response" or (stage=="cache_lookup" and event["stage"]=="cache_hit") else COLORS[4] if stage=="cache_lookup" and event["stage"]=="cache_miss" else COLORS[3] if stage=="fallback" else COLORS[0]
            ax.add_patch(FancyBboxPatch((x-.44,y-.22),.88,.44,boxstyle="round,pad=.03",fc=color if stage==active else "white",ec=color,lw=2))
            ax.text(x,y,stage.replace("_","\n"),ha="center",va="center",fontsize=9,color="white" if stage==active else color)
        if index and sequence[index-1][0]==request:
            previous=sequence[index-1][1]["stage"]
            previous="cache_lookup" if previous in {"cache_hit","cache_miss"} else previous
            if previous in positions and active in positions and previous!=active:
                ax.annotate("",xy=positions[active],xytext=positions[previous],arrowprops=dict(arrowstyle="->",lw=3,color=COLORS[3],connectionstyle="arc3,rad=.2"))
        ax.set_title(f"Request {request}: {descriptions[request]}\nActive stage: {active} / {event['outcome']}",fontsize=13)
        ax.text(-.5,-.65,f"Completion latency so far: {event['elapsed_ms']:.1f} ms | remaining deadline: {event['remaining_ms']:.1f} ms\n"
                f"Accumulated hypothetical cost: ${event['cumulative_cost']:.6f} | retrieved documents: {event['documents']}\n"
                f"Consumed tokens: input {event['input_tokens']}, output {event['output_tokens']}\n"
                f"Stage requested {event['requested_ms']:.1f} ms; executed {event['duration_ms']:.1f} ms",fontsize=11,va="top")
    animate(out/"01_rag_request_lifecycle.gif",draw,len(sequence),size=(13,7),fps=1.5,
            note="Actual traces from five controlled synthetic requests. The fifth uses unsafe fixed per-stage timeouts; other production policies enforce a global deadline.")


def cache_plots(suite,out,no_gif=False):
    table = suite["hits"]
    fig = make_subplots(rows=2,cols=2,subplot_titles=("Mean vs conditional-mean expectation","Complete-distribution percentiles","Hypothetical cost","Avoided generation attempts"))
    for col,color in zip(("mean_ms","theoretical_mean_ms","p50_ms","p95_ms","p99_ms"),COLORS):
        panel = (1,1) if col in {"mean_ms","theoretical_mean_ms"} else (1,2)
        fig.add_scatter(x=table.observed_h.tolist(),y=table[col].tolist(),name=col,line=dict(color=color),row=panel[0],col=panel[1])
    for col in ("mean_cost","cost_per_useful"):
        fig.add_scatter(x=table.observed_h.tolist(),y=table[col].tolist(),name=col,row=2,col=1)
    fig.add_scatter(x=table.observed_h.tolist(),y=table.avoided_calls.tolist(),name="avoided calls",row=2,col=2)
    fig.update_xaxes(title_text="Valid hit fraction H");fig.update_yaxes(title_text="ms",row=1)
    fig.update_yaxes(title_text="Hypothetical $",row=2,col=1);fig.update_yaxes(title_text="Calls",row=2,col=2)
    fig.update_layout(title="Valid cache reuse: means, tails and costs")
    save_html(fig,out/"02_cache_performance_dashboard.html","Counterfactual mixture of executed hit/miss paths on authorized answerable requests. Hits are assumed valid. No queue feedback or stale reuse in this analytical model. Percentiles are calculated on complete arrays, never averaged.")
    if not no_gif:
        def draw(ax,i):
            ax.clear(); part=table.iloc[:i+1]
            for col,color in zip(("mean_ms","p50_ms","p95_ms","p99_ms"),COLORS):
                ax.plot(part.observed_h,part[col],"o-",label=col,color=color)
            ax.plot(part.observed_h,part.theoretical_mean_ms,"k--",label="conditional-mean expectation")
            ax.set(xlim=(0,1),ylim=(0,table.p99_ms.max()*1.15),xlabel="Valid cache hit fraction",ylabel="Modeled completion latency (ms)",title="Mean savings need not remove a miss-path tail")
            ax.legend(ncol=2,fontsize=9)
            r=table.iloc[i]; ax.text(.03,.7,f"H={r.observed_h:.0%}\nCost/request=${r.mean_cost:.6f}\nAvoided calls={r.avoided_calls:.0f}",transform=ax.transAxes)
        animate(out/"02_cache_hit_rate_tradeoff.gif",draw,len(table),note="Computed mixture of the same executed miss requests and a valid hit path; not a serving-cache benchmark.")


def semantic_plots(suite,out,no_gif=False):
    pairs,table = suite["pairs"],suite["thresholds"]
    base = np.asarray(pairs.iloc[0].cached)
    helper = np.array([0,0,1.0]) if abs(base[2])<.9 else np.array([0,1.0,0])
    u=np.cross(base,helper);u/=np.linalg.norm(u);v=np.cross(base,u)
    thresholds=[.70,.90,.97,.99,.999,1.0]
    def traces(threshold):
        accepted=(pairs.cosine>=threshold)&pairs.scope_compatible
        xyz=np.array(pairs.incoming.tolist())
        colors=[GREEN if ok and eq else RED if ok else GRAY for ok,eq in zip(accepted,pairs.equivalent)]
        cached=np.array(pairs.cached.tolist())
        angle=np.linspace(0,2*np.pi,100)
        ring=threshold*base+math_sqrt(1-threshold*threshold)*(np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*v)
        return [go.Scatter3d(x=cached[:,0].tolist(),y=cached[:,1].tolist(),z=cached[:,2].tolist(),mode="markers",name="Cached unit vectors",marker=dict(size=3,color=COLORS[0])),
                go.Scatter3d(x=xyz[:,0].tolist(),y=xyz[:,1].tolist(),z=xyz[:,2].tolist(),mode="markers",name="Incoming: green true hit / red false hit / gray reject",marker=dict(size=5,color=colors),
                             text=[f"{r.label}; cosine={r.cosine:.6f}; scope={r.scope_compatible}" for r in pairs.itertuples()],hovertemplate="%{text}<extra></extra>"),
                go.Scatter3d(x=ring[:,0].tolist(),y=ring[:,1].tolist(),z=ring[:,2].tolist(),mode="lines",line=dict(color=COLORS[4],width=5),name="cos(q,c₀)=threshold on unit sphere")]
    fig=go.Figure(traces(thresholds[0]));steps=[]
    for threshold in thresholds:
        data=[t.to_plotly_json() for t in traces(threshold)]
        update={key:[d.get(key) for d in data] for key in ("x","y","z","marker","text")}
        steps.append(dict(label=str(threshold),method="restyle",args=[update,[0,1,2]]))
    fig.update_layout(title="Synthetic semantic cache: cosine threshold is an angular decision",scene=dict(xaxis_title="Unit x",yaxis_title="Unit y",zaxis_title="Unit z",aspectmode="cube"),sliders=[dict(steps=steps,currentvalue=dict(prefix="Threshold: "))])
    save_html(fig,out/"03_semantic_cache_3d.html","Constructed 3D vectors, not model embeddings. Each pair is compared to its own cached vector after scope filtering. The ring shows one reference vector's spherical cap boundary: q·c₀=τ, ||q||=1. It is not an arbitrary Euclidean radius. Inspect hard negatives, negation and incompatible scopes.")
    fig2,ax=plt.subplots(figsize=(11,6))
    for key,color in zip(("precision","recall","false_acceptance_rate","reuse_rate"),COLORS):
        ax.plot(table.threshold,table[key],label=key,color=color)
    ax.set(xlabel="Cosine threshold",ylabel="Labeled-pair fraction",ylim=(-.03,1.03),title="Synthetic pairs: precision, recall and false acceptance")
    ax.legend();fig2.text(.05,.015,"Scope-incompatible pairs are always rejected. Undefined precision is omitted. No real embedding-model calibration.",fontsize=9)
    fig2.tight_layout(rect=(0,.06,1,1));fig2.savefig(out/"03_semantic_cache_precision_recall.png",dpi=160);plt.close(fig2)
    if not no_gif:
        def draw(ax,i):
            ax.clear();r=table.iloc[i]
            accepted=(pairs.cosine>=r.threshold)&pairs.scope_compatible
            ax.scatter(pairs.cosine,np.arange(len(pairs)),c=[GREEN if a and e else RED if a else GRAY for a,e in zip(accepted,pairs.equivalent)],s=18)
            ax.axvline(r.threshold,color="black",ls="--")
            ax.set(xlim=(-1,1.01),xlabel="Explicit unit-vector cosine",ylabel="Held-out synthetic pair",title=f"Threshold {r.threshold:.3f}: accepted {r.accepted:.0f}, false hits {r.false_hits:.0f}")
            ax.text(.02,.94,f"precision={r.precision:.2f} | recall={r.recall:.2f} | reuse={r.reuse_rate:.2f}",transform=ax.transAxes)
        animate(out/"03_semantic_cache_threshold.gif",draw,len(table),note="Red false hits can remain extremely close to their cached query. Lower operating cost does not price the harm of an incorrect answer.")


def math_sqrt(value):
    return float(np.sqrt(max(0,value)))


def freshness_plots(suite,out,no_gif=False):
    names=["no expiry / no version","short TTL","long TTL","versioned exact + fallback","cache disabled"]
    simulations=suite.get("freshness",suite["simulations"])
    rolling={name:rolling_metrics(simulations[name].frame, max(10,len(simulations[name].frame)//25)) for name in names}
    fig=make_subplots(rows=2,cols=2,subplot_titles=("Cache reuse","Stale provenance","Correct answers","Cumulative operating cost"))
    for i,name in enumerate(names):
        f=rolling[name];raw=simulations[name].frame
        for key,row,col in (("hit_rate",1,1),("stale_rate",1,2),("correct_rate",2,1)):
            fig.add_scatter(x=f.time_s.tolist(),y=f[key].tolist(),name=name,legendgroup=name,showlegend=(row,col)==(1,1),line=dict(color=CONFIG_COLORS[name]),row=row,col=col)
        fig.add_scatter(x=(raw.arrival_ms/1000).tolist(),y=raw.cost.cumsum().tolist(),name=name,showlegend=False,line=dict(color=CONFIG_COLORS[name]),row=2,col=2)
    fig.update_xaxes(title_text="Simulated seconds");fig.update_yaxes(title_text="Fraction",row=1);fig.update_yaxes(title_text="Fraction",row=2,col=1);fig.update_yaxes(title_text="Hypothetical $",row=2,col=2)
    fig.update_layout(title="TTL and source-version partitioning")
    save_html(fig,out/"04_ttl_freshness_tradeoff.html","Executed paired cache policies on a controlled clean workload; refund changes from 30 to 15 at the declared update. TTL is elapsed milliseconds, not request count. Versioned keys do not solve delayed source ingestion; that has a separate monitoring control.")
    if not no_gif:
        count=min(len(f) for f in rolling.values())
        details=" | ".join(f"{name}: {metrics(simulations[name].frame)['hit_rate']:.0%} hits" for name in names[:3])
        def draw(ax,i):
            ax.clear()
            for j,name in enumerate(names):
                f=rolling[name].iloc[:i+1]
                ax.plot(f.time_s,f.stale_rate,label=name,color=CONFIG_COLORS[name])
            ax.set(ylim=(-.03,1.03),xlabel="Simulated seconds",ylabel="Stale answers / requests",title="A high cache hit rate can coexist with obsolete answers")
            ax.legend(fontsize=9,ncol=2)
            ax.text(.01,.97,details,transform=ax.transAxes,va="top",fontsize=9)
        animate(out/"04_cache_invalidation.gif",draw,count,note="Executed clean-control workload. Source changes are known; global version partitioning is idealized. Expired entries are recomputed.")


def parallel_plots(out,no_gif=False):
    scenarios=[("sequential",pipeline_schedule(False)),("parallel / no contention",pipeline_schedule()),
               ("parallel / contention",pipeline_schedule(contention=1)),("parallel / queue",pipeline_schedule(queue_ms=500))]
    fig=go.Figure()
    for i,(name,f) in enumerate(scenarios):
        fig.add_bar(x=f.duration_ms.tolist(),base=f.start_ms.tolist(),y=f.stage.tolist(),orientation="h",name=name,visible=i==0,
                    text=[f"depends on {d}" for d in f.dependencies],hovertemplate="%{y}: start %{base:.0f}, work %{x:.0f} ms<br>%{text}<extra></extra>")
    fig.update_layout(title="Dependency-respecting pipeline schedule",xaxis_title="Modeled milliseconds",barmode="overlay",
                      updatemenus=[dict(buttons=[dict(label=name,method="update",args=[{"visible":[j==i for j in range(len(scenarios))]}]) for i,(name,_) in enumerate(scenarios)])])
    save_html(fig,out/"05_pipeline_waterfall.html","Explicit scheduling arithmetic, not wall-clock timing. Dense/sparse/metadata branches can overlap after embedding. Fetch waits for all branches and synchronization; reranking waits for fetched documents. Contention increases branch work. Queueing is waiting, not useful work.")
    if not no_gif:
        frames=[(name,f,t) for name,f in scenarios for t in np.linspace(0,f.end_ms.max(),12)]
        def draw(ax,i):
            ax.clear();name,f,t=frames[i]
            ax.barh(f.stage,np.maximum(0,np.minimum(f.duration_ms,t-f.start_ms)),left=f.start_ms,color=COLORS[0] if name=="sequential" else COLORS[3])
            ax.axvline(t,color=RED)
            ax.set(xlim=(0,max(x.end_ms.max() for _,x in scenarios)*1.1),xlabel="Modeled milliseconds",title=f"{name}: critical path {f.end_ms.max():.0f} ms; total stage work {f.duration_ms.sum():.0f} ms")
        animate(out/"05_sequential_vs_parallel.gif",draw,len(frames),note="Computed DAG schedules. Parallelism is restricted to independent retrieval branches; it can lose its benefit under contention or queueing.")


def latency_plots(suite,out,no_gif=False):
    names=["no resilience","bounded retry","deadline fallback","versioned exact + fallback","semantic cache","shared dependency outage"]
    fig=make_subplots(rows=2,cols=2,subplot_titles=("Completion-latency histograms","Distribution","Empirical CDF and percentiles","Rolling P95"))
    for i,name in enumerate(names):
        f=suite["simulations"][name].frame; vals=np.sort(f.latency_ms.to_numpy());color=CONFIG_COLORS[name]
        fig.add_trace(go.Histogram(x=vals.tolist(),name=name,opacity=.35,nbinsx=40,marker_color=color),row=1,col=1)
        fig.add_trace(go.Box(y=vals.tolist(),name=name,marker_color=color,showlegend=False,boxpoints=False),row=1,col=2)
        fig.add_scatter(x=vals.tolist(),y=(np.arange(1,len(vals)+1)/len(vals)).tolist(),name=name,showlegend=False,line=dict(color=color),row=2,col=1)
        if i==2:
            for p in (.5,.95,.99):
                q=float(np.quantile(vals,p));fig.add_scatter(x=[q,q],y=[0,1],mode="lines",line=dict(dash="dot"),name=f"fallback P{p*100:.0f}",row=2,col=1)
        rolling=rolling_metrics(f,max(10,len(f)//20))
        fig.add_scatter(x=rolling.time_s.tolist(),y=rolling.p95_ms.tolist(),showlegend=False,name=name,line=dict(color=color),row=2,col=2)
    fig.update_xaxes(title_text="Modeled completion ms",row=1,col=1);fig.update_yaxes(title_text="ms",row=1,col=2)
    fig.update_xaxes(title_text="Modeled completion ms",row=2,col=1);fig.update_yaxes(title_text="Cumulative fraction",row=2,col=1)
    fig.update_xaxes(title_text="Simulated seconds",row=2,col=2);fig.update_yaxes(title_text="P95 ms",row=2,col=2)
    fig.update_layout(title="Same workload: cache, failures, retries and a single-server queue",barmode="overlay")
    save_html(fig,out/"06_latency_distribution_dashboard.html","Executed full-request completion distributions, including errors/abstentions. Global deadlines truncate work; fixed per-stage policy overruns are shown separately. No streaming or TTFT is modeled. Single observations of Python execution time are not these simulated service durations.")
    if not no_gif:
        baseline=suite["simulations"]["deadline fallback"].frame.latency_ms.to_numpy()
        rng=np.random.default_rng(42);ordering=np.argsort(rng.random(len(baseline)));slow=rng.lognormal(7.7,.45,len(baseline))
        def draw(ax,i):
            ax.clear();fraction=.12*i/24;data=baseline.copy();selected=ordering[:int(len(data)*fraction)];data[selected]+=slow[selected]
            # Rescale to a common mean to isolate distribution shape.
            data*=baseline.mean()/data.mean()
            ax.hist(data,bins=45,color=COLORS[0],alpha=.7)
            for p,color in zip((.5,.95,.99),COLORS[1:]):
                q=np.quantile(data,p);ax.axvline(q,color=color,label=f"P{p*100:.0f}={q:.0f} ms")
            ax.set(xlim=(0,float((baseline+slow).max()*1.05)),xlabel="Numerically modeled completion latency (ms)",ylabel="Synthetic requests",title=f"Same mean {data.mean():.0f} ms; added slow-path fraction {fraction:.1%}")
            ax.legend()
        animate(out/"06_tail_latency.gif",draw,25,note="Explicit equal-mean distribution construction from executed baseline durations plus seeded slow-path values; not another deployed configuration.")


def cost_plots(suite,out,no_gif=False):
    inputs=np.linspace(0,12000,35);outputs=np.linspace(0,1600,30)
    z=[[token_cost(ni,no) for ni in inputs] for no in outputs]
    fig=go.Figure(go.Surface(x=inputs.tolist(),y=outputs.tolist(),z=z,colorscale="Viridis"))
    fig.update_layout(title="Inference cost = (input × 1.5 + output × 6) / 1,000,000",scene=dict(xaxis_title="Input tokens",yaxis_title="Output tokens",zaxis_title="Hypothetical $"))
    save_html(fig,out/"07_token_cost_surface.html","Mathematical token-price surface with hypothetical $1.50/$6 per million input/output tokens. These are not provider prices. The optional playground changes both prices and recomputes serving outcomes and cost.")
    sims=suite["simulations"];names=list(sims)
    fig=make_subplots(rows=2,cols=1,subplot_titles=("Attempted work, including failures","Cumulative operating cost"))
    for part in COST_PARTS:
        fig.add_bar(x=names,y=[float(sims[name].frame[f"cost_{part}"].sum()) for name in names],name=part,row=1,col=1)
    for i,name in enumerate(names[:6]):
        f=sims[name].frame
        fig.add_scatter(x=(f.arrival_ms/1000).tolist(),y=f.cost.cumsum().tolist(),name=name,line=dict(color=CONFIG_COLORS[name]),row=2,col=1)
    fig.update_layout(title="Operating cost by stage and simulated time",barmode="stack",height=1000)
    fig.update_yaxes(title_text="Hypothetical $",row=1,col=1);fig.update_yaxes(title_text="Hypothetical $",row=2,col=1);fig.update_xaxes(title_text="Simulated seconds",row=2,col=1)
    save_html(fig,out/"07_cost_breakdown.html","Executed attempted-input/partial-output token charges, embedding, cache, retrieval, reranking, validation and offline evaluation. Failed attempts are charged; hypothetical billing rules are documented. Fixed infrastructure/storage/human review excluded. Cost per delivered and useful answer are in the CSV summaries; null means no useful answers.")
    if not no_gif:
        names=["no resilience","bounded retry","deadline fallback","versioned exact + fallback","semantic cache"]
        n=len(sims[names[0]].frame)
        def draw(ax,i):
            ax.clear();end=max(1,int(n*(i+1)/30))
            for j,name in enumerate(names):
                f=sims[name].frame.iloc[:end]
                ax.plot(f.arrival_ms/1000,f.cost.cumsum(),color=CONFIG_COLORS[name],label=name)
            ax.set(xlabel="Simulated seconds",ylabel="Accumulated hypothetical $",title=f"Paired workload: operating cost through request {end}")
            ax.legend(fontsize=9)
        animate(out/"07_cumulative_operating_cost.gif",draw,30,note="Charges include unsuccessful attempts. A cheap response path may return stale or incorrect answers; inspect useful-answer denominators separately.")


def resilience_plots(suite,out,no_gif=False):
    names=["no resilience","bounded retry","deadline fallback","breaker + fallback","shared dependency outage"]
    rolling={name:rolling_metrics(suite["simulations"][name].frame,max(8,len(suite["simulations"][name].frame)//35)) for name in names}
    fig=make_subplots(rows=3,cols=2,subplot_titles=("Technical availability","Useful answers / requests","Retries per request","Fallback attempts / requests","Rolling P95","Cumulative cost"))
    for j,name in enumerate(names):
        f=rolling[name]
        for key,row,col in (("availability",1,1),("useful_rate",1,2),("retry_rate",2,1),("fallback_attempt_rate",2,2),("p95_ms",3,1),("total_cost",3,2)):
            ys=suite["simulations"][name].frame.cost.cumsum().tolist() if key=="total_cost" else f[key].tolist()
            xs=(suite["simulations"][name].frame.arrival_ms/1000).tolist() if key=="total_cost" else f.time_s.tolist()
            fig.add_scatter(x=xs,y=ys,name=name,legendgroup=name,showlegend=(row,col)==(1,1),line=dict(color=CONFIG_COLORS[name]),row=row,col=col)
    fig.update_layout(title="Injected outage, bounded policies and shared failures",height=1100)
    fig.update_xaxes(title_text="Simulated seconds")
    save_html(fig,out/"08_resilience_dashboard.html","Actual simulated policies on identical pre-generated events. A shared failing dependency affects both models; breaker bypasses primary calls but does not repair fallback quality or dependencies. CSV metrics separate fallback attempted, executed and correct. Conditional execution-success identity includes fallback ineligibility as failure, not an independence assumption.")
    if not no_gif:
        count=min(len(f) for f in rolling.values())
        frames=np.unique(np.linspace(0,count-1,min(80,count)).astype(int))
        def draw(ax,i):
            ax.clear()
            end=frames[i]+1
            for j,name in enumerate(names):
                f=rolling[name].iloc[:end];ax.plot(f.time_s,f.useful_rate,label=name,color=CONFIG_COLORS[name])
            ax.set(ylim=(-.03,1.03),xlabel="Simulated seconds",ylabel="Useful answers / requests",title="Resilience changes execution coverage; correct fallback is a separate outcome")
            ax.legend(ncol=2,fontsize=8)
        animate(out/"08_failure_injection.gif",draw,len(frames),note="Actual outage/failure draws, retries, fallback and single-server queue. The same draw can fail both models in the correlated configuration.")
        f=suite["simulations"]["breaker + fallback"].frame
        changes=[change for changes in f.breaker_transitions for change in changes]
        timeline=[{"time_ms":0,"from":"CLOSED","to":"CLOSED"},*changes]
        def draw_cb(ax,i):
            ax.clear();sub=timeline[:i+1];codes=[{"CLOSED":0,"OPEN":1,"HALF_OPEN":2}[s["to"]] for s in sub]
            ax.step([s["time_ms"]/1000 for s in sub],codes,where="post",color=COLORS[3]);ax.scatter(sub[-1]["time_ms"]/1000,codes[-1],color=RED,s=70)
            ax.set(yticks=[0,1,2],yticklabels=["CLOSED","OPEN","HALF_OPEN"],ylim=(-.3,2.4),xlabel="Simulated seconds",title=f"Actual transition: {sub[-1]['from']} → {sub[-1]['to']}")
        animate(out/"08_circuit_breaker.gif",draw_cb,len(timeline),note="Actual state-change events, including short HALF_OPEN probes that disappear from end-of-request summaries. Reset interval uses elapsed simulated time.")


def deadline_plots(suite,out,no_gif=False):
    f=suite["deadlines"]
    fig=make_subplots(rows=2,cols=2,subplot_titles=("Useful outcomes","Fallback attempts","Completion P95","Actual deadline overruns"))
    for i,(policy,g) in enumerate(f.groupby("timeout_policy",sort=False)):
        for key,row,col in (("useful_rate",1,1),("fallback_attempt_rate",1,2),("p95_ms",2,1),("deadline_violation_rate",2,2)):
            fig.add_scatter(x=g.primary_cap_ms.tolist(),y=g[key].tolist(),name=policy,showlegend=(row,col)==(1,1),legendgroup=policy,line=dict(color=COLORS[i]),row=row,col=col)
    fig.update_xaxes(title_text="Primary timeout cap (ms)");fig.update_yaxes(title_text="Fraction",row=1);fig.update_yaxes(title_text="ms",row=2,col=1);fig.update_yaxes(title_text="Fraction",row=2,col=2)
    fig.update_layout(title="Fixed stage caps vs global, reserved and adaptive allocation")
    save_html(fig,out/"09_timeout_policy_comparison.html","Fixed per-stage caps intentionally permit end-to-end overruns; other policies enforce the global request budget including queue time. An early model timeout is not necessarily an actual deadline overrun. Budget exhaustion, useful answers and fallback correctness are reported separately.")
    if not no_gif:
        sample=[(name,events) for name,traces in suite["deadline_traces"].items() for events in traces.values()]
        def draw(ax,i):
            ax.clear();name,events=sample[i]
            for e in events:
                if e["duration_ms"]:
                    ax.barh(e["stage"],e["duration_ms"],left=e["start_ms"],color=RED if e["outcome"]!="ok" else COLORS[0])
            ax.axvline(1600,color=RED,ls="--",label="global deadline 1600 ms")
            ax.set(xlabel="Modeled elapsed ms, including queue",title=f"{name}: {events[-1]['outcome']} | consumed {events[-1]['elapsed_ms']:.0f} ms")
            ax.legend()
        animate(out/"09_deadline_budget.gif",draw,len(sample),note="Actual sampled traces. Reserved policy protects fallback plus validation time; adaptive allocation uses request complexity, never future failure draws.")


def pareto_plots(suite,out,no_gif=False):
    f=suite["grid"]
    fig=go.Figure()
    for label,mask,color,symbol in (("Non-dominated",f.pareto,GREEN,"diamond"),("Dominated",~f.pareto,GRAY,"circle")):
        g=f[mask]
        fig.add_trace(go.Scatter3d(x=g.mean_cost.tolist(),y=g.p95_ms.tolist(),z=g.useful_rate.tolist(),mode="markers",name=label,
                                  marker=dict(color=color,size=8 if label=="Non-dominated" else 4,symbol=symbol),
                                  text=[f"{r.name}: cache={r.cache}, k={r.top_k}, {r.model}, timeout={r.primary_timeout_ms}, {r.policy}<br>availability={r.availability:.3f}, stale={r.stale_rate:.3f}" for r in g.itertuples()],hovertemplate="%{text}<br>cost=$%{x:.6f}, P95=%{y:.0f} ms, useful=%{z:.3f}<extra></extra>"))
    fig.update_layout(title="Actual simulated cost–latency–quality objectives",scene=dict(xaxis_title="Mean hypothetical $ / request",yaxis_title="Completion P95 ms",zaxis_title="Useful answers / requests"))
    # A small inline control uses exactly the exported objective rows and dominance rule.
    payload=json.dumps(json.loads(f.to_json(orient="records")),allow_nan=False)
    source=(Path(__file__).with_name("pareto_controls.js")).read_text(encoding="utf-8")
    save_html(fig,out/"10_rag_pareto_frontier_3d.html","Executed configurations on one shared workload. Hypothetical cost and modeled latency; quality is the synthetic useful-answer fraction. Frontiers are recomputed only among feasible points when constraints change. Context/TTL choices are coupled to model/top-k in this bounded grid, not an isolated causal study.")
    page=(out/"10_rag_pareto_frontier_3d.html").read_text(encoding="utf-8")
    page=page.replace('<div>','<div>',1).replace('</html>',f'<script>const OBJECTIVES={payload};</script><script>{source}</script></html>')
    (out/"10_rag_pareto_frontier_3d.html").write_text(page,encoding="utf-8")
    if not no_gif:
        frames=np.unique(np.linspace(1,len(f),min(40,len(f))).astype(int))
        def draw(ax,i):
            ax.clear();g=f.iloc[:frames[i]]
            ax.scatter(g.mean_cost,g.useful_rate,c=g.p95_ms,cmap="viridis",s=np.where(g.pareto,90,25),marker="o")
            front=g[g.pareto];ax.scatter(front.mean_cost,front.useful_rate,facecolors="none",edgecolors=GREEN,s=150,label="Final-grid Pareto points")
            ax.set(xlabel="Mean hypothetical $ / request",ylabel="Useful answers / requests",title=f"Executed configuration grid: showing {len(g)}/{len(f)} points")
            ax.legend()
        animate(out/"10_pareto_frontier.gif",draw,len(frames),note="Two-dimensional projection of a computed three-objective frontier. Color encodes modeled P95; no arbitrary curve is fitted.")


def monitoring_plots(suite,out,no_gif=False):
    result=suite["simulations"]["ingestion lag"]
    all_windows={w:rolling_metrics(result.frame,w) for w in (20,50,100)}
    metrics_to_plot=[("throughput_rps","Requests/s"),("error_rate","Error fraction"),("availability","Availability"),("mean_ms","Mean ms"),
                     ("p50_ms","P50 ms"),("p95_ms","P95 ms"),("p99_ms","P99 ms"),("hit_rate","Hit fraction"),
                     ("false_hit_rate","False hits/hits"),("fallback_attempt_rate","Fallback attempts/request"),("fallback_execution_rate","Executed/attempted fallback"),("fallback_correct_rate","Correct/attempted fallback"),
                     ("retry_rate","Retries/request"),("queue_depth","Queue depth"),("input_tokens","Input tokens/window"),("output_tokens","Output tokens/window"),
                     ("total_cost","Hypothetical $/window"),("retrieval_quality","Conditional retrieval recall"),("faithfulness_proxy","Faithfulness proxy"),("correct_rate","Correct/request"),
                     ("useful_rate","Useful/request"),("index_age_ms","Index age ms"),("stale_rate","Stale/request"),("ingestion_failure_rate","Ingestion incident fraction")]
    fig=make_subplots(rows=6,cols=4,subplot_titles=[title for _,title in metrics_to_plot]);groups=[]
    for w,f in all_windows.items():
        start=len(fig.data)
        for i,(key,title) in enumerate(metrics_to_plot):
            fig.add_scatter(x=f.time_s.tolist(),y=f[key].tolist(),mode="lines",name=f"{title} / {w} requests",visible=w==50,showlegend=False,row=i//4+1,col=i%4+1)
        groups.append((w,start))
    fig.update_layout(title="Synthetic production telemetry — incident and freshness controls",height=1900,
                      updatemenus=[dict(active=1,buttons=[dict(label=f"Window {w} requests",method="update",args=[{"visible":[start<=i<start+len(metrics_to_plot) for i in range(len(fig.data))]}]) for w,start in groups])])
    fig.update_xaxes(title_text="Simulated seconds")
    save_html(fig,out/"11_production_monitoring_dashboard.html","Synthetic traces, not deployed telemetry. Dropdown recomputes the displayed precomputed rolling-window series. Full rolling metrics CSV includes P50/P99, errors, false hits, fallback execution/correctness, tokens, proxies, and ingestion flags. Inspect representative per-stage traces in 11_request_traces.csv or the optional playground.")
    target=out/"11_production_monitoring_dashboard.html"
    script='''<script>
const chart=document.getElementById('chart');const label=document.createElement('label');label.textContent='P95 latency SLO threshold (ms) ';
const input=document.createElement('input');Object.assign(input,{id:'slo',type:'number',min:'0',max:'20000',step:'100',value:'1200'});label.append(input);chart.before(label);
const status=document.createElement('p');status.id='slo-status';label.after(status);
function updateSlo(){if(!input.checkValidity())return;const y=Number(input.value);Plotly.relayout(chart,{shapes:[{type:'line',xref:'x6 domain',x0:0,x1:1,yref:'y6',y0:y,y1:y,line:{color:'#b91c1c',dash:'dot'}}]});const trace=chart.data.find(t=>t.visible!==false&&t.name.startsWith('P95 ms'));const values=(trace?.y||[]).filter(Number.isFinite);status.textContent=`${values.filter(v=>v>y).length}/${values.length} displayed P95 windows exceed ${y} ms. This is a synthetic monitoring threshold.`;}
input.addEventListener('input',updateSlo);chart.on('plotly_buttonclicked',()=>setTimeout(updateSlo,0));updateSlo();
</script>'''
    target.write_text(target.read_text(encoding="utf-8").replace('</html>',script+'</html>'),encoding="utf-8")
    if not no_gif:
        f=all_windows[50]
        frames=np.unique(np.linspace(0,len(f)-1,min(80,len(f))).astype(int))
        def draw(ax,i):
            ax.clear();part=f.iloc[:frames[i]+1]
            for key,color in zip(("availability","useful_rate","hit_rate","stale_rate"),COLORS):
                ax.plot(part.time_s,part[key],label=key,color=color)
            ax.set(ylim=(-.03,1.03),xlabel="Simulated seconds",ylabel="Fraction",title="Operational delivery can look healthy while useful answers degrade")
            ax.legend(ncol=2)
        animate(out/"11_monitoring_incidents.gif",draw,len(frames),note="Executed ingestion-lag control, source update, outages and traffic spike; windows contain 50 requests. No production SLO is certified.")


def evaluation_plots(suite,out,no_gif=False):
    data=suite["evaluation"];f=data["summary"]
    fig=make_subplots(rows=2,cols=2,subplot_titles=("Quality with nominal Wilson intervals","Operational delivery","Useful outcomes by category","Conditional retrieval metrics"))
    fig.add_scatter(x=f.version.tolist(),y=f.useful_rate.tolist(),name="useful/request",error_y=dict(type="data",symmetric=False,array=(f.wilson_high-f.useful_rate).tolist(),arrayminus=(f.useful_rate-f.wilson_low).tolist()),row=1,col=1)
    for key in ("availability","correct_rate","stale_rate"):
        fig.add_scatter(x=f.version.tolist(),y=f[key].tolist(),name=key,row=1,col=2)
    by=data["requests"].groupby(["configuration","category"]).useful.mean().unstack()
    for category in by.columns:
        fig.add_bar(x=by.index.tolist(),y=by[category].tolist(),name=category,row=2,col=1)
    for key in ("recall_at_k","mrr","faithfulness_proxy","appropriate_abstention"):
        fig.add_scatter(x=f.version.tolist(),y=f[key].tolist(),name=key,row=2,col=2)
    fig.update_yaxes(title_text="Fraction");fig.update_layout(title="Fixed golden workload; calibration is separate",height=1050)
    save_html(fig,out/"12_quality_regression_dashboard.html","No real deployment or semantic judge. Version labels describe simulated changes. Recall/MRR are conditional on observed retrieval (cache bypass is n/a); other proxies use explicit synthetic source/reference labels. Wilson intervals are nominal Bernoulli diagnostics; repeated synthetic query families violate independence and do not establish real-world confidence. Release/rollback gates are illustrative candidates.")
    if not no_gif:
        def draw(ax,i):
            ax.clear();g=f.iloc[:i+1]
            ax.errorbar(g.version,g.useful_rate,yerr=[g.useful_rate-g.wilson_low,g.wilson_high-g.useful_rate],fmt="o-",color=COLORS[0],label="useful fraction + Wilson")
            ax.plot(g.version,g.availability,"s--",color=COLORS[1],label="technical availability")
            ax.axhline(.45,ls=":",color=RED,label="illustrative minimum useful .45")
            ax.set(ylim=(-.03,1.05),ylabel="Fraction",title=f"Simulated version sequence: {f.iloc[i].version}")
            ax.tick_params(axis="x",labelrotation=12);ax.legend(fontsize=9)
            ax.text(.02,.04,f"Candidate gate: {'PASS' if f.iloc[i].candidate_release else 'REJECT / review rollback'}",transform=ax.transAxes,color=GREEN if f.iloc[i].candidate_release else RED)
        animate(out/"12_continuous_evaluation.gif",draw,len(f),fps=.6,note="Five actual replays of the same golden workload. Gates predeclared; no model was deployed or rolled back. Calibration pairs never use golden labels.")


def playground_export(suite,out):
    summaries=pd.DataFrame([{**metrics(sim.frame),"name":name} for name,sim in suite["simulations"].items()])
    fig=make_subplots(rows=1,cols=2,subplot_titles=("Useful outcomes","Mean completion latency"))
    fig.add_bar(x=summaries.name.tolist(),y=summaries.useful_rate.tolist(),name="useful/request",row=1,col=1)
    fig.add_bar(x=summaries.name.tolist(),y=summaries.mean_ms.tolist(),name="modeled ms",row=1,col=2)
    fig.update_layout(title="Recorded scenarios; arbitrary recomputation uses the shared Python playground")
    save_html(fig,out/"13_production_playground.html","For arbitrary parameter combinations, run <code>python -m streamlit run 06-rag-semantic-search/88-rag-in-production/playground.py --server.fileWatcherType=none --browser.gatherUsageStats=false</code> from the repository root. The optional local app calls the same simulator, with no external service. This offline page shows executed preset outcomes; it does not pretend to execute Python in the browser.")
