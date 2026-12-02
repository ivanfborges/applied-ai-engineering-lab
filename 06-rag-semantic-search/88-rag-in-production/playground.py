"""Optional local UI; every serving control calls the shared Python simulator."""
from dataclasses import asdict
import pandas as pd
import streamlit as st

from production_rag_simulator import Config, generate_workload, metrics, simulate
from visual_experiments import rolling_metrics

st.set_page_config(page_title="Production RAG playground",layout="wide")
st.title("Production RAG playground")
st.caption("Synthetic serving experiment. No LLM, API, database or production telemetry. All service durations, behavior and prices are assumptions.")

with st.sidebar:
    st.header("Paired workload")
    n=st.number_input("Request volume",100,10000,1000,100,key="requests")
    seed=st.number_input("Random seed",0,100000,42,key="seed")
    repetition=st.slider("Query repetition probability",0.0,1.0,.75,.05,key="repetition")
    popularity=st.selectbox("Query popularity",["skewed","uniform"],key="popularity")
    cache=st.selectbox("Response cache",["none","exact","semantic"],index=1,key="cache")
    ttl=st.number_input("Cache TTL (seconds)",1,3600,30,key="ttl",disabled=cache=="none")
    threshold=st.slider("Semantic cosine threshold",.70,1.0,.97,.005,key="threshold",disabled=cache!="semantic")
    versioned=st.checkbox("Partition cache by knowledge version",True,key="versioned")
    st.header("Retrieval and generation")
    k=st.slider("Retrieval top-k",1,12,4,key="k")
    quality=st.slider("Synthetic retrieval quality",.1,1.0,.86,.01,key="quality")
    context=st.number_input("Context token cap",0,12000,1200,100,key="context")
    model=st.selectbox("Model routing strategy",["adaptive","small","large"],key="model")
    input_price=st.number_input("Hypothetical input $ / million tokens",0.0,100.0,1.5,.5,key="input_price")
    output_price=st.number_input("Hypothetical output $ / million tokens",0.0,100.0,6.0,.5,key="output_price")
    st.header("Reliability and budgets")
    primary=st.slider("Primary failure probability",0.0,1.0,.06,.01,key="primary")
    fallback=st.slider("Fallback failure probability",0.0,1.0,.04,.01,key="fallback")
    shared=st.slider("Shared dependency failure probability",0.0,1.0,0.0,.01,key="shared")
    deadline=st.number_input("Global request deadline (ms)",200,10000,1600,100,key="deadline")
    policy=st.selectbox("Resilience policy",["none","retry","fallback","breaker"],index=2,key="policy")
    window=st.selectbox("Rolling window (requests)",[20,50,100],index=1,key="window")
    slo=st.number_input("Latency SLO threshold (ms)",100,10000,1200,100,key="slo")


@st.cache_data(max_entries=12,show_spinner=False)
def workload_for(n,seed,repetition,popularity):
    return generate_workload(n,seed,repetition,popularity)


@st.cache_data(max_entries=12,show_spinner=False)
def replay(n,seed,repetition,popularity,config):
    workload=workload_for(n,seed,repetition,popularity)
    return simulate(workload,config,trace_ids={0,1,2,int(n*.38),int(n*.60),int(n*.75)})


config=Config("interactive",cache=cache,ttl_ms=ttl*1000,threshold=threshold,versioned=versioned,
              top_k=k,retrieval_quality=quality,context_tokens=context,model=model,
              primary_failure=primary,fallback_failure=fallback,shared_failure=shared,
              deadline_ms=deadline,input_price=input_price,output_price=output_price,policy=policy)
with st.spinner("Replaying the same pre-generated request events"):
    result=replay(int(n),int(seed),repetition,popularity,config)
m=metrics(result.frame)
items=[("Cache hit rate",m["hit_rate"]),("False hits / hits",m["false_hit_rate"]),("Technical availability",m["availability"]),
       ("Correct / requests",m["correct_rate"]),("Useful / requests",m["useful_rate"]),("Abstention rate",m["abstention_rate"]),("Stale / requests",m["stale_rate"])]
with st.container(horizontal=True):
    for label,value in items:st.metric(label,"n/a" if value is None else f"{value:.1%}",border=True)
with st.container(horizontal=True):
    st.metric("P95 completion",f"{m['p95_ms']:.0f} ms",border=True)
    st.metric("P99 completion",f"{m['p99_ms']:.0f} ms",border=True)
    st.metric("Total hypothetical cost",f"${m['total_cost']:.5f}",border=True)
    st.metric("Cost / useful answer","n/a" if m["cost_per_useful"] is None else f"${m['cost_per_useful']:.6f}",border=True)
    st.metric("Latency SLO violations",f"{(result.frame.latency_ms>slo).mean():.1%}",border=True)
st.caption(f"Measured Python replay: {result.python_ms:.1f} ms; this is separate from the modeled request latencies. Cached app results retain that execution's timing.")
rolling=rolling_metrics(result.frame,int(window)).set_index("time_s")
st.line_chart(rolling[["availability","useful_rate","hit_rate","stale_rate"]],x_label="Simulated seconds",y_label="Fraction",alt="Rolling technical delivery, useful outcomes, cache reuse and stale provenance")
st.line_chart(rolling[["p50_ms","p95_ms","p99_ms"]],x_label="Simulated seconds",y_label="Modeled completion milliseconds",alt="Rolling completion latency percentiles")
costs=pd.DataFrame({"hypothetical_cost":[result.frame[c].sum() for c in result.frame if c.startswith("cost_")]},index=[c[5:] for c in result.frame if c.startswith("cost_")])
st.bar_chart(costs,alt="Attempted operating cost by pipeline component")
st.subheader("Inspect a sampled request")
selected=st.selectbox("Correlation request ID",list(result.traces),key="trace_id")
st.dataframe(pd.DataFrame(result.traces[selected]),alt="Stage timings, costs, deadline and breaker observations for the selected request")
st.dataframe(result.frame[["request_id","category","phase","status","reason","correct","useful","cache_kind","stale","latency_ms","cost"]].head(200),alt="First 200 synthetic request outcomes")
with st.expander("Assumptions and active configuration"):
    st.write("One worker with FIFO waiting and client deadline expiration; idealized trusted authorization fingerprints. Global knowledge versions do not guarantee that ingestion has finished. Semantic vectors and correctness/support labels are constructed. These controls rerun Python; they do not estimate vendor pricing, real model quality or production capacity.")
    st.json(asdict(config))
