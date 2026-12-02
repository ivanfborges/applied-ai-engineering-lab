"""Executed scenario tables and independent labels, using one shared serving core."""
from dataclasses import asdict, replace
import itertools

import numpy as np
import pandas as pd

from from_scratch import unit_vector
from production_rag_simulator import (CENTERS, Config, Workload, generate_workload, reference,
                                      metrics, pareto_mask, records, simulate, wilson)


def semantic_pairs(seed=42, n=160, split="calibration"):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        category = i % 5
        cached = np.array(unit_vector(CENTERS[category]+rng.normal(0, .008, 3)))
        equivalent = i%4 < 2
        same_scope = i%10 != 0
        incoming = unit_vector(cached+rng.normal(0, .009 if equivalent else .003, 3)) if i%4 != 3 else unit_vector(CENTERS[(category+1)%5]+rng.normal(0, .03, 3))
        label = "equivalent" if equivalent else "different date / negation / condition" if i%4 == 2 else "unrelated"
        rows.append({"id":f"{split}-{i}", "category":category, "cached":cached.tolist(), "incoming":list(incoming),
                     "cosine":float(np.clip(np.dot(cached, incoming), -1, 1)), "equivalent":equivalent,
                     "scope_compatible":same_scope, "label":label,
                     "cached_query":"Refund before 30 days?" if category == 0 else f"Category {category}, condition A",
                     "incoming_query":("Refund after 30 days?" if category == 0 else f"Category {category}, condition B") if not equivalent else "Equivalent phrasing"})
    return pd.DataFrame(rows)


def threshold_table(pairs, thresholds=None):
    rows = []
    for threshold in np.linspace(.7, 1, 31) if thresholds is None else thresholds:
        accepted = (pairs.cosine >= threshold) & pairs.scope_compatible
        positive = pairs.equivalent & pairs.scope_compatible
        negative = ~pairs.equivalent & pairs.scope_compatible
        tp = int((accepted & positive).sum())
        fp = int((accepted & negative).sum())
        rows.append({"threshold":float(threshold), "accepted":int(accepted.sum()), "true_hits":tp, "false_hits":fp,
                     "precision":tp/int(accepted.sum()) if accepted.any() else None,
                     "recall":tp/int(positive.sum()) if positive.any() else None,
                     "false_acceptance_rate":fp/int(negative.sum()) if negative.any() else None,
                     "reuse_rate":float(accepted.mean()), "hypothetical_saved_cost":int(accepted.sum())*(.003-.00002),
                     "cross_scope_hits":int((accepted & ~pairs.scope_compatible).sum())})
    return pd.DataFrame(rows)


def lifecycle_examples():
    base = generate_workload(5, seed=88, repetition=1)
    rows = []
    first = replace(base.requests[0], arrival_ms=0, category=0, intent=0, query="refund/common",
                    tenant="tenant-a", permission="readers", authorized=True, cold_ms=0,
                    primary_ms=300, fallback_ms=180, retrieval_ms=70, rank_u=.01, retrieval_u=.99,
                    primary_u=(.99,)*3, primary_quality_u=(.01,)*3, fallback_u=.99,
                    fallback_quality_u=.01, validation_u=.5, complexity=.4, phase="normal")
    rows += [first, replace(first, id=1, arrival_ms=5000)]
    rows += [replace(first, id=2, arrival_ms=10000, query="fallback-case", primary_u=(0,)*3),
             replace(first, id=3, arrival_ms=15000, query="retrieval-case", retrieval_u=0),
             replace(first, id=4, arrival_ms=20000, query="deadline-case", primary_ms=5000, fallback_ms=5000)]
    workload = Workload(tuple(rows), 1e9, 88, "lifecycle")
    config = Config("lifecycle scenarios", model="large", timeout_policy="fixed", primary_timeout_ms=1800, deadline_ms=1200)
    return simulate(workload, config, trace_ids=range(5))


def named_configurations():
    base = Config()
    return [replace(base, name="no resilience", cache="none", policy="none"),
            replace(base, name="bounded retry", cache="none", policy="retry"),
            replace(base, name="deadline fallback", cache="none"),
            replace(base, name="breaker + fallback", cache="none", policy="breaker"),
            base, replace(base, name="semantic cache", cache="semantic", threshold=.97),
            replace(base, name="no expiry / no version", ttl_ms=None, versioned=False),
            replace(base, name="short TTL", ttl_ms=3000, versioned=False),
            replace(base, name="long TTL", ttl_ms=90000, versioned=False),
            replace(base, name="cache disabled", cache="none"),
            replace(base, name="shared dependency outage", cache="none", policy="breaker", shared_failure=.10),
            replace(base, name="ingestion lag", ingestion_lag_ms=25000)]


def grid_configurations(quick=False):
    configs = []
    cells = itertools.product(("none", "exact", "semantic"), (2,6), ("small", "large"),
                              (400,900), ("none", "fallback"), (False,True))
    for i, (cache, k, model, timeout, policy, rerank) in enumerate(cells):
        configs.append(Config(f"config-{i:03}", cache=cache, ttl_ms=3000 if k==2 else 30000,
                              threshold=.90 if not rerank else .995, top_k=k, model=model,
                              context_tokens=400 if model=="small" else 1600,
                              primary_timeout_ms=timeout, policy=policy, rerank=rerank))
    return configs[::6] if quick else configs


def hit_rate_experiment(baseline, lifecycle, seed=42):
    eligible = baseline[baseline.authorized & baseline.answerable].reset_index(drop=True)
    if eligible.empty:
        raise ValueError("cache mixture needs authorized answerable requests")
    hit = lifecycle[lifecycle.cache_hit].iloc[0]
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(len(eligible)))
    rows, distributions = [], {}
    for h in np.linspace(0,1,21):
        mask = np.zeros(len(eligible), dtype=bool)
        mask[order[:int(round(h*len(mask)))]] = True
        latency = np.where(mask, hit.latency_ms, eligible.latency_ms)
        cost = np.where(mask, hit.cost, eligible.cost)
        useful = np.where(mask, True, eligible.useful)
        observed_h = float(mask.mean())
        rows.append({"target_h":float(h), "observed_h":observed_h, "mean_ms":float(latency.mean()),
                     "theoretical_mean_ms":observed_h*hit.latency_ms+(1-observed_h)*eligible.latency_ms.mean(),
                     **{f"p{p}_ms":float(np.quantile(latency,p/100)) for p in (50,95,99)},
                     "total_cost":float(cost.sum()), "mean_cost":float(cost.mean()),
                     "cost_per_useful":float(cost.sum()/useful.sum()) if useful.any() else None,
                     "avoided_calls":int((eligible.primary_attempts+eligible.fallback_attempted)[mask].sum())})
        distributions[float(h)] = latency.tolist()
    return pd.DataFrame(rows), distributions


def evaluation_experiment(seed=42, quick=False):
    calibration_pairs = semantic_pairs(seed+17, 120, "calibration")
    calibration = threshold_table(calibration_pairs)
    feasible = calibration[(calibration.precision >= .95)&(calibration.accepted >= 5)]
    threshold = float(feasible.sort_values("reuse_rate", ascending=False).iloc[0].threshold) if len(feasible) else None
    gold = generate_workload(100 if quick else 240, seed+1001, repetition=.2, split="golden", spacing_ms=10000)
    versions = [Config("v1 baseline", cache="none", deadline_ms=2500),
                Config("v2 retrieval", cache="none", retrieval_quality=.98, top_k=6, deadline_ms=2500),
                Config("v3 short context", cache="none", retrieval_quality=.98, context_tokens=180, deadline_ms=2500),
                Config("v4 aggressive cache", cache="semantic", threshold=.8, retrieval_quality=.98, ttl_ms=100000, deadline_ms=2500),
                Config("v5 corrected", cache="exact" if threshold is None else "semantic", threshold=1 if threshold is None else threshold,
                       retrieval_quality=.98, top_k=6, deadline_ms=2500)]
    summaries, requests = [], []
    for cfg in versions:
        result = simulate(gold, cfg)
        summary = metrics(result.frame)
        low, high = wilson(int(result.frame.useful.sum()), len(result.frame))
        # Illustrative gates predeclared before evaluating this golden fixture.
        baseline_quality = summaries[0]["useful_rate"] if summaries else summary["useful_rate"]
        accepted = (summary["useful_rate"] >= .45 and summary["useful_rate"] >= baseline_quality-.05
                    and summary["availability"] >= .85 and summary["stale_rate"] <= .01 and summary["p95_ms"] <= 2500)
        summaries.append({"version":cfg.name, **summary, "wilson_low":low, "wilson_high":high,
                          "candidate_release":accepted, "configuration":asdict(cfg)})
        requests += records(result.frame)
    labels=[{"id":r.id,"question":r.query,"category":r.category,"authorization_scope":[r.tenant,r.permission],
             "authorized":r.authorized,"answerable":r.category!=5,
             "reference_answer":reference(r.category,r.intent,2 if r.arrival_ms>=gold.update_ms else 1),
             "relevant_document_ids":[f"doc-{r.category}-{r.intent}"] if r.category!=5 else []} for r in gold.requests]
    return {"summary":pd.DataFrame(summaries), "requests":pd.DataFrame(requests), "golden":gold,"golden_labels":labels,
            "calibration_pairs":calibration_pairs, "calibration":calibration,
            "selected_threshold":threshold, "policy":"disable semantic reuse if precision >= .95 with >=5 accepted calibration pairs is infeasible"}


def rolling_metrics(frame, window=50):
    if type(window) is not int or window < 2:
        raise ValueError("window must be integer >=2")
    rows = []
    for end in range(min(window,len(frame)), len(frame)+1, max(1,window//4)):
        part = frame.iloc[max(0,end-window):end]
        summary = metrics(part)
        rows.append({"time_s":float(part.arrival_ms.iloc[-1]/1000),
                     "throughput_rps":len(part)/max(.001,(part.arrival_ms.iloc[-1]-part.arrival_ms.iloc[0])/1000),
                     "error_rate":1-summary["availability"], "queue_depth":float(part.queue_depth.mean()),
                     "index_age_ms":float(part.index_age_ms.max()), "expired_rate":float((part.cache_kind=="expired").mean()),
                     "ingestion_failure_rate":float(part.ingestion_incident.mean()),
                     "retrieval_quality":summary["recall_at_k"], **summary})
    return pd.DataFrame(rows)


def run_suite(workload, quick=False, groups=None):
    groups = set(groups or ("lifecycle","cache","semantic-cache","ttl","parallel","latency","cost","fallback","deadlines","pareto","monitoring","evaluation","playground"))
    trace_ids = {0,1,2,3,4, *[int(len(workload.requests)*fraction) for fraction in (.15,.30,.38,.46,.60,.65,.75,.80)]}
    simulations = {c.name:simulate(workload,c,trace_ids) for c in named_configurations()}
    grid_rows = []
    for config in grid_configurations(quick) if "pareto" in groups else []:
        result = simulate(workload,config)
        grid_rows.append({**asdict(config), **metrics(result.frame)})
    grid = pd.DataFrame(grid_rows)
    if not grid.empty:
        grid["pareto"] = pareto_mask(grid.mean_cost,grid.p95_ms,grid.useful_rate)
    deadline_rows, deadline_traces = [], {}
    for timeout_policy in ("fixed","global","reserved","adaptive") if "deadlines" in groups else ():
        for cap in (250,500,850,1300):
            config = Config(f"{timeout_policy}/{cap}", cache="none", timeout_policy=timeout_policy, primary_timeout_ms=cap)
            result = simulate(workload,config,trace_ids={2,3})
            deadline_rows.append({"timeout_policy":timeout_policy,"primary_cap_ms":cap,**metrics(result.frame)})
            deadline_traces[config.name] = result.traces
    lifecycle = lifecycle_examples()
    hits, hit_distributions = hit_rate_experiment(simulations["deadline fallback"].frame,lifecycle.frame,workload.seed) if "cache" in groups else (pd.DataFrame(),{})
    pairs = semantic_pairs(workload.seed+19,120 if quick else 240,"held-out-pairs")
    evaluation = evaluation_experiment(workload.seed,quick) if "evaluation" in groups else {}
    freshness = {}
    if "ttl" in groups:
        clean = tuple(replace(r,arrival_ms=i*3000,phase="normal",authorized=True,cold_ms=0,
                              primary_u=(.99,)*3,primary_quality_u=(.01,)*3,fallback_u=.99,
                              retrieval_u=.99,rank_u=.01,validation_u=.5) for i,r in enumerate(workload.requests))
        clean_workload = Workload(clean,clean[int(.6*len(clean))].arrival_ms,workload.seed,"clean-freshness")
        for config in named_configurations():
            if config.name in {"no expiry / no version","short TTL","long TTL","versioned exact + fallback","cache disabled"}:
                c=replace(config,model="large",primary_failure=0,fallback_failure=0,deadline_ms=3000)
                freshness[c.name]=simulate(clean_workload,c)
    return {"simulations":simulations,"grid":grid,"deadlines":pd.DataFrame(deadline_rows),
            "deadline_traces":deadline_traces,"lifecycle":lifecycle,"hits":hits,"hit_distributions":hit_distributions,
            "pairs":pairs,"thresholds":threshold_table(pairs),"evaluation":evaluation,"freshness":freshness}
