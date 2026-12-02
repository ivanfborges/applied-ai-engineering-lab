"""Independent arithmetic and serving invariants for the production visual lab."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import production_rag_simulator as s
import visual_experiments as e


def fixture_workload():
    source=s.generate_workload(5,88)
    r=replace(source.requests[0],id=0,arrival_ms=0,category=0,intent=0,query="same query",tenant="a",permission="readers",authorized=True,
              complexity=.2,cold_ms=0,primary_ms=250,fallback_ms=150,retrieval_ms=50,rank_u=.01,retrieval_u=.99,
              primary_u=(.99,)*3,primary_quality_u=(.01,)*3,fallback_u=.99,fallback_quality_u=.01,shared_u=.99,validation_u=.5,phase="normal")
    return s.Workload((r,),1e9,88,"fixture")


def test_lifecycle_five_real_paths():
    result=e.lifecycle_examples();f=result.frame
    assert f.loc[0,"useful"] and f.loc[1,"cache_kind"]=="exact"
    assert f.loc[2,"fallback_attempted"] and f.loc[2,"fallback_executed"] and f.loc[2,"fallback_correct"]
    assert f.loc[3,"status"]=="abstain" and not f.loc[3,"generation_eligible"]
    assert f.loc[4,"deadline_exceeded"] and not f.loc[4,"useful"]
    assert all(result.traces.values())


@pytest.mark.parametrize("field,value",[("tenant","b"),("permission","other")])
def test_authorization_scope_partitions_response_cache(field,value):
    w=fixture_workload();r=w.requests[0];second=replace(r,id=1,arrival_ms=5000,**{field:value})
    f=s.simulate(replace(w,requests=(r,second)),s.Config()).frame
    assert not f.loc[1,"cache_hit"]


def test_authorization_gate_precedes_cache():
    w=fixture_workload();r=w.requests[0]
    f=s.simulate(replace(w,requests=(r,replace(r,id=1,arrival_ms=5000,authorized=False))),s.Config()).frame
    assert f.loc[1,"status"]=="denied" and not f.loc[1,"cache_hit"] and f.loc[1,"primary_attempts"]==0


def test_ttl_version_and_stale_classification():
    w=fixture_workload();r=w.requests[0];w=replace(w,requests=(r,replace(r,id=1,arrival_ms=5000)),update_ms=3000)
    safe=s.simulate(w,s.Config()).frame
    unsafe=s.simulate(w,s.Config(versioned=False,ttl_ms=None)).frame
    expired=s.simulate(w,s.Config(versioned=False,ttl_ms=100)).frame
    assert not safe.loc[1,"cache_hit"] and safe.loc[1,"answer"].endswith("15")
    assert unsafe.loc[1,"cache_hit"] and unsafe.loc[1,"stale"] and not unsafe.loc[1,"correct"]
    assert expired.loc[1,"cache_kind"]=="expired" and not expired.loc[1,"stale"]


def test_wrong_answer_is_not_technical_failure():
    w=fixture_workload();r=replace(w.requests[0],primary_quality_u=(.99,)*3,validation_u=.95)
    f=s.simulate(replace(w,requests=(r,)),s.Config(cache="none")).frame
    assert f.loc[0,"status"]=="answer" and f.loc[0,"technical_success"] and not f.loc[0,"correct"]
    assert not f.loc[0,"faithfulness_proxy"]


def test_unsupported_answers_and_correct_abstention():
    w=fixture_workload();r=replace(w.requests[0],category=5,validation_u=0)
    f=s.simulate(replace(w,requests=(r,)),s.Config(cache="none")).frame
    assert f.loc[0,"status"]=="abstain" and f.loc[0,"appropriate_abstention"] and f.loc[0,"task_success"]
    assert not f.loc[0,"useful"]


@pytest.mark.parametrize("policy",["none","retry","fallback","breaker"])
def test_global_deadlines_and_bounded_attempts(policy):
    f=s.simulate(s.generate_workload(80),s.Config(policy=policy,cache="none",deadline_ms=600)).frame
    assert (f.latency_ms<=600+1e-8).all()
    assert (f.primary_attempts<=3).all() and (f.retries<=2).all()


def test_retry_attempts_use_pregenerated_events_and_are_charged():
    w=fixture_workload();r=replace(w.requests[0],primary_u=(0,.99,.99))
    f=s.simulate(replace(w,requests=(r,)),s.Config(cache="none",policy="retry",deadline_ms=2500)).frame
    assert f.loc[0,"primary_attempts"]==2 and f.loc[0,"retries"]==1 and f.loc[0,"useful"]
    assert f.loc[0,"cost_primary"]>0 and f.loc[0,"input_tokens"]>r.query_tokens


def test_common_dependency_can_fail_both_models():
    w=fixture_workload()
    f=s.simulate(w,s.Config(cache="none",shared_failure=1,deadline_ms=2500)).frame
    assert f.loc[0,"fallback_attempted"] and f.loc[0,"fallback_executed"]
    assert not f.loc[0,"fallback_completed"] and not f.loc[0,"fallback_correct"]
    assert f.loc[0,"cost_primary"]>0 and f.loc[0,"cost_fallback"]>0


def test_breaker_closed_open_halfopen_success_and_reopen():
    b=s.CircuitBreaker(2,100)
    assert b.allow(0)
    b.observe(False,0);b.observe(False,10)
    assert b.state=="OPEN" and not b.allow(109)
    assert b.allow(110) and b.state=="HALF_OPEN"
    b.observe(False,111);assert b.state=="OPEN" and not b.allow(210)
    assert b.allow(211);b.observe(True,212)
    assert b.state=="CLOSED" and b.failures==0


def test_breaker_actual_events_include_halfopen_probe():
    w=fixture_workload();r=w.requests[0]
    rows=tuple(replace(r,id=i,arrival_ms=i*5000,query=str(i),primary_u=(0,)*3 if i<4 else (.99,)*3) for i in range(8))
    f=s.simulate(replace(w,requests=rows),s.Config(cache="none",policy="breaker",breaker_reset_ms=6000)).frame
    states={c["to"] for changes in f.breaker_transitions for c in changes}
    assert {"OPEN","HALF_OPEN","CLOSED"}<=states


def test_token_cost_and_zero_denominator():
    assert s.token_cost(1000,200,2,5)==pytest.approx(.003)
    f=s.simulate(fixture_workload(),s.Config(context_tokens=0,validator_recall=1,cache="none")).frame
    assert s.metrics(f)["cost_per_useful"] is None and s.metrics(f)["total_cost"]>0
    with pytest.raises(ValueError):s.token_cost(-1,2)


def test_price_changes_charge_same_events():
    w=fixture_workload()
    low=s.simulate(w,s.Config(cache="none",input_price=1,output_price=2)).frame
    high=s.simulate(w,s.Config(cache="none",input_price=3,output_price=6)).frame
    assert high.loc[0,"cost_primary"]==pytest.approx(3*low.loc[0,"cost_primary"])
    assert high.loc[0,"latency_ms"]==low.loc[0,"latency_ms"] and high.loc[0,"answer"]==low.loc[0,"answer"]


def test_event_cost_and_latency_ledgers():
    r=e.lifecycle_examples()
    for key,events in r.traces.items():
        row=r.frame.set_index("request_id").loc[int(key)]
        assert sum(e["duration_ms"] for e in events)==pytest.approx(row.latency_ms)
        assert sum(e["cost"] for e in events)==pytest.approx(row.cost)
        assert row.cost==pytest.approx(sum(row[f"cost_{p}"] for p in s.COST_PARTS))


def test_full_distribution_percentiles_and_conditional_identity():
    r=s.simulate(s.generate_workload(100),s.Config(cache="none"))
    m=s.metrics(r.frame)
    assert m["p95_ms"]==pytest.approx(np.quantile(r.frame.latency_ms,.95))
    assert m["conditional_success_identity"]==pytest.approx(m["observed_generation_execution_success"])


def test_cosine_pairs_scope_threshold_and_empty_precision():
    pairs=e.semantic_pairs(42,40)
    for r in pairs.itertuples():
        assert np.linalg.norm(r.cached)==pytest.approx(1) and np.linalg.norm(r.incoming)==pytest.approx(1)
        assert np.dot(r.cached,r.incoming)==pytest.approx(r.cosine)
    table=e.threshold_table(pairs,[.7,.97,1])
    assert (table.cross_scope_hits==0).all() and (table.accepted.diff().dropna()<=0).all()
    assert table.iloc[1].false_hits>0 and table.iloc[-1].accepted==0 and np.isnan(table.iloc[-1].precision)


def test_dag_dependency_critical_path_and_contention():
    sequential=s.pipeline_schedule(False);parallel=s.pipeline_schedule();busy=s.pipeline_schedule(contention=2)
    assert parallel.end_ms.max()<sequential.end_ms.max()<busy.end_ms.max()
    for r in parallel.itertuples():
        assert all(r.start_ms>=parallel.set_index("stage").loc[d,"end_ms"] for d in r.dependencies)
    assert parallel.set_index("stage").loc["fetch","start_ms"]==285


def test_pareto_ties_and_wilson_oracles():
    assert s.pareto_mask([1,2,2,1],[1,2,.5,1],[.8,.7,1,.8]).tolist()==[True,False,True,True]
    assert s.wilson(90,100)==pytest.approx((.8256343385,.9447708629))
    assert s.wilson(0,10)[0]==pytest.approx(0) and s.wilson(10,10)[1]==pytest.approx(1)
    with pytest.raises(ValueError):s.wilson(0,0)


def test_seed_reproducibility_excludes_actual_python_clock():
    w=s.generate_workload(60,17)
    assert w==s.generate_workload(60,17)
    a=s.simulate(w,s.Config(),trace_ids=range(10));b=s.simulate(w,s.Config(),trace_ids=range(10))
    assert s.deterministic_digest(s.records(a.frame))==s.deterministic_digest(s.records(b.frame))
    assert s.deterministic_digest(a.traces)==s.deterministic_digest(b.traces)


def test_calibration_and_golden_are_distinct_and_not_deployments():
    eout=e.evaluation_experiment(42,quick=True)
    assert all(p.startswith("calibration-") for p in eout["calibration_pairs"].id)
    assert all(r.query.startswith("golden/") for r in eout["golden"].requests)
    assert len(eout["summary"])==5 and len(eout["golden_labels"])==100
    assert "reference_answer" in eout["golden_labels"][0]
    assert eout["summary"].iloc[2].useful_rate < eout["summary"].iloc[1].useful_rate


@pytest.mark.parametrize("kwargs",[{"deadline_ms":0},{"threshold":2},{"primary_failure":float("nan")},{"cache":"redis"},{"top_k":0},{"retries":3},{"versioned":1}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):s.Config(**kwargs)


def test_invalid_workload_and_empty_metrics():
    with pytest.raises(ValueError):s.generate_workload(0)
    with pytest.raises(ValueError):s.generate_workload(10,repetition=2)
    w=fixture_workload();r=w.requests[0]
    with pytest.raises(ValueError):s.simulate(replace(w,requests=(r,r)),s.Config())
