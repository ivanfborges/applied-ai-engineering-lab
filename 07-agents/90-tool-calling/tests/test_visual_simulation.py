"""Independent mathematical oracles and offline execution-boundary checks."""

from pathlib import Path
import sys

import httpx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tool_calling_simulation as sim


def test_masking_preserves_valid_ratios_and_zeroes_invalid_mass():
    result = sim.constrained_distribution([.3,.2,.5], [True,True,False])
    np.testing.assert_allclose(result, [.6,.4,0])
    assert result.sum() == pytest.approx(1)
    assert result[0]/result[1] == pytest.approx(.3/.2)


@pytest.mark.parametrize("weights,valid", [([1,1],[True,False]), ([-1,2],[True,True]),
    ([np.nan,1],[True,True]), ([.5,.5],[False,False]), ([1],[True,False])])
def test_invalid_distributions_raise(weights,valid):
    with pytest.raises(ValueError):
        sim.constrained_distribution(weights,valid)


def test_truth_table_has_one_allowed_corner_and_reasons_for_every_denial():
    table = sim.authorization_table()
    assert len(table) == 8 and table.execute.sum() == 1
    assert table[table.execute][["valid","authorized","business"]].values.tolist() == [[1,1,1]]
    assert table.reason.str.len().min() > 0


def test_real_strict_and_lax_validation_includes_bool_coercion():
    data = sim.validation_comparison().set_index("input")
    assert data.loc['string "12345"', "strict"] == "reject"
    assert data.loc['string "12345"', "lax"] == "accept -> 12345"
    assert data.loc["Boolean true", "strict"] == "reject"
    assert data.loc["Boolean true", "lax"] == "accept -> 1"
    for label in ("negative integer","missing argument","extra argument"):
        assert data.loc[label].tolist() == ["reject","reject"]


def test_security_results_have_actual_pass_fail_retry_events_and_no_unauthorized_execution():
    cases = {r["scenario"]: r for r in sim.security_scenarios()}
    assert len(cases) == 11
    assert cases["valid"]["requests"] == 1
    assert cases["transient recovery"]["requests"] == 2
    assert cases["timeout"]["requests"] == 3
    assert cases["permanent HTTP 403"]["requests"] == 1
    for name in ("unknown tool","missing argument","incorrect type","extra argument","unauthorized","business embargo"):
        assert cases[name]["requests"] == 0
        assert all(e["stage"] != "execute" for e in cases[name]["events"])
    assert cases["malformed output"]["events"][-1]["stage"] == "output"
    assert cases["transient recovery"]["events"][5]["status"] == "retry"


def test_visual_dispatch_rejects_wrong_resource_and_tool_permission():
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json={"process_id":67890,"status":"pending"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        denied=sim.dispatch_trace(sim.proposal(),sim.PolicyContext(tools=frozenset()),client)
        assert denied["error"]=="forbidden" and not calls
        wrong=sim.dispatch_trace(sim.proposal(),sim.PolicyContext(),client)
    assert wrong["error"]=="wrong_resource" and len(calls)==1


def test_chain_rule_and_losses():
    cumulative=sim.reliability_chain([.98,.95,.99,.97])
    assert cumulative[-1]==pytest.approx(.8940393)
    losses=np.r_[1.,cumulative[:-1]]-cumulative
    assert losses.sum()+cumulative[-1]==pytest.approx(1)


@pytest.mark.parametrize("rates", [[1,1,1], [1,1,1,2], [1,1,np.nan,1]])
def test_invalid_reliability_inputs_raise(rates):
    with pytest.raises(ValueError):
        sim.reliability_chain(rates)


def test_retry_monte_carlo_matches_analytical_oracles_and_is_reproducible():
    first=sim.retry_simulation(42,10000)
    pd.testing.assert_frame_equal(first,sim.retry_simulation(42,10000))
    assert len(first)==100
    assert first.sampling_error.abs().max()<.025
    independent=first[first.model=="independent"]
    np.testing.assert_allclose(independent.expected_under_model, 1-independent.failure_probability**independent.max_attempts)
    persistent=first[first.model=="persistent_outage"]
    np.testing.assert_allclose(persistent.expected_under_model,1-persistent.failure_probability)
    assert (first.ci_low<=first.empirical).all() and (first.ci_high>=first.empirical).all()
    assert not first.empirical.equals(sim.retry_simulation(43,10000).empirical)


@pytest.mark.parametrize("counts", [(0,10),(10,10),(5,10)])
def test_wilson_bounds_are_finite_and_cover_observed_fraction(counts):
    low,high=sim.wilson_interval(*counts)
    assert 0<=low<=counts[0]/counts[1]<=high<=1


@pytest.mark.parametrize("durations", [(2,3,4),(1,2,12),(4,2,1)])
def test_schedule_has_correct_critical_path_and_parallel_speedup(durations):
    table=sim.execution_schedule(durations)
    totals=table.groupby("strategy").total.first()
    assert totals["sequential"]==sum(durations)
    assert totals["parallel"]==max(durations)
    assert totals["dependent"]==max(sum(durations[:2]),durations[2])
    dependent=table[table.strategy=="dependent"].set_index("tool")
    assert dependent.loc["B","start"]==dependent.loc["A","finish"]
    assert dependent.loc["C","start"]==0


@pytest.mark.parametrize("durations", [(1,2),(1,-2,3),(1,np.inf,3)])
def test_invalid_durations_raise(durations):
    with pytest.raises(ValueError):
        sim.execution_schedule(durations)


def test_capped_backoff_and_full_jitter_distribution():
    rng=sim.rng_for(42,99)
    assert [sim.retry_delay("exponential",k,1,4,rng) for k in range(5)]==[1,2,4,4,4]
    samples=np.array([sim.retry_delay("full_jitter",4,1,4,rng) for _ in range(10000)])
    assert (samples>=0).all() and (samples<=4).all()
    assert abs(samples.mean()-2)<.05


def test_retry_traffic_respects_attempt_limits_and_stops_on_recovery():
    data=sim.retry_traffic()
    pd.testing.assert_frame_equal(data,sim.retry_traffic())
    for (policy,client),events in data.groupby(["policy","client"]):
        assert events.iloc[0].timestamp==0 and len(events)<=6
        assert events.success.sum()<=1
        if events.success.any():
            assert events.iloc[-1].success and events.iloc[-1].timestamp>=5
    jitter=data[(data.policy=="full_jitter") & (data.attempt==2)].timestamp
    assert jitter.nunique()>1
    assert data[(data.policy=="exponential") & (data.attempt==2)].timestamp.nunique()==1


def test_idempotency_commits_once_despite_lost_acknowledgment():
    results=sim.idempotency_simulation()
    final=results[results.attempt==2].set_index("idempotent")
    assert final.loc[True,"balance"]==900 and final.loc[True,"executions"]==1
    assert final.loc[False,"balance"]==800 and final.loc[False,"executions"]==2
    assert final.loc[True,"deduplicated"]
    assert (results[results.attempt==1].response=="lost after commit").all()


def test_routing_metrics_use_explicit_denominators_and_full_class_set():
    cases,metrics,matrix,summary=sim.tool_evaluation()
    assert len(cases)==500 and matrix.shape==(5,5) and matrix.sum()==500
    assert summary["accuracy"]==pytest.approx(np.trace(matrix)/500)
    assert summary["unnecessary_call_rate"]==pytest.approx((100-matrix[4,4])/100)
    assert summary["missed_required_call_rate"]==pytest.approx(matrix[:4,4].sum()/400)
    assert metrics.support.tolist()==[100]*5
    pd.testing.assert_frame_equal(cases,sim.tool_evaluation()[0])


def test_pareto_oracle_covers_ties_dominance_and_undefined_cost():
    frame=pd.DataFrame({"p95_latency":[1,2,1,2,0],"cost_per_success":[1,2,1,.5,np.nan],"completion_rate":[.9,.8,.9,1,0]}).astype(float)
    original=frame.copy(deep=True)
    assert sim.pareto_mask(frame).tolist()==[True,False,True,True,False]
    pd.testing.assert_frame_equal(frame,original)


def test_tradeoff_extremes_deadline_cost_and_paired_reproducibility():
    frame=sim.production_tradeoffs(trials=2000)
    pd.testing.assert_frame_equal(frame,sim.production_tradeoffs(trials=2000))
    assert len(frame)==16 and (frame.p95_latency<=3).all()
    np.testing.assert_allclose(frame.mean_cost,frame.mean_attempts*.01)
    np.testing.assert_allclose(frame.cost_per_success,frame.mean_cost/frame.completion_rate)
    assert frame.groupby("max_attempts").get_group(1).completion_rate.nunique()==1
    failed=sim.production_tradeoffs(trials=100,p=1)
    assert failed.cost_per_success.isna().all() and not failed.pareto.any()
    assert (sim.production_tradeoffs(trials=100,p=0).completion_rate==1).all()
    no_time=sim.production_tradeoffs(trials=100,deadline=.1)
    assert (no_time.mean_attempts==0).all() and (no_time.completion_rate==0).all()


@pytest.mark.parametrize("kwargs", [{"p":-1},{"p":np.nan},{"duration":0},{"deadline":-1},{"base":-1},{"cost":-1}])
def test_invalid_tradeoff_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        sim.production_tradeoffs(trials=100,**kwargs)
