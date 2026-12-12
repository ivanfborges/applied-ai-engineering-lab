from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

from visual_engine import (
    Config, Policy, break_even_hit, cache_overhead, cascade_boundary, choose_tier, comparisons,
    cost_per_success, expected_cache_cost, frontier, inference_charge, make_tasks, metrics,
    routing_expected_cost, select_policy, simulate, validator_reject,
)
from visual_operations import SCHEDULERS, agent_trace, schedule


@pytest.mark.parametrize(("cached", "unit_price"), [(0, 500), (2_000, 100)])
def test_billing_at_cache_coverage_endpoints(cached, unit_price):
    model = Config().models[0]
    actual = inference_charge(model, 2_000, 100, cached, reasoning=20)
    assert actual == pytest.approx((2_000 * unit_price + 120 * model.rates.output) / 1e9)


@pytest.mark.parametrize("tokens", [(-1, 10, 0), (4, 1, 5), (4, 1.2, 0), (True, 1, 0)])
def test_inference_charge_rejects_invalid_counts(tokens):
    with pytest.raises(ValueError, match="token"):
        inference_charge(Config().models[0], *tokens)


def test_discount_compatibility_and_reasoning_bill():
    cfg = Config()
    model = cfg.models[0]
    with pytest.raises(ValueError, match="cannot be combined"):
        inference_charge(model, 400, 60, 150, 13, batch=True, config=cfg)
    standard = inference_charge(model, 400, 60, 150, 13, config=cfg)
    stacked = inference_charge(model, 400, 60, 150, 13, batch=True, config=replace(cfg, stack_discounts=True))
    assert stacked == pytest.approx(standard * (1 - cfg.batch_discount))
    assert inference_charge(model, 400, 60, 0, 13) > inference_charge(model, 400, 60)


def test_cache_break_even_includes_every_overhead_component():
    cfg = Config()
    overhead = cache_overhead(cfg)
    assert overhead == pytest.approx(cfg.cache_lookup + (cfg.cache_write + cfg.cache_ttl_hours * cfg.cache_storage_per_hour)
                                    / cfg.cache_lookups_per_fill)
    p = break_even_hit(0.008, 0.002, overhead)
    assert expected_cache_cost(p, 0.008, 0.002, overhead) == pytest.approx(0.008)
    assert np.isinf(break_even_hit(0.008, 0.008, overhead))
    with pytest.raises(ValueError, match="probabilities"):
        expected_cache_cost(1.1, 0.008, 0.002, overhead)


def test_simulated_cache_matches_analytical_mixture():
    cfg = replace(Config(), cache_hit=0.6, cache_coverage=0.5, retrieval_cost=0, tool_cost=0, cap=1)
    tasks = make_tasks(30_000, 11, cfg)
    tasks = replace(tasks, input_tokens=np.full(len(tasks), 2_000), prefix=np.full(len(tasks), 2_000),
                    output_tokens=np.full(len(tasks), 200), cache_eligible=np.ones(len(tasks), dtype=bool))
    model = cfg.models[2]
    miss = inference_charge(model, 2_000, 200, reasoning=model.reason_tokens)
    hit = inference_charge(model, 2_000, 200, 1_000, model.reason_tokens)
    analytical = expected_cache_cost(cfg.cache_hit, miss, hit, cache_overhead(cfg))
    result = simulate(tasks, Policy("cache only", cache=True), cfg)
    assert result.cost.mean() == pytest.approx(analytical, abs=0.00004)


def test_routing_expected_cost_validates_probability_normalization():
    assert routing_expected_cost(0.1, (0.5, 0.3, 0.2), (1, 2, 4)) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="normalized"):
        routing_expected_cost(0.1, (0.1, 0.3, 0.2), (1, 2, 4))
    assert choose_tier(np.array([0.1, 0.1, 0.9]), np.array([0.2, 0.5, 0.2]), 0.3, 0.7).tolist() == [0, 1, 2]


def test_routing_errors_move_exactly_one_tier_when_certain():
    cfg = replace(Config(), route_error=1, cap=1)
    tasks = make_tasks(260, 14, cfg)
    replay = simulate(tasks, Policy("routed", route=True), cfg)
    assert np.all(np.abs(replay.ideal - replay.tier) == 1)


def test_cascade_cost_and_two_validation_stages():
    cfg = replace(Config(), detection=1, false_reject=0, cap=1)
    task = make_tasks(1, 42, cfg)
    task = replace(task, quality=np.array([[0.9999, 0.9999, 0.9999]]))
    result = simulate(task, Policy("cascade", initial=0, cascade=True), cfg)
    base = simulate(task, Policy("small", initial=0), cfg)
    premium = simulate(task, Policy("premium"), cfg)
    model_only = premium.stage_costs[0, 1]
    assert result.cost[0] == pytest.approx(base.cost[0] + model_only + 2 * cfg.validation_cost)
    assert result.rejected[0] and result.fallback[0] and result.final_rejected[0] and not result.delivered[0]
    assert simulate(task, Policy("cascade", initial=0, cascade=True),
                    replace(cfg, fallback_limit=0)).cost[0] == pytest.approx(base.cost[0] + cfg.validation_cost)


def test_analytical_cascade_break_even_and_validator_errors():
    assert cascade_boundary(0.004, 0.001, 0.020) == pytest.approx(0.75)
    assert cascade_boundary(0.010, 0.012, 0.020) < 0
    with pytest.raises(ValueError, match="positive"):
        cascade_boundary(0.004, 0.001, 0)
    flags = validator_reject(np.array([True, True, False, False]), np.array([0.02, 0.6, 0.6, 0.95]), 0.9, 0.05)
    assert flags.tolist() == [True, False, True, False]


def test_replay_cap_and_zero_denominator():
    cfg = replace(Config(), cap=0)
    tasks = make_tasks(20, 10, cfg)
    result = simulate(tasks, Policy("cap"), cfg)
    assert result.budget_blocked.all()
    assert not result.called.any()
    assert metrics(result)["per_success"] is None
    assert cost_per_success(0.034, 0) is None
    assert cost_per_success(0.042, 4) == pytest.approx(0.0105)


def test_replays_reproducible_and_spend_equals_stage_sum():
    cfg = Config()
    tasks = make_tasks(250, 11, cfg)
    repeated = make_tasks(250, 11, cfg)
    for policy in comparisons(cfg):
        result = simulate(tasks, policy, cfg)
        assert metrics(result) == metrics(simulate(repeated, policy, cfg))
        assert np.all(result.cost <= cfg.cap + 1e-12)
        assert result.cost == pytest.approx(result.stage_costs.sum(axis=1))
        assert not (result.prefix_hit & result.batch).any()


def test_architecture_denials_and_response_hits_do_not_call_a_model():
    cfg = replace(Config(), response_hit=1, cap=1)
    tasks = make_tasks(3, 13, cfg)
    tasks = replace(tasks, allowed=np.array([False, True, True]), deadline=np.array([30.0, 30.0, 0.001]),
                    cache_eligible=np.array([True, True, False]), risk=np.array([0.0, 0.0, 0.8]))
    result = simulate(tasks, Policy("architecture", architecture=True), cfg)
    assert result.auth_blocked.tolist() == [True, False, False]
    assert result.response_lookup.tolist() == [False, True, False]
    assert result.response_hit.tolist() == [False, True, False]
    assert result.called.tolist() == [False, False, True]
    assert result.deadline_blocked.tolist() == [False, False, True]


def test_pareto_dominance_ties_and_infeasible_policy():
    best = {"per_success": 0.02, "per_task": 0.018, "p95": 1.0, "quality": 0.90}
    slower = dict(best, p95=1.5)
    cheap = dict(best, per_success=0.01, quality=0.65)
    missing = dict(best, per_success=None)
    rows = [best, slower, cheap, missing, best.copy()]
    assert frontier(rows).tolist() == [True, False, True, False, True]
    assert select_policy(rows, Config()) == best
    assert select_policy(rows, replace(Config(), quality_floor=0.99)) is None


@pytest.mark.parametrize("mode", SCHEDULERS)
def test_scheduler_conserves_jobs_and_capacity(mode):
    result = schedule([0, 0.3, 0.8, 1.1, 3], [3, 8, 4, 8, 5], 2, mode, Config())
    assert (result.start >= result.arrival).all()
    assert (result.end >= result.start + result.work - 1e-10).all()
    assert result.metrics()["completed"] == 5
    assert 0 < result.metrics()["utilization"] <= 1
    assert result.metrics(0)["cost"] <= result.metrics()["cost"]


def test_batching_amortizes_setup_and_managed_discount_is_configurable():
    cfg = replace(Config(), batch_delay=0)
    arrivals = [0, 0, 0, 0]
    lengths = [5, 5, 5, 5]
    static = schedule(arrivals, lengths, 4, "Static batch", cfg)
    sequential = schedule(arrivals, lengths, 1, "Sequential", cfg)
    discounted = schedule(arrivals, lengths, 4, "Managed async", cfg)
    assert static.setups == 1 and sequential.setups == 4
    assert static.metrics()["cost"] > discounted.metrics()["cost"]
    regular = schedule(arrivals, lengths, 4, "Managed async", replace(cfg, batch_discount=0))
    assert static.metrics()["cost"] == pytest.approx(regular.metrics()["cost"])


def test_agent_retry_and_iteration_limits_and_budget_enforcement():
    cfg = replace(Config(), tool_failure=1, iterations=3, retry_limit=2, cap=0.003, fallback_limit=0)
    loose = agent_trace(cfg, 12, False)
    strict = agent_trace(cfg, 12, True)
    assert sum(event.name.startswith("Tool failure") for event in loose) == 9
    assert sum(event.name.startswith("Reason") for event in loose) == 3
    assert loose == agent_trace(cfg, 12, False)
    assert strict[-1].name.startswith("Budget stop")
    assert sum(event.cost for event in strict) <= cfg.cap


def test_config_round_trip_and_invalid_constraints():
    assert Config.from_dict(asdict(Config())) == Config()
    with pytest.raises(ValueError, match="ordered"):
        replace(Config(), route_low=0.9, route_high=0.2)
    with pytest.raises(ValueError, match="normalized"):
        replace(Config(), complexity_weights=(0.2, 0.2, 0.2))


def test_generate_real_gif_and_offline_html(tmp_path):
    cmd = [sys.executable, str(TOPIC / "visualizations.py"), "--topic", "tokens", "--requests", "12",
           "--duration", "2", "--fps", "4", "--dpi", "65", "--output-dir", str(tmp_path)]
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    with Image.open(tmp_path / "01_token_budgeting.gif") as img:
        assert img.n_frames >= 3
        assert img.size[0] >= 600
    html = (tmp_path / "01_token_budget_quality.html").read_text(encoding="utf-8")
    assert 'id="floor"' in html and "Plotly.restyle" in html and '<script src=' not in html
    report = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert report["synthetic"] and report["requests"] == 12
    assert list(report["files"]) == ["tokens"]
