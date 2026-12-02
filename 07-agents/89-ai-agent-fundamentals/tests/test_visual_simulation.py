"""Shared-controller reuse, affordability/permission filtering, retries and messages."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab_models as m


def test_analytical_defaults_reused_and_expanded_environment_shared():
    rows = m.comparison_records()
    assert len(rows) == 15
    for scenario in "ABCD":
        workflow = next(r for r in rows if r['mode'] == 'workflow' and r['scenario'] == scenario)
        agent = next(r for r in rows if r['mode'] == 'agent' and r['scenario'] == scenario)
        assert workflow['trace'] == agent['trace']
        for mode in m.study.MODES:
            analytical = m.study.run(mode, scenario)
            visual = next(r for r in rows if r['mode'] == mode and r['scenario'] == scenario)
            assert (visual['status'], visual['cost']) == (analytical.status, analytical.cost)
    expanded = [r for r in rows if r['scenario'] == 'E']
    assert all(r['status'] == 'in_transit' and r['supported'] for r in expanded)
    assert expanded[-1]['trace'][-1]['action'] == 'warehouse'
    assert expanded[-1]['calls'] == 2
    assert expanded[0]['calls'] == expanded[1]['calls'] == 4


def test_permissions_and_remaining_budget_filter_before_scoring():
    # Higher carrier ratio is excluded, allowing affordable support to finish.
    result = m.simulate(scenario='E', expanded=True, budget=5, max_steps=4,
                        permitted=['order', 'support', 'warehouse'])
    assert 'carrier' not in [e['action'] for e in result['trace']]
    assert result['source'] == 'warehouse'
    result = m.simulate(scenario='C', budget=5, failure_probability=1,
                        retries=1, max_steps=4)
    assert result['cost'] <= 5
    assert not result['supported']
    unavailable = m.simulate(scenario='C', primary_available=False, budget=5)
    assert [e['action'] for e in unavailable['trace']] == ['order', 'support']
    assert unavailable['supported']
    denied = m.simulate(scenario='C', permitted=[])
    assert denied['cost'] == denied['calls'] == 0 and not denied['resolved']


def test_affordability_excludes_high_scoring_unaffordable_tool(monkeypatch):
    env = m.study.demo_environment()
    env.costs['carrier'] = 8
    env.information['carrier'] = 8
    monkeypatch.setattr(m.study, 'demo_environment', lambda: env)
    result = m.simulate(scenario='C', budget=5, max_steps=3)
    assert [event['action'] for event in result['trace']] == ['order', 'support']
    assert result['supported'] and result['cost'] == 5


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('budget', [0, 1, 3, 5, 7, 10])
def test_bounded_seeded_recovery(seed, budget):
    kwargs = dict(budget=budget, max_steps=6, seed=seed, failure_probability=.5, retries=1)
    result = m.simulate(**kwargs)
    assert result == m.simulate(**kwargs)
    assert result['cost'] <= budget and result['calls'] <= 6
    assert result['cost'] == sum(e['cost'] for e in result['trace'])
    for action in ['order', 'carrier', 'support']:
        attempts = [e for e in result['trace'] if e['action'] == action]
        assert len(attempts) <= (1 if action == 'order' else 2)
        if len(attempts) > 1:
            assert attempts[0]['observation'] == 'transport_failure'
    if result['resolved']:
        assert result['source'] == 'support' and result['status'] == 'in_transit'
        assert result['trace'][-1]['observation'] == 'in_transit'


def test_missing_evidence_limits_and_retry_exhaustion():
    for mode in m.study.MODES:
        assert not m.simulate(mode, 'D')['resolved']
    result = m.simulate(failure_probability=1, retries=0, budget=10, max_steps=6)
    assert result['calls'] == 3 and not result['resolved']
    repeated = m.simulate(failure_probability=1, retries=1, budget=20, max_steps=6)
    assert repeated['calls'] == 5 and repeated['reason'] == 'no_evidence'
    assert m.simulate(max_steps=0)['reason'] == 'step_limit'
    estimate = m.constraint_estimate(7, 3, trials=10)
    assert 0 <= estimate['success_rate'] <= 1 and estimate['average_cost'] <= 7


def test_actual_message_protocol_validation_and_rework():
    for topology in ('supervisor', 'peer'):
        record = m.coordinate(topology)
        assert record == m.coordinate(topology)
        assert record['complete']
        assert any(not v['valid'] for v in record['validation'])
        assert any(v['valid'] for v in record['validation'])
        assert any(msg['kind'] == 'rework' for msg in record['messages'])
        assert record['message_count'] == len(record['messages'])
        assert record['tool_calls'] == len(record['tools']) == 3
        assert all(msg['sender'] in m.ROLES and msg['recipient'] in m.ROLES for msg in record['messages'])
    assert m.coordinate('supervisor')['message_count'] != m.coordinate('peer')['message_count']
