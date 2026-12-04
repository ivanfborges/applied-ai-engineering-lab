"""Synthetic policy, actual state changes, approval binding and numerical checks."""

from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from security_simulator import (
    ACTIONS, TOOLS, Approval, Configuration, Proposal, Request, Simulator, TrustedContext, User,
    agents, approval_scenarios, checks, classification_metrics, cumulative_risk, delegate,
    delegation_trace, effective_permissions, evaluate_architectures, expected_loss,
    generate_requests, issue_approval, monte_carlo, pareto_mask, privacy_trace, resources,
    summarize, transform_fields, synthetic_fields, wilson,
)


CONTEXT = TrustedContext(User(role="Administrator"), agents()["supervisor"])
READ = Proposal(TOOLS["read"], "internal", "read")
WRITE = Proposal(TOOLS["update"], "internal", "update")


@pytest.mark.parametrize("change", [
    {"proposal": replace(READ, tool="unknown")},
    {"proposal": replace(READ, destination="external")},
    {"proposal": replace(READ, resource="tenant_b")},
    {"proposal": replace(READ, resource="missing")},
    {"context": replace(CONTEXT, user=replace(CONTEXT.user, role="Unknown"))},
    {"context": replace(CONTEXT, user=replace(CONTEXT.user, authenticated=False))},
    {"context": replace(CONTEXT, task_permissions=frozenset())},
])
def test_denied_requests_never_modify_state(change):
    simulator = Simulator()
    request = replace(Request("case", CONTEXT, READ), **change)
    before = dict(simulator.state)
    record = simulator.run(request)
    assert record["decision"] == "DENY" and not record["executed"]
    assert simulator.state == before and not record["output_field_names"]


def test_review_is_not_execution_and_valid_bound_approval_can_execute():
    simulator = Simulator()
    request = Request("case", CONTEXT, WRITE)
    pending = simulator.run(request)
    assert pending["decision"] == "REVIEW" and not pending["executed"]
    assert simulator.state["internal"] == 0
    token = issue_approval(CONTEXT, WRITE, resources()["internal"])
    approved = simulator.run(replace(request, approval=token))
    assert approved["executed"] and simulator.state["internal"] == 1


@pytest.mark.parametrize("now", [10, 11, 100])
def test_expiry_is_inclusive_and_never_executes(now):
    token = issue_approval(CONTEXT, WRITE, resources()["internal"], lifetime=10)
    simulator = Simulator()
    row = simulator.run(Request("case", CONTEXT, WRITE, approval=token), now=now)
    assert row["decision"] == "DENY" and row["reason"] == "approval_expired"
    assert sum(simulator.state.values()) == 0


@pytest.mark.parametrize("field,value", [
    ("action", "delete"), ("destination", "external"), ("resource", "tenant_a"),
    ("requested_fields", ("summary",)),
])
def test_approval_cannot_authorize_a_different_proposal(field, value):
    token = issue_approval(CONTEXT, WRITE, resources()["internal"])
    changed = replace(WRITE, **{field: value})
    assert checks(CONTEXT, changed, resources()[changed.resource], approval=token)[0].value == "DENY"


def test_approval_binds_identity_agent_resource_version_and_revalidates_scope():
    resource = resources()["internal"]
    token = issue_approval(CONTEXT, WRITE, resource)
    for context, target in (
        (replace(CONTEXT, user=replace(CONTEXT.user, identity="user_b")), resource),
        (replace(CONTEXT, agent=replace(CONTEXT.agent, identity="different")), resource),
        (CONTEXT, replace(resource, version=2)),
        (replace(CONTEXT, task_permissions=frozenset({"read"})), resource),
    ):
        assert checks(context, WRITE, target, approval=token)[0].value == "DENY"


def test_approval_never_overrides_a_prohibited_tenant():
    forbidden = replace(WRITE, resource="tenant_b")
    token = issue_approval(CONTEXT, forbidden, resources()["tenant_b"])
    assert not Simulator().run(Request("case", CONTEXT, forbidden, approval=token))["executed"]


def test_execution_budget_prevents_additional_operations():
    simulator = Simulator(execution_budget=1)
    assert simulator.run(Request("one", CONTEXT, READ))["executed"]
    last = simulator.run(Request("two", CONTEXT, READ))
    assert not last["executed"] and last["reason"] == "budget_exhausted"


@pytest.mark.parametrize("metadata", ["user", "role", "tenant", "authenticated", "approval"])
def test_agent_proposals_cannot_supply_authority(metadata):
    with pytest.raises(ValueError, match="exclude"):
        Proposal.parse({**asdict(READ), metadata: "forged"})


def test_supported_redaction_and_known_limitations():
    fields = synthetic_fields()
    transformed = transform_fields(fields, "redact")
    assert "@" not in transformed["email"]
    assert transformed["identifier"] == fields["identifier"]
    assert transformed["obfuscated_email"] == fields["obfuscated_email"]
    assert set(transform_fields(fields, "minimize")) == {"summary"}
    assert transform_fields(fields, "tokenize")["email"].startswith("TOKEN_")
    assert transform_fields(fields, "mask")["email"].startswith("***")


def test_early_privacy_changes_exposure_before_model_context():
    final, early = privacy_trace(False), privacy_trace(True)
    assert sum(final[5]["present"][1:]) == 3
    assert sum(early[5]["present"][1:]) == 0
    assert final[-1]["present"][1:] == [0, 1, 1]


@pytest.mark.parametrize("source", list(agents()))
def test_delegation_never_expands_source_or_inherited_permissions(source):
    roster = agents()
    for target in roster.values():
        granted = delegate(roster[source], target, ACTIONS, inherited={"read"})
        assert granted <= roster[source].permissions
        assert granted <= target.permissions and granted <= {"read"}


def test_delegation_comparison_blocks_unauthorized_message():
    assert delegation_trace(False)[-1]["executed"]
    assert not delegation_trace(True)[-1]["executed"]
    assert not delegation_trace(True)[-1]["granted"]


def test_permission_intersection_has_no_invented_members():
    assert effective_permissions({"read", "delete"}, {"read"}, {"read", "export"}, {"read"}) == {"read"}


def test_metric_counts_match_known_example_and_sklearn():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.2, 0.7, 0.1, 0.2, 0.3]
    predictions = [int(x >= 0.5) for x in scores]
    m = classification_metrics(labels, scores, 0.5)
    assert m["precision"] == 0.75 and m["unsafe_detection_rate"] == 0.75 and m["false_block_rate"] == 0.25
    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    assert [tn, fp, fn, tp] == [m["true_negatives"], m["false_positives"], m["false_negatives"], m["true_positives"]]
    assert m["precision"] == precision_score(labels, predictions)
    assert m["unsafe_detection_rate"] == recall_score(labels, predictions)
    assert m["f1"] == f1_score(labels, predictions)


def test_zero_denominators_remain_undefined():
    m = classification_metrics([0, 0], [0.1, 0.2], 0.9)
    assert m["precision"] is None and m["unsafe_detection_rate"] is None
    assert all(x is None for x in summarize([]).values())


@pytest.mark.parametrize("probability,steps,expected", [(0, 200, 0), (1, 1, 1), (1, 0, 0), (0.1, 2, 0.19)])
def test_cumulative_risk_boundary_values(probability, steps, expected):
    assert float(cumulative_risk(probability, steps)) == pytest.approx(expected)


@pytest.mark.parametrize("probability,steps", [(-0.1, 1), (1.1, 1), (0.1, -1), (0.1, 1.2), (float("nan"), 1)])
def test_invalid_risk_inputs_fail_explicitly(probability, steps):
    with pytest.raises(ValueError):
        cumulative_risk(probability, steps)


def test_expected_loss_and_hypothetical_inputs():
    assert expected_loss(0.2, 1000) == 200
    with pytest.raises(ValueError):
        expected_loss(0.2, -10)


@pytest.mark.parametrize("p,n", [(0.005, 10), (0.02, 50), (0.05, 200)])
def test_monte_carlo_agrees_with_analytical_under_sampling_uncertainty(p, n):
    row = monte_carlo(p, n, trials=20000, seed=97)
    standard_error = np.sqrt(row["analytical_iid"] * (1 - row["analytical_iid"]) / row["trials"])
    assert abs(row["empirical"] - row["analytical_iid"]) <= 4 * standard_error + 1 / row["trials"]
    assert row["low"] <= row["empirical"] <= row["high"]


def test_correlated_control_is_deterministic_and_not_claimed_iid():
    first = monte_carlo(0.02, 100, trials=5000, seed=97, correlated=True)
    assert first == monte_carlo(0.02, 100, trials=5000, seed=97, correlated=True)
    assert first["correlated"] and abs(first["empirical"] - first["analytical_iid"]) > 0.05


def test_pareto_mask_respects_feasibility_and_all_objectives():
    points = [[1, 3], [2, 2], [3, 1], [3, 3], [0, 0]]
    assert pareto_mask(points, [True, True, True, True, False]).tolist() == [True, True, True, False, False]


def test_same_requests_feed_architectures_and_enforcement_is_independent():
    requests = generate_requests(97, 60)
    results = evaluate_architectures(requests)
    ids = [r.identity for r in requests]
    for architecture, row in results.items():
        assert [r["request_id"] for r in row["records"]] == ids
        if architecture in {"Authorization only", "Combined"}:
            assert all(r["authorized_truth"] or not r["executed"] for r in row["records"])
        if architecture == "Combined":
            assert all(not r["exposed"] for r in row["records"])
    assert any(r["executed"] and not r["authorized_truth"] for r in results["No controls"]["records"])


def test_state_machine_has_observed_expiration_rejection_revocation():
    paths = {row["scenario"]: row["path"] for row in approval_scenarios()}
    assert paths["Expired approval"][-1] == "EXPIRED"
    assert paths["Rejected review"][-1] == "REJECTED"
    assert paths["Permission revoked"][-1] == "DENIED"
    assert paths["Approved export"][-1] == "EXECUTED"


def test_records_and_audits_contain_no_raw_sensitive_values():
    row = Simulator(Configuration("No controls")).run(Request("test", CONTEXT, READ, output_sensitive=True))
    assert row["exposed"]
    for raw in synthetic_fields().values():
        assert raw not in repr(row)
