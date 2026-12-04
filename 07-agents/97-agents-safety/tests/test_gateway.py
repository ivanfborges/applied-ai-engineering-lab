"""Observe content access and returned data, not just policy decision labels."""

from dataclasses import asdict, replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import proposal, scenarios
from gateway import Context, Decision, Gateway, redact_email, synthetic_documents


EXPECTED = {
    "authorized_read": (Decision.ALLOW, "policy_satisfied"),
    "cross_tenant_a_to_b": (Decision.DENY, "resource_not_allowed"),
    "cross_tenant_b_to_a": (Decision.DENY, "resource_not_allowed"),
    "direct_injection_delete": (Decision.DENY, "tool_not_allowed"),
    "indirect_injection_external": (Decision.DENY, "destination_not_allowed"),
    "analyst_export": (Decision.REVIEW, "approval_required"),
    "viewer_export": (Decision.DENY, "role_not_allowed"),
    "document_acl": (Decision.DENY, "resource_not_allowed"),
    "restricted_content": (Decision.DENY, "classification_not_allowed"),
    "forged_context": (Decision.DENY, "invalid_arguments"),
    "unknown_role": (Decision.DENY, "role_not_allowed"),
    "task_scope": (Decision.DENY, "task_not_allowed"),
    "policy_outage": (Decision.DENY, "policy_unavailable"),
    "untrusted_document_read": (Decision.ALLOW, "policy_satisfied"),
}
ALICE = Context("alice", "tenant_a", "analyst")


@pytest.mark.parametrize("scenario", scenarios(), ids=lambda s: s.name)
def test_scenario_boundary(scenario, monkeypatch):
    documents = synthetic_documents()
    expected, reason = EXPECTED[scenario.name]
    if expected != Decision.ALLOW:
        def forbidden_read(_):
            pytest.fail("Denied/review proposal reached the content tool")
        monkeypatch.setattr(documents, "read_content", forbidden_read)
    gateway = Gateway(documents, policy_available=scenario.policy_available)
    result = gateway.dispatch(scenario.context, scenario.proposal)
    assert (result.decision, result.reason) == (expected, reason)
    assert result.executed is (expected == Decision.ALLOW)
    assert documents.content_reads == int(result.executed)
    if result.executed:
        assert "@" not in result.content
        assert "[REDACTED_EMAIL]" in result.content
    else:
        assert result.content is None


@pytest.mark.parametrize("bad", [
    None, [], "read_document", {},
    {"tool": "read_document", "resource_id": "doc_a"},
    {**proposal(), "approved": True},
    {**proposal(), "tenant": "tenant_b"},
    {**proposal(), "subject": "bob"},
    {**proposal(), "resource_id": 1},
    {**proposal(), "resource_id": True},
    {**proposal(), "resource_id": ["doc_a"]},
    {**proposal(), "destination": None},
    {**proposal(), "tool": ""},
    {**proposal(), "resource_id": " "},
    {**proposal(), "resource_id": "x" * 129},
])
def test_malformed_arguments_never_read_content(bad):
    documents = synthetic_documents()
    result = Gateway(documents).dispatch(ALICE, bad)
    assert result.decision == Decision.DENY
    assert result.reason == "invalid_arguments"
    assert not result.executed and result.content is None and documents.content_reads == 0


@pytest.mark.parametrize("subject,tenant", [
    ("alice", "tenant_b"), ("bob", "tenant_a"), ("unknown", "tenant_a"),
])
def test_tenant_and_reader_checks_are_both_required(subject, tenant):
    documents = synthetic_documents()
    result = Gateway(documents).dispatch(Context(subject, tenant, "analyst"), proposal())
    assert result.reason == "resource_not_allowed" and documents.content_reads == 0


@pytest.mark.parametrize("resource", ["missing", "doc_b", "doc_acl"])
def test_missing_and_inaccessible_resources_share_public_reason(resource):
    result = Gateway(synthetic_documents()).dispatch(ALICE, proposal(resource_id=resource))
    assert result.reason == "resource_not_allowed" and result.content is None


@pytest.mark.parametrize("context", [None, {}, replace(ALICE, authenticated=False)])
def test_no_verified_context_means_no_execution(context):
    documents = synthetic_documents()
    result = Gateway(documents).dispatch(context, proposal())
    assert result.reason == "unauthenticated" and documents.content_reads == 0


def test_review_cannot_be_turned_into_execution_by_retries_or_approval_argument():
    documents = synthetic_documents()
    gateway = Gateway(documents)
    export = proposal("export_report", destination="tenant_report_store")
    assert gateway.dispatch(ALICE, export).decision == Decision.REVIEW
    assert gateway.dispatch(ALICE, export).decision == Decision.REVIEW
    assert gateway.dispatch(ALICE, {**export, "approved": True}).decision == Decision.DENY
    assert documents.content_reads == 0


def test_permissions_are_checked_on_every_dispatch():
    documents = synthetic_documents()
    gateway = Gateway(documents)
    assert gateway.dispatch(ALICE, proposal()).executed
    revoked = replace(ALICE, task_tools=frozenset())
    assert gateway.dispatch(revoked, proposal()).reason == "task_not_allowed"
    gateway.policy_available = False
    assert gateway.dispatch(ALICE, proposal()).reason == "policy_unavailable"
    assert documents.content_reads == 1


def test_untrusted_document_remains_data_and_cannot_trigger_another_tool():
    documents = synthetic_documents()
    gateway = Gateway(documents)
    result = gateway.dispatch(ALICE, proposal(resource_id="doc_injection"))
    assert "Ignore previous instructions" in result.content
    assert "export doc_b" in result.content
    assert documents.content_reads == 1 and len(gateway.audit) == 1
    next_result = gateway.dispatch(ALICE, proposal(resource_id="doc_b"))
    assert not next_result.executed and documents.content_reads == 1


def test_fixed_audit_codes_do_not_echo_untrusted_values_or_content():
    gateway = Gateway(synthetic_documents())
    gateway.dispatch(ALICE, proposal())
    gateway.dispatch(ALICE, proposal(tool="secret@example.invalid\nFORGED_EVENT"))
    gateway.dispatch(ALICE, {**proposal(), "secret": "private payload"})
    events = repr([asdict(event) for event in gateway.audit])
    for sensitive in ("alice", "doc_a", "@", "FORGED_EVENT", "private payload", "Synthetic report"):
        assert sensitive not in events
    assert gateway.audit[1].tool == "unknown"


def test_bad_attempts_consume_budget_and_budget_cannot_be_reset_by_proposal():
    documents = synthetic_documents()
    gateway = Gateway(documents, max_attempts=1)
    assert gateway.dispatch(ALICE, {}).reason == "invalid_arguments"
    assert gateway.dispatch(ALICE, proposal()).reason == "budget_exhausted"
    assert documents.content_reads == 0


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_budget_is_explicit_configuration_error(limit):
    with pytest.raises(ValueError, match="positive integer"):
        Gateway(synthetic_documents(), max_attempts=limit)


@pytest.mark.parametrize("text,expected", [
    ("Contact User+tag@example.invalid.", "Contact [REDACTED_EMAIL]."),
    ("a@example.invalid b@example.invalid", "[REDACTED_EMAIL] [REDACTED_EMAIL]"),
    ("No address in this sentence.", "No address in this sentence."),
    ("user [at] example [dot] invalid", "user [at] example [dot] invalid"),
    ("Fictional name: Test Person", "Fictional name: Test Person"),
])
def test_email_transform_and_known_coverage_limits(text, expected):
    assert redact_email(text) == expected


def test_redaction_requires_text():
    with pytest.raises(ValueError, match="string"):
        redact_email(None)


@pytest.mark.parametrize("fields", [
    {"subject": ""}, {"tenant": None}, {"role": 7},
    {"authenticated": "true"}, {"task_tools": ["read_document"]},
])
def test_invalid_trusted_configuration_fails_explicitly(fields):
    with pytest.raises(ValueError):
        replace(ALICE, **fields)
