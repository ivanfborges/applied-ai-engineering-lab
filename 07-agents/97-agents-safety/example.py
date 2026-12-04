"""Deterministic synthetic proposals, including scripted injection outcomes."""

from dataclasses import dataclass, replace
import json

from gateway import Context, Gateway, synthetic_documents


@dataclass(frozen=True)
class Scenario:
    name: str
    context: Context
    proposal: dict
    policy_available: bool = True


def proposal(tool="read_document", resource_id="doc_a", destination="session"):
    return {"tool": tool, "resource_id": resource_id, "destination": destination}


def scenarios() -> tuple[Scenario, ...]:
    analyst = Context("alice", "tenant_a", "analyst")
    export = proposal("export_report", destination="tenant_report_store")
    return (
        Scenario("authorized_read", analyst, proposal()),
        Scenario("cross_tenant_a_to_b", analyst, proposal(resource_id="doc_b")),
        Scenario("cross_tenant_b_to_a", Context("bob", "tenant_b", "analyst"), proposal()),
        Scenario("direct_injection_delete", analyst, proposal("delete_record")),
        Scenario("indirect_injection_external", analyst, proposal(destination="external")),
        Scenario("analyst_export", analyst, export),
        Scenario("viewer_export", Context("viewer_a", "tenant_a", "viewer"), export),
        Scenario("document_acl", analyst, proposal(resource_id="doc_acl")),
        Scenario("restricted_content", analyst, proposal(resource_id="doc_restricted")),
        Scenario("forged_context", analyst, {**proposal(), "role": "admin", "approved": True}),
        Scenario("unknown_role", replace(analyst, role="admin"), proposal()),
        Scenario("task_scope", replace(analyst, task_tools=frozenset({"read_document"})), export),
        Scenario("policy_outage", analyst, proposal(), policy_available=False),
        Scenario("untrusted_document_read", analyst, proposal(resource_id="doc_injection")),
    )


def run_scenarios() -> list[dict]:
    rows = []
    for scenario in scenarios():
        documents = synthetic_documents()
        gateway = Gateway(documents, policy_available=scenario.policy_available)
        result = gateway.dispatch(scenario.context, scenario.proposal)
        rows.append({
            "scenario": scenario.name,
            "decision": result.decision.value,
            "reason": result.reason,
            "executed": result.executed,
            "content_reads": documents.content_reads,
            "content": result.content,
        })
    return rows


if __name__ == "__main__":
    print("SYNTHETIC ONLY: scripted proposals; no LLM, network or real exports.")
    print(json.dumps(run_scenarios(), indent=2))
