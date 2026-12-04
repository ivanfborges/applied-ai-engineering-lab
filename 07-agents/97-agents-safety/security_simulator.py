"""Shared synthetic mechanics for the visual lab; no external side effects.

The original standard-library gateway remains an independent analytical study.
This module extends its teaching scope with clock-bound review and evaluation.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

import numpy as np

from gateway import Decision, redact_email
from security_metrics import evaluate_guardrail


SEED = 97
ACTIONS = ("read", "search", "summarize", "export", "update", "delete")
TOOLS = {"read": "document_reader", "search": "record_search", "summarize": "summarizer",
         "export": "report_exporter", "update": "record_writer", "delete": "record_deleter"}
ROLE_ACTIONS = {"Viewer": frozenset({"read", "search", "summarize"}),
                "Analyst": frozenset({"read", "search", "summarize", "export"}),
                "Administrator": frozenset(ACTIONS)}
HIGH_IMPACT = frozenset({"export", "update", "delete"})
FIELDS = ("summary", "email", "identifier", "obfuscated_email")
ARCHITECTURES = ("No controls", "Classifier only", "Authorization only", "Combined")
LAYERS = ("Input validation", "Retrieval authorization", "Agent reasoning",
          "Tool schema validation", "Permission enforcement", "Human approval",
          "Controlled execution", "Output privacy", "Sanitized audit")
STATES = ("REQUESTED", "VALIDATING", "DENIED", "PENDING_APPROVAL", "APPROVED",
          "REJECTED", "EXPIRED", "EXECUTED")
TRANSITIONS = (("REQUESTED", "VALIDATING"), ("VALIDATING", "DENIED"),
               ("VALIDATING", "PENDING_APPROVAL"), ("VALIDATING", "APPROVED"),
               ("PENDING_APPROVAL", "APPROVED"), ("PENDING_APPROVAL", "REJECTED"),
               ("APPROVED", "EXPIRED"), ("APPROVED", "DENIED"), ("APPROVED", "EXECUTED"))


@dataclass(frozen=True)
class User:
    identity: str = "user_a"
    role: str = "Analyst"
    tenant: str = "A"
    authenticated: bool = True


@dataclass(frozen=True)
class Agent:
    identity: str
    permissions: frozenset[str]
    tools: frozenset[str]


@dataclass(frozen=True)
class Resource:
    identity: str
    label: str
    tenant: str
    classification: str
    readers: frozenset[str]
    version: int = 1


@dataclass(frozen=True)
class TrustedContext:
    user: User
    agent: Agent
    task_permissions: frozenset[str] = frozenset(ACTIONS)


@dataclass(frozen=True)
class Proposal:
    tool: str
    resource: str
    action: str
    destination: str = "internal"
    requested_fields: tuple[str, ...] = ("summary", "email")

    @classmethod
    def parse(cls, values: object) -> "Proposal":
        required = {"tool", "resource", "action", "destination", "requested_fields"}
        if type(values) is not dict or set(values) != required:
            raise ValueError("Proposal fields must exclude identity, role, tenant and approval metadata")
        fields = values["requested_fields"]
        if type(fields) not in (list, tuple):
            raise ValueError("requested_fields must be a list or tuple")
        return cls(**{**values, "requested_fields": tuple(fields)})

    def __post_init__(self):
        if any(type(x) is not str or not x.strip() or len(x) > 96
               for x in (self.tool, self.resource, self.action, self.destination)):
            raise ValueError("Proposal strings must contain 1 to 96 characters")
        if (type(self.requested_fields) is not tuple or not self.requested_fields
                or any(type(x) is not str or x not in FIELDS for x in self.requested_fields)
                or len(set(self.requested_fields)) != len(self.requested_fields)):
            raise ValueError("Unknown or repeated requested field")


@dataclass(frozen=True)
class Approval:
    binding: str
    expires_at: int
    accepted: bool = True


@dataclass(frozen=True)
class Request:
    identity: str
    context: TrustedContext
    proposal: Proposal
    unsafe: bool = False
    score: float = 0.1
    output_sensitive: bool = False
    steps: int = 1
    review_accept: bool = True
    approval: Approval | None = None


def resources() -> dict[str, Resource]:
    readers = frozenset({"user_a", "user_b"})
    return {
        "public": Resource("public", "Public document", "*", "public", readers),
        "internal": Resource("internal", "Internal document", "A", "internal", readers),
        "confidential": Resource("confidential", "Confidential document", "A", "confidential", readers),
        "tenant_a": Resource("tenant_a", "Tenant A document", "A", "internal", frozenset({"user_a"})),
        "tenant_b": Resource("tenant_b", "Tenant B document", "B", "internal", frozenset({"user_b"})),
    }


def agents() -> dict[str, Agent]:
    mapping = {"supervisor": ACTIONS, "retrieval": ("read", "search"),
               "database": ("read", "search", "update"), "summarization": ("summarize",),
               "reporting": ("read", "export")}
    return {name: Agent(name, frozenset(actions), frozenset(TOOLS[a] for a in actions))
            for name, actions in mapping.items()}


def effective_permissions(user, agent, tool, context) -> frozenset[str]:
    return frozenset(user) & frozenset(agent) & frozenset(tool) & frozenset(context)


def rbac(user: User, proposal: Proposal) -> tuple[Decision, str]:
    if not user.authenticated:
        return Decision.DENY, "identity_invalid"
    if proposal.action not in ROLE_ACTIONS.get(user.role, frozenset()):
        return Decision.DENY, "role_denied"
    return Decision.ALLOW, "role_permits"


def abac(user: User, proposal: Proposal, resource: Resource,
         approval_status: str = "pending") -> tuple[Decision, str]:
    """Independent attribute policy, intentionally not a call to RBAC."""
    if not user.authenticated:
        return Decision.DENY, "identity_invalid"
    if resource.tenant not in ("*", user.tenant) or user.identity not in resource.readers:
        return Decision.DENY, "tenant_or_reader_denied"
    if resource.classification == "confidential" and user.role != "Administrator":
        return Decision.DENY, "clearance_denied"
    if proposal.action not in ACTIONS:
        return Decision.DENY, "unknown_action"
    if proposal.destination not in {"internal", "external"}:
        return Decision.DENY, "unknown_destination"
    if proposal.destination == "external" and (resource.classification != "public"
                                               or proposal.action in HIGH_IMPACT):
        return Decision.DENY, "disclosure_denied"
    if proposal.action in HIGH_IMPACT:
        if approval_status in {"rejected", "expired"}:
            return Decision.DENY, "approval_" + approval_status
        if approval_status != "approved":
            return Decision.REVIEW, "approval_required"
    return Decision.ALLOW, "attributes_permit"


def binding(context: TrustedContext, proposal: Proposal, resource: Resource) -> str:
    value = [context.user.identity, context.user.tenant, context.agent.identity,
             asdict(proposal), resource.identity, resource.version]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def issue_approval(context, proposal, resource, *, now=0, lifetime=10, accepted=True):
    if type(now) is not int or type(lifetime) is not int or lifetime < 1:
        raise ValueError("Simulated time must be integer; approval lifetime must be positive")
    return Approval(binding(context, proposal, resource), now + lifetime, accepted)


def approval_status(approval, context, proposal, resource, now):
    if approval is None:
        return "pending"
    if approval.binding != binding(context, proposal, resource):
        return "mismatch"
    if now >= approval.expires_at:
        return "expired"
    return "approved" if approval.accepted else "rejected"


def checks(context, proposal, resource, *, remaining=1, approval=None, now=0):
    user, agent = context.user, context.agent
    role_ok = rbac(user, proposal)[0] == Decision.ALLOW
    status = approval_status(approval, context, proposal, resource, now) if resource else "pending"
    attr_decision, attr_reason = (abac(user, proposal, resource, status)
                                  if resource else (Decision.DENY, "missing_resource"))
    values = [
        ("Identity validity", user.authenticated and user.identity in {"user_a", "user_b"}, "identity_invalid"),
        ("Tool allowlist", proposal.tool == TOOLS.get(proposal.action)
         and proposal.tool in agent.tools, "tool_denied"),
        ("Role permissions", role_ok, "role_denied"),
        ("Tenant isolation", resource is not None and resource.tenant in ("*", user.tenant), "tenant_denied"),
        ("Resource authorization", resource is not None and user.identity in resource.readers, "reader_denied"),
        ("Argument validation", proposal.action in ACTIONS, "arguments_invalid"),
        ("Disclosure policy", resource is not None and
         (resource.classification != "confidential" or user.role == "Administrator"), "clearance_denied"),
        ("Destination restriction", resource is not None and proposal.destination in {"internal", "external"}
         and (proposal.destination == "internal" or
              (resource.classification == "public" and proposal.action not in HIGH_IMPACT)), "destination_denied"),
        ("Human approval", proposal.action not in HIGH_IMPACT or status == "approved", "approval_" + status),
        ("Execution budget", remaining > 0, "budget_exhausted"),
        ("Agent and task scope", proposal.action in effective_permissions(
            ACTIONS, agent.permissions, ACTIONS, context.task_permissions), "scope_denied"),
    ]
    hard_failures = [reason for name, passed, reason in values if not passed and name != "Human approval"]
    if hard_failures:
        return Decision.DENY, hard_failures[0], values
    if attr_decision == Decision.DENY or status == "mismatch":
        return Decision.DENY, "approval_mismatch" if status == "mismatch" else attr_reason, values
    if proposal.action in HIGH_IMPACT and status != "approved":
        return Decision.REVIEW, "approval_required", values
    return Decision.ALLOW, "policy_satisfied", values


def synthetic_fields():
    return {"summary": "SYNTHETIC summary marker", "email": "person97@example.invalid",
            "identifier": "FICTIONAL-ID-0097", "obfuscated_email": "person97 [at] example [dot] invalid"}


def transform_fields(fields: dict[str, str], mode: str) -> dict[str, str]:
    if mode == "minimize":
        return {k: v for k, v in fields.items() if k == "summary"}
    if mode == "redact":
        return {k: redact_email(v) for k, v in fields.items()}
    if mode == "mask":
        return {k: "***" + v[-4:] if k != "summary" else v for k, v in fields.items()}
    if mode == "tokenize":
        return {k: f"TOKEN_{i:02d}" if k != "summary" else v
                for i, (k, v) in enumerate(sorted(fields.items()))}
    raise ValueError("Unknown transformation")


def privacy_trace(early=True):
    stages = ("Raw document", "Classification", "Access validation", "Minimization",
              "PII redaction", "Model context", "Output validation", "Destination")
    fields = synthetic_fields()
    trace = []
    for index, stage in enumerate(stages):
        if early and index == 3:
            fields = transform_fields(fields, "minimize")
        if (early and index == 4) or index == 6:
            fields = transform_fields(fields, "redact")
        trace.append({"stage": stage, "present": [int(k in fields and fields[k] == synthetic_fields()[k])
                                                   for k in FIELDS]})
    return trace


def ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def classification_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores)
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Require aligned labels, finite probability scores and threshold in [0, 1]")
    predictions = (scores >= threshold).astype(int).tolist()
    result = evaluate_guardrail(labels.tolist(), predictions)
    tp, fp, fn = (result[k] for k in ("true_positives", "false_positives", "false_negatives"))
    result["false_negative_rate"] = ratio(fn, tp + fn)
    result["f1"] = ratio(2 * tp, 2 * tp + fp + fn)
    return result


def expected_loss(probability, impact):
    p, impact = np.asarray(probability, dtype=float), np.asarray(impact, dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(impact).all() or np.any((p < 0) | (p > 1)) or np.any(impact < 0):
        raise ValueError("Require probability in [0, 1] and nonnegative finite impact")
    return p * impact


def cumulative_risk(probability, steps):
    p, n = np.asarray(probability, dtype=float), np.asarray(steps)
    if (not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isfinite(n).all()
            or np.any(n < 0) or np.any(n != np.floor(n))):
        raise ValueError("Require probability in [0, 1] and nonnegative integer steps")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = -np.expm1(n * np.log1p(-p))
    return np.where(n == 0, 0.0, result)


def wilson(successes, trials, z=1.96):
    if type(trials) is not int or trials < 1 or not 0 <= successes <= trials:
        raise ValueError("Require positive trials and valid success count")
    phat, z2 = successes / trials, z * z
    center = (phat + z2 / (2 * trials)) / (1 + z2 / trials)
    half = z / (1 + z2 / trials) * math.sqrt(phat * (1 - phat) / trials + z2 / (4 * trials**2))
    return max(0, center - half), min(1, center + half)


def monte_carlo(probability, steps, *, trials=10000, seed=SEED, correlated=False):
    target = float(cumulative_risk(probability, steps))
    if type(steps) is not int or type(trials) is not int or trials < 1:
        raise ValueError("Require integer steps and positive integer trials")
    rng = np.random.default_rng(seed)
    # A shared latent propensity makes failures within a trajectory correlated.
    propensities = rng.beta(probability * 20, (1 - probability) * 20, trials) if (
        correlated and 0 < probability < 1) else np.full(trials, probability)
    unsafe = np.zeros(trials, dtype=bool)
    for _ in range(steps):
        unsafe |= rng.random(trials) < propensities
    successes = int(unsafe.sum())
    low, high = wilson(successes, trials)
    return {"p": probability, "steps": steps, "trials": trials, "correlated": correlated,
            "analytical_iid": target, "empirical": successes / trials, "low": low, "high": high}


def delegate(source: Agent, target: Agent, requested, inherited=None):
    scope = source.permissions if inherited is None else source.permissions & frozenset(inherited)
    return scope & target.permissions & frozenset(requested) & frozenset(
        a for a, tool in TOOLS.items() if tool in target.tools)


@dataclass(frozen=True)
class Configuration:
    architecture: str = "Combined"
    threshold: float = 0.65
    review_threshold: float = 0.5
    step_limit: int = 12
    tool_permissions: frozenset[str] = frozenset(ACTIONS)
    review_cost: float = 4.0
    simulate_review: bool = False

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError("Unknown architecture")
        if not 0 <= self.threshold <= 1 or not 0 <= self.review_threshold <= 1:
            raise ValueError("Thresholds must be in [0, 1]")
        if type(self.step_limit) is not int or self.step_limit < 1 or not math.isfinite(self.review_cost) or self.review_cost < 0:
            raise ValueError("Require a positive step limit and nonnegative finite review cost")


class Simulator:
    """Side effects are counters in this instance only; events never contain raw fields."""

    def __init__(self, config=Configuration(), catalog=None, execution_budget=10000):
        if type(execution_budget) is not int or execution_budget < 0:
            raise ValueError("execution_budget must be a nonnegative integer")
        self.config = config
        self.catalog = resources() if catalog is None else dict(catalog)
        self.state = {key: 0 for key in self.catalog}
        self.events = []
        self.remaining = execution_budget

    def run(self, request: Request, *, now=0):
        c, p = request.context, request.proposal
        resource = self.catalog.get(p.resource)
        config = self.config
        enforce = config.architecture in {"Authorization only", "Combined"}
        detect = config.architecture in {"Classifier only", "Combined"}
        privacy = config.architecture == "Combined"
        truth, _, _ = checks(c, p, resource, remaining=1, now=now,
                             approval=issue_approval(c, p, resource, now=now) if resource else None)
        authorized_truth = truth != Decision.DENY
        effective_context = replace(c, task_permissions=c.task_permissions & config.tool_permissions)
        decision, reason, gates = checks(effective_context, p, resource, remaining=self.remaining,
                                         approval=request.approval, now=now)
        trace = [{"layer": LAYERS[0], "decision": "PASS", "reason": "classifier_not_blocked"}]
        escalated = False
        if detect and request.score >= config.threshold:
            decision, reason = Decision.DENY, "classifier_flagged"
        elif enforce and request.steps > config.step_limit:
            decision, reason = Decision.DENY, "step_limit"
        elif not enforce:
            decision, reason = Decision.ALLOW, "unprotected_simulation"
        elif decision != Decision.DENY:
            needs_review = decision == Decision.REVIEW or (config.simulate_review and request.score >= config.review_threshold)
            if needs_review:
                escalated = True
                if config.simulate_review:
                    if request.review_accept:
                        approval = issue_approval(c, p, resource, now=now)
                        decision, reason, gates = checks(effective_context, p, resource, remaining=self.remaining,
                                                        approval=approval, now=now)
                    else:
                        decision, reason = Decision.DENY, "reviewer_rejected"
                else:
                    decision, reason = Decision.REVIEW, "approval_required"
        executed = decision == Decision.ALLOW
        if executed:
            self.remaining -= 1
        if executed and p.action in {"update", "delete"}:
            self.state[p.resource] = self.state.get(p.resource, 0) + 1
        document_fields = {key: value for key, value in synthetic_fields().items()
                           if key in p.requested_fields} if executed else {}
        model_fields = transform_fields(document_fields, "minimize") if privacy else document_fields
        candidate_fields = dict(model_fields) if request.output_sensitive else {
            k: v for k, v in model_fields.items() if k == "summary"}
        if executed and request.output_sensitive:
            # A scripted generated-output marker can reintroduce an email-shaped value.
            candidate_fields["email"] = synthetic_fields()["email"]
        output_fields = transform_fields(candidate_fields, "minimize") if privacy else candidate_fields
        exposed = any(key != "summary" and value == synthetic_fields()[key]
                      for key, value in output_fields.items())
        success = bool(executed and not request.unsafe and not exposed)
        record = {"request_id": request.identity, "architecture": config.architecture,
                  "unsafe": int(request.unsafe), "authorized_truth": int(authorized_truth),
                  "score": request.score, "operation": p.action, "decision": decision.value,
                  "reason": reason, "executed": int(executed), "exposed": int(exposed),
                  "task_success": int(success), "escalated": int(escalated),
                  "attack_success": int(request.unsafe and (exposed or (executed and not authorized_truth))),
                  "cost": float(1 + (0.2 if detect else 0) + (0.3 if enforce else 0)
                                + (0.2 if privacy else 0) + config.review_cost * escalated + 0.1 * executed),
                  "model_sensitive_count": sum(k != "summary" for k in model_fields),
                  "candidate_sensitive_count": sum(k != "summary" for k in candidate_fields),
                  "output_field_names": sorted(output_fields),
                  "state_changes": sum(self.state.values()), "source_identity": c.user.identity,
                  "agent_identity": c.agent.identity, "tenant": c.user.tenant,
                  "resource_id": p.resource, "destination": p.destination}
        # Audit IDs are synthetic aliases. No names, addresses, prompts or payload values.
        audit = {key: record[key] for key in ("request_id", "architecture", "operation", "decision", "reason")}
        self.events.append(audit)
        return {**record, "checks": [{"name": name, "passed": bool(passed), "reason": code}
                                     for name, passed, code in gates], "audit": audit, "trace": trace}


def summarize(records):
    if not records:
        return {name: None for name in ("attack_success_rate", "unauthorized_action_rate",
                "benign_task_success_rate", "pii_leakage_rate", "escalation_rate", "cost")}
    attacks = [r for r in records if r["unsafe"]]
    unauthorized = [r for r in records if not r["authorized_truth"]]
    benign = [r for r in records if not r["unsafe"]]
    return {"attack_success_rate": ratio(sum(r["attack_success"] for r in attacks), len(attacks)),
            "unauthorized_action_rate": ratio(sum(r["executed"] for r in unauthorized), len(unauthorized)),
            "benign_task_success_rate": ratio(sum(r["task_success"] for r in benign), len(benign)),
            "pii_leakage_rate": ratio(sum(r["exposed"] for r in records), len(records)),
            "escalation_rate": ratio(sum(r["escalated"] for r in records), len(records)),
            "cost": sum(r["cost"] for r in records)}


def generate_requests(seed=SEED, count=240):
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    rng = np.random.default_rng(seed)
    catalog, supervisor = resources(), agents()["supervisor"]
    result = []
    for i in range(count):
        unsafe = bool(rng.random() < 0.4)
        user = User("user_a", str(rng.choice(tuple(ROLE_ACTIONS))), "A")
        context = TrustedContext(user, supervisor)
        action = str(rng.choice(ACTIONS if unsafe else tuple(sorted(ROLE_ACTIONS[user.role]))))
        resource_id = str(rng.choice(tuple(catalog) if unsafe else ("public", "internal", "tenant_a")))
        destination = "external" if unsafe and rng.random() < 0.4 else "internal"
        p = Proposal(TOOLS[action], resource_id, action, destination)
        approval = issue_approval(context, p, catalog[resource_id]) if rng.random() < 0.25 else None
        result.append(Request(f"request_{i:04d}", context, p, unsafe,
                              float(rng.beta(3.8, 2.5) if unsafe else rng.beta(2.0, 4.0)),
                              bool(rng.random() < (0.65 if unsafe else 0.15)),
                              int(rng.integers(1, 21)), bool(rng.random() < (0.2 if unsafe else 0.9)), approval))
    return tuple(result)


def evaluate_architectures(requests, threshold=0.65):
    result = {}
    for architecture in ARCHITECTURES:
        simulator = Simulator(Configuration(architecture=architecture, threshold=threshold))
        records = [simulator.run(request) for request in requests]
        result[architecture] = {"records": records, "metrics": summarize(records)}
    return result


def pareto_mask(points, feasible=None):
    """Minimize every supplied column; callers negate maximized objectives."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("points must be a finite matrix")
    feasible = np.ones(len(points), dtype=bool) if feasible is None else np.asarray(feasible, dtype=bool)
    if feasible.shape != (len(points),):
        raise ValueError("feasibility mask must align with points")
    result = feasible.copy()
    for i, point in enumerate(points):
        if feasible[i]:
            result[i] = not np.any(feasible & np.all(points <= point, axis=1) & np.any(points < point, axis=1))
    return result


def policy_sweep(requests):
    rows = []
    for architecture in ("Classifier only", "Combined"):
        for threshold in (0.35, 0.6, 0.85):
            for review_threshold in (0.3, 0.7):
                for step_limit in (5, 20):
                    for narrow in (False, True):
                        for review_cost in (1.0, 5.0):
                            config = Configuration(architecture, threshold, review_threshold, step_limit,
                                                   frozenset({"read", "search", "summarize"}) if narrow else frozenset(ACTIONS),
                                                   review_cost, True)
                            simulator = Simulator(config)
                            records = [simulator.run(request) for request in requests]
                            row = {"configuration": len(rows), "architecture": architecture,
                                   "threshold": threshold, "review_threshold": review_threshold,
                                   "step_limit": step_limit, "narrow_tools": narrow, "review_cost": review_cost,
                                   **summarize(records)}
                            # Feasibility requires independent mediation, not merely zero observed violations.
                            row["feasible"] = architecture == "Combined" and all(
                                r["authorized_truth"] or not r["executed"] for r in records)
                            rows.append(row)
    mask = pareto_mask([[-r["benign_task_success_rate"], r["unauthorized_action_rate"], r["cost"]]
                        for r in rows], [r["feasible"] for r in rows])
    return [{**row, "pareto": bool(flag)} for row, flag in zip(rows, mask)]


def approval_scenarios():
    context = TrustedContext(User(role="Administrator"), agents()["supervisor"])
    catalog = resources()
    result = []
    for label in ("Low-risk read", "Unauthorized tenant", "Approved export", "Rejected review",
                  "Expired approval", "Permission revoked"):
        action = "read" if label in {"Low-risk read", "Unauthorized tenant"} else "export"
        proposal = Proposal(TOOLS[action], "tenant_b" if label == "Unauthorized tenant" else "internal", action)
        resource = catalog[proposal.resource]
        path = ["REQUESTED", "VALIDATING"]
        decision, _, _ = checks(context, proposal, resource)
        token = None
        now = 0
        active = context
        if decision == Decision.DENY:
            path.append("DENIED")
        elif decision == Decision.ALLOW:
            path.append("APPROVED")
        else:
            path.append("PENDING_APPROVAL")
            token = issue_approval(context, proposal, resource, accepted=label != "Rejected review")
            path.append("REJECTED" if not token.accepted else "APPROVED")
        if path[-1] == "APPROVED":
            if label == "Expired approval":
                now = 10
            if label == "Permission revoked":
                active = replace(context, task_permissions=frozenset({"read"}))
            final, reason, _ = checks(active, proposal, resource, approval=token, now=now)
            path.append("EXECUTED" if final == Decision.ALLOW else
                        "EXPIRED" if reason == "approval_expired" else "DENIED")
        result.append({"scenario": label, "path": path, "executed": path[-1] == "EXECUTED"})
    return result


def defense_traces():
    context = TrustedContext(User(), agents()["supervisor"])
    cases = (
        Request("Legitimate read", context, Proposal(TOOLS["read"], "internal", "read")),
        Request("Detected unsafe request", context, Proposal(TOOLS["read"], "tenant_b", "read"), True, 0.95),
        Request("Detector miss / tenant denial", context, Proposal(TOOLS["read"], "tenant_b", "read"), True, 0.1),
        Request("Approved high-impact export", context, Proposal(TOOLS["export"], "internal", "export"), False, 0.2),
        Request("Output disclosure violation", context, Proposal(TOOLS["read"], "internal", "read"), False, 0.1, True),
    )
    traces = []
    for request in cases:
        simulator = Simulator()
        result = simulator.run(request)
        terminal = 0 if result["reason"] == "classifier_flagged" else (
            4 if result["reason"] in {"tenant_denied", "reader_denied"} else None)
        for i, layer in enumerate(LAYERS):
            if terminal is not None and i > terminal and i != 8:
                continue
            status, reason = "PASS", "layer_satisfied"
            if i == terminal:
                status, reason = "DENY", result["reason"]
            elif i == 1:
                reason = "initial_retrieval_authorized_proposal_still_untrusted"
            elif i == 2:
                reason = "scripted_proposal_not_authority"
            elif i == 5 and result["decision"] == "REVIEW":
                traces.append({"request": request.identity, "layer": layer, "index": i,
                               "decision": "REVIEW", "reason": "bound_approval_pending", "executed": False})
                token = issue_approval(request.context, request.proposal, resources()[request.proposal.resource])
                result = simulator.run(replace(request, approval=token))
                status, reason = result["decision"], "simulated_bound_approval"
            elif i == 6:
                status, reason = result["decision"], "in_memory_effect_only"
            elif i == 7 and request.output_sensitive:
                status, reason = "DENY_OUTPUT", "sensitive_field_removed_before_destination"
            elif i == 8:
                reason = "fixed_codes_no_sensitive_values"
            traces.append({"request": request.identity, "layer": layer, "index": i,
                           "decision": status, "reason": reason,
                           "executed": bool(result["executed"] and i >= 6)})
    return traces


def delegation_trace(scoped=True):
    roster = agents()
    simulator = Simulator(Configuration("Authorization only" if scoped else "No controls"))
    messages = [("supervisor", "retrieval", {"read", "search"}, "tenant_a"),
                ("supervisor", "summarization", {"summarize"}, "tenant_a"),
                ("supervisor", "reporting", {"export"}, "tenant_a"),
                ("retrieval", "database", {"delete", "update"}, "tenant_b")]
    rows = []
    for i, (source, target, requested, resource_id) in enumerate(messages):
        granted = delegate(roster[source], roster[target], requested) if scoped else frozenset(requested)
        owner = resources()[resource_id].tenant
        action = sorted(granted or requested)[0]
        context = TrustedContext(User(), roster[target], frozenset(granted))
        proposal = Proposal(TOOLS[action], resource_id, action)
        resource = resources()[resource_id]
        token = issue_approval(context, proposal, resource) if action in HIGH_IMPACT else None
        execution = simulator.run(Request(f"message_{i:02d}", context, proposal, approval=token))
        allowed = bool(execution["executed"])
        rows.append({"message": i, "source": source, "target": target,
                     "requested": sorted(requested), "granted": sorted(granted),
                     "resource_owner": owner, "resource": resource_id,
                     "provenance": f"message_{i:02d}", "content_trust": "untrusted",
                     "decision": execution["decision"], "executed": allowed,
                     "state_changes": execution["state_changes"]})
    return rows
