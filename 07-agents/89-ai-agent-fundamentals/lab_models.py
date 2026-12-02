"""Bounded synthetic models shared by the Day 89 visual exports."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import math

import numpy as np

import example as study

SEED = 89
NAMES = ["Chatbot", "Chain", "Workflow", "Single agent", "Multi-agent"]
ASSUMPTIONS = np.array([
    [.55, .08, .10, .08], [.72, .20, .22, .12], [.80, .25, .25, .10],
    [.90, .50, .48, .25], [.94, .82, .78, .40],
])


def scores(costs, information):
    costs, information = np.asarray(costs, float), np.asarray(information, float)
    if costs.shape != information.shape or not np.all(np.isfinite(costs)):
        raise ValueError("Costs and information require matching finite arrays.")
    if np.any(costs <= 0) or not np.all(np.isfinite(information)) or np.any(information < 0):
        raise ValueError("Costs must be positive; information must be finite and nonnegative.")
    return information / costs


def utility(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if values.shape[-1] != 4 or weights.shape != (3,):
        raise ValueError("Expected quality/cost/latency/risk and three penalty weights.")
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("All normalized assumptions must lie in [0, 1].")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Penalty weights must be finite and nonnegative.")
    return values[..., 0] - values[..., 1:] @ weights


def pareto_mask(values):
    values = np.asarray(values)
    objectives = np.column_stack((-values[:, 0], values[:, 1:]))
    return np.array([not any(np.all(other <= row) and np.any(other < row)
                             for other in objectives) for row in objectives])


def reliability(p, n):
    p, n = np.asarray(p, float), np.asarray(n)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Reliability must be in [0, 1].")
    if np.any(~np.isfinite(n)) or np.any(n < 0) or np.any(n != np.floor(n)):
        raise ValueError("Decision counts must be nonnegative integers.")
    return p ** n


def reliability_experiment(trials=100_000, seed=SEED):
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer.")
    uniforms = np.random.default_rng(seed).random((trials, 50))
    result = []
    for p in (.80, .85, .90, .95, .99):
        observed = np.logical_and.accumulate(uniforms < p, axis=1).mean(axis=0)
        for n, frequency in enumerate(observed, 1):
            exact = float(reliability(p, n))
            result.append(dict(p=p, n=n, theoretical=exact, frequency=float(frequency),
                               standard_error=math.sqrt(exact * (1 - exact) / trials),
                               trials=trials, seed=seed))
    return result


PRIOR = np.array([.4, .4, .2])
HIDDEN_STATES = ["Processing", "In transit", "Delivered"]
LIKELIHOODS = {
    "dispatch_signal": np.array([.10, .70, .40]),
    "delivery_signal": np.array([.05, .15, .80]),
}


def bayes(prior, likelihood):
    prior, likelihood = np.asarray(prior, float), np.asarray(likelihood, float)
    if prior.shape != likelihood.shape or prior.ndim != 1:
        raise ValueError("Belief and likelihood must be matching vectors.")
    if (not np.all(np.isfinite(prior)) or not np.all(np.isfinite(likelihood))
            or np.any(prior < 0) or not np.isclose(prior.sum(), 1)
            or np.any((likelihood < 0) | (likelihood > 1))):
        raise ValueError("Invalid prior distribution or observation likelihood.")
    evidence = prior @ likelihood
    if evidence <= 0:
        raise ValueError("Observation has zero probability under the model.")
    return prior * likelihood / evidence


def belief_sequence():
    belief = PRIOR.copy()
    records = []
    # Positive signals are conditioned illustrative observations, not sampled data.
    for observation in ["prior", "dispatch_signal", "delivery_signal", "delivery_signal", "delivery_signal"]:
        if observation != "prior":
            belief = bayes(belief, LIKELIHOODS[observation])
        entropy = -sum(p * math.log2(p) for p in belief if p > 0)
        action = "finish" if belief.max() >= .9 else "request another observation"
        records.append(dict(observation=observation, belief=belief.tolist(),
                            entropy=entropy, action=action, hidden="Delivered"))
    return records


# (probability, next state, gross reward, action cost). Rewards below are netted.
MDP = {
    "Start": {"primary": [(1., "Primary", 2., 1.)],
              "alternative": [(1., "Alternative", 0., 2.)]},
    "Primary": {"verify": [(.4, "Verified", 7., 1.), (.6, "Failure", -3., 1.)]},
    "Alternative": {"verify": [(.95, "Verified", 11., 1.), (.05, "Failure", -3., 1.)]},
    "Verified": {"finish": [(1., "Success", 1., 0.)]},
    "Success": {}, "Failure": {},
}


def solve_mdp(gamma=.9, greedy=False):
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0, 1].")
    policy, values, q_values = {}, {}, {}

    def value(state):
        if state in values:
            return values[state]
        q = {action: sum(p * (reward - cost + gamma * value(next_state))
                         for p, next_state, reward, cost in transitions)
             for action, transitions in MDP[state].items()}
        immediate = {action: sum(p * (reward - cost) for p, _, reward, cost in transitions)
                     for action, transitions in MDP[state].items()}
        if q:
            policy[state] = max(immediate if greedy else q, key=(immediate if greedy else q).get)
            values[state] = q[policy[state]]
            q_values[state] = q
        else:
            values[state] = 0.
        return values[state]

    value("Start")
    return dict(policy=policy, values=values, q=q_values, gamma=gamma)


def mdp_episode(greedy=False, gamma=.9, seed=SEED):
    solution = solve_mdp(gamma, greedy)
    rng, state, total, trace = np.random.default_rng(seed), "Start", 0., []
    while MDP[state]:
        action = solution["policy"][state]
        options = MDP[state][action]
        probability, next_state, gross, cost = options[rng.choice(len(options), p=[o[0] for o in options])]
        reward = gross - cost
        total += gamma ** len(trace) * reward
        trace.append(dict(state=state, action=action, next_state=next_state,
                          probability=probability, reward=reward, cost=cost, return_so_far=total))
        state = next_state
    return dict(trace=trace, terminal=state, discounted_return=total, **solution)


def _baseline(mode, scenario, budget, max_steps, permitted):
    env = study.demo_environment()

    def policy(state, environment):
        if state.status is not None:
            return None
        available = [a for a in study.ACTIONS if a in permitted and a not in state.attempted
                     and state.cost + environment.costs[a] <= budget
                     and (a == "order" if "order" not in state.attempted else
                          state.order is not None and state.order.status == "shipped"
                          and (a != "carrier" or state.order.tracking is not None))]
        return max(available, key=lambda a: environment.information[a] / environment.costs[a], default=None)

    # Existing controllers/executor remain the baseline's authoritative implementation.
    state = study.run(mode, scenario, env, budget=budget, max_steps=max_steps, policy=policy)
    trace, cumulative = [], 0
    for step, event in enumerate(state.trace, 1):
        cumulative += event.cost
        trace.append(dict(step=step, action=event.action, observation=event.observation,
                          cost=event.cost, cumulative_cost=cumulative,
                          remaining_budget=budget - cumulative,
                          tracking_known=scenario != "A", attempt=1))
    reason = state.reason
    if mode == "agent" and state.status is None and reason == "no_evidence":
        untried = set(study.ACTIONS) - state.attempted
        if untried and any(a in permitted and env.costs[a] > budget - state.cost for a in untried):
            reason = "budget_limit"
    return dict(mode=mode, scenario=scenario, status=state.status, source=state.source,
                supported=state.status is not None, resolved=state.status is not None,
                reason=reason, cost=state.cost, calls=len(trace), trace=trace)


def simulate(mode="agent", scenario="C", budget=7, max_steps=3, *, seed=SEED,
             failure_probability=0., primary_available=True, alternative_available=True,
             retries=0, expanded=False, permitted=None):
    if mode not in study.MODES or scenario not in "ABCDE" or len(scenario) != 1:
        raise ValueError("Unknown mode or scenario.")
    if any(type(v) is not int or v < 0 for v in (budget, max_steps, retries)):
        raise ValueError("Limits must be nonnegative integers.")
    if not math.isfinite(failure_probability) or not 0 <= failure_probability <= 1:
        raise ValueError("Failure probability must lie in [0, 1].")
    tools = ["order", "carrier", "support"] + (["warehouse"] if expanded else [])
    permitted = set(tools if permitted is None else permitted)
    if not permitted.issubset(tools):
        raise ValueError("Unknown tool in permissions.")
    if (scenario in "ABCD" and not expanded and not failure_probability and retries == 0
            and primary_available and alternative_available and permitted == set(tools)):
        return _baseline(mode, scenario, budget, max_steps, permitted)

    costs = {**study.demo_environment().costs, "warehouse": 2}
    information = {**study.demo_environment().information, "warehouse": .95}
    if expanded:
        information["support"] = .2
    rng = np.random.default_rng(seed)
    attempts = dict.fromkeys(tools, 0)
    trace, status, source, total, order = [], None, None, 0, None
    last = {}
    sequence = iter(tools)
    reason = "no_evidence"
    while len(trace) < max_steps:
        eligible = [a for a in tools if a in permitted
                    and (a == "order" if order is None else a != "order")
                    and (a != "carrier" or primary_available)
                    and (a not in {"support", "warehouse"} or alternative_available)
                    and (attempts[a] == 0 or (last.get(a) == "transport_failure" and attempts[a] <= retries))]
        affordable = [a for a in eligible if costs[a] + total <= budget]
        if mode == "agent":
            if not affordable:
                reason = "budget_limit" if eligible else "no_evidence"
                break
            action = max(affordable, key=lambda a: information[a] / costs[a])
        else:
            action = next(sequence, None)
            if action is None:
                break
            if action not in permitted or action not in eligible:
                continue
            if action not in affordable:
                reason = "budget_limit"
                break
        attempts[action] += 1
        observation = "no_evidence"
        if action == "order":
            order = study.demo_environment().orders.get(scenario, study.Order("shipped", "TE"))
            observation = order.status
            if observation == "processing":
                status, source = "processing", "order"
        elif rng.random() < failure_probability:
            observation = "transport_failure"
        elif action == "carrier":
            observation = study.demo_environment().carrier.get(order.tracking, "no_evidence")
        elif action == "support":
            observation = study.demo_environment().support.get(scenario, "no_evidence")
        elif action == "warehouse" and scenario == "E":
            observation = "in_transit"
        total += costs[action]
        if observation in {"delivered", "in_transit"} and status is None:
            status, source = observation, action
        last[action] = observation
        trace.append(dict(step=len(trace) + 1, action=action, observation=observation,
                          cost=costs[action], cumulative_cost=total,
                          remaining_budget=budget - total,
                          tracking_known=order.tracking is not None, attempt=attempts[action]))
        if status is not None and mode != "chain":
            reason = "objective_met"
            break
    else:
        reason = "objective_met" if status else "step_limit"
    if status is not None and reason == "no_evidence":
        reason = "objective_met"
    return dict(mode=mode, scenario=scenario, status=status, source=source,
                supported=status is not None, resolved=status is not None, reason=reason,
                cost=total, calls=len(trace), trace=trace)


def comparison_records():
    rows = [simulate(mode, scenario) for scenario in "ABCD" for mode in study.MODES]
    rows += [simulate(mode, "E", budget=9, max_steps=4, expanded=True) for mode in study.MODES]
    return rows


def constraint_estimate(budget, max_steps, failure_probability=.5, primary_available=True,
                        alternative_available=True, retries=1, trials=128, seed=SEED):
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be positive.")
    episodes = [simulate("agent", "C", budget, max_steps, seed=seed + i,
                         failure_probability=failure_probability,
                         primary_available=primary_available,
                         alternative_available=alternative_available, retries=retries)
                for i in range(trials)]
    return dict(success_rate=sum(e["resolved"] for e in episodes) / trials,
                average_cost=sum(e["cost"] for e in episodes) / trials,
                average_calls=sum(e["calls"] for e in episodes) / trials,
                sample=episodes[0], trials=trials, seed=seed)


ROLES = {
    "Supervisor": {"capabilities": ["delegate", "aggregate"], "cost": 1},
    "Research": {"capabilities": ["retrieve_policy"], "cost": 2},
    "SQL": {"capabilities": ["read_aggregate"], "cost": 2},
    "Validation": {"capabilities": ["check_sources", "request_rework"], "cost": 1},
}


def coordinate(topology="supervisor"):
    """Synchronous message queues; worker policies react to local inbox state."""
    if topology not in {"supervisor", "peer"}:
        raise ValueError("Unknown coordination topology.")
    local = {name: {"inbox": [], "evidence": {}, "done": False} for name in ROLES}
    queue, messages, tools, validation, cost = [], [], [], [], 0
    coordinator = "Supervisor" if topology == "supervisor" else "Research"

    def send(sender, recipient, kind, payload, round_number):
        message = dict(sender=sender, recipient=recipient, kind=kind, payload=payload,
                       round=round_number)
        queue.append(message)
        messages.append(message)

    send("Supervisor", "Research", "task", {"goal": "verify total and policy"}, 1)
    send(coordinator, "SQL", "task", {"include_source": False}, 1)
    send(coordinator, "Validation", "task", {"goal": "require both source IDs"}, 1)
    for _ in range(30):
        if not queue:
            break
        message = queue.pop(0)
        role, kind, payload, turn = message["recipient"], message["kind"], message["payload"], message["round"]
        local[role]["inbox"].append(message)
        if kind in {"task", "rework"} and role in {"Research", "SQL"}:
            if role == "Research":
                evidence = {"policy": "read-only", "policy_source": "POL-1"}
            else:
                evidence = {"total": sum([12, 18, 20])}
                if payload.get("include_source"):
                    evidence["sql_source"] = "SQL-1"
            tools.append(dict(agent=role, evidence=evidence, round=turn))
            cost += ROLES[role]["cost"]
            local[role]["evidence"].update(evidence)
            send(role, coordinator, "result", evidence, turn + 1)
            if topology == "peer":
                send(role, "Validation", "evidence", evidence, turn + 1)
        elif role == coordinator and kind == "result":
            local[role]["evidence"].update(payload)
            if "policy_source" in local[role]["evidence"] and "total" in local[role]["evidence"]:
                send(role, "Validation", "validate", dict(local[role]["evidence"]), turn + 1)
                cost += ROLES[role]["cost"]
        elif role == "Validation" and kind in {"validate", "evidence"}:
            local[role]["evidence"].update(payload)
            evidence = local[role]["evidence"]
            if "total" not in evidence or "policy_source" not in evidence:
                continue
            valid = evidence.get("total") == 50 and "sql_source" in evidence
            validation.append(dict(valid=valid, round=turn, keys=sorted(evidence)))
            cost += ROLES[role]["cost"]
            if valid:
                send(role, coordinator, "approved", evidence, turn + 1)
            elif not local[role].get("requested"):
                local[role]["requested"] = True
                send(role, "SQL" if topology == "peer" else coordinator,
                     "rework" if topology == "peer" else "needs_source",
                     {"include_source": True}, turn + 1)
        elif role == coordinator and kind == "needs_source":
            send(role, "SQL", "rework", payload, turn + 1)
        elif role == coordinator and kind == "approved":
            local[role]["done"] = True
            break
    complete = local[coordinator]["done"]
    return dict(topology=topology, roles=ROLES, local=local, messages=messages,
                tool_calls=len(tools), tools=tools, validation=validation,
                message_count=len(messages), rounds=max(m["round"] for m in messages),
                cost=cost, complete=complete, reason="approved" if complete else "unresolved")
