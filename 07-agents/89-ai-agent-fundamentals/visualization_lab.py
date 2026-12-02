"""Generate the Day 89 offline learning lab, without opening windows or networking."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import matplotlib.pyplot as plt
import numpy as np

import lab_models as m
import lab_rendering as r


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda a: a.tolist()), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace_page(path, title, explanation, records):
    controls = r.select("scenario", "Scenario", list(records)) + r.input_range("step", "Execution step", 0, 0, 12, 1)
    controls += '<button id="play">Play</button><button id="pause">Pause</button><button id="restart">Restart</button>'
    script = '''
let timer=null;
el('play').onclick=()=>{if(timer)return;timer=setInterval(()=>{el('step').value=(value('step')+1)%13;render();},700);};
el('pause').onclick=()=>{clearInterval(timer);timer=null;};el('restart').onclick=()=>{el('pause').click();el('step').value=0;render();};
function render(){const record=DATA[el('scenario').value],step=value('step');
const rows=Array.isArray(record)?record:[record];
const visible=rows.map(row=>{const trace=row.trace.filter(e=>e.step<=step),complete=step>=row.calls;
 const evidence=trace.find(e=>['processing','delivered','in_transit'].includes(e.observation));
 return {...row,trace,calls:trace.length,cost:trace.reduce((sum,e)=>sum+e.cost,0),status:evidence?evidence.observation:null,
 source:evidence?evidence.action:null,supported:!!evidence,resolved:!!evidence,reason:complete?row.reason:'running',
 trackingKnown:trace.length?trace.at(-1).tracking_known:false};});
const traces=rows.map(row=>({type:'scatter',mode:'lines+markers+text',name:row.mode||row.topology||'episode',
 x:row.trace.filter(e=>e.step<=step).map(e=>e.step),
 y:row.trace.filter(e=>e.step<=step).map(e=>e.cumulative_cost),
 text:row.trace.filter(e=>e.step<=step).map(e=>e.action+': '+e.observation),textposition:'top center'}));
finish({scenario:el('scenario').value,step,episodes:visible},
[Plotly.react('plot',traces,{...layout,title:{text:'Observed trajectory and accumulated synthetic cost'},
 xaxis:{title:{text:'Executed call (logical step)'}},yaxis:{title:{text:'Synthetic cost units'}}},config)]);}
'''
    r.page(path, title, explanation, controls, records, script)


ARCHITECTURES = {
    "Chatbot": (["Request", "Response", "Return"], [("Request", "Response"), ("Response", "Return")],
                ["Request", "Response", "Return"], "Direct conversational interface"),
    "Chain": (["Request", "Order", "Carrier", "Support", "Return"],
              [("Request", "Order"), ("Order", "Carrier"), ("Carrier", "Support"), ("Support", "Return")],
              ["Request", "Order", "Carrier", "Support", "Return"], "Developer-defined fixed sequence"),
    "Workflow": (["Request", "Order", "Check", "Carrier", "Support", "Return"],
                 [("Request", "Order"), ("Order", "Check"), ("Check", "Return"), ("Check", "Carrier"),
                  ("Carrier", "Return"), ("Carrier", "Support"), ("Support", "Return")],
                 ["Request", "Order", "Check", "Carrier", "Support", "Return"], "Developer-defined conditional paths"),
    "Single agent": (["Request", "State", "Policy", "Tools", "Observe", "Finish"],
                     [("Request", "State"), ("State", "Policy"), ("Policy", "Tools"), ("Tools", "Observe"),
                      ("Observe", "State"), ("Policy", "Finish")],
                     ["Request", "State", "Policy", "Tools", "Observe", "State", "Policy", "Finish"],
                     "Policy proposes; application constrains"),
    "Multi-agent": (["Supervisor", "Research", "SQL", "Validation", "Finish"],
                    [("Supervisor", "Research"), ("Supervisor", "SQL"), ("Research", "Supervisor"),
                     ("SQL", "Supervisor"), ("Supervisor", "Validation"), ("Validation", "Supervisor"),
                     ("Supervisor", "Finish")],
                    ["Supervisor", "Research", "Supervisor", "SQL", "Supervisor", "Validation", "Supervisor", "Finish"],
                    "Interacting policies; autonomy is design-dependent"),
}


def architecture(out):
    def draw(fig, frame):
        axes = fig.subplots(2, 3).flatten()
        for ax, (name, (nodes, edges, path, note)) in zip(axes, ARCHITECTURES.items()):
            upto = min(frame, len(path) - 1)
            r.graph(ax, nodes, edges, path[upto], list(zip(path[:upto], path[1:upto+1])),
                    title=name + "\n" + note, decision=("Check", "Policy", "Supervisor"))
        axes[-1].set_axis_off()
        axes[-1].text(.03, .7, "Filled node: active\nSolid edge: executed\nDashed edge: not taken / pending\n\nBlue: authored paths / tools\nTeal: active execution\nOrange: decision point\nGreen: successful termination\n\nConceptual request routes; no LLM.\nChat is an interface, not a controller.", va="top", fontsize=11)
        fig.suptitle("01 · Where does control over the next operation reside?", fontsize=17)
    r.animation(out / "01_architecture_comparison.gif", 9, draw, (15, 9), 1)
    r.figure(out / "01_architecture_comparison.svg", lambda fig: draw(fig, 8), (15, 9))
    data = {}
    import networkx as nx
    for name, (nodes, edges, path, note) in ARCHITECTURES.items():
        positions = nx.spring_layout(nx.DiGraph(edges), seed=89)
        data[name] = dict(nodes=nodes, edges=edges, path=path, note=note,
                          positions={n: positions[n].tolist() for n in nodes})
    r.page(out / "01_architecture_control.html", "01 · Architecture control flow",
           "Conceptual routes. Dashed connections are possible paths; highlighted nodes follow a request. Chatbot is an interface; multi-agent does not imply more autonomy.",
           r.select("architecture", "Architecture", list(data)) + r.input_range("step", "Route step", 0, 0, 8, 1), data, '''
function render(){const d=DATA[el('architecture').value],i=Math.min(value('step'),d.path.length-1),active=d.path[i];
const edges=d.edges.map(([a,b])=>({type:'scatter',mode:'lines',x:[d.positions[a][0],d.positions[b][0]],y:[d.positions[a][1],d.positions[b][1]],line:{color:'#AAB8C2',dash:'dash'},hoverinfo:'skip',showlegend:false}));
edges.push({type:'scatter',mode:'markers+text',x:d.nodes.map(n=>d.positions[n][0]),y:d.nodes.map(n=>d.positions[n][1]),text:d.nodes,textposition:'top center',marker:{size:30,color:d.nodes.map(n=>n===active?'#087F8C':'#CCD8E2')},showlegend:false});
finish({architecture:el('architecture').value,active,visited:d.path.slice(0,i+1),control:d.note},[Plotly.react('plot',edges,{...layout,title:{text:d.note},xaxis:{visible:false},yaxis:{visible:false}},config)]);}
''')


def loop(out):
    records = {s: m.simulate(scenario=s) for s in "CD"}
    stages = ["Observe", "Update state", "Select action", "Validate", "Execute", "Observe result"]
    def draw(fig, frame):
        scenario = "C" if frame < 19 else "D"
        index = frame % 19
        episode = records[scenario]
        step = min(index // 6, 2)
        event = episode["trace"][step]
        ax, details = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
        nodes = ["Objective", "Environment", *stages, "Terminate"]
        edges = [(stages[i], stages[i+1]) for i in range(5)] + [(stages[-1], stages[0]),
                 ("Objective", "Select action"), ("Execute", "Environment"),
                 ("Environment", "Observe result"), ("Observe result", "Terminate")]
        positions = {"Observe": (0, 2), "Update state": (1.6, 2), "Select action": (3.2, 2),
                     "Validate": (3.2, .6), "Execute": (1.6, .6), "Observe result": (0, .6),
                     "Objective": (3.2, 3.4), "Environment": (1.6, -.9), "Terminate": (0, -.9)}
        terminal = index == 18
        r.graph(ax, nodes, edges, "Terminate" if terminal else stages[index % 6],
                title="Stateful observation/action loop", decision=("Select action", "Validate"),
                positions=positions)
        details.set_axis_off()
        prior_cost = event["cumulative_cost"] - event["cost"]
        cost = event["cumulative_cost"] if index % 6 >= 4 or terminal else prior_cost
        executed_count = step + int(index % 6 >= 4 or terminal)
        attempted = [e["action"] for e in episode["trace"][:executed_count]]
        tracking_known = step > 0 or index % 6 >= 5
        costs = m.study.demo_environment().costs
        eligible = [a for a in ("order", "carrier", "support") if a not in attempted
                    and costs[a] <= 7-cost
                    and (a == "order" if "order" not in attempted else
                         tracking_known and a != "order")]
        text = (f"Scenario {scenario}: {'support evidence exists' if scenario == 'C' else 'no sufficient evidence'}\n\n"
                f"Objective: report a supported status\nPhase: {'Terminate' if terminal else stages[index % 6]}\n"
                f"Tool call: {step + 1} / 3\nSelected action: {event['action'] if index % 6 >= 2 or terminal else 'pending selection'}\n"
                f"Observation: {event['observation'] if index % 6 >= 5 or terminal else 'awaiting result'}\n"
                f"Tracking known: {tracking_known}\n"
                f"Eligible untried tools: {', '.join(eligible) or 'none'}\n"
                f"Accumulated cost: {cost}\nRemaining budget: {7-cost}\n\n"
                f"Result: {(episode['status'] or 'unresolved') if terminal else 'pending'}\n"
                f"Termination: {episode['reason'] if terminal else 'running'}\n\n"
                "Carrier miss models unavailable evidence,\nnot a real API exception.\nNo evidence → no invented delivery status.")
        details.text(.02, .97, text, va="top", fontsize=11)
        fig.suptitle("02 · Observe → update → select → validate → execute → observe", fontsize=15)
    r.animation(out / "02_agent_execution_loop.gif", 38, draw, fps=3)
    trace_page(out / "02_agent_execution_loop.html", "02 · Agent observation/action loop",
               "C falls back after the carrier returns no evidence; D remains unresolved. Every tool result changes the execution state. Costs and evidence are synthetic.", records)


def action_selection(out):
    costs = np.linspace(1, 8, 29)
    information = np.linspace(0, 1, 31)
    x, y = np.meshgrid(costs, information)
    z = m.scores(x, y)
    def draw(fig, frame):
        ax = fig.subplots()
        carrier_cost = 1 + frame / 2
        values = m.scores([carrier_cost, 4], [.9, .6])
        ax.bar(["Carrier", "Support"], values, color=[r.TEAL if i == np.argmax(values) else r.BLUE for i in range(2)])
        ax.set(ylim=(0, 1), ylabel="Heuristic information / positive cost",
               title=f"03 · Carrier cost={carrier_cost:g}; support cost=4; selected={['carrier','support'][np.argmax(values)]}")
        ax.text(.02, .94, "After order lookup: tracking known; both tools eligible.\nScores are authored estimates, not probabilities. Greedy ≠ optimal.", transform=ax.transAxes, va="top")
    r.animation(out / "03_action_selection.gif", 16, draw, (10, 6))
    def regions(fig):
        ax = fig.subplots()
        region = z >= .6 / 4
        ax.contourf(x, y, region, levels=[-.5, .5, 1.5], colors=["#DBE9F3", "#82CBC2"])
        ax.contour(x, y, z - .15, levels=[0], colors=[r.GRAY])
        ax.text(1.5, .85, "Carrier selected\nI/carrier cost ≥ 0.6/4")
        ax.text(4.2, .12, "Support selected\nfixed I=0.6, cost=4")
        ax.set(xlabel="Carrier execution cost (>0)", ylabel="Carrier heuristic information value",
               title="03 · Two-action decision regions (equal scores favor carrier)")
    r.figure(out / "03_action_decision_regions.png", regions)
    controls = r.select("stage", "Dependency state", ["Before order", "Tracking known", "Carrier tried"])
    for name, label, val, lo, hi, step in [
        ("carrierCost", "Carrier cost", 2, 1, 8, .1), ("supportCost", "Support cost", 4, 1, 8, .1),
        ("carrierInfo", "Carrier information estimate", .9, 0, 1, .01),
        ("supportInfo", "Support information estimate", .6, 0, 1, .01)]:
        controls += r.input_range(name, label, val, lo, hi, step)
    r.page(out / "03_action_score_surface.html", "03 · Cost-aware action selection",
           "score = heuristic information value / positive execution cost. Dependencies filter candidates first. The greedy ratio does not evaluate all future consequences. Drag the 3D surface to rotate.",
           controls, dict(x=costs, y=information, z=z), '''
function render(){const cc=value('carrierCost'),sc=value('supportCost'),ci=value('carrierInfo'),si=value('supportInfo'),stage=el('stage').value;
const scores={carrier:ci/cc,support:si/sc};const eligible=stage==='Before order'?['order']:stage==='Carrier tried'?['support']:['carrier','support'];
const selected=eligible.includes('order')?'order':eligible.reduce((best,a)=>scores[a]>scores[best]?a:best,eligible[0]);
finish({dependencyState:stage,eligible,selected,scores,ineligible:stage==='Before order'?['carrier: requires tracking','support: requires order']:stage==='Carrier tried'?['carrier: already tried']:['order: already tried']},[
Plotly.react('plot',[{type:'surface',x:DATA.x,y:DATA.y,z:DATA.z,colorscale:'Viridis',name:'I / C'},
{type:'scatter3d',mode:'markers+text',x:[cc,sc],y:[ci,si],z:[ci/cc,si/sc],text:['Carrier','Support'],textposition:'top center',marker:{size:7,color:['#087F8C','#BD6100']}}],
{...layout,title:{text:'Heuristic action score'},scene:{xaxis:{title:{text:'Execution cost (>0)'}},yaxis:{title:{text:'Information estimate'}},zaxis:{title:{text:'Score I / C'}}}},config),
Plotly.react('secondary',[{type:'bar',x:['Carrier','Support'],y:[ci/cc,si/sc]}],{...layout,height:270,title:{text:'Computed candidate scores'}},config)]);}
''')


def state_transitions(out):
    records = [m.mdp_episode(greedy=True), m.mdp_episode()]
    edges = [(state, nxt) for state, actions in m.MDP.items() for transitions in actions.values()
             for _, nxt, _, _ in transitions]
    labels = {(state, nxt): f"{action}: p={p:g}\nr={gross-cost:g}, c={cost:g}"
              for state, actions in m.MDP.items() for action, transitions in actions.items()
              for p, nxt, gross, cost in transitions}
    positions = {"Start": (0, .5), "Primary": (1, 1), "Alternative": (1, 0),
                 "Verified": (2, .8), "Failure": (2, -.2), "Success": (3, .8)}
    def draw(fig, frame):
        for ax, record, name in zip(fig.subplots(1, 2), records, ["Immediate-reward greedy", "Expected future return"]):
            upto = min(frame, len(record["trace"]))
            active = "Start" if upto == 0 else record["trace"][upto-1]["next_state"]
            visited = [(e["state"], e["next_state"]) for e in record["trace"][:upto]]
            r.graph(ax, list(m.MDP), edges, active, visited, labels, positions,
                    title=f"{name}\nExpected return={record['values']['Start']:.3f}")
        fig.suptitle("04 · Net reward = gross reward − action cost; γ=0.9; sampled routes use seed 89", fontsize=14)
    r.animation(out / "04_state_transitions.gif", 5, draw, (15, 7), 1)
    def comparison(fig):
        ax = fig.subplots()
        ax.bar(["Immediate-reward greedy", "Future-return policy"],
               [rec["values"]["Start"] for rec in records], color=[r.ORANGE, r.TEAL])
        ax.set(ylabel="Exact expected discounted net return", title="04 · Immediate gain can sacrifice future value (γ=0.9)")
    r.figure(out / "04_policy_comparison.png", comparison)
    gammas = np.linspace(0, 1, 21)
    data = [{"gamma": float(g), "greedy": m.solve_mdp(float(g), True), "future": m.solve_mdp(float(g))} for g in gammas]
    r.page(out / "04_mdp_explorer.html", "04 · Sequential decisions",
           "G = sum(gamma^t × net_reward_t). gamma discounts future net rewards; t counts transitions. Exact expectations use the displayed finite MDP; this is not how every LLM agent plans or learns.",
           r.input_range("discount", "Discount index (gamma = index / 20)", 18, 0, 20, 1), data, '''
function render(){const d=DATA[value('discount')];finish(d,[Plotly.react('plot',[{type:'bar',x:['Greedy','Future return'],y:[d.greedy.values.Start,d.future.values.Start],marker:{color:['#BD6100','#087F8C']}}],{...layout,title:{text:'Exact expected return; gamma='+d.gamma},yaxis:{title:{text:'Expected discounted net return'}}},config)]);}
''')
    write_json(out / "04_mdp_results.json", {"model": m.MDP, "episodes": records})


def partial_observability(out):
    records = m.belief_sequence()
    def draw(fig, frame):
        ax, note = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})
        rec = records[min(frame, len(records)-1)]
        bars = ax.bar(m.HIDDEN_STATES, rec["belief"], color=[r.BLUE, r.ORANGE, r.GREEN])
        ax.bar_label(bars, fmt="%.3f")
        ax.set(ylim=(0, 1.1), ylabel="Posterior probability", title=f"Observation: {rec['observation']}")
        note.set_axis_off()
        note.text(.02, .93, f"Hidden state: Delivered\n(simulator only)\n\nBelief sums to {sum(rec['belief']):.3f}\nEntropy: {rec['entropy']:.3f} bits\nAction: {rec['action']}\n\nPositive signals are conditioned examples.\nEach signal is binary with explicit\nP(signal | hidden state); complements\nprovide the negative outcome likelihood.\nSignals conditionally independent given\na static hidden state.\n\nReal LLM context need not be Bayesian.", va="top", fontsize=11)
        fig.suptitle("05 · Bayes update: posterior ∝ prior × observation likelihood", fontsize=15)
    r.animation(out / "05_partial_observability.gif", len(records), draw, fps=1)
    r.figure(out / "05_belief_updates.png", lambda fig: draw(fig, len(records)-1))
    r.page(out / "05_belief_explorer.html", "05 · Partial observability",
           "b_new(s) = b_old(s) P(observation | s) / sum_s b_old(s) P(observation | s). States are static and binary signals conditionally independent. Positive observations are selected examples, not a measured dataset. Entropy need not decrease after every possible observation.",
           r.input_range("step", "Observation index", 0, 0, len(records)-1, 1),
           dict(records=records, states=m.HIDDEN_STATES, prior=m.PRIOR, likelihoods=m.LIKELIHOODS), '''
function render(){const d=DATA.records[value('step')];finish({...d,likelihoods:DATA.likelihoods,hiddenVisibleOnlyToSimulator:true},[
Plotly.react('plot',[{type:'bar',x:DATA.states,y:d.belief,marker:{color:['#2874A6','#BD6100','#287D3C']}}],{...layout,title:{text:d.observation+' · entropy='+d.entropy.toFixed(3)+' bits'},yaxis:{range:[0,1],title:{text:'Posterior probability'}}},config)]);}
''')
    write_json(out / "05_belief_results.json", records)


def reliability(out):
    records = m.reliability_experiment()
    n = np.arange(1, 51)
    ps = [.8, .85, .9, .95, .99]
    def draw(fig, frame=50):
        ax = fig.subplots()
        for p, color in zip(ps, r.PALETTE):
            ax.plot(n[:frame], m.reliability(p, n[:frame]), label=f"p={p:.2f}", color=color)
        ax.set(xlim=(1, 50), ylim=(0, 1), xlabel="Required correct decisions n",
               ylabel="All-correct probability pⁿ", title="06 · Independent equal-reliability decisions; all must be correct")
        ax.legend()
        ax.grid(alpha=.2)
    r.figure(out / "06_reliability_decay.png", draw)
    r.animation(out / "06_reliability_decay.gif", 25, lambda fig, i: draw(fig, (i+1)*2), fps=4)
    def monte_carlo(fig):
        ax = fig.subplots()
        for p, color in zip(ps, r.PALETTE):
            rows = [row for row in records if row["p"] == p]
            ax.plot(n, [row["theoretical"] for row in rows], color=color, label=f"p={p:.2f} theory")
            ax.scatter(n[::4], [row["frequency"] for row in rows][::4], color=color, s=15)
        ax.set(xlabel="Required decisions", ylabel="Success probability / frequency",
               title="06 · Lines: theory; points: 100,000 seeded trials (seed 89)")
        ax.legend(fontsize=9)
    r.figure(out / "06_monte_carlo_comparison.png", monte_carlo)
    p_grid = np.linspace(.5, 1, 51)
    z = m.reliability(p_grid[None, :], n[:, None])
    r.page(out / "06_reliability_surface.html", "06 · Reliability and execution length",
           "P(success)=p^n assumes independent identical correctness probabilities and that every decision must be correct. Additional verification can enable recovery; correlated errors violate this baseline. Monte Carlo: 100,000 trajectories, 50 decisions, seed 89; shared random numbers across p.",
           r.input_range("pIndex", "Reliability index (p = 0.50 + index / 100)", 45, 0, 50, 1)
           + r.input_range("n", "Required decisions", 10, 1, 50, 1),
           dict(p=p_grid, n=n, z=z, monte_carlo=records), '''
function render(){const i=value('pIndex'),n=value('n'),p=DATA.p[i],probability=DATA.z[n-1][i];finish({p,n,probability,trials:100000,seed:89},[
Plotly.react('plot',[{type:'surface',x:DATA.p,y:DATA.n,z:DATA.z,colorscale:'Viridis'},
{type:'scatter3d',mode:'markers',x:[p],y:[n],z:[probability],marker:{size:7,color:'#BD3544'}}],
{...layout,title:{text:'All-correct probability = '+probability.toFixed(5)},scene:{xaxis:{title:{text:'Individual reliability p'}},yaxis:{title:{text:'Required decisions n'}},zaxis:{title:{text:'p^n'}}}},config)]);}
''')
    write_csv(out / "06_monte_carlo_results.csv", records)


def utility(out):
    weights = [[0, 0, 0], [.2, .1, .1], [.5, .3, .2], [1, 1, 1]]
    def draw(fig, frame=2):
        ax = fig.subplots()
        w = weights[frame]
        values = m.utility(m.ASSUMPTIONS, w)
        bars = ax.bar(m.NAMES, values, color=[r.TEAL if i == np.argmax(values) else r.BLUE for i in range(5)])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(ylim=(-1.7, 1.1), ylabel="Illustrative utility J",
               title=f"07 · Synthetic assumptions; cost/latency/risk weights={w}")
        ax.axhline(0, color=r.GRAY, linewidth=.7)
        ax.text(.01, .03, "Assumed inputs, not empirical architecture rankings. Hard permission constraints are separate.", transform=ax.transAxes, fontsize=9)
    r.figure(out / "07_architecture_utility_comparison.png", draw)
    r.animation(out / "07_architecture_tradeoffs.gif", 4, draw, fps=1)
    controls = ''.join(r.input_range(name, label, val, 0, hi, .05) for name, label, val, hi in [
        ("quality", "Fixed quality Q", .9, 1), ("risk", "Fixed risk R", .2, 1),
        ("wc", "Cost penalty weight", .5, 2), ("wl", "Latency penalty weight", .3, 2),
        ("wr", "Risk penalty weight", .2, 2)])
    grid = np.linspace(0, 1, 26)
    data = dict(names=m.NAMES, assumptions=m.ASSUMPTIONS, grid=grid, pareto=m.pareto_mask(m.ASSUMPTIONS).tolist())
    script = '''
function render(){const q=value('quality'),risk=value('risk'),wc=value('wc'),wl=value('wl'),wr=value('wr');
const z=DATA.grid.map(latency=>DATA.grid.map(cost=>q-wc*cost-wl*latency-wr*risk));
const utilities=DATA.assumptions.map(([Q,C,L,R])=>Q-wc*C-wl*L-wr*R),preferred=DATA.names[utilities.indexOf(Math.max(...utilities))];
const surface=Plotly.react('plot',[{type:'surface',x:DATA.grid,y:DATA.grid,z,colorscale:'Viridis'}],{...layout,title:{text:'Utility surface with fixed Q='+q+', R='+risk},scene:{xaxis:{title:{text:'Normalized cost'}},yaxis:{title:{text:'Normalized latency'}},zaxis:{title:{text:'Utility J'}}}},config);
const bars=Plotly.react('secondary',[{type:'bar',x:DATA.names,y:utilities,marker:{color:DATA.names.map(n=>n===preferred?'#087F8C':'#2874A6')}}],{...layout,height:330,title:{text:'Illustrative architecture utility (fixed assumed rows)'}},config);
finish({weights:[wc,wl,wr],surfaceQuality:q,surfaceRisk:risk,utilities,preferred,hardConstraints:'Permissions cannot be traded for utility.'},[surface,bars]);}
'''
    r.page(out / "07_utility_surface.html", "07 · Quality, cost, latency and risk",
           "J = Q − lambda_cost C − lambda_latency L − lambda_risk R. Inputs are normalized synthetic assumptions and weights are nonnegative. Surface Q/R controls do not change the fixed architecture rows below. No production ranking is measured.", controls, data, script)
    r.page(out / "07_pareto_front.html", "07 · Pareto trade-offs",
           "A design is dominated if another has at least as much quality and no greater cost, latency or risk, with one strict improvement. Marker size represents latency; all five rows are assumptions. Changing penalty weights selects a utility preference without changing Pareto dominance.",
           r.input_range("penalty", "Cost preference weight", .5, 0, 2, .05), data, '''
function render(){const w=value('penalty'),utility=DATA.assumptions.map(([q,c,l,r])=>q-w*c),best=utility.indexOf(Math.max(...utility));finish({costWeight:w,preferred:DATA.names[best],pareto:DATA.pareto},[
Plotly.react('plot',[{type:'scatter',mode:'markers+text',x:DATA.assumptions.map(v=>v[1]),y:DATA.assumptions.map(v=>v[0]),text:DATA.names,textposition:'top center',marker:{size:DATA.assumptions.map(v=>12+v[2]*35),color:DATA.names.map((_,i)=>i===best?'#087F8C':'#2874A6'),symbol:DATA.pareto.map(v=>v?'diamond':'circle')}}],{...layout,title:{text:'Assumed quality versus cost · diamond = nondominated in four objectives'},xaxis:{title:{text:'Normalized cost'}},yaxis:{title:{text:'Normalized quality'}}},config)]);}
''')
    write_json(out / "07_utility_assumptions.json", data)


def execution(out):
    records = m.comparison_records()
    def draw(fig, frame):
        scenario = "ABCDE"[frame // 5]
        selected = [rec for rec in records if rec["scenario"] == scenario]
        r.timeline(fig.subplots(), selected, f"08 · Scenario {scenario} · identical tools, objective and limits per comparison\n"
                   "A–D: budget 7 / max calls 3 · E: budget 9 / max calls 4; warehouse available to all",
                   upto=frame % 5)
    r.animation(out / "08_execution_comparison.gif", 25, draw, (12, 6), 2)
    def costs(fig):
        ax = fig.subplots()
        for i, mode in enumerate(m.study.MODES):
            ax.bar(np.arange(5) + (i-1)*.25, [rec["cost"] for rec in records if rec["mode"] == mode],
                   width=.25, label=mode, color=r.PALETTE[i])
        ax.set(xticks=range(5), xticklabels=list("ABCDE"), xlabel="Scenario", ylabel="Synthetic cost",
               title="08 · Actual tool-accounting outputs; unresolved D still incurs costs")
        ax.legend()
    r.figure(out / "08_cost_comparison.png", costs)
    flattened = [{**{k: v for k, v in row.items() if k != "trace"},
                  "actions": ">".join(e["action"] for e in row["trace"]),
                  "observations": ">".join(e["observation"] for e in row["trace"]),
                  "trace_json": json.dumps(row["trace"])} for row in records]
    write_csv(out / "08_execution_results.csv", flattened)
    trace_page(out / "08_execution_dashboard.html", "08 · Chain, workflow and policy loop",
               "A–D reuse the analytical implementation, with affordability filtering added to the visual policy. Default workflow/policy paths match. E adds warehouse (cost 2, score estimate .95) and lowers support estimate to .2 for all controllers; all get budget 9 and four calls. The authored workflow keeps its fixed carrier/support/warehouse order; the policy can choose warehouse first.",
               {s: [row for row in records if row["scenario"] == s] for s in "ABCDE"})
    write_json(out / "08_execution_records.json", records)


def constraints(out, trials=64, heatmap_trials=1000):
    budgets, steps = list(range(11)), list(range(7))
    probabilities = [0, .25, .5, .75, 1]
    panels = {}
    for pi, probability in enumerate(probabilities):
        for primary in (0, 1):
            for alternative in (0, 1):
                for retries in range(3):
                    key = f"{pi}-{primary}-{alternative}-{retries}"
                    estimates = []
                    for maximum in steps:
                        estimates.append([
                            m.constraint_estimate(budget, maximum, probability, bool(primary),
                                                  bool(alternative), retries, trials=trials)
                            for budget in budgets])
                    panels[key] = estimates
    # Higher-precision default panel used for the exported heatmaps and browser.
    key = "2-1-1-1"
    panels[key] = [[m.constraint_estimate(budget, maximum, .5, True, True, 1,
                                         trials=heatmap_trials) for budget in budgets] for maximum in steps]
    default = panels[key]
    def heatmap(fig, field, title, colorbar):
        ax = fig.subplots()
        values = np.array([[cell[field] for cell in row] for row in default])
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="viridis",
                          vmin=0, vmax=1 if field == "success_rate" else 10,
                          extent=(-.5, 10.5, -.5, 6.5))
        fig.colorbar(image, ax=ax, label=colorbar)
        ax.set(xticks=budgets, yticks=steps, xlabel="Execution budget", ylabel="Maximum tool calls",
               title=title + f"\n{heatmap_trials} seeded trials/cell · failure probability .5 · retries 1")
    r.figure(out / "09_success_heatmap.png", lambda fig: heatmap(fig, "success_rate", "09 · Empirical supported task resolution", "Success frequency"))
    r.figure(out / "09_cost_heatmap.png", lambda fig: heatmap(fig, "average_cost", "09 · Mean charged tool cost", "Synthetic units"))
    # Select a reproducible episode containing failure then successful retry.
    recovery = next(m.simulate(budget=10, max_steps=6, failure_probability=.5,
                              retries=1, seed=m.SEED + offset) for offset in range(100)
                    if any(e["observation"] == "transport_failure" for e in
                           m.simulate(budget=10, max_steps=6, failure_probability=.5,
                                      retries=1, seed=m.SEED + offset)["trace"])
                    and m.simulate(budget=10, max_steps=6, failure_probability=.5,
                                   retries=1, seed=m.SEED + offset)["resolved"])
    def recovery_draw(fig, frame):
        r.timeline(fig.subplots(), [recovery], "09 · Bounded retry of transport failure; every attempt is charged", upto=frame)
    r.animation(out / "09_failure_recovery.gif", recovery["calls"] + 2, recovery_draw, (12, 5), 1)
    controls = r.input_range("budget", "Execution budget", 7, 0, 10, 1)
    controls += r.input_range("steps", "Maximum calls", 3, 0, 6, 1)
    controls += r.select("probability", "Tool failure probability", probabilities)
    controls += r.select("primary", "Primary tool available", [1, 0])
    controls += r.select("alternative", "Alternative tool available", [1, 0])
    controls += r.input_range("retries", "Retries per failed tool", 1, 0, 2, 1)
    r.page(out / "09_execution_constraints.html", "09 · Limits, availability and bounded recovery",
           f"Scenario C; order lookup is reliable. Subsequent tool calls fail independently with the selected probability. Every attempt is charged. Only transport failures can be retried, at most the configured retries per tool. Permissions, dependencies and remaining budget filter candidates before scoring. Interactive panels: {trials} seeded trials/cell; default p=.5, both tools available, retry 1: {heatmap_trials}/cell. Controls select actual Python-computed simulations, not interpolated results.",
           controls, dict(budgets=budgets, steps=steps, probabilities=probabilities, panels=panels), '''
el('probability').value='0.5';
function render(){const pi=DATA.probabilities.indexOf(value('probability')),key=[pi,value('primary'),value('alternative'),value('retries')].join('-'),panel=DATA.panels[key],cell=panel[value('steps')][value('budget')];
finish({budget:value('budget'),maximumCalls:value('steps'),failureProbability:value('probability'),primaryAvailable:!!value('primary'),alternativeAvailable:!!value('alternative'),retries:value('retries'),...cell},[
Plotly.react('plot',[{type:'heatmap',x:DATA.budgets,y:DATA.steps,z:panel.map(row=>row.map(c=>c.success_rate)),zmin:0,zmax:1,colorscale:'Viridis',colorbar:{title:{text:'Success frequency'}}}],{...layout,title:{text:'Empirical supported resolution · selected cell '+cell.success_rate.toFixed(3)},xaxis:{title:{text:'Execution budget'}},yaxis:{title:{text:'Maximum calls'}}},config),
Plotly.react('secondary',[{type:'heatmap',x:DATA.budgets,y:DATA.steps,z:panel.map(row=>row.map(c=>c.average_cost)),colorscale:'Viridis',colorbar:{title:{text:'Synthetic cost'}}}],{...layout,height:400,title:{text:'Mean charged cost'},xaxis:{title:{text:'Execution budget'}},yaxis:{title:{text:'Maximum calls'}}},config)]);}
''')
    write_json(out / "09_constraint_results.json", dict(default=default, trials=trials,
                                                       heatmap_trials=heatmap_trials, recovery=recovery))


def coordination(out):
    records = {name: m.coordinate(name) for name in ("supervisor", "peer")}
    positions = {"Supervisor": (0, 1), "Research": (-1, 0), "SQL": (1, 0), "Validation": (0, -1)}
    def draw(fig, frame):
        for ax, (name, record) in zip(fig.subplots(1, 2), records.items()):
            upto = min(frame + 1, len(record["messages"]))
            selected = record["messages"][:upto]
            edges = list(dict.fromkeys((msg["sender"], msg["recipient"]) for msg in record["messages"]))
            active = selected[-1]["recipient"]
            r.graph(ax, list(m.ROLES), edges, active, [(msg["sender"], msg["recipient"]) for msg in selected],
                    positions=positions, title=f"{name}: message {upto}/{record['message_count']}\n"
                    f"{selected[-1]['sender']} → {active}: {selected[-1]['kind']}")
        fig.suptitle("10 · Actual synchronous queues; local policies, source validation and rework", fontsize=14)
        fig.text(.1, .01, "Sequential logical rounds, not parallel speed or elapsed time. Extra agents do not guarantee correctness.", fontsize=10)
    r.animation(out / "10_multi_agent_coordination.gif", max(v["message_count"] for v in records.values()), draw, (13, 7), 2)
    def compare(fig):
        ax = fig.subplots()
        metrics = ["message_count", "tool_calls", "rounds", "cost"]
        x = np.arange(len(metrics))
        for i, (name, rec) in enumerate(records.items()):
            ax.bar(x + (i-.5)*.35, [rec[key] for key in metrics], width=.35,
                   label=name, color=r.PALETTE[i])
        ax.set(xticks=x, xticklabels=["Messages", "Tool calls", "Logical rounds", "Synthetic cost"],
               title="10 · Computed coordination overhead under authored routing rules")
        ax.legend()
    r.figure(out / "10_coordination_comparison.png", compare)
    r.page(out / "10_message_network.html", "10 · Multi-agent message passing",
           "Supervisor delegates and aggregates, research retrieves a policy, SQL returns an aggregate, validation requires independent source IDs and requests rework when SQL provenance is missing. Peer mode lets workers send evidence directly to validation. Both are synchronous deterministic toy protocols; message count depends on these authored rules, not an inherent topology ranking.",
           r.select("topology", "Coordination topology", list(records)) + r.input_range("step", "Message index", 1, 1, 18, 1),
           dict(records=records, positions=positions), '''
function render(){const rec=DATA.records[el('topology').value],step=Math.min(value('step'),rec.messages.length),messages=rec.messages.slice(0,step),pos=DATA.positions;
const traces=messages.map((msg,i)=>({type:'scatter',mode:'lines',x:[pos[msg.sender][0],pos[msg.recipient][0]],y:[pos[msg.sender][1],pos[msg.recipient][1]],line:{width:i===step-1?5:1,color:msg.kind.includes('rework')?'#BD6100':'#087F8C'},name:msg.sender+' → '+msg.recipient+': '+msg.kind,showlegend:false}));
traces.push({type:'scatter',mode:'markers+text',x:Object.values(pos).map(p=>p[0]),y:Object.values(pos).map(p=>p[1]),text:Object.keys(pos),textposition:'top center',marker:{size:35,color:'#2874A6'},showlegend:false});
finish({topology:rec.topology,messageIndex:step,current:messages.at(-1),inboxes:Object.fromEntries(Object.keys(pos).map(role=>[role,messages.filter(msg=>msg.recipient===role)])),finalMetrics:step===rec.messages.length?{messages:rec.message_count,toolCalls:rec.tool_calls,rounds:rec.rounds,cost:rec.cost,complete:rec.complete,validation:rec.validation}:null},[
Plotly.react('plot',traces,{...layout,title:{text:'Message '+step+' / '+rec.message_count},xaxis:{visible:false},yaxis:{visible:false}},config)]);}
''')
    write_json(out / "10_coordination_results.json", records)


GENERATORS = {
    "architecture": architecture, "loop": loop, "action-selection": action_selection,
    "state-transitions": state_transitions, "partial-observability": partial_observability,
    "reliability": reliability, "utility": utility, "execution": execution,
    "constraints": constraints, "coordination": coordination,
}


def gallery(out):
    items = sorted(out.glob("*.html"))
    links = ''.join(f'<option value="{p.name}">{p.stem.replace("_", " ")}</option>' for p in items if p.name != "index.html")
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Day 89 · AI Agent Learning Lab</title><style>body{{margin:0;color:#153044;background:#F4F7FA;font:16px system-ui}}header{{padding:18px}}select{{font:inherit;padding:10px}}iframe{{width:100%;height:calc(100vh - 170px);border:0;background:white}}</style>
<header><h1>Day 89 · AI Agent Learning Lab</h1><label>Learning module <select id="module" aria-label="Learning module">{links}</select></label>
<p>Offline synthetic simulations · computed data · no LLM API · drag 3D surfaces to rotate and zoom</p></header>
<iframe id="view" title="Interactive learning module"></iframe><script>
const select=document.getElementById('module'),frame=document.getElementById('view');
function load(){{frame.src=select.value;}}select.onchange=load;load();</script></html>'''
    (out / "index.html").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--visualization", choices=list(GENERATORS))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "visual-lab")
    parser.add_argument("--headless", action="store_true", help="Explicit compatibility flag; rendering is always headless.")
    args = parser.parse_args()
    r.setup()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selection = list(GENERATORS) if args.all else [args.visualization]
    for name in selection:
        print(f"Generating {name}...", flush=True)
        GENERATORS[name](out)
    gallery(out)
    metadata = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), seed=m.SEED,
                    python=sys.version, platform=platform.platform(), selected=selection,
                    packages={p: importlib.metadata.version(p) for p in
                              ["numpy", "pandas", "matplotlib", "Pillow", "plotly", "networkx"]},
                    source_hashes={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                   for name in ["example.py", "lab_models.py", "lab_rendering.py", "visualization_lab.py"]},
                    artifacts=[dict(name=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                               for p in sorted(out.iterdir()) if p.is_file() and p.name != "run_manifest.json"])
    write_json(out / "run_manifest.json", metadata)
    print(f"Generated {len(metadata['artifacts'])} artifacts in {out}", flush=True)


if __name__ == "__main__":
    main()
