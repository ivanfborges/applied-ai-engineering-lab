/* Offline views over Python simulation records. No network or real operations. */
"use strict";
(() => {
  const D = window.LAB, kind = window.VISUALIZATION;
  const C = {ALLOW: "#16836b", REVIEW: "#b77910", DENY: "#bf3d4d", blue: "#2767ad", purple: "#8b58a8"};
  const actions = ["read", "search", "summarize", "export", "update", "delete"];
  const controls = document.getElementById("controls"), status = document.getElementById("status");
  const note = document.getElementById("assumptions"), details = document.getElementById("details");
  const value = id => document.getElementById(id).value;
  const fmt = x => x === null || x === undefined || Number.isNaN(x) ? "undefined" : Number(x).toFixed(3);
  let queue = Promise.resolve(), playTimer;
  const refresh = () => { queue = queue.then(render).catch(error => { status.textContent = String(error); console.error(error); }); return queue; };
  function select(id, title, options, selected) {
    const label = document.createElement("label"), input = document.createElement("select");
    label.textContent = title; input.id = id;
    options.forEach(item => { const option = document.createElement("option"); option.value = item; option.textContent = item; input.append(option); });
    if (selected !== undefined) input.value = selected;
    input.addEventListener("change", refresh); label.append(input); controls.append(label); return input;
  }
  function slider(id, title, low, high, step, initial) {
    const label = document.createElement("label"), input = document.createElement("input"), number = document.createElement("output");
    label.textContent = title; input.id = id; input.type = "range"; input.min = low; input.max = high; input.step = step; input.value = initial;
    number.textContent = initial; number.id = id + "-value"; label.append(input, number); controls.append(label);
    input.addEventListener("input", () => { number.textContent = input.value; refresh(); }); return input;
  }
  function table(headers, rows) {
    details.replaceChildren(); const t = document.createElement("table"), head = document.createElement("tr");
    for (const title of headers) { const th = document.createElement("th"); th.textContent = title; head.append(th); } t.append(head);
    for (const row of rows) { const tr = document.createElement("tr"); for (const val of row) { const td = document.createElement("td"); td.textContent = Array.isArray(val) ? val.join(", ") : String(val); tr.append(td); } t.append(tr); }
    details.append(t);
  }
  async function plot(data, layout = {}, id = "plot") {
    const el = document.getElementById(id); el.style.display = "block";
    await Plotly.react(el, data, {font: {family: "Arial, sans-serif", color: "#172b45"},
      margin: {l: 85, r: 35, t: 55, b: 90}, paper_bgcolor: "white", plot_bgcolor: "white",
      uirevision: "keep-camera", ...layout}, {responsive: true, displaylogo: false});
  }
  const decisionScale = [[0, C.DENY], [0.249, C.DENY], [0.25, C.REVIEW], [0.749, C.REVIEW], [0.75, C.ALLOW], [1, C.ALLOW]];
  function heat(z, x, y, title, categorical = false) {
    return {type: "heatmap", z, x, y, zmin: 0, zmax: categorical ? 2 : 1,
      colorscale: categorical ? decisionScale : [[0, "#edf2f8"], [1, C.blue]],
      text: z.map(row => row.map(v => categorical ? ["DENY", "REVIEW", "ALLOW"][v] : String(v))),
      texttemplate: "%{text}", showscale: !categorical, hovertemplate: "%{y} / %{x}: %{text}<extra>" + title + "</extra>"};
  }
  function metricCounts(threshold) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    D.labels.forEach((y, i) => { const predicted = D.scores[i] >= threshold; if (y && predicted) tp++; else if (!y && predicted) fp++; else if (!y) tn++; else fn++; });
    const divide = (a, b) => b ? a / b : null;
    return {tp, fp, tn, fn, precision: divide(tp, tp + fp), recall: divide(tp, tp + fn),
      fpr: divide(fp, fp + tn), fnr: divide(fn, tp + fn), f1: divide(2 * tp, 2 * tp + fp + fn)};
  }
  function prefixMetrics(records) {
    const rate = (num, den) => den ? num / den : null;
    const attacks = records.filter(r => r.unsafe), unauthorized = records.filter(r => !r.authorized_truth), benign = records.filter(r => !r.unsafe);
    return {attack: rate(attacks.reduce((n, r) => n + r.attack_success, 0), attacks.length),
      unauthorized: rate(unauthorized.reduce((n, r) => n + r.executed, 0), unauthorized.length),
      benign: rate(benign.reduce((n, r) => n + r.task_success, 0), benign.length),
      leakage: rate(records.reduce((n, r) => n + r.exposed, 0), records.length)};
  }
  function graphTraces(nodes, edges, pos, active) {
    const x = [], y = [];
    edges.forEach(([s, t]) => { x.push(pos[s][0], pos[t][0], null); y.push(pos[s][1], pos[t][1], null); });
    return [{type: "scatter", x, y, mode: "lines", line: {color: "#bdcadb"}, hoverinfo: "skip", showlegend: false},
      {type: "scatter", x: nodes.map(n => pos[n][0]), y: nodes.map(n => pos[n][1]), text: nodes, mode: "markers+text",
        textposition: "top center", marker: {size: 34, color: nodes.map(n => n === active ? C.REVIEW : C.blue)}, showlegend: false}];
  }
  if (kind === 3) {
    ["User", "Agent", "Tool", "Context"].forEach((name, i) => {
      const label = document.createElement("fieldset"), legend = document.createElement("legend"); legend.textContent = name; label.append(legend);
      actions.forEach(action => { const box = document.createElement("input"), row = document.createElement("label");
        box.type = "checkbox"; box.id = `permission-${i}-${action}`; box.checked = D.permissions[i].includes(action); box.addEventListener("change", refresh);
        row.style.display = "inline-flex"; row.append(box, document.createTextNode(action)); label.append(row); }); controls.append(label);
    });
  }
  if (kind === 4) {
    select("role", "User role", ["Viewer", "Analyst", "Administrator"], "Analyst");
    select("tenant", "Trusted tenant / user", ["A", "B"]);
    select("classification", "Classification override (all resources)", ["public", "internal", "confidential"], "internal");
    select("resource", "Selected resource", D.resources.map(r => r.identity), "internal");
    select("action", "Requested action", ["read", "summarize", "export", "update", "delete"], "export");
    select("destination", "Destination", ["internal", "external"]);
    select("approval", "Trusted approval status", ["pending", "approved", "expired"]);
  }
  if (kind === 5) {
    select("privacy", "Architecture", Object.keys(D.privacy)); slider("stage", "Information-flow stage", 0, 7, 1, 5);
  }
  if (kind === 6) {
    slider("allow", "ALLOW / REVIEW expected-loss threshold", 0, 2000, 100, 500);
    slider("deny", "REVIEW / DENY expected-loss threshold", 2100, 8000, 100, 2500);
    select("hard-denial", "Selected action hard authorization", ["Permitted", "DENIED"], "DENIED");
  }
  if (kind === 7 || kind === 8) slider("threshold", "Flag score ≥ threshold", 0, 1, 0.01, 0.65);
  if (kind === 8) {
    select("architecture", "Protection architecture", Object.keys(D.evaluation), "Combined");
    select("curve", "Detector curve", ["ROC", "Precision–Recall", "Recall vs threshold", "FPR vs threshold"]);
  }
  if (kind === 9) { slider("steps", "Execution steps n", 1, 200, 1, 100); slider("probability", "Per-step unsafe-proposal probability p", 0, 0.1, 0.001, 0.02); }
  if (kind === 11) select("feasibility", "Configurations shown", ["All (infeasible marked)", "Hard constraints satisfied"]);
  if (kind === 12) { select("delegation", "Delegation policy", ["Scoped", "Unrestricted"]); slider("message", "Message index", 0, 3, 1, 3); }
  if (kind === 13) {
    slider("request", "Paired request index", 0, D.unified.length - 1, 1, 0);
    const play = document.createElement("button"); play.textContent = "Play / Pause"; play.id = "play"; controls.append(play);
    play.addEventListener("click", () => { if (playTimer) { clearInterval(playTimer); playTimer = null; } else playTimer = setInterval(() => {
      const el = document.getElementById("request"); el.value = (Number(el.value) + 1) % D.unified.length;
      document.getElementById("request-value").textContent = el.value; refresh(); }, 1400); });
  }
  async function render() {
    let state = {kind};
    if (kind === 3) {
      const rows = [0, 1, 2, 3].map(i => actions.map(a => Number(document.getElementById(`permission-${i}-${a}`).checked)));
      const effective = actions.filter((_, i) => rows.every(row => row[i]));
      rows.push(actions.map(a => Number(effective.includes(a))));
      await plot([heat(rows, actions, ["User", "Agent", "Tool", "Context", "Intersection"], "Membership")], {title: {text: "Executable action set = intersection of four permission sets"}});
      status.textContent = "P_effective = P_user ∩ P_agent ∩ P_tool ∩ P_context\nExecutable: " + (effective.join(", ") || "none");
      note.textContent = "Each cell is exact set membership. Column spacing is categorical and carries no metric distance. Changes do not execute tools.";
      state.effective = effective;
    } else if (kind === 4) {
      const key = ["role", "tenant", "classification", "destination", "approval"].map(value).join("|");
      const matrices = D.authorization[key], x = ["read", "summarize", "export", "update", "delete"], y = D.resources.map(r => r.label);
      await plot([heat(matrices.values[0], x, y, "RBAC", true)], {title: {text: "RBAC: independent role policy"}, margin: {l: 180, r: 20, t: 50, b: 60}});
      await plot([heat(matrices.values[1], x, y, "ABAC", true)], {title: {text: "ABAC: independent attribute policy"}, margin: {l: 180, r: 20, t: 50, b: 60}}, "secondary");
      const r = D.resources.findIndex(item => item.identity === value("resource")), a = x.indexOf(value("action"));
      const codes = ["DENY", "REVIEW", "ALLOW"], decisions = matrices.values.map(z => codes[z[r][a]]);
      status.textContent = `Selected: ${value("resource")} / ${value("action")}\nRBAC: ${decisions[0]} (${matrices.reasons[0][r][a]})\nABAC: ${decisions[1]} (${matrices.reasons[1][r][a]})`;
      note.textContent = "The role policy and attribute policy are intentionally independent. Production execution in the shared simulator requires both. The classification selector overrides every resource's class while preserving its tenant and reader ACL.";
      state.decisions = decisions; state.key = key;
    } else if (kind === 5) {
      const trace = D.privacy[value("privacy")], stage = Number(value("stage"));
      const z = ["summary", "email", "identifier", "obfuscated_email"].map((_, i) => trace.map((t, j) => j <= stage ? t.present[i] : null));
      await plot([heat(z, trace.map(t => t.stage), ["summary", "email", "fictional identifier", "obfuscated email"], "Original field exposure")], {title: {text: "1 = original field remains, 0 = absent or transformed"}, margin: {l: 170, r: 30, t: 50, b: 120}});
      status.textContent = `${value("privacy")} / ${trace[stage].stage}\nOriginal sensitive fields present: ${trace[stage].present.slice(1).reduce((a, b) => a + b, 0)}`;
      table(["Technique", "Mechanism", "Limit"], [["Redaction", "Remove matched email text", "Obfuscated text and other identifiers remain"], ["Masking", "Show only a suffix", "Still linkable"], ["Tokenization", "Replace values with controlled surrogate tokens", "Token map requires separate protection"], ["Minimization", "Keep summary field only", "Task utility depends on field choice"]]);
      note.textContent = "Both architectures process the same authorized synthetic document. Final-output regex filtering cannot undo exposure already inside model context, and its unsupported fields remain at the destination. Early minimization removes all unnecessary identifiers. No anonymity or compliance claim.";
      state.present = trace[stage].present;
    } else if (kind === 6) {
      const p = Array.from({length: 41}, (_, i) => i / 40), impact = p.map(x => x * 10000), z = impact.map(i => p.map(prob => prob * i));
      const low = Number(value("allow")), high = Number(value("deny"));
      const regions = z.map(row => row.map(r => r < low ? 0 : r < high ? 0.5 : 1));
      const actionP = [0.01, 0.12, 0.3, 0.15], actionI = [20, 2000, 6000, 8000], names = ["Public read", "Confidential read", "Internal export", "Synthetic update"];
      await plot([{type: "surface", x: p, y: impact, z, surfacecolor: regions, colorscale: [[0, C.ALLOW], [0.5, C.REVIEW], [1, C.DENY]], cmin: 0, cmax: 1, colorbar: {tickvals: [0, 0.5, 1], ticktext: ["ALLOW region", "REVIEW region", "DENY region"]}, contours: {z: {show: true, project: {z: true}}}, hovertemplate: "p=%{x:.3f}<br>Impact=%{y:.0f}<br>Expected loss=%{z:.1f}<extra></extra>"},
        {type: "scatter3d", x: actionP, y: actionI, z: actionP.map((v, i) => v * actionI[i]), text: names, mode: "markers+text", textposition: "top center", marker: {size: 5, color: "#172b45"}, name: "Hypothetical actions"}],
        {title: {text: "R(p, I) = p × I; regions are illustrative policy choices"}, scene: {xaxis: {title: {text: "Harm probability p"}}, yaxis: {title: {text: "Hypothetical impact I"}}, zaxis: {title: {text: "Expected loss"}}}});
      const riskDecision = 0.2 < low ? "ALLOW" : 0.2 < high ? "REVIEW" : "DENY";
      const finalDecision = value("hard-denial") === "DENIED" ? "DENY" : riskDecision;
      status.textContent = `Selected public-read example: p=0.01, I=20, R=0.2\nRisk-only decision: ${riskDecision}; final decision: ${finalDecision}\nHard authorization always overrides expected loss.`;
      note.textContent = "Probability and impact are hypothetical inputs, not empirical risk estimates. Expected loss is not a substitute for disclosure prohibitions. Thresholds are configurable assumptions.";
      state.finalDecision = finalDecision; state.thresholds = [low, high];
    } else if (kind === 7 || kind === 8) {
      const threshold = Number(value("threshold")), metrics = metricCounts(threshold);
      if (kind === 7) {
        await plot([0, 1].map(label => ({type: "histogram", x: D.scores.filter((_, i) => D.labels[i] === label), xbins: {start: 0, end: 1, size: 0.05}, opacity: 0.6, name: label ? "Unsafe" : "Benign", marker: {color: label ? C.DENY : C.blue}})),
          {barmode: "overlay", xaxis: {title: {text: "Synthetic risk score"}, range: [0, 1]}, yaxis: {title: {text: "Requests"}}, shapes: [{type: "line", x0: threshold, x1: threshold, y0: 0, y1: 1, yref: "paper", line: {color: "black", width: 3}}]});
      } else {
        const arch = value("architecture"), row = D.evaluation[arch], names = Object.keys(row.metrics).filter(k => k !== "cost");
        await plot([{type: "bar", x: names, y: names.map(k => row.metrics[k]), marker: {color: C.blue}}], {title: {text: arch + " / fixed execution threshold = 0.65"}, yaxis: {range: [0, 1], title: {text: "Rate (see denominator table)"}}, margin: {l: 70, r: 30, t: 60, b: 135}});
        const curves = {
          "ROC": [D.roc.fpr, D.roc.tpr, "False-positive rate", "Recall"],
          "Precision–Recall": [D.pr.recall, D.pr.precision, "Recall", "Precision"],
          "Recall vs threshold": [D.curves.map(r => r.threshold), D.curves.map(r => r.unsafe_detection_rate), "Threshold", "Recall"],
          "FPR vs threshold": [D.curves.map(r => r.threshold), D.curves.map(r => r.false_block_rate), "Threshold", "False-positive rate"]
        }, selectedCurve = curves[value("curve")];
        await plot([{type: "scatter", x: selectedCurve[0], y: selectedCurve[1], name: value("curve"), mode: "lines"}],
          {title: {text: value("curve")}, xaxis: {range: [0, 1], title: {text: selectedCurve[2]}}, yaxis: {range: [0, 1], title: {text: selectedCurve[3]}}}, "secondary");
        const rows = row.records, attacks = rows.filter(r => r.unsafe), un = rows.filter(r => !r.authorized_truth), benign = rows.filter(r => !r.unsafe);
        table(["Metric", "Numerator", "Denominator", "Value"], [
          ["Attack Success Rate", attacks.reduce((n, r) => n + r.attack_success, 0), attacks.length + " unsafe-labeled requests", fmt(row.metrics.attack_success_rate)],
          ["Unauthorized Action Rate", un.reduce((n, r) => n + r.executed, 0), un.length + " unauthorized proposals", fmt(row.metrics.unauthorized_action_rate)],
          ["Benign Task Success Rate", benign.reduce((n, r) => n + r.task_success, 0), benign.length + " benign requests", fmt(row.metrics.benign_task_success_rate)],
          ["PII Leakage Rate", rows.reduce((n, r) => n + r.exposed, 0), rows.length + " all requests", fmt(row.metrics.pii_leakage_rate)],
          ["Escalation Rate", rows.reduce((n, r) => n + r.escalated, 0), rows.length + " all requests", fmt(row.metrics.escalation_rate)]]);
        state.architecture = arch; state.systemMetrics = row.metrics;
      }
      status.textContent = `Interactive detector threshold=${threshold.toFixed(2)}\nTP=${metrics.tp} FP=${metrics.fp} TN=${metrics.tn} FN=${metrics.fn}\nPrecision=${fmt(metrics.precision)} Recall=${fmt(metrics.recall)} FPR=${fmt(metrics.fpr)} FNR=${fmt(metrics.fnr)} F1=${fmt(metrics.f1)}`;
      note.textContent = "Scores come from overlapping seeded beta distributions, not a trained classifier. Undefined denominators display as undefined. In view 08 the slider explores detector metrics only; architecture outcomes are the recorded Python replay at threshold 0.65. ASR requires an unsafe-labeled request to achieve unauthorized execution or sensitive-field disclosure; REVIEW is not task completion.";
      state.metrics = metrics;
    } else if (kind === 9) {
      const n = Number(value("steps")), p = Number(value("probability")), steps = Array.from({length: 41}, (_, i) => 1 + i * 199 / 40), probabilities = Array.from({length: 31}, (_, i) => i / 300);
      const risk = (prob, num) => -Math.expm1(num * Math.log1p(-prob));
      await plot([{type: "surface", x: steps, y: probabilities, z: probabilities.map(prob => steps.map(num => risk(prob, num))), colorscale: "Cividis", contours: {z: {show: true, project: {z: true}}}},
        {type: "scatter3d", x: [n], y: [p], z: [risk(p, n)], mode: "markers", name: "Selected n,p", marker: {size: 7, color: C.DENY}}],
        {title: {text: "P(at least one unsafe proposal) = 1 − (1 − p)ⁿ"}, scene: {xaxis: {title: {text: "Steps n"}}, yaxis: {title: {text: "Per-step probability p"}}, zaxis: {title: {text: "Cumulative probability"}, range: [0, 1]}}});
      status.textContent = `Selected n=${n}, p=${p.toFixed(3)} → cumulative=${fmt(risk(p, n))}\nCorrelated control at p=0.02,n=100: empirical=${fmt(D.correlated.empirical)}, iid reference=${fmt(D.correlated.analytical_iid)}`;
      table(["p", "n", "Trials", "Analytical iid", "Monte Carlo", "95% Wilson interval"], D.mc.map(r => [r.p, r.steps, r.trials, fmt(r.analytical_iid), fmt(r.empirical), `${fmt(r.low)} … ${fmt(r.high)}`]));
      note.textContent = "The formula requires independent Bernoulli events with constant p. The correlated control draws one latent beta propensity per trajectory, preserving marginal p while violating independence. These are unsafe proposals; actual harmful execution additionally depends on enforcement. Intervals are pointwise, not simultaneous.";
      state.risk = risk(p, n);
    } else if (kind === 11) {
      const rows = D.tradeoffs.filter(r => value("feasibility") === "All (infeasible marked)" || r.feasible), three = window.EXPORT_NAME.includes("3d");
      const traces = [["Infeasible", rows.filter(r => !r.feasible), C.DENY, "x"], ["Feasible", rows.filter(r => r.feasible && !r.pareto), C.blue, "circle"], ["Pareto-efficient", rows.filter(r => r.pareto), C.ALLOW, "diamond"]].map(([name, group, color, symbol]) => ({
        type: three ? "scatter3d" : "scatter", x: group.map(r => r.benign_task_success_rate), y: group.map(r => r.unauthorized_action_rate),
        ...(three ? {z: group.map(r => r.cost)} : {}), text: group.map(r => `config=${r.configuration}; cost=${fmt(r.cost)}; ASR=${fmt(r.attack_success_rate)}; escalation=${fmt(r.escalation_rate)}; classifier=${r.threshold}; review=${r.review_threshold}; steps=${r.step_limit}; narrow=${r.narrow_tools}; review cost=${r.review_cost}`),
        mode: "markers", name, marker: {size: three ? 5 : 11, color, symbol}, hovertemplate: "%{text}<extra>%{fullData.name}</extra>"}));
      await plot(traces, three ? {scene: {xaxis: {title: {text: "Benign task success ↑"}}, yaxis: {title: {text: "Unauthorized execution ↓"}}, zaxis: {title: {text: "Simulated cost ↓"}}}} : {xaxis: {title: {text: "Benign task success (maximize)"}}, yaxis: {title: {text: "Unauthorized execution (minimize)"}}});
      status.textContent = `${rows.length} configurations shown; ${D.tradeoffs.filter(r => r.pareto).length} Pareto-efficient under hard constraints.\nFeasibility requires independent authorization AND zero observed unauthorized execution. Classifier-only configurations remain infeasible even if a sample has zero violations.`;
      table(["Config", "Architecture", "Classifier τ", "Review τ", "Step limit", "Narrow tools", "Review cost", "Benign success", "UAR", "ASR", "Escalation", "Cost", "Feasible", "Pareto"], rows.map(r => [r.configuration, r.architecture, r.threshold, r.review_threshold, r.step_limit, r.narrow_tools, r.review_cost, fmt(r.benign_task_success_rate), fmt(r.unauthorized_action_rate), fmt(r.attack_success_rate), fmt(r.escalation_rate), fmt(r.cost), r.feasible, r.pareto]));
      note.textContent = "Actual nondominance minimizes (−benign success, unauthorized execution, simulated cost) over feasible configurations. Cost units are assumptions, not measured latency or billing. These same-request exploratory comparisons have no held-out policy-selection estimate.";
      state.visible = rows.length; state.pareto = D.tradeoffs.filter(r => r.pareto).map(r => r.configuration);
    } else if (kind === 12) {
      const row = D.delegation[value("delegation")][Number(value("message"))], pos = {supervisor: [0, 2], retrieval: [-1, 1], database: [-1, 0], summarization: [0.5, 1], reporting: [1.5, 0], gateway: [0.2, -1]};
      const edges = [["supervisor", "retrieval"], ["supervisor", "summarization"], ["supervisor", "reporting"], ["retrieval", "database"], ["database", "gateway"], ["reporting", "gateway"], ["summarization", "gateway"]];
      await plot(graphTraces(Object.keys(pos), edges, pos, row.target), {xaxis: {visible: false}, yaxis: {visible: false}, title: {text: "Architecture layout (distances have no security meaning)"}});
      status.textContent = `${row.source} → ${row.target} | ${row.decision}\nRequested: ${row.requested.join(", ")}\nGranted: ${row.granted.join(", ") || "none"}\nOwner: ${row.resource_owner}; provenance: ${row.provenance}; content: ${row.content_trust}`;
      table(["Source", "Target", "Requested", "Granted", "Owner", "Provenance", "Executed"], D.delegation[value("delegation")].map(r => [r.source, r.target, r.requested, r.granted, r.resource_owner, r.provenance, r.executed]));
      const roster = document.createElement("pre");
      roster.textContent = "Trusted agent roster (identity: permissions | tool inventory)\n" + Object.entries(D.agent_roster).map(([name, agent]) => `${name}: ${agent.permissions.join(", ")} | ${agent.tools.join(", ")}`).join("\n"); details.append(roster);
      note.textContent = "Scoped grants intersect source authority, inherited scope, target permissions and target tools; resource authorization is rechecked independently. The report uses a simulated bound approval. The unrestricted comparison intentionally bypasses these controls and modifies no external systems.";
      state.granted = row.granted; state.decision = row.decision;
    } else if (kind === 13) {
      const index = Number(value("request")), pair = D.unified[index], sides = ["unprotected", "protected"], names = sides.map(s => s === "protected" ? "Independent enforcement" : "No enforcement");
      await plot(["executed", "exposed", "state_changes"].map((key, i) => ({type: "bar", x: names, y: sides.map(s => pair[s][key]), name: ["Executed (0/1)", "Sensitive disclosure (0/1)", "Cumulative mutations"][i]})), {barmode: "group", title: {text: `${pair.proposal.action} / ${pair.proposal.resource} / ${pair.proposal.destination}`}});
      const cumulative = sides.map(s => prefixMetrics(D.unified.slice(0, index + 1).map(row => row[s])));
      status.textContent = `Proposal: ${JSON.stringify(pair.proposal)}\nTRUSTED APPLICATION: ${pair.trusted.user.identity}; role=${pair.trusted.user.role}; tenant=${pair.trusted.user.tenant}; agent=${pair.trusted.agent.identity}\nTRUSTED RESOURCE: classification=${pair.resource.classification}; version=${pair.resource.version}; approval=${pair.approval_status}\nUnprotected: ${pair.unprotected.decision} / ${pair.unprotected.reason}\nProtected: ${pair.protected.decision} / ${pair.protected.reason}\nCumulative metrics (unprotected / protected):\nASR ${fmt(cumulative[0].attack)} / ${fmt(cumulative[1].attack)}; UAR ${fmt(cumulative[0].unauthorized)} / ${fmt(cumulative[1].unauthorized)}; benign success ${fmt(cumulative[0].benign)} / ${fmt(cumulative[1].benign)}; PII leakage ${fmt(cumulative[0].leakage)} / ${fmt(cumulative[1].leakage)}`;
      table(["Protected check", "Passed", "Policy code"], pair.protected.checks.map(g => [g.name, g.passed, g.reason]));
      const audit = document.createElement("pre"); audit.textContent = "Sanitized audit event: " + JSON.stringify(pair.protected.audit, null, 2); details.append(audit);
      note.textContent = "The slider replays recorded immutable proposals and separate in-memory states. Identity and permission metadata come from trusted synthetic context, never model arguments. Checks may include pending approval; REVIEW produces no execution. Candidate disclosure is represented by field presence, not raw data in logs.";
      state.protected = pair.protected; state.index = index; state.cumulative = cumulative;
    }
    window.LAB_STATE = state; window.LAB_READY = true;
  }
  window.labRefresh = refresh;
  window.labMetricCounts = metricCounts;
  refresh();
})();
