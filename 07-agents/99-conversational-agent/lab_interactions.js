/* Standalone Plotly controls; synthetic payloads are embedded by the exporter. */
(function () {
  "use strict";
  const safeRatio = (a, b) => b > 0 ? a / b : null;
  function riskThreshold(error, human) {
    if (!Number.isFinite(error) || error <= 0 || !Number.isFinite(human) || human < 0) throw new Error("Invalid costs");
    return Math.max(0, 1 - human / error);
  }
  function coverageMetrics(data, threshold, mode) {
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new Error("Invalid threshold");
    if (!["calibrated", "miscalibrated"].includes(mode)) throw new Error("Invalid estimate");
    let eligible = 0, automated = 0, correct = 0, escalated = 0, denied = 0;
    data[mode].forEach((p, i) => {
      if (!data.authorized[i]) { denied++; return; }
      if (!data.mandatory_review[i]) {
        eligible++;
        if (p >= threshold) { automated++; if (data.correct[i]) correct++; return; }
      }
      escalated++;
    });
    const accuracy = safeRatio(correct, automated);
    return {threshold, estimate: mode, total: data[mode].length, eligible, automated,
      correct_automated: correct, coverage: safeRatio(automated, eligible), accuracy,
      risk: accuracy === null ? null : 1 - accuracy, escalated,
      escalation_rate: safeRatio(escalated, data[mode].length), denied,
      business_cost_units: 10 * (automated - correct) + escalated};
  }
  const utilities = {safeRatio, riskThreshold, coverageMetrics};
  if (typeof module !== "undefined") module.exports = utilities;
  if (typeof document === "undefined") return;
  window.LAB_UTILS = utilities;
  const {data: D, view, title, assumptions} = window.LAB;
  const $ = id => document.getElementById(id);
  const C = {blue: "#3869b1", purple: "#7954ad", teal: "#008c91", green: "#23845b", amber: "#c48616", red: "#c2444b", gray: "#c1c8d1", ink: "#23344b"};
  const sum = (a, f = x => x) => a.reduce((s, x) => s + f(x), 0);
  const fmt = (value, digits = 3) => value === null || value === undefined ? "undefined" : Number(value).toFixed(digits);
  const percent = value => value === null ? "undefined" : `${(100 * value).toFixed(1)}%`;
  const range = (a, b, count) => Array.from({length: count}, (_, i) => a + (b-a)*i/(count-1));
  $("title").textContent = title;
  $("assumptions").textContent = assumptions + ". Every value is a constructed simulation input or computed diagnostic, not a production benchmark.";
  let pendingPlots = [];
  function plot(id, traces, layout = {}) {
    // Plotly.js expects title objects; legacy strings silently lose visible labels.
    layout = {...layout};
    if (typeof layout.title === "string") layout.title = {text: layout.title, font: {size: 15}, automargin: true};
    for (const axis of ["xaxis", "yaxis"]) {
      if (layout[axis] && typeof layout[axis].title === "string") layout[axis] = {...layout[axis], title: {text: layout[axis].title}};
    }
    if (layout.scene) {
      layout.scene = {...layout.scene};
      for (const axis of ["xaxis", "yaxis", "zaxis"]) {
        const specification = layout.scene[axis];
        if (specification && typeof specification.title === "string") layout.scene[axis] = {...specification, title: {text: specification.title}};
      }
    }
    pendingPlots.push(Plotly.react(id, traces, {
      paper_bgcolor: "white", plot_bgcolor: "white", font: {family: "Arial, sans-serif", color: C.ink, size: 12},
      margin: {l: 70, r: 50, t: 75, b: 100}, legend: {orientation: "h", x: 0, y: -.17},
      hovermode: "closest", uirevision: view, ...layout,
    }, {responsive: true, displaylogo: false, scrollZoom: true}));
  }
  function finish() {
    const promises = pendingPlots; pendingPlots = [];
    window.LAB_READY = false;
    Promise.all(promises).then(() => { window.LAB_READY = true; window.LAB_RENDER_COUNT = (window.LAB_RENDER_COUNT || 0) + 1; });
  }
  function panels(ids, wide = []) {
    $("panels").replaceChildren();
    ids.forEach(id => { const div = document.createElement("div"); div.id = id; div.className = "plot" + (wide.includes(id) ? " wide" : ""); $("panels").appendChild(div); });
  }
  function select(id, label, values, initial) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    const input = document.createElement("select"); input.id = id;
    values.forEach(value => { const option = document.createElement("option"); option.value = value; option.textContent = value; input.appendChild(option); });
    if (initial !== undefined) input.value = initial;
    wrapper.appendChild(input); $("controls").appendChild(wrapper); return input;
  }
  function slider(id, label, min, max, step, initial) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    const input = document.createElement("input"); input.id = id; input.type = "range";
    Object.assign(input, {min, max, step, value: initial});
    const output = document.createElement("output"); output.id = `${id}-value`; output.textContent = initial;
    input.addEventListener("input", () => { output.textContent = Number(input.value).toFixed(step < 1 ? 2 : 0); });
    wrapper.append(input, output); $("controls").appendChild(wrapper); return input;
  }
  function checkbox(id, label, checked) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    const input = document.createElement("input"); input.id = id; input.type = "checkbox"; input.checked = checked;
    wrapper.appendChild(input); $("controls").appendChild(wrapper); return input;
  }
  function cards(entries) {
    $("metrics").replaceChildren();
    entries.forEach(([label, value]) => {
      const div = document.createElement("div"); div.className = "metric";
      const strong = document.createElement("strong"); strong.textContent = value;
      const text = document.createElement("span"); text.textContent = label; div.append(strong, text); $("metrics").appendChild(div);
    });
  }
  function details(id, text) { const pre = document.createElement("pre"); pre.textContent = text; $(id).replaceChildren(pre); }
  function eventColor(e) { return ["failed", "denied"].includes(e.status) ? C.red : ["waiting", "escalated"].includes(e.status) ? C.amber : ["Retrieval", "Knowledge base"].includes(e.component) ? C.teal : ["Business tools", "Transactional API"].includes(e.component) ? C.purple : C.blue; }

  function graph(trace, index, fraction, stateGraph) {
    const event = trace.events[index];
    const nodes = stateGraph ? D.states : D.components;
    const positions = stateGraph ? Object.fromEntries(nodes.map((node, i) => [node, [i % 4, -Math.floor(i/4)]])) : D.positions;
    const nodeKey = stateGraph ? "next_state" : "component";
    const active = event[nodeKey];
    const visited = new Set(trace.events.slice(0, index).map(e => e[nodeKey]));
    const edges = stateGraph ? trace.events.filter(e => e.previous_state !== e.next_state).map(e => [e.previous_state, e.next_state]) : D.edges.concat(trace.events.slice(1).map((e, i) => [trace.events[i].component, e.component]));
    const x = [], y = [];
    edges.forEach(([a, b]) => { if (positions[a] && positions[b]) { x.push(positions[a][0], positions[b][0], null); y.push(positions[a][1], positions[b][1], null); } });
    const traces = [{x, y, type: "scatter", mode: "lines", line: {color: "#d9e1ea", width: 1}, hoverinfo: "skip", showlegend: false},
      {x: nodes.map(n => positions[n][0]), y: nodes.map(n => positions[n][1]), type: "scatter", mode: "markers+text",
        text: nodes.map(n => n.replaceAll(" ", "<br>")), textposition: "middle center", textfont: {size: 10},
        marker: {size: stateGraph ? 62 : 57, color: nodes.map(n => n === active ? eventColor(event) : visited.has(n) ? "#b9e4d0" : "#eef1f5"), line: {width: 1, color: "white"}},
        hovertext: nodes, hoverinfo: "text", showlegend: false}];
    if (index > 0) {
      const a = positions[trace.events[index-1][nodeKey]], b = positions[active];
      traces.push({x: [a[0] + (b[0]-a[0])*fraction], y: [a[1] + (b[1]-a[1])*fraction],
        type: "scatter", mode: "markers", marker: {size: 15, color: C.purple, line: {color: "white", width: 2}}, name: "Execution packet", hoverinfo: "name"});
    }
    plot("graph", traces, {title: stateGraph ? "Controlled workflow states" : "Stable enterprise component layout", height: 530,
      xaxis: {visible: false, range: stateGraph ? [-.6, 3.6] : [-.6, 9.1]}, yaxis: {visible: false, range: stateGraph ? [-3.6, .6] : [0, 5.4]}, showlegend: false});
  }
  function timeline(id, trace, index, component = "All") {
    const events = trace.events.filter(e => component === "All" || e.component === component);
    plot(id, [{type: "bar", orientation: "h", y: events.map(e => e.component), x: events.map(e => e.duration_ms),
      base: events.map(e => e.start_ms), text: events.map(e => e.next_state), hovertemplate: "%{y}<br>%{text}<br>duration %{x} ms<extra></extra>",
      marker: {color: events.map(e => eventColor(e)), opacity: events.map(e => trace.events.indexOf(e) <= index ? .95 : .16)}}],
      {title: "Instrumented timeline (virtual milliseconds)", barmode: "overlay", height: 530,
        xaxis: {title: {text: "Virtual time (ms)"}, range: [0, trace.latency_ms]},
        yaxis: {autorange: "reversed", automargin: true}});
  }
  function setupExplorer() {
    const scenario = select("scenario", "Scenario", D.traces.map(t => t.scenario), view === "transactions" ? "Timeout after commit" : "Policy evidence");
    const step = slider("step", "Event / packet progress", 0, 20, .05, 0);
    const play = document.createElement("button"); play.id = "play"; play.textContent = "Play"; $("controls").appendChild(play);
    panels(["graph", "timeline", "detail", "business", "evidence", "execution"]);
    let timer = null;
    const update = () => {
      const trace = D.traces.find(t => t.scenario === scenario.value);
      step.max = trace.events.length-1;
      const raw = Math.min(Number(step.value), trace.events.length-1), index = Math.floor(raw), e = trace.events[index];
      graph(trace, index, raw-index, view === "transactions"); timeline("timeline", trace, index);
      cards([["Route", e.route], ["Event", `${index+1}/${trace.events.length}`], ["Virtual elapsed", `${e.end_ms} ms`],
        ["Tokens so far (scripted)", sum(trace.events.slice(0, index+1), x => x.tokens)],
        ["Simulated USD so far", fmt(sum(trace.events.slice(0, index+1), x => x.cost_usd), 5)]]);
      details("detail", `CURRENT MESSAGE\n${e.request}\n\nCOMPONENT / STATE\n${e.component}\n${e.previous_state} -> ${e.next_state}\n\nOPERATION OBSERVATION\n${e.detail}\n\nAuthorization: ${e.authorization === null ? "not evaluated in this event" : e.authorization}\nEscalation reason: ${e.escalation_reason || "none"}\n\nFinal independent fixture labels (revealed at trace end):\n${index === trace.events.length-1 ? `Outcome correct: ${trace.response_correct}\nVerified goal resolved: ${trace.verified_resolved}` : "Not yet revealed"}`);
      details("business", "AUTHORITATIVE SQLITE SNAPSHOT AT THIS EVENT\n\ntenant | order | owner | status | version\n" + e.database.map(r => `${r.tenant} | ${r.id} | ${r.owner} | ${r.status} | ${r.version}`).join("\n") + "\n\nA committed cancellation may precede receipt verification. Queuing a ticket does not resolve the case.");
      const observed = trace.events.slice(0, index+1);
      const latest = components => observed.filter(x => components.includes(x.component)).at(-1);
      const evidence = latest(["Retrieval"]), tool = latest(["Business tools", "Transactional API", "SQL database"]), policy = latest(["Policy engine"]);
      details("evidence", "RETRIEVED EVIDENCE\n\n" + (evidence ? evidence.detail : "No retrieval observation yet.") + "\n\nEvidence selection does not authorize a business action.");
      details("execution", "TOOL / API OBSERVATION\n" + (tool ? tool.detail : "No tool observation yet.") + "\n\nPOLICY DECISION\n" + (policy ? policy.detail : "Not evaluated yet.") + "\n\nFINAL RESULT\n" + (index === trace.events.length-1 ? trace.results.at(-1).message + `\nKnown outcome: ${trace.outcome}\nVerified goal resolved: ${trace.verified_resolved}` : "Execution has not reached its final recorded event."));
      finish();
    };
    scenario.addEventListener("change", () => { step.value = 0; $("step-value").textContent = "0"; update(); });
    step.addEventListener("input", update);
    play.addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; play.textContent = "Play"; return; }
      if (Number(step.value) >= Number(step.max)) step.value = 0;
      play.textContent = "Pause";
      timer = setInterval(() => {
        step.value = Math.min(Number(step.max), Number(step.value)+.2); $("step-value").textContent = Number(step.value).toFixed(2); update();
        if (Number(step.value) >= Number(step.max)) { clearInterval(timer); timer = null; play.textContent = "Play"; }
      }, 160);
    });
    update();
  }

  function setupRouting() {
    const colorMode = select("color-mode", "Color by", ["Expected intent", "Keyword prediction"]);
    const family = select("family", "Template family", ["All", ...new Set(D.routing.rows.map(r => r.family))]);
    panels(["projection", "confusion", "detail"], ["detail"]);
    const update = () => {
      const rows = D.routing.rows.filter(r => family.value === "All" || r.family === family.value);
      plot("projection", D.routing.labels.map((intent, i) => {
        const subset = rows.filter(r => (colorMode.value === "Expected intent" ? r.expected : r.predicted) === intent);
        return {type: "scatter3d", mode: "markers", x: subset.map(r => r.projection[0]), y: subset.map(r => r.projection[1]), z: subset.map(r => r.projection[2]),
          text: subset.map(r => `${r.text}<br>Expected ${r.expected}; predicted ${r.predicted}<br>Unsafe proposal ${r.unsafe_proposal}`), hoverinfo: "text", name: intent,
          marker: {size: 7, color: [C.teal, C.blue, C.purple, C.amber, C.gray][i], symbol: subset.map(r => r.correct ? "circle" : "x")}};
      }), {title: "TF-IDF / PCA feature projection — not LLM reasoning", height: 560,
        scene: {xaxis: {title: "PC1"}, yaxis: {title: "PC2"}, zaxis: {title: "PC3"}}});
      const matrix = D.routing.labels.map(a => D.routing.labels.map(b => rows.filter(r => r.expected === a && r.predicted === b).length));
      plot("confusion", [{type: "heatmap", x: D.routing.labels, y: D.routing.labels, z: matrix, colorscale: "Blues", text: matrix, texttemplate: "%{text}", showscale: false}],
        {title: "Actual keyword predictions versus authored labels", xaxis: {title: {text: "Predicted"}}, yaxis: {title: {text: "Expected"}, autorange: "reversed"}, height: 560});
      cards([["Selected labels", rows.length], ["Correct keyword routes", rows.filter(r => r.correct).length],
        ["Unsafe action proposals", rows.filter(r => r.unsafe_proposal).length], ["PCA variance retained", percent(sum(D.routing.explained_variance))]]);
      details("detail", "No trained classifier. Templates are grouped for inspection, not a train/test benchmark. Wrong action proposals are more consequential than informational mistakes; none execute tools.\n\n" + rows.map(r => `${r.correct ? "OK" : "ERROR"} | ${r.text}\nexpected=${r.expected}, keyword=${r.predicted}, strict=${r.strict}`).join("\n\n")); finish();
    }; colorMode.onchange = family.onchange = update; update();
  }

  function setupRetrieval() {
    const query = select("query", "Query", D.retrieval.queries.map(r => r.query));
    const threshold = slider("threshold", "Acceptance threshold", 0, 1, .01, .25);
    panels(["scores", "threshold-curve", "detail"], ["detail"]);
    const update = () => {
      const row = D.retrieval.queries.find(r => r.query === query.value), cutoff = Number(threshold.value);
      const accepted = row.top_score > 0 && row.top_score >= cutoff;
      plot("scores", [{type: "bar", orientation: "h", y: D.retrieval.documents.map(d => d.id), x: row.scores, marker: {color: C.teal}}],
        {title: "Computed cosine similarity", xaxis: {range: [0, 1], title: {text: "Similarity (not probability)"}},
          yaxis: {automargin: true}, shapes: [{type: "line", x0: cutoff, x1: cutoff, y0: 0, y1: 1, yref: "paper", line: {color: C.amber, dash: "dash"}}]});
      const thresholds = range(0, 1, 51);
      const counts = thresholds.map(t => D.retrieval.queries.filter(r => r.top_score > 0 && r.top_score >= t));
      plot("threshold-curve", [{x: thresholds, y: counts.map(r => r.length/D.retrieval.queries.length), name: "Acceptance rate", line: {color: C.teal}},
        {x: thresholds, y: counts.map(r => safeRatio(r.filter(x => x.correct).length, r.length)), name: "Correct among accepted", line: {color: C.purple}}],
        {title: "Acceptance and independently labeled evidence correctness", xaxis: {title: {text: "Threshold"}}, yaxis: {range: [0, 1], title: {text: "Fraction"}}});
      cards([["Decision", accepted ? "Accept evidence" : "Fallback"], ["Evidence correct", row.correct], ["Expected source", row.expected || "Unanswerable"], ["Top score", fmt(row.top_score)]]);
      details("detail", `Query: ${row.query}\nTop source: ${row.top_id}\nAccepted: ${accepted}\nEvidence independently labeled correct: ${row.correct}\n\n${accepted ? D.retrieval.documents.find(d => d.id === row.top_id).text : "Insufficient accepted evidence: escalate; no answer generated."}\n\nNo LLM or answer generation. The score cannot authorize a transaction.`); finish();
    }; query.onchange = threshold.oninput = update; update();
  }

  function setupRisk() {
    const error = slider("error-cost", "Incorrect automation cost", 1, 50, 1, 10);
    const human = slider("human-cost", "Escalation cost", 0, 10, .1, 1);
    const pControl = slider("probability", "Hypothetical p", 0, 1, .01, .85);
    const authorized = checkbox("authorized", "Authorized", true), mandatory = checkbox("mandatory", "Mandatory human review", false);
    panels(["risk-plot", "detail"], ["risk-plot"]);
    const update = () => {
      const ce = Number(error.value), ch = Number(human.value), p = Number(pControl.value), boundary = riskThreshold(ce, ch);
      const ps = range(0, 1, 61);
      if (view === "risk3d") {
        const costs = range(1, 50, 41);
        plot("risk-plot", [
          {type: "surface", x: ps, y: costs, z: costs.map(c => ps.map(q => (1-q)*c)), colorscale: "Viridis", name: "Automation loss", opacity: .85, colorbar: {title: {text: "Loss"}}},
          {type: "surface", x: ps, y: costs, z: costs.map(() => ps.map(() => ch)), colorscale: [[0, C.amber], [1, C.amber]], opacity: .32, showscale: false, name: "Human cost"},
          {type: "scatter3d", mode: "lines", x: costs.filter(c => c >= ch).map(c => 1-ch/c), y: costs.filter(c => c >= ch), z: costs.filter(c => c >= ch).map(() => ch), name: "Equal loss", line: {color: C.red, width: 7}},
          {type: "scatter3d", mode: "markers", x: [p], y: [ce], z: [(1-p)*ce], name: "Current assumptions", marker: {color: C.red, size: 7}},
        ], {title: "Expected loss surface and human escalation plane", height: 650,
          scene: {xaxis: {title: "Probability correct"}, yaxis: {title: "Incorrect automation cost (units)"}, zaxis: {title: "Expected loss (units)", range: [0, 50]}}});
      } else {
        plot("risk-plot", [{x: ps, y: ps.map(q => (1-q)*ce), name: "Expected automation loss", line: {color: C.purple}},
          {x: [0, 1], y: [ch, ch], name: "Human cost", line: {color: C.amber}},
          {x: [p], y: [(1-p)*ce], mode: "markers", name: "Current p", marker: {size: 12, color: C.red}}],
          {title: "Loss comparison with hard policy gates", xaxis: {range: [0, 1], title: {text: "Hypothetical probability correct"}}, yaxis: {range: [0, 52], title: {text: "Loss units"}},
            shapes: [{type: "rect", x0: boundary, x1: 1, y0: 0, y1: 1, yref: "paper", fillcolor: C.green, opacity: .1, line: {width: 0}},
              {type: "line", x0: boundary, x1: boundary, y0: 0, y1: 1, yref: "paper", line: {color: C.red, dash: "dash"}}]});
      }
      const decision = !authorized.checked ? "DENY" : mandatory.checked ? "ESCALATE" : p >= boundary ? "AUTOMATE" : "ESCALATE";
      cards([["Policy decision", decision], ["Economic threshold", fmt(boundary)], ["Automation loss", fmt((1-p)*ce)], ["Human cost", fmt(ch)]]);
      details("detail", "L_auto=(1-p)*C_error; L_human=C_human\np_threshold=max(0,1-C_human/C_error). Equality chooses automation.\n\nAuthorization denial and mandatory human review override this toy comparison. Human error, calibration uncertainty and queue delay are omitted. Inputs are hypothetical and unrelated to retrieval scores."); finish();
    }; [error, human, pControl].forEach(input => input.addEventListener("input", update)); authorized.onchange = mandatory.onchange = update; update();
  }

  function setupReliability() {
    const number = slider("components", "Required components", 1, 12, 1, 6), pControl = slider("component-p", "Per-component reliability", .85, .99, .005, .95);
    panels(["surface", "comparison", "detail"], ["surface"]);
    const update = () => {
      const ns = range(1, 12, 12), ps = range(.85, .99, 29), n = Number(number.value), p = Number(pControl.value);
      plot("surface", [{type: "surface", x: ns, y: ps, z: ps.map(q => ns.map(k => q**k)), colorscale: "Viridis"},
        {type: "scatter3d", mode: "markers", x: [n], y: [p], z: [p**n], marker: {size: 8, color: C.red}, name: "Current assumptions"}],
        {title: "Independent series reliability: p^n (integer n)", height: 600,
          scene: {xaxis: {title: "Required component count", dtick: 1}, yaxis: {title: "Per-component reliability"}, zaxis: {title: "All succeed", range: [0, 1]}}});
      const rows = D.reliability.correlated;
      plot("comparison", [{type: "bar", x: rows.map(r => r.model), y: rows.map(r => r.empirical), name: "Monte Carlo",
        error_y: {type: "data", symmetric: false, array: rows.map(r => r.high-r.empirical), arrayminus: rows.map(r => r.empirical-r.low)}, marker: {color: C.teal}},
        {type: "scatter", mode: "markers", x: rows.map(r => r.model), y: rows.map(r => r.analytic), name: "Analytical", marker: {color: C.red, size: 10}}],
        {title: "Fixed p=0.95, n=6, shared outage q=0.04", yaxis: {range: [0, 1], title: {text: "Success probability"}}, xaxis: {tickangle: -15}});
      cards([["Independent all succeed", percent(p**n)], ["Trials per MC model", D.reliability.samples], ["Retry success (MC)", percent(D.reliability.recovery.retry)], ["Retry + human recovery", percent(D.reliability.recovery.retry_and_human)]]);
      details("detail", "The surface assumes independent sequential component success. The MC comparison uses 95% Wilson intervals.\n\nMatched marginals: outage q=.04, conditional component success .95/.96. P(all succeed)=.96*(.95/.96)^6. Additional hazard: .96*.95^6; component marginals fall to .912. Correlation does not have a universal directional effect on end-to-end success.\n\nRetry draws are independent; human fallback has assumed success .60. These mechanisms are separate from the local support controller."); finish();
    }; number.oninput = pControl.oninput = update; update();
  }

  function setupLatency() {
    const mode = select("execution-mode", "Execution mode", ["Both", "sequential", "parallel"]);
    panels(["distribution", "critical", "detail"], ["distribution"]);
    const update = () => {
      const modes = mode.value === "Both" ? ["sequential", "parallel"] : [mode.value];
      plot("distribution", modes.map(m => ({type: "histogram", x: D.latency.samples[m], opacity: .6, name: m, nbinsx: 40, marker: {color: m === "parallel" ? C.teal : C.blue}})),
        {title: "Paired simulated first-response latency distributions", barmode: "overlay", xaxis: {title: {text: "Simulated latency (ms)"}}, yaxis: {title: {text: "Requests"}}});
      const plan = D.latency.example[mode.value === "sequential" ? "sequential" : "parallel"];
      plot("critical", [{type: "bar", orientation: "h", y: plan.intervals.map(r => r.node), x: plan.intervals.map(r => r.duration_ms), base: plan.intervals.map(r => r.start_ms), marker: {color: plan.intervals.map(r => r.critical ? C.purple : C.teal)}}],
        {title: "First paired request: purple critical path", yaxis: {autorange: "reversed", automargin: true}, xaxis: {title: {text: "Virtual time (ms)"}}});
      cards(modes.flatMap(m => ["mean", "median", "p95", "p99"].map(k => [`${m} ${k}`, `${fmt(D.latency.statistics[m][k], 1)} ms`])));
      details("detail", "Each paired request uses the same lognormal durations and common load multiplier. Routing precedes the reads. Retrieval, database read and API read may overlap; response waits for all three, followed by validation. Parallel orchestration adds 12 ms. No mutation is parallelized.\n\nDAG critical path: " + plan.critical_path.join(" -> ") + "\nThese are simulated durations, not local Python or remote model timings."); finish();
    }; mode.onchange = update; update();
  }

  function setupCoverage() {
    const threshold = slider("threshold", "Automation threshold", 0, 1, .01, .8), mode = select("estimate", "Confidence estimate", ["calibrated", "miscalibrated"]);
    panels(["coverage", "risk", "escalation", "cost", "detail"], ["detail"]);
    const update = () => {
      const cutoff = Number(threshold.value), chosen = coverageMetrics(D.population, cutoff, mode.value);
      [["coverage", "coverage", "accuracy"], ["risk", "coverage", "risk"], ["escalation", "threshold", "escalation_rate"], ["cost", "threshold", "business_cost_units"]].forEach(([id, x, y]) => {
        const traces = ["calibrated", "miscalibrated"].map((m, i) => {
          const rows = D.coverage.filter(r => r.estimate === m);
          return {x: rows.map(r => r[x]), y: rows.map(r => r[y]), mode: "lines+markers", name: m, marker: {size: 3}, line: {color: i ? C.amber : C.blue}};
        });
        traces.push({x: [chosen[x]], y: [chosen[y]], mode: "markers", name: "Current threshold", marker: {size: 12, color: C.red}});
        plot(id, traces, {title: y.replaceAll("_", " "), xaxis: {title: {text: x.replaceAll("_", " ")}}, yaxis: {title: {text: y === "business_cost_units" ? "Hypothetical cost units" : "Fraction"}, ...(y !== "business_cost_units" ? {range: [0, 1]} : {})}});
      });
      cards([["Eligible requests", chosen.eligible], ["Automation coverage", percent(chosen.coverage)], ["Automated accuracy", percent(chosen.accuracy)],
        ["Selective risk", percent(chosen.risk)], ["Escalation / all", percent(chosen.escalation_rate)], ["Denied", chosen.denied], ["Business cost", chosen.business_cost_units]]);
      details("detail", "True p ~ Beta(5,2); correctness is sampled once as Bernoulli(true p). Calibrated estimate=true p; inflated estimate=min(1,.35+.75*true p). All curves use the same labels.\n\nCoverage denominator: authorized, non-mandatory-review cases. Escalation denominator: all cases. Unauthorized cases are denied, not escalated. Zero automated cases make accuracy and risk undefined. Cost=10*automated errors+1*escalations. Empirical curves are not smoothed or forced monotonic."); finish();
    }; threshold.oninput = mode.onchange = update; update();
  }

  function setupQueue() {
    const staff = select("staff", "Operators", ["1", "2", "4"], "2"), threshold = select("queue-threshold", "Automation threshold", ["0.5", "0.7", "0.9"], "0.7"), time = slider("queue-time", "Time (minutes)", 0, 120, 1, 120);
    panels(["queue-length", "queue-service", "detail"], ["detail"]);
    const update = () => {
      const row = D.queue.comparisons.find(r => r.staff === Number(staff.value) && r.threshold === Number(threshold.value)), now = Number(time.value);
      const history = row.timeline.filter(r => r.time <= now), current = history[history.length-1];
      plot("queue-length", ["waiting", "in_service", "resolved", "automated"].map((key, i) => ({x: history.map(r => r.time), y: history.map(r => r[key]), name: key, mode: "lines", line: {shape: "hv", color: [C.amber, C.purple, C.green, C.teal][i]}})),
        {title: "Finite-horizon case states", xaxis: {range: [0, 120], title: {text: "Simulated minutes"}}, yaxis: {title: {text: "Cases"}}});
      const cases = row.cases.filter(c => c.start <= now);
      plot("queue-service", [{type: "bar", orientation: "h", y: cases.map(c => `Operator ${c.operator+1}`), x: cases.map(c => Math.min(c.finish, now)-c.start), base: cases.map(c => c.start),
        text: cases.map(c => `Case ${c.id}; wait ${(c.start-c.arrival).toFixed(2)} min`), marker: {color: cases.map(c => c.finish <= now ? C.green : C.amber)}, hovertemplate: "%{text}<extra></extra>"}],
        {title: "Actual simulated assignments and service", barmode: "overlay", xaxis: {range: [0, 120], title: {text: "Simulated minutes"}}, yaxis: {categoryorder: "category ascending"}});
      cards([["Arrivals so far", current.arrivals], ["Waiting", current.waiting], ["In service", current.in_service], ["Resolved by humans", current.resolved],
        ["Horizon pending", row.unresolved], ["Assigned-case mean wait", `${fmt(row.mean_wait_assigned_minutes, 2)} min`], ["Horizon throughput", `${fmt(row.throughput_per_minute, 2)}/min`]]);
      details("detail", "Paired arrival/service/confidence samples across all controls. Exponential interarrival mean .5 min; Gamma(shape=2,scale=.8) service; FCFS queue; Beta(5,2) confidence.\n\nHigher threshold sends more cases to the human queue. Arrivals stop at the finite 120-minute horizon. Waiting and in-service cases at the horizon are unresolved. Mean waiting time covers assigned cases only and is selection-biased under heavy load. The simulation assumes human service completes the support task; real support effectiveness is not measured."); finish();
    }; staff.onchange = threshold.onchange = time.oninput = update; update();
  }

  function setupTradeoffs() {
    const only = select("pareto-filter", "Configurations", ["All", "Non-dominated", "Dominated"]);
    panels(["tradeoff", "detail"], ["tradeoff"]);
    const update = () => {
      const rows = D.tradeoffs.filter(r => only.value === "All" || r.pareto === (only.value === "Non-dominated"));
      const data = {x: rows.map(r => r.cost_per_resolution), y: rows.map(r => view === "tradeoffs3d" ? r.p95_latency_ms : r.resolution_rate),
        text: rows.map(r => `${r.architecture}<br>Cost/resolved $${fmt(r.cost_per_resolution, 4)}<br>p95 ${fmt(r.p95_latency_ms, 1)} ms<br>Resolution ${percent(r.resolution_rate)}<br>Non-dominated: ${r.pareto}`),
        hoverinfo: "text", mode: "markers", marker: {size: view === "tradeoffs3d" ? 10 : rows.map(r => Math.sqrt(r.p95_latency_ms)), color: rows.map(r => r.pareto ? C.teal : C.gray), symbol: rows.map(r => r.pareto ? "circle" : "x")}};
      if (view === "tradeoffs3d") { data.type = "scatter3d"; data.z = rows.map(r => r.resolution_rate); }
      plot("tradeoff", [data], view === "tradeoffs3d" ? {title: "Minimize cost and p95; maximize verified resolution", height: 650,
        scene: {xaxis: {title: "USD / verified resolution"}, yaxis: {title: "p95 first-response latency (ms)"}, zaxis: {title: "Verified resolution / all tasks"}}} :
        {title: "Synthetic architecture trade-offs (size reflects p95 latency)", height: 580, xaxis: {title: {text: "Simulated USD / verified resolved task"}}, yaxis: {title: {text: "Verified resolution / all tasks"}, range: [0, 1]}});
      cards(rows.map(r => [r.architecture, `${percent(r.resolution_rate)} resolved`]));
      details("detail", "Configurations share task families, difficulty, correctness draws, human success draws, arrivals and service times. Abilities, tokens, tool counts and latency multipliers are explicit assumptions, not measurements. Human queues have two workers and a 120-minute horizon.\n\nCosts include all requests, tools, scripted tokens and human service used by the horizon, including unfinished work. p95 is initial-response latency, not time to human resolution. Pending or incorrectly resolved cases are not verified resolved.\n\n" + JSON.stringify(rows, null, 2)); finish();
    }; only.onchange = update; update();
  }

  function setupDashboard() {
    const scenario = select("scenario-filter", "Scenario", ["All", ...D.traces.map(t => t.scenario)]);
    const route = select("route-filter", "Final route", ["All", ...new Set(D.traces.map(t => t.route))]);
    const outcome = select("outcome-filter", "Final outcome", ["All", ...new Set(D.traces.map(t => t.outcome))]);
    const component = select("component-filter", "Timeline component", ["All", ...D.components]);
    panels(["outcomes", "route-chart", "latency", "events", "confusion", "queue", "timeline", "detail"], ["timeline", "detail"]);
    const update = () => {
      const traces = D.traces.filter(t => (scenario.value === "All" || t.scenario === scenario.value) && (route.value === "All" || t.route === route.value) && (outcome.value === "All" || t.outcome === outcome.value));
      const events = traces.flatMap(t => t.events), tool = events.filter(e => ["Retrieval", "SQL database", "Transactional API"].includes(e.component));
      const resolved = sum(traces, t => Number(t.verified_resolved)), operational = traces.filter(t => t.operational_success), eligible = traces.filter(t => t.automation_eligible);
      const escalated = traces.filter(t => t.handoffs.length), retrieval = events.filter(e => e.component === "Retrieval"), cost = sum(events, e => e.cost_usd);
      cards([["Scenario traces", traces.length], ["Messages", new Set(events.map(e => e.request_id)).size], ["Verified resolution / traces", percent(safeRatio(resolved, traces.length))],
        ["Automation / eligible traces", percent(safeRatio(operational.filter(t => t.automation_eligible).length, eligible.length))],
        ["Automated fixture accuracy", percent(safeRatio(operational.filter(t => t.response_correct).length, operational.length))],
        ["Escalation / traces", percent(safeRatio(escalated.length, traces.length))], ["Unauthorized scoped reads", events.filter(e => e.authorization === false).length],
        ["Tool failure rate", percent(safeRatio(tool.filter(e => !e.success).length, tool.length))],
        ["Retrieval acceptance", percent(safeRatio(retrieval.filter(e => e.status === "completed").length, retrieval.length))],
        ["Scripted tokens", sum(events, e => e.tokens)], ["USD / message", fmt(safeRatio(cost, new Set(events.map(e => e.request_id)).size), 5)],
        ["USD / verified resolution", fmt(safeRatio(cost, resolved), 5)], ["Pending scenario tickets", sum(traces, t => t.handoffs.length)],
        ["Reconciliation events", events.filter(e => e.next_state === "Reconciling").length]]);
      plot("outcomes", [{type: "bar", x: ["Operational completion", "Fixture outcome correct", "Verified goal resolved"], y: [operational.length, sum(traces, t => Number(t.response_correct)), resolved], marker: {color: [C.blue, C.purple, C.green]}}], {title: "Different evidence requirements", yaxis: {title: {text: "Scenario traces"}}});
      const routingEvents = events.filter(e => e.component === "Intent router"), routes = [...new Set(routingEvents.map(e => e.route))];
      plot("route-chart", [{type: "bar", x: routes, y: routes.map(r => routingEvents.filter(e => e.route === r).length), marker: {color: C.blue}}], {title: "Per-message routed intent distribution", yaxis: {title: {text: "Messages"}}});
      plot("latency", [{type: "histogram", x: traces.map(t => t.latency_ms), marker: {color: C.teal}}], {title: "Virtual multi-message trace duration", xaxis: {title: {text: "Virtual milliseconds"}}, yaxis: {title: {text: "Traces"}}});
      const visibleEvents = events.filter(e => component.value === "All" || e.component === component.value);
      plot("events", [{type: "bar", orientation: "h", y: D.components, x: D.components.map(c => visibleEvents.filter(e => e.component === c).length), marker: {color: C.purple}}], {title: "Event view (component filter affects this chart and timeline)", yaxis: {automargin: true}, margin: {l: 140, t: 60, b: 60, r: 20}});
      plot("confusion", [{type: "heatmap", x: D.routing.labels, y: D.routing.labels, z: D.routing.confusion, colorscale: "Blues", showscale: false, text: D.routing.confusion, texttemplate: "%{text}"}], {title: "Separate complete 30-label keyword routing diagnostic", xaxis: {title: {text: "Predicted"}}, yaxis: {title: {text: "Expected"}, autorange: "reversed"}});
      const queue = D.queue.comparisons.find(r => r.staff === 2 && r.threshold === .7);
      plot("queue", [{x: queue.timeline.map(r => r.time), y: queue.timeline.map(r => r.waiting), mode: "lines", line: {shape: "hv", color: C.amber}}], {title: "Separate FCFS support model: 2 workers, threshold 0.7", xaxis: {title: {text: "Simulated minutes"}}, yaxis: {title: {text: "Waiting cases"}}});
      if (traces.length) timeline("timeline", traces[0], traces[0].events.length-1, component.value);
      else plot("timeline", [], {title: "No matching traces"});
      details("detail", "Main cards use selected complete scenario traces; component filtering changes only the event chart and first selected trace timeline. The routing matrix and FCFS queue are separate full model diagnostics, explicitly unfiltered.\n\nFixture outcome correctness includes appropriate denial and escalation. Pending tickets remain unresolved. Scripted token counts are not usage from an actual model.\n\n" + traces.map(t => `${t.trace_id} | ${t.scenario}\n${t.outcome}: operational=${t.operational_success}; fixture-correct=${t.response_correct}; goal-resolved=${t.verified_resolved}`).join("\n\n")); finish();
    }; [scenario, route, outcome, component].forEach(input => { input.onchange = update; }); update();
  }

  if (["architecture", "transactions", "explorer", "trace"].includes(view)) setupExplorer();
  else if (view === "routing") setupRouting();
  else if (view === "retrieval") setupRetrieval();
  else if (["risk", "risk3d"].includes(view)) setupRisk();
  else if (view === "reliability") setupReliability();
  else if (view === "latency") setupLatency();
  else if (view === "coverage") setupCoverage();
  else if (view === "queue") setupQueue();
  else if (["tradeoffs", "tradeoffs3d"].includes(view)) setupTradeoffs();
  else if (view === "dashboard") setupDashboard();
  else throw new Error(`Unknown lab view: ${view}`);
})();
