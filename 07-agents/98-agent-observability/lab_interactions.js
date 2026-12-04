/* Offline educational controls. Inputs change the displayed data, never a backend. */
(() => {
  "use strict";
  const sum = values => values.reduce((a, b) => a + b, 0);
  const cumulative = values => { let total = 0; return values.map(v => total += v); };
  const quantile = (values, p) => values.length ? [...values].sort((a, b) => a - b)[Math.ceil(p * values.length) - 1] : null;
  const elapsed = (end, progress) => progress >= 100 ? end : end * progress / 100;
  function contextCalls(strategy, m, initial, growth, capacity, frequency, compression) {
    let context = initial;
    const calls = [];
    for (let j = 0; j < m; j++) {
      if (strategy === "summary" && j > 0 && j % frequency === 0) {
        const compressed = Math.floor(context * compression);
        calls.push({iteration: j + 1, role: "summary", input_tokens: context, output_tokens: compressed});
        context = compressed;
      }
      let inputs = context;
      if (strategy === "window") inputs = Math.min(capacity, context);
      if (strategy === "selective") inputs = Math.min(capacity, initial + Math.min(j * growth, 2 * growth));
      calls.push({iteration: j + 1, role: "model", input_tokens: inputs, output_tokens: 200});
      context += growth;
    }
    return calls;
  }
  function pareto(points) {
    return points.map(p => !points.some(q => q[0] <= p[0] && q[1] <= p[1] && q[2] >= p[2] &&
      (q[0] < p[0] || q[1] < p[1] || q[2] > p[2])));
  }
  const weighted = (labels, probabilities) => labels.length ?
    sum(labels.map((v, i) => Number(v) / probabilities[i])) / sum(probabilities.map(p => 1 / p)) : null;
  function metrics(rows) {
    const n = rows.length;
    const cost = sum(rows.map(r => r.cost_usd));
    const success = sum(rows.map(r => Number(r.task_success)));
    return {n, success, operational: sum(rows.map(r => Number(r.operational_success))),
      semantic: sum(rows.map(r => Number(r.semantic_success))), cost,
      cost_per_attempt: n ? cost / n : null, cost_per_success: success ? cost / success : null,
      p50: quantile(rows.map(r => r.latency_ms), .5), p95: quantile(rows.map(r => r.latency_ms), .95),
      p99: quantile(rows.map(r => r.latency_ms), .99),
      mean: n ? sum(rows.map(r => r.latency_ms)) / n : null,
      input: sum(rows.map(r => r.input_tokens)), output: sum(rows.map(r => r.output_tokens))};
  }
  const math = {contextCalls, pareto, weighted, metrics, quantile, elapsed};
  globalThis.LabMath = math;
  if (typeof document === "undefined") { module.exports = math; return; }
  const {mode, data, colors} = window.LAB;
  const byId = id => document.getElementById(id);
  const controls = byId("controls");
  const palette = ["#2874c7", "#008c95", "#b07900", "#8064b3"];
  const layout = (title, extra = {}) => ({title: {text: title, font: {size: 17}},
    font: {family: "system-ui", color: "#172b46"}, margin: {l: 75, r: 35, t: 75, b: 65},
    paper_bgcolor: "white", plot_bgcolor: "white", legend: {orientation: "h"}, ...extra});
  const promises = [];
  function plot(id, traces, title, extra = {}) {
    const promise = Plotly.react(id, traces, layout(title, extra), {responsive: true, displaylogo: false});
    promises.push(promise);
    window.labReady = Promise.all(promises);
  }
  function summary(text, state) {
    byId("summary").textContent = text;
    window.labState = {mode, ...state};
  }
  const fmt = (x, digits = 3) => x === null || x === undefined ? "undefined" : Number(x).toFixed(digits);
  const percent = x => `${fmt(100 * x, 1)}%`;
  function select(id, label, values, update) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    const element = document.createElement("select"); element.id = id;
    for (const [value, text] of values) { const option = document.createElement("option"); option.value = value; option.textContent = text; element.append(option); }
    wrapper.append(element); controls.append(wrapper); element.addEventListener("change", update); return element;
  }
  function number(id, label, value, min, max, step, update) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    // Integer controls use a unit step: HTML steps are anchored at min, so
    // min=1/step=100 would incorrectly reject ordinary values such as 2000.
    const input = document.createElement("input"); Object.assign(input, {id, type: "number", value, min, max, step: step >= 1 ? 1 : step});
    input.addEventListener("input", () => { if (input.checkValidity()) update(); });
    wrapper.append(input); controls.append(wrapper); return input;
  }
  function slider(id, label, value, update) {
    const wrapper = document.createElement("label"); wrapper.textContent = label;
    const input = document.createElement("input"); Object.assign(input, {id, type: "range", value, min: 0, max: 100, step: 1});
    wrapper.append(input); controls.append(wrapper); input.addEventListener("input", update); return input;
  }
  function table(headers, rows) {
    byId("details").replaceChildren();
    const table = document.createElement("table");
    const head = document.createElement("tr");
    for (const label of headers) { const cell = document.createElement("th"); cell.textContent = label; head.append(cell); }
    table.append(head);
    for (const values of rows) {
      const tr = document.createElement("tr");
      for (const value of values) { const td = document.createElement("td"); td.textContent = String(value); tr.append(td); }
      table.append(tr);
    }
    byId("details").append(table);
  }
  function waterfall(trace, now, target = "chart") {
    const spans = trace.spans;
    const completed = spans.filter(s => !s.container && s.end_time <= now);
    const active = spans.filter(s => !s.container && s.start_time <= now && s.end_time > now);
    const cost = sum(completed.map(s => s.estimated_cost_usd));
    const inputs = sum(completed.map(s => s.input_tokens));
    const outputs = sum(completed.map(s => s.output_tokens));
    plot(target, [{type: "bar", orientation: "h", base: spans.map(s => s.start_time),
      x: spans.map(s => Math.min(s.duration_ms, Math.max(0, now - s.start_time))),
      y: spans.map(s => `${s.span_id} ${s.operation_name}`), textposition: "none",
      marker: {color: spans.map(s => s.operational_status === "ERROR" ? colors.error : colors[s.operation_type])},
      text: spans.map(s => `${s.service}<br>trace ${s.trace_id}<br>parent ${s.parent_span_id}<br>${s.operational_status} ${s.error_type || ""}<br>model ${s.model_name || "—"} • prompt ${s.prompt_version}<br>attempt ${s.attempt_number} • iteration ${s.iteration}<br>tokens ${s.input_tokens}/${s.output_tokens}<br>USD ${s.estimated_cost_usd.toFixed(6)}`),
      hovertemplate: "%{y}<br>start %{base:.2f} ms<br>visible duration %{x:.2f} ms<br>%{text}<extra></extra>"}],
    `${trace.agent_configuration.name} • ${now >= trace.spans[0].end_time ? trace.termination_reason : "running"}`,
    {height: Math.max(470, spans.length * 23), margin: {l: 220, r: 30, t: 65, b: 60},
      yaxis: {autorange: "reversed"}, xaxis: {title: {text: "Virtual elapsed time (ms)"}, range: [0, Math.max(1, trace.spans[0].end_time * 1.03)]}});
    return {active: active.length, completed: completed.length, inputs, outputs, cost,
      attempts: spans.filter(s => s.operation_type === "tool" && s.start_time <= now).length,
      errors: completed.filter(s => s.operational_status === "ERROR").length};
  }
  function hierarchy(spans, target = "chart2", dependency = false, path = []) {
    const positions = new Map(spans.map((s, i) => [s.span_id, [dependency ? s.start_time :
      ["Agent API", "LLM inference", "Retrieval service", "Database", "External tool API", "Validation service", "Simulated human"].indexOf(s.service), -i]]));
    const x = [], y = [];
    for (const span of spans) {
      for (const parent of dependency ? span.dependencies : (span.parent_span_id ? [span.parent_span_id] : [])) {
        if (!positions.has(parent)) continue;
        x.push(positions.get(parent)[0], positions.get(span.span_id)[0], null);
        y.push(positions.get(parent)[1], positions.get(span.span_id)[1], null);
      }
    }
    plot(target, [{type: "scatter", mode: "lines", x, y, line: {color: "#adb9c8", width: 1}, hoverinfo: "skip"},
      {type: "scatter", mode: "markers", x: spans.map(s => positions.get(s.span_id)[0]), y: spans.map(s => positions.get(s.span_id)[1]),
        marker: {size: 14, color: spans.map(s => path.includes(s.span_id) ? colors.error : colors[s.operation_type])},
        text: spans.map(s => `${s.operation_name}<br>${s.service}<br>span ${s.span_id}<br>parent ${s.parent_span_id}<br>trace ${s.trace_id}`),
        hovertemplate: "%{text}<extra></extra>"}], dependency ? "Dependency DAG • critical path nodes in red" : "Span hierarchy • hover for IDs and service",
      {showlegend: false, xaxis: {title: {text: dependency ? "Virtual start (ms)" : "Service lane"},
        ...(dependency ? {} : {tickvals: [0, 1, 2, 3, 4, 5, 6], ticktext: ["Agent", "LLM", "Retrieval", "DB", "Tools", "Validation", "Human"]})}, yaxis: {visible: false}});
  }
  function traceMode() {
    let task, cursor;
    const update = () => {
      const trace = data.traces[Number(task.value)];
      const now = elapsed(trace.spans[0].end_time, Number(cursor.value));
      const state = waterfall(trace, now);
      hierarchy(trace.spans);
      plot("chart3", [{type: "bar", x: ["input", "output"], y: [state.inputs, state.outputs], marker: {color: palette}}], "Usage recorded at operation completion", {yaxis: {title: {text: "Synthetic tokens"}}});
      summary(`Virtual t=${fmt(now)} ms | active ${state.active} | completed ${state.completed}\nInput/output ${state.inputs}/${state.outputs} | accumulated USD ${fmt(state.cost, 6)} | tool attempts ${state.attempts} | errors ${state.errors}\nFinal outcome: operational=${trace.operational_success}, semantic=${trace.semantic_success}, task=${trace.task_success}, human=${trace.human_assisted}`, {task: trace.task_id, now, ...state});
      table(["Span", "Operation", "Parent", "Status", "Tokens in/out", "USD"], trace.spans.map(s => [s.span_id, s.operation_name, s.parent_span_id, s.operational_status, `${s.input_tokens}/${s.output_tokens}`, fmt(s.estimated_cost_usd, 6)]));
    };
    task = select("task", "Inspect task", data.traces.map((t, i) => [i, t.agent_configuration.name]), update);
    cursor = slider("cursor", "Execution progress (%)", 100, update); update();
  }
  function graphMode() {
    let propagation, cursor;
    const update = () => {
      const spans = data[propagation.value]; const end = Math.max(...spans.map(s => s.end_time));
      const now = elapsed(end, Number(cursor.value));
      const visible = spans.filter(s => s.start_time <= now);
      hierarchy(visible, "chart");
      const fragments = new Set(spans.map(s => s.trace_id)).size;
      plot("chart2", [{type: "bar", x: ["Trace fragments", "Recorded spans"], y: [fragments, visible.length]}], "Context loss breaks correlation");
      byId("chart3").style.display = "none";
      summary(`${propagation.value === "correct" ? "Carrier propagated" : "Carrier omitted at service boundaries"} | trace fragments: ${fragments} | visible spans ${visible.length}\nHierarchy is correlation; the execution dependency graph is unchanged.`, {fragments, visible: visible.length});
      table(["Span", "Service", "Trace ID", "Parent"], visible.map(s => [s.span_id, s.service, s.trace_id, s.parent_span_id]));
    };
    propagation = select("propagation", "Context propagation", [["correct", "Correct"], ["missing", "Missing / fragmented"]], update);
    cursor = slider("cursor", "Execution progress (%)", 100, update); update();
  }
  function parallelMode() {
    let selected, cursor;
    const update = () => {
      const i = Number(selected.value), trace = data.traces[i];
      const now = elapsed(trace.spans[0].end_time, Number(cursor.value));
      const state = waterfall(trace, now);
      hierarchy(trace.spans.filter(s => !s.container), "chart2", true, data.paths[i]);
      const latency = trace.spans[0].end_time;
      const work = sum(trace.spans.filter(s => s.operation_type === "tool").map(s => s.duration_ms));
      plot("chart3", [{type: "bar", x: ["Wall time", "Tool work"], y: [latency, work], marker: {color: palette}}], "Root interval versus summed tool work", {yaxis: {title: {text: "Virtual ms"}}});
      summary(`Wall time ${latency} ms | critical path ${latency} ms | summed tool work ${work} ms\nSpeedup versus sequential ${(data.traces[0].spans[0].end_time / latency).toFixed(2)}× | active operations ${state.active}`, {variant: i, latency, work, active: state.active});
    };
    selected = select("variant", "Execution schedule", data.traces.map((t, i) => [i, t.agent_configuration.name]), update);
    cursor = slider("cursor", "Execution progress (%)", 100, update); update();
  }
  function tokensMode() {
    const inputs = {};
    const update = () => {
      const v = Object.fromEntries(Object.entries(inputs).map(([k, el]) => [k, Number(el.value)]));
      const strategies = ["full", "window", "summary", "selective"];
      const calls = strategies.map(s => contextCalls(s, v.iterations, v.initial, v.growth, v.window, v.frequency, v.compression));
      const lines = calls.map((c, i) => ({type: "scatter", mode: "lines+markers", name: strategies[i],
        x: c.map(r => r.iteration), y: c.map(r => r.input_tokens), line: {color: palette[i]}}));
      plot("chart", lines, "Input tokens per model call • summary calls included", {xaxis: {title: {text: "Iteration"}}, yaxis: {title: {text: "Synthetic tokens"}}});
      plot("chart2", calls.map((c, i) => ({type: "scatter", mode: "lines", name: strategies[i], x: c.map(r => r.iteration),
        y: cumulative(c.map(r => (r.input_tokens * v.input_price + r.output_tokens * v.output_price) / 1e6)), line: {color: palette[i]}})),
      "Cumulative hypothetical inference cost", {xaxis: {title: {text: "Iteration"}}, yaxis: {title: {text: "USD"}}});
      const xs = Array.from({length: 40}, (_, i) => i + 1), ys = Array.from({length: 21}, (_, i) => i * 100);
      plot("chart3", [{type: "surface", x: xs, y: ys, z: ys.map(a => xs.map(m => m * v.initial + a * m * (m - 1) / 2)), colorscale: "Viridis"}],
        "Full-history cumulative input tokens", {scene: {xaxis: {title: {text: "Iterations"}}, yaxis: {title: {text: "Growth tokens / iteration"}}, zaxis: {title: {text: "Cumulative input tokens"}}}});
      const totals = calls.map(c => ({input: sum(c.map(r => r.input_tokens)), output: sum(c.map(r => r.output_tokens)), calls: c.length}));
      const theoretical = v.iterations * v.initial + v.growth * v.iterations * (v.iterations - 1) / 2;
      summary(`Full-history input = ${theoretical.toLocaleString()} tokens | amplification versus fixed initial context ${fmt(theoretical / (v.iterations * v.initial), 2)}×\nSummary accounting includes its extra input and output calls. Compression quality is not evaluated.`, {theoretical, totals, ...v});
      table(["Strategy", "All model calls", "Input tokens", "Output tokens", "Hypothetical USD"], totals.map((t, i) => [strategies[i], t.calls, t.input, t.output, fmt((t.input * v.input_price + t.output * v.output_price) / 1e6, 6)]));
    };
    for (const [key, label, value, min, max, step] of [
      ["initial", "Initial tokens", 2000, 1, 20000, 100], ["growth", "Tokens added / iteration", 1000, 0, 10000, 100],
      ["iterations", "Iterations", 20, 1, 60, 1], ["window", "Window capacity", 6000, 1, 40000, 100],
      ["frequency", "Summarization every N iterations", 3, 1, 30, 1], ["compression", "Summary retained fraction", .3, 0, 1, .05],
      ["input_price", "USD / 1M input tokens", 2, 0, 100, .1], ["output_price", "USD / 1M output tokens", 8, 0, 100, .1]
    ]) inputs[key] = number(key, label, value, min, max, step, update);
    update();
  }
  function latencyMode() {
    let chosen, slo;
    const update = () => {
      const rows = data.populations[chosen.value], values = rows.map(r => r.latency_ms), m = metrics(rows);
      plot("chart", [{type: "histogram", x: values, nbinsx: 50, marker: {color: palette[0]}}], "Simulated latency histogram", {xaxis: {title: {text: "Virtual ms"}}, yaxis: {title: {text: "Tasks"}}, shapes: [m.mean, m.p95, m.p99, Number(slo.value)].map((x, i) => ({type: "line", x0: x, x1: x, y0: 0, y1: 1, yref: "paper", line: {color: [palette[0], palette[1], colors.error, "#172b46"][i], dash: "dash"}}))});
      plot("chart2", [{type: "scatter", x: [...values].sort((a, b) => a - b), y: values.map((_, i) => (i + 1) / values.length), mode: "lines", name: "ECDF"},
        {type: "box", x: values, name: "Latency", yaxis: "y2", boxpoints: false}], "Empirical CDF and boxplot", {xaxis: {title: {text: "Virtual ms"}}, yaxis: {domain: [.25, 1], title: {text: "Cumulative probability"}}, yaxis2: {domain: [0, .15]}});
      plot("chart3", ["model", "retrieval", "tool", "retry", "queue", "validation", "human"].map(kind => ({type: "box", y: rows.map(r => r[`work_ms_${kind}`]), name: kind})), "Component work • overlapping intervals are not additive wall time", {yaxis: {title: {text: "Virtual summed work (ms)"}}});
      summary(`N=${m.n} | mean ${fmt(m.mean)} ms | P50 ${fmt(m.p50)} | P95 ${fmt(m.p95)} | P99 ${fmt(m.p99)}\nHypothetical SLO ${slo.value} ms: mean ${m.mean <= Number(slo.value) ? "passes" : "fails"}, P95 ${m.p95 <= Number(slo.value) ? "passes" : "fails"}. Extreme quantiles depend on sample size.`, m);
    };
    chosen = select("configuration", "Population", Object.keys(data.populations).map(k => [k, k]), update);
    slo = number("slo", "Hypothetical latency SLO (ms)", 2200, 1, 100000, 100, update); update();
  }
  function retryMode() {
    let metric;
    const update = () => {
      const qs = Array.from({length: 41}, (_, i) => i / 40), retries = [0, 1, 2, 3, 4, 5];
      const fn = (q, r) => metric.value === "success" ? 1 - q ** (r + 1) :
        sum(Array.from({length: r + 1}, (_, k) => q ** k)) * (metric.value === "cost" ? .002 : 1);
      const units = {success: "Probability", attempts: "Attempts", cost: "Hypothetical USD"};
      plot("chart", [{type: "surface", x: qs, y: retries, z: retries.map(r => qs.map(q => fn(q, r))), colorscale: "Viridis"}], `Independent attempts: ${units[metric.value]}`,
        {scene: {xaxis: {title: {text: "Failure probability q"}}, yaxis: {title: {text: "Retries"}}, zaxis: {title: {text: units[metric.value]}}}});
      plot("chart2", [0, 1, 3].flatMap((r, i) => [{type: "scatter", mode: "lines", name: `independent r=${r}`, x: qs, y: qs.map(q => 1 - q ** (r + 1)), line: {color: palette[i]}},
        {type: "scatter", mode: "lines", name: `persistent r=${r}`, x: qs, y: qs.map(q => 1 - q), line: {color: palette[i], dash: "dot"}}]), "Retries cannot repair persistent outages", {xaxis: {title: {text: "Failure probability"}}, yaxis: {title: {text: "Task success probability"}}});
      plot("chart3", data.retry.reduce((acc, row) => { const name = `r=${row.retries}`; let trace = acc.find(t => t.name === name); if (!trace) { trace = {type: "scatter", mode: "markers", name, x: [], y: [], error_y: {type: "data", array: []}}; acc.push(trace); } trace.x.push(row.failure_probability); trace.y.push(row.observed_success); trace.error_y.array.push(2 * row.success_mc_se); return acc; }, []), "Monte Carlo success with ±2 theoretical SE", {xaxis: {title: {text: "q"}}, yaxis: {title: {text: "Observed simulated probability"}}});
      summary(`Independent trials: P(success)=1−q^(r+1); E[attempts]=Σq^k. Persistent outages share one failure state across attempts.\nMonte Carlo N=${data.retry[0].n} per cell; markers are simulated observations; surfaces are mathematical expectations.`, {metric: metric.value, n: data.retry[0].n});
      table(["q", "Retries", "Theory success", "Observed success", "Theory attempts", "Observed attempts", "Persistent success"], data.retry.map(r => [r.failure_probability, r.retries, fmt(r.expected_success), fmt(r.observed_success), fmt(r.expected_attempts), fmt(r.observed_attempts), fmt(r.persistent_success)]));
    };
    metric = select("metric", "Surface metric / units", [["success", "Success probability"], ["attempts", "Expected attempts"], ["cost", "Expected tool cost (USD)"]], update);
    if (mode === "retry_cost") metric.value = "cost"; update();
  }
  function costMode() {
    const fields = {};
    const update = () => {
      const v = Object.fromEntries(Object.entries(fields).map(([k, el]) => [k, Number(el.value)]));
      const effective = [v.a_success ? v.a_cost / v.a_success : null, v.b_success ? v.b_cost / v.b_success : null];
      plot("chart", [{type: "bar", name: "USD / attempt", x: ["Agent A", "Agent B"], y: [v.a_cost, v.b_cost]},
        {type: "bar", name: "USD / success", x: ["Agent A", "Agent B"], y: effective}], "Configurable expectations • includes unsuccessful spending", {barmode: "group", yaxis: {title: {text: "Hypothetical USD"}}});
      const rows = data.tasks, costs = cumulative(rows.map(r => r.cost_usd)), successes = cumulative(rows.map(r => Number(r.task_success)));
      plot("chart2", [{type: "scatter", name: "All spending / successes", x: rows.map((_, i) => i + 1), y: costs.map((c, i) => successes[i] ? c / successes[i] : null)},
        {type: "scatter", name: "All spending / attempts", x: rows.map((_, i) => i + 1), y: costs.map((c, i) => c / (i + 1))}], "Realized synthetic batch accounting", {xaxis: {title: {text: "Attempted tasks"}}, yaxis: {title: {text: "Hypothetical USD"}}});
      plot("chart3", [{type: "scatter", x: costs, y: successes, mode: "lines", name: "Cumulative successes"}], "Cumulative spending and successful tasks", {xaxis: {title: {text: "Hypothetical cumulative USD"}}, yaxis: {title: {text: "Simulated successes"}}});
      summary(`Expected USD / success: A ${fmt(effective[0], 5)} | B ${fmt(effective[1], 5)}. These are configurable assumptions, not measured agents.\nSimulated batch: ${rows.length} attempts, ${successes.at(-1)} successes, all spending USD ${fmt(costs.at(-1), 6)}.`, {effective, ...v});
      table(["Scenario", "Outcome", "Input tokens", "Output tokens", "Total hypothetical USD"], data.traces.map(t => [t.agent_configuration.name, t.termination_reason, sum(t.spans.map(s => s.input_tokens)), sum(t.spans.map(s => s.output_tokens)), fmt(sum(t.spans.map(s => s.estimated_cost_usd)), 6)]));
    };
    for (const [key, label, value, max, step] of [["a_cost", "A: USD / attempt", .04, 5, .005], ["a_success", "A: success probability", .6, 1, .05], ["b_cost", "B: USD / attempt", .05, 5, .005], ["b_success", "B: success probability", .95, 1, .05]]) fields[key] = number(key, label, value, 0, max, step, update);
    update();
  }
  function paretoMode() {
    let cost, latency, quality;
    const update = () => {
      const rows = data.configurations.filter(r => r.pareto_eligible);
      const constraints = {cost: Number(cost.value), latency: Number(latency.value), quality: Number(quality.value)};
      const satisfied = r => r.cost_per_success_usd <= constraints.cost && r.p95_ms <= constraints.latency && r.task_success_rate >= constraints.quality;
      const groups = [[true, true], [true, false], [false, true], [false, false]];
      const traces = groups.map(([efficient, slo], i) => {
        const selected = rows.filter(r => r.pareto === efficient && satisfied(r) === slo);
        return {type: "scatter3d", mode: "markers", name: `${efficient ? "Pareto" : "Dominated"} / ${slo ? "SLO met" : "SLO missed"}`,
          x: selected.map(r => r.cost_per_success_usd), y: selected.map(r => r.p95_ms), z: selected.map(r => r.task_success_rate),
          marker: {size: efficient ? 7 : 4, color: ["#008c95", "#b07900", "#2874c7", "#aab5c2"][i], symbol: slo ? "diamond" : "circle"},
          text: selected.map(r => `${r.name}<br>tasks ${r.tasks} • quality ${r.semantic_quality.toFixed(3)}<br>retries ${r.retries} • tool q ${r.tool_failure}<br>${r.context_strategy} • max iterations ${r.max_iterations}<br>parallel ${r.parallel} • retrieval budget ${r.retrieval_budget}<br>validator ${r.validation} • tokens ${r.mean_tokens.toFixed(1)}<br>op ${percent(r.operational_success_rate)} • semantic ${percent(r.semantic_success_rate)}<br>mean USD ${r.mean_cost_usd.toFixed(6)} • mean latency ${r.mean_latency_ms.toFixed(1)} ms<br>retry rate ${percent(r.retry_rate)} • tool errors ${percent(r.tool_error_rate || 0)}`),
          hovertemplate: "%{text}<br>USD/success %{x:.5f}<br>P95 %{y:.1f} ms<br>task success %{z:.3f}<extra></extra>"};
      });
      plot("chart", traces, "Three-objective Pareto frontier • matched synthetic task draws", {height: 660, scene: {xaxis: {title: {text: "Hypothetical USD / success"}}, yaxis: {title: {text: "Virtual P95 (ms)"}}, zaxis: {title: {text: "Simulated task success"}}}, uirevision: "keep-camera"});
      plot("chart2", [{type: "scatter", mode: "markers", x: rows.map(r => r.cost_per_success_usd), y: rows.map(r => r.task_success_rate), text: rows.map(r => r.name), marker: {color: rows.map(r => r.p95_ms), colorscale: "Viridis", showscale: true, colorbar: {title: {text: "P95 ms"}}, symbol: rows.map(r => r.pareto ? "diamond" : "circle")}}], "2D projection • hidden latency can change dominance", {xaxis: {title: {text: "Hypothetical USD / success"}}, yaxis: {title: {text: "Task success probability"}}});
      plot("chart3", [{type: "bar", x: ["Pareto", "Dominated", "SLO satisfied", "Quality threshold failed"], y: [rows.filter(r => r.pareto).length, rows.filter(r => !r.pareto).length, rows.filter(satisfied).length, rows.filter(r => r.task_success_rate < constraints.quality).length]}], "Configuration counts • categories overlap");
      summary(`${rows.length} configurations eligible | ${data.configurations.length - rows.length} with zero successes excluded from cost-per-success objectives\nPareto ${rows.filter(r => r.pareto).length} | SLO satisfied ${rows.filter(satisfied).length} | quality below threshold ${rows.filter(r => r.task_success_rate < constraints.quality).length}\nFrontier is conditional on this finite synthetic simulation. It is not evidence about commercial models.`, {eligible: rows.length, feasible: rows.filter(satisfied).length, constraints});
    };
    cost = number("cost_limit", "Maximum USD / successful task", .08, 0, 10, .01, update);
    latency = number("latency_limit", "Maximum P95 (ms)", 4000, 1, 100000, 100, update);
    quality = number("quality_limit", "Minimum task success", .7, 0, 1, .05, update); update();
  }
  function samplingMode() {
    let policy, probability;
    // A deterministic hash supplies stable demonstration draws when controls change.
    const uniform = i => { let x = (i + 1 + data.seed) | 0; x = Math.imul(x ^ (x >>> 16), 0x45d9f3b); x = Math.imul(x ^ (x >>> 16), 0x45d9f3b); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };
    const update = () => {
      const rows = data.tasks, base = Number(probability.value);
      const slow = quantile(rows.map(r => r.latency_ms), .9), costly = quantile(rows.map(r => r.cost_usd), .9);
      const selected = [], probabilities = [];
      rows.forEach((row, i) => {
        const special = policy.value === "error" ? !row.task_success : policy.value === "slow" ? row.latency_ms >= slow : policy.value === "cost" ? row.cost_usd >= costly : false;
        const pi = special ? 1 : base;
        if (uniform(i) < pi) { selected.push(row); probabilities.push(pi); }
      });
      const truth = 1 - metrics(rows).success / rows.length;
      const estimate = weighted(selected.map(r => !r.task_success), probabilities);
      const naive = selected.length ? 1 - metrics(selected).success / selected.length : null;
      plot("chart", [{type: "bar", x: ["Population truth", "Naive retained", "IPW ratio estimate"], y: [truth, naive, estimate], marker: {color: [colors.error, palette[0], palette[1]]}}], "Retention policy changes the observed failure rate", {yaxis: {title: {text: "Failure proportion"}, range: [0, 1]}});
      plot("chart2", [{type: "histogram", x: rows.map(r => r.latency_ms), histnorm: "probability", opacity: .5, name: "Population"}, {type: "histogram", x: selected.map(r => r.latency_ms), histnorm: "probability", opacity: .5, name: "Retained"}], "Latency distribution changes", {barmode: "overlay", xaxis: {title: {text: "Virtual ms"}}});
      plot("chart3", [{type: "histogram", x: rows.map(r => r.cost_usd), histnorm: "probability", opacity: .5, name: "Population"}, {type: "histogram", x: selected.map(r => r.cost_usd), histnorm: "probability", opacity: .5, name: "Retained"}], "Cost distribution changes", {barmode: "overlay", xaxis: {title: {text: "Hypothetical USD / task"}}});
      summary(`Population N=${rows.length.toLocaleString()} | retained n=${selected.length.toLocaleString()}\nTrue failure ${percent(truth)} | naive ${naive === null ? "undefined" : percent(naive)} | IPW ${estimate === null ? "undefined" : percent(estimate)}\nIPW is a ratio estimator, not exactly unbiased in every finite sample. Browser hashes differ from Python RNG draws; both use known positive inclusion probabilities.`, {n: rows.length, retained: selected.length, truth, naive, estimate});
    };
    policy = select("sampling_policy", "Retention policy", [["head", "Uniform head"], ["error", "All failures + sample of successes"], ["slow", "All slow tasks + sample"], ["cost", "All costly tasks + sample"]], update);
    probability = number("inclusion", "Base retention probability", .1, .01, 1, .01, update); update();
  }
  function semanticMode() {
    let selected;
    const update = () => {
      const rows = data.tasks, matrix = [[0, 0], [0, 0]];
      rows.forEach(r => matrix[Number(r.operational_success)][Number(r.semantic_success)]++);
      plot("chart", [{type: "heatmap", z: matrix, x: ["Incorrect / absent", "Correct"], y: ["Operational failure", "Operational completion"], colorscale: "Blues", text: matrix.map(row => row.map(String)), texttemplate: "%{text}"}], "Simulated semantic labels are independent records");
      const trace = data.traces[Number(selected.value)];
      waterfall(trace, trace.spans[0].end_time, "chart2");
      const window = 100;
      const xs = [], op = [], semantic = [], task = [];
      for (let i = 0; i < rows.length; i += window) { const chunk = rows.slice(i, i + window), m = metrics(chunk); xs.push(i + chunk.length); op.push(m.operational / chunk.length); semantic.push(m.semantic / chunk.length); task.push(m.success / chunk.length); }
      plot("chart3", [{type: "scatter", x: xs, y: op, name: "Operational"}, {type: "scatter", x: xs, y: semantic, name: "Semantic"}, {type: "scatter", x: xs, y: task, name: "Overall task"}], "Non-overlapping batch trends", {xaxis: {title: {text: "Processed task count"}}, yaxis: {title: {text: "Batch success proportion"}}});
      summary(`Selected ${trace.agent_configuration.name}: operational=${trace.operational_success} | semantic=${trace.semantic_success} | task=${trace.task_success} | human-assisted=${trace.human_assisted}\nReason: ${trace.termination_reason}. Semantic labels are generated, not evaluated LLM responses.`, {matrix, selected: trace.task_id});
    };
    selected = select("task", "Investigate trace", data.traces.map((t, i) => [i, t.agent_configuration.name]), update); update();
  }
  function dashboardMode() {
    let config, retained, task, analysis;
    const update = () => {
      const population = data.populations[config.value];
      const rows = retained.value === "all" ? population : population.filter(r => !r.task_success || Number(r.task_id.split("-").at(-1)) % 10 === 0);
      const m = metrics(rows);
      const trace = data.trace_sets[config.value][Number(task.value)];
      waterfall(trace, trace.spans[0].end_time);
      hierarchy(trace.spans);
      const reasons = {};
      rows.forEach(r => reasons[r.termination_reason] = (reasons[r.termination_reason] || 0) + 1);
      if (analysis.value === "termination") {
        plot("chart3", [{type: "bar", x: Object.keys(reasons), y: Object.values(reasons), marker: {color: palette}}], "Termination reasons in the selected population / sample");
      } else if (analysis.value === "cost_operation") {
        const kinds = ["model", "retrieval", "tool", "orchestration", "human"];
        plot("chart3", [{type: "bar", x: kinds, y: kinds.map(k => sum(rows.map(r => r[`cost_${k}`]))), marker: {color: kinds.map(k => colors[k])}}], "Direct cost by operation • selected scope", {yaxis: {title: {text: "Hypothetical USD"}}});
      } else if (analysis.value === "cost_configuration") {
        const names = Object.keys(data.populations);
        plot("chart3", [{type: "bar", x: names, y: names.map(name => metrics(data.populations[name]).cost_per_attempt)}], "Mean cost by configuration • full unsampled populations", {yaxis: {title: {text: "Hypothetical USD / attempted task"}}});
      } else if (analysis.value === "cost_outcome") {
        const totals = {};
        rows.forEach(r => totals[r.termination_reason] = (totals[r.termination_reason] || 0) + r.cost_usd);
        plot("chart3", [{type: "bar", x: Object.keys(totals), y: Object.values(totals)}], "All spending by task outcome • selected scope", {yaxis: {title: {text: "Hypothetical USD"}}});
      } else if (analysis.value === "tokens") {
        plot("chart3", [{type: "scatter", name: "Input", x: rows.map((_, i) => i + 1), y: cumulative(rows.map(r => r.input_tokens))},
          {type: "scatter", name: "Output", x: rows.map((_, i) => i + 1), y: cumulative(rows.map(r => r.output_tokens))}], "Cumulative token consumption • selected scope", {xaxis: {title: {text: "Attempted tasks"}}, yaxis: {title: {text: "Synthetic tokens"}}});
      } else {
        plot("chart3", [{type: "histogram", x: rows.map(r => r.iterations), xbins: {size: 1}}], "Iteration distribution • selected scope", {xaxis: {title: {text: "Agent iterations"}}, yaxis: {title: {text: "Tasks"}}});
      }
      const attempts = sum(rows.map(r => r.tool_attempts)), errors = sum(rows.map(r => r.tool_errors));
      const retry = rows.length ? sum(rows.map(r => Number(r.retried))) / rows.length : 0;
      summary(`${retained.value === "all" ? "FULL UNSAMPLED POPULATION" : "ERROR-ENRICHED RETAINED SAMPLE — rates are not fleet estimates"}\nConfiguration ${config.value}: N=${m.n} (full population ${population.length}) | operational ${percent(m.operational / m.n)} | semantic ${percent(m.semantic / m.n)} | task ${percent(m.success / m.n)}\nP50/P95/P99 ${fmt(m.p50)}/${fmt(m.p95)}/${fmt(m.p99)} virtual ms | tokens ${m.input.toLocaleString()}/${m.output.toLocaleString()}\nTotal USD ${fmt(m.cost, 6)} | USD/attempt ${fmt(m.cost_per_attempt, 6)} | USD/success ${fmt(m.cost_per_success, 6)}\nTool errors ${errors}/${attempts} | retry rate ${percent(retry)} | trace ${trace.task_id}: first ${data.trace_sets[config.value].length} population tasks available for bounded exploration`, {configuration: config.value, sample: retained.value, trace: trace.task_id, ...m});
      table(["Operation / metric", "Value", "Unit / scope"], [
        ...["model", "retrieval", "tool", "orchestration", "human"].map(k => [k, fmt(sum(rows.map(r => r[`cost_${k}`])), 6), "hypothetical USD, direct charges"]),
        ...["model", "retrieval", "tool", "retry", "queue", "validation", "human"].map(k => [`${k} work`, fmt(sum(rows.map(r => r[`work_ms_${k}`])) / rows.length), "mean summed virtual ms; overlapping work"]),
        ["mean iterations", fmt(sum(rows.map(r => r.iterations)) / rows.length), "per task"],
        ...trace.spans.map(s => [s.operation_name, `${s.operational_status} / parent ${s.parent_span_id}`, `${s.input_tokens}/${s.output_tokens} tokens; USD ${fmt(s.estimated_cost_usd, 6)}`])]);
    };
    config = select("configuration", "Population configuration", Object.keys(data.populations).map(k => [k, k]), () => { resetTasks(); update(); });
    retained = select("population_scope", "Metrics scope", [["all", "Full unsampled population"], ["sample", "Error-enriched retained sample"]], update);
    task = select("task", "Trace explorer (bounded population subset)", [], update);
    analysis = select("analysis", "Execution / financial analysis", [["termination", "Termination reasons"], ["cost_operation", "Cost by operation"], ["cost_configuration", "Cost by configuration"], ["cost_outcome", "Cost by outcome"], ["tokens", "Token trends"], ["iterations", "Iteration counts"]], update);
    function resetTasks() {
      task.replaceChildren();
      data.trace_sets[config.value].forEach((t, i) => { const option = document.createElement("option"); option.value = i; option.textContent = `${t.task_id}: ${t.termination_reason}`; task.append(option); });
    }
    resetTasks(); update();
  }
  const modes = {trace: traceMode, graph: graphMode, parallel: parallelMode, tokens: tokensMode,
    latency: latencyMode, retries: retryMode, retry_cost: retryMode, cost: costMode,
    pareto: paretoMode, sampling: samplingMode, semantic: semanticMode, dashboard: dashboardMode};
  byId("limitations").textContent = "Educational local simulation. No external model, API, human reviewer, distributed service or production benchmark. Real SDK timing is exported separately. Direct costs exclude parent rollups. Semantic quality is assumed. Interpretations require author review.";
  modes[mode]();
})();
