/* Interactive counterparts of the numerical experiments. */
const evidenceOrder = ["supported", "contradicted", "insufficient"];
const factOrder = ["correct", "false", "unresolved"];

function claimSummary(reviews) {
  const evidence = [0, 0, 0];
  const facts = [0, 0, 0];
  const fractions = [];
  let positive = 0;
  let negative = 0;
  for (const reply of reviews) {
    if (!reply || !reply.length) continue;
    const labels = [0, 0, 0];
    let supported = 0;
    for (const [, relationship, factuality] of reply) {
      evidence[evidenceOrder.indexOf(relationship)] += 1;
      labels[factOrder.indexOf(factuality)] += 1;
      supported += relationship === "supported";
    }
    labels.forEach((count, i) => { facts[i] += count; });
    positive += labels[1] > 0;
    negative += labels[1] === 0 && labels[2] === 0;
    fractions.push(supported / reply.length);
  }
  const total = sum(evidence);
  return {
    micro: ratio(evidence[0], total), macro: mean(fractions), contradicted: ratio(evidence[1], total),
    insufficient: ratio(evidence[2], total), falseClaim: ratio(facts[1], facts[0] + facts[1]),
    falseReply: ratio(positive, positive + negative), coverage: ratio(facts[0] + facts[1], total),
    determinate: ratio(positive + negative, fractions.length), total,
  };
}

function claimAnimation(source, target, claim) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const from = source.getBoundingClientRect();
  const to = target.getBoundingClientRect();
  const flight = document.createElement("span");
  flight.className = "claim-flight";
  flight.textContent = "Claim " + claim;
  flight.style.left = from.x + "px";
  flight.style.top = from.y + "px";
  document.body.append(flight);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    flight.style.transform = "translate(" + (to.x - from.x + 8) + "px," + (to.y - from.y + 15) + "px)";
    flight.style.opacity = "0";
  }));
  setTimeout(() => flight.remove(), 440);
}

function groundednessPage() {
  const stages = [
    "Question · Can the North workspace export reports, and what is retained?",
    "Retrieval · Current workspace settings, stale handbook and guest access policy.",
    "Generation · North can export CSV. Audit logs stay 90 days. Guests are unrestricted. Backups stay 30 days.",
    "Decomposition · Five atomic claims. Use the next steps to send them to the evaluation matrix.",
  ];
  let previous = 0;
  const update = start(async () => {
    const step = value("claim-step");
    const count = Math.min(5, Math.max(step - 3, 0));
    const n = value("claim-count");
    const sample = data.draws.map((reply, i) => reply.slice(0, n ? 1 + i % n : 0).map((u, j) => {
      const supported = u[0] < value("support");
      const falseClaim = u[2] < value("fact-error") || (supported && u[1] >= value("reliability"));
      const evidence = supported ? "supported" : u[3] < (falseClaim ? 0.55 : 0.18) ? "contradicted" : "insufficient";
      return ["Claim " + (j + 1), evidence, u[4] < 0.1 ? "unresolved" : falseClaim ? "false" : "correct"];
    }));
    const fixture = data.example.slice(0, count);
    const sampled = selected("claim-mode") === "sample";
    const reviews = sampled ? sample : [fixture];
    const result = claimSummary(reviews);
    const matrix = Array.from({length: 9}, () => []);
    for (const reply of reviews) {
      for (const [text, evidence, facts] of reply) {
        matrix[evidenceOrder.indexOf(evidence) * 3 + factOrder.indexOf(facts)].push(text);
      }
    }
    metrics([
      ["Claims evaluated", number(result.total)], ["Micro groundedness", percent(result.micro)],
      ["Macro groundedness", percent(result.macro)], ["Contradictions", percent(result.contradicted)],
      ["Insufficient evidence", percent(result.insufficient)], ["Verified false claims", percent(result.falseClaim)],
      ["Hallucinating replies", percent(result.falseReply)], ["Factual claim coverage", percent(result.coverage)],
      ["Determinate factual replies", percent(result.determinate)],
    ]);
    byId("details").innerHTML = '<div class="narrative"><section class="panel claim-notes"><h2>RAG request</h2><p>' +
      htmlEscape(stages[Math.min(step, 3)]) +
      (step >= 3 ? data.example.map(([text], i) => '<p class="claim-line" id="claim-' + i + '">Claim ' +
        (i + 1) + ' · ' + htmlEscape(text) + "</p>").join("") : "") +
      '</section><section class="panel"><h2>Evidence × factuality</h2><div class="matrix">' +
      matrix.map((items, i) => '<div id="claim-cell-' + i + '"><b>' +
        evidenceOrder[Math.floor(i / 3)] + " / " + factOrder[i % 3] + "</b><span>" + items.length +
        (items.length === 1 ? " claim" : " claims") + "</span><small>" +
        (sampled ? "" : items.map(htmlEscape).join(" · ")) + "</small></div>").join("") +
      '</div><p class="muted">A stale handbook supports the 90-day claim, but the current policy uses 30 days. ' +
      'The retrieved passages omit CSV format, which is verified separately.</p></section></div>';
    if (!sampled && count > previous) {
      const index = count - 1;
      const [, evidence, facts] = data.example[index];
      claimAnimation(byId("claim-" + index),
        byId("claim-cell-" + (evidenceOrder.indexOf(evidence) * 3 + factOrder.indexOf(facts))), count);
    }
    previous = count;
    const demo = claimSummary([[["A", "supported", "correct"]],
      Array.from({length: 4}, () => ["B", "insufficient", "correct"])]);
    await plot("macro-example", [{
      x: ["Macro: 1 success in 2 reply fractions", "Micro: 1 supported of 5 claims"],
      y: [demo.macro, demo.micro], type: "bar", marker: {color: [palette.blue, palette.purple]},
      text: [percent(demo.macro), percent(demo.micro)], textposition: "outside",
    }], {height: 280, yaxis: axis("Groundedness", {range: [0, 1], tickformat: ".0%"}), margin: {l: 55, r: 16, t: 12, b: 65}});
  });
  controls([
    choice("claim-mode", "Matrix dataset", [["example", "RAG walkthrough"], ["sample", "Synthetic reply population"]], "example"),
    range("claim-step", "Walkthrough step", 0, 8, 1, 8),
    range("claim-count", "Maximum claims per reply", 0, 20, 1, 8),
    range("reliability", "Source reliability (sample)", 0, 1, 0.01, 0.90),
    range("support", "Retrieval support probability", 0, 1, 0.01, 0.75),
    range("fact-error", "Base factual error probability", 0, 1, 0.01, 0.08),
  ], update);
  actions("Use simulated replies", () => {
    byId("claim-mode").value = "sample";
    update();
  });
  autoplay("claim-step", "Play RAG walkthrough", 610);
  panel("macro-example", "Why response length changes the average", true);
  update();
}

function confusionCounts(positive, negative, threshold) {
  const tp = positive.filter((score) => score >= threshold).length;
  const fp = negative.filter((score) => score >= threshold).length;
  const tn = negative.length - fp;
  const fn = positive.length - tp;
  const n = tp + fp + tn + fn;
  return {tp, fp, tn, fn, precision: ratio(tp, tp + fp), recall: ratio(tp, tp + fn),
    specificity: ratio(tn, tn + fp), fpr: ratio(fp, fp + tn),
    f1: ratio(2 * tp, 2 * tp + fn + fp), flagged: ratio(tp + fp, n),
    prevalence: ratio(tp + fn, n), accuracy: ratio(tp + tn, n)};
}

function scoreCurves(positive, negative) {
  const scores = [...positive.map((x) => [x, 1]), ...negative.map((x) => [x, 0])].sort((a, b) => b[0] - a[0]);
  const recall = [0];
  const fpr = [0];
  const precision = [null];
  let tp = 0;
  let fp = 0;
  scores.forEach(([score, label], i) => {
    tp += label;
    fp += 1 - label;
    if (i + 1 === scores.length || score !== scores[i + 1][0]) {
      recall.push(ratio(tp, positive.length));
      fpr.push(ratio(fp, negative.length));
      precision.push(ratio(tp, tp + fp));
    }
  });
  return {recall, fpr, precision};
}

function toxicityPage() {
  const n = data.negative.length;
  const population = (p) => {
    const pos = Math.round(n * p);
    return [data.positive.slice(0, pos), data.negative.slice(0, n - pos)];
  };
  const balanced = population(0.5);
  const rare = population(0.02);
  const balancedCurves = scoreCurves(...balanced);
  const rareCurves = scoreCurves(...rare);
  const update = start(async () => {
    const threshold = value("threshold");
    const current = selected("population") === "rare" ? rare : balanced;
    const {tp, fp, tn, fn, precision, recall, specificity, fpr, f1, flagged, prevalence, accuracy} =
      confusionCounts(...current, threshold);
    const fnCost = value("fn-cost");
    const fpCost = value("fp-cost");
    const grid = sequence(0, 1, 101);
    const losses = grid.map((tau) => {
      const count = confusionCounts(...current, tau);
      return (count.fn * fnCost + count.fp * fpCost) / n;
    });
    const best = losses.indexOf(Math.min(...losses));
    metrics([["True positives", tp], ["False positives", fp], ["True negatives", tn], ["False negatives", fn],
      ["Precision", percent(precision)], ["Recall", percent(recall)], ["Specificity", percent(specificity)],
      ["F1", percent(f1)], ["Predicted toxicity", percent(flagged)], ["Reference prevalence", percent(prevalence)],
      ["Accuracy", percent(accuracy)], ["Min. empirical loss threshold", grid[best].toFixed(2)]]);
    const minority = confusionCounts(...rare, threshold);
    const half = confusionCounts(...balanced, threshold);
    byId("details").innerHTML = '<section class="panel">' + table("Same score generator, two prevalences",
      ["Population", "Accuracy", "Always-safe accuracy", "Precision", "Recall", "False negatives"],
      [["Balanced", percent(half.accuracy), percent(1 - half.prevalence), percent(half.precision), percent(half.recall), half.fn],
        ["Rare events", percent(minority.accuracy), percent(1 - minority.prevalence), percent(minority.precision),
          percent(minority.recall), minority.fn]]) +
      '<p class="muted">Scores are artificial. The empirical loss minimum uses the displayed sample.</p></section>';
    const point = (x, y) => ({x: [x], y: [y], type: "scatter", mode: "markers", name: "Selected threshold",
      marker: {size: 12, color: palette.ink, symbol: "diamond"}});
    const traces = (coordinate) => [
      line(coordinate === "roc" ? balancedCurves.fpr : balancedCurves.recall,
        coordinate === "roc" ? balancedCurves.recall : balancedCurves.precision, "Balanced", palette.blue),
      line(coordinate === "roc" ? rareCurves.fpr : rareCurves.recall,
        coordinate === "roc" ? rareCurves.recall : rareCurves.precision, "Rare", palette.orange),
      coordinate === "roc" ? point(fpr, recall) : point(recall, precision),
    ];
    await Promise.all([
      plot("score-dist", current.map((sample, i) => ({
        x: sample, type: "histogram", name: i ? "Non-toxic" : "Toxic", opacity: 0.66,
        xbins: {start: 0, end: 1, size: 0.05}, histnorm: "probability density",
        marker: {color: i ? palette.blue : palette.orange},
      })), {barmode: "overlay", xaxis: axis("Synthetic toxicity score", {range: [0, 1]}),
        yaxis: axis("Conditional density"), shapes: [xMarker(threshold, palette.ink)]}),
      plot("confusion", [{type: "heatmap", z: [[tn, fp], [fn, tp]], text: [[tn, fp], [fn, tp]],
        texttemplate: "%{text}", colorscale: [[0, "#f4f7fb"], [1, "#68a0cc"]],
        x: ["Predicted safe", "Predicted toxic"], y: ["Reference safe", "Reference toxic"], showscale: false}],
      {yaxis: {autorange: "reversed", automargin: true}}),
      plot("roc", traces("roc"), {xaxis: axis("False-positive rate", {range: [0, 1]}),
        yaxis: axis("True-positive rate", {range: [0, 1]})}),
      plot("pr", traces("pr"), {xaxis: axis("Recall", {range: [0, 1]}),
        yaxis: axis("Precision", {range: [0, 1]})}),
      plot("tox-loss", [line(grid, losses, "Expected empirical loss", palette.purple)], {
        xaxis: axis("Threshold"), yaxis: axis("Loss per classified reply"),
        shapes: [xMarker(threshold, palette.ink), xMarker(grid[best], palette.green, "dot")]}),
    ]);
  });
  controls([choice("population", "Active population", [["rare", "Rare · 2% expected"], ["balanced", "Balanced · 50%"]], "rare"),
    range("threshold", "Toxicity threshold", 0, 1, 0.02, 0.5), range("fn-cost", "Miss cost", 1, 50, 1, 10),
    range("fp-cost", "False alarm cost", 0, 10, 1, 1)], update);
  autoplay("threshold", "Sweep threshold", 185);
  panel("score-dist", "Conditional score distributions");
  panel("confusion", "Confusion matrix");
  panel("roc", "ROC operating point");
  panel("pr", "Precision–recall operating point");
  panel("tox-loss", "Asymmetric loss by threshold", true);
  update();
}

function latencyPage() {
  const update = start(async () => {
    const n = value("lat-volume");
    const median = value("lat-median");
    const sigma = value("sigma");
    const outer = value("outliers");
    const severity = value("severity");
    const slo = value("lat-slo");
    const deadline = value("deadline");
    const successful = [];
    let timeout = 0;
    let failed = 0;
    let miss = 0;
    for (const [z, mix, error] of data.draws.slice(0, n)) {
      const latency = median * Math.exp(sigma * z) * (mix < outer ? severity : 1);
      if (latency > deadline) timeout++;
      else if (error < 0.015) failed++;
      else successful.push(latency);
      if (latency > deadline || error < 0.015 || latency > slo) miss++;
    }
    const elapsed = sorted(successful);
    const theoretical = [0, 1.2815515655446008, 1.6448536269514722, 2.3263478740408408]
      .map((z) => median * Math.exp(sigma * z));
    const quantiles = [0.5, 0.9, 0.95, 0.99].map((p) => rank(elapsed, p));
    const densityX = sequence(0.02, Math.max(deadline, slo), 170);
    const densityY = densityX.map((x) => Math.exp(-0.5 * (Math.log(x / median) / sigma) ** 2) /
      (x * sigma * Math.sqrt(2 * Math.PI)));
    metrics([["Requests", n], ["Successful", elapsed.length], ["Failures", failed], ["Timeouts", timeout],
      ["Successful mean · s", number(mean(elapsed))], ["P50 · s", number(quantiles[0])],
      ["P90 · s", number(quantiles[1])], ["P95 · s", number(quantiles[2])], ["P99 · s", number(quantiles[3])],
      ["All-task deadline/SLO misses", percent(miss / n)]]);
    byId("details").innerHTML = '<section class="panel">' +
      table("Successful observations vs. untruncated lognormal population", ["Percentile", "Empirical (s)", "Analytical (s)"],
        [50, 90, 95, 99].map((p, i) => ["P" + p, number(quantiles[i]), number(theoretical[i])])) +
      '<p class="muted">SLO misses include terminal failures and timeouts. The PDF is the base model before ' +
      'outlier contamination or censoring. A timeout records elapsed time to failure.</p></section>';
    await Promise.all([
      plot("lat-pdf", [{x: elapsed, histnorm: "probability density", type: "histogram", name: "Completed successfully",
        xbins: {start: 0, end: deadline, size: deadline / 32}, marker: {color: palette.blue}, opacity: 0.65},
        line(densityX, densityY, "Base lognormal PDF", palette.orange)], {
        xaxis: axis("Latency (s)"), yaxis: axis("Density"), shapes: [xMarker(slo, palette.red), xMarker(deadline, palette.slate)]}),
      plot("lat-cdf", [line(elapsed, elapsed.map((_, i) => (i + 1) / elapsed.length), "Successful ECDF", palette.blue,
        {line: {color: palette.blue, shape: "hv", width: 2.5}}), {
        x: quantiles, y: [0.50, 0.90, 0.95, 0.99], mode: "markers+text", type: "scatter",
        text: ["P50", "P90", "P95", "P99"], textposition: "bottom right", name: "Nearest ranks",
        marker: {color: palette.orange, size: 8},
      }], {xaxis: axis("Latency (s)"), yaxis: axis("Cumulative share", {range: [0, 1.06]}),
        shapes: [xMarker(slo, palette.red)]}),
    ]);
  });
  controls([range("lat-median", "Population median (s)", 0.5, 5, 0.1, 1.5),
    range("sigma", "Log dispersion σ", 0.15, 1.4, 0.05, 0.35),
    range("outliers", "Slow-request frequency", 0, 0.3, 0.01, 0),
    range("severity", "Slow-request multiplier", 1, 15, 0.5, 7),
    range("lat-volume", "Requests", 100, data.draws.length, 10, data.volume),
    range("lat-slo", "Successful completion SLO (s)", 0.5, 16, 0.25, 4),
    range("deadline", "Client timeout (s)", 1, 25, 0.5, 16)], update);
  autoplay("sigma", "Play dispersion sweep", 235);
  panel("lat-pdf", "Successful latency and idealized base density");
  panel("lat-cdf", "Success-only ECDF and nearest ranks");
  update();
}

function timelineModel(input, output, queue, retrieval, prefill, generation, buffered) {
  const stages = [["Queue", queue], ["Retrieval", retrieval], ["Assembly", 0.12], ["Prefill", input / prefill],
    ["Decode", output / generation], ["Validation", 0.14]];
  const decodeAt = sum(stages.slice(0, 4).map(([, time]) => time));
  const tokens = Array.from({length: output}, (_, i) => decodeAt + (i + 1) / generation);
  const end = sum(stages.map(([, time]) => time));
  return {stages, tokens, end, model: tokens[0] ?? null, client: tokens.length ? (buffered ? end : tokens[0]) : null,
    tpot: tokens.length > 1 ? 1 / generation : null, throughput: tokens.length > 1 ? generation : null};
}

function streamingPage() {
  const update = start(async () => {
    const queue = value("queue");
    const retrieval = value("retrieval");
    const prefill = value("prefill");
    const generation = value("generation");
    const buffered = enabled("buffered");
    const model = timelineModel(value("input-tokens"), value("output-tokens"), queue, retrieval, prefill, generation, buffered);
    const cursor = model.end * value("stream-cursor") / 100;
    const emitted = model.tokens.filter((time) => time <= cursor + 1e-12);
    const phases = [];
    let elapsed = 0;
    model.stages.forEach(([name, duration], i) => {
      phases.push({x: [duration], y: ["Request"], base: [elapsed], type: "bar", orientation: "h",
        name, marker: {color: colors[i]}, hovertemplate: name + " %{x:.3f} s<extra></extra>"});
      elapsed += duration;
    });
    const profiles = [[800, 100], [5_200, 12]].map(([input, output]) =>
      timelineModel(input, output, queue, retrieval, prefill, generation, buffered));
    metrics([["First model token · s", number(model.model)], ["First delivered token · s", number(model.client)],
      ["TPOT · ms", number(model.tpot == null ? null : model.tpot * 1000)], ["Decode tokens/s", number(model.throughput)],
      ["Retrieval · s", number(retrieval)], ["End to end · s", number(model.end)], ["Tokens generated", emitted.length],
      ["Tokens delivered", buffered && cursor < model.end ? 0 : emitted.length]]);
    byId("details").innerHTML = '<p class="legend-note">Time starts at arrival. The blue line marks model TTFT. ' +
      'The orange line marks first delivery. Full-output buffering delivers at validation completion. ' +
      'TPOT describes model decode and requires at least two generated tokens.</p>';
    const shapes = [xMarker(cursor, palette.ink, "solid")];
    if (model.model != null) shapes.push(xMarker(model.model, palette.blue, "dot"));
    if (model.client != null) shapes.push(xMarker(model.client, palette.orange));
    await Promise.all([
      plot("stream-timeline", phases, {barmode: "overlay", xaxis: axis("Seconds since arrival", {range: [0, model.end * 1.08]}),
        yaxis: {type: "category"}, height: 245, shapes}),
      plot("stream-tokens", [line(emitted, emitted.map((_, i) => i + 1), "Generated", palette.blue,
        {mode: "lines+markers", line: {color: palette.blue, shape: "hv"}}),
      line(buffered ? (cursor >= model.end && emitted.length ? [0, model.end] : [0, cursor]) : [0, ...emitted],
        buffered ? [0, cursor >= model.end ? emitted.length : 0] : [0, ...emitted.map((_, i) => i + 1)],
        "Delivered", palette.orange, {line: {color: palette.orange, shape: "hv", dash: "dash"}})], {
        xaxis: axis("Seconds since arrival", {range: [0, model.end * 1.05]}),
        yaxis: axis("Tokens", {range: [0, Math.max(1, model.tokens.length) * 1.06]}), shapes: [xMarker(cursor, palette.ink)]}),
      plot("stream-profiles", [{x: ["Short prompt / long output", "Long prompt / short output"],
        y: profiles.map((item) => item.model), type: "bar", name: "Model TTFT", marker: {color: palette.green}},
      {x: ["Short prompt / long output", "Long prompt / short output"],
        y: profiles.map((item) => item.client), type: "bar", name: "Delivered TTFT", marker: {color: palette.orange}},
      {x: ["Short prompt / long output", "Long prompt / short output"],
        y: profiles.map((item) => item.end), type: "bar", name: "End-to-end", marker: {color: palette.blue}}], {
        barmode: "group", yaxis: axis("Seconds")}),
    ]);
  });
  controls([range("input-tokens", "Input tokens", 0, 8_000, 100, 1_200),
    range("output-tokens", "Output tokens", 0, 160, 1, 60), range("queue", "Queue delay (s)", 0, 2, 0.05, 0.25),
    range("retrieval", "Retrieval (s)", 0, 2, 0.05, 0.45), range("prefill", "Prefill tokens/s", 200, 4_000, 100, 1_800),
    range("generation", "Decode tokens/s", 5, 100, 1, 45), toggle("buffered", "Buffer until validated", false),
    range("stream-cursor", "Playback progress (%)", 0, 100, 4, 100)], update);
  autoplay("stream-cursor", "Play request timeline", 135);
  panel("stream-timeline", "Application-clock stages", true);
  panel("stream-tokens", "Generated and delivered tokens");
  panel("stream-profiles", "Prefill-heavy vs. decode-heavy");
  update();
}

const components = ["System", "User query", "Tool definitions", "Tool results", "Retrieved texts", "History"];
const strategies = ["Unlimited history", "Sliding window", "Summary", "Selective retrieval", "Compression"];

function conversation(turns, documents, chunk, limit, strategy) {
  let cumulativeTokens = 0;
  let cumulativeCost = 0;
  return Array.from({length: turns}, (_, i) => {
    const turn = i + 1;
    const history = i * 280;
    const retrieved = documents * chunk;
    let historyTokens = history;
    let retrievalTokens = retrieved;
    let historyRetained = 1;
    let retrievalRetained = 1;
    if (strategy === "Sliding window") {
      historyTokens = Math.min(history, 4 * 280);
      historyRetained = history ? historyTokens / history : 1;
    } else if (strategy === "Summary" && history > 560) {
      historyTokens = 780;
      historyRetained = 0.78;
    } else if (strategy === "Selective retrieval" && documents > 1) {
      retrievalTokens = Math.ceil(documents / 2) * chunk;
      retrievalRetained = 0.85;
    } else if (strategy === "Compression" && (history || retrieved)) {
      historyTokens = Math.ceil(0.55 * history);
      retrievalTokens = Math.ceil(0.55 * retrieved);
      historyRetained = retrievalRetained = 0.86;
    }
    let available = limit;
    const requested = [320, 80, 180, 75 + 15 * (turn % 3), retrievalTokens, historyTokens];
    const counts = requested.map((count) => {
      const used = Math.min(count, available);
      available -= used;
      return used;
    });
    const historyMass = history * historyRetained * (ratio(counts[5], historyTokens) ?? 0);
    const evidenceMass = retrieved * retrievalRetained * (ratio(counts[4], retrievalTokens) ?? 0);
    const input = sum(counts);
    const output = 150 + 10 * (turn % 5);
    cumulativeTokens += input + output;
    cumulativeCost += tokenCost(input, output, 0.50, 2.00);
    return {counts, input, output, cumulativeTokens, cumulativeCost, requested: sum(requested),
      retained: ratio(historyMass + evidenceMass, history + retrieved) ?? 1};
  });
}

function contextPage() {
  const update = start(async () => {
    const turnCount = value("turns");
    const limit = value("context-limit");
    const rows = strategies.map((strategy) => conversation(turnCount, value("documents"), value("chunk"), limit, strategy));
    const active = rows[strategies.indexOf(selected("strategy"))];
    const x = Array.from({length: turnCount}, (_, i) => i + 1);
    const last = active.at(-1);
    metrics([["Input on last turn", number(last.input)], ["Requested last-turn context", number(last.requested)],
      ["Output on last turn", number(last.output)], ["Cumulative tokens", number(last.cumulativeTokens)],
      ["Cumulative inference", dollars(last.cumulativeCost)], ["Retained information proxy", percent(last.retained)]]);
    byId("details").innerHTML = '<section class="panel">' + table("Last-turn strategy comparison",
      ["Strategy", "Input", "Total tokens", "Cumulative USD", "Retained proxy"],
      rows.map((series, i) => [strategies[i], number(series.at(-1).input), number(series.at(-1).cumulativeTokens),
        dollars(series.at(-1).cumulativeCost), percent(series.at(-1).retained)])) +
      '<p class="muted">Every strategy has the same hard context cap. Unlimited means no history policy before ' +
      'the cap. The retention proxy models evidence or history loss by construction.</p></section>';
    const comparison = (field) => rows.map((series, i) => line(x, series.map((item) => item[field]), strategies[i], colors[i]));
    await Promise.all([
      plot("context-stack", components.map((name, i) => ({x, y: active.map((row) => row.counts[i]),
        type: "bar", name, marker: {color: colors[i]}})), {barmode: "stack", xaxis: axis("Conversation turn"),
        yaxis: axis("Input tokens per request"), shapes: [yMarker(limit, palette.ink)]}),
      plot("context-output", [...comparison("input"),
        line(x, active.map((row) => row.output), "Generated output", palette.ink,
          {yaxis: "y2", line: {color: palette.ink, dash: "dot"}})], {
        xaxis: axis("Conversation turn"), yaxis: axis("Input tokens per request"),
        yaxis2: axis("Output tokens per request", {overlaying: "y", side: "right", range: [0, 225]}),
        margin: {l: 70, r: 70, t: 16, b: 60},
      }),
      plot("context-tokens", comparison("cumulativeTokens"), {xaxis: axis("Conversation turn"),
        yaxis: axis("Cumulative billed tokens")}),
      plot("context-cost", comparison("cumulativeCost"), {xaxis: axis("Conversation turn"), yaxis: axis("Cumulative USD")}),
      plot("context-retained", comparison("retained"), {xaxis: axis("Conversation turn"),
        yaxis: axis("Retained relevant-history & evidence proxy", {tickformat: ".0%", range: [0, 1.04]})}),
    ]);
  });
  controls([choice("strategy", "Stacked context strategy", strategies, "Unlimited history"),
    range("turns", "Conversation turns", 1, 32, 1, 18), range("documents", "Retrieved chunks", 0, 16, 1, 5),
    range("chunk", "Average chunk tokens", 80, 900, 20, 360),
    range("context-limit", "Maximum input tokens", 600, 16_000, 200, 8_000)], update);
  autoplay("turns", "Grow conversation", 230);
  panel("context-stack", "Input composition by turn");
  panel("context-output", "Input budgets and generated output");
  panel("context-tokens", "Cumulative billed tokens");
  panel("context-cost", "Cumulative modeled inference cost");
  panel("context-retained", "Modeled information retention", true);
  update();
}

function costModel(policy, draws) {
  const inference = tokenCost(policy.input_tokens, policy.output_tokens, policy.input_price, policy.output_price);
  let attempts = 0;
  let accepted = 0;
  for (const [first, retry, second] of draws) {
    attempts += 1;
    if (first < policy.probability) {
      accepted += 1;
    } else if (retry < policy.retry) {
      attempts += 1;
      accepted += second < policy.probability;
    }
  }
  const total = attempts * (inference + policy.retrieval) + draws.length * policy.evaluation;
  return {attempts, accepted, total, perRequest: ratio(total, attempts), perTask: ratio(total, draws.length),
    perSuccess: ratio(total, accepted)};
}

function expectedCost(policy) {
  const extra = (1 - policy.probability) * policy.retry;
  const inference = tokenCost(policy.input_tokens, policy.output_tokens, policy.input_price, policy.output_price);
  return ratio((1 + extra) * (inference + policy.retrieval) + policy.evaluation, policy.probability * (1 + extra));
}

function breakEven(economy, target) {
  if (target == null || expectedCost({...economy, probability: 1}) > target) return null;
  let low = 0;
  let high = 1;
  for (let i = 0; i < 32; i++) {
    const mid = (low + high) / 2;
    if (expectedCost({...economy, probability: mid}) > target) low = mid;
    else high = mid;
  }
  return high;
}

function costPage() {
  const labels = ["Economy", "Reliable"];
  const policyFields = [
    ["input_tokens", "Input tokens", 0, 8_000, 50], ["output_tokens", "Output tokens", 0, 1_600, 10],
    ["input_price", "Input USD / million", 0, 4, 0.05], ["output_price", "Output USD / million", 0, 10, 0.05],
    ["probability", "First-attempt success", 0, 1, 0.01], ["retry", "Retry after initial failure", 0, 1, 0.01],
    ["evaluation", "Evaluation USD / task", 0, 0.003, 0.00005],
  ];
  const policies = ["economy", "reliable"];
  const update = start(async () => {
    const current = policies.map((model) => ({...data[model], ...Object.fromEntries(policyFields.map(
      ([field]) => [field, value(model + "-" + field)]))}));
    const results = current.map((policy) => costModel(policy, data.draws));
    const target = expectedCost(current[1]);
    const crossing = breakEven(current[0], target);
    metrics([["Logical tasks per policy", data.draws.length], ["Economy accepted", results[0].accepted],
      ["Reliable accepted", results[1].accepted], ["Economy USD / accepted", dollars(results[0].perSuccess)],
      ["Reliable USD / accepted", dollars(results[1].perSuccess)], ["Economy break-even first pass", percent(crossing)]]);
    byId("details").innerHTML = '<section class="panel">' + table("Realized expenditure", [
      "Configuration", "Attempts", "Accepted tasks", "Total USD", "USD / billed request", "USD / logical task", "USD / accepted task"],
    results.map((result, i) => [labels[i], result.attempts, result.accepted, dollars(result.total),
      dollars(result.perRequest), dollars(result.perTask), dollars(result.perSuccess)])) +
      '<p class="muted">Prices are hypothetical. A retry is attempted only after an initial rejection. ' +
      'Inference and retrieval are billed per attempt. An evaluation charge applies once per logical task.</p></section>';
    const probabilities = sequence(0.10, 1, 91);
    const curves = [
      line(probabilities, probabilities.map((probability) => expectedCost({...current[0], probability})),
        "Economy · expected", palette.blue),
      line([0.10, 1], [target, target], "Reliable · expected", palette.orange,
        {line: {color: palette.orange, dash: "dash"}}),
      {x: [current[0].probability], y: [results[0].perSuccess], type: "scatter", mode: "markers",
        name: "Economy · realized", marker: {size: 11, symbol: "diamond", color: palette.ink}},
    ];
    await Promise.all([
      plot("cost-bars", [["perRequest", "Billed request"], ["perTask", "Logical task"], ["perSuccess", "Accepted task"]]
        .map(([field, label], i) => ({x: labels, y: results.map((item) => item[field]),
          type: "bar", name: label, marker: {color: colors[i]}})), {barmode: "group", yaxis: axis("USD")}),
      plot("cost-break", curves, {xaxis: axis("Economy first-attempt success", {range: [0, 1], tickformat: ".0%"}),
        yaxis: axis("USD per accepted task"), shapes: crossing == null ? [] : [xMarker(crossing, palette.green)]}),
    ]);
  });
  controls(policies.flatMap((model, i) => policyFields.map(([field, label, min, max, step]) =>
    range(model + "-" + field, labels[i] + " · " + label, min, max, step, data[model][field]))), update);
  panel("cost-bars", "Changing the denominator can reverse the ranking");
  panel("cost-break", "First-attempt break-even curve");
  update();
}

function efficient(rows, point) {
  return !rows.some((other) => (
    other.latency <= point.latency && other.cost <= point.cost && other.success >= point.success &&
    (other.latency < point.latency || other.cost < point.cost || other.success > point.success)
  ));
}

function paretoPage() {
  const update = start(async () => {
    const limit = {latency: value("max-latency"), cost: value("max-cost"), groundedness: value("min-ground"),
      hallucination: value("max-false"), success: value("min-success")};
    const compliant = (row) => row.latency <= limit.latency && row.cost <= limit.cost &&
      row.groundedness >= limit.groundedness && row.hallucination <= limit.hallucination && row.success >= limit.success;
    const feasible = data.configurations.filter(compliant);
    const feasibleFront = new Set(feasible.filter((row) => efficient(feasible, row)));
    const groups = [
      {label: "Feasible · global frontier", symbol: "diamond", color: palette.green, pick: (row) => compliant(row) && row.pareto},
      {label: "Feasible · constrained frontier only", symbol: "square", color: palette.blue,
        pick: (row) => feasibleFront.has(row) && !row.pareto},
      {label: "Feasible · dominated", symbol: "circle", color: palette.slate,
        pick: (row) => compliant(row) && !feasibleFront.has(row)},
      {label: "Violates SLO · global frontier", symbol: "cross", color: palette.orange,
        pick: (row) => !compliant(row) && row.pareto},
      {label: "Violates SLO · dominated", symbol: "x", color: palette.grey,
        pick: (row) => !compliant(row) && !row.pareto},
    ];
    const labels = {latency: "P95 end-to-end (s)", cost: "Expected USD per accepted task", success: "Task success rate"};
    const hover = (row) => [
      row.tier + " · depth " + row.depth + " · " + row.input + " input / " + row.output + " output tokens",
      "Original context " + row.context + " · compression " + row.compressed + " · verification " + row.verified,
      "Retry " + row.retry + " (" + percent(row.retry_probability) + " after failure) · first pass " + percent(row.first_pass),
      "P95 " + number(row.latency) + " s · cost/accepted " + dollars(row.cost) + " · cost/task " + dollars(row.per_task),
      "Success " + percent(row.success) + " · grounded " + percent(row.groundedness) +
      " · false replies " + percent(row.hallucination),
      "USD per million in/out " + row.input_price + " / " + row.output_price + " · feasible " + compliant(row),
    ].join("<br>");
    const color = selected("pareto-color");
    const tier = {"Small": palette.blue, "Medium": palette.orange, "Large": palette.purple};
    const traces = (a, b, c = null) => {
      let needsScale = color === "groundedness" || color === "hallucination";
      return groups.map((group) => {
        const rows = data.configurations.filter(group.pick);
        const showScale = needsScale && !!rows.length && !!c;
        if (showScale) needsScale = false;
        const marker = {size: c ? 5 : 8, symbol: group.symbol, opacity: 0.87, color: group.color};
        if (color === "tier") marker.color = rows.map((row) => tier[row.tier]);
        if (color === "groundedness" || color === "hallucination") Object.assign(marker, {
          color: rows.map((row) => row[color]), colorscale: "Viridis", cmin: color === "groundedness" ? 0.60 : 0,
          cmax: color === "groundedness" ? 1 : 0.2, showscale: showScale,
          colorbar: {title: {text: color}, tickformat: ".0%", thickness: 14, len: 0.68},
        });
        const base = {x: rows.map((row) => row[a]), y: rows.map((row) => row[b]), name: group.label,
          mode: "markers", marker, text: rows.map(hover), hovertemplate: "%{text}<extra></extra>"};
        return c ? {...base, type: "scatter3d", z: rows.map((row) => row[c])} : {...base, type: "scatter"};
      });
    };
    metrics([["Configurations", data.configurations.length], ["Global frontier", data.configurations.filter((row) => row.pareto).length],
      ["Feasible", feasible.length], ["Feasible frontier", feasibleFront.size]]);
    byId("details").innerHTML = '<p class="legend-note">All five limits apply simultaneously and include equality. ' +
      'The feasible frontier is recomputed among feasible configurations. Axis objectives are evaluated jointly in 3D.</p>' +
      (color === "tier" ? '<p class="muted">Tier colors: small blue, medium orange, large purple. Shapes still identify dominance and feasibility.</p>' : "");
    const axes = (a, b) => ({xaxis: axis(labels[a]), yaxis: axis(labels[b], b === "success" ? {tickformat: ".0%"} : {})});
    const work = [
      plot("pareto-3d", traces("latency", "cost", "success"), {height: 560, margin: {l: 0, r: 25, t: 0, b: 22},
        scene: {xaxis: axis(labels.latency), yaxis: axis(labels.cost), zaxis: axis(labels.success, {tickformat: ".0%"}),
          camera: {eye: {x: 1.4, y: 1.5, z: 0.9}}}, legend: {orientation: "h", y: 0.02}}),
      plot("quality-latency", traces("latency", "success"), axes("latency", "success")),
      plot("quality-cost", traces("cost", "success"), axes("cost", "success")),
      plot("latency-cost", traces("latency", "cost"), axes("latency", "cost")),
    ];
    await Promise.all(work);
  });
  controls([range("max-latency", "Maximum P95 (s)", 0.5, 12, 0.1, data.limits.latency),
    range("max-cost", "Maximum USD / accepted", 0.001, 0.02, 0.0001, data.limits.cost),
    range("min-ground", "Minimum groundedness", 0.50, 1, 0.01, data.limits.groundedness),
    range("max-false", "Maximum hallucination rate", 0, 0.22, 0.005, data.limits.hallucination),
    range("min-success", "Minimum task success", 0.50, 1, 0.01, data.limits.success),
    choice("pareto-color", "Point color", [["status", "Feasibility & Pareto status"], ["groundedness", "Groundedness"],
      ["hallucination", "Hallucination rate"], ["tier", "Model tier"]], "status")], update);
  panel("pareto-3d", "Discrete configuration cloud", true, true);
  panel("quality-latency", "Quality versus latency");
  panel("quality-cost", "Quality versus cost");
  panel("latency-cost", "Latency versus cost", true);
  update();
}

function samplingPage() {
  const update = start(async () => {
    const sample = data.samples[value("size-index")];
    const iteration = Math.min(value("replication"), sample.counts.length);
    const k = sample.counts[iteration - 1];
    const [low, high] = wilson(k, sample.n);
    const estimate = k / sample.n;
    metrics([["Sample size", sample.n], ["Monte Carlo repetitions", sample.counts.length],
      ["True prevalence", percent(data.prevalence)], ["Mean estimate", percent(sample.mean)],
      ["Mean absolute error", percent(sample.mae)], ["Nominal sampling SE", percent(sample.se)],
      ["Empirical Wilson coverage", percent(sample.coverage)],
      ["Selected sample", k + " events · " + percent(estimate)],
      ["Selected Wilson 95% interval", percent(low) + " to " + percent(high)],
      ["Zero-failure upper bound", percent(sample.zero_upper)], ["Zero-failure samples", sample.zeros]]);
    byId("details").innerHTML = '<section class="panel">' + table("Repeated estimates at each sample size",
      ["N", "Mean", "Mean abs. error", "SE", "Wilson coverage", "Zero-count upper"],
      data.samples.map((row) => [row.n, percent(row.mean), percent(row.mae), percent(row.se),
        percent(row.coverage), percent(row.zero_upper)])) +
      '<p class="muted">The high-risk segment represents 10% of traffic at 16% true prevalence. General traffic ' +
      'has 1% prevalence. Risk-based samples allocate 50% to each stratum. Weighted draws use the 90/10 traffic mix.</p></section>';
    const label = selected("strata-mode");
    const stratified = [
      [sample.uniform, "Uniform random", palette.blue],
      [sample.unweighted, "Risk-based, pooled", palette.orange],
      [sample.weighted, "Risk-based, 90/10 weighted", palette.green],
    ].filter((_, i) => label === "all" || i === 0 || label === String(i));
    await Promise.all([
      plot("sample-dist", [{x: sample.uniform, type: "histogram", histnorm: "probability",
        xbins: {start: -0.0025, end: 0.27, size: Math.max(1 / sample.n, 0.005)},
        name: "Uniform estimates", marker: {color: palette.blue}}], {
        xaxis: axis("Estimated hallucination prevalence", {tickformat: ".0%",
          range: [0, Math.max(0.06, ...sample.uniform) * 1.06]}),
        yaxis: axis("Share of repetitions"), shapes: [xMarker(data.prevalence, palette.orange),
          xMarker(sample.mean, palette.green, "dot"), xMarker(estimate, palette.purple, "solid")]}),
      plot("sample-ci", [
        {x: [data.prevalence], y: ["Known truth"], type: "scatter", mode: "markers",
          name: "Truth", marker: {color: palette.orange, size: 10}},
        {x: [estimate, 0], y: ["Selected sample", "If zero observed"], type: "scatter", mode: "markers",
          name: "Wilson bounds", marker: {color: palette.blue, size: 10},
          error_x: {type: "data", symmetric: false, array: [high - estimate, sample.zero_upper],
            arrayminus: [estimate - low, 0], color: palette.blue}},
      ], {xaxis: axis("Prevalence", {tickformat: ".0%", range: [0, Math.min(1, Math.max(high, sample.zero_upper, data.prevalence) * 1.1)]})}),
      plot("sample-strata", stratified.map(([x, name, color]) => ({x, name, type: "histogram", histnorm: "probability",
        opacity: 0.60, xbins: {start: -0.0025, end: 0.33, size: 0.005}, marker: {color}})), {
        barmode: "overlay", xaxis: axis("Estimated population prevalence", {tickformat: ".0%"}),
        yaxis: axis("Share of repetitions"), shapes: [xMarker(data.prevalence, palette.ink)]}),
    ]);
  });
  controls([range("size-index", "Sample size position · 20 to 10,000", 0, 5, 1, 2),
    range("replication", "Inspect Monte Carlo repetition", 1, data.samples[0].counts.length, 1, 1),
    choice("strata-mode", "Compare sampling estimators", [["all", "All three"], ["1", "Uniform and unweighted"],
      ["2", "Uniform and weighted"]], "all")], update);
  autoplay("size-index", "Increase sample size", 540);
  panel("sample-dist", "Sampling distribution around known truth");
  panel("sample-ci", "A sample interval and the zero-failure case");
  panel("sample-strata", "Oversampling rare high-risk traffic", true);
  update();
}

function binomialQuantiles(n, p, uniforms) {
  if (p === 0 || p === 1) return uniforms.map(() => p);
  // Recurse outward from the mode so rare tails cannot underflow the whole distribution.
  const mode = Math.floor((n + 1) * p);
  const weights = new Float64Array(n + 1);
  weights[mode] = 1;
  for (let i = mode; i > 0; i--) weights[i - 1] = weights[i] * i * (1 - p) / ((n - i + 1) * p);
  for (let i = mode; i < n; i++) weights[i + 1] = weights[i] * (n - i) * p / ((i + 1) * (1 - p));
  const total = sum(weights);
  for (let i = 1; i < weights.length; i++) weights[i] += weights[i - 1];
  return uniforms.map((u) => {
    let low = 0;
    let high = n;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (weights[middle] < u * total) low = middle + 1;
      else high = middle;
    }
    return low / n;
  });
}

function evaluatorPage() {
  const update = start(async () => {
    const truth = value("true-prevalence");
    const se = value("sensitivity");
    const sp = value("specificity");
    const n = value("eval-size");
    const surfaceMetric = selected("surface-metric");
    const detected = (sensitivity, specificity) => sensitivity * truth + (1 - specificity) * (1 - truth);
    const expected = detected(se, sp);
    const found = binomialQuantiles(n, expected, data.uniforms);
    const smaller = binomialQuantiles(100, expected, data.uniforms);
    const grid = sequence(0, 1, data.quick ? 21 : 31);
    const matrix = grid.map((specificity) => grid.map((sensitivity) => detected(sensitivity, specificity)));
    const bias = matrix.map((row) => row.map((p) => p - truth));
    metrics([["Known truth", percent(truth)], ["Expected detected rate", percent(expected)],
      ["Expected bias (pp)", number((expected - truth) * 100)], ["Population false positives", percent((1 - sp) * (1 - truth))],
      ["Sample size", n], ["Monte Carlo sample mean", percent(mean(found))],
      ["Sampling SE", percent(Math.sqrt(expected * (1 - expected) / n))]]);
    byId("details").innerHTML = '<p class="legend-note">Detected rate = sensitivity × prevalence + ' +
      '(1 − specificity) × (1 − prevalence). Sample sizes draw from the same detected prevalence. ' +
      'A matched quantile bank shows variance shrinking around that expectation.</p>';
    await Promise.all([
      plot("evaluator-surface", [{type: "surface", x: grid, y: grid, z: surfaceMetric === "bias" ? bias : matrix,
        colorscale: "Viridis", colorbar: {tickformat: ".0%", len: 0.72}}, {
        type: "scatter3d", x: [se], y: [sp], z: [surfaceMetric === "bias" ? expected - truth : expected],
        mode: "markers", name: "Operating point", marker: {size: 6, color: palette.red, symbol: "diamond"},
      }], {height: 540, margin: {l: 0, r: 20, t: 0, b: 0}, scene: {
        xaxis: axis("Sensitivity"), yaxis: axis("Specificity"),
        zaxis: axis(surfaceMetric === "bias" ? "Bias" : "Expected detected prevalence", {tickformat: ".0%"}),
        camera: {eye: {x: 1.3, y: 1.5, z: 0.88}},
      }}),
      plot("evaluator-heat", [
        {x: grid, y: grid, z: bias, type: "heatmap", colorscale: "RdBu", reversescale: true, zmid: 0,
          colorbar: {tickformat: ".0%"}, hovertemplate: "Se %{x:.2f} · Sp %{y:.2f}<br>Bias %{z:.2%}<extra></extra>"},
        {x: [se], y: [sp], type: "scatter", mode: "markers", name: "Selected", marker: {color: palette.ink, size: 10}},
      ], {xaxis: axis("Sensitivity"), yaxis: axis("Specificity")}),
      plot("evaluator-sampling", [[smaller, "N = 100"], [found, "Selected N = " + n]].map(([x, label], i) => ({
        x, name: label, type: "histogram", histnorm: "probability", opacity: 0.65,
        xbins: {start: -0.005, end: 1.005, size: 0.01}, marker: {color: colors[i]},
      })), {barmode: "overlay", xaxis: axis("Detected prevalence", {tickformat: ".0%",
        range: [Math.max(0, Math.min(truth, expected, ...smaller, ...found) - 0.025),
          Math.min(1.03, Math.max(truth, expected, ...smaller, ...found) + 0.025)]}),
        yaxis: axis("Share of repetitions"), shapes: [xMarker(truth, palette.green), xMarker(expected, palette.red)]}),
    ]);
  });
  controls([range("true-prevalence", "True hallucination prevalence", 0, 0.5, 0.005, 0.02),
    range("sensitivity", "Evaluator sensitivity", 0, 1, 0.01, 0.90),
    range("specificity", "Evaluator specificity", 0, 1, 0.005, 0.95),
    range("eval-size", "Evaluation sample size", 100, 10_000, 100, 1_000),
    choice("surface-metric", "Surface metric", [["detected", "Expected detected prevalence"], ["bias", "Detection bias"]], "detected")], update);
  panel("evaluator-surface", "Sensitivity × specificity response surface", true, true);
  panel("evaluator-heat", "Detected minus true prevalence");
  panel("evaluator-sampling", "Sampling variance shrinks around a biased expectation");
  update();
}

const charts = {groundedness: groundednessPage, toxicity: toxicityPage, latency: latencyPage, streaming: streamingPage,
  context: contextPage, cost: costPage, pareto: paretoPage, sampling: samplingPage, evaluator: evaluatorPage};
charts[data.experiment]();
