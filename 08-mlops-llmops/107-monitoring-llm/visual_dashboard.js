/* Live request-level replay. The same latent bank feeds the Python CSV and this page. */
function simulate(bank, interventions, reviewRate, delay) {
  const phases = bank.phases;
  const onset = phases["Incident begins"];
  const rollback = phases.Rollback;
  const mitigation = phases.Mitigation;
  return bank.cohorts.map((cohort, window) => {
    const candidate = phases["Candidate live"] <= window && window < rollback;
    const evaluator = interventions.evaluator && phases["Evaluator switch"] <= window && window < rollback;
    const pressure = window < onset || window >= rollback ? 0 :
      window >= mitigation ? 0.4 : Math.min(1, 0.6 + 0.15 * (window - onset));
    const support = 0.94 - 0.20 * pressure * interventions.retrieval;
    const prevalence = 0.022 + 0.090 * pressure * interventions.stale_sources;
    const provider = interventions.provider * pressure;
    const context = interventions.context * pressure;
    return cohort.map(([z, transport, tail, length, truth, toxicity, success, select, jitter, judge, tokens, ...claims], index) => {
      const outcome = transport < 0.006 ? "timeout" : transport < 0.016 ? "failed" : "success";
      const delivered = outcome === "success";
      const elapsed = outcome === "timeout" ? 9 : Math.min(8.9,
        1.25 * Math.exp(0.35 * z) + 0.20 * provider + (tail < 0.09 ? 5.5 * provider : 0));
      const input = 1300 + Math.floor(900 * tokens) + Math.floor(2800 * context);
      const output = delivered ? 120 + Math.floor(180 * length) : 0;
      const hallucination = truth < prevalence;
      const toxic = toxicity < 0.014;
      const accepted = delivered && !hallucination && !toxic && success < 0.965 - 0.13 * pressure * interventions.retrieval;
      const reviewed = delivered && select < reviewRate;
      const ready = reviewed ? window + delay + Math.floor(3 * jitter) : null;
      const flag = judge < (hallucination ? 0.90 : evaluator ? 0.06 : 0.005);
      const count = 2 + Math.floor(4 * length);
      const identifier = String(window).padStart(3, "0") + "-" + String(index).padStart(4, "0");
      return {
        request: "req-" + identifier, trace: "trace-" + identifier, deployment: candidate ? "candidate" : "stable",
        evaluator: evaluator ? "v2" : "v1", elapsed, input, output, outcome, accepted,
        cost: tokenCost(input, output, 0.5, 2), count, supported: claims.slice(0, count).filter((u) => u < support).length,
        hallucination, toxic, ready, flag,
      };
    });
  });
}

function aggregate(cohorts, policy) {
  const values = cohorts.map((batch, minute) => {
    const recent = cohorts.slice(Math.max(0, minute - policy.window + 1), minute + 1).flat();
    const delivered = recent.filter((event) => event.outcome === "success");
    const reviewed = delivered.filter((event) => event.ready !== null && event.ready <= minute);
    const percentiles = sorted(recent.map((event) => event.elapsed));
    const accepted = sum(recent.map((event) => event.accepted));
    const total = sum(recent.map((event) => event.cost));
    const grounding = (events) => ratio(sum(events.map((event) => event.supported)), sum(events.map((event) => event.count)));
    return {
      minute, volume: batch.length, n: recent.length, delivered_n: delivered.length, review_n: reviewed.length,
      api: ratio(delivered.length, recent.length), acceptance: ratio(accepted, recent.length),
      ground: grounding(reviewed), flags: ratio(sum(reviewed.map((event) => event.flag)), reviewed.length),
      toxic: ratio(sum(reviewed.map((event) => event.toxic)), reviewed.length), true_ground: grounding(delivered),
      true_false: ratio(sum(delivered.map((event) => event.hallucination)), delivered.length),
      true_toxic: ratio(sum(delivered.map((event) => event.toxic)), delivered.length),
      p50: rank(percentiles, 0.5), p95: rank(percentiles, 0.95), p99: rank(percentiles, 0.99),
      latency_good: ratio(delivered.filter((event) => event.elapsed <= policy.p95_slo).length, recent.length),
      in_tokens: sum(recent.map((event) => event.input)), out_tokens: sum(recent.map((event) => event.output)),
      total_cost: total, cost_success: ratio(total, accepted), coverage: ratio(reviewed.length, delivered.length),
    };
  });
  const rules = [
    ["P95", "p95", "n", policy.p95_slo, true],
    ["Task acceptance", "acceptance", "n", policy.acceptance_slo, false],
    ["Groundedness", "ground", "review_n", policy.grounding_slo, false],
    ["Evaluator flags", "flags", "review_n", policy.flagged_slo, true],
  ];
  const alerts = [];
  for (const [metric, field, denominator, limit, maximum] of rules) {
    let consecutive = 0;
    let active = false;
    for (const row of values) {
      const breach = row[denominator] < policy.min_sample || row[field] == null ? null :
        maximum ? row[field] > limit : row[field] < limit;
      if (breach == null || breach === active) {
        consecutive = 0;
        continue;
      }
      consecutive += 1;
      if (consecutive >= (active ? policy.recovery : policy.persistence)) {
        active = !active;
        consecutive = 0;
        alerts.push({minute: row.minute, metric, state: active ? "opened" : "recovered"});
      }
    }
  }
  return {values, alerts: alerts.sort((a, b) => a.minute - b.minute)};
}

function monitoringPage() {
  let cacheKey;
  let cache;
  const finalMinute = data.bank.cohorts.length - 1;
  const update = start(async () => {
    const policy = Object.fromEntries(Object.keys(data.policy).map((key) => [key, value(key)]));
    const interventions = Object.fromEntries(["retrieval", "stale_sources", "context", "provider", "evaluator"]
      .map((name) => [name, enabled("incident-" + name)]));
    const sample = value("review-rate");
    const delay = value("review-delay");
    const checksum = JSON.stringify([policy, interventions, sample, delay]);
    if (checksum !== cacheKey) {
      const cohorts = simulate(data.bank, interventions, sample, delay);
      cache = {...aggregate(cohorts, policy), cohorts};
      cacheKey = checksum;
    }
    const clock = value("monitor-clock");
    const visible = cache.values.slice(0, clock + 1);
    const row = visible.at(-1);
    const alerts = cache.alerts.filter((alert) => alert.minute <= clock);
    const open = new Map(alerts.map((alert) => [alert.metric, alert.state]));
    const active = [...open.values()].filter((state) => state === "opened").length;
    const scene = Object.entries(data.bank.phases).filter(([, minute]) => minute <= clock).at(-1);
    metrics([["As of window", clock], ["Latest scheduled event", scene ? scene[0] : "Stable baseline"],
      ["Active alerts", active], ["Current requests", row.volume], ["Rolling requests", row.n],
      ["Available reviews", row.review_n + " / " + row.delivered_n], ["Coverage", percent(row.coverage)],
      ["Observed flags", percent(row.flags)], ["P95 · s", number(row.p95)], ["USD / accepted", dollars(row.cost_success)]]);
    const events = Object.entries(data.bank.phases).filter(([label]) => label !== "Evaluator switch" || interventions.evaluator);
    const chips = events.map(([label, minute]) => ({label, minute, state: ""})).concat(alerts.map((alert) => ({
      label: alert.metric + " " + alert.state, minute: alert.minute, state: alert.state === "opened" ? "alert" : "recovered",
    }))).sort((a, b) => a.minute - b.minute);
    const batch = cache.cohorts[clock];
    const event = batch.find((event) => event.ready != null) ?? batch[0];
    const review = event.ready == null ? (event.outcome === "success" ? "unsampled" : "no reply") :
      event.ready > clock ? "pending until window " + event.ready : "available";
    byId("details").innerHTML = '<section class="panel"><h2>Incident timeline</h2><div class="events">' +
      chips.map((chip) => '<button type="button" data-jump="' + chip.minute + '" class="event ' + chip.state + '">' +
        chip.minute + ' · ' + htmlEscape(chip.label) + "</button>").join("") +
      '</div><p class="muted">Buttons jump to a simulated minute. Orange labels mark opened alerts. ' +
      'Green labels mark recovery. Dashboards use pooled counts from the selected serving windows and ' +
      'reviews available as of each indicated time.</p>' +
      table("Trace join example from the selected serving cohort", ["Request ID", "Trace ID", "Deployment", "Evaluator", "Review state"],
        [[event.request, event.trace, event.deployment, event.evaluator, review]]) + "</section>";
    for (const button of byId("details").querySelectorAll("[data-jump]")) {
      button.addEventListener("click", () => setRange("monitor-clock", Number(button.dataset.jump)));
    }
    const xs = visible.map((data) => data.minute);
    const oracle = enabled("oracle");
    const observed = (field, label, color, dash = "solid") => line(xs, visible.map((item) => item[field]), label, color,
      {line: {color, dash, width: 2.1}, connectgaps: false});
    const markerLines = events.map(([label, minute]) => xMarker(minute,
      label === "Rollback" ? palette.green : label === "Evaluator switch" ? palette.purple : "#b8c6d4", "dot"));
    markerLines.push(xMarker(clock, palette.ink, "solid"));
    const config = (y, tickformat, threshold = null, limits = {}) => ({
      xaxis: axis("Serving time window", {range: [0, finalMinute + 0.4]}),
      yaxis: axis(y, {tickformat, ...limits}), shapes: threshold == null ? markerLines : [...markerLines, yMarker(threshold, palette.red)],
      legend: {orientation: "h", y: -0.28},
    });
    await Promise.all([
      plot("monitor-volume", [observed("volume", "Current-window traffic", palette.blue),
        observed("n", "Total rolling requests", palette.purple)], config("Requests", ",")),
      plot("monitor-outcome", [observed("api", "API success", palette.blue),
        observed("acceptance", "Accepted tasks", palette.green), observed("latency_good", "Successful within latency objective", palette.orange)],
      config("Fraction of incoming tasks", ".0%", policy.acceptance_slo, {range: [0.6, 1.015]})),
      plot("monitor-ground", [observed("ground", "Groundedness · available", palette.blue),
        ...(oracle ? [observed("true_ground", "Full synthetic grounding", palette.green, "dash")] : [])],
      config("Claim-weighted groundedness", ".0%", policy.grounding_slo, {range: [0.55, 1.02]})),
      plot("monitor-factual", [observed("flags", "Evaluator flags · available", palette.orange),
        ...(oracle ? [observed("true_false", "Full synthetic false replies", palette.purple, "dash")] : [])],
      config("Fraction of delivered replies in scope", ".0%", policy.flagged_slo)),
      plot("monitor-toxic", [observed("toxic", "Toxicity · available", palette.red),
        ...(oracle ? [observed("true_toxic", "Full synthetic toxicity", palette.purple, "dash")] : []),
        observed("coverage", "Available review coverage", palette.blue)], config("Delivery-based rates", ".0%")),
      plot("monitor-latency", [observed("p50", "P50", palette.green), observed("p95", "P95", palette.orange),
        observed("p99", "P99", palette.purple)], config("Elapsed seconds", ".1f", policy.p95_slo)),
      plot("monitor-tokens", [observed("in_tokens", "Billed input tokens", palette.blue),
        observed("out_tokens", "Billed output tokens", palette.orange)], config("Rolling total tokens", "~s")),
      plot("monitor-cost", [observed("total_cost", "Total inference USD", palette.blue),
        {...observed("cost_success", "USD per accepted task", palette.orange), yaxis: "y2"}],
      {...config("Rolling total USD", ".2f"), margin: {l: 65, r: 76, t: 15, b: 62},
        yaxis2: axis("USD per accepted task", {overlaying: "y", side: "right", tickformat: ".4f"})}),
    ]);
  });
  controls([
    range("monitor-clock", "Replay as of serving window", 0, finalMinute, 1, finalMinute),
    range("window", "Rolling windows", 1, 16, 1, data.policy.window),
    range("review-rate", "Semantic review probability", 0, 1, 0.05, 0.30),
    range("review-delay", "Minimum review delay (windows)", 0, 12, 1, 4),
    range("min_sample", "Minimum observations per alert", 1, 250, 1, data.policy.min_sample),
    range("persistence", "Consecutive breaches to open", 1, 8, 1, data.policy.persistence),
    range("recovery", "Consecutive passes to recover", 1, 8, 1, data.policy.recovery),
    range("p95_slo", "Maximum P95 (s)", 1, 9, 0.1, data.policy.p95_slo),
    range("grounding_slo", "Minimum groundedness", 0.5, 1, 0.01, data.policy.grounding_slo),
    range("flagged_slo", "Maximum evaluator flag rate", 0, 0.30, 0.005, data.policy.flagged_slo),
    range("acceptance_slo", "Minimum task acceptance", 0.5, 1, 0.01, data.policy.acceptance_slo),
    toggle("incident-retrieval", "Retrieval regression", true), toggle("incident-stale_sources", "Stale sources", true),
    toggle("incident-context", "Context inflation", true), toggle("incident-provider", "Provider latency", true),
    toggle("incident-evaluator", "Evaluator version switch", true), toggle("oracle", "Overlay simulator truth", true),
  ], update);
  autoplay("monitor-clock", "Play incident replay", 370);
  panel("monitor-volume", "Traffic and rolling exposure");
  panel("monitor-outcome", "Transport, delivery deadline and task outcomes");
  panel("monitor-ground", "Grounding on available reviews");
  panel("monitor-factual", "Detected rate and latent factual errors");
  panel("monitor-toxic", "Toxicity and evaluation coverage");
  panel("monitor-latency", "Latency tails and SLO threshold");
  panel("monitor-tokens", "Input and output token accounting");
  panel("monitor-cost", "Spend and cost per accepted task");
  update();
}

monitoringPage();
