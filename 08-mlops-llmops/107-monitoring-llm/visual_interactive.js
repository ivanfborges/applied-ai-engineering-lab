/* Shared offline chart controls. Numeric functions mirror the Python definitions. */
const data = JSON.parse(document.getElementById("lab-data").textContent);
const byId = (id) => document.getElementById(id);
const palette = {
  blue: "#1c6ca5", orange: "#b75c13", green: "#18795e", purple: "#7557ad",
  ink: "#142844", slate: "#506882", grey: "#9babb9", red: "#b23248",
};
const colors = [palette.blue, palette.orange, palette.green, palette.purple, palette.slate, "#287e88"];
const formatter = new Intl.NumberFormat("en-US", {maximumFractionDigits: 3});
const number = (value) => value == null || !Number.isFinite(value) ? "n/a" : formatter.format(value);
const percent = (value) => value == null || !Number.isFinite(value) ? "n/a" : (value * 100).toFixed(2) + "%";
const dollars = (value) => value == null || !Number.isFinite(value) ? "n/a" : "$" + value.toFixed(6);
const sum = (values) => values.reduce((total, value) => total + value, 0);
const ratio = (count, total) => total ? count / total : null;
const mean = (values) => ratio(sum(values), values.length);
const sequence = (start, stop, count) => Array.from({length: count}, (_, i) => start + (stop - start) * i / (count - 1));
const sorted = (values) => values.slice().sort((a, b) => a - b);
const rank = (values, p) => values.length ? values[Math.ceil(values.length * p) - 1] : null;
const chartConfig = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"]};
const htmlEscape = (text) => String(text).replace(/[&<>"']/g, (letter) => (
  {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[letter]
));
const axis = (title, more = {}) => ({title: {text: title}, automargin: true, ...more});
const line = (x, y, name, color, more = {}) => ({
  x, y, name, type: "scatter", mode: "lines", line: {color, width: 2.4}, ...more,
});

function range(id, label, min, max, step, value) {
  return {id, label, min, max, step, value, type: "range"};
}

function choice(id, label, options, value) {
  return {id, label, options, value, type: "select"};
}

function toggle(id, label, value) {
  return {id, label, value, type: "checkbox"};
}

function controls(specs, change) {
  for (const spec of specs) {
    const label = document.createElement("label");
    label.className = "field" + (spec.type === "checkbox" ? " tick" : "");
    label.htmlFor = spec.id;
    label.append(document.createTextNode(spec.label));
    const input = document.createElement(spec.type === "select" ? "select" : "input");
    input.id = spec.id;
    if (spec.type === "select") {
      for (const choice of spec.options) {
        input.add(new Option(Array.isArray(choice) ? choice[1] : choice, Array.isArray(choice) ? choice[0] : choice));
      }
      input.value = String(spec.value);
    } else {
      input.type = spec.type;
      if (spec.type === "checkbox") {
        input.checked = spec.value;
      } else {
        Object.assign(input, {min: spec.min, max: spec.max, step: spec.step, value: spec.value});
        const output = document.createElement("output");
        output.htmlFor = spec.id;
        output.value = input.value;
        label.append(output);
        input.addEventListener("input", () => { output.value = input.value; });
      }
    }
    label.append(input);
    input.addEventListener(spec.type === "range" ? "input" : "change", change);
    byId("controls").append(label);
  }
}

function setRange(id, position) {
  const input = byId(id);
  input.value = position;
  input.dispatchEvent(new Event("input"));
}

const value = (id) => Number(byId(id).value);
const selected = (id) => byId(id).value;
const enabled = (id) => byId(id).checked;

function actions(label, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", onClick);
  byId("controls").append(button);
  return button;
}

function metrics(entries) {
  byId("metrics").innerHTML = entries.map(([label, value]) => (
    "<div><dt>" + htmlEscape(label) + "</dt><dd>" + htmlEscape(value) + "</dd></div>"
  )).join("");
}

function table(caption, headers, rows) {
  const cells = (values, tag) => values.map((value) => "<" + tag + ">" + htmlEscape(value) + "</" + tag + ">").join("");
  return '<div class="table-wrap"><table><caption>' + htmlEscape(caption) + "</caption><thead><tr>" +
    cells(headers, "th") + "</tr></thead><tbody>" + rows.map((values) => "<tr>" + cells(values, "td") + "</tr>").join("") +
    "</tbody></table></div>";
}

function panel(id, title, wide = false, large = false) {
  const section = document.createElement("section");
  section.className = "panel" + (wide ? " wide" : "");
  const heading = document.createElement("h2");
  heading.textContent = title;
  const chart = document.createElement("div");
  chart.className = "chart" + (large ? " large" : "");
  chart.id = id;
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", title);
  section.append(heading, chart);
  byId("plots").append(section);
}

function plot(id, traces, layout = {}) {
  return Plotly.react(byId(id), traces, {
    font: {family: "system-ui, sans-serif", size: 12, color: palette.ink},
    margin: {l: 58, r: 20, t: 16, b: 48}, height: 335,
    colorway: colors, paper_bgcolor: "#fff", plot_bgcolor: "#f6f9fc",
    hovermode: "closest", uirevision: id, legend: {orientation: "h", y: -0.24},
    ...layout,
  }, chartConfig);
}

function xMarker(x, color, dash = "dash") {
  return {type: "line", x0: x, x1: x, y0: 0, y1: 1, yref: "paper", line: {color, dash, width: 2}};
}

function yMarker(y, color) {
  return {type: "line", x0: 0, x1: 1, xref: "paper", y0: y, y1: y, line: {color, dash: "dash", width: 1.5}};
}

function autoplay(id, label, delay = 470) {
  let timer;
  const button = actions(label, () => {
    if (timer) {
      clearInterval(timer);
      timer = undefined;
      button.textContent = label;
      return;
    }
    const slider = byId(id);
    const step = Number(slider.step);
    setRange(id, Number(slider.min));
    button.textContent = "Pause";
    timer = setInterval(() => {
      const next = Number(slider.value) + step;
      if (next > Number(slider.max) + 1e-8) {
        clearInterval(timer);
        timer = undefined;
        button.textContent = label;
      } else {
        setRange(id, next);
      }
    }, delay);
  });
}

function start(render) {
  let pending = false;
  let dirty = false;
  async function update() {
    if (pending) {
      dirty = true;
      return;
    }
    pending = true;
    try {
      await render();
      byId("status").textContent = "Local synthetic run · seed " + data.seed;
      document.body.dataset.ready = "true";
    } catch (error) {
      byId("status").textContent = "Chart error: " + error.message;
      document.body.dataset.ready = "error";
      console.error(error);
    } finally {
      pending = false;
      if (dirty) {
        dirty = false;
        window.requestAnimationFrame(update);
      }
    }
  }
  return () => window.requestAnimationFrame(update);
}

function wilson(k, n) {
  const z = 1.959963984540054;
  const p = k / n;
  const denominator = 1 + z * z / n;
  const center = (p + z * z / (2 * n)) / denominator;
  const width = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator;
  return [k === 0 ? 0 : center - width, k === n ? 1 : center + width];
}

const tokenCost = (input, output, pIn, pOut) => (input * pIn + output * pOut) / 1e6;
