// Store replenishment page: calls GET /model-info and POST /predict and draws the answer.
// Plain JavaScript, no libraries. Everything shown comes from the API's JSON.

const form = document.getElementById("order-form");
const submitButton = document.getElementById("submit-btn");
const formError = document.getElementById("form-error");
const results = document.getElementById("results");
const SVG_NS = "http://www.w3.org/2000/svg";

function formatNumber(value, digits = 1) {
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}

function setText(id, text) {
  document.getElementById(id).textContent = text;
}

// ---------- model info (header + footer) ----------

async function loadModelInfo() {
  const status = document.getElementById("m-status");
  try {
    const response = await fetch("/model-info");
    if (!response.ok) throw new Error("model not ready");
    const info = await response.json();

    setText("m-version", "v" + info.model_version);
    setText("m-error", formatNumber(info.test_metrics.smape) + "%");
    status.querySelector(".dot").className = "dot live";
    status.querySelector("span:last-child").textContent = "Live";
    document.getElementById("m-error").title =
      "Test SMAPE. The naive 7-day average scores " + formatNumber(info.baseline_test_metrics.smape) + "%.";

    // the first day the model has history for
    field("start_date").value = info.history_as_of_date;

    setText("provenance",
      "Served model: " + info.model_type + ", registry version " + info.model_version +
      " · test SMAPE " + formatNumber(info.test_metrics.smape) + "% (baseline " +
      formatNumber(info.baseline_test_metrics.smape) + "%)" +
      " · trained " + info.trained_at.slice(0, 10) +
      " · data " + info.data_version_md5.slice(0, 8) +
      " · API code " + info.api_git_commit +
      " · features from " + info.feature_source.replace("_", " "));
    return true;
  } catch (error) {
    status.querySelector(".dot").className = "dot down";
    status.querySelector("span:last-child").textContent = "Not ready";
    setText("provenance", "The model is not loaded yet. Try again in a moment.");
    return false;
  }
}

// ---------- form ----------

// look inputs up by name ("form.elements.item" would be a built-in method, not our input)
function field(name) {
  return form.querySelector('[name="' + name + '"]');
}

function readForm() {
  const value = (name) => field(name).value;
  return {
    store: parseInt(value("store"), 10),
    item: parseInt(value("item"), 10),
    start_date: value("start_date"),
    horizon_days: parseInt(value("horizon_days"), 10),
    current_stock: Number(value("current_stock")),
    lead_time_days: parseInt(value("lead_time_days"), 10),
  };
}

function showError(message) {
  formError.textContent = message;
  formError.hidden = false;
}

async function requestForecast(event) {
  if (event) event.preventDefault();
  formError.hidden = true;
  const params = readForm();

  if (params.lead_time_days > params.horizon_days) {
    showError("Supplier lead time can't be longer than the days to forecast. Forecast at least " +
      params.lead_time_days + " days.");
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Forecasting…";
  results.setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    const data = await response.json();
    if (!response.ok) {
      // the API explains what is wrong, e.g. "unknown store/item combination: 12/1"
      const message = data.error || "The forecast could not be made.";
      showError(message.charAt(0).toUpperCase() + message.slice(1) + ".");
      return;
    }
    render(data, params);
  } catch (error) {
    showError("The forecast service did not respond. Check that the API is running and try again.");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Forecast demand";
    results.setAttribute("aria-busy", "false");
  }
}

// ---------- results ----------

function render(data, params) {
  document.getElementById("empty-state").hidden = true;
  document.getElementById("result-body").hidden = false;
  renderTag(data, params);
  renderRunway(data.inventory);
  renderChart(data.forecast, params.lead_time_days);
  renderTable(data.forecast);
}

function renderTag(data, params) {
  const inv = data.inventory;
  const tag = document.getElementById("tag");
  setText("tag-eyebrow", "Store " + data.store + " · Item " + data.item +
    " · lead time " + params.lead_time_days + (params.lead_time_days === 1 ? " day" : " days"));

  const stock = formatNumber(inv.current_stock, 0);
  const reorderPoint = formatNumber(inv.reorder_point, 0);
  const demand = formatNumber(inv.lead_time_demand, 0);
  const safety = formatNumber(inv.safety_stock, 0);

  if (inv.should_reorder) {
    const units = inv.recommended_order_quantity;
    tag.classList.remove("calm");
    setText("tag-headline", "Order " + units + (units === 1 ? " unit" : " units"));
    setText("tag-reason", "Units on hand (" + stock + ") are below the reorder point (" + reorderPoint +
      "): expected sales during the lead time (" + demand + ") plus safety stock (" + safety + ").");
  } else {
    tag.classList.add("calm");
    setText("tag-headline", "No order needed");
    setText("tag-reason", "Units on hand (" + stock + ") cover the reorder point (" + reorderPoint +
      "): expected sales during the lead time (" + demand + ") plus safety stock (" + safety + ").");
  }
}

function renderRunway(inv) {
  const runway = document.getElementById("runway");
  runway.replaceChildren();
  const scaleMax = Math.max(inv.current_stock, inv.reorder_point) * 1.12 || 1;
  const pct = (value) => (value / scaleMax) * 100;

  function addSegment(className, start, width) {
    const seg = document.createElement("div");
    seg.className = "seg " + className;
    seg.style.left = pct(start) + "%";
    seg.style.width = "calc(" + pct(width) + "% - 2px)";   // 2px gap between the two segments
    runway.appendChild(seg);
  }
  function addMarker(className, value, label) {
    const marker = document.createElement("div");
    marker.className = "marker " + className;
    // keep labels inside the panel when a marker sits near either end
    if (pct(value) > 78) marker.classList.add("edge-right");
    if (pct(value) < 12) marker.classList.add("edge-left");
    marker.style.left = pct(value) + "%";
    const text = document.createElement("span");
    text.textContent = label;
    marker.appendChild(text);
    runway.appendChild(marker);
  }

  addSegment("seg-demand", 0, inv.lead_time_demand);
  addSegment("seg-safety", inv.lead_time_demand, inv.safety_stock);
  addMarker("stock", inv.current_stock, "On hand " + formatNumber(inv.current_stock, 0));
  addMarker("rop", inv.reorder_point, "Reorder point " + formatNumber(inv.reorder_point, 0));
  runway.setAttribute("aria-label",
    "Expected sales during the lead time " + formatNumber(inv.lead_time_demand) +
    ", plus safety stock " + formatNumber(inv.safety_stock) +
    ", gives a reorder point of " + formatNumber(inv.reorder_point) +
    ". Units on hand: " + formatNumber(inv.current_stock, 0) + ".");

  const key = document.getElementById("runway-key");
  key.replaceChildren();
  const items = [
    ["demand", "Expected sales during lead time", inv.lead_time_demand],
    ["safety", "Safety stock (95% service level)", inv.safety_stock],
    ["line", "Units on hand", inv.current_stock],
  ];
  for (const [swatch, label, value] of items) {
    const li = document.createElement("li");
    const box = document.createElement("span");
    box.className = "swatch " + swatch;
    const number = document.createElement("b");
    number.textContent = formatNumber(value);
    li.append(box, label + " ", number);
    key.appendChild(li);
  }
}

// "nice" axis step so gridlines land on round numbers (1, 2, 5, 10, 20, ...)
function niceStep(maxValue) {
  const raw = maxValue / 4;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / power;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * power;
}

function svg(tag, attributes, parent) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  if (parent) parent.appendChild(el);
  return el;
}

// bar with rounded top corners, flat on the baseline
function barPath(x, y, width, height) {
  const r = Math.min(4, width / 2, height);
  return "M" + x + "," + (y + height) +
    "V" + (y + r) + "Q" + x + "," + y + " " + (x + r) + "," + y +
    "H" + (x + width - r) + "Q" + (x + width) + "," + y + " " + (x + width) + "," + (y + r) +
    "V" + (y + height) + "Z";
}

function renderChart(forecast, leadTimeDays) {
  const chart = document.getElementById("chart");
  const tooltip = document.getElementById("tooltip");
  chart.replaceChildren();

  const width = 680, height = 250;
  const margin = { top: 28, right: 8, bottom: 34, left: 40 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  chart.setAttribute("viewBox", "0 0 " + width + " " + height);

  const values = forecast.map((day) => day.predicted_sales);
  const peak = Math.max(...values, 1);
  const step = niceStep(peak);
  const yMax = Math.ceil(peak / step) * step;
  const y = (value) => margin.top + innerH - (value / yMax) * innerH;
  const band = innerW / forecast.length;
  const barWidth = Math.min(30, band - 2);       // at least a 2px gap between bars

  // shaded supplier lead time window
  const lead = svg("g", {}, chart);
  svg("rect", { class: "lead-band", x: margin.left, y: margin.top - 18,
    width: band * leadTimeDays, height: innerH + 18 }, lead);
  svg("text", { class: "lead-label", x: margin.left + 6, y: margin.top - 6 }, lead).textContent = "Lead time";

  // recessive grid + y labels
  const grid = svg("g", { class: "grid axis" }, chart);
  for (let value = 0; value <= yMax; value += step) {
    svg("line", { x1: margin.left, x2: width - margin.right, y1: y(value), y2: y(value) }, grid);
    svg("text", { x: margin.left - 8, y: y(value) + 4, "text-anchor": "end" }, grid).textContent = value;
  }

  const labelEvery = forecast.length > 14 ? 2 : 1;
  const bars = svg("g", {}, chart);
  forecast.forEach((day, i) => {
    const date = new Date(day.date + "T00:00:00");
    const x = margin.left + i * band + (band - barWidth) / 2;
    const top = y(day.predicted_sales);
    const bar = svg("path", { class: "bar", d: barPath(x, top, barWidth, margin.top + innerH - top) }, bars);
    bar.style.animationDelay = (i * 20) + "ms";

    if (i % labelEvery === 0) {
      const axis = svg("text", { x: x + barWidth / 2, y: height - 16, "text-anchor": "middle" }, chart);
      axis.setAttribute("class", "axis");
      axis.textContent = date.toLocaleDateString(undefined, { weekday: "short" });
      const dayNumber = svg("text", { x: x + barWidth / 2, y: height - 3, "text-anchor": "middle" }, chart);
      dayNumber.setAttribute("class", "axis");
      dayNumber.textContent = date.getDate();
    }

    // selective label: only the busiest day gets its number
    if (day.predicted_sales === peak) {
      svg("text", { class: "peak-label", x: x + barWidth / 2, y: top - 6, "text-anchor": "middle" }, chart)
        .textContent = formatNumber(day.predicted_sales);
    }

    // invisible hit area (bigger than the bar) for hover and keyboard focus
    const label = date.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" }) +
      ": " + formatNumber(day.predicted_sales) + " units";
    const hit = svg("rect", { class: "bar-hit", x: margin.left + i * band, y: margin.top,
      width: band, height: innerH, tabindex: "0", "aria-label": label }, chart);
    const show = () => {
      bars.querySelectorAll(".bar").forEach((b, j) => b.classList.toggle("dim", j !== i));
      const box = chart.getBoundingClientRect();
      tooltip.textContent = label;
      tooltip.style.left = ((x + barWidth / 2) / width) * box.width + "px";
      tooltip.style.top = (top / height) * box.height + "px";
      tooltip.hidden = false;
    };
    const hide = () => {
      bars.querySelectorAll(".bar").forEach((b) => b.classList.remove("dim"));
      tooltip.hidden = true;
    };
    hit.addEventListener("mouseenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("mouseleave", hide);
    hit.addEventListener("blur", hide);
  });

  const total = values.reduce((sum, v) => sum + v, 0);
  setText("chart-note", "Total over " + forecast.length + " days: " + formatNumber(total, 0) + " units");
  setText("chart-desc", "Bar chart of expected daily sales for " + forecast.length +
    " days, from " + formatNumber(Math.min(...values)) + " to " + formatNumber(peak) + " units per day.");
}

function renderTable(forecast) {
  const body = document.getElementById("table-body");
  body.replaceChildren();
  for (const day of forecast) {
    const row = document.createElement("tr");
    const date = document.createElement("td");
    date.textContent = day.date;
    const value = document.createElement("td");
    value.textContent = formatNumber(day.predicted_sales, 2);
    row.append(date, value);
    body.appendChild(row);
  }
}

// ---------- start ----------

form.addEventListener("submit", requestForecast);
loadModelInfo().then((ready) => {
  if (ready) requestForecast();   // show an example right away (store 1, item 1)
});
