"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("chart-form");
const upload = byId("chart");
const chartType = byId("chart-type");
const preview = byId("preview");
const controls = [upload, chartType, byId("analyze"), byId("try-example")];
let previewUrl = null;
let csv = null;

function showText(id, text) {
  const element = byId(id);
  element.textContent = text;
  element.hidden = !text;
}

function clearResult() {
  csv = null;
  byId("status").textContent = "";
  byId("error").textContent = "";
  byId("output").hidden = true;
  byId("result-badge").hidden = true;
  byId("empty").hidden = false;
  byId("empty").textContent = "Analyze the chart to see its description and data.";
}

function showPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  const file = upload.files[0];
  if (file) previewUrl = URL.createObjectURL(file);
  preview.hidden = false;
  byId("preview-unavailable").hidden = true;
  preview.src = previewUrl ?? preview.dataset.example;
  preview.alt = file
    ? "Uploaded chart. Its description and values appear in the results."
    : "Monthly orders chart. Its description and values appear in the results.";
  byId("preview-label").textContent = file ? file.name : "Monthly orders";
  byId("example-badge").hidden = Boolean(file);
}

function renderResult(result) {
  showText("takeaway", result.takeaway);
  showText("description", result.description);
  showText("uncertainty", result.uncertainty);
  showText("observation", result.observation);
  showText("model-note", result.model_note);
  showText("notes", result.notes.join(" "));

  byId("column-headings").replaceChildren(...result.columns.map((column) => {
    const header = document.createElement("th");
    header.scope = "col";
    header.textContent = column;
    if (column === "Value") header.className = "numeric";
    return header;
  }));
  byId("data-rows").replaceChildren(...result.rows.map((record) => {
    const row = document.createElement("tr");
    result.columns.forEach((column, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      if (column === "Value") cell.className = "numeric";
      if (column === "Readability") cell.className = "readability";
      cell.textContent = record[column];
      row.append(cell);
    });
    return row;
  }));

  csv = result.csv;
  byId("empty").hidden = true;
  byId("output").hidden = false;
  byId("result-badge").hidden = !result.example;
}

preview.addEventListener("error", () => {
  preview.hidden = true;
  byId("preview-unavailable").hidden = false;
});
upload.addEventListener("change", () => {
  clearResult();
  showPreview();
});
chartType.addEventListener("change", clearResult);
byId("try-example").addEventListener("click", () => {
  upload.value = "";
  chartType.value = "Bar/column";
  showPreview();
  form.requestSubmit();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearResult();
  const payload = new FormData();
  payload.set("chart_type", chartType.value);
  if (upload.files.length) {
    payload.set("chart", upload.files[0]);
  } else {
    payload.set("example", "1");
  }
  controls.forEach((control) => { control.disabled = true; });
  byId("results").setAttribute("aria-busy", "true");
  byId("status").textContent = "Analyzing chart. The first model run may take a few minutes.";
  try {
    const response = await fetch("/analyze", { method: "POST", body: payload });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      showText("error", result.error || "The chart could not be analyzed. Try again.");
      return;
    }
    renderResult(result);
  } catch {
    showText("error", "Could not reach the analysis server. Check that the local app is running and try again.");
  } finally {
    controls.forEach((control) => { control.disabled = false; });
    byId("results").setAttribute("aria-busy", "false");
    byId("status").textContent = csv ? "Analysis complete." : "";
  }
});

byId("download").addEventListener("click", () => {
  if (csv === null) return;
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "chart-to-text.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
