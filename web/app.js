"use strict";

const form = document.querySelector("#predict-form");
const button = form.querySelector("button");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const rows = document.querySelector("#rows");
const token = document.querySelector('[name="rs-token"]').content;
const numeric = value => typeof value === "number" ? value.toFixed(3) : "—";
const labels = {predicted: "In domain", review_required: "Review", invalid: "Invalid"};

form.addEventListener("submit", async event => {
  event.preventDefault();
  const file = form.elements.input.files[0];
  if (!file) return;
  button.disabled = true;
  results.hidden = true;
  status.textContent = "Scoring molecules…";
  status.classList.remove("error");
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-RS-Token": token,
        "X-Filename": encodeURIComponent(file.name),
        "X-Smiles-Column": encodeURIComponent(form.elements.smiles.value.trim()),
      },
      body: file,
    });
    const batch = await response.json();
    if (!response.ok) throw new Error(batch.error);
    rows.replaceChildren();
    for (const entry of batch.preview) {
      const row = rows.insertRow();
      const interval = typeof entry.pi90_lower_log10 === "number"
        ? numeric(entry.pi90_lower_log10) + " to " + numeric(entry.pi90_upper_log10) : "—";
      for (const value of [entry.input_row, entry.compound_id, numeric(entry.pred_log10_papp_cm_s),
        interval, numeric(entry.max_tanimoto), labels[entry.status]]) {
        row.insertCell().textContent = value;
      }
      if (entry.reason) {
        const detail = document.createElement("small");
        detail.textContent = entry.reason;
        row.lastElementChild.append(detail);
      }
    }
    const counts = Object.entries(labels).map(([key, label]) => (batch.counts[key] || 0) + " " + label.toLowerCase());
    document.querySelector("#summary").textContent = counts.join(" · ") +
      (batch.total > batch.preview.length ? " · Showing the first 100 rows" : "");
    document.querySelector("#download-csv").href = batch.download.csv;
    document.querySelector("#download-sdf").href = batch.download.sdf;
    status.textContent = "";
    results.hidden = false;
  } catch (error) {
    status.textContent = error.message || "The batch could not be scored.";
    status.classList.add("error");
  } finally {
    button.disabled = false;
  }
});
