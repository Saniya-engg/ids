document.addEventListener("DOMContentLoaded", () => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const drop = $("drop"), input = $("fileInput"), scanBtn = $("scanBtn"), errBox = $("upError");
  let file = null, data = null;

  function setFile(f) {
    file = f; $("fileName").textContent = f ? `${f.name} (${(f.size / 1024).toFixed(0)} KB)` : "No file selected";
    scanBtn.disabled = !f; errBox.classList.add("hidden");
  }
  input.addEventListener("change", () => setFile(input.files[0] || null));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]); });

  function bars(el, entries, total, cls) {
    el.innerHTML = entries.length ? entries.map(([k, v]) =>
      `<div class="bar-row" style="grid-template-columns:130px 1fr 90px"><span>${esc(k)}</span><div class="bar-track"><div class="bar-fill ${cls(k)}" style="left:0;width:${(v / total * 100).toFixed(1)}%"></div></div><span style="font-family:var(--mono)">${v.toLocaleString()} (${(v / total * 100).toFixed(1)}%)</span></div>`).join("")
      : "<p>–</p>";
  }

  function pct(x) { return x == null ? "–" : (x * 100).toFixed(2) + "%"; }

  function renderTable() {
    const v = $("filterVerdict").value, f = $("filterFamily").value;
    const rows = data.table.filter((r) => (!v || r.verdict === v) && (!f || r.predicted_family === f));
    const feats = data.features;
    const hasTruth = data.table.length && "truth" in data.table[0];
    $("resTable").querySelector("thead").innerHTML = `<tr><th>#</th>${feats.map((c) => `<th>${esc(c)}</th>`).join("")}<th>score</th><th>verdict</th><th>conf.</th><th>family</th>${hasTruth ? "<th>truth</th><th>ok</th>" : ""}<th></th></tr>`;
    $("resTable").querySelector("tbody").innerHTML = rows.map((r, i) => {
      const ok = hasTruth ? (r.truth === r.verdict ? '<span class="pill ok">✔</span>' : '<span class="pill bad">✘</span>') : "";
      return `<tr><td>${r.row}</td>${feats.map((c) => `<td>${(+r[c]).toPrecision(5)}</td>`).join("")}<td>${(+r.score).toFixed(4)}</td>` +
        `<td><span class="pill ${r.verdict === "ATTACK" ? "bad" : "ok"}">${r.verdict}</span></td><td>${r.confidence_pct}%</td><td>${esc(r.predicted_family)}</td>` +
        (hasTruth ? `<td>${esc(r.truth)}${r.truth_family ? " · " + esc(r.truth_family) : ""}</td><td>${ok}</td>` : "") +
        `<td><button class="btn btn-ghost" style="padding:.25rem .6rem;font-size:.8rem" data-row="${r.row}">Explain</button></td></tr>`;
    }).join("") || `<tr><td colspan="20">No rows match the filter.</td></tr>`;
    document.querySelectorAll("#resTable button[data-row]").forEach((b) => b.addEventListener("click", () => explain(+b.dataset.row, b)));
  }

  async function explain(rowNo, btn) {
    const r = data.table.find((x) => x.row === rowNo);
    const values = {}; data.features.forEach((c) => (values[c] = r[c]));
    const payload = { values };
    if (r.truth) Object.assign(payload, { truth: r.truth, truth_family: r.truth_family, truth_label: r.truth_label, truth_source: data.filename });
    btn.disabled = true; btn.textContent = "…";
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const d = await res.json();
    btn.disabled = false; btn.textContent = "Explain";
    if (res.ok) window.open(d.url, "_blank"); else alert(d.error || "failed");
  }

  scanBtn.addEventListener("click", async () => {
    if (!file) return;
    errBox.classList.add("hidden"); scanBtn.disabled = true; scanBtn.textContent = "Scanning…";
    const fd = new FormData(); fd.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const d = await res.json();
      if (!res.ok) { errBox.textContent = d.error || "Upload failed."; errBox.classList.remove("hidden"); return; }
      data = d; show();
    } catch (e) { errBox.textContent = "Could not reach the server (file too large?)."; errBox.classList.remove("hidden"); }
    finally { scanBtn.disabled = false; scanBtn.textContent = "Scan file"; }
  });

  function show() {
    $("results").classList.remove("hidden");
    const fmtName = { "unified": "feature CSV", "ciciot2023": "raw CICIoT2023", "cic-iiot-2025": "raw CIC-IIoT-2025", "gotham2025": "raw Gotham packets" }[data.format] || data.format;
    $("resMeta").textContent = `${data.filename} — detected as ${fmtName}. ${data.note || ""} Scored ${data.rows_used.toLocaleString()} flows in ${data.seconds}s` +
      (data.skipped_invalid ? ` (${data.skipped_invalid} invalid rows skipped).` : ".");
    $("cards").innerHTML = [["Flows scanned", data.rows_used.toLocaleString()], ["Attacks flagged", data.attacks.toLocaleString()],
      ["Benign", data.benign.toLocaleString()], ["Attack rate", (data.attack_rate * 100).toFixed(1) + "%"]]
      .map(([l, v]) => `<div class="card stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
    bars($("verdictBars"), [["ATTACK", data.attacks], ["BENIGN", data.benign]].filter((x) => x[1] > 0), data.rows_used, (k) => (k === "ATTACK" ? "pos" : "neg"));
    const fam = Object.entries(data.families).sort((a, b) => b[1] - a[1]);
    bars($("familyBars"), fam, Math.max(1, data.attacks), () => "fam");
    const sel = $("filterFamily"); sel.innerHTML = '<option value="">all families</option>' + fam.map(([k]) => `<option>${esc(k)}</option>`).join("");
    const ev = data.evaluation;
    if (ev) {
      $("evalBox").classList.remove("hidden");
      $("evalBox").innerHTML = `<h3>Accuracy against the labels in your file</h3><div class="grid grid-4" style="margin:.8rem 0">` +
        [["Accuracy", pct(ev.accuracy)], ["Precision", pct(ev.precision)], ["Recall", pct(ev.recall)], ["F1", pct(ev.f1)]].map(([l, v]) => `<div class="card stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("") +
        `</div><p>Confusion: TP ${ev.tp.toLocaleString()} · TN ${ev.tn.toLocaleString()} · FP ${ev.fp.toLocaleString()} · FN ${ev.fn.toLocaleString()}` +
        (ev.family_accuracy_on_detected_attacks != null ? ` — family correct on detected attacks: ${pct(ev.family_accuracy_on_detected_attacks)}` : "") + `</p>`;
    } else { $("evalBox").classList.add("hidden"); }
    $("dlBtn").href = data.download_url;
    const tn = $("truncNote");
    if (data.table_truncated) { tn.textContent = `Showing the first ${data.table.length.toLocaleString()} of ${data.rows_used.toLocaleString()} flows — download the CSV for all of them.`; tn.classList.remove("hidden"); } else tn.classList.add("hidden");
    renderTable();
    $("results").scrollIntoView({ behavior: "smooth" });
  }
  $("filterVerdict").addEventListener("change", () => data && renderTable());
  $("filterFamily").addEventListener("change", () => data && renderTable());
});
