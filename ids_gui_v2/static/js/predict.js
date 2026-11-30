document.addEventListener("DOMContentLoaded", () => {
  const $ = (id) => document.getElementById(id);
  const form = $("predictForm"), errBox = $("formError"), truthLine = $("truthLine"), runBtn = $("runBtn");
  const srcSel = $("srcSel"), catSel = $("catSel"), demoBox = $("demoMode"), relLine = $("relLine");
  const fields = window.IDS_FIELDS.map((f) => f.name);
  const SRC_NAME = { "ciciot2023": "CICIoT2023", "cic-iiot-2025": "CIC-IIoT-2025", "gotham2025": "GothamDataset2025" };
  let samples = [], reliability = {};
  let currentTruth = null; // truth info of the loaded flow (cleared as soon as the user edits a value)

  Promise.all([fetch("/api/samples").then((r) => r.json()), fetch("/api/reliability").then((r) => r.json())])
    .then(([s, r]) => { samples = s; reliability = r; refreshControls(); })
    .catch(() => showError("Could not load the sample flows."));

  function showError(msg) { errBox.textContent = msg; errBox.classList.remove("hidden"); }
  function clearError() { errBox.classList.add("hidden"); }

  // ---------------------------------------------------------------- which flows match the chosen dataset / category
  function matches(s, withDemo) {
    const src = srcSel.value, cat = catSel.value;
    if (src && s.source !== src) return false;
    if (cat === "benign" && s.truth !== "BENIGN") return false;
    if (cat === "any_attack" && s.truth !== "ATTACK") return false;
    if (cat !== "benign" && cat !== "any_attack" && s.family !== cat) return false;
    return !(withDemo && !s.correct);
  }

  function refreshControls() {
    // disable categories that do not exist in the chosen dataset (e.g. Gotham has no DDoS / spoofing / web attack flows)
    [...catSel.options].forEach((o) => {
      const cat = o.value; const src = srcSel.value;
      o.disabled = !samples.some((s) => (!src || s.source === src) &&
        (cat === "benign" ? s.truth === "BENIGN" : cat === "any_attack" ? s.truth === "ATTACK" : s.family === cat));
    });
    if (catSel.selectedOptions[0] && catSel.selectedOptions[0].disabled) catSel.value = "benign";
    // honest odds, measured on the held-out test split
    const cat = catSel.value, src = srcSel.value;
    const groups = Object.values(reliability).filter((g) => (!src || g.source === src) &&
      (cat === "benign" ? g.family === "benign" : cat === "any_attack" ? g.family !== "benign" : g.family === cat));
    if (!groups.length) { relLine.textContent = ""; return; }
    const n = groups.reduce((a, g) => a + g.n_test, 0), ok = groups.reduce((a, g) => a + g.n_test * g.correct_pct / 100, 0);
    const where = src ? SRC_NAME[src] : "all three datasets";
    const what = cat === "benign" ? "benign" : cat === "any_attack" ? "attack" : cat;
    relLine.innerHTML = `On held-out test data the model classifies <b>${(100 * ok / n).toFixed(1)}%</b> of ${what} flows from ${where} correctly (${n.toLocaleString()} flows).`;
  }
  srcSel.addEventListener("change", refreshControls);
  catSel.addEventListener("change", refreshControls);

  // ---------------------------------------------------------------- load a real flow
  function fill(sample, demo) {
    fields.forEach((n) => { $(n).value = sample.values[n]; });
    currentTruth = { truth: sample.truth, family: sample.family, attack_label: sample.attack_label, source: sample.source, demo };
    truthLine.innerHTML = `Loaded a real flow from <b>${SRC_NAME[sample.source]}</b> — ground truth: <b>${sample.truth}</b>` +
      (sample.truth === "ATTACK" ? ` (${sample.attack_label}, family ${sample.family})` : ` (${sample.attack_label})`) +
      (demo ? ` <span class="chip">demo mode: one of the flows the model classifies correctly</span>` : ` <span class="chip">random flow: may be misclassified</span>`);
    truthLine.classList.remove("hidden");
    clearError();
  }

  function load() {
    clearError();
    const demo = demoBox.checked;
    const pool = samples.filter((s) => matches(s, demo));
    if (!pool.length) {
      showError(demo ? "In demo mode no flow of this kind is classified correctly. Untick demo mode to see the (misclassified) flows." : "No flow matches that choice.");
      return;
    }
    // realistic mix when the category is 'any attack'; otherwise uniform inside the chosen group
    if (catSel.value === "any_attack" && pool.every((s) => s.weight)) {
      let r = Math.random() * pool.reduce((a, s) => a + s.weight, 0), chosen = pool[pool.length - 1];
      for (const s of pool) { r -= s.weight; if (r <= 0) { chosen = s; break; } }
      fill(chosen, demo);
    } else {
      fill(pool[Math.floor(Math.random() * pool.length)], demo);
    }
  }
  $("loadBtn").onclick = load;

  // Quick buttons: a real BENIGN or ATTACK flow that the model classifies as the button says (always demo-eligible flows).
  // They respect the dataset choice; "Load attack flow" also respects a specific attack family chosen in the category menu.
  function quick(truth) {
    clearError();
    const src = srcSel.value, cat = catSel.value;
    const isFamily = cat !== "benign" && cat !== "any_attack";
    const pool = samples.filter((s) => s.truth === truth && s.correct && (!src || s.source === src) &&
      (truth === "BENIGN" || !isFamily || s.family === cat));
    if (!pool.length) { showError("No flow of that kind is available for the chosen dataset / family."); return; }
    let chosen;
    if (truth === "ATTACK" && !isFamily && pool.every((s) => s.weight)) {      // realistic mix of attack types
      let r = Math.random() * pool.reduce((a, s) => a + s.weight, 0); chosen = pool[pool.length - 1];
      for (const s of pool) { r -= s.weight; if (r <= 0) { chosen = s; break; } }
    } else {
      chosen = pool[Math.floor(Math.random() * pool.length)];
    }
    fill(chosen, true);
  }
  $("loadBenign").onclick = () => quick("BENIGN");
  $("loadAttack").onclick = () => quick("ATTACK");
  $("clearBtn").onclick = () => {
    fields.forEach((n) => ($(n).value = ""));
    currentTruth = null; truthLine.classList.add("hidden"); clearError();
  };
  fields.forEach((n) => $(n).addEventListener("input", () => {
    if (currentTruth) { currentTruth = null; truthLine.classList.add("hidden"); }
  }));

  // ---------------------------------------------------------------- run the analysis
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    const values = {};
    for (const f of window.IDS_FIELDS) {
      const v = $(f.name).value;
      if (v === "") { showError(`"${f.label}" is required.`); return; }
      values[f.name] = v;
    }
    runBtn.disabled = true; runBtn.textContent = "Analysing…";
    try {
      const payload = { values };
      if (currentTruth) Object.assign(payload, { truth: currentTruth.truth, truth_family: currentTruth.family, truth_label: currentTruth.attack_label,
        truth_source: currentTruth.source, truth_demo: currentTruth.demo });
      const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      const data = await res.json();
      if (!res.ok) { showError(data.error || "Prediction failed."); return; }
      window.location.href = data.url;
    } catch (err) {
      showError("Could not reach the server.");
    } finally {
      runBtn.disabled = false; runBtn.textContent = "Run analysis";
    }
  });
});
