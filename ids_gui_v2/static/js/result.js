document.addEventListener("DOMContentLoaded", async () => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let r;
  try {
    const res = await fetch("/api/result/" + encodeURIComponent(window.IDS_RID));
    if (!res.ok) throw new Error("nf");
    r = await res.json();
  } catch (e) {
    $("loading").classList.add("hidden"); $("notFound").classList.remove("hidden"); return;
  }
  $("loading").classList.add("hidden"); $("content").classList.remove("hidden");

  const atk = r.is_attack;
  $("verdictBox").classList.add(atk ? "attack" : "benign");
  $("verdictText").textContent = atk ? "⚠ BOTNET ATTACK DETECTED" : "✔ BENIGN TRAFFIC";
  $("verdictSub").innerHTML = `Confidence ${r.confidence}%` + (r.borderline ? ` &nbsp;<span class="chip warn">borderline — close to the decision threshold, treat with caution</span>` : "");
  $("gPin").style.left = (r.score * 100).toFixed(2) + "%";
  $("gThr").style.left = (r.threshold * 100).toFixed(2) + "%";
  $("gScore").textContent = `score ${r.score.toFixed(5)} (threshold ${r.threshold.toFixed(2)})`;

  if (r.ground_truth) {
    const g = r.ground_truth;
    $("truthBox").classList.remove("hidden");
    $("truthBox").className = "notice " + (g.correct ? "ok" : "err");
    $("truthBox").innerHTML = `Ground truth of this real flow: <b>${g.truth}</b>` + (g.attack_label && g.truth === "ATTACK" ? ` (${esc(g.attack_label)}, family ${esc(g.family)})` : "") +
      ` from ${esc(g.source || "dataset")} — the model is <b>${g.correct ? "correct" : "wrong"}</b> on this flow.` +
      (g.demo_sample ? ` <span class="chip">demo-mode sample: chosen among flows the model classifies correctly</span>` : ` <span class="chip">random flow</span>`) +
      (r.reliability ? `<br><small>Overall, for ${esc(r.reliability.family)} flows from ${esc(r.reliability.source)} the model is right ${r.reliability.correct_pct}% of the time (${r.reliability.n_test.toLocaleString()} held-out flows).</small>` : "");
  }

  // family
  const fb = $("familyBody");
  if (atk && r.family) {
    const desc = window.IDS_FAMILY_INFO[r.family] || "";
    fb.innerHTML = `<p style="color:var(--text);margin-bottom:.2rem"><b style="color:var(--violet);font-size:1.15rem">${esc(r.family)}</b></p><p style="margin-bottom:.8rem">${esc(desc)}</p>` +
      (r.family_probs || []).map((f) => `<div class="bar-row"><span>${esc(f.family)}</span><div class="bar-track"><div class="bar-fill fam" style="width:${(f.prob * 100).toFixed(1)}%"></div></div><span>${(f.prob * 100).toFixed(1)}%</span></div>`).join("");
  } else {
    fb.innerHTML = `<p>${atk ? "Family classifier unavailable." : "No attack family — the flow was classified as benign."}</p>`;
  }

  // attribution
  const items = (r.attribution && r.attribution.items) || [];
  const maxAbs = Math.max(1e-9, ...items.map((i) => Math.abs(i.shap)));
  $("attrNote").textContent = `Red bars push the attack score up, green bars push it down (relative to an average benign flow, base score ${r.attribution.baseline_score.toFixed(4)}). Values sum to ${(r.score - r.attribution.baseline_score).toFixed(4)}.`;
  $("attrBars").innerHTML = items.slice().sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap)).map((i) => {
    const w = (Math.abs(i.shap) / maxAbs) * 50;
    const style = i.shap >= 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`;
    return `<div class="bar-row"><span>${esc(i.label)}</span><div class="bar-track"><div class="bar-mid"></div><div class="bar-fill ${i.shap >= 0 ? "pos" : "neg"}" style="${style}"></div></div><span style="font-family:var(--mono)">${i.shap >= 0 ? "+" : ""}${i.shap.toFixed(4)}</span></div>`;
  }).join("");

  // inputs + model output
  $("inputKv").innerHTML = Object.entries(r.inputs).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("");
  $("modelKv").innerHTML = `<dt>Attack probability</dt><dd>${r.score.toFixed(6)}</dd><dt>Decision threshold</dt><dd>${r.threshold.toFixed(2)}</dd>` +
    `<dt>Confidence</dt><dd>${r.confidence}%</dd><dt>Scaled input (z)</dt><dd>${Object.values(r.scaled_inputs).map((v) => v.toFixed(2)).join(", ")}</dd><dt>Analysed</dt><dd>${esc(r.created)}</dd>`;

  // mitigation
  if (atk && r.mitigation) {
    $("mitCard").classList.remove("hidden");
    $("mitNote").textContent = r.mitigation.flipped
      ? `Moving this flow towards the benign profile flips the decision to BENIGN after ${r.mitigation.steps} step(s). Suggested changes (raw units):`
      : "The flow could not be flipped within the step budget; these are the directions towards the benign profile:";
    $("mitRules").innerHTML = r.mitigation.rules.map((x) => `<div class="rule ${x.action}">${esc(x.text)}</div>`).join("");
  }
});
