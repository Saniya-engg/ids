document.addEventListener("DOMContentLoaded", () => {
  // reveal stages as they scroll into view
  const io = "IntersectionObserver" in window
    ? new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 })
    : null;
  document.querySelectorAll(".reveal").forEach((el) => (io ? io.observe(el) : el.classList.add("in")));

  // illustrative swarm search animation: candidate subsets flicker, then settle on the real selected subset
  const box = document.getElementById("swarmViz");
  if (!box) return;
  const all = JSON.parse(box.dataset.all), selected = new Set(JSON.parse(box.dataset.selected));
  const chips = all.map((f) => { const s = document.createElement("span"); s.className = "sw"; s.textContent = f; box.appendChild(s); return s; });
  const settle = () => { chips.forEach((c, i) => c.classList.toggle("on", selected.has(all[i]))); box.classList.add("done"); };
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || /[?&]still/.test(location.search)) { settle(); return; }   // ?still = no animation (printing / screenshots)
  let started = false;
  const run = () => {
    if (started) return;
    started = true;
    let n = 0;
    const t = setInterval(() => {
      chips.forEach((c) => c.classList.toggle("on", Math.random() < 0.45));
      if (++n >= 16) { clearInterval(t); settle(); }
    }, 260);
  };
  if ("IntersectionObserver" in window) {
    const o = new IntersectionObserver((es) => { if (es[0].isIntersecting) { run(); o.disconnect(); } }, { threshold: 0.4 });
    o.observe(box);
    setTimeout(run, 2500);               // fallback: never leave the chips un-animated if the observer does not fire
  } else settle();
});
