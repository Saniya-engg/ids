document.addEventListener("DOMContentLoaded", () => {
  const log = document.getElementById("chatLog");
  const form = document.getElementById("chatForm");
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");

  function add(text, who, sources, note) {
    const d = document.createElement("div");
    d.className = "msg " + who;
    d.textContent = text;
    if (note) { const n = document.createElement("div"); n.className = "note"; n.textContent = note; d.appendChild(n); }
    if (sources && sources.length) {
      const s = document.createElement("div");
      s.className = "src";
      sources.forEach((x) => { const sp = document.createElement("span"); sp.textContent = x.title; s.appendChild(sp); });
      d.appendChild(s);
    }
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    return d;
  }

  async function ask(q) {
    add(q, "user");
    const typing = document.createElement("div");
    typing.className = "msg bot typing";
    typing.innerHTML = "<span></span><span></span><span></span>";
    log.appendChild(typing); log.scrollTop = log.scrollHeight;
    sendBtn.disabled = true;
    try {
      const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
      const d = await res.json();
      typing.remove();
      add(res.ok ? d.answer : (d.error || "Something went wrong."), "bot", res.ok ? d.sources : [], res.ok ? d.note : "");
    } catch (e) {
      typing.remove();
      add("Could not reach the server.", "bot");
    } finally { sendBtn.disabled = false; input.focus(); }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    ask(q);
  });
  document.querySelectorAll("#suggest button").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
});
