// Injected into the page when you click "Scan". Finds headlines, gets their scores
// from the API (through background.js) and adds a badge after each one.
// Clicking a badge shows the phrases that drove that score.
(() => {
  if (window.truthLens) return; // already injected on this page

  const MIN_LEN = 25, MAX_LEN = 300, MAX_HEADLINES = 200;

  function send(msg) {
    return new Promise((resolve, reject) =>
      chrome.runtime.sendMessage(msg, (res) =>
        res && res.ok ? resolve(res.data) : reject(new Error(res ? res.error : "no response"))));
  }

  function headlineText(el) {
    return (el.innerText || "").replace(/\s+/g, " ").trim();
  }

  function findHeadlines() {
    const candidates = document.querySelectorAll("h1, h2, h3, [role=heading], article a");
    const picked = [];
    for (const el of candidates) {
      if (el.closest(".truthlens-badge, .truthlens-pop")) continue;
      if (!el.offsetParent) continue; // hidden
      const text = headlineText(el);
      if (text.length < MIN_LEN || text.length > MAX_LEN) continue;
      // Skip if it's inside, or wraps, a headline we already picked (e.g. <h2><a>…</a></h2>).
      if (picked.some((p) => p.el.contains(el) || el.contains(p.el))) continue;
      picked.push({ el, text });
      if (picked.length >= MAX_HEADLINES) break;
    }
    return picked;
  }

  function level(score) {
    return score >= 0.7 ? "high" : score >= 0.4 ? "mid" : "low";
  }

  function closePopover() {
    document.querySelectorAll(".truthlens-pop").forEach((p) => p.remove());
  }

  async function openPopover(badge, text) {
    closePopover();
    const pop = document.createElement("div");
    pop.className = "truthlens-pop";
    pop.textContent = "Loading…";
    const r = badge.getBoundingClientRect();
    pop.style.top = `${window.scrollY + r.bottom + 6}px`;
    pop.style.left = `${Math.max(8, Math.min(window.scrollX + r.left, window.scrollX + innerWidth - 300))}px`;
    document.body.appendChild(pop);

    try {
      const { score, phrases } = await send({ type: "explain", text });
      pop.textContent = "";
      const head = document.createElement("div");
      head.className = "truthlens-pop-head";
      head.textContent = `Misleading-style: ${Math.round(score * 100)}%`;
      pop.appendChild(head);
      for (const p of phrases) {
        const row = document.createElement("div");
        row.className = "truthlens-pop-row " + (p.weight > 0 ? "up" : "down");
        row.textContent = `${p.weight > 0 ? "▲" : "▼"} ${p.text}`;
        row.title = p.weight > 0 ? "pushes toward misleading" : "pushes toward reliable";
        pop.appendChild(row);
      }
      const foot = document.createElement("div");
      foot.className = "truthlens-pop-foot";
      foot.textContent = "Scores writing style, not facts.";
      pop.appendChild(foot);
    } catch (err) {
      pop.textContent = "Couldn't explain: " + err.message;
    }
  }

  function addBadge(el, text, score) {
    const badge = document.createElement("span");
    badge.className = `truthlens-badge truthlens-${level(score)}`;
    badge.textContent = `${Math.round(score * 100)}%`;
    badge.title = "Truth Lens misleading-style score. Click for why.";
    badge.addEventListener("click", (e) => {
      e.preventDefault(); // headlines are often links
      e.stopPropagation();
      openPopover(badge, text);
    });
    el.appendChild(badge);
  }

  function clear() {
    closePopover();
    document.querySelectorAll(".truthlens-badge").forEach((b) => b.remove());
  }

  async function scan() {
    clear();
    const headlines = findHeadlines();
    if (!headlines.length) return { count: 0, error: "No headlines found on this page." };
    try {
      const { scores } = await send({ type: "score", texts: headlines.map((h) => h.text) });
      headlines.forEach((h, i) => addBadge(h.el, h.text, scores[i]));
      return { count: headlines.length };
    } catch (err) {
      return { count: 0, error: "API error: " + err.message };
    }
  }

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".truthlens-pop, .truthlens-badge")) closePopover();
  });

  window.truthLens = { scan, clear };
})();
