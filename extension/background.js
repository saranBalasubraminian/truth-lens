// Talks to the local Truth Lens API. Requests go through here, not the page's
// content script, so the news site's CORS rules don't apply.
const API = "http://localhost:8000";

async function call(path, body) {
  const res = await fetch(API + path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`API ${path} returned ${res.status}`);
  return res.json();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  const request =
    msg.type === "health" ? call("/health") :
    msg.type === "score" ? call("/score", { texts: msg.texts }) :
    msg.type === "explain" ? call("/explain", { text: msg.text, top_k: 8 }) :
    Promise.reject(new Error("unknown message " + msg.type));

  request
    .then((data) => sendResponse({ ok: true, data }))
    .catch((err) => sendResponse({ ok: false, error: String(err.message || err) }));
  return true; // keep the channel open for the async response
});
