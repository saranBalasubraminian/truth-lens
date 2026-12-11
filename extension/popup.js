const scanBtn = document.getElementById("scan");
const clearBtn = document.getElementById("clear");
const status = document.getElementById("status");

function show(text, isError = false) {
  status.innerHTML = text;
  status.className = isError ? "err" : "";
}

async function activeTabId() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab.id;
}

async function inject(tabId) {
  await chrome.scripting.insertCSS({ target: { tabId }, files: ["content.css"] });
  await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
}

chrome.runtime.sendMessage({ type: "health" }, (res) => {
  if (res && res.ok) {
    show("API connected.");
    scanBtn.disabled = false;
  } else {
    show("API not running. Start it with:<br><code>uvicorn truthlens.api:app --port 8000</code>", true);
  }
});

scanBtn.addEventListener("click", async () => {
  scanBtn.disabled = true;
  show("Scanning…");
  try {
    const tabId = await activeTabId();
    await inject(tabId);
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => window.truthLens.scan(),
    });
    show(result.error ? result.error : `Scored ${result.count} headline${result.count === 1 ? "" : "s"}.`, !!result.error);
  } catch (err) {
    show("Can't scan this page (browser pages and the Web Store are off limits).", true);
  }
  scanBtn.disabled = false;
});

clearBtn.addEventListener("click", async () => {
  try {
    const tabId = await activeTabId();
    await chrome.scripting.executeScript({
      target: { tabId },
      func: () => window.truthLens && window.truthLens.clear(),
    });
    show("Cleared.");
  } catch {
    show("Nothing to clear here.");
  }
});
