const API = "http://localhost:8000";
const $ = (id) => document.getElementById(id);
const esc = (s) => (s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

(async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  $("save").onclick = async () => {
    $("status").textContent = "Saving & summarising…";
    const r = await chrome.runtime.sendMessage({ type: "save", body: { url: tab.url }, tabId: tab.id });
    if (r.error) { $("status").textContent = "Error: " + r.error + " — is the server running?"; return; }
    const b = r.bookmark;
    $("status").innerHTML =
      `<b>${r.status === "exists" ? "Already saved" : r.status === "duplicate" ? "Saved (possible duplicate)" : "Saved"}</b> → ${esc(b.folder)}<br>` +
      `${esc(b.summary)}<br><i>${b.tags.map(esc).join(", ")}</i>`;
  };

  $("ask").onsubmit = (e) => {
    e.preventDefault();
    chrome.tabs.create({ url: `${API}/?q=${encodeURIComponent($("q").value)}` });
  };

  try {
    const r = await fetch(`${API}/resurface`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: tab.url, title: tab.title, k: 5 }),
    });
    const items = await r.json();
    $("related").innerHTML = items.length
      ? items.map((b) => `<div class="item"><a href="${esc(b.url)}" target="_blank">${esc(b.title)}</a><p>${esc(b.summary)}</p></div>`).join("")
      : "<p>Nothing related and unread.</p>";
  } catch {
    $("related").textContent = "Server not reachable at " + API;
  }
})();
