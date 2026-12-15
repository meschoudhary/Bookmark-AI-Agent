const API = "http://localhost:8000";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "save-page", title: "Save page to Bookmark Agent", contexts: ["page"] });
  chrome.contextMenus.create({ id: "save-link", title: "Save link to Bookmark Agent", contexts: ["link"] });
  chrome.contextMenus.create({ id: "save-selection", title: "Save highlight to Bookmark Agent", contexts: ["selection"] });
});

function badge(text, color, tabId) {
  chrome.action.setBadgeBackgroundColor({ color, tabId });
  chrome.action.setBadgeText({ text, tabId });
  if (text !== "…") setTimeout(() => chrome.action.setBadgeText({ text: "", tabId }), 4000);
}

async function save(body, tabId) {
  badge("…", "#888", tabId);
  try {
    const r = await fetch(`${API}/bookmarks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.status);
    const map = { saved: ["✓", "#1a7f37"], exists: ["=", "#0969da"], duplicate: ["2×", "#bf8700"] };
    badge(...(map[j.status] || ["✓", "#1a7f37"]), tabId);
    return j;
  } catch (e) {
    badge("!", "#cf222e", tabId);
    return { error: String(e) };
  }
}

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === "save-selection") save({ url: tab.url, highlight: info.selectionText }, tab.id);
  else if (info.menuItemId === "save-link") save({ url: info.linkUrl }, tab.id);
  else save({ url: tab.url }, tab.id);
});

chrome.commands.onCommand.addListener(async (cmd) => {
  if (cmd !== "save-page") return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.url?.startsWith("http")) save({ url: tab.url }, tab.id);
});

// popup asks the worker to save so the badge logic lives in one place
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.type === "save") { save(msg.body, msg.tabId).then(reply); return true; }
});
