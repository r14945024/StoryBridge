// Relays the content scripts' requests to the StoryBridge server (extension pages may reach any host in
// host_permissions, which a script inside youtube.com may not), and runs the scout window: a small separate window
// with the ordinary watch page of the same video, which plays ahead of the viewer and feeds the server.
// (An embedded copy inside youtube.com is refused by YouTube, error 152; a watch page of its own is not.)
const DEFAULTS = { server: "", lang: "en", out: "computer", ovl: "pauses" };
// scout tab id -> { sid, main: main tab id, windowId, start, mainWindow, running }. Kept in session storage too:
// Chrome restarts an extension's background script when idle, which would forget which window is whose.
const scouts = new Map();
const saveScouts = () => chrome.storage.session.set({ scouts: [...scouts.entries()] }).catch(() => {});
const loaded = chrome.storage.session.get("scouts").then((r) => { for (const [k, v] of r.scouts || []) scouts.set(k, v); }).catch(() => {});

chrome.runtime.onInstalled.addListener(async () => {
  const cur = await chrome.storage.sync.get(DEFAULTS);    // what the viewer chose stays; defaults fill the rest
  await chrome.storage.sync.set({ ...DEFAULTS, ...cur });
});

// seconds a request may take: a question waits for the model, the rest answer at once
const timeoutOf = (path) => 1000 * ({ ask: 120, edit: 120, session: 60, tts: 30 }[path] || 30);

// "https://host/user/me/proxy/8801/?token=abc" + "tick" -> "https://host/user/me/proxy/8801/tick?token=abc"
function join(server, path) {
  const u = new URL(server);
  u.pathname = u.pathname.replace(/\/+$/, "") + "/" + path;
  return u.toString();
}

async function openScout(msg, mainTab, mainWindow) {
  await loaded;
  for (const [tabId, s] of scouts) if (s.main === mainTab) { scouts.delete(tabId); chrome.windows.remove(s.windowId).catch(() => {}); }
  // side by side, never overlapping: Chrome stops drawing a window that is fully covered, and a scout that is
  // not drawn sends no pictures. The viewer's window gives up the right-hand strip; it is restored at the end.
  const scr = { left: msg.screen?.left || 0, top: msg.screen?.top || 0, width: msg.screen?.width || 1440, height: msg.screen?.height || 900 };
  const w = Math.round(Math.min(640, Math.max(420, scr.width * 0.32))), h = Math.round(w * 0.62);
  let restore = null;
  if (mainWindow != null) {
    try {
      const mw = await chrome.windows.get(mainWindow);
      restore = { state: mw.state, left: mw.left, top: mw.top, width: mw.width, height: mw.height };
      if (mw.state !== "normal") await chrome.windows.update(mainWindow, { state: "normal" });
      await chrome.windows.update(mainWindow, { left: scr.left, top: scr.top, width: scr.width - w, height: scr.height });
    } catch (e) { /* the scout still opens; the panel warns if it gets covered */ }
  }
  const win = await chrome.windows.create({
    url: `https://www.youtube.com/watch?v=${encodeURIComponent(msg.videoId)}&t=${Math.floor(msg.start || 0)}s`,
    type: "popup", width: w, height: h, focused: true,          // in front: it may need one click to start
    left: scr.left + scr.width - w, top: scr.top,
  });
  const tabId = win.tabs[0].id;
  scouts.set(tabId, { sid: msg.sid, main: mainTab, windowId: win.id, start: msg.start || 0, mainWindow, running: false, restore });
  saveScouts();
  return { ok: true, windowId: win.id };
}

function restoreMain(s) {
  if (!s.restore || s.mainWindow == null) return;
  const r = s.restore;
  const back = r.state === "normal" ? { left: r.left, top: r.top, width: r.width, height: r.height } : { state: r.state };
  chrome.windows.update(s.mainWindow, back).catch(() => {});
}
function closeScoutsOf(mainTab) {
  for (const [tabId, s] of scouts) if (s.main === mainTab) { scouts.delete(tabId); chrome.windows.remove(s.windowId).catch(() => {}); restoreMain(s); }
  saveScouts();
}

// ask YouTube's own player for 720p: a small window would otherwise get a small picture
async function hd(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId }, world: "MAIN",
      func: () => {
        let n = 0;
        const iv = setInterval(() => {
          const p = document.getElementById("movie_player");
          if (p && p.setPlaybackQualityRange) { try { p.setPlaybackQualityRange("hd720", "hd720"); p.setPlaybackQuality?.("hd720"); } catch (e) {} }
          if (++n > 20) clearInterval(iv);
        }, 1000);
      },
    });
  } catch (e) { /* the picture stays at YouTube's choice */ }
}

chrome.tabs.onRemoved.addListener(async (tabId) => {
  await loaded;
  if (scouts.has(tabId)) {                         // the scout window was closed
    const s = scouts.get(tabId); scouts.delete(tabId); saveScouts(); restoreMain(s);
    chrome.tabs.sendMessage(s.main, { type: "scout-status", gone: true }).catch(() => {});
  }
  closeScoutsOf(tabId);                            // the viewer's tab was closed
});

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  const tab = sender.tab?.id;
  if (msg.type === "settings") { chrome.storage.sync.get(DEFAULTS).then(reply); return true; }
  if (msg.type === "whoami") {
    loaded.then(() => {
      const s = scouts.get(tab);
      if (s) hd(tab);
      reply(s ? { scout: true, sid: s.sid, start: s.start } : { scout: false });
    });
    return true;
  }
  if (msg.type === "scout-open") { openScout(msg, tab, sender.tab?.windowId).then(reply, (e) => reply({ error: e.message })); return true; }
  if (msg.type === "scout-close") { closeScoutsOf(tab); reply({ ok: true }); return false; }
  if (msg.type === "scout-status") {               // scout -> the viewer's tab
    loaded.then(() => {
      const s = scouts.get(tab);
      if (s) chrome.tabs.sendMessage(s.main, msg).catch(() => {});
      if (s && msg.running && !s.running) {         // it started: give the viewer their window back
        s.running = true; saveScouts();
        if (s.mainWindow != null) chrome.windows.update(s.mainWindow, { focused: true }).catch(() => {});
        chrome.tabs.update(s.main, { active: true }).catch(() => {});
      }
      if (s && msg.ended) setTimeout(() => { scouts.delete(tab); saveScouts(); chrome.windows.remove(s.windowId).catch(() => {}); restoreMain(s); }, 3000);
      reply({ ok: !!s });
    });
    return true;
  }
  if (msg.type !== "api") return false;
  (async () => {
    const { server } = await chrome.storage.sync.get(DEFAULTS);
    if (!server) return reply({ error: "No server set: open the StoryBridge icon and enter the server address." });
    const url = join(server, msg.path);
    try {
      // never wait forever: a request the proxy never answers froze the panel and the capture (The Man from Earth,
      // 2026-12-08: a hung /feed held the sender; when Chrome finally dropped it, the queued batch was lost)
      const r = await fetch(url, { method: "POST", credentials: "include", signal: AbortSignal.timeout(timeoutOf(msg.path)),
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(msg.body || {}) });
      const text = await r.text();
      try { reply({ status: r.status, ...JSON.parse(text) }); }
      catch (e) {
        // the cloud's sign-in page instead of the server: the sign-in has run out (or the server's session has ended)
        const login = r.status === 401 || /cloud\.intel\.com|http-equiv="refresh"/i.test(text);
        reply({ status: r.status, login, error: login
          ? "伺服器登入已過期（401）：請在 Chrome 打開伺服器網址重新登入；若 B70 使用時間已到，請重新開啟後再試。"
          : `server answered ${r.status} (not JSON): ${text.slice(0, 120)}` }); }
    } catch (e) {
      reply({ error: `cannot reach ${url}: ${e.message}` });
    }
  })();
  return true;
});
