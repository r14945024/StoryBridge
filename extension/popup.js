// The toolbar icon holds one setting only: the server address. Language and output are chosen under the video.
const $ = (id) => document.getElementById(id);
chrome.storage.sync.get({ server: "" }).then((s) => { $("server").value = s.server; });
function healthUrl(server) {
  const u = new URL(server); u.pathname = u.pathname.replace(/\/+$/, "") + "/health"; return u.toString();
}
$("test").addEventListener("click", async () => {
  const server = $("server").value.trim();
  const out = (text, good) => { $("ok").textContent = text; $("ok").className = good ? "good" : "bad"; };
  try { new URL(server); } catch (e) { return out("That is not a web address (it should start with https://).", false); }
  await chrome.storage.sync.set({ server });
  out("Saved. Testing…", true);
  try {
    const r = await fetch(healthUrl(server), { credentials: "include" });
    const j = await r.json();
    out(j.ok ? `Connected. Model: ${j.model}` : `The server answered, but not OK (${r.status}).`, !!j.ok);
  } catch (e) { out(`Saved, but the server cannot be reached: ${e.message}`, false); }
});
