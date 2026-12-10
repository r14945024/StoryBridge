// Runs in the YouTube page's own world (manifest: "world": "MAIN"), where the player's data is: answers the
// StoryBridge script's request for this video's caption track (the dialogue, with times), used to learn names.
window.addEventListener("message", async (e) => {
  if (e.source !== window || !e.data || e.data.type !== "sb-get-captions") return;
  const reply = (o) => window.postMessage({ type: "sb-captions", id: e.data.id, ...o }, "*");
  try {
    const pr = document.getElementById("movie_player")?.getPlayerResponse?.() || window.ytInitialPlayerResponse;
    const tracks = pr?.captions?.playerCaptionsTracklistRenderer?.captionTracks || [];
    const pick = tracks.find((t) => t.languageCode?.startsWith("en") && t.kind !== "asr")
              || tracks.find((t) => t.languageCode?.startsWith("en")) || tracks[0];
    if (!pick) return reply({ events: [], note: "no captions" });
    const j = await (await fetch(pick.baseUrl + "&fmt=json3")).json();
    const events = (j.events || []).filter((x) => x.segs && x.segs.some((s) => (s.utf8 || "").trim()))
      .map((x) => [x.tStartMs / 1000, (x.tStartMs + (x.dDurationMs || 0)) / 1000, x.segs.map((s) => s.utf8).join("").replace(/\s+/g, " ").trim()]);
    reply({ events, lang: pick.languageCode, kind: pick.kind || "manual" });
  } catch (err) { reply({ events: [], note: String(err) }); }
});
