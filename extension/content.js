// StoryBridge for YouTube: spoken descriptions in the gaps between dialogue, on the watch page.
// The viewer's own player is the source: its frames (one per 0.5 s of film) and sound go to the server
// (ext_server.py), which analyses them. YouTube does not play an embedded copy of a video inside youtube.com
// (error 152), so there is no second player. One way to watch:
//  * Loading  behind a "Preparing" cover, the same player runs ahead at up to 4x, silent to the viewer (its sound
//             goes to the analysis only, pitch not preserved, so it is just time-compressed), then returns to
//             0:00 and plays normally, with descriptions placed in known gaps. The same result
//             is kept for the next viewer (one pipeline: there is no second, slower pass)
//  * Cached   a video analysed in full before: descriptions at once
// Ads are never sent: nothing is captured while YouTube shows one.
(() => {
  if (window !== window.top) return;

  // Requests go through the extension's background script. Two ways this breaks, both reported instead of thrown:
  // the extension was reloaded but this page was not (context invalidated), or the background did not answer.
  const api = (path, body) => new Promise((res) => {
    // a backstop over the background's own time limit: an answer that never comes must not hold the caller
    const late = setTimeout(() => res({ error: "the server did not answer in time" }), path === "ask" || path === "edit" ? 130000 : 40000);
    const done = (r) => { clearTimeout(late); res(r); };
    try {
      chrome.runtime.sendMessage({ type: "api", path, body }, (r) => {
        const err = chrome.runtime.lastError;
        done(err ? { error: `extension: ${err.message}` } : (r || { error: "the extension's background did not answer" }));
      });
    } catch (e) {
      done({ error: /invalidated/i.test(e.message) ? "the extension was reloaded: refresh this YouTube page" : `extension: ${e.message}` });
    }
  });
  // one AudioContext for the voice, for the whole page (each Start reuses it)
  const voiceCtx = () => wakeAudio();               // the page's one AudioContext (unlocked by the Start click)
  const settingsOf = () => new Promise((res) => {
    try { chrome.runtime.sendMessage({ type: "settings" }, (r) => { void chrome.runtime.lastError; res(r || {}); }); }
    catch (e) { res({}); }
  });
  const waitFor = (fn, ms = 20000) => new Promise((res, rej) => {
    const t0 = Date.now(), iv = setInterval(() => { const x = fn(); if (x) { clearInterval(iv); res(x); } else if (Date.now() - t0 > ms) { clearInterval(iv); rej(new Error("timeout")); } }, 200);
  });
  // The scout window (a second watch page playing ahead) is switched off: Chrome stops drawing a window that is
  // covered or on another desktop, so it was not reliable. Loading on the viewer's own player is used instead.
  const USE_SCOUT = false;
  const fmt = (t) => { t = Math.max(0, t || 0); return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`; };

  // ---- sound and pictures from the player ------------------------------------------------------------------
  // A media element can be wired into Web Audio only once, so the graph is made once per element and kept:
  // element -> gain -> speakers (what the viewer hears; 0 while Loading) and element -> capture (the analysis).
  // Chrome lets a page start an AudioContext only right after a click, so it is made in the Start click itself,
  // before anything is awaited. A video wired into a context that is not running stalls (it waits for the audio
  // output), so the video's sound is taken over only once the context is confirmed running.
  let audioCtx = null;
  function wakeAudio() {
    if (!audioCtx) audioCtx = new AudioContext();
    if (audioCtx.state !== "running") audioCtx.resume().catch(() => {});
    return audioCtx;
  }
  const graphs = new WeakMap();
  function graphFor(video) {                        // one promise per element: two Starts cannot wire it twice
    if (!graphs.has(video)) graphs.set(video, makeGraph(video).catch((e) => { graphs.delete(video); throw e; }));
    return graphs.get(video);
  }
  async function makeGraph(video) {
    const ctx = wakeAudio();
    for (let i = 0; i < 20 && ctx.state !== "running"; i++) await new Promise((r) => setTimeout(r, 100));
    if (ctx.state !== "running") throw new Error("Chrome did not allow sound to start: click Start again");
    await ctx.audioWorklet.addModule(chrome.runtime.getURL("capture-worklet.js"));
    const src = ctx.createMediaElementSource(video);
    const gain = ctx.createGain(), node = new AudioWorkletNode(ctx, "sb-capture"), sink = ctx.createGain();
    sink.gain.value = 0;
    src.connect(gain); gain.connect(ctx.destination);
    src.connect(node); node.connect(sink); sink.connect(ctx.destination);
    return { ctx, gain, node };
  }

  async function capture(video, sid, isAd) {
    const g = await graphFor(video);
    if (g.ctx.state === "suspended") await g.ctx.resume().catch(() => {});
    const st = { frames: 0, audio: 0, fed: 0, error: "", received_to: 0, analysed_to: 0, on: true,
                 blocks: 0, idle: 0, anchors: 0, skew: null };   // diagnostics of the sound path
    const frames = [], audio = [];
    let buf = [], bufN = 0, anchor = null, nSamples = 0, chunkT0 = null, chunkSr = null;
    const idle = () => !st.on || video.paused || video.seeking || video.readyState < 3 || isAd();

    function flush() {                                 // decimate to ~16 kHz of film time, int16, base64
      if (!bufN) { chunkT0 = null; return; }
      const all = new Float32Array(bufN); let o = 0;
      for (const b of buf) { all.set(b, o); o += b.length; }
      const d = Math.max(1, Math.floor(chunkSr / 16000)), n = Math.floor(all.length / d), pcm = new Int16Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0; for (let k = 0; k < d; k++) s += all[i * d + k];
        pcm[i] = Math.max(-32768, Math.min(32767, Math.round((s / d) * 32767)));
      }
      let bin = ""; const u8 = new Uint8Array(pcm.buffer);
      for (let i = 0; i < u8.length; i += 0x8000) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
      audio.push({ t0: +chunkT0.toFixed(4), sr: chunkSr / d, pcm: btoa(bin) }); st.audio++;
      buf = []; bufN = 0; chunkT0 = null;
    }
    // Film time of a sound block = when it is HEARD, read off the picture clock: the audio clock says at what
    // moment (performance time) the block's first sample reaches the speakers; the last presented frame says which
    // film time was on screen at what moment. Using "currentTime when the message arrived" instead is off by the
    // audio and messaging delay, times the playback rate (at 4x, 0.1 s of delay = 0.4 s of film).
    let shown = null;                                  // { m: film time, at: performance ms } of the latest frame
    function filmTimeOf(frame) {
      const ts = g.ctx.getOutputTimestamp ? g.ctx.getOutputTimestamp() : null;
      if (!ts || !ts.performanceTime || !shown) return null;
      const heardAt = ts.performanceTime + (frame / g.ctx.sampleRate - ts.contextTime) * 1000;
      // the picture clock is only good while pictures keep coming: after a stall it would add the stall itself
      if (Math.abs(heardAt - shown.at) > 500) return null;
      return shown.m + ((heardAt - shown.at) / 1000) * video.playbackRate;
    }
    g.node.port.onmessage = (e) => {
      const blk = e.data && e.data.d ? e.data.d : e.data, frame = e.data && e.data.d ? e.data.f : null;
      st.blocks++;
      if (!blk || !blk.length) return;
      if (idle()) { st.idle++; flush(); anchor = null; shown = null; nSamples += blk.length; return; }
      // samples per second of FILM time: at rate r, one second of output carries r seconds of film, so each film
      // second has sampleRate / r samples (48 kHz at 4x: 12 000 per film second)
      const sr = g.ctx.sampleRate / video.playbackRate;
      const pred = anchor ? anchor.t + (nSamples - anchor.n) / anchor.sr : null;
      const clock = frame != null ? filmTimeOf(frame) : null;
      const truth = clock != null && isFinite(clock) ? clock : video.currentTime;
      if (clock != null && isFinite(clock)) st.skew = clock - video.currentTime;
      if (!anchor || anchor.sr !== sr || Math.abs(pred - truth) > 0.3) {   // stall, seek, rate change, drift
        flush(); anchor = { n: nSamples, t: truth, sr }; st.anchors++;
      }
      if (chunkT0 === null) { chunkT0 = anchor.t + (nSamples - anchor.n) / anchor.sr; chunkSr = sr; }
      buf.push(blk); bufN += blk.length; nSamples += blk.length;
      if (bufN >= g.ctx.sampleRate * 0.5) flush();
    };

    const cv = document.createElement("canvas"), c2 = cv.getContext("2d");
    let next = 0;
    function grab(t) {
      if (!video.videoWidth) return;
      cv.width = 640; cv.height = Math.round(640 * video.videoHeight / video.videoWidth);
      c2.drawImage(video, 0, 0, cv.width, cv.height);
      try { frames.push({ t: +t.toFixed(3), jpg: cv.toDataURL("image/jpeg", 0.75) }); st.frames++; }
      catch (e) { st.error = "the browser does not allow reading this video's pictures"; }
    }
    const due = (t) => { if (idle()) return; if (Math.abs(t - next) > 2) next = t; if (t + 0.02 >= next) { grab(t); next = (Math.floor(t / 0.5) + 1) * 0.5; } };
    let rvfc = 0;
    if ("requestVideoFrameCallback" in video) {
      const cb = (now, meta) => {
        if (!st.on) return;
        shown = { m: meta.mediaTime, at: meta.expectedDisplayTime || now };   // the picture clock, for the sound
        due(meta.mediaTime); rvfc = video.requestVideoFrameCallback(cb);
      };
      rvfc = video.requestVideoFrameCallback(cb);
    }
    const poll = setInterval(() => due(video.currentTime), 120);

    let sending = false;
    const sender = setInterval(async () => {
      if (sending || (!frames.length && !audio.length)) return;
      sending = true;
      const batch = { frames: frames.splice(0), audio: audio.splice(0) };
      const r = await api("feed", { sid, ...batch, scout: st.scout ? st.scout() : null });
      if (r.error) {                                 // try again next second; nothing is dropped (a dropped batch
        st.error = r.error;                          // is a hole the analysis stops at); Loading pauses meanwhile
        frames.unshift(...batch.frames); audio.unshift(...batch.audio);
      } else { st.fed++; st.error = ""; st.received_to = r.received_to || 0; st.analysed_to = r.analysed_to || 0; }
      sending = false;
    }, 1000);
    return {
      st, gain: g.gain, queued: () => frames.length,
      stop() { st.on = false; flush(); clearInterval(poll); clearInterval(sender); if (rvfc && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(rvfc); g.gain.gain.value = 1; },
    };
  }

  // ---- the tab kept drawing while preparing: Chrome draws no pictures for a hidden or covered tab, so preparing
  // used to pause whenever the viewer looked elsewhere. A tab being shared (getDisplayMedia, "share this tab") is
  // drawn all the same. The share is asked for in the Start click (Chrome asks the viewer once, its own dialog);
  // its pictures are not used (the frames still come from the player itself), and it ends with the preparation.
  // Not asked for a film the server had ready before (nothing to prepare). Refused: preparing pauses as before.
  let keepAlive = null, keepWanted = false;          // wanted: asked for and still needed (the dialog may still be open)
  const keepAliveOn = () => !!keepAlive && keepAlive.getVideoTracks().some((t) => t.readyState === "live");
  function endKeepAlive() { keepWanted = false; try { keepAlive?.getTracks().forEach((t) => t.stop()); } catch (e) {} keepAlive = null; }
  function askKeepAlive(videoId, fresh) {
    if (keepAliveOn() || !navigator.userActivation?.isActive || !navigator.mediaDevices?.getDisplayMedia) return;
    try { if (!fresh && localStorage.getItem(`sb-ready-${videoId}`)) return; } catch (e) {}
    keepWanted = true;
    navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { max: 1 }, width: { max: 320 } }, audio: false,
      preferCurrentTab: true, selfBrowserSurface: "include", surfaceSwitching: "exclude", monitorTypeSurfaces: "exclude",
    }).then((s) => {
      if (!keepWanted) return s.getTracks().forEach((t) => t.stop());   // no longer needed (a ready film, Stop)
      keepAlive = s;
      s.getVideoTracks().forEach((t) => t.addEventListener("ended", () => document.dispatchEvent(new Event("sb-keep-end"))));
    }).catch(() => { keepWanted = false; });
  }

  // ---- which page is this: a scout window, or the viewer's own page ------------------------------------
  let session = null, stoppedHere = false;            // stoppedHere: the viewer pressed Stop on this video
  let currentPanel = null, currentVid = null;          // the one live bar (an older one must never come back)
  try {
    chrome.runtime.sendMessage({ type: "whoami" }, (r) => {
      void chrome.runtime.lastError;
      if (r?.scout) runScout(r.sid); else viewerPage();
    });
  } catch (e) { viewerPage(); }

  function viewerPage() {
    const boot = () => {
      const id = new URLSearchParams(location.search).get("v");
      const watching = location.pathname === "/watch" && id;
      // YouTube reports "navigation finished" for the page it has just loaded too: same video, same bar
      if (watching && id === currentVid && currentPanel?.isConnected) return;
      if (session) { session.stop(); session = null; }
      stoppedHere = false;
      if (watching) panel(id);
      else { document.getElementById("sb-panel")?.remove(); currentPanel = null; currentVid = null; }
    };
    window.addEventListener("yt-navigate-finish", boot);
    // the page is closed or reloaded: end the session on the server too (else it waits 15 minutes for the viewer)
    window.addEventListener("pagehide", () => { if (session) { session.stop(); session = null; } });
    boot();
    document.addEventListener("click", (e) => { if (e.target?.id === "sb-stop" && session) { session.stop(); session = null; stoppedHere = true; } }, true);
  }

  // ---- the scout window ------------------------------------------------------------------------------------
  // The ordinary watch page of the same video, in a small window of its own, playing ahead at 4x. Its sound goes
  // to the analysis only (silent to the viewer), and it slows down whenever the analysis falls behind.
  async function runScout(sid) {
    const report = (o) => { try { chrome.runtime.sendMessage({ type: "scout-status", ...o }, () => void chrome.runtime.lastError); } catch (e) {} };
    let video;
    try { video = await waitFor(() => document.querySelector("#movie_player video.html5-main-video")); }
    catch (e) { return report({ error: "the scout window has no player" }); }
    const player = document.getElementById("movie_player");
    const isAd = () => !!player?.classList.contains("ad-showing");
    const banner = document.createElement("div");
    banner.style.cssText = "position:fixed;left:0;right:0;top:0;z-index:2147483000;padding:6px 10px;background:#0f1420;color:#ffd35c;" +
      "font:600 13px system-ui,sans-serif;cursor:pointer;text-align:center";
    banner.textContent = "StoryBridge scout: starting…";
    document.body.appendChild(banner);
    // when Chrome wants a click before this window may play sound: a cover nobody can miss
    const ask = document.createElement("div");
    ask.style.cssText = "position:fixed;inset:0;z-index:2147483001;display:none;place-items:center;background:rgba(8,11,18,.9);" +
      "color:#ffd35c;font:700 20px/1.5 system-ui,sans-serif;text-align:center;cursor:pointer;padding:24px";
    ask.innerHTML = "Click once to let StoryBridge prepare descriptions<br><span style='font:400 14px system-ui;color:#c9d1e0'>" +
      "This window plays the video ahead, silently, for the analysis. Keep it visible; it can be small.</span>";
    document.body.appendChild(ask);
    video.muted = true;                               // silent until its sound goes to the analysis only
    let cap = null, trying = false;
    const begin = async () => {
      if (cap || trying) return;
      trying = true;
      wakeAudio();
      try { cap = await capture(video, sid, isAd); }
      catch (e) {
        banner.textContent = "StoryBridge scout: click once to start"; ask.style.display = "grid";
        report({ error: "the scout window needs one click to start", needsClick: true }); trying = false; return;
      }
      cap.gain.gain.value = 0;                        // the viewer never hears the scout
      cap.st.scout = () => ({ t: video.currentTime, rate: video.playbackRate, paused: video.paused, h: video.videoHeight,
                              frames: cap.st.frames, audio: cap.st.audio, error: cap.st.error, ad: isAd() });
      video.muted = false; video.preservesPitch = false; video.playbackRate = 4;
      try { await video.play(); } catch (e) {
        banner.textContent = "StoryBridge scout: click once to start"; ask.style.display = "grid";
        report({ error: "the scout window needs one click to play", needsClick: true });
      }
      if (!video.paused) { ask.style.display = "none"; report({ running: true }); }
      banner.textContent = "StoryBridge scout: watching ahead for the viewer. Keep this window visible (it may be small).";
      trying = false;
    };
    const kick = () => { if (cap && video.paused && !video.ended) video.play().then(() => { ask.style.display = "none"; report({ running: true }); }).catch(() => {}); else begin(); };
    banner.addEventListener("click", kick); ask.addEventListener("click", kick);
    document.addEventListener("pointerdown", kick, true);
    await begin();
    let ended = false, lastFrames = 0, starved = 0;
    setInterval(() => {
      if (!cap || ended) return;
      const st = cap.st, backlog = (st.received_to || 0) - (st.analysed_to || 0);
      // playing but no new pictures: Chrome stopped drawing this window (it is covered or minimised)
      starved = !video.paused && !isAd() && st.frames === lastFrames ? starved + 1 : 0;
      lastFrames = st.frames;
      st.error = starved >= 3 ? "the scout window is covered or minimised: keep it visible" : (st.error && /covered/.test(st.error) ? "" : st.error);
      if (video.ended) { ended = true; report({ ended: true, t: video.currentTime }); banner.textContent = "StoryBridge scout: done."; return; }
      if (backlog > 60 && !video.paused) video.pause();
      else if (backlog < 30 && video.paused) video.play().catch(() => { banner.textContent = "StoryBridge scout: click here once to continue"; });
      if (!video.paused && video.playbackRate !== 4) video.playbackRate = 4;
      report({ t: video.currentTime, rate: video.playbackRate, paused: video.paused, h: video.videoHeight, frames: st.frames,
               audio: st.audio, fed: st.fed, received_to: st.received_to, analysed_to: st.analysed_to, error: st.error, ad: isAd() });
    }, 1000);
    window.addEventListener("yt-navigate-finish", () => { if (!ended) { ended = true; report({ ended: true }); } });   // YouTube moved on
  }

  function panel(videoId) {
    document.getElementById("sb-panel")?.remove();
    const el = document.createElement("section");
    el.id = "sb-panel"; el.setAttribute("aria-label", "StoryBridge audio description");
    currentPanel = el; currentVid = videoId;
    el.innerHTML = `
      <style>
        /* a strip in the page right under the player: it never covers the video */
        #sb-panel { box-sizing: border-box; width: 100%; margin: 10px 0 4px; background: #0f1420; color: #eef1f6;
          border: 1px solid #39435a; border-radius: 10px; padding: 8px 12px; font: 13px/1.4 system-ui, sans-serif; }
        #sb-panel.floating { position: fixed; left: 0; right: 0; bottom: 0; margin: 0; border-radius: 0; z-index: 2147483000; }
        #sb-panel .row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
        #sb-panel .name { font-weight: 700; margin-right: 6px; white-space: nowrap; }
        #sb-panel button, #sb-panel select { font: inherit; border-radius: 7px; border: 1px solid #5b6680; background: #1b2232; color: #eef1f6; padding: 3px 8px; cursor: pointer; }
        #sb-panel button.go { border-color: #ffd35c; color: #ffd35c; }
        #sb-panel button:disabled { opacity: .5; cursor: default; }
        #sb-panel .spacer { flex: 1; }
        #sb-panel #sb-wide[aria-pressed="true"] { border-color: #7ee0d7; color: #7ee0d7; }
        #sb-panel .st { color: #9aa6bd; font-size: 12px; margin: 4px 0 0; }
        #sb-panel .dg { color: #7f8aa3; font: 11px/1.35 ui-monospace, Menlo, monospace; margin: 2px 0 0; overflow-wrap: anywhere; }
        #sb-panel .now { color: #ffd35c; margin: 4px 0 0; }
        #sb-panel .now:empty { display: none; }
        #sb-panel details { margin-top: 4px; color: #9aa6bd; font-size: 12px; }
        #sb-panel ol { margin: 4px 0 0; padding-left: 18px; max-height: 110px; overflow: auto; color: #c9d1e0; }
        #sb-panel [hidden] { display: none !important; }
        #sb-panel #sb-dlg { max-height: 280px; }
        /* the script, read like synced lyrics: the line being said is lit and kept in the middle */
        #sb-panel #sb-all-d > summary { font: 600 14px system-ui; color: #eef1f6; margin: 6px 0 4px; }
        #sb-panel .tb { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 6px; font-size: 12px; color: #9aa6bd; }
        #sb-panel .seg { display: inline-flex; border: 1px solid #39435a; border-radius: 999px; overflow: hidden; }
        #sb-panel .seg button { border: 0; border-radius: 0; background: transparent; color: #9aa6bd; padding: 3px 12px; }
        #sb-panel .seg button[aria-pressed="true"] { background: #7ee0d7; color: #0b1320; font-weight: 600; }
        #sb-panel .chip { display: inline-flex; gap: 5px; align-items: center; border: 1px solid #39435a; border-radius: 999px; padding: 2px 10px; cursor: pointer; }
        #sb-panel .chip:has(input:checked) { border-color: #7ee0d7; color: #7ee0d7; }
        #sb-panel .chip input { margin: 0; accent-color: #7ee0d7; }
        #sb-panel .wkf .ev { font-size: 11px; color: #8b95a7; margin-top: 4px; line-height: 1.4; }
        #sb-panel .chip.off { opacity: .45; cursor: not-allowed; border-color: #39435a; color: inherit; }
        #sb-panel #sb-all { list-style: none; padding: 40px 8px; margin: 0; max-height: 46vh; min-height: 220px; overflow: auto;
          border-radius: 8px; background: linear-gradient(#0b0f19, #0f1420 12%, #0f1420 88%, #0b0f19); scroll-behavior: smooth; }
        #sb-panel #sb-all li { display: grid; grid-template-columns: 52px 1fr auto; gap: 10px; align-items: baseline;
          padding: 10px 10px; min-height: 30px; border-radius: 8px; border-left: 3px solid transparent; transition: opacity .25s, background .25s, font-size .2s; }
        #sb-panel #sb-all li.ad + li.ad { margin-top: 2px; }
        #sb-panel #sb-all li.editing { background: #1d3350; border-left: 4px solid #ffd35c; color: #ffffff; opacity: 1;
          box-shadow: 0 0 0 1px #ffd35c55; }
        #sb-panel #sb-all li.ad { font-size: 15px; line-height: 1.45; color: #e8edf5; }
        #sb-panel #sb-all li.held { color: #7d879a; }
        #sb-panel #sb-all li.dlg { font-size: 12.5px; font-style: italic; color: #6f7a90; padding-top: 1px; padding-bottom: 1px; }
        #sb-panel #sb-all li.past { opacity: .45; }
        #sb-panel #sb-all li.cur { background: #16233a; border-left-color: #7ee0d7; color: #ffffff; font-size: 17px; opacity: 1; }
        #sb-panel #sb-all li.dlg.cur { background: transparent; border-left-color: #39435a; color: #c9d1e0; font-size: 13.5px; }
        #sb-panel #sb-all .t { all: unset; cursor: pointer; font: 13px ui-monospace, Menlo, monospace; color: #ffd35c; text-align: right; padding: 4px 2px; }
        #sb-panel #sb-all .t:focus-visible { outline: 2px solid #ffd35c; }
        #sb-panel #sb-all .tags { display: inline-flex; gap: 4px; margin-left: 6px; vertical-align: 1px; }
        #sb-panel #sb-all .tag { font: 600 10.5px system-ui; border-radius: 999px; padding: 1px 7px; background: #222c40; color: #9aa6bd; font-style: normal; }
        #sb-panel #sb-all .tag.over { background: #3a2a12; color: #ffc46b; }
        #sb-panel #sb-all .tag.no { background: #2a2f3a; color: #9aa6bd; }
        #sb-panel #sb-all .tag.ed { background: #12322f; color: #7ee0d7; }
        #sb-panel #sb-all .orig { display: block; margin-top: 3px; font-size: 12px; color: #8a93a6; }
        #sb-panel #sb-all .acts { display: inline-flex; gap: 4px; opacity: .85; }
        #sb-panel #sb-all li:hover .acts, #sb-panel #sb-all li:focus-within .acts { opacity: 1; }
        #sb-panel #sb-all .acts button { all: unset; cursor: pointer; font: 13px system-ui; padding: 6px 14px; border-radius: 999px; border: 1px solid #39435a; color: #c9d1e0; }
        #sb-panel #sb-all .acts button:hover { border-color: #7ee0d7; color: #7ee0d7; }
        #sb-panel #sb-all .acts button.pri { background: #7ee0d7; color: #0b1320; border-color: #7ee0d7; }
        #sb-panel #sb-all .acts button:focus-visible { outline: 2px solid #ffd35c; }
        #sb-panel #sb-all .wkf { grid-column: 1 / -1; }
        #sb-panel #sb-all li.editing .acts { display: none; }
        #sb-panel #sb-all li.editing .txt { font-size: 17px; font-weight: 600; outline: none; border-bottom: 1px dashed #ffd35c; cursor: text; }
        #sb-panel .wkf .thr { display: flex; flex-direction: column; gap: 6px; }
        #sb-panel .wkf .thr:empty { display: none; }
        #sb-panel .wkf .thr .me { align-self: flex-end; max-width: 75%; background: #2a3a52; color: #e8edf5; padding: 6px 12px; border-radius: 14px; font-size: 13.5px; }
        #sb-panel .wkf .thr .ai { display: flex; gap: 10px; align-items: center; border: 1px solid #39435a; border-radius: 12px; padding: 8px 12px; font-size: 14px; color: #e8edf5; }
        #sb-panel .wkf .thr .ai span { flex: 1; }
        #sb-panel .wkf .thr .warn { font-size: 12px; color: #e6b56a; }
        #sb-panel .wkf .cmp { background: #0f1a2a; border: 1px solid #39435a; border-radius: 16px; padding: 10px 12px; }
        #sb-panel .wkf .cmp:focus-within { border-color: #7ee0d7; }
        #sb-panel .wkf .cmp textarea { width: 100%; box-sizing: border-box; resize: none; border: 0; background: transparent; font: 14px system-ui; color: #e8edf5; padding: 2px 0; outline: none; }
        #sb-panel .wkf .bar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-top: 6px; }
        #sb-panel .wkf .bar .hint { margin-left: auto; font-size: 11.5px; color: #6f7a90; }
        #sb-panel .wkf .tool { all: unset; cursor: pointer; font: 12.5px system-ui; color: #c9d1e0; padding: 5px 10px; border-radius: 8px; border: 1px solid #2a3a52; }
        #sb-panel .wkf .tool:hover, #sb-panel .wkf .tool.on { border-color: #7ee0d7; color: #7ee0d7; }
        #sb-panel .wkf .tool:focus-visible, #sb-panel .wkf .send:focus-visible { outline: 2px solid #ffd35c; }
        #sb-panel .wkf .send { all: unset; cursor: pointer; width: 32px; height: 32px; border-radius: 50%; background: #d97757; color: #fff; font: 700 16px system-ui; text-align: center; line-height: 32px; }
        #sb-panel .wkf .pane { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; font-size: 12.5px; color: #9aa6bd; padding: 2px 4px; }
        #sb-panel .wkf ol.pane { display: block; }
        #sb-panel .wkf .pane.ev { font-size: 11.5px; line-height: 1.5; }
        #sb-panel .wkf { display: grid; gap: 8px; margin: 10px 0 4px 0; }
        #sb-panel .wkf textarea, #sb-panel .wkf input { font: 13px system-ui; background: #0f1a2a; color: #e8edf5; border: 1px solid #2a3a52; border-radius: 4px; padding: 4px; }
        #sb-panel .wkf .row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
        #sb-panel .wkf .row button { all: unset; cursor: pointer; font: 13px system-ui; color: #0b1320; background: #7ee0d7; border-radius: 4px; padding: 6px 12px; }
        #sb-panel .wkf .row button.alt { background: #2a3a52; color: #e8edf5; }
        #sb-panel .wkf .msg { font-size: 12px; color: #e6b56a; }
        #sb-panel .wkf ol { margin: 0; padding-left: 18px; font-size: 12px; color: #9aa6bd; }
        #sb-panel .pair { display: flex; gap: 12px; align-items: center; margin: 6px 0 2px; color: #c9d1e0; }
        #sb-panel .pair svg { display: block; width: 132px; height: 132px; border-radius: 4px; }
        #sb-panel .pair .code { font: 700 20px ui-monospace, Menlo, monospace; letter-spacing: 3px; color: #ffd35c; }
        #sb-panel .pair .mono { font: 12px ui-monospace, Menlo, monospace; overflow-wrap: anywhere; }
        #sb-cover { position: absolute; inset: 0; z-index: 70; display: grid; place-items: center; background: rgba(8,11,18,.92);
          color: #eef1f6; font: 600 18px/1.5 system-ui, sans-serif; text-align: center; padding: 24px; }
        #sb-cover small { display: block; font: 400 13px system-ui, sans-serif; color: #9aa6bd; margin-top: 6px; }
      </style>
      <div class="row">
        <span class="name">StoryBridge</span>
        <button id="sb-start" class="go">Start audio description</button>
        <select id="sb-lang" aria-label="Description language"><option value="en">English</option><option value="zh">中文（台灣）</option></select>
        <select id="sb-out" aria-label="Speak descriptions on"><option value="computer">Speak on this computer</option><option value="phone">Speak on my phone</option></select>
        <select id="sb-ovl" aria-label="When to describe" title="Test: describe every moment, over the dialogue too"><option value="pauses">Only in pauses</option><option value="all">Always (test)</option></select>
        <label title="Start by itself on every YouTube video"><input type="checkbox" id="sb-auto"> Auto-start</label>
        <span id="sb-ctl" class="row" hidden>
          <button id="sb-play" hidden>Play</button>
          <button id="sb-ask" title="Alt+A">Ask</button>
          <button id="sb-voice" aria-pressed="true" title="Alt+D">Descriptions on</button>
          <button id="sb-stop">Stop</button>
          <button id="sb-redo" hidden title="Analyse this film again from the start (about an hour); the current result is kept as a backup on the server">Re-make AD</button>
        </span>
        <span class="spacer"></span>
        <button id="sb-wide" aria-pressed="false" title="Wide: YouTube's suggestions go below, the script gets the room (theater mode)">⇔ Wide</button>
        <button id="sb-x" title="Hide StoryBridge" aria-label="Hide StoryBridge">×</button>
      </div>
      <form id="sb-askf" class="row" hidden>
        <input id="sb-q" type="text" size="50" aria-label="Your question about the picture (the film is paused)" placeholder="Ask about the picture…">
        <button type="submit">Ask</button><button type="button" id="sb-askx">Go on watching</button>
      </form>
      <div id="sb-pair" class="pair" hidden>
        <div id="sb-qr" aria-hidden="true"></div>
        <div><b>Descriptions on your phone</b> (the film's sound stays on this computer; put the phone's earbud in).<br>
          Scan this code with the phone's camera, or open <span id="sb-purl" class="mono"></span> on the phone and type the code
          <b id="sb-code" class="code"></b>.<br><span id="sb-pst">Waiting for the phone…</span></div>
      </div>
      <button type="button" id="sb-keep" hidden>Keep preparing in the background (share this tab)</button>
      <p class="st" id="sb-status" role="status">With Auto-start on, this video is sent to the StoryBridge server for description; otherwise nothing is sent until you press Start.</p>
      <p class="dg" id="sb-diag"></p>
      <p class="now" id="sb-now" aria-live="polite"></p>
      <details><summary>Recent descriptions</summary><ol id="sb-list" aria-label="Recent descriptions"></ol></details>
      <details id="sb-all-d" open><summary><span id="sb-all-h">Script</span> (<span id="sb-all-n">0</span>)</summary>
        <div class="tb">
          <span class="seg" role="group" id="sb-verg" aria-label="Version"><button type="button" data-v="edited" aria-pressed="true">Edited</button><button type="button" data-v="original" aria-pressed="false">AI original</button></span>
          <select id="sb-ver" hidden><option value="edited">edited</option><option value="original">original</option></select>
          <span id="sb-ver-n"></span>
          <label class="chip"><input type="checkbox" id="sb-wiki"> <span id="sb-wiki-l">Edit</span></label>
          <label class="chip"><input type="checkbox" id="sb-showdlg" checked> <span id="sb-showdlg-l">Dialogue</span></label>
          <label class="chip"><input type="checkbox" id="sb-follow" checked> <span id="sb-follow-l">Follow playback</span></label>
          <select id="sb-flt" aria-label="Show"><option value="all">All</option><option value="said">Said</option><option value="held">Not said</option><option value="edited">Changed</option></select>
        </div>
        <ol id="sb-all" aria-label="The script in film order: descriptions and dialogue; press a time to go there"></ol></details>
      <details><summary>Dialogue read from the film (<span id="sb-dlg-n">0</span>)</summary>
        <ol id="sb-dlg" aria-label="The dialogue the server read, with its times"></ol></details>
      <details><summary>The story so far</summary><p id="sb-story" class="st"></p></details>`;
    // under the player (in the page, so it never covers the video); a thin bar at the window's bottom otherwise
    const place = () => {
      if (currentPanel !== el) return;                 // replaced: stay gone
      const below = document.querySelector("ytd-watch-flexy #below") || document.querySelector("#below");
      if (below) { if (el.parentElement !== below) below.prepend(el); el.classList.remove("floating"); }
      else if (!el.isConnected) { el.classList.add("floating"); document.body.appendChild(el); }
    };
    place();
    setTimeout(place, 1500); setTimeout(place, 4000);   // YouTube builds that part of the page late
    const $ = (id) => el.querySelector("#" + id);
    // one place for each setting: language and output live here and are remembered; the server address lives in
    // the toolbar icon, and without it Start is not offered
    settingsOf().then((s) => {
      if (s.lang) $("sb-lang").value = s.lang;
      if (s.out) $("sb-out").value = s.out;
      if (s.ovl) $("sb-ovl").value = s.ovl;
      $("sb-auto").checked = s.autoStart !== false;     // on unless the viewer turned it off
      if (!s.server) {
        $("sb-start").disabled = true;
        $("sb-status").textContent = "First set the server address: click the StoryBridge icon in Chrome's toolbar (top right).";
      } else if ($("sb-auto").checked) autoStart();
    });
    $("sb-auto").addEventListener("change", () => { try { chrome.storage.sync.set({ autoStart: $("sb-auto").checked }); } catch (e) {} });

    // Auto-start: at once if the page may start sound (the viewer clicked their way here); otherwise at the
    // viewer's first click or key press anywhere on the page (Chrome allows sound only after one)
    function autoStart() {
      if (session || stoppedHere || currentPanel !== el) return;
      const ctx = wakeAudio();
      setTimeout(() => {
        if (session || stoppedHere || currentPanel !== el) return;
        if (ctx.state === "running") return $("sb-start").click();
        $("sb-status").textContent = "StoryBridge will start at your first click or key press on this page.";
        const go = () => {
          document.removeEventListener("pointerdown", go, true); document.removeEventListener("keydown", go, true);
          wakeAudio(); if (!session && !stoppedHere) $("sb-start").click();
        };
        document.addEventListener("pointerdown", go, true); document.addEventListener("keydown", go, true);
      }, 300);
    }
    const remember = () => { try { chrome.storage.sync.set({ lang: $("sb-lang").value, out: $("sb-out").value, ovl: $("sb-ovl").value }); } catch (e) {} };
    $("sb-lang").addEventListener("change", remember);
    $("sb-ovl").addEventListener("change", remember);
    $("sb-out").addEventListener("change", remember);
    try {                                              // the address set in the icon takes effect here at once
      chrome.storage.onChanged.addListener((ch) => {
        if (ch.server && el.isConnected && ch.server.newValue) {
          $("sb-start").disabled = false; $("sb-status").textContent = "Server set.";
          if ($("sb-auto").checked) autoStart();
        }
      });
    } catch (e) {}
    $("sb-x").onclick = () => { el.hidden = true; };
    // wide: in theater mode YouTube's suggestions column goes under the panel, which gets the page's full width
    if (!document.getElementById("sb-wide-css")) {
      const css = document.createElement("style"); css.id = "sb-wide-css";
      css.textContent = `html.sb-wide ytd-watch-flexy[theater] #columns.ytd-watch-flexy { flex-direction: column !important; }
        html.sb-wide ytd-watch-flexy[theater] #primary.ytd-watch-flexy { max-width: none !important; width: auto !important; padding-right: 0 !important; }
        html.sb-wide ytd-watch-flexy[theater] #secondary.ytd-watch-flexy { width: auto !important; max-width: none !important; min-width: 0 !important; }`;
      document.head.append(css);
    }
    const wideOn = (on) => { document.documentElement.classList.toggle("sb-wide", on); $("sb-wide").setAttribute("aria-pressed", String(on)); };
    wideOn(localStorage.getItem("sb-wide") !== "0");
    $("sb-wide").onclick = () => {
      const on = !document.documentElement.classList.contains("sb-wide");
      localStorage.setItem("sb-wide", on ? "1" : "0"); wideOn(on);
      // only theater mode has room for it: switched on here when the viewer asks for wide
      if (on && !document.querySelector("ytd-watch-flexy")?.hasAttribute("theater")) document.querySelector(".ytp-size-button")?.click();
    };
    let starting = false, freshNext = false, redoArmed = null;
    // a film prepared before is read from the server's cache; Re-make AD asks once more, then analyses it again
    $("sb-redo").onclick = () => {
      const b = $("sb-redo"), zh = $("sb-lang").value === "zh";
      if (!redoArmed) {
        b.textContent = zh ? "確定重新產生？（約 1 小時，再按一次）" : "Re-make it? (about an hour; press again)";
        redoArmed = setTimeout(() => { redoArmed = null; b.textContent = zh ? "重新產生 AD" : "Re-make AD"; }, 5000);
        return;
      }
      clearTimeout(redoArmed); redoArmed = null; freshNext = true; $("sb-start").click();
    };
    $("sb-start").onclick = async () => {
      wakeAudio();                                     // now, while the click still counts (see wakeAudio)
      askKeepAlive(videoId, freshNext);                // so is this (see askKeepAlive)
      if (starting) return;
      starting = true; $("sb-start").disabled = true;
      try {
        if (session) session.stop();
        const fresh = freshNext; freshNext = false;
        const s_ = await start(videoId, $, fresh);
        if (currentPanel !== el) s_.stop();            // this bar was replaced while starting
        else session = s_;
      }
      finally { starting = false; $("sb-start").disabled = false; }
    };
  }

  async function start(videoId, $, fresh = false) {
    const settings = await settingsOf();
    let voiceNote = "";                               // set while the computer's voice does not answer
    let rawStatus = "";
    const status = (s) => { rawStatus = s; $("sb-status").textContent = voiceNote ? `${voiceNote} · ${s}` : s; };
    let video;
    // only the main player's video: YouTube's hover previews (#inline-player) use the same class
    try { video = await waitFor(() => document.querySelector("#movie_player video.html5-main-video") || document.querySelector("#movie_player video")); }
    catch (e) { status("Cannot find the YouTube player on this page."); return { stop() {} }; }
    const player = document.getElementById("movie_player");
    const isAd = () => !!player?.classList.contains("ad-showing");
    // Chinese: the server's translation of each checked line, spoken by a Taiwan (or other Chinese) voice;
    // a line whose translation is not ready (or was refused) is not spoken in English instead
    const zhOn = () => $("sb-lang").value === "zh";
    const T = (en, zh_) => zhOn() ? zh_ : en;
    if (isAd()) { status("Waiting for the ad to finish…"); await waitFor(() => !isAd(), 180000).catch(() => {}); }
    if (!isFinite(video.duration) || video.duration <= 0) await waitFor(() => isFinite(video.duration) && video.duration > 0).catch(() => {});
    if (!isFinite(video.duration) || video.duration <= 0) { status("This video has no fixed length (a live stream?): StoryBridge cannot prepare it."); return { stop() {} }; }
    status("Connecting…");
    // one way to watch: this player runs through the video at 4x first (Loading), then the film plays with the
    // descriptions placed in its gaps; the server keeps the result for the next viewer. Nothing is downloaded: the
    // player is the only source
    // the video's own description (a synopsis, the cast, the characters' roles): context for the server's story pass
    const about = await fetch(location.href, { credentials: "include" }).then((r) => r.text())
      .then((h) => { const m = h.match(/"shortDescription":"((?:[^"\\]|\\.)*)"/); return m ? JSON.parse(`"${m[1]}"`) : ""; })
      .catch(() => "");
    const ses = await api("session", { video_id: videoId, duration: video.duration, title: document.title.replace(/ - YouTube$/, ""),
                                       about: about.slice(0, 5000), overlap: $("sb-ovl").value, fresh });
    if (ses.error || !ses.sid) { status(ses.error || "The server did not start a session."); return { stop() {} }; }
    const sid = ses.sid;
    $("sb-ctl").hidden = false;
    $("sb-redo").hidden = !ses.cached;                // only a film read from the cache can be made again
    $("sb-redo").textContent = $("sb-lang").value === "zh" ? "重新產生 AD" : "Re-make AD";
    // how fast this computer's voice really speaks, measured silently (volume 0) before lines are scheduled:
    // a line planned for a 3-s gap must also take 3 s to say
    let wps = null, cps = null, lag = 0.3;             // lag: seconds from "speak" to the first sound (measured)
    // the voice: made on the server (pipeline/tts.py), the same natural voice for every viewer and on a paired phone;
    // this computer's own voice only when the server has none (speaker.js: SBVoice)
    try { voiceCtx(); } catch (e) {}               // made now, while the Start click (if any) still counts
    const voiceOut = SBVoice({ fetch: (text) => api("tts", { sid, text }), ctx: voiceCtx });
    const hush = () => { voiceOut.stop(); speechSynthesis.cancel(); };   // cut what is being said
    const probeEn = "A man in a dark coat walks slowly across the old stone bridge at night.";
    const probeZh = "一名穿著深色外套的男子，在夜裡慢慢走過古老的石橋。";
    function browserCalibration() {
      try {
        // measured with the voice and speed that will say the lines (utterances() in speaker.js)
        const probe = probeEn;
        const [u] = utterances(probe, 0);
        let t0 = 0; const asked = performance.now();
        u.onstart = () => { t0 = performance.now(); lag = Math.min(0.8, Math.max(0, (t0 - asked) / 1000)); };
        u.onend = () => { if (t0) { const r = probe.split(/\s+/).length / ((performance.now() - t0) / 1000); if (r > 1.2 && r < 5) wps = r; } };
        speechSynthesis.speak(u);
        const zp = probeZh;
        if (pickVoice("zh")) {
          const [z] = utterances(zp, 0);
          let z0 = 0; z.onstart = () => { z0 = performance.now(); };
          z.onend = () => { if (z0) { const r = zhUnits(zp) / ((performance.now() - z0) / 1000); if (r > 1.5 && r < 9) cps = r; } };
          speechSynthesis.speak(z);
        }
      } catch (e) {}
    }
    // how fast the voice speaks, exactly: the server's audio of the probe lines has a known length
    voiceOut.load(probeEn).then((b) => {
      if (!b) return browserCalibration();
      wps = probeEn.split(/\s+/).length / b.speech; lag = 0.05;
      voiceOut.load(probeZh).then((z) => { if (z) cps = zhUnits(probeZh) / z.speech; });
    });
    // the video's own captions (asked of the page script, page.js): the dialogue, used to learn who is called what
    {
      const id = Math.random().toString(36).slice(2);
      const got = new Promise((res) => {
        const h = (e) => { if (e.source === window && e.data?.type === "sb-captions" && e.data.id === id) { window.removeEventListener("message", h); res(e.data); } };
        window.addEventListener("message", h); setTimeout(() => { window.removeEventListener("message", h); res({ events: [] }); }, 8000);
      });
      window.postMessage({ type: "sb-get-captions", id }, "*");
      // also when there are none: the server then checks the sound itself for words (a voice is not always dialogue)
      got.then((r) => api("captions", { sid, events: r.events || [], lang: r.lang, kind: r.kind }));
    }

    // seeked starts true: the server begins its analysis from 0:00, where Start puts the film
    let S = null, held = false, seeked = true; let S_notCachedTold = false;
    let stopped = false, voice = true, quietSeek = false;
    // -- where descriptions are spoken: here, or on a paired phone (its earbud; the film's sound stays here). Until
    //    the phone connects, or if it drops out, this computer speaks: a blind viewer is never left in silence.
    const outPhone = () => $("sb-out").value === "phone";
    const phoneSpeaks = () => outPhone() && !!S?.phone?.connected;
    let phoneDucked = false, phoneWas = false, lastErr = "", rtt = 0, codeSaid = false;
    (function showPair() {
      if (!ses.code || !settings.server) return;
      try {
        const u = new URL(settings.server);
        u.pathname = u.pathname.replace(/\/+$/, "") + "/phone";
        const plain = u.origin + u.pathname;          // without the access token: safe to show and to type
        u.searchParams.set("code", ses.code);
        $("sb-qr").innerHTML = SBQR.svg(u.toString(), 3);   // made here: the link never goes to a QR service
        $("sb-purl").textContent = plain; $("sb-code").textContent = ses.code;
      } catch (e) { $("sb-purl").textContent = `(the server address is not valid: ${e.message})`; }
    })();
    // -- where pictures and sound come from: the scout window; this player itself only if the scout fails ------
    let cap = null, gainNode = null, via = ses.cached ? "cache" : USE_SCOUT ? "scout" : "own", scoutInfo = {}, scoutFrom = video.currentTime;
    let loading = !ses.cached;
    // ready before: no share needed (and none asked next time); to be prepared (a newer server): asked next time
    try { ses.cached ? localStorage.setItem(`sb-ready-${videoId}`, "1") : localStorage.removeItem(`sb-ready-${videoId}`); } catch (e) {}
    if (ses.cached) endKeepAlive();
    // the film was ready before but this server prepares it again (a newer version): the Start click skipped the
    // share, so it is asked now (still within the click), else one click on this button asks it
    if (!ses.cached && !keepWanted && !keepAliveOn()) {
      askKeepAlive(videoId, true);
      if (!keepWanted) {
        const kb = $("sb-keep"); kb.hidden = false;
        kb.onclick = () => { askKeepAlive(videoId, true); kb.hidden = true; };
      }
    }
    // Start always means the film from 0:00: YouTube resumes where this account last stopped (watch history),
    // which would begin the descriptions mid-film without the story before it
    if (video.currentTime > 0.5) { quietSeek = true; video.currentTime = 0; }   // quietSeek only if a seek will fire
    const p0 = 0;
    const screenBox = { left: screen.availLeft || 0, top: screen.availTop || 0, width: screen.availWidth, height: screen.availHeight };
    function openScout(from) {
      scoutFrom = from; scoutInfo = {};
      try { chrome.runtime.sendMessage({ type: "scout-open", sid, videoId, start: from, screen: screenBox }, (r) => {
        void chrome.runtime.lastError; if (r?.error) fallback("it could not be opened: " + r.error); }); }
      catch (e) { fallback(e.message); }
    }
    const onScoutMsg = (m) => {
      if (!m || m.type !== "scout-status") return;
      Object.assign(scoutInfo, m);
      if (m.needsClick && via === "scout") status("Click the StoryBridge scout window (bottom right) once to start it.");
      if (m.running) { scoutInfo.error = ""; status("The scout is watching ahead."); }
      if (m.gone && via === "scout" && !stopped && !scoutInfo.ended) fallback("its window was closed");
    };
    chrome.runtime.onMessage.addListener(onScoutMsg);
    async function fallback(why) {
      if (via !== "scout" || stopped) return;
      via = "own";
      try { chrome.runtime.sendMessage({ type: "scout-close" }, () => void chrome.runtime.lastError); } catch (e) {}
      status(`Scout window not used (${why}): describing from this player instead.`);
      try { cap = await capture(video, sid, isAd); gainNode = cap.gain; }
      catch (e) { status("Cannot read this video's sound: " + e.message); return; }
      seeked = true;
      if (loading) { target = ownTarget; beginOwnLoading(); }
    }
    if (via === "scout") {
      openScout(p0);
      status("Opening the scout window (bottom right). If it asks, click it once.");
      setTimeout(() => { if (via === "scout" && !stopped && (S?.received_to || 0) < p0 + 3)
        fallback(scoutInfo.error || "no pictures arrived from it in 45 s"); }, 45000);
    }

    if (via === "own") {
      try { cap = await capture(video, sid, isAd); gainNode = cap.gain; }
      catch (e) { status("Cannot read this video's sound: " + e.message); loading = false; }
    }

    // -- Loading: this player runs ahead to the end at 4x (the fastest Chrome still plays sound at) behind a cover,
    //    silent to the viewer, then returns to where the viewer was; the viewer waits, the cover shows how long
    const rest = Math.max(0, video.duration - p0);
    // stop 2.5 s short of the end: an ended video makes YouTube autoplay the next one, and the session goes with it
    const ownTarget = Math.max(p0, Math.min(video.duration - 2.5, p0 + rest));
    let target = via === "scout" ? Math.min(video.duration - 0.5, p0 + Math.min(rest, 60)) : ownTarget;
    const rate = 4;
    let speed = null, lastA = null, lastAnalysed = -1, lastMoved = performance.now();
    // the finishing passes after the last picture (story, whole-film revision, review, Chinese) take time of their own,
    // in proportion to the film: seconds of finishing per second of film, as measured on the last preparation
    const FINISH = 0.37;      // a test film (27 min): about 10 min after the last picture (v75, with the revision pass)
    const FINISH_MAX = 0.8;   // more than this was a stall (v91 waited at 26:53 for the last seconds), not finishing
    const finRatio = () => Math.min(FINISH_MAX, Number(localStorage.getItem("sb-finish")) || FINISH);
    let finStart = null;
    const wasLoading = loading;
    const prepared = (t) => ses.cached || (wasLoading && t >= p0 - 1 && t <= target + 1);                    // seconds of film analysed per second of waiting (for the ETA)
    let cover = null;
    function showCover() {
      if (cover) return;
      cover = document.createElement("div"); cover.id = "sb-cover";
      cover.innerHTML = `<div>StoryBridge is preparing descriptions…<small id="sb-cover-p">starting</small></div>`;
      player?.appendChild(cover);
    }
    // at 4x a half-second check overshoots by 2 s of film: stop on every time update instead
    const stopAtTarget = () => { if (loading && via === "own" && video.currentTime >= target && !video.paused) video.pause(); };
    video.addEventListener("timeupdate", stopAtTarget);
    function beginOwnLoading() {
      showCover();
      if (gainNode) gainNode.gain.value = 0;
      video.preservesPitch = false; video.playbackRate = rate; video.play().catch(() => {});
    }
    if (loading && via === "own") beginOwnLoading();
    else if (loading) { showCover(); held = true; video.pause(); }
    // a hidden tab gets no pictures (Chrome stops requestVideoFrameCallback) while its sound goes on: the film was
    // then not cached ("only 93% of the pictures arrived"). Preparing waits while the tab is hidden.
    let hidPaused = false;
    const hidePause = () => { if (loading && document.hidden && !video.paused) { hidPaused = true; video.pause(); } };
    document.addEventListener("visibilitychange", () => {
      if (!loading || via !== "own") return;
      if (document.hidden) {
        if (!keepAliveOn()) return hidePause();
        // shared, so still drawn: going on, checked after 3 s (pictures must still come, else as before)
        const n0 = cap?.st.frames || 0;
        setTimeout(() => { if (document.hidden && (!keepAliveOn() || (cap?.st.frames || 0) <= n0)) hidePause(); }, 3000);
      }
      else if (hidPaused) { hidPaused = false; video.play().catch(() => {}); }
    });
    // the share ended by the viewer (Chrome's "Stop sharing") while the tab is hidden: as before
    document.addEventListener("sb-keep-end", hidePause);
    function endLoading(say) {
      loading = false; endKeepAlive(); $("sb-keep").hidden = true;
      try { localStorage.setItem(`sb-ready-${videoId}`, "1"); } catch (e) {}
      if (speed > 0.05) try { localStorage.setItem("sb-pace", String(speed)); } catch (e) {}
      if (finStart && target - p0 > 300) try {       // a whole film's finishing, measured: the next estimate uses it
        const r = ((performance.now() - finStart) / 1000) / (target - p0);   // a stall is not kept as the norm
        if (r <= FINISH_MAX) localStorage.setItem("sb-finish", String(r)); } catch (e) {}
      if (via === "own") {
        video.pause(); quietSeek = true; video.currentTime = p0;
        video.playbackRate = 1; video.preservesPitch = true;
        if (gainNode) gainNode.gain.value = 1;
      }
      cover?.remove(); cover = null; held = false;
      status("Ready: descriptions are placed in the gaps ahead.");
      // ready by the time promised: the viewer is asked (they may have gone away); later than promised (the delay
      // was explained, see tick): it starts as said. Said before the film starts, so it covers none of its words
      let go = false; const play = () => { if (!go && !stopped) { go = true; $("sb-play").hidden = true; video.play().catch(() => {}); } };
      if (!say && performance.now() <= dueAt) {
        const b = $("sb-play");
        b.hidden = false; b.onclick = play; b.focus();
        video.addEventListener("play", () => { go = true; b.hidden = true; }, { once: true });
        announce(T("Ready. Start the video? Press Enter to play.", "準備好了，要開始播放嗎？按 Enter 開始播放。"));
        return;
      }
      announce(say || T("Ready. The video starts now.", "準備好了，影片開始播放。"), play);
      setTimeout(play, 6000);
    }

    // -- speaking ----------------------------------------------------------------------------------------
    let vol = video.volume, ducked = false;
    // level: the film's volume under a line, from the server (lower where the film is loud, less where it is
    // quiet: the tutorial's ducking by loudness); 0.35 when it has none (live lines, announcements)
    const duck = (on, level) => {
      if (on && !ducked) { vol = video.volume; video.volume = Math.min(vol, level ?? 0.35); ducked = true; }
      else if (!on && ducked) { video.volume = vol; ducked = false; }
    };
    // every description with its moment, in film order (the panel's "All descriptions"): when it is said, or, not
    // placed in a gap (yet), when its picture is on screen; pressing the time goes there
    // the AD wiki: a describer accepts, edits or has the model rewrite a line; the server keeps every version
    let wikiOpen = null, lastLines = [];
    // no editing before the whole AD is done: lines still change while the film is prepared
    const adDone = () => ses.cached || !!S?.ad_done;
    const wikiOn = () => adDone() && $("sb-wiki")?.checked;
    const original = () => $("sb-ver")?.value === "original";
    function wikiForm(l, li) {
      // like a chat box: the line itself is edited in place (Enter saves); below it, requests to the AI and its
      // proposals as a conversation (a follow-up builds on the last proposal); the rarely used tools are small buttons
      const open = li.querySelector(".wkf");
      if (open) { li.querySelector(".txt")?.focus(); return; }
      document.querySelectorAll("#sb-all li.editing").forEach((x) => { x.classList.remove("editing"); x.querySelector(".wkf")?.remove();
        const t = x.querySelector(".txt"); if (t) t.contentEditable = "false"; });
      wikiOpen = l.id;
      const cur = zhOn() ? (l.say_zh || l.zh || l.say || l.text) : (l.say || l.text);
      const txt = li.querySelector(".txt");
      const f = document.createElement("div"); f.className = "wkf";
      f.innerHTML = `<div class="thr" aria-live="polite"></div>
        <div class="cmp">
          <textarea class="ins" rows="1" aria-label="${T("Ask the AI to rewrite it", "請 AI 改寫")}" placeholder="${T("Ask the AI how to change it: shorter / he is 阿明 / say that she has died", "告訴 AI 怎麼改：更短／他是阿明／說明她已過世")}"></textarea>
          <div class="bar">
            <button type="button" class="tool tm-b" aria-expanded="false"${l.say_at == null ? " hidden" : ""}>⏱ <span class="tm-v"></span></button>
            <button type="button" class="tool ev-b" aria-expanded="false"${l.evidence ? "" : " hidden"}>${T("Evidence", "依據")}</button>
            <button type="button" class="tool hi-b" aria-expanded="false"${(l.history || []).some((v) => v.how !== "accepted") ? "" : " hidden"}>${T("History", "紀錄")}</button>
            <button type="button" class="tool say-b">${l.say_at != null ? T("Don't say", "不念") : T("Say it", "要念")}</button>
            <input class="who" size="8" aria-label="${T("Your name, shown in the history", "你的名字（記在修改紀錄）")}" placeholder="${T("your name", "你的名字")}">
            <span class="hint">${T("Edit the words above, Enter saves · Esc closes", "改上面的字按 Enter 儲存 · Esc 關閉")}</span>
            <button type="button" class="send" aria-label="${T("Send to the AI", "送給 AI")}">↑</button>
          </div>
        </div>
        <div class="pane tm" hidden>${T("Said at", "念的時間")}
          <input class="at" size="7" aria-label="${T("Said at (minutes:seconds)", "念的時間（分:秒）")}">
          <button type="button" class="tool back">−1 s</button><button type="button" class="tool fwd">+1 s</button>
          <button type="button" class="tool pic">${T("At its picture", "對齊畫面")} (${fmt(l.seen)})</button>
          <button type="button" class="tool on settime">${T("Set time", "改時間")}</button></div>
        <div class="pane ev" hidden></div>
        <ol class="pane hist" hidden aria-label="${T("Versions", "版本")}"></ol>
        <p class="msg" aria-live="polite"></p>`;
      const ins = f.querySelector(".ins"), msg = f.querySelector(".msg"), who = f.querySelector(".who"), thr = f.querySelector(".thr");
      who.value = localStorage.getItem("sb-editor") || ""; who.hidden = !!who.value;   // asked once, then remembered
      const lang = zhOn() ? "zh" : "en";
      const send = async (body) => {
        if (who.value.trim()) localStorage.setItem("sb-editor", who.value.trim());
        msg.textContent = T("Working…", "處理中…");
        const r = await api("edit", { sid, id: l.id, lang, editor: who.value.trim(), ...body });
        if (r.error) { msg.textContent = r.error; return null; }
        msg.textContent = ""; return r;
      };
      const close = () => { wikiOpen = null; showAll(lastLines); };
      const done = (r) => { if (!r?.line) return;
        Object.assign(l, r.line); close();
        if (r.over) announce(T(`Saved. It runs ${r.over} s into the next dialogue.`, `已儲存。這句會蓋過下一句對白 ${r.over} 秒。`)); };
      // the line itself: edited in place
      if (txt) {
        txt.contentEditable = "plaintext-only"; txt.spellcheck = false;
        txt.onkeydown = async (e) => {
          if (e.key === "Escape") { e.preventDefault(); close(); return; }
          if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
            e.preventDefault(); const v = txt.textContent.trim();
            if (!v || v === cur) { msg.textContent = v ? T("Not changed.", "沒有修改。") : T("The line is empty.", "句子是空的。"); return; }
            done(await send({ action: "set", text: v }));
          }
        };
      }
      // the AI, as a conversation: each request with the proposal it gave; Apply saves that proposal
      const turns = [];
      const bubble = (text, cls) => { const d = document.createElement("div"); d.className = cls; d.textContent = text; thr.append(d); return d; };
      const ask = async () => {
        const q = ins.value.trim(); if (!q) { ins.focus(); return; }
        const instruction = turns.length
          ? `${turns.map((x) => x.q).join(" / ")} → ${T("your last proposal", "你上一個建議")}: ${turns[turns.length - 1].p} → ${T("now", "現在")}: ${q}`
          : q;
        bubble(q, "me"); ins.value = ""; ins.style.height = "";
        const r = await send({ action: "rewrite", instruction });
        if (!r?.proposal) return;
        turns.push({ q, p: r.proposal });
        const d = bubble("", "ai"); const sp = document.createElement("span"); sp.textContent = r.proposal;
        const ap = document.createElement("button"); ap.type = "button"; ap.className = "tool on"; ap.textContent = T("Apply", "套用");
        ap.onclick = async () => done(await send({ action: "set", text: r.proposal }));
        d.append(sp, ap);
        if (r.warning) bubble(T(`It changed words a describer checked (${r.warning.split(": ").pop()}): check before applying.`,
                                `AI 改動了已確認的文字（${r.warning.split(": ").pop()}），套用前請確認。`), "warn");
        ins.focus();
      };
      f.querySelector(".send").onclick = ask;
      ins.onkeydown = (e) => {
        if (e.key === "Escape") { e.preventDefault(); close(); }
        else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
      };
      ins.oninput = () => { ins.style.height = "auto"; ins.style.height = Math.min(ins.scrollHeight, 120) + "px"; };
      // the small tools: each opens its own pane
      const pane = (btn, sel) => { const p = f.querySelector(sel); f.querySelector(btn).onclick = (e) => {
        p.hidden = !p.hidden; e.currentTarget.setAttribute("aria-expanded", String(!p.hidden)); e.currentTarget.classList.toggle("on", !p.hidden); }; };
      pane(".tm-b", ".pane.tm"); pane(".ev-b", ".pane.ev"); pane(".hi-b", ".pane.hist");
      f.querySelector(".say-b").onclick = async () => {
        const r = await send({ action: l.say_at != null ? "hold" : "place" });
        if (r?.line) { const placed = r.line.say_at != null; done(r);
          announce(!placed ? T("Held back: it will not be said.", "已改成不念。") : r.line.over_quiet
            ? T(`Placed at ${fmt(r.line.say_at)}, over the dialogue (the film is turned down).`, `已排在 ${fmt(r.line.say_at)}，會蓋過對白（原片音量調低）。`)
            : T(`Placed at ${fmt(r.line.say_at)}, in a pause.`, `已排在 ${fmt(r.line.say_at)} 的空檔。`)); }
      };
      // the time it is said: m:ss.s, nudged by a second, or back at its picture
      const atIn = f.querySelector(".at"), mmss = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
      const parse = (v) => { const m = String(v).trim().match(/^(?:(\d+):)?(\d+(?:\.\d+)?)$/); return m ? (+(m[1] || 0)) * 60 + (+m[2]) : NaN; };
      if (l.say_at != null) { atIn.value = mmss(l.say_at); f.querySelector(".tm-v").textContent = mmss(l.say_at); }
      const nudge = (d) => { const v = parse(atIn.value); if (isFinite(v)) { atIn.value = mmss(Math.max(0, v + d)); video.currentTime = Math.max(0, v + d - 1); } };
      f.querySelector(".back").onclick = () => nudge(-1);
      f.querySelector(".fwd").onclick = () => nudge(1);
      f.querySelector(".pic").onclick = () => { atIn.value = mmss(l.seen); };
      f.querySelector(".settime").onclick = async () => {
        const v = parse(atIn.value);
        if (!isFinite(v)) { msg.textContent = T("Write the time as m:ss, e.g. 12:44.5", "時間請寫成 分:秒，例如 12:44.5"); return; }
        const r = await send({ action: "time", at: v });
        if (r?.line) { done(r); announce(r.line.over_quiet ? T(`Moved to ${mmss(v)}: over the dialogue (the film is turned down).`, `已改到 ${mmss(v)}：會蓋過對白（原片音量調低）。`)
                                                         : T(`Moved to ${mmss(v)}, in a pause.`, `已改到 ${mmss(v)}，在空檔裡。`)); }
      };
      const hist = f.querySelector(".hist");
      (l.history || []).forEach((v, i) => {
        if (v.how === "accepted") return;
        const h = document.createElement("li");
        const moved = v.how === "moved";
        if (["placed", "held back"].includes(v.how)) {
          h.textContent = `${HOW_ZH[v.how] && zhOn() ? HOW_ZH[v.how] : v.how}${v.by ? " · " + v.by : ""}`; hist.append(h); return; }
        h.textContent = moved ? `${T("moved", "改時間")} ${fmt(v.from)} → ${fmt(v.to)}${v.by ? " · " + v.by : ""} `
          : `${zhOn() ? (HOW_ZH[v.how] || (v.how === "AI draft" ? "AI 初稿" : v.how)) : v.how}${v.by ? " · " + v.by : ""}：${(zhOn() ? v.say_zh || v.zh : null) || v.say || v.text} `;
        const b = document.createElement("button"); b.type = "button"; b.className = "tool"; b.textContent = moved ? T("Undo", "復原") : T("Restore", "還原");
        b.onclick = async () => done(await send({ action: "revert", version: i }));
        h.append(b); hist.append(h);
      });
      // what the line rests on (the frames, the checks it passed, how a name was given): the describer judges faster
      const ev = l.evidence;
      if (ev) {
        const NB = { "a face on screen": "畫面上的臉", "no face: clothes of someone in the scene": "沒看到臉：場景中某人的衣著",
                     "no face: clothes of a main character": "沒看到臉：主要角色的衣著" };
        const KIND = { action: "動作", emotion: "表情", arrive: "有人來", leave: "有人離開", empty: "場景變空" };
        const parts = [T(`frames ${(ev.frames || []).map(fmt).join(", ")}`, `畫面 ${(ev.frames || []).map(fmt).join("、")}`)];
        if (ev.event) parts.push(T(`event across frames (${ev.event})`, `跨畫面事件（${KIND[ev.event] || ev.event}）`));
        if (ev.reads?.length > 1) parts.push(T("readings: ", "各次辨識：") + ev.reads.join(" / "));
        if (ev.checks?.length) parts.push(T("checks: ", "檢查：") + ev.checks.join("; "));
        if (ev.named_by) parts.push(T(`named by ${ev.named_by}`, `命名依據：${NB[ev.named_by] || ev.named_by}`));
        if (ev.sounds?.length) parts.push(T("sounds: ", "聲音：") + ev.sounds.join(", "));
        if (ev.speaking) parts.push(T(`speaking then: ${ev.speaking}`, `當時說話的人：${ev.speaking.replace("(voiceprint)", "（聲紋）")}`));
        if (l.renamed_from) parts.push(T(`was: ${l.renamed_from}`, `原本：${l.renamed_from}`));
        if (ev.looks?.length > 1) parts.push(T("the two looks: ", "兩次看圖：") + ev.looks.join(" / "));
        f.querySelector(".pane.ev").textContent = parts.join(" · ");
      }
      li.classList.add("editing"); li.classList.remove("past", "cur");
      li.append(f);
      if (txt) { txt.focus(); const r = document.createRange(); r.selectNodeContents(txt); r.collapse(false);
        const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); }
    }
    let dialogue = [], userScrolled = 0;
    const HOW_ZH = { edited: "修改", restored: "還原", placed: "改成要念", "held back": "改成不念", moved: "改時間" };
    function labels() {                              // the script's own words, in the panel's language
      const set = (id, en, zh_) => { if ($(id)) $(id).textContent = T(en, zh_); };
      set("sb-all-h", "Script", "口述稿"); set("sb-wiki-l", "Edit", "編輯"); set("sb-showdlg-l", "Dialogue", "對白");
      set("sb-follow-l", "Follow playback", "跟著播放");
      const vb = $("sb-verg")?.querySelectorAll("button") || [];
      if (vb[0]) { vb[0].textContent = T("Edited", "編輯版"); vb[1].textContent = T("AI original", "AI 原始版"); }
      const fo = $("sb-flt")?.options || [];
      [["All", "全部"], ["Said", "會念"], ["Not said", "不念"], ["Changed", "已修改"]].forEach(([e, z], i) => { if (fo[i]) fo[i].text = T(e, z); });
    }
    function showAll(lines) {
      const wk = $("sb-wiki");
      if (wk) { wk.disabled = !adDone(); wk.closest(".chip")?.classList.toggle("off", !adDone());
        if (wk.closest(".chip")) wk.closest(".chip").title = adDone() ? "" : S?.not_cached
          ? T(`Not saved: ${S.not_cached}`, `這次沒有存檔：${S.not_cached}`)
          : T("Editing opens when the whole AD is done", "整部口述完成後才能編輯"); }
      lastLines = lines;
      if (wikiOpen != null) return;                  // a line is being edited: the list waits
      labels();
      // describers also see the lines that found no place: one may still be worth saying, over the dialogue
      const gone = wikiOn() ? /^(dropped|skipped)/ : /^(dropped|skipped|too late|held)/;
      const flt = $("sb-flt")?.value || "all";
      const changedOf = (l) => (l.history || []).filter((v) => !["AI draft", "accepted"].includes(v.how));
      const ads = lines.filter((l) => !gone.test(String(l.state || "")) && !l.part_of)
        .filter((l) => flt === "all" || (flt === "said" ? l.say_at != null : flt === "held" ? l.say_at == null : changedOf(l).length))
        .map((l) => ({ kind: "ad", l, at: l.say_at != null ? l.say_at : l.seen }));
      const dl = $("sb-showdlg")?.checked && flt === "all" ? dialogue.map((c) => ({ kind: "dlg", c, at: c.start })) : [];
      const rows = ads.concat(dl).sort((x, y) => x.at - y.at || (x.kind === "dlg") - (y.kind === "dlg"));
      const ol = $("sb-all"); const keep = ol.scrollTop; ol.textContent = ""; $("sb-all-n").textContent = String(ads.length);
      for (const row of rows) {
        const li = document.createElement("li"); li.dataset.at = row.at;
        const tb = document.createElement("button"); tb.type = "button"; tb.className = "t"; tb.textContent = fmt(row.at);
        if (row.kind === "dlg") {
          li.className = "dlg"; li.dataset.end = row.c.end ?? row.at + 2;
          tb.setAttribute("aria-label", T(`Go to ${fmt(row.at)}`, `跳到 ${fmt(row.at)}`)); tb.onclick = () => { video.currentTime = Math.max(0, row.at - 0.5); };
          const sp = document.createElement("span"); sp.textContent = `「${row.c.text}」`;
          li.append(tb, sp, document.createElement("span")); ol.append(li); continue;
        }
        const l = row.l;
        li.className = "ad" + (l.say_at == null ? " held" : ""); li.dataset.end = row.at + (l.dur || 2);
        tb.setAttribute("aria-label", T(`Go to ${fmt(Math.max(0, l.seen - 1))}`, `跳到 ${fmt(Math.max(0, l.seen - 1))}`));
        tb.onclick = () => { video.currentTime = Math.max(0, l.seen - 1); };
        const body = document.createElement("span");
        const txt = document.createElement("span"); txt.className = "txt";
        txt.textContent = zhOn() ? (l.say_zh || l.zh || l.say || l.text) : (l.say || l.text); body.append(txt);
        const tags = document.createElement("span"); tags.className = "tags";
        const tag = (cls, txt, title) => { const x = document.createElement("span"); x.className = "tag " + cls; x.textContent = txt; if (title) x.title = title; tags.append(x); };
        if (l.say_at == null) tag("no", l.redundant ? T("not said", "不念") : /^(too late|held)/.test(String(l.state || "")) ? T("not said: no pause", "不念：沒有空檔") : T("not placed yet", "還沒排入"));
        else if (l.over_quiet) tag("over", T("over dialogue", "蓋過對白"));
        if (l.redundant) tag("", T("the sound tells it", "聲音已傳達"), T("held: the dialogue or the sound already tells it", "不念：對白或聲音已經傳達"));
        if (l.say_at != null && Math.abs(l.say_at - l.seen) >= 3) tag("", T(`picture ${fmt(l.seen)}`, `畫面 ${fmt(l.seen)}`));
        const ch = changedOf(l);
        if (ch.length && !original()) { const v = ch[ch.length - 1];
          tag("ed", T(`✎ ${v.how} · ${v.by}`, `✎ ${v.by} ${HOW_ZH[v.how] || v.how}`)); }
        if (l.reviewed && !original()) tag("ed", "✓", T(`checked by ${l.reviewed.by}`, `${l.reviewed.by} 已確認`));
        if (tags.childNodes.length) body.append(tags);
        if (ch.length && !original()) {             // what the AI first wrote, under the describers' version
          const h = l.history || [], a = h[0] || {}, was = [];
          const aiTxt = zhOn() ? (a.say_zh || a.zh || a.say || a.text) : (a.say || a.text);
          if (aiTxt && aiTxt !== txt.textContent) was.push(aiTxt);
          const mv = h.find((v) => v.how === "moved"); if (mv && mv.from != null) was.push(T(`at ${fmt(mv.from)}`, `原本在 ${fmt(mv.from)}`));
          const ph = h.find((v) => v.how === "placed" || v.how === "held back");
          if (ph) was.push(ph.how === "held back" ? T("was said", "原本會念") : T("was not said", "原本不念"));
          if (was.length) { const o = document.createElement("span"); o.className = "orig";
            o.textContent = T("AI: ", "AI 原句：") + was.join(" · "); body.append(o); }
        }
        const acts = document.createElement("span"); acts.className = "acts";
        if (wikiOn() && !original()) {
          const act = (label, action, then, pri) => {
            const b = document.createElement("button"); b.type = "button"; b.textContent = label; if (pri) b.className = "pri";
            b.onclick = async () => { const r = await api("edit", { sid, id: l.id, action, lang: zhOn() ? "zh" : "en",
                                                                   editor: localStorage.getItem("sb-editor") || "" });
              if (r.line) { Object.assign(l, r.line); showAll(lastLines); then?.(r); } else if (r.error) announce(r.error); };
            return b;
          };
          const ed = document.createElement("button"); ed.type = "button"; ed.textContent = T("Edit", "修改");
          ed.onclick = () => wikiForm(l, li);
          body.style.cursor = "pointer"; body.title = T("Edit this line", "編輯這句");
          body.onclick = (e) => { if (!e.target.closest(".tags") && !li.classList.contains("editing")) wikiForm(l, li); };
          if (l.say_at != null) acts.append(ed,
            act(T("Don't say", "不念"), "hold", () => announce(T("Held back: it will not be said.", "已改成不念。"))));
          else acts.append(ed, act(T("Say it", "要念"), "place", (r) => announce(r.line.over_quiet
            ? T(`Placed at ${fmt(r.line.say_at)}, over the dialogue (the film is turned down).`, `已排在 ${fmt(r.line.say_at)}，會蓋過對白（原片音量調低）。`)
            : T(`Placed at ${fmt(r.line.say_at)}, in a pause.`, `已排在 ${fmt(r.line.say_at)} 的空檔。`)), true));
        }
        li.append(tb, body, acts); ol.append(li);
      }
      ol.scrollTop = keep; follow(true);
    }
    // the lit line follows the film, like synced lyrics; a describer scrolling the list holds it still for a while
    function follow(now) {
      const ol = $("sb-all"); if (!ol || !$("sb-all-d")?.open) return;
      const t = video.currentTime; let cur = null;
      for (const li of ol.children) {
        const a = +li.dataset.at, e = +li.dataset.end;
        const on = t >= a && t < Math.max(e, a + 1.5);
        const ed = li.classList.contains("editing");   // the line being edited stays lit while the film plays on
        li.classList.toggle("cur", on && !ed); li.classList.toggle("past", !on && e <= t && !ed);
        if (on && li.classList.contains("ad")) cur = li; else if (on && !cur) cur = li;
      }
      if (!cur) cur = [...ol.children].find((li) => +li.dataset.at > t);
      if (cur && $("sb-follow")?.checked && wikiOpen == null && performance.now() - userScrolled > 5000) {
        const top = cur.offsetTop - ol.clientHeight / 2 + cur.offsetHeight / 2;
        if (now || Math.abs(ol.scrollTop - top) > 4) { ol.style.scrollBehavior = now ? "auto" : "smooth"; ol.scrollTop = top; }
      }
    }
    $("sb-all").addEventListener("wheel", () => { userScrolled = performance.now(); }, { passive: true });
    $("sb-all").addEventListener("touchmove", () => { userScrolled = performance.now(); }, { passive: true });
    video.addEventListener("timeupdate", () => follow(false));
    $("sb-all-d").addEventListener("toggle", () => follow(true));
    for (const id of ["sb-showdlg", "sb-flt", "sb-follow"]) $(id)?.addEventListener("change", () => { userScrolled = 0; showAll(lastLines); });
    $("sb-verg")?.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      $("sb-ver").value = b.dataset.v; $("sb-ver").dispatchEvent(new Event("change"));
      $("sb-verg").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    }));
    if ($("sb-ver")) { $("sb-ver").value = localStorage.getItem("sb-ver") === "original" ? "original" : "edited";
      $("sb-verg")?.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.v === $("sb-ver").value)));
      $("sb-ver").onchange = () => { localStorage.setItem("sb-ver", $("sb-ver").value); wikiOpen = null; showAll(lastLines); }; }
    if ($("sb-wiki")) { $("sb-wiki").checked = localStorage.getItem("sb-wiki") === "1";
      $("sb-wiki").onchange = () => { localStorage.setItem("sb-wiki", $("sb-wiki").checked ? "1" : "0"); wikiOpen = null; showAll(lastLines); }; }
    const addRecent = (text) => {
      const li = document.createElement("li"); li.textContent = `${fmt(video.currentTime)} ${text}`;
      $("sb-list").prepend(li); while ($("sb-list").children.length > 8) $("sb-list").lastChild.remove();
    };
    // wait: how long a line whose audio is not ready may wait for it (descriptions keep their time; announcements,
    // and answers may wait longer), then this computer's own voice says it
    function speak(text, then, wait, level) {
      const isZh = /[\u3400-\u9fff]/.test(text);
      const words = text.split(/\s+/).length, units = zhUnits(text); let started = 0, secs = null; const asked = performance.now();
      duck(true, level);
      voiceOut.say(text, {
        wait,
        // the server's audio: its exact length, no start-up delay; this computer's own voice: both measured
        onstart: (d) => { started = performance.now(); secs = d ?? null;
          lag = d != null ? 0.05 + Math.min(0.5, Math.max(0, (voiceCtx()?.outputLatency || voiceCtx()?.baseLatency) || 0)) : 0.8 * lag + 0.2 * Math.min(0.8, (started - asked) / 1000); },
        onend: (ok) => {
          const sec = secs ?? (performance.now() - started) / 1000;
          if (ok && started && isZh) { const r = units / sec; if (r > 1.5 && r < 9) cps = cps ? 0.7 * cps + 0.3 * r : r; }
          else if (ok && started) { const r = words / sec; if (r > 1.2 && r < 5) wps = wps ? 0.7 * wps + 0.3 * r : r; }
          if (ok && started) voiceNote = "";
          duck(false); if (then) then();
        },
        onhang: voiceHung,
      });
      $("sb-now").textContent = text; addRecent(text);
    }
    // the computer's voice does not answer (Chrome's speech has hung): a blind viewer hears a tone, the panel says
    // what to do; descriptions go on being tried, the film is never held up by it
    function voiceHung(n) {
      voiceNote = T("The computer's voice is not responding. Restart Chrome, or choose Speak on my phone.",
                    "電腦的語音沒有反應：請重新開啟 Chrome，或改用手機播放口述。");
      status(rawStatus);
      if (n === 1 || n % 10 === 0) try {
        const ac = new AudioContext(), o = ac.createOscillator(), g = ac.createGain();
        o.frequency.value = 440; g.gain.value = 0.15; o.connect(g); g.connect(ac.destination);
        o.start(); o.frequency.setValueAtTime(330, ac.currentTime + 0.25); o.stop(ac.currentTime + 0.5);
        setTimeout(() => ac.close(), 1000);
      } catch (e) {}
    }
    // -- progress, spoken: a blind viewer cannot see the cover. Once at the start ("starts in about K minutes"),
    //    again only if it takes longer than that, and "Ready" (the listener did not want the time every minute). A paired phone says them instead (sent with each tick).
    let annN = 0, lastAnn = null, annAt = 0, dueAt = Infinity;   // when the film was promised to start
    function announce(text, then) {
      lastAnn = { id: ++annN, text }; annAt = performance.now();
      if (phoneSpeaks()) { if (then) setTimeout(then, 2500 + text.length * 40); }
      else speak(text, then, 6000);
    }
    // when to say what: the one set of rules (speaker.js), shared with the paired phone
    const speaker = SBSpeaker({
      state: () => S, time: () => video.currentTime, lang: () => $("sb-lang").value,
      active: () => !stopped && !loading && !video.paused && voice && !isAd() && !phoneSpeaks(),
      prepared, lag: () => lag, wps: () => wps, cps: () => cps, speak,
    });
    const localTimer = setInterval(speaker.step, 100);

    // -- a paired phone's requests: pause for its question, then go on -------------------
    function snap() {                                 // the picture the phone's question is about
      try { const c = document.createElement("canvas"); c.width = 768; c.height = Math.round(768 * video.videoHeight / video.videoWidth);
            c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
            api("snap", { sid, t: video.currentTime, jpg: c.toDataURL("image/jpeg", 0.8) }); } catch (e) {}
    }
    function remoteCmd(cmd) {
      if (cmd === "hold") { held = true; video.pause(); hush(); duck(false); speaker.stop(); snap(); }
      else if (cmd === "release") { if (held) { held = false; if (!stopped && !loading) video.play().catch(() => {}); } }
      else if (cmd === "pause") { held = false; video.pause(); }
      else if (cmd === "play") { held = false; if (!stopped && !loading) video.play().catch(() => {}); }
    }

    // -- questions -----------------------------------------------------------------------------------------
    // while Loading / Prepared the player is ahead of the viewer (or at the start): nothing has been watched yet,
    // and what is on screen is the future
    const notYet = () => { if (!loading) return false; speak(T("The video has not started yet.", "影片還沒開始。")); return true; };
    // Ask: the film pauses and a question box opens in the panel (focused, so a screen reader is in it at once);
    // Enter asks, "Go on watching" (or Escape) closes it and the film goes on. No browser dialog: it would stop the page.
    let askWasPlaying = false, asking = false;
    function ask() {
      if (notYet()) return;
      if (!$("sb-askf").hidden) return $("sb-q").focus();
      askWasPlaying = !video.paused; held = true; video.pause(); hush();
      $("sb-askf").hidden = false; $("sb-q").value = ""; $("sb-q").focus();
      speak(T("The film is paused. Type your question and press Enter.", "影片暫停了。請輸入問題，按 Enter。"), null, 4000);
    }
    function endAsk() {
      $("sb-askf").hidden = true;
      held = false; if (askWasPlaying && !stopped) video.play().catch(() => {});
    }
    $("sb-askf").onsubmit = async (e) => {
      e.preventDefault();
      const q = $("sb-q").value.trim();
      if (!q || asking) return;
      asking = true;
      let jpg = null;
      try { const c = document.createElement("canvas"); c.width = 768; c.height = Math.round(768 * video.videoHeight / video.videoWidth);
            c.getContext("2d").drawImage(video, 0, 0, c.width, c.height); jpg = c.toDataURL("image/jpeg", 0.8); } catch (e) {}
      speak(T("Let me look.", "我看一下。"));
      const r = await api("ask", { sid, t: video.currentTime, question: q, jpg });
      $("sb-now").textContent = r.answer || r.error || "";
      await new Promise((res) => speak(r.answer || r.error || T("Sorry, no answer.", "抱歉，現在回答不了。"), res, 8000));
      asking = false;
      $("sb-q").value = ""; $("sb-q").focus();      // another question, or Escape / the button to go on
    };
    $("sb-askx").onclick = endAsk;
    $("sb-q").addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); endAsk(); } });
    $("sb-ask").onclick = ask;
    $("sb-voice").onclick = () => { voice = !voice; $("sb-voice").textContent = voice ? "Descriptions on" : "Descriptions off";
      $("sb-voice").setAttribute("aria-pressed", String(voice)); if (!voice) { hush(); duck(false); speaker.stop(); } };
    const keys = (e) => {
      if (!e.altKey || e.target.closest?.("input, textarea, [contenteditable]")) return;
      if (e.code === "KeyA") { e.preventDefault(); ask(); }
      if (e.code === "KeyD") { e.preventDefault(); $("sb-voice").click(); }
    };
    document.addEventListener("keydown", keys, true);

    // -- following the viewer ----------------------------------------------------------------------------
    const onSeek = () => {
      if (quietSeek) { quietSeek = false; return; }          // our own jump back after Loading
      if (loading) {
        // a jump forward while this player captures (a key press) would leave a hole the analysis stops at: back
        // to the edge of what has arrived
        if (via === "own") { const edge = Math.max(p0, (S?.received_to || p0) - 1);
          if (video.currentTime > edge + 2) { quietSeek = true; video.currentTime = edge; } }
        return;
      }
      seeked = true; hush(); duck(false); speaker.stop();
      const t = video.currentTime;
      speaker.rewind(t);                              // went back: described again from there
      if (via === "scout" && S && (t > (S.received_to || 0) + 10 || t < scoutFrom - 1)) openScout(t);
    };
    const onPause = () => { if (!held && !loading) { hush(); duck(false); speaker.stop(); } };
    video.addEventListener("seeking", onSeek); video.addEventListener("pause", onPause);

    let ticking = false;
    const seenLog = new Set(), logAll = [], errs = [];
    let errSince = 0;
    async function tick() {
      if (ticking || stopped) return; ticking = true;
      // while Loading, the viewer is still at p0 and not watching: the server schedules from there
      const t = loading ? p0 : video.currentTime;
      const sk = seeked; seeked = false;             // a seek arriving meanwhile sets it again
      const sent = performance.now();
      const r = await api("tick", { sid, t, playing: !loading && !video.paused && !isAd(), seeked: sk, wps, cps, lang: $("sb-lang").value,
        version: $("sb-ver")?.value || "edited",
        // for a paired phone: the film clock (how fast it runs, how old t is when it arrives), the settings it
        // follows, the part with known gaps, the status line and the latest spoken announcement
        rate: video.playbackRate, rtt: rtt / 1000, out: $("sb-out").value, loading,
        prepared: ses.cached ? [0, 1e9] : wasLoading ? [p0 - 1, target + 1] : null,
        status: $("sb-status").textContent, announce: lastAnn });
      const net = Math.max(0, performance.now() - sent - 1000 * (r.proc || 0));   // the network only, not the server's work
      rtt = rtt ? 0.8 * rtt + 0.2 * net : net;
      ticking = false;
      if (stopped) return;                            // Stop was pressed while this answer was on its way
      if (r.error) {
        seeked = seeked || sk; status(r.status === 410 ? "The server restarted: press Start again." : r.error);
        errSince = errSince || performance.now();
        errs.push(`${new Date().toLocaleTimeString()} ${r.status || ""} ${r.error}`.slice(0, 200));
        $("sb-diag").dataset.errors = JSON.stringify(errs.slice(-30));
        // said once, and only if it lasts: one slow answer (the server busy, the proxy hiccuping) is not worth
        // alarming the listener for; the next tick usually gets through
        if (lastErr !== r.error && (r.status === 410 || performance.now() - errSince > 20000)) { lastErr = r.error;
          speak(r.status === 410 ? T("StoryBridge stopped: the server restarted. Press Start again.", "伺服器重新啟動了，口述已停止，請再按一次 Start。")
                                 : T("StoryBridge cannot reach its server.", "StoryBridge 連不上伺服器。")); }
        return;
      }
      if (lastErr) speak(T("StoryBridge is connected again.", "StoryBridge 重新連上伺服器了。"));
      lastErr = ""; errSince = 0;
      S = r;
      for (const text of speaker.upcoming(45).slice(0, 4)) voiceOut.load(text);   // the next lines' voice, made ahead
      for (const cmd of r.remote || []) remoteCmd(cmd);
      // the phone speaks: the film is a little quieter here while it does
      if (phoneSpeaks()) { duck(!!S.phone.speaking); phoneDucked = !!S.phone.speaking; }
      else if (phoneDucked) { duck(false); phoneDucked = false; }
      $("sb-pair").hidden = !outPhone() || !ses.code;
      if (outPhone() && ses.code && !S.phone?.connected && !codeSaid && performance.now() - annAt > 9000) {
        codeSaid = true; const d = ses.code.split("").join(" ");
        announce(T(`To hear descriptions on your phone, open the StoryBridge phone page and enter the code ${d}.`,
                   `要用手機聽口述，請在手機打開 StoryBridge 頁面，輸入代碼 ${d}。`)); }
      if (!outPhone()) codeSaid = false;
      $("sb-pst").textContent = S.phone?.connected ? "Phone connected: descriptions play on the phone." :
        "Waiting for the phone… (until it connects, this computer speaks)";
      if (outPhone() && phoneWas && !S.phone?.connected)    // lost: say so here, then this computer takes over
        speak(T("The phone is not connected. Descriptions play on this computer.", "手機斷線了，改由電腦播放口述。"));
      phoneWas = !!S.phone?.connected;
      // only what the viewer has already watched: the server holds back summaries of later parts (no spoilers)
      $("sb-story").textContent = S.story ? `(up to ${fmt(S.story_upto || 0)}) ${S.story}` : "Nothing yet: a summary appears after the first few minutes you watch.";
      const c = cap?.st, sc = { ...(S.scout || {}), ...scoutInfo };
      $("sb-diag").textContent = via === "cache" ? "cached: nothing to capture"
        : via === "scout" ? `scout window ${sc.t != null ? fmt(sc.t) : "starting"} ${sc.paused ? "PAUSED" : ""} ${sc.rate || "–"}× ${sc.h || "?"}p · sent ${sc.frames || 0} frames, ` +
          `${sc.audio || 0} sound chunks · server has to ${fmt(S.received_to || 0)}, analysed to ${fmt(S.analysed_to || 0)}` +
          (sc.ad ? " · scout is in an AD" : "") + (sc.error ? ` · PROBLEM: ${sc.error}` : "") + (S.cov ? ` · from ${fmt(S.analysed_to || 0)}: ${S.cov}` : "")
        : c ? `this player ${fmt(video.currentTime)} at ${video.playbackRate}× ${video.videoHeight}p · sent ${c.frames} frames, ` +
          `${c.audio} sound chunks in ${c.fed} batches · server has to ${fmt(S.received_to || 0)}, analysed to ${fmt(S.analysed_to || 0)}` +
          ` · sound blocks ${c.blocks} (idle ${c.idle}, anchors ${c.anchors}, clock−now ${c.skew == null ? "n/a" : c.skew.toFixed(2) + " s"})` +
          (isAd() ? " · AD SHOWING: paused" : "") + (c.error ? ` · PROBLEM: ${c.error}` : "") : "starting…";
      // what the story pass and the name learning did (so nobody has to guess)
      const ss = S.story_stats;
      $("sb-diag").textContent += (ss ? ` · story: ${ss.windows} parts, ${ss.rewritten} rewritten, ${ss.rejected} rewrites refused, ${ss.dropped} dropped` : " · story: not yet") +
        (S.names_heard?.length ? ` · names heard: ${S.names_heard.join(", ")}` : " · names heard: none") +
        (S.voice_stats ? ` · voices: ${S.voice_stats.voices} in ${S.voice_stats.lines} lines, ${S.voice_stats.linked} matched to faces (${S.voice_stats.device})` : "") +
        (zhOn() ? ` · 中文: ${S.lines.filter((l) => l.zh_of === l.text).length}/${S.lines.length} translated, voice ${pickVoice("zh")?.name || "NONE: install a Chinese voice"}` : "");
      $("sb-diag").textContent += ` · voice: ${voiceOut.available ? "server (natural)" : "this computer's own"}`;
      if (S.vlm_stats) {                              // what the model was asked: calls per shot, pictures, seconds
        const ks = Object.entries(S.vlm_stats).sort((a, b) => b[1].seconds - a[1].seconds);
        const calls = ks.reduce((n, [, v]) => n + v.calls, 0);
        $("sb-diag").textContent += ` · model: ${calls} calls for ${S.shots || 0} shots (` +
          ks.slice(0, 8).map(([k, v]) => `${k} ${v.calls}×, ${v.images} pic, ${(v.seconds / Math.max(1, v.calls)).toFixed(1)} s`).join("; ") + ")";
        $("sb-diag").dataset.cost = JSON.stringify({ shots: S.shots, model: S.vlm_stats });
      }
      // the lines and dialogue the server gave (for checking timing from the page; changes only when they change)
      if (S.dialogue) {                               // sent when it has grown (ext_server tick)
        const ol = $("sb-dlg"); ol.textContent = "";
        for (const c of S.dialogue) { const li = document.createElement("li"); li.textContent = `${fmt(c.start)} ${c.text}`; ol.append(li); }
        $("sb-dlg-n").textContent = String(S.dialogue.length);
        dialogue = S.dialogue; showAll(lastLines);
      }
      // (any change: a line placed, rewritten, named or translated, not only a new one)
      if (S.not_cached && !S_notCachedTold) { S_notCachedTold = true;
        status(T(`Not saved for later viewers: ${S.not_cached}`, `這次沒有存檔：${S.not_cached}`)); }
      const sig = `${zhOn()}|${S.version}|${S.edited}|${!!S.ad_done}|${S.not_cached || ""}|` + S.lines.map((l) => `${l.id}:${l.say_at}:${l.state}:${(l.say_zh || l.zh || l.say || l.text || "").length}`).join(",");
      if ($("sb-diag").dataset.sig !== sig) { $("sb-diag").dataset.sig = sig;
        $("sb-diag").dataset.lines = JSON.stringify(S.lines.map((l) => [l.id, l.seen, l.say_at, l.dur, l.key ? 1 : 0, l.say || l.text]));
        if ($("sb-ver-n")) $("sb-ver-n").textContent = S.edited ? T(`${S.edited} changed by describers`, `${S.edited} 句經人工修改`) : "";
        showAll(S.lines); }
      $("sb-diag").dataset.speech = JSON.stringify(S.speech_ahead || []);
      // every on-screen-text decision (kept / none / not confirmed), readable in the panel's page element
      // the server's recent decisions (dropped, checked, named…), gathered for the whole session, for checking
      if (S.log) { for (const x of S.log) if (!seenLog.has(x)) { seenLog.add(x); logAll.push(x); }
        if (logAll.length > 3000) logAll.splice(0, logAll.length - 3000);
        $("sb-diag").dataset.log = JSON.stringify(logAll); }
      if (S.text_log) { const tl = S.text_log; $("sb-diag").dataset.textlog = JSON.stringify(tl);
        $("sb-diag").textContent += ` · screen text: ${tl.filter((x) => x.includes("kept:")).length} kept of ${tl.length} checked`; }
      if (loading) {
        const frac = Math.max(0, Math.min(1, ((S.analysed_to || 0) - p0) / Math.max(1, target - p0)));
        const now = performance.now(), a = S.analysed_to || 0;
        // speed over the whole run so far, not the last seconds: a stall (a hole being filled again, the model
        // catching up) made the estimate jump between 9 and 327 minutes (The Man from Earth)
        if (!lastA) lastA = { a: p0, t: now };
        if (now - lastA.t > 20000 && a > lastA.a) speed = (a - lastA.a) / ((now - lastA.t) / 1000);
        if (!finStart && a >= target - 10) finStart = now;   // the pictures are done: the finishing passes run
        const finLeft = Math.max(finStart ? 5 : 0, finRatio() * (target - p0) - (finStart ? (now - finStart) / 1000 : 0));
        const left = finStart ? finLeft : speed > 0.05 ? (target - a) / speed + finLeft : null;
        if (left != null && performance.now() > dueAt) {   // later than promised: said why, and a new time
          const k = Math.max(1, Math.ceil(left / 60));
          dueAt = performance.now() + k * 60000;
          announce(T(`This takes longer than expected: the video starts in about ${k} minute${k > 1 ? "s" : ""}.`,
                     `比預計的久，大約再 ${k} 分鐘開始。`));
        }
        const p = document.getElementById("sb-cover-p");
        if (p) p.textContent = `${Math.round(100 * frac)}% of ${fmt(p0)}–${fmt(target)}` +
          (left != null && frac > 0.02 ? ` · about ${left > 90 ? Math.round(left / 60) + " min" : Math.max(5, Math.round(left / 5) * 5) + " s"} left` : "");
        status(`Preparing ${fmt(p0)}–${fmt(target)}: ${Math.round(100 * frac)}%` +
               (document.hidden && video.paused ? " · paused: keep this tab in front, or allow sharing this tab at Start" : ""));
        if (via === "scout" && !video.paused) video.pause();   // the viewer waits while the scout prepares
        if (via === "own") {
          // a hole in what the server has (a lost batch, a mid-roll ad): the player is far past it, so it goes back
          // and plays that part again (The Man from Earth: the player at 43:00, the server stuck at 31:02)
          const edge = S.received_to || p0;
          if (video.currentTime - edge > 30 && edge < target - 2) { quietSeek = true; video.currentTime = Math.max(p0, edge - 1); }
          const backlog = (S.received_to || 0) - (S.analysed_to || 0);
          const queued = cap ? cap.queued() : 0;     // pictures not yet delivered (the server is slow or unreachable)
          if (video.currentTime >= target || video.ended || backlog > 60 || queued > 240) { if (!video.paused) video.pause(); }
          else if (backlog < 30 && video.paused && !isAd() && !document.hidden) video.play().catch(() => {});
          if (video.playbackRate !== rate && !video.paused) video.playbackRate = rate;
        }
        const a_ = S.analysed_to || 0;
        if (a_ !== lastAnalysed) { lastAnalysed = a_; lastMoved = performance.now(); }
        // stuck: the player is at the end, the analysis has not moved for 30 s and is not done: the film plays with
        // what is prepared (after that point descriptions come as it plays, and may be late)
        // (at the end the server holds a few seconds back until the story, the names, the review of the lines not
        // placed and the Chinese are done: the film starts only then, however long it takes; ext_server END_WAIT)
        const stall = a_ >= target - 10 ? 3700000 : 30000;
        if (S.finishing && a_ >= target - 10) status(`Almost ready: finishing ${S.finishing}…`);
        if (a_ < target - 2 && video.currentTime >= target - 0.5 && performance.now() - lastMoved > stall) {
          endLoading();
          status(`Prepared up to ${fmt(a_)} (the rest could not be analysed in time).`);
          setTimeout(() => announce(T(`Descriptions are prepared up to ${fmt(a_)}; after that they may come late.`,
                                      `口述準備到 ${Math.floor(a_ / 60)} 分 ${Math.floor(a_ % 60)} 秒，之後的口述可能會晚一點。`)), 8000);
        } else if (a_ >= target - 2) {                   // analysis moves in 1-s steps
          // the film starts at once: the story pass (names, what matters) works window by window during the capture
          // and is far ahead of the viewer; only its last part is still being read
          endLoading();
        }
      } else {
        status(ses.cached ? `Ready: ${S.lines.length} descriptions (prepared earlier).` :
          `${S.lines.length} descriptions` +
          (S.cast?.some((x) => x.label || x.name) ? ` · met: ${S.cast.filter((x) => x.label || x.name).map((x) => x.name ? `${x.name}${x.label ? " (" + x.label.replace(/^the /, "") + ")" : ""}` : x.label.replace(/^the /, "")).join(", ")}` : ""));
      }
    }
    const tickTimer = setInterval(tick, 500);
    tick();
    // how fast the last preparation went (film seconds per second): a slower model is not promised 4x
    const pace = Math.min(rate, Number(localStorage.getItem("sb-pace")) || rate);
    if (loading) { const k = Math.max(1, Math.ceil(((target - p0) / pace * 1.15 + finRatio() * (target - p0) + 20) / 60));
      dueAt = performance.now() + k * 60000;
      announce(T(`Preparing descriptions. The video starts in about ${k} minute${k > 1 ? "s" : ""}.`,
                 `正在準備口述，大約 ${k} 分鐘後開始。`)); }
    else announce(T("Descriptions are ready for this video.", "這部影片的口述已經準備好了。"));
    status(ses.cached ? "This video was prepared before: descriptions are ready." : "Preparing…");

    return {
      stop() {
        stopped = true; clearInterval(localTimer); clearInterval(tickTimer); endKeepAlive(); $("sb-keep").hidden = true;
        hush(); duck(false); cap?.stop();
        chrome.runtime.onMessage.removeListener(onScoutMsg);
        try { chrome.runtime.sendMessage({ type: "scout-close" }, () => void chrome.runtime.lastError); } catch (e) {}
        if (loading) {
          loading = false; held = false; video.playbackRate = 1; video.preservesPitch = true; cover?.remove();
          if (via === "own") { video.pause(); quietSeek = true; video.currentTime = p0; if (gainNode) gainNode.gain.value = 1; }
        }
        $("sb-askf").hidden = true;
        api("close", { sid });                       // the server ends this session and frees it
        document.removeEventListener("keydown", keys, true);
        video.removeEventListener("seeking", onSeek); video.removeEventListener("pause", onPause);
        video.removeEventListener("timeupdate", stopAtTarget);
        $("sb-ctl").hidden = true; $("sb-play").hidden = true; $("sb-pair").hidden = true; status("Stopped.");
      },
    };
  }
})();
