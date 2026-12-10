// StoryBridge's one set of rules for WHEN to say a description. Used by the YouTube extension (content.js) and,
// unchanged, by the paired phone (ext_server.py puts this file into phone/paired.html), so the computer and the
// phone can never drift apart. What is said comes from the server (lines, dialogue gaps); how it is voiced, and
// how the film is paused, belong to the caller:
//   SBSpeaker({ state, time, active, lang, prepared, lag, wps, cps, speak })
//     state()      the server's latest tick: lines, speech, speech_ahead, valid
//     time()       film time now (s);  active(): may speak now (playing, descriptions on, not preparing …)
//     lang()       "en" | "zh";  prepared(t): gaps known here (Loading, cache)
//     lag(), wps(), cps()   the voice: seconds before its first sound, English words / Chinese units per second
//     speak(text, then, wait)   say it (then: when finished; wait: ms its audio may still be waited for, as long
//                           as it would still end before the next dialogue)
// Rules: a line is started only if it fits whole before the next known dialogue, and a started line is never cut
// off; inside the prepared part a line that found no gap is not pushed in live-style. Also runs under Node
// (module.exports) for tests.
(() => {
  const zhUnits = (s) => (s.match(/[㐀-鿿]/g) || []).length + 2 * (s.match(/[A-Za-z0-9]+/g) || []).length
    + 0.5 * (s.match(/[，、。：；！？,.:;!?]/g) || []).length;

  function SBSpeaker(o) {
    const done = new Set();
    let speaking = null;
    const zhOn = () => o.lang() === "zh";
    const textOf = (l) => (zhOn() ? (l.zh_of === l.text ? l.zh : null) : l.text);       // never English instead
    const sayOf = (l) => (zhOn() ? (l.zh_of === l.text ? (l.say_zh || l.zh) : null) : (l.say || l.text));
    // a live line said after its picture has gone: said as it is (no "Just now," before it: the listener asked)
    const recapOf = textOf;
    const inSpeech = (t) => (o.state()?.speech_ahead || []).some(([a, b]) => a <= t && t < b);
    const nextSpeech = (t) => Math.min(Infinity, ...(o.state()?.speech_ahead || []).filter(([, b]) => b > t).map(([a]) => Math.max(a, t)));
    // room: seconds to spare before the next dialogue. A live line's audio is made when the line is (it could not
    // be fetched ahead): it may be waited for while it would still end before the dialogue, at most 3 s
    // duck: how far the film is turned down under this line (the server's, from the film's loudness there)
    function say(text, room, duck) {
      const sp = {}; speaking = sp;
      o.speak(text, () => { if (speaking === sp) speaking = null; }, Math.round(1000 * Math.max(1.2, Math.min(3, room))), duck);
    }

    // called ten times a second
    function step() {
      const S = o.state();
      if (!S || !o.active()) return;
      const t = o.time();
      if (speaking) return;                           // never cut: lines start only when they fit
      for (const l of S.lines) {
        if (done.has(l.id)) continue;
        if (l.say_at == null && /^skipped/.test(l.state || "")) { done.add(l.id); continue; }
        // a known gap ahead: at its time. Up to a minute after its picture: the server decides how late each kind
        // may be (a card such as "16年後" at 1:12 got the gap at 1:28, 16.7 s later, and was never said at 15)
        if (l.say_at != null && l.say_at - l.seen <= 60) {
          if (t < l.say_at - 0.05 - o.lag()) continue;               // early by the voice's own delay
          done.add(l.id);
          if (t - l.say_at > 0.6) continue;
          if (!S.valid.includes(l.id) && !l.recap) continue;
          // it must fit whole: no line is cut off. Counted from its slot, not from now: started early by the
          // voice's delay, now may still be inside the dialogue that ends where the slot begins. A line the server
          // placed over quiet speech (muttering, background voices: the film's sound is lowered) has no silence
          const from = Math.max(t, l.say_at);
          const room = l.over_quiet ? (l.dur || 2) : nextSpeech(from) - from - (l.dur || 2);
          if (room < 0) continue;
          const said = sayOf(l);
          if (!said) continue;                                       // its Chinese is not ready
          say(said, room, l.duck);
          break;
        }
        if (o.prepared(t)) continue;               // no gap found in the prepared part: not said
        if (l.seen > t) continue;                   // live: as soon as the dialogue pauses
        if (t - l.seen > (l.key ? 12 : 6)) { done.add(l.id); continue; }
        if (S.speech || inSpeech(t)) continue;
        const base = textOf(l);
        if (!base) continue;
        const need = zhOn() ? (zhUnits(base) + 3) / (o.cps() || 4.2) * 1.1 + o.lag() + 0.4
                            : (l.text.split(/\s+/).length + 2) / (o.wps() || 2.4) * 1.1 + o.lag() + 0.4;
        const room = nextSpeech(t) - t - need;
        if (room < 0) continue;                     // only if it can be said whole before the next dialogue
        done.add(l.id);
        const text = !S.valid.includes(l.id) ? recapOf(l) : base;
        if (!text) continue;
        say(text, room, l.duck);
        break;
      }
    }

    // what may be said in the next `ahead` seconds: the voice is made for it in advance
    function upcoming(ahead = 45) {
      const S = o.state();
      if (!S) return [];
      const t = o.time(), out = [];
      for (const l of S.lines) {
        const at = l.say_at ?? l.seen;                // a live line may still be said up to 12 s after its moment
        if (done.has(l.id) || at < t - (l.say_at == null ? 12 : 3) || at > t + ahead) continue;
        if (l.say_at != null) out.push(sayOf(l));
        else if (!o.prepared(at)) out.push(textOf(l), recapOf(l));
      }
      return out.filter(Boolean);
    }

    // the viewer went back: what comes after that point is described again
    function rewind(t) {
      for (const l of o.state()?.lines || []) {
        if ((l.say_at ?? l.seen) >= t - 0.5) done.delete(l.id);
      }
    }

    return {
      step, upcoming, rewind,
      stop() { speaking = null; },                    // speech was cancelled (a jump, a pause, the voice off)
      get speaking() { return speaking; },
    };
  }

  // ---- the voice: the same choice on the computer and on the phone -------------------------------------------
  // The most natural voice this device has: neural / premium / enhanced first, then network voices (Chrome's
  // "Google 國語（臺灣）"), Taiwan Mandarin before other Chinese; compact voices last, novelty voices never.
  const NOVELTY = /Albert|Bad News|Bahh|Bells|Boing|Bubbles|Cellos|Wobble|Good News|Jester|Organ|Superstar|Trinoids|Whisper|Zarvox|Junior|Ralph|Fred|Kathy/i;
  function pickVoice(lang) {
    const vs = (typeof speechSynthesis !== "undefined" && speechSynthesis.getVoices()) || [];
    const score = (v) => {
      if (!(lang === "zh" ? /^(zh|cmn)/i : /^en/i).test(v.lang) || NOVELTY.test(v.name)) return -1;
      let s = lang === "zh" ? (/^(zh|cmn)[-_](TW|Hant)/i.test(v.lang) ? 100 : /HK/i.test(v.lang) ? 20 : 10)
                            : (/^en[-_]US/i.test(v.lang) ? 100 : 50);
      if (/natural|neural|premium|enhanced|高品質|增強/i.test(v.name)) s += 60;
      if (/google/i.test(v.name) || v.localService === false) s += 40;
      if (/compact|精簡/i.test(v.name)) s -= 30;
      return s;
    };
    let best = null, bs = -1;
    for (const v of vs) { const s = score(v); if (s > bs) { best = v; bs = s; } }
    return best;
  }
  // Chinese is spoken at its normal speed (sped up, its tones lose their rhythm); English a little faster
  const RATE = { en: 1.1, zh: 1.0 };
  // Text -> utterances, voice and speed set. Long text (an answer) goes in sentence-sized pieces: Chrome's
  // network voices stop in the middle of an utterance longer than about 15 s.
  function utterances(text, volume = 1) {
    const zh = /[\u3400-\u9fff]/.test(text), lang = zh ? "zh" : "en", v = pickVoice(lang);
    const pieces = [];
    for (const sen of text.match(zh ? /[^。！？]+[。！？]?/g : /[^.!?]+[.!?]*\s*/g) || [text]) {
      if (pieces.length && (pieces[pieces.length - 1] + sen).length <= 160) pieces[pieces.length - 1] += sen;
      else pieces.push(sen);
    }
    return pieces.map((p) => {
      const u = new SpeechSynthesisUtterance(p.trim());
      if (v) u.voice = v;
      u.lang = v ? v.lang : zh ? "zh-TW" : "en-US"; u.rate = RATE[lang]; u.volume = volume;
      return u;
    });
  }

  // Saying utterances, with a watchdog. Chrome's voice can hang: an utterance that never starts (or never ends) blocks
  // every one after it, and the page would wait for it for ever, silent. No start within 2.5 s, or no end long after
  // its expected length: the queue is cleared, onhang is told (the caller shows and sounds it), and onend runs so the
  // film and the descriptions go on. References are kept: Chrome loses the onend of an utterance that was collected.
  const live = new Set();
  let hangs = 0;
  function sayAll(us, { onstart, onend, onhang } = {}) {
    const text = us.map((u) => u.text).join(" ");
    const secs = /[\u3400-\u9fff]/.test(text) ? zhUnits(text) / 3.5 : text.split(/\s+/).length / 2;
    let started = false, finished = false, w2 = null;
    const finish = (ok) => {
      if (finished) return;
      finished = true; clearTimeout(w1); clearTimeout(w2); us.forEach((u) => live.delete(u));
      if (ok) hangs = 0;
      else { hangs += 1; speechSynthesis.cancel(); if (onhang) onhang(hangs); }
      if (onend) onend(ok);
    };
    us.forEach((u) => { live.add(u); u.onerror = () => finish(true); });   // cancelled by the next line: not a hang
    us[0].onstart = () => {
      if (started) return;
      started = true; clearTimeout(w1);
      w2 = setTimeout(() => finish(false), (secs * 2 + 5) * 1000);
      if (onstart) onstart();
    };
    us[us.length - 1].onend = () => finish(true);
    const w1 = setTimeout(() => { if (!started) finish(false); }, 2500);
    us.forEach((u) => speechSynthesis.speak(u));
  }

  // ---- the server's voice (tts.py): the same natural voice on the computer and the phone ----------------------
  // SBVoice({ fetch, ctx }): fetch(text) -> Promise of { audio: base64 mp3, dur } (the server's /tts); ctx() -> the
  // page's AudioContext. Lines are fetched ahead (prefetch) so they start on time; a line not ready in time, or a
  // server without a voice, is said by the browser's own voice instead (sayAll), so nothing is ever left unsaid.
  function SBVoice(o) {
    const cache = new Map();                          // text -> Promise of AudioBuffer (null: not available)
    let failures = 0, retryAt = 0, playing = null, browserHung = false;
    const off = () => failures >= 3 && Date.now() < retryAt;   // the server's voice failed: ask again in 30 s
    const b64 = (s) => { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a.buffer; };
    function load(text) {
      if (!text || off()) return Promise.resolve(null);
      if (!cache.has(text)) {
        if (cache.size >= 60) cache.delete(cache.keys().next().value);   // decoded audio is large (phones)
        cache.set(text, Promise.resolve().then(() => o.fetch(text)).then(async (r) => {
          if (!r || !r.audio) throw new Error(r?.error || "no audio");
          const buf = await o.ctx().decodeAudioData(b64(r.audio));
          buf.speech = r.dur || buf.duration;           // the speech itself, without the file's silence
          return buf;
        }).then((buf) => { failures = 0; return buf; },
                () => { if (++failures >= 3) retryAt = Date.now() + 30000; cache.delete(text); return null; }));
      }
      return cache.get(text);
    }
    function stop() {                                 // the line being said (or being waited for) is cut
      const p = playing; playing = null;
      if (!p) return;
      if (p.src) { try { p.src.onended = null; p.src.stop(); } catch (e) {} }
      p.done(false);
    }
    // say(text, { onstart(seconds), onend(ok), onhang, volume, wait }): wait = how long a line not yet fetched may
    // be waited for (a description must keep its time: short; an announcement may wait). onend is called exactly
    // once, also when the line is cut or replaced (ok = false), so whatever waits for it goes on.
    async function say(text, h = {}) {
      stop(); speechSynthesis.cancel();
      let ended = false;
      const me = { done: (ok) => { if (ended) return; ended = true; clearTimeout(me.dog);
                                   if (playing === me) playing = null; if (h.onend) h.onend(ok); } };
      playing = me;
      const fallback = () => {
        if (playing !== me) return;
        // the browser's voice has hung before (Chrome's speech can stop for good): not tried again while the
        // server's voice works; this line is let go (a description late or never is better than silence for ever)
        if (browserHung && !off()) return me.done(false);
        playing = null; ended = true;                  // its own voice: sayAll ends it
        sayAll(utterances(text, h.volume ?? 1), { ...h, onhang: (n) => { browserHung = true; if (h.onhang) h.onhang(n); } });
      };
      if (text.length > 2500) return fallback();
      const buf = await Promise.race([load(text), new Promise((r) => setTimeout(() => r(null), h.wait ?? 1200))]);
      if (playing !== me) return;                     // cut or replaced meanwhile: its onend has been called
      if (!buf) return fallback();
      const ctx = o.ctx();
      if (ctx.state !== "running") {                 // Chrome keeps a page's sound off until it has been clicked
        await Promise.race([ctx.resume().catch(() => {}), new Promise((r) => setTimeout(r, 400))]);
        if (playing !== me) return;
        if (ctx.state !== "running") return fallback();
      }
      const src = ctx.createBufferSource(), g = ctx.createGain();
      g.gain.value = h.volume ?? 1; src.buffer = buf; src.connect(g); g.connect(ctx.destination);
      me.src = src;
      src.onended = () => me.done(true);
      me.dog = setTimeout(() => me.done(true), (buf.duration + 3) * 1000);   // never wait for ever
      src.start();
      if (h.onstart) h.onstart(buf.speech);         // its length: the server's voice has no start-up delay
    }
    return { load, say, stop, get available() { return !off(); } };
  }

  const api = { SBSpeaker, zhUnits, pickVoice, utterances, sayAll, SBVoice };
  if (typeof module !== "undefined") module.exports = api; else Object.assign(globalThis, api);
})();
