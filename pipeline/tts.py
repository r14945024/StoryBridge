"""StoryBridge's voice: descriptions and announcements as audio made on the server, the same voice on the computer
and on the paired phone (ext_server.py's /tts). Browsers' own speech is a fallback only: its voices differ from
machine to machine, Chinese ones sound unnatural, and Chrome's can hang and say nothing.

    synth(text, lang) -> (mp3 bytes, seconds)       cached on disk by text and voice: a line is made once

Neural voices through edge-tts (the server needs the internet). One narrator in both languages, a woman's voice:
Taiwan Mandarin has three voices and zh-TW-HsiaoChenNeural is the most natural, so English is en-US-AvaNeural (a
little faster), Chinese at its normal speed. The Prepared script (story_script.py) uses the same VOICES.
STORYBRIDGE_VOICE_EN / STORYBRIDGE_VOICE_ZH change them (e.g. en-US-AndrewNeural with zh-TW-YunJheNeural).
"""
import asyncio, hashlib, os, re, threading
from pathlib import Path

VOICES = {"en": os.environ.get("STORYBRIDGE_VOICE_EN", "en-US-AvaNeural"),
          "zh": os.environ.get("STORYBRIDGE_VOICE_ZH", "zh-TW-HsiaoChenNeural")}
RATES = {"en": "+10%", "zh": "+0%"}
CACHE = Path(os.environ.get("STORYBRIDGE_TTS_CACHE", Path.home() / "StoryBridge/tts_cache"))
TIMEOUT = 12.0
_locks, _guard = {}, threading.Lock()


def lang_of(text):
    return "zh" if re.search(r"[㐀-鿿]", text) else "en"


async def _make(text, voice, rate):
    import edge_tts
    audio, end = bytearray(), 0.0
    async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
        elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):    # offsets in 100 ns units
            end = max(end, (chunk["offset"] + chunk["duration"]) / 1e7)
    return bytes(audio), end


def synth(text, lang=None):
    """(mp3, seconds of speech) for this text; the same text is made once and then read from the cache."""
    text = " ".join(str(text).split())[:3000]
    if not text:
        raise ValueError("no text")
    lang = lang if lang in VOICES else lang_of(text)
    voice, rate = VOICES[lang], RATES[lang]
    key = hashlib.md5(f"{voice}|{rate}|{text}".encode()).hexdigest()
    f, d = CACHE / f"{key}.mp3", CACHE / f"{key}.dur"
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    try:
        with lock:                                    # two viewers asking for the same line: it is made once
            try:
                if f.exists() and d.exists():
                    return f.read_bytes(), float(d.read_text())
            except ValueError:
                pass                                  # a damaged entry: made again
            audio, secs = asyncio.run(asyncio.wait_for(_make(text, voice, rate), TIMEOUT))
            if not audio:
                raise RuntimeError("the voice service sent no audio")
            secs = secs or len(audio) / 6000          # 48 kbit/s mp3, if no word timings came
            CACHE.mkdir(parents=True, exist_ok=True)
            for path, data in ((f, audio), (d, f"{secs:.3f}".encode())):   # whole files only (the length last)
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(data); os.replace(tmp, path)
            return audio, secs
    finally:
        with _guard:
            _locks.pop(key, None)


def check():
    """At server start: can the voice be made? (A line in the terminal says which voice the viewers will hear.)"""
    try:
        _, s = synth("StoryBridge is ready.", "en")
        return f"server voice OK ({VOICES['en']}, {VOICES['zh']})"
    except Exception as e:
        return f"server voice NOT available ({type(e).__name__}: {e}); browsers will use their own voices"
