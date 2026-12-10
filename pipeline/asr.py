"""Is this sound someone saying words? For videos without captions: the voice detector (silero) also hears bleating,
mumbling, singing and music as voices ("Shaun the Sheep": the whole episode was "dialogue", no gap was left for a
description). Whisper decides: a piece of sound in which it finds no real words is not dialogue, and a description
may be said over it (the extension turns the film down while it speaks).

    words(audio) -> text of the real words in it ("" = none)       audio: float32 mono, 16 kHz

The Intel GPU (OpenVINO GenAI, the model exported by b70/gpu_setup.sh to $STORYBRIDGE_MODELS/distil-large-v3-ov),
else faster-whisper on the CPU (a small model is enough to tell words from no words). One model, loaded on first use.
"""
import os, re, threading
from pathlib import Path

import numpy as np

import backends

GPU_MODEL = os.environ.get("STORYBRIDGE_WHISPER", "distil-large-v3")
CPU_MODEL = os.environ.get("STORYBRIDGE_WHISPER_CPU", "base.en")
_lock, _model = threading.Lock(), None
# what Whisper writes for sounds that are not words, and what it makes up over music and silence
NOT_WORDS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫#]|\b(?:m+h*m*|h+m+|uh+|um+|a+h+|o+h+|ba+h*|bleat\w*|"
                       r"ha(?:ha)+|he(?:he)+|eh+|o+h+|o+o+h*|la(?:la)*|na(?:na)*|da(?:da)*|whoa|wow|huh|hm+)\b", re.I)
MADE_UP = re.compile(r"^\s*(thank you( (so|very) much)?( for watching)?|thanks for watching|you|bye|"
                     r"please subscribe|subtitles by.*|\.+)\s*[.!]*\s*$", re.I)


def _load():
    global _model
    if _model is None:
        ov_dir = Path(os.environ.get("STORYBRIDGE_MODELS", Path(__file__).resolve().parents[2] / "work/models")) / f"{GPU_MODEL}-ov"
        if backends.ov_gpu() and ov_dir.exists():
            try:
                import openvino_genai as og
                pipe = og.WhisperPipeline(str(ov_dir), backends.ov_gpu())
                cfg = pipe.get_generation_config()
                cfg.language, cfg.task, cfg.return_timestamps = "<|en|>", "transcribe", False
                _model = ("gpu", pipe, cfg)
                print(f"asr: {GPU_MODEL} on the Intel GPU", flush=True)
                return _model
            except Exception as e:
                print(f"asr: GPU Whisper failed ({type(e).__name__}: {str(e)[:120]}); using the CPU", flush=True)
        from faster_whisper import WhisperModel
        _model = ("cpu", WhisperModel(CPU_MODEL, device="cpu", compute_type="int8", cpu_threads=min(8, os.cpu_count() or 4)), None)
        print(f"asr: {CPU_MODEL} on the CPU", flush=True)
    return _model


def real_words(text):
    """The words of a transcript that are words: no sound tags, no 'mmm', 'baa', no made-up 'Thank you.'."""
    if MADE_UP.match(text or ""):
        return ""
    return " ".join(re.findall(r"[A-Za-z][A-Za-z']+|[㐀-鿿]", NOT_WORDS.sub(" ", text or "")))


def words(audio):
    audio = np.asarray(audio, np.float32)
    if len(audio) < 16000 * 0.3 or float(np.abs(audio).max(initial=0)) < 1e-3:
        return ""
    with _lock:
        kind, m, cfg = _load()
        if kind == "gpu":
            try:
                r = m.generate(audio, cfg)
            except TypeError:
                r = m.generate(audio.tolist(), cfg)
            text = " ".join(getattr(r, "texts", None) or [str(r)])
        else:
            segs, _ = m.transcribe(audio, language="en", vad_filter=False, condition_on_previous_text=False)
            text = " ".join(s.text for s in segs if s.no_speech_prob < 0.6)
    return real_words(text)
