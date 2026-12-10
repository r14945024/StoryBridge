"""Voiceprints: who is speaking, from the sound alone.

Each dialogue line (a caption cue) becomes one speaker embedding; lines whose embeddings are close belong to one
voice; a voice is linked to the face (character) that is on screen while it speaks, more than chance.
Uses in StoryBridge (ext_server.py):
  * names: "Anna!" said by Tom's voice is not evidence for Tom (the speaker), "I'm Tom" is evidence FOR him;
  * continuity: a face with no name that speaks with the same voice as a named face, and is never on screen
    together with it, is the same character in another outfit or light.

Model: WeSpeaker ResNet34-LM trained on VoxCeleb (Apache-2.0), ONNX export from the sherpa-onnx releases:
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx
(downloaded by b70/gpu_setup.sh to $STORYBRIDGE_MODELS/voice.onnx). Runs with OpenVINO, on the Intel GPU when
it is visible. Features: Kaldi-style log mel filterbank (80 bands, 25 ms Povey window, 10 ms hop), computed
here with numpy: a short-time Fourier transform followed by triangular mel filters, then mean removal.

    python pipeline/voices.py AUDIO.wav [--segments transcript.json]     # quick self-test: voices found
"""
import os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import backends                                      # noqa: E402

SR = 16000
CLIP = 3.0              # every line is embedded from (at most) its middle 3 s, repeated to 3 s: one fixed shape
MIN_LINE = 1.2          # shorter lines say too little about a voice
SAME = 0.50             # cosine similarity: same voice at or above (WeSpeaker scores; film sound is noisier than VoxCeleb)
VOICE_FILE = "voice.onnx"


def fbank(x, sr=SR, n_mels=80, frame=400, hop=160, nfft=512, preemph=0.97):
    """Kaldi-compatible log mel filterbank (dither 0, snip_edges, no energy): frames x n_mels."""
    x = np.asarray(x, np.float64) * 32768.0                     # WeSpeaker features are on the 16-bit scale
    n = 1 + (len(x) - frame) // hop
    if n < 1:
        return np.zeros((0, n_mels), np.float32)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    f = x[idx]
    f = f - f.mean(axis=1, keepdims=True)                       # DC offset per frame
    f = np.concatenate([f[:, :1] * (1 - preemph), f[:, 1:] - preemph * f[:, :-1]], axis=1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / (frame - 1))) ** 0.85   # Povey window
    spec = np.abs(np.fft.rfft(f * win, nfft)) ** 2                # power spectrum |X(t,f)|^2
    return np.log(np.maximum(spec[:, :nfft // 2] @ _mel(sr, nfft, n_mels).T, np.finfo(np.float32).eps)).astype(np.float32)


_MEL = {}


def _mel(sr, nfft, n_mels, low=20.0):
    """Triangular filters equally spaced on the mel scale m = 1127 ln(1 + f/700), Kaldi's layout."""
    key = (sr, nfft, n_mels)
    if key not in _MEL:
        mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)
        lo, hi = mel(low), mel(sr / 2)
        edges = lo + (hi - lo) * np.arange(n_mels + 2) / (n_mels + 1)
        m = mel(np.arange(nfft // 2) * sr / nfft)
        bank = np.zeros((n_mels, nfft // 2))
        for b in range(n_mels):
            l, c, r = edges[b], edges[b + 1], edges[b + 2]
            up, down = (m - l) / (c - l), (r - m) / (r - c)
            bank[b] = np.maximum(0, np.minimum(up, down)) * ((m > l) & (m < r))
        _MEL[key] = bank
    return _MEL[key]


def clip_of(audio, a, b):
    """The middle CLIP seconds of [a, b), repeated to fill CLIP when shorter: the model always sees one shape."""
    mid, half = (a + b) / 2, min(CLIP, b - a) / 2
    x = audio[int(max(0, mid - half) * SR): int((mid + half) * SR)]
    if len(x) < SR * 0.5:
        return None
    reps = int(np.ceil(CLIP * SR / len(x)))
    return np.tile(x, reps)[: int(CLIP * SR)]


class Embedder:
    """WeSpeaker ONNX through OpenVINO: the Intel GPU if it works, else the CPU."""

    def __init__(self, model=None):
        import openvino as ov
        path = Path(model or Path(os.environ.get("STORYBRIDGE_MODELS", "work/models")) / VOICE_FILE)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: bash b70/gpu_setup.sh downloads it")
        core = ov.Core()
        m = core.read_model(str(path))
        frames = 1 + (int(CLIP * SR) - 400) // 160
        m.reshape({m.inputs[0].any_name: [1, frames, 80]})       # fixed shape: compiled once, GPU-friendly
        self.device = "CPU"
        for dev in ([backends.ov_gpu()] if backends.ov_gpu() else []) + ["CPU"]:
            try:
                self.net = core.compile_model(m, dev)
                self.net(np.zeros((1, frames, 80), np.float32))   # test run
                self.device = dev
                break
            except Exception as e:
                print(f"[voices] {dev} failed ({str(e)[:120]})", flush=True)
        backends.say_once(f"voice-msg-{self.device}", f"voiceprints on {self.device} ({path.name})")

    def __call__(self, clip):
        f = fbank(clip)
        f = f - f.mean(axis=0, keepdims=True)                     # mean removal per line (CMN)
        v = np.asarray(self.net(f[None])[0]).reshape(-1).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


def cluster(vecs, same=SAME):
    """Voices: average-linkage clustering on cosine distance, cut where similarity drops below `same`."""
    if len(vecs) == 0:
        return np.zeros(0, int)
    if len(vecs) == 1:
        return np.zeros(1, int)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    z = linkage(pdist(np.stack(vecs), "cosine"), "average")
    return fcluster(z, t=1 - same, criterion="distance") - 1


def link(lines, on, ids, min_lines=3, min_share=0.4, min_lift=1.3):
    """voice -> characters it belongs to: on screen during the voice's lines more than they are on screen
    around them (lift), in at least min_lines lines. lines: dicts with start, end, voice; on: second -> ids."""
    out, stats = {}, {}
    voices = sorted({l["voice"] for l in lines if l.get("voice") is not None})
    for v in voices:
        ls_ = [l for l in lines if l.get("voice") == v]
        if len(ls_) < min_lines:
            continue
        seen = lambda c, l, d=0: any(c in on.get(k + d, ()) for k in range(int(l["start"]), int(l["end"]) + 1))
        # chance level, measured the same way: windows of the same length 6-18 s before and after the line
        near = lambda c, l: np.mean([seen(c, l, d) for d in (-18, -12, -6, 6, 12, 18)])
        cand = []
        for c in ids:
            share = np.mean([seen(c, l) for l in ls_])
            base = max(np.mean([near(c, l) for l in ls_]), 1e-3)
            stats.setdefault(v, {})[c] = [round(float(share), 2), round(float(share / base), 1)]
            if share >= min_share and share / base >= min_lift:
                cand.append((share, c))
        out[v] = [c for _, c in sorted(cand, reverse=True)]
    return out, stats


def main():
    import argparse, json, soundfile
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("--segments")
    a = ap.parse_args()
    audio, sr = soundfile.read(a.wav, dtype="float32")
    assert sr == SR, "16 kHz mono please (dialogue_map.py writes clip.wav that way)"
    if a.segments:
        segs = [s for s in json.loads(Path(a.segments).read_text()) if s["end"] - s["start"] >= MIN_LINE]
    else:
        segs = [{"start": t, "end": t + CLIP, "text": ""} for t in np.arange(0, len(audio) / SR - CLIP, CLIP)]
    emb = Embedder()
    import time
    t0 = time.time()
    vecs, keep = [], []
    for s in segs:
        c = clip_of(audio, s["start"], s["end"])
        if c is not None:
            vecs.append(emb(c)); keep.append(s)
    dt = time.time() - t0
    lab = cluster(vecs)
    print(f"{len(keep)} lines embedded on {emb.device} in {dt:.1f} s ({1000 * dt / max(1, len(keep)):.0f} ms each); "
          f"{len(set(lab))} voices")
    for v in sorted(set(lab), key=lambda v: -list(lab).count(v)):
        ex = [s for s, l in zip(keep, lab) if l == v]
        print(f"  voice {v}: {len(ex)} lines, e.g. " + " | ".join(f"{s['start']:.0f}s {s['text'][:40]}" for s in ex[:3]))


if __name__ == "__main__":
    main()
