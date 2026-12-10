"""Stage II step 10: mix Chinese dub lines over the film with the "dialogue = dub only" rule.

Usage:
    python pipeline/dub_mix.py WORK_DIR clone/D_lines.json [clone/X_lines.json ...] [--start 195 --end 212] [--out NAME]

Rule: while anyone speaks (VAD speech intervals) or a dub line plays, the original audio (all voices,
music, effects) is muted; elsewhere the original plays untouched. Gain changes use short linear fades.
No source separation is needed. Every clip is trimmed of leading/trailing silence; a clip longer than its
window (until the next line's original start) is time-compressed, pitch kept, up to --max-tempo. Lines are
placed at their original start and pushed later only to avoid overlapping the previous line, so delay
cannot snowball.

Writes WORK_DIR/clone/<NAME>.mp4 and <NAME>_placement.json.
"""
import argparse, json, subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
FADE = 0.15       # seconds
GAP = 0.25        # minimum pause between consecutive dub lines
SILENCE_DB = -45  # trim threshold for leading/trailing silence


def trim_silence(y, pad=0.04):
    e = 20 * np.log10(np.abs(y).max(axis=1) + 1e-9)
    idx = np.where(e > SILENCE_DB)[0]
    if not len(idx):
        return y
    p = int(pad * SR)
    return y[max(0, idx[0] - p):min(len(y), idx[-1] + p)]


def compress(y, tempo):
    """Pitch-preserving speed-up via ffmpeg atempo."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                          "-af", f"atempo={tempo:.3f}", "-f", "f32le", "-"], input=y.astype(np.float32).tobytes(),
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def read_audio(path, start=None, dur=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start), "-t", str(dur)] if start is not None else []) + \
          ["-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).copy()


def envelope(n, intervals):
    """1 = original audible, 0 = muted; linear fades of FADE seconds at each edge."""
    g = np.ones(n, np.float32)
    f = int(FADE * SR)
    for a, b in intervals:
        i, j = max(0, int(a * SR)), min(n, int(b * SR))
        if j <= i:
            continue
        g[i:j] = 0
        lo = max(0, i - f); g[lo:i] = np.minimum(g[lo:i], np.linspace(1, 0, i - lo, dtype=np.float32))
        hi = min(n, j + f); g[j:hi] = np.minimum(g[j:hi], np.linspace(0, 1, hi - j, dtype=np.float32))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("lines", nargs="+")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float)
    ap.add_argument("--out", default="dub_mix")
    ap.add_argument("--max-tempo", type=float, default=1.35)
    a = ap.parse_args()
    work = Path(a.work)
    tl = json.loads((work / "timeline.json").read_text())
    end = a.end or tl["duration"]
    S = a.start

    film = read_audio(work / "clip.mp4", S, end - S)
    n = len(film)
    dubs = []
    for f in a.lines:
        doc = json.loads((work / f).read_text())
        for ln in doc["lines"]:
            if ln.get("orig_start") is not None and S <= ln["orig_start"] < end:
                dubs.append({**ln, "path": str((work / f).parent / ln["file"])})
    dubs.sort(key=lambda d: d["orig_start"])

    placed, free = [], -1e9
    for k, d in enumerate(dubs):
        st = max(d["orig_start"], free + GAP)
        y = trim_silence(read_audio(d["path"]))
        nxt = dubs[k + 1]["orig_start"] if k + 1 < len(dubs) else end
        window = max(0.3, nxt - GAP - st)
        tempo = 1.0
        if len(y) / SR > window:
            tempo = min(a.max_tempo, (len(y) / SR) / window)
            y = compress(y, tempo)
        placed.append({"zh": d["zh"], "en": d.get("en"), "kind": d.get("kind", "dub"), "speaker": d.get("speaker"),
                       "orig_start": d["orig_start"], "start": round(st, 2),
                       "delay": round(st - d["orig_start"], 2), "dur": round(len(y) / SR, 2),
                       "tempo": round(tempo, 2), "audio": y})
        free = st + len(y) / SR

    mute = [(a_ - S, b_ - S) for a_, b_ in tl["speech"] if b_ > S and a_ < end]
    mute += [(p["start"] - S, p["start"] - S + p["dur"]) for p in placed]
    env = envelope(n, mute)
    out = film * env[:, None]
    for p in placed:
        i = int((p["start"] - S) * SR)
        y = p["audio"][: max(0, n - i)] * 1.4
        out[i:i + len(y)] += y
    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak

    wav = work / "clone" / f"_{a.out}.wav"
    sf.write(str(wav), out, SR)
    mp4 = work / "clone" / f"{a.out}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(S), "-t", str(end - S), "-i", str(work / "clip.mp4"),
                    "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "h264_videotoolbox", "-b:v", "3M",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(mp4)], check=True)
    wav.unlink()
    muted = float((env == 0).sum()) / SR
    (work / "clone" / f"{a.out}_placement.json").write_text(json.dumps(
        {"rule": "original muted during speech and dub lines", "fade_s": FADE, "window": [S, end],
         "lines": [{k: v for k, v in p.items() if k != "audio"} for p in placed]}, indent=1, ensure_ascii=False))
    for p in placed:
        print(f"{p['start']:7.2f}s (+{p['delay']:.2f}) {p['dur']:.2f}s  {p['zh']}")
    dl = sorted(p["delay"] for p in placed)
    print(f"wrote {mp4} · dub lines {len(placed)} · original muted on ~{muted:.1f}s of {end - S:.1f}s")
    print(f"delay: median {dl[len(dl) // 2]:.2f}s, max {dl[-1]:.2f}s, >1s: {sum(x > 1 for x in dl)} · "
          f"sped up: {sum(p['tempo'] > 1 for p in placed)} (max ×{max(p['tempo'] for p in placed):.2f})")


if __name__ == "__main__":
    main()
