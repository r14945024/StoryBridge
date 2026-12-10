"""Stage II step 14b: base mix for "original dialogue + Chinese AI description" (no dubbing).

Usage:
    python pipeline/orig_base.py WORK_DIR clone/all/ad_lines.json [--speakers clone/all/all_lines.json] [--out orig_base]

The film's own audio is kept, English dialogue included. Gap descriptions (ad_lines.json) are mixed in
with the original ducked to DUCK underneath. The dialogue lines (transcript.json, with speakers from an
earlier speaker-ID run when given) are written as placement entries so extended_ad.py can add speaker
tags and pause-the-picture descriptions without ever talking over a line.
Writes WORK_DIR/clone/<out>.mp4 and <out>_placement.json in dub_mix.py's format.
"""
import argparse, json, subprocess
from pathlib import Path

import numpy as np

from dub_mix import SR, envelope, read_audio, trim_silence

DUCK = 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("ad")
    ap.add_argument("--speakers", default="clone/all/all_lines.json"); ap.add_argument("--out", default="orig_base")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=300)
    a = ap.parse_args()
    work = Path(a.work); S, E = a.start, a.end
    film = read_audio(work / "clip.mp4", S, E - S)
    spk = {}
    if (work / a.speakers).exists():
        spk = {round(x["orig_start"], 2): x.get("speaker") for x in json.loads((work / a.speakers).read_text())["lines"]
               if x["kind"] == "dub"}
    lines = [{"zh": "", "en": s["text"], "kind": "dub", "speaker": spk.get(round(s["start"], 2)),
              "orig_start": s["start"], "start": s["start"], "delay": 0.0, "dur": round(s["end"] - s["start"], 2), "tempo": 1.0}
             for s in json.loads((work / "transcript.json").read_text()) if S <= s["start"] < E]
    adf = work / a.ad
    ads = []
    for d in json.loads(adf.read_text())["lines"]:
        if S <= d["orig_start"] < E:
            y = trim_silence(read_audio(adf.parent / d["file"]))
            ads.append((d, y))
            lines.append({"zh": d["zh"], "en": None, "kind": "audio_description", "speaker": None,
                          "orig_start": d["orig_start"], "start": d["orig_start"], "delay": 0.0,
                          "dur": round(len(y) / SR, 2), "tempo": 1.0})
    env = envelope(len(film), [(d["orig_start"] - S, d["orig_start"] - S + len(y) / SR) for d, y in ads])
    out = film * (DUCK + (1 - DUCK) * env)[:, None]
    for d, y in ads:
        i = int((d["orig_start"] - S) * SR)
        out[i:i + len(y)] += y[: max(0, len(out) - i)] * 1.2
    out *= min(1.0, 0.98 / np.abs(out).max())
    wav = work / "clone" / f"_{a.out}.wav"
    import soundfile as sf
    sf.write(str(wav), out, SR)
    mp4 = work / "clone" / f"{a.out}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(S), "-t", str(E - S), "-i", str(work / "clip.mp4"),
                    "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart", str(mp4)], check=True)
    wav.unlink()
    (work / "clone" / f"{a.out}_placement.json").write_text(json.dumps(
        {"rule": "original audio kept; ducked under description", "window": [S, E],
         "lines": sorted(lines, key=lambda p: p["start"])}, indent=1, ensure_ascii=False))
    print(f"wrote {mp4} · dialogue lines {sum(p['kind'] == 'dub' for p in lines)} "
          f"(speaker known {sum(bool(p['speaker']) for p in lines)}) · descriptions {len(ads)}")


if __name__ == "__main__":
    main()
