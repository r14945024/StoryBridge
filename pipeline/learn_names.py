"""Stage II step 16d: learn character names from the dialogue alone (no cast list, no prior information).

Usage:
    python pipeline/learn_names.py WORK_DIR [--min-mentions 2] [--min-lift 1.3] [--dry-run]

1. Names: words the characters call each other, from transcript.json (transcribe.py): a capitalised word set off
   by a comma or ending a clause ("I apologize, Harry." "Hey, John." "Linda, hi."), or an introduction
   ("this is Linda", "I'm Art", "my name is ..."). Interjections and titles (Oh, God, Sir, Mom ...) are not names.
2. Evidence: for every mention, who is on screen from 1 s before to 2 s after it (characters/scene_1fps.json).
   lift = how often a character is on screen at that name's mentions / how often they are on screen at all.
3. A name goes to a character only if it was said >= --min-mentions times, the character was on screen at
   >= half of its mentions, beats the next character by >= --margin (two people who always appear together are
   a tie), lift >= --min-lift, and the best assignment over all names and characters (Hungarian) agrees.
   Vocatives are weak evidence ("Hey, John" is usually shot on the speaker), so expect few names from a short
   clip; introductions ("this is Linda") are the strong cases. Anything less stays "Person X": a wrong name misleads more than a placeholder.
Writes the names into characters.json ("name", "name_source": "dialogue") and characters/names_report.md.
"""
import argparse, json, re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

WINDOW = (-1.0, 2.0)
NOT_NAMES = set("""I Oh Ah Well Okay Ok OK Yes Yeah No Nope Hey Hi Hello Bye Goodbye God Jesus Christ Lord Sir Madam Ma'am
Mom Mum Dad Mother Father Mister Miss Doctor Doc Professor Everybody Everyone Guys Man Dude Honey Baby Darling Buddy Pal
Please Thanks Thank Sorry Look Listen Come Right Sure Wait Mr Mrs Ms Dr So And But Then Now Here There What Why How Who
Where When Really Good Great Fine Nice Excuse Wow Huh Hmm Uh Um Alright All Just Maybe Absolutely Exactly Monday Tuesday
Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November
December Christmas English American Earth Okay
Manager Boss Chief Officer Director Teacher Mayor Chairman Secretary Sergeant Nurse Coach Captain""".split())   # titles
NAME = r"([A-Z][a-z]{2,})"
PATTERNS = [
    rf"(?:^\s*|[,.!?]\s+)(?:(?:hey|hi|hello|oh|well|okay|thanks|bye|look|listen|come on)\s*,?\s+)?{NAME}\s*[,.!?]",  # "Harry, ..." "Hey, John."
    rf",\s*{NAME}\s*[.!?,]",                                                  # "..., John." "Linda, hi"
    rf"\b(?:this is|that's|i'm|i am|my name is|meet|call me)\s+{NAME}\b",     # introductions
]


def mentions(transcript):
    """(name, time) for every way of addressing or introducing someone. A capitalised word that only ever starts
    a sentence ("Strippers." "Still, ...") is not taken for a name: it must also occur inside a sentence."""
    inside = {m.group(1) for seg in transcript for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b" + NAME, seg["text"].strip())}
    out = []
    for seg in transcript:
        text = " " + seg["text"]
        words = seg.get("words") or []
        for pat in PATTERNS:
            for m in re.finditer(pat, text, flags=re.I):
                nm = m.group(1)
                if not nm[0].isupper() or nm in NOT_NAMES or nm.upper() == nm or nm not in inside:
                    continue
                nxt = re.match(r"[\s.,!?…-]*(\w+)", text[m.end(1):])   # a stammer: "Neigh... Neighborhood", "P-Pacific"
                if nxt and len(nxt.group(1)) > len(nm) and nxt.group(1).lower().startswith(nm.lower()):
                    continue
                t = next((w["start"] for w in words if re.sub(r"\W", "", w["word"]) == nm), None)
                if t is None:                                  # no word timing: place it by its share of the segment
                    t = seg["start"] + (seg["end"] - seg["start"]) * m.start(1) / max(1, len(text))
                out.append((nm, round(t, 2), seg["text"]))
    return sorted(set(out), key=lambda x: x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("--min-mentions", type=int, default=2)
    ap.add_argument("--min-lift", type=float, default=1.3)
    ap.add_argument("--margin", type=float, default=0.3, help="best character's share must beat the next by this")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    work = Path(a.work); ch = work / "characters"
    transcript = json.loads((work / "transcript.json").read_text())
    if not transcript:
        raise SystemExit("transcript.json is empty: run pipeline/transcribe.py first")
    bank = json.loads((ch / "characters.json").read_text())
    ids = [c["id"] for c in bank["characters"]]
    frames = json.loads(next(f for f in sorted(ch.glob("scene_*fps.json")) if "premerge" not in f.name).read_text())["frames"]
    on = {f["t"]: {p["id"] for p in f["people"] if p["id"]} for f in frames}
    base = {c: np.mean([c in s for s in on.values()]) if on else 0.0 for c in ids}

    ms = mentions(transcript)
    names = sorted({n for n, _, _ in ms})
    count = {n: sum(1 for x, _, _ in ms if x == n) for n in names}
    share = np.zeros((len(names), len(ids)))
    for r, n in enumerate(names):
        times = [t for x, t, _ in ms if x == n]
        for k, c in enumerate(ids):
            share[r, k] = np.mean([any(c in s for ft, s in on.items() if t + WINDOW[0] <= ft <= t + WINDOW[1]) for t in times])
    lift = np.divide(share, [max(base[c], 1e-6) for c in ids])
    ok = (share >= 0.5) & (lift >= a.min_lift) & np.array([[count[n] >= a.min_mentions] * len(ids) for n in names]).reshape(share.shape) \
        if names else np.zeros((0, len(ids)), bool)
    for r in range(len(names)):                       # the best character must stand out: two always together is a tie
        top = np.sort(share[r])[::-1]
        if len(top) > 1 and top[0] - top[1] < a.margin:
            ok[r] = False
    assigned = {}
    if names and ids:
        rows, cols = linear_sum_assignment(-(share * np.log1p(lift) * ok))
        assigned = {ids[k]: names[r] for r, k in zip(rows, cols) if ok[r, k]}

    md = ["# Names learned from the dialogue", "",
          f"A name is used only if said ≥ {a.min_mentions} times, its character on screen at ≥ 50 % of the mentions "
          f"(window {WINDOW[0]:+.0f}…{WINDOW[1]:+.0f} s), ahead of the next character by ≥ {a.margin:.0%} and lift ≥ "
          f"{a.min_lift}. Otherwise the placeholder stays.", "",
          "| Character | Name | Mentions | On screen at mentions | Lift |", "|---|---|---|---|---|"]
    for k, c in enumerate(ids):
        n = assigned.get(c)
        if n:
            r = names.index(n)
            md.append(f"| {c} | **{n}** | {count[n]} | {share[r, k]:.0%} | {lift[r, k]:.1f} |")
        else:
            md.append(f"| {c} | — | | | |")
    md += ["", "## All names heard", "", "| Name | Mentions | Best match | On screen | Lift | Used |", "|---|---|---|---|---|---|"]
    for r, n in enumerate(names):
        k = int(np.argmax(share[r] * np.log1p(lift[r]))) if ids else 0
        md.append(f"| {n} | {count[n]} | {ids[k] if ids else '—'} | {share[r, k]:.0%} | {lift[r, k]:.1f} | "
                  f"{'yes' if n in assigned.values() else 'no'} |")
    md += ["", "## Mentions", ""] + [f"- `{t:7.1f}s` **{n}** — {txt}" for n, t, txt in ms]
    (ch / "names_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:6 + len(ids)]))
    if a.dry_run:
        return
    for c in bank["characters"]:
        if c["id"] in assigned:
            c["name"], c["name_source"] = assigned[c["id"]], "dialogue (learn_names.py)"
        elif c.get("name_source", "").startswith("dialogue"):
            c["name"], c["name_source"] = "", ""             # a name from an earlier run that no longer holds
    (ch / "characters.json").write_text(json.dumps(bank, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
