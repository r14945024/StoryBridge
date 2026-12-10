"""Stage II step 16e: what to call each character when no name is known: "the man in the brown jacket".

Usage:
    python pipeline/describe_characters.py WORK_DIR [--lang en|zh-TW] [--model ...]

Audio describers call people by their look until a name is given. For each character the vision model sees
three crops of that person (frames where the face identified them, spread over the clip) and gives a short label:
a gender word plus one clearly visible item. A label is kept only if at least two crops agree on it, and two
characters may not share a label (a listener could not tell them apart): both then stay "Person X".
Also writes characters/who_is_who.jpg (faces and label per character) and characters/names_manual.tsv: type a
name after the tab (e.g. "C010<TAB>John") and ad_events.py will use it. Order of use in the narration:
manual name > name learned from dialogue > look label > Person X.
"""
import argparse, json, re, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import describe_gap as dg                            # noqa: E402

PROMPTS = {
    "en": """This image shows one person. Give the short label an audio describer would use to tell this person
apart, like "the man with the grey beard", "the woman in the striped shirt" or "the man in the brown jacket": a gender
word and one clearly visible item of clothing or feature. Name a colour only if that item is plainly one solid colour
in good light; if it has several colours or a pattern, say so ("two-tone", "striped", "patterned") or pick another
feature (hair, beard, glasses, hat). Do not guess "black" for something that is only in shadow.
At most 7 words, lowercase, starting with "the". Answer with the label only.""",
    "zh-TW": """圖中是一個人。請給口述影像員用來區分這個人的簡短稱呼，例如「穿棕色夾克的男子」「圍粉紅圍巾的女子」：
一個看得清楚的衣著或特徵，加上男子或女子。不超過10個字。只回答稱呼本身。""",
}
GENERIC = set("the a an in with and of wearing man woman men women person boy girl".split())


def words(label):
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z]+", label.lower())} - GENERIC


def gender(label):
    m = re.search(r"\b(man|woman|boy|girl)\b|男|女", label.lower())
    return m.group(0) if m else ""


def agree(x, y, lang):
    """Same person-look: same gender and the same distinguishing words, or one a refinement of the other
    ("the man in the hat" ~ "the man in the brown hat"). "dark jacket" vs "brown jacket" is a disagreement."""
    if gender(x) != gender(y) or not gender(x):
        return False
    if lang != "en":
        cx, cy = (set(re.sub(r"男子|女子|男|女|的|穿|戴|圍|拿", "", t)) for t in (x, y))
        return bool(cx and cy) and (cx <= cy or cy <= cx)
    wx, wy = words(x), words(y)
    return bool(wx and wy) and (wx <= wy or wy <= wx)


# Colour words checked against the pixels of the torso (OpenCV HSV: H 0-180, S and V 0-255).
COLOURS = {
    "black": lambda h, s, v: v < 55,
    "dark": lambda h, s, v: v < 90,
    "white": lambda h, s, v: (s < 45) & (v > 170),
    "grey": lambda h, s, v: (s < 45) & (v >= 55) & (v <= 190),
    "gray": lambda h, s, v: (s < 45) & (v >= 55) & (v <= 190),
    "brown": lambda h, s, v: (h >= 5) & (h < 25) & (s >= 50) & (v >= 35) & (v < 180),
    "tan": lambda h, s, v: (h >= 8) & (h < 30) & (s >= 25) & (s < 130) & (v >= 110),
    "beige": lambda h, s, v: (h >= 8) & (h < 30) & (s >= 20) & (s < 110) & (v >= 130),
    "khaki": lambda h, s, v: (h >= 12) & (h < 35) & (s >= 30) & (s < 140) & (v >= 90),
    "red": lambda h, s, v: ((h < 8) | (h > 165)) & (s >= 80) & (v >= 50),
    "maroon": lambda h, s, v: ((h < 10) | (h > 160)) & (s >= 60) & (v >= 30) & (v < 130),
    "orange": lambda h, s, v: (h >= 8) & (h < 22) & (s >= 100) & (v >= 140),
    "yellow": lambda h, s, v: (h >= 20) & (h < 35) & (s >= 80) & (v >= 90),
    "green": lambda h, s, v: (h >= 35) & (h < 88) & (s >= 45) & (v >= 35),
    "olive": lambda h, s, v: (h >= 20) & (h < 45) & (s >= 40) & (v >= 35) & (v < 160),
    "blue": lambda h, s, v: (h >= 88) & (h < 130) & (s >= 45) & (v >= 35),
    "navy": lambda h, s, v: (h >= 95) & (h < 130) & (s >= 40) & (v >= 20) & (v < 130),
    "purple": lambda h, s, v: (h >= 125) & (h < 160) & (s >= 45) & (v >= 35),
    "pink": lambda h, s, v: ((h >= 145) | (h < 10)) & (s >= 25) & (s < 170) & (v >= 140),
}
COLOUR_SHARE = 0.3
TORSO_ITEMS = "jacket|coat|shirt|t-shirt|top|sweater|jumper|hoodie|vest|blouse|suit|dress|cardigan|uniform|overalls|jumpsuit|tank top|parka|blazer"


def torso(crop, face=None):
    """The chest area of a person crop: from a face box (x, y, w, h in crop pixels) when known, else the
    upper-middle of a full-body crop."""
    H, W = crop.shape[:2]
    if face is not None:
        x, y, w, h = face
        y0, y1, x0, x1 = y + 1.4 * h, y + 3.4 * h, x - 0.3 * w, x + 1.3 * w
    else:
        y0, y1, x0, x1 = 0.2 * H, 0.5 * H, 0.28 * W, 0.72 * W
    y0, y1, x0, x1 = (int(max(0, min(lim, v))) for v, lim in ((y0, H), (y1, H), (x0, W), (x1, W)))
    return crop[y0:y1, x0:x1]


def colour_ok(word, chest, crop):
    """Does at least COLOUR_SHARE of the chest show this colour? 'black'/'dark' is not trusted in a dim picture."""
    if chest is None or chest.size < 300:
        return False
    hsv = cv2.cvtColor(chest, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int16)
    if word in ("black", "dark") and np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 2]) < 70:
        return False                                  # everything looks black in the dark
    return float(COLOURS[word](hsv[:, 0], hsv[:, 1], hsv[:, 2]).mean()) >= COLOUR_SHARE


def check_colours(label, views):
    """Remove colour words the pixels do not show on most views. views: [(crop, chest)].
    'the man in the black jacket' over a blue-and-grey jacket -> 'the man in the jacket'."""
    if not label:
        return label, []
    removed = []
    if not re.search(r"\b(%s)s?\b" % TORSO_ITEMS, label):
        return label, []                              # hair, beard, hat, glasses: not on the chest, not checked
    for w in re.findall(r"\b(%s)\b" % "|".join(COLOURS), label):
        votes = sum(colour_ok(w, chest, crop) for crop, chest in views)
        if votes < min(2, len(views)) or not views:
            removed.append(w)
            label = re.sub(rf"\b{w}\b(-colou?red)?[ -]?", "", label, count=1)
    return re.sub(r"\s+", " ", label).strip(), removed


def pick(answers, lang):
    """The answer most other crops agree with (ties: the more specific one); None if no two crops agree."""
    support = [(sum(agree(x, y, lang) for j, y in enumerate(answers) if j != i), len(x), x) for i, x in enumerate(answers)]
    best = max(support, default=(0, 0, None))
    return best[2] if best[0] >= 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("--lang", choices=list(PROMPTS), default="en")
    ap.add_argument("--model", default="qwen3-vl:2b-instruct")
    a = ap.parse_args()
    work = Path(a.work); ch = work / "characters"
    bank = json.loads((ch / "characters.json").read_text())
    frames = json.loads(next(f for f in sorted(ch.glob("scene_*fps.json")) if "premerge" not in f.name).read_text())["frames"]
    cap = cv2.VideoCapture(str(work / "clip.mp4"))
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cache_f = ch / "labels_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}

    labels, rows, report = {}, [], []
    for c in bank["characters"]:
        cid = c["id"]
        obs = [(f["t"], p["box"]) for f in frames for p in f["people"]
               if p["id"] == cid and p["by"] in ("face", "face+clothes") and p["box"][3] >= 0.4 * H]
        picks = [obs[i] for i in np.linspace(0, len(obs) - 1, 3).astype(int)] if len(obs) >= 3 else obs
        answers, crops = [], []
        for t, (x, y, w, h) in picks:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if not ok:
                continue
            x0, y0 = int(max(0, x - 0.1 * w)), int(max(0, y - 0.05 * h))
            crop = img[y0:int(min(img.shape[0], y + 1.05 * h)), x0:int(min(img.shape[1], x + 1.1 * w))]
            if crop.size == 0:
                continue
            crops.append(crop)
            key = f"{a.lang}@{cid}@{t:.2f}"
            if key not in cache:
                s = 448 / max(crop.shape[:2])
                jpg = cv2.imencode(".jpg", cv2.resize(crop, None, fx=s, fy=s))[1].tobytes()
                cache[key] = dg.ask(a.model, PROMPTS[a.lang], jpg).strip().strip('."「」').lower() \
                    if a.lang == "en" else dg.ask(a.model, PROMPTS[a.lang], jpg).strip().strip("。「」")
                cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
            answers.append(cache[key])
        label = pick(answers, a.lang)
        if label and a.lang == "en" and not label.startswith("the "):
            label = "the " + re.sub(r"^(a|an)\s+", "", label)
        if label and a.lang == "en":                  # colours must be in the pixels, not a guess
            label, removed = check_colours(label, [(c, torso(c)) for c in crops])
            if removed:
                answers.append(f"(colour not in the picture: {', '.join(removed)})")
        labels[cid] = label
        report.append([cid, " / ".join(answers) or "(no clear full-body view)", label])
        faces = sorted((ch / "faces").glob(f"{cid}_*.jpg"))[:4]
        tiles = [cv2.resize(cv2.imread(str(p)), (96, 96)) for p in faces]
        tiles += [cv2.resize(k, (72, 96)) for k in crops[:2]]
        if tiles:
            strip = np.hstack(tiles)
            head = np.zeros((28, strip.shape[1], 3), np.uint8)
            cv2.putText(head, f"{cid}  {label or '-'}"[:60], (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            rows.append(np.vstack([head, strip]))
    cap.release()

    # two characters with the same look cannot be told apart: neither gets a label
    for i, j in [(i, j) for i in labels for j in labels if i < j]:
        if labels[i] and labels[j] and (labels[i] == labels[j] or agree(labels[i], labels[j], a.lang)):
            for r in report:
                if r[0] in (i, j):
                    r[2] = f"(dropped: same look as {j if r[0] == i else i}: {labels[r[0]]})"
            labels[i] = labels[j] = None
    for c in bank["characters"]:
        c["label"], c["label_source"] = labels.get(c["id"]) or "", "vision model, 2 of 3 crops agree" if labels.get(c["id"]) else ""
    (ch / "characters.json").write_text(json.dumps(bank, indent=1, ensure_ascii=False))
    if rows:
        width = max(r.shape[1] for r in rows)
        cv2.imwrite(str(ch / "who_is_who.jpg"),
                    np.vstack([np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)]) for r in rows]))
    manual = ch / "names_manual.tsv"
    if not manual.exists():
        manual.write_text("# type a name after the tab to use it in the narration (see who_is_who.jpg)\n"
                          + "".join(f"{c['id']}\t\n" for c in bank["characters"]))
    md = ["# What to call each character", "", "| Character | Model answers (3 crops) | Label used |", "|---|---|---|"]
    md += [f"| {cid} | {ans} | {lab or '— (Person X)'} |" for cid, ans, lab in report]
    md += ["", f"Names typed into `{manual.name}` override these labels."]
    (ch / "labels_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
