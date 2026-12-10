"""Stage II step 5: draft audio description for one dialogue-free gap.

Usage:
    python pipeline/describe_gap.py WORK_DIR [--gap 0] [--lang zh-TW|en] [--model qwen3-vl:2b-instruct] [--max-frames 8]

Reads WORK_DIR/clip.mp4, timeline.json (gaps, shots) and characters/{presence,characters}.json.
Writes WORK_DIR/narration/gap{N}_{lang}.json (MVP event schema) and .md.

Per sampled frame the vision model gets: the image, the previous line (continuity), the length
budget for its slot, and which characters face memory says are on screen (placeholder names).
On-screen text (credits, signs) is read by OCR on the full-resolution frame and inserted by code;
when the slot is short, the text itself becomes the line, so credits are never dropped.
Lines over budget, missing on-screen text, or naming someone memory does not place on screen
are flagged for review.

zh-TW is the default: the target audience is blind viewers in Taiwan. Budgets are in spoken
units (one CJK character, or two per Latin word) at ~4 units/s; output is forced to Taiwan
Traditional Chinese with OpenCC.
"""
import argparse, json, re, sys, time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import backends                                      # noqa: E402

EDGE = 0.3          # silence kept before the next line / dialogue
MIN_SLOT = 3.0      # seconds; shorter slots are merged into the previous one
OCR_CONF = 0.85
SMALL = {"a", "an", "and", "by", "for", "of", "the", "to", "in", "on", "presents", "present"}  # credit verbs read as prose

LANG = {
    "en": {
        "rate": 2.5, "unit": "words", "person": "Person {}", "nobody": "no people detected", "sep": ", ",
        "credit": "{text}", "title": "Title: {text}",
        "prompt": """You write audio description for blind viewers of a film.
Describe ONLY what is visible in this frame, in present tense, as one sentence of at most {budget} words.
Priorities: who is doing what, then setting.
People on screen according to face memory: {people}. Refer to them only by these labels, and only if clearly visible.
Do not guess names, ages, emotions, intentions or story. No camera jargon. No "we see".
Previous line (avoid repeating it): {prev}
Answer with the sentence only.""",
        "shorten": """Rewrite this audio-description sentence in at most {budget} words. Keep the most important visible
action; drop setting details first. Keep person labels exactly as written. Answer with the sentence only.
Sentence: {line}""",
        "no_text": "\nIgnore all on-screen text; describe the picture only.",
        "no_repeat": "\nThis frame differs from the previous line; describe what is specific to it.",
        "no_people": "\nNote: there are no people in this frame; do not mention any person.",
        "empty": r"\b(dark|black|blank) (screen|frame)\b|no visible",
        "text_clause": r'"|\btext\b|overlaid|caption',
        "figurative": r"\b(like a|as if|seems)\b",
        "generic_person": r"\b(a|the) (man|woman|person)\b|^(man|woman)\b",
        "any_person": r"\b(man|woman|person|people|someone|boy|girl|Person [A-Z])\b",
    },
    "zh-TW": {
        "rate": 4.0, "unit": "字", "person": "人物{}", "nobody": "畫面中沒有偵測到任何人", "sep": "，",
        "credit": "字幕：{text}", "title": "片名：{text}",
        "prompt": """你是為視障觀眾撰寫電影口述影像的口述員。請用台灣慣用的繁體中文，以現在式描述這個畫面「看得到」的內容，
只寫一句話，不超過 {budget} 個字。優先順序：誰在做什麼，其次才是場景。
人臉記憶判斷畫面中的人物：{people}。提到人物時只能用這些代號，而且必須清楚可見才提。
用平實、具體的口語；不要用成語、四字詞堆疊、比喻或文學修辭。
好的例子：「一名男子把紙箱搬上小貨車。」「兩個人坐在木桌旁說話。」「山坡上有幾棵松樹，遠處有房子。」
不要猜測姓名、年齡、情緒、意圖或劇情；不要使用鏡頭術語；不要說「我們看到」。
上一句口述（避免重複）：{prev}
只回答那一句話。""",
        "shorten": """請把這句口述影像改寫成不超過 {budget} 個字的繁體中文。保留最重要的可見動作，先刪掉場景細節。
人物代號必須原樣保留。只回答改寫後的句子。
句子：{line}""",
        "no_text": "\n忽略畫面上的所有文字，只描述影像本身。",
        "no_repeat": "\n這個畫面和上一句不同，請描述這個畫面獨有的內容。",
        "no_people": "\n注意：這個畫面裡沒有人，不要提到任何人物。",
        "empty": r"黑畫面|黑屏|全黑|一片黑|沒有可見|無可見|\b(dark|black) screen\b",
        # Taiwan wording the s2twp converter misses
        "terms": {"皮卡車": "小貨車", "皮卡": "小貨車", "黑屏": "黑畫面", "視頻": "影片", "屏幕": "螢幕"},
        "text_clause": r"「|」|\"|文字|字幕|字樣|標題",
        "figurative": r"像|彷彿|宛如|似乎|婆娑|蔥鬱|靜謐|悠然",
        "generic_person": r"一名男子|一名女子|一個男人|一個女人|男子|女子|男人|女人|一個人",
        "any_person": r"人物[A-Z]|男子|女子|男人|女人|一個人|人們|有人|男孩|女孩|老人",
    },
}


def story_context(work, lang):
    """Setup-only story context (context.json, from the first plot paragraph: no spoilers) and character roles
    (characters.json descriptions). Helps the model name people; it must still describe only what is visible."""
    f = work / "context.json"
    if lang == "en" or not f.exists():
        return "", {}
    roles = {c["id"]: c["description"] for c in json.loads((work / "characters/characters.json").read_text())["characters"]
             if c.get("description")}
    return ("故事開場設定（只用來認出人物和場合，不要說出畫面中看不到的事，也不要說出人物的職業或關係）："
            + json.loads(f.read_text())["setting"] + "\n"), roles


def units(line, lang):
    if lang == "en":
        return len(line.split())
    return len(re.findall(r"[一-鿿]", line)) + 2 * len(re.findall(r"[A-Za-z0-9']+", line))


def clean(text, lang):
    text = re.sub(r"\s+", " ", text.strip().strip('"「」')).strip()
    if lang == "en":
        return text if text.endswith((".", "!", "?")) else text + "."
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", text).replace(",", "，").rstrip("。.")
    return text + "。"


# production/crew cards carry no story information for a listener: skip them
# a picture with nothing in it is not a description ("Black screen, nothing visible."): never said (Live and Prepared)
EMPTY_PICTURE = re.compile(r"\bnothing (is |else is )?visible\b|^(a |the )?(black|blank|empty) (screen|frame|image)\s*[.,]", re.I)
CREW = re.compile(r"\b(presents?|productions?|entertainment|pictures|studios?|films?|a film by|directed by|"
                  r"produced by|producers?|written by|screenplay|music by|casting|edited by|editor|cinematography|"
                  r"director of photography|executive|in association with|starring|production design|costume)\b", re.I)


def classify_text(text, title):
    """'title' if the film title is on screen, 'crew' for company/credit cards, else 'caption'."""
    if not text:
        return ""
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    if title and norm(title) in norm(text):
        return "title"
    return "crew" if CREW.search(text) or re.fullmatch(r"[A-Z][\w.\-]*( [A-Z][\w.\-]*)*'s", text) else "caption"


def slot_text(ocr, cap, start, end, step=1.5, max_samples=5):
    """OCR several frames across the slot (titles often fade in late); keep the most complete reading."""
    best, t = "", start
    for _ in range(max_samples):
        if t >= end:
            break
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            txt = read_text(ocr, frame)
            if len(txt) > len(best):
                best = txt
        t += step
    return best


def read_text(ocr, img):
    """OCR at full resolution (downscaled credits lose their letter spacing). Returns title-cased text or ''."""
    res, _ = ocr(img)
    lines = [r[1] for r in (res or []) if float(r[2]) >= OCR_CONF and r[1].isascii() and len(r[1].strip()) >= 3]
    words = " ".join(lines).split()
    return " ".join(w.capitalize() if i == 0 or w.lower() not in SMALL else w.lower()
                    for i, w in enumerate(w.lower() for w in words)).replace("'S", "'s")


def clause_fit(line, budget, lang):
    """Deterministic last resort: keep leading clauses that fit the budget."""
    sep, keep = LANG[lang]["sep"], []
    for part in line.rstrip(".。").split(sep):
        if units(sep.join(keep + [part]), lang) > budget:
            break
        keep.append(part)
    return clean(sep.join(keep), lang) if keep else line


def similar(a, b, lang):
    """Share of a's content (CJK chars or words) already present in b."""
    tok = (lambda x: set(re.findall(r"[\u4e00-\u9fff]", x))) if lang != "en" else (lambda x: set(x.lower().split()))
    ta = tok(a)
    return len(ta & tok(b)) / len(ta) if ta else 0.0


def has_text(line, text):
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    return norm(text) in norm(line)


def ask(model, prompt, jpg=None, timeout=180):
    return backends.vlm(model, prompt, [jpg] if jpg else [], temperature=0.1, max_tokens=100, timeout=timeout)


def sample_times(gap, shots, max_frames, every=6.0):
    times = []
    for s in shots:
        a, b = max(s["start"], gap["start"]), min(s["end"], gap["end"])
        if b - a < 0.5:
            continue
        t = a + min(1.0, (b - a) / 2)
        while t < b and len(times) < max_frames:
            times.append(round(t, 2)); t += every
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--lang", choices=list(LANG), default="zh-TW")
    ap.add_argument("--model", default="qwen3-vl:2b-instruct"); ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--context", action="store_true", help="give the model the setup-only story context (larger models)")
    a = ap.parse_args()
    L, lang = LANG[a.lang], a.lang
    to_tw = (lambda s: s)
    if lang == "zh-TW":
        from opencc import OpenCC
        cc = OpenCC("s2twp")                     # the model may answer in Simplified Chinese

        def to_tw(s):
            s = cc.convert(s)
            for k, v in L["terms"].items():
                s = s.replace(k, v)
            return s
    work = Path(a.work)
    tl = json.loads((work / "timeline.json").read_text())
    cast_file = work / "cast.json"   # film title from metadata-assisted mode, if available
    film_title = (re.sub(r"_", " ", json.loads(cast_file.read_text())["source"].split("/wiki/")[1].split("#")[0])
                  if cast_file.exists() else "")
    pres = json.loads((work / "characters/presence.json").read_text())
    # single-letter placeholders ("A") collide with English words, so speak them as "Person A" / 人物A
    names = {c["id"]: (L["person"].format(c["name"]) if re.fullmatch(r"[A-Z]", c.get("name") or "") else c.get("name") or c["id"])
             for c in json.loads((work / "characters/characters.json").read_text())["characters"]}
    setting, roles = story_context(work, lang) if a.context else ("", {})
    gap = tl["gaps"][a.gap]
    offset = tl.get("offset", 0)
    say = lambda prompt, jpg=None: clean(to_tw(ask(a.model, setting + prompt, jpg)), lang)

    times = sample_times(gap, tl["shots"], a.max_frames)
    slots = []                       # merge too-short slots into the previous one
    for i, t in enumerate(times):
        end = (times[i + 1] if i + 1 < len(times) else gap["end"]) - EDGE
        if slots and end - t < MIN_SLOT:
            slots[-1]["end"] = end
        else:
            slots.append({"t": t, "end": end})

    out = work / "narration"; out.mkdir(exist_ok=True)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    cap = cv2.VideoCapture(str(work / "clip.mp4"))
    events, prev, total_s = [], "（無）" if lang != "en" else "none", 0.0
    for n, s in enumerate(slots):
        cap.set(cv2.CAP_PROP_POS_MSEC, s["t"] * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        text = slot_text(ocr, cap, s["t"], s["end"])
        kind = classify_text(text, film_title)
        if kind == "crew":
            print(f"{s['t']:6.1f}s  (skipped credit card: {text})")
        if kind == "title":
            text = film_title
        cap.set(cv2.CAP_PROP_POS_MSEC, s["t"] * 1000)
        img = cap.read()[1]
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        sec = next((x for x in pres["seconds"] if x["t"] == offset + int(s["t"])), {"present": []})
        on = [p["id"] for p in sec["present"] if p["id"] != "unknown"]
        anyone = bool(sec["present"])                    # any face, identified or not
        people = "、".join(names[i] + (f"（{roles[i]}）" if i in roles else "") for i in on) if lang != "en" \
            else ", ".join(names[i] for i in on)
        people = people or L["nobody"]
        budget = max(4, int((s["end"] - s["t"]) * L["rate"]))
        if kind == "crew":
            text = ""                                    # describe the picture instead
        credit = clean(L["title" if kind == "title" else "credit"].format(text=text), lang) if text else ""
        t0 = time.time()
        if text and budget <= units(credit, lang) + 4:   # short slot: the credit itself is the line
            line = credit
        elif text:                                       # credit + scene, composed in code, not by the model
            room = budget - units(credit, lang)
            scene = say(L["prompt"].format(budget=room, people=people, prev=prev) + L["no_text"], jpg)
            # the model sometimes restates the credit anyway; drop clauses about on-screen text
            parts = [c for c in scene.rstrip(".。").split(L["sep"]) if not re.search(L["text_clause"], c, re.I)]
            scene = clean(L["sep"].join(parts), lang) if parts else ""
            if scene and similar(scene, prev, lang) > 0.6:   # copied from the previous line: credit only
                scene = ""
            if units(scene, lang) > room:
                scene = clause_fit(say(L["shorten"].format(budget=room, line=scene)), room, lang)
            glue = ". " if lang == "en" else "。"
            line = clean(credit.rstrip(".。") + glue + scene.rstrip(".。"), lang) \
                if scene and units(scene, lang) <= room else credit
        else:
            line = say(L["prompt"].format(budget=budget, people=people, prev=prev), jpg)
        ghost = lambda x: not anyone and re.search(L["any_person"], x, re.I)
        if ghost(line):                                  # mentions a person but no face was detected: retry once
            line = say(L["prompt"].format(budget=budget, people=people, prev=prev) + L["no_people"]
                       + (L["no_text"] if text else ""), jpg)
            if text:
                line = clean(credit.rstrip(".。") + ("。" if lang != "en" else ". ") + line.rstrip(".。"), lang)
        if not text and similar(line, prev, lang) > 0.6:   # small models copy the previous line: ask once more
            line = say(L["prompt"].format(budget=budget, people=people, prev=prev) + L["no_repeat"], jpg)
            if similar(line, prev, lang) > 0.6:
                print(f"{s['t']:6.1f}s  (silent: repeats previous line)")
                continue
        if re.search(L["empty"], line, re.I) and not text:   # nothing to describe: stay silent
            total_s += time.time() - t0
            print(f"{s['t']:6.1f}s  (silent: {line})")
            continue
        if units(line, lang) > budget and not text:      # one text-only shortening pass, then clause trim
            line = clause_fit(say(L["shorten"].format(budget=budget, line=line)), budget, lang)
        labeled = False
        if len(on) == 1 and names[on[0]] not in line:    # one known person on screen: name them in code
            m = re.search(L["generic_person"], line, re.I)
            if m:
                line = line[:m.start()] + names[on[0]] + line[m.end():]
                labeled = True
        total_s += time.time() - t0
        size = units(line, lang)
        flags = []
        if size > budget:
            flags.append(f"over budget ({size}/{budget} {L['unit']})")
        if text and not has_text(line, text):
            flags.append(f'on-screen text missing: "{text}"')
        if re.search(L["figurative"], line, re.I):
            flags.append("figurative wording")
        named = {names[i] for i in names if re.search(rf"(?<![A-Za-z]){re.escape(names[i])}(?![A-Za-z])", line)}
        stray = named - {names[i] for i in on}
        if stray:
            flags.append("names someone not on screen: " + ", ".join(sorted(stray)))
        if labeled:
            flags.append("person label inserted from face memory")
        if ghost(line):
            flags.append("mentions a person but no face detected")
        events.append({"id": f"g{a.gap}_{n + 1}", "t": round(offset + s["t"], 2), "slot_end": round(offset + s["end"], 2),
                       "description": line, "narration": line, "lang": lang, "character_ids": on, "importance": 2,
                       "ocr_text": text, "budget": budget, "length": size, "unit": L["unit"],
                       "needs_review": bool(flags), "flags": flags, "source": f"ai_{a.model}_draft"})
        cv2.imwrite(str(out / f"gap{a.gap}_{n + 1}.jpg"), img)
        prev = line
        print(f"{s['t']:6.1f}s [{size:2d}/{budget:2d}] {'⚠ ' if flags else ''}{line}")
    cap.release()

    name = f"gap{a.gap}_{lang}"
    doc = {"gap": gap, "lang": lang, "model": a.model, "seconds_per_frame": round(total_s / max(1, len(events)), 1),
           "events": events}
    (out / f"{name}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    md = [f"# Draft narration ({lang}): gap {a.gap} ({gap['start']:.1f}–{gap['end']:.1f}s)", "",
          f"Model: {a.model} · {doc['seconds_per_frame']} s/frame · placeholder character names · unreviewed draft", "",
          f"| Time | Length ({L['unit']}) | Line | Review |", "|---|---|---|---|"]
    md += [f"| {e['t']:.1f}s | {e['length']}/{e['budget']} | {e['narration']} | {'; '.join(e['flags']) or 'ok'} |" for e in events]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"total {sum(e['length'] for e in events)} {L['unit']}, {doc['seconds_per_frame']} s per frame")


if __name__ == "__main__":
    main()
