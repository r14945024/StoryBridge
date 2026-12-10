"""Stage II step 17: standard audio description, grounded or dropped: places, people, and what they do.

Usage:
    python pipeline/ad_events.py WORK_DIR clone/orig_base_placement.json [--lang zh-TW|en] [--model ...] [--no-voice]
    python pipeline/ad_events.py WORK_DIR none --lang en --no-voice      # no placement: dialogue from VAD only

Rule: rather say nothing than something wrong. Every line is grounded or dropped.
1. Place: when a shot's colours match none of the recent shots, the vision model picks the place from a
   fixed list on two frames of the shot; it is narrated only if both agree and the place changed. Objects
   in the line come from YOLO (seen in >= 2 frames), never from the language model.
2. Actions: for each person named by appearance.py (face, or distinctive clothes), on screen large, the
   model is shown a crop of that person (not the whole frame, so it cannot mix people up) and asked what
   their hands are doing, on two frames 1 s apart. Kept only if both answers agree, and if the answer names
   an object YOLO knows, YOLO must see that object on that person. The name is inserted by code.
3. Placement: description only where nobody speaks (audio-description practice: support, never compete
   with the dialogue). Silences are walked in order; a long one holds several lines in time order, each
   starting no earlier than what it describes and at most STALE s after it. No speaker tags ("X說").
4. Voice: every candidate is voiced (edge-tts) and must end before the next speech, +20 % rate allowed.
   --no-voice estimates the length instead (evaluation runs, no network).
Unnamed characters are spoken as placeholders (人物A / Person A) in bank order.
Writes WORK_DIR/clone/ad_events.json (+ .md for review) and ad_std_lines.json for orig_base.py.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import describe_gap as dg                            # noqa: E402

PLACE_SIM = 0.55        # global colour similarity under which a shot may be a new place
FOCAL = 0.45            # person box height / frame height to be worth an action question
AD_GAP = 2.0            # seconds of film sound between two descriptions (human describers: median 5.6, p25 2.1)
STALE = 3.0             # a line may start at most this long after the moment it describes
CAPTION_SILENCE = 2.0   # a shot gets a scene caption only if a silence this long overlaps it
MARGIN = 0.2            # seconds kept clear around speech
MIN_SILENCE = 2.0       # shortest silence worth a description (shorter ones feel rushed)
COCO = ["couch", "chair", "dining table", "bed", "tv", "refrigerator", "oven", "sink", "potted plant", "car",
        "truck", "motorcycle", "bicycle", "clock", "vase", "bench", "dog", "cat", "horse", "boat", "laptop"]

LANGS = {
    "zh-TW": {
        "narrator": "zh-TW-YunJheNeural", "unit": "zh-TW",
        "rate": 5.5,            # chars/s the narrator can reach (+20 %): a pre-filter, the voice has the final say
        "est": 4.5,             # chars/s for --no-voice
        "person": "人物{}",
        "places": ["室外", "屋子門口", "客廳", "廚房", "臥室", "走廊", "車內", "其他"],
        "place_prompt": "這個畫面的地點屬於哪一種？只能從下列選項選一個回答，不要解釋：{}",
        "place_first": lambda p, objs: {"室外": "屋外"}.get(p, p) + ("，有" + "和".join(objs) if objs else "") + "。",
        "place_change": lambda p: "場景來到" + {"室外": "屋外"}.get(p, p) + "。",
        "coco": {"couch": "沙發", "chair": "椅子", "dining table": "餐桌", "bed": "床", "tv": "電視", "refrigerator": "冰箱",
                 "oven": "烤箱", "sink": "水槽", "potted plant": "盆栽", "car": "汽車", "truck": "小貨車",
                 "motorcycle": "機車", "bicycle": "腳踏車", "clock": "時鐘", "vase": "花瓶", "bench": "長椅", "dog": "狗",
                 "cat": "貓", "horse": "馬", "boat": "船", "laptop": "筆電"},
        "held": {"書": "book", "杯": "cup", "瓶": "bottle", "手機": "cell phone", "刀": "knife", "碗": "bowl",
                 "電腦": "laptop", "剪刀": "scissors", "雨傘": "umbrella", "背包": "backpack", "遙控": "remote"},
        # the last two: a bare "扶著" / "握著…" without what is held is not a description
        "no_action": r"無|不確定|看不|不清楚|說話|講話|交談|聊天|手勢|比劃|站著|坐著|看著|表情|東西|物品|物體|"
                     r"放在腿上|口袋|垂在|^.{1,2}著$|^(握|抓|拿|扶|舉)著?$",
        "action_prompt": """圖中是一個人。他的雙手正在做什麼？只用一個不超過8個字的動詞片語回答，
例如：拿著一本書、搬著紙箱、戴上安全帽、打開車門。不要描述表情、衣服或說話。
如果雙手沒有明顯的動作，或看不清楚，就只回答：無""",
        "action_len": (2, 10), "len": len,
        "action": lambda who, ph: who + ph + "。",
        "people": lambda names: "畫面上是" + ("、".join(names[:-1]) + "和" + names[-1] if len(names) > 1 else names[0]) + "。",
        "people_short": lambda names: ("、".join(names[:-1]) + "和" + names[-1] if len(names) > 1 else names[0]) + "。",
        "caption_prompt": """你是口述影像員。用一句不超過20個字的台灣繁體中文，以現在式描述這個電影畫面：人物在做什麼，手上用的東西要說出來（聽診器、手機、筆、刀）；沒有人時，說最重要的東西。不要描述地點、房間、環境、光線或天氣。
人物用「一名男子」「一名女子」「幾個人」稱呼；不要猜名字、年齡、情緒或劇情；不要用鏡頭術語；不要提到畫面上的文字。只回答那一句。""",
        "caption_max": 20, "first_clause": lambda t: t.split("，")[0].rstrip("。") + "。",
        "generic_person": r"一名男子|一名女子|一個人|一名男性|一名女性",
        "person_words": r"男|女|人|孩",
        "object_words": {"汽車": ("car",), "轎車": ("car",), "小貨車": ("truck",), "卡車": ("truck",), "狗": ("dog",),
                         "貓": ("cat",), "馬": ("horse",), "椅": ("chair",), "沙發": ("couch",), "桌": ("dining table",),
                         "床": ("bed",), "電視": ("tv",), "瓶": ("bottle",), "杯": ("cup", "wine glass"), "書": ("book",),
                         "筆電": ("laptop",), "手機": ("cell phone",), "機車": ("motorcycle",), "腳踏車": ("bicycle",),
                         "船": ("boat",), "長椅": ("bench",), "雨傘": ("umbrella",), "時鐘": ("clock",), "花瓶": ("vase",)},
        "screen_text": r"字幕|文字|標題|字樣",
        "vague": r"東西|物品|物體|某人|某物",
        "verify_prompt": """句子：「{text}」
看這張圖：這句話的每一部分，都清楚符合圖中看到的內容嗎？只回答「是」或「否」。""",
        "verify_yes": r"^\W*(是|yes)",
    },
    "en": {
        "narrator": "en-US-AndrewNeural", "unit": "en",
        "rate": 3.2,            # words/s (+20 % rate)
        "est": 2.7,             # words/s for --no-voice (~160 wpm, brisk describer pace)
        "person": "Person {}",
        "places": ["outdoors", "doorway", "living room", "kitchen", "bedroom", "hallway", "inside a car", "office",
                   "classroom", "street", "other"],
        "place_prompt": "Where is this scene? Answer with exactly one option from this list and nothing else: {}",
        "place_first": lambda p, objs: en_place(p).capitalize() + (", with " + " and ".join(objs) if objs else "") + ".",
        "place_change": lambda p: "Now " + en_place(p) + ".",
        "coco": {"couch": "a couch", "chair": "chairs", "dining table": "a table", "bed": "a bed", "tv": "a TV",
                 "refrigerator": "a fridge", "oven": "an oven", "sink": "a sink", "potted plant": "plants",
                 "car": "a car", "truck": "a truck", "motorcycle": "a motorcycle", "bicycle": "a bicycle",
                 "clock": "a clock", "vase": "a vase", "bench": "a bench", "dog": "a dog", "cat": "a cat",
                 "horse": "a horse", "boat": "a boat", "laptop": "a laptop"},
        "held": {r"\bbooks?\b": "book", r"\b(cup|mug)s?\b": "cup", r"\bbottles?\b": "bottle", r"\bphone\b": "cell phone",
                 r"\bknife\b": "knife", r"\bbowl\b": "bowl", r"\blaptop\b": "laptop", r"\bscissors\b": "scissors",
                 r"\bumbrella\b": "umbrella", r"\bbackpack\b": "backpack", r"\bremote\b": "remote",
                 r"\b(wine ?)?glass\b": ("wine glass", "cup")},           # singular: "glasses" are spectacles
        "no_action": r"^none|not sure|unclear|can'?t|cannot|talking|speaking|gestur|^(is )?(standing|sitting|looking)\b|"
                     r"expression|something|\bobjects?\b|\bthings?\b|\bitems?\b|\bstuff\b|"         # vague: say nothing
                     r"\brest(s|ing)?\b|\blap\b|pockets?|\bat (his|her|their) sides?\b|"                  # a pose, not an action
                     r"^(holding|holds|grabbing|grabs|touching|touches)\.?$",
        "action_prompt": """This image shows one person. What are their hands doing? Answer with one short verb phrase
of at most 6 words, for example: holds a book, carries a box, puts on a helmet, opens a car door.
Do not describe the face, the clothes or speech. If the hands do nothing clear, answer only: none""",
        "action_len": (2, 8), "len": lambda s: len(s.split()),
        "action": lambda who, ph: f"{who} {'is ' if ph.split()[0].endswith('ing') else ''}{ph}.",
        "people": lambda names: "On screen: " + (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]) + ".",
        "people_short": None,   # a bare "Person F." says too little in English
        "caption_prompt": """Describe this film frame for a blind viewer in one short sentence of at most 12 words, present
tense: who is there and what they are doing, naming what they use only when it is plain what it is (a phone, a pen, a knife); a small object you are not sure of is said by its look ("a small white bag", "a black box"), and a device by what is done with it ("presses a button on a speaker"); a thing worn on the head by a mouth is a headset microphone, not a stethoscope; with
nobody there, the most important thing. Do not describe the
place, room, setting, light or weather. Call people "a man", "a woman" or "people"; never guess names, ages,
feelings or story. No camera words. Do not read or mention any text on screen. Answer with the sentence only.""",
        "caption_max": 14, "first_clause": lambda t: re.split(r",| while | as | and then ", t)[0].rstrip(".") + ".",
        "generic_person": r"\b(a|the) (man|woman|person)\b",
        "person_words": r"\b(man|men|woman|women|person|people|boy|girl|child|children|someone|figure|he|she|they|couple|crowd)\b",
        "object_words": {r"\bcars?\b": ("car",), r"\b(truck|pickup)s?\b": ("truck",), r"\bdogs?\b": ("dog",),
                         r"\bcats?\b": ("cat",), r"\bhorses?\b": ("horse",), r"\bchairs?\b": ("chair",),
                         r"\b(couch|sofa)s?\b": ("couch",), r"\btables?\b": ("dining table",), r"\bbeds?\b": ("bed",),
                         r"\b(tv|television)\b": ("tv",), r"\bbottles?\b": ("bottle",), r"\b(cups?|mugs?|wine ?glass(es)?|glass(es)? of)\b": ("cup", "wine glass"),   # not "glasses" (spectacles)
                         r"\bbooks?\b": ("book",), r"\blaptops?\b": ("laptop",), r"\bphones?\b": ("cell phone",),
                         r"\b(motorcycle|motorbike)s?\b": ("motorcycle",), r"\b(bicycle|bike)s?\b": ("bicycle",),
                         r"\bboats?\b": ("boat",), r"\bbench(es)?\b": ("bench",), r"\bumbrellas?\b": ("umbrella",),
                         r"\bclocks?\b": ("clock",), r"\bvases?\b": ("vase",)},
        "screen_text": r"\b(text|title|caption|subtitle|credits?|words?|letters?|logo)\b",
        "vague": r"\b(something|someone|object|objects|thing|things|item|items|stuff)\b",
        "verify_prompt": """Sentence: "{text}"
Look at the image. Is every part of this sentence clearly true of what the image shows? Answer only yes or no.""",
        "verify_yes": r"^\W*yes",
    },
}


EN_GENERIC = set("""a an the and or with of to on in at up down onto into from his her their its is are
hold holds holding carry carries carrying pick picks picking put puts putting take takes taking lift lifts lifting
raise raises raising grab grabs grabbing touch touches touching use uses using large small big little white black
brown red blue green there this that it while near next front behind background foreground scene shows showing
seen appears visible beside outdoor outdoors indoor indoors area each other""".split())


def answers_agree(x, y, lang):
    """Two answers for frames 1 s apart describe the same thing: in English the nouns must overlap (holds a glass /
    holds a phone is a disagreement, though the sentences share 'holds a'); in Chinese the characters must."""
    if lang != "en":
        return dg.similar(x, y, "zh-TW") >= 0.5
    wx, wy = ({w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z]+", s) if w not in EN_GENERIC} for s in (x, y))
    return bool(wx and wy) and len(wx & wy) / min(len(wx), len(wy)) >= 0.5


def caption_check(x, y, frames, L, lang):
    """A scene caption is spoken only if both frames' captions agree and nothing in it contradicts the detectors:
    people mentioned need a detected person, objects YOLO knows need YOLO to see them in the shot."""
    x, y = x.strip(), y.strip()
    if lang == "en":
        x = x[:1].upper() + x[1:]
        x = x if x.endswith(".") else x + "."
    else:
        x = x.rstrip("。") + "。"
    if not x or re.search(r"^none|^無", x, re.I):
        return None, "no caption"
    if L["len"](x) > L["caption_max"]:
        return None, "too long"
    if re.search(L["screen_text"], x, re.I):
        return None, "mentions on-screen text"
    if re.search(L["vague"], x, re.I):
        return None, "vague"
    if lang == "en":
        wx, wy = ({w[:-1] if len(w) > 3 and w.endswith("s") else w
                   for w in re.findall(r"[a-z]+", s.lower()) if w not in EN_GENERIC and len(w) > 2} for s in (x, y))
        if not (wx and wy) or len(wx & wy) / min(len(wx), len(wy)) < 0.4:
            return None, "the two frames disagree"
        # speak the caption that adds less the other frame did not confirm; more than 2 such words: say nothing
        if len(wy - wx) < len(wx - wy) and not re.search(L["vague"], y, re.I):
            x, wx, wy = y[:1].upper() + y[1:].rstrip(".") + ".", wy, wx
        if len(wx - wy) > 2:
            return None, "unconfirmed details: " + ", ".join(sorted(wx - wy))
    elif dg.similar(x, y, "zh-TW") < 0.4:
        return None, "the two frames disagree"
    if re.search(L["person_words"], x, re.I) and not any(f["people"] for f in frames):
        return None, "mentions a person, none detected"
    seen = {o["label"] for f in frames for o in f["objects"] if o["conf"] >= 0.3}
    for word, labels in L["object_words"].items():
        if re.search(word, x, re.I) and not seen & set(labels):
            return None, f"YOLO sees no {labels[0]}"
    return x, ""


def compact(label):
    """'the man in the black leather jacket' -> 'the leather-jacket man'; 'the woman with the curly hair' ->
    'the curly-haired woman'. Labels in another shape are returned unchanged."""
    m = re.match(r"the (man|woman|boy|girl) (?:in|with|wearing) (?:the |a |an )?([a-z -]+)$", label)
    if not m:
        return label
    who, item = m.group(1), m.group(2).split()
    if len(item) < 2 or any(w in ("and", "with", "or", "of", "on", "in") for w in item):
        return label                                  # "curly hair and glasses": no short form says it right
    core = f"{item[-2]}-haired" if item[-1] == "hair" and len(item) >= 2 else "-".join(item[-2:])
    return f"the {core} {who}"


def en_place(p):
    """'kitchen' -> 'in a kitchen', 'office' -> 'in an office'."""
    fixed = {"outdoors": "outdoors", "inside a car": "inside a car", "doorway": "at a doorway", "street": "on a street"}
    return fixed.get(p) or ("in an " if p[0] in "aeiou" else "in a ") + p


def read(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    return img if ok else None


def jpg(img, side=448):
    s = side / max(img.shape[:2])
    return cv2.imencode(".jpg", cv2.resize(img, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def crop(img, box, pad=0.15):
    h, w = img.shape[:2]
    x, y, bw, bh = box
    x0, y0 = int(max(0, x - pad * bw)), int(max(0, y - pad * bh))
    x1, y1 = int(min(w, x + (1 + pad) * bw)), int(min(h, y + (1 + pad) * bh))
    return img[y0:y1, x0:x1] if (x1 - x0) > 40 and (y1 - y0) > 40 else None


def ghist(img):
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return (h / h.sum()).astype(np.float32)


def overlaps(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("placement", help="placement json from orig_base.py, or 'none'")
    ap.add_argument("--lang", choices=list(LANGS), default="zh-TW")
    ap.add_argument("--model", default="qwen3-vl:2b-instruct")
    ap.add_argument("--no-voice", action="store_true", help="estimate narration length instead of synthesizing it")
    a = ap.parse_args()
    L = LANGS[a.lang]
    work = Path(a.work); (work / "clone").mkdir(exist_ok=True)
    if a.lang == "zh-TW":
        from opencc import OpenCC
        cc = OpenCC("s2twp").convert
    else:
        cc = lambda s: s
    ask = lambda prompt, img: cc(dg.ask(a.model, prompt, jpg(img))).strip().strip("。.「」\"'").strip()
    tl = json.loads((work / "timeline.json").read_text())
    if a.placement != "none":
        doc = json.loads((work / a.placement).read_text())
        S, E = doc["window"]
        lines = sorted(doc["lines"], key=lambda p: p["start"])
    else:                                            # no placement: speech = VAD only (timeline.json, used below).
        S, E = 0.0, float(tl["duration"])           # Whisper segments are not used: they span pauses and can
        lines = []                                   # hallucinate words over music, which would erase silences
    busy = [(p["start"] - 0.15, p["start"] + p["dur"] + 0.15) for p in lines]
    ad_end = max((p["start"] + p["dur"] for p in lines if p["kind"] == "audio_description"), default=S)
    shots = [s for s in tl["shots"] if s["end"] > ad_end + 1 and s["start"] < E] or [{"start": S, "end": E}]
    frames = json.loads((work / "characters/scene_1fps.json").read_text())["frames"]
    bank = {c["id"]: c for c in json.loads((work / "characters/characters.json").read_text())["characters"]}
    bank_order = list(bank)

    manual_f = work / "characters/names_manual.tsv"   # a person's typed names win over everything
    manual = {}
    if manual_f.exists():
        for line in manual_f.read_text().splitlines():
            if line.strip() and not line.startswith("#") and "\t" in line:
                cid_, nm = line.split("\t", 1)
                if nm.strip():
                    manual[cid_.strip()] = nm.strip()

    def name(cid, short=False):
        """manual name > name learned from dialogue > look label ("the man in the brown jacket") > Person X."""
        c = bank[cid]
        n = manual.get(cid) or (c.get("name") if c.get("name") and not re.fullmatch(r"[A-Z]", c["name"]) else "")
        if n:
            return n
        if c.get("label"):
            return compact_names.get(cid, c["label"]) if short else c["label"]
        return L["person"].format(c.get("name") or chr(ord("A") + bank_order.index(cid) % 26))

    # describers introduce a person in full once, then refer to them briefly: "the leather-jacket man"
    compact_names = {c["id"]: compact(c["label"]) for c in bank.values() if c.get("label") and a.lang == "en"}
    if len(set(compact_names.values())) < len(compact_names):           # two alike: keep the full labels
        dup = {v for v in compact_names.values() if list(compact_names.values()).count(v) > 1}
        compact_names = {k: v for k, v in compact_names.items() if v not in dup}

    cap = cv2.VideoCapture(str(work / "clip.mp4"))
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cache_f = work / "clone" / f"ad_events_cache{'' if a.lang == 'zh-TW' else '_' + a.lang}.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}

    def cached(key, fn):
        if key not in cache:
            cache[key] = fn(); cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
        return cache[key]

    speech = [(x0 - MARGIN, x1 + MARGIN) for x0, x1 in tl["speech"]]
    taken = sorted(busy + speech)

    def silences():
        out_, t = [], S
        for b0, b1 in sorted(taken):
            if b0 > t:
                out_.append((t, b0))
            t = max(t, b1)
        return out_ + ([(t, E)] if t < E else [])
    long_silences = [w for w in silences() if w[1] - w[0] >= CAPTION_SILENCE]

    events, recent, review = [], [], []
    place_prompt = L["place_prompt"].format("、".join(L["places"]) if a.lang == "zh-TW" else ", ".join(L["places"]))
    for k, sh in enumerate(shots):
        s0, s1 = max(sh["start"], ad_end), sh["end"]
        if s1 - s0 < 1.0:
            continue
        fr = [f for f in frames if s0 <= f["t"] < s1]
        img = read(cap, (s0 + s1) / 2)
        if img is None:
            continue
        # 1. place
        g = ghist(img)
        sim = max((1 - cv2.compareHist(g, r, cv2.HISTCMP_BHATTACHARYYA) for r in recent), default=0.0)
        recent = (recent + [g])[-10:]
        if sim < PLACE_SIM and s1 - s0 >= 2.0:
            t_a, t_b = s0 + 0.3 * (s1 - s0), s0 + 0.7 * (s1 - s0)
            pa = cached(f"place@{t_a:.2f}", lambda: ask(place_prompt, read(cap, t_a)))
            pb = cached(f"place@{t_b:.2f}", lambda: ask(place_prompt, read(cap, t_b)))
            norm = lambda x: x.lower()
            place = next((p for p in sorted(L["places"], key=len, reverse=True) if p in norm(pa)), None)
            agree = place is not None and place in norm(pb) and place not in ("其他", "other")
            review.append(f"{s0:6.1f}s place? sim {sim:.2f} · {pa} / {pb} → " + (place if agree else "dropped (disagree)"))
            if agree:
                objs = {}
                for f in fr:
                    for o in f["objects"]:
                        if o["label"] in L["coco"] and o["conf"] >= 0.5:
                            objs[o["label"]] = objs.get(o["label"], 0) + 1
                seen = [L["coco"][o] for o, n in sorted(objs.items(), key=lambda x: -x[1]) if n >= 2][:2]
                events.append({"what": "place", "shot": k, "t": s0, "s1": s1, "place": place, "objects": seen,
                               "text": L["place_change"](place), "check": f"VLM {pa}/{pb}; objects YOLO {objs}"})
        # 1b. scene caption, only for shots a long silence overlaps: what a describer says over landscapes and action
        if s1 - s0 >= 1.5 and any(w0 < s1 and w1 > s0 for w0, w1 in long_silences):
            t_a, t_b = s0 + 0.35 * (s1 - s0), s0 + 0.75 * (s1 - s0)
            ca = cached(f"cap@{t_a:.2f}", lambda: ask(L["caption_prompt"], read(cap, t_a)))
            cb = cached(f"cap@{t_b:.2f}", lambda: ask(L["caption_prompt"], read(cap, t_b)))
            text, why = caption_check(ca, cb, fr, L, a.lang)
            if text:                                                   # a third frame must confirm it
                t_c = s0 + 0.55 * (s1 - s0)
                yes = cached(f"verify@{t_c:.2f}@{text}", lambda: ask(L["verify_prompt"].format(text=text), read(cap, t_c)))
                if not re.search(L["verify_yes"], yes, re.I):
                    text, why = None, f"third frame says: {yes}"
            named = set.intersection(*({p["id"] for p in f["people"] if p["id"]} for f in fr)) if fr else set()
            if text and len(named) == 1 and len(re.findall(L["person_words"], text, re.I)) == 1 \
                    and re.search(L["generic_person"], text, re.I):     # one person in the sentence and one known on screen
                text = re.sub(L["generic_person"], name(next(iter(named)), True), text, count=1, flags=re.I)
            review.append(f"{t_a:6.1f}s scene? VLM {ca} / {cb} → " + (text if text else f"dropped ({why})"))
            if text:
                events.append({"what": "scene", "shot": k, "t": t_a, "s1": s1, "text": text,
                               "short": L["first_clause"](text), "check": f"VLM {ca} / {cb}"})
        # 2. actions of named, large people
        people = {}
        for f in fr:
            for p in f["people"]:
                if p["id"] and p["box"][3] >= FOCAL * H:
                    people.setdefault(p["id"], []).append((f["t"], p["box"], p["by"]))
        for cid, obs in people.items():
            t1, box, by = obs[len(obs) // 2]
            t2 = t1 + 1.0 if t1 + 1.0 < s1 else max(s0, t1 - 1.0)
            if abs(t2 - t1) < 0.5:
                continue
            ia, ib = read(cap, t1), read(cap, t2)
            if ia is None or ib is None:
                continue
            ca, cb = crop(ia, box), crop(ib, box, pad=0.25)
            if ca is None or cb is None:
                continue
            aa = cached(f"act@{cid}@{t1:.2f}", lambda: ask(L["action_prompt"], ca))
            ab = cached(f"act@{cid}@{t2:.2f}", lambda: ask(L["action_prompt"], cb))
            if a.lang == "en":
                aa, ab = aa.lower().rstrip("."), ab.lower().rstrip(".")
            lo, hi = L["action_len"]
            ok = not re.search(L["no_action"], aa) and not re.search(L["no_action"], ab) and lo <= L["len"](aa) <= hi \
                and answers_agree(aa, ab, a.lang)
            why = f"VLM {aa} / {ab}"
            if ok:
                for word, coco in L["held"].items():                  # a known object must be seen on the person
                    labels = coco if isinstance(coco, tuple) else (coco,)
                    if re.search(word, aa) and not any(o["label"] in labels and overlaps(o["box"], p_box)
                                                       for f in fr for o in f["objects"] for (_, p_box, _) in obs):
                        ok, why = False, why + f" · YOLO sees no {coco}"
            review.append(f"{t1:6.1f}s {name(cid)} ({by}) action? {why} → " + ("ok" if ok else "dropped"))
            if ok:
                events.append({"what": "action", "shot": k, "t": t1, "s1": s1, "speaker": cid,
                               "text": L["action"](name(cid), aa), "short": L["action"](name(cid, True), aa),
                               "check": why + f" · id by {by}"})
    cap.release()

    # 3. standard description: only inside silences (dialogue lines and VAD speech), never pausing the film
    # 4. voice: synthesized and measured, or estimated with --no-voice
    vdir = work / "clone/ad_std"; vdir.mkdir(exist_ok=True)

    def voice(text, room):
        n = dg.units(text, L["unit"])
        if a.no_voice:
            d = n / L["est"] + 0.2 + 0.12 * len(re.findall(r"[，、,;]", text))     # commas are spoken as pauses
            return (None, d, "est") if d <= room else ((None, d * 0.83, "est+20%") if d * 0.83 <= room else None)
        import asyncio, edge_tts
        from dub_mix import SR, read_audio, trim_silence

        async def say(path, rate):
            for k in range(6):
                try:
                    await edge_tts.Communicate(text, L["narrator"], rate=rate).save(str(path)); return True
                except edge_tts.exceptions.NoAudioReceived:
                    await asyncio.sleep(2 * (k + 1))
            return False
        for rate in ("+0%", "+20%"):
            f = vdir / f"ad_{hashlib.md5((text + rate).encode()).hexdigest()[:10]}.mp3"
            if not f.exists() and not asyncio.run(say(f, rate)):
                return None
            d = len(trim_silence(read_audio(f))) / SR
            if d <= room:
                return f, d, rate
        return None

    def on_screen(t0, t1):
        """Named in EVERY sampled frame while the narration plays (never someone who just left)."""
        fs = [f for f in frames if t0 <= f["t"] <= t1] or [min(frames, key=lambda f: abs(f["t"] - t0 - 0.3))]
        return set.intersection(*({p["id"] for p in f["people"] if p["id"]} for f in fs))

    # walk the silences (the scarce resource). A long silence holds several lines, one after another; each line
    # starts no earlier than what it describes (a place once its shot is on screen) and at most STALE s after it,
    # so nothing is announced before it happens or long after it is gone.
    out, used, last_people, last_end, last_place, last_scene = [], set(), set(), -1e9, None, ""
    introduced = set()                                   # characters already named in full
    for w0, w1 in silences():
        if w1 - max(w0, ad_end) < MIN_SILENCE:
            continue
        cands = []
        for e in events:
            if id(e) not in used and w0 - STALE <= e["t"] <= w1:
                earliest = shots[e["shot"]]["start"] + 0.1 if e["what"] in ("place", "scene") else e["t"] - 0.5
                cands.append((earliest, e["what"] != "action", e["t"], e))
        for ts in [w0] + [x["start"] for x in shots if w0 < x["start"] < w1 - MIN_SILENCE]:
            cands.append((ts, 2, ts, {"what": "people"}))               # who is on screen, decided when spoken
        cursor = max(w0, ad_end, last_end + AD_GAP)
        for earliest, _, t_ev, e in sorted(cands, key=lambda c: (c[0], c[1])):
            start = max(cursor + 0.1, earliest)
            if start - t_ev > STALE or w1 - start < MIN_SILENCE:
                continue
            if e["what"] in ("place", "scene") and start > shots[e["shot"]]["end"] - 0.5:
                continue                                               # its shot is already gone
            if e["what"] == "people":
                people = on_screen(start, min(w1, start + 2.5))
                if not people or people == last_people:
                    continue
                order = sorted(people, key=bank_order.index)
                names = [name(c, c in introduced) for c in order]
                e = {"what": "people", "check": "faces/clothes on screen: " + ", ".join(names), "who": set(order)}
                texts = [L["people"](names), L["people"]([name(c, True) for c in order])] + \
                        ([L["people_short"](names)] if L.get("people_short") else [])
            elif e["what"] == "place":
                if e["place"] == last_place:
                    continue
                texts = [L["place_change"](e["place"])] if last_place else \
                    [L["place_first"](e["place"], e["objects"]), L["place_first"](e["place"], [])]
            elif e["what"] == "scene" and dg.similar(e["text"], last_scene, L["unit"]) > 0.6:
                continue                                               # says what was just said
            else:
                texts = [x for x in (e["text"], e.get("short")) if x]
                if e["what"] == "action" and e["speaker"] in introduced:
                    texts = texts[::-1]                                # already introduced: the brief form first
            for x in texts:
                if dg.units(x, L["unit"]) > int((w1 - start - 0.2) * L["rate"]):
                    continue
                v = voice(x, w1 - start - 0.1)
                if not v:
                    review.append(f"{start:6.1f}s {x} → too long when voiced for the {w1 - start:.1f}s left")
                    continue
                vf, vd, vrate = v
                used.add(id(e))
                if e["what"] in ("people", "action"):
                    last_people = people if e["what"] == "people" else last_people | {e["speaker"]}
                last_place = e["place"] if e["what"] == "place" else last_place
                introduced |= e.get("who", set()) | ({e["speaker"]} if e["what"] == "action" else set())
                last_scene = x if e["what"] == "scene" else last_scene
                x = x[:1].upper() + x[1:] if a.lang == "en" else x       # "the man in ..." opens a sentence
                out.append({"kind": "audio_description", "t": round(start, 2), "window_end": round(w1, 2), "text": x,
                            "zh": x, "lang": a.lang, "why": e["what"], "check": e["check"],
                            "file": f"ad_std/{vf.name}" if vf else None, "dur": round(vd, 2), "rate": vrate})
                cursor = last_end = start + vd
                cursor += AD_GAP
                break
    for e in events:
        if id(e) not in used:
            review.append(f"{e['t']:6.1f}s {e['text']} → not used (no silence within {STALE:.0f} s could hold it)")

    if not a.no_voice:                               # lines for orig_base.py: the opening's descriptions + these
        gap_f = work / "clone/all/ad_lines.json"
        gap_lines = json.loads(gap_f.read_text())["lines"] if gap_f.exists() else []
        rebase = lambda x: str(Path("..") / Path(x).relative_to("../..")) if x.startswith("../..") else x
        (work / "clone/ad_std_lines.json").write_text(json.dumps(
            {"rule": "standard description: silences only, film never paused",
             "lines": [{**g, "file": rebase(g["file"])} for g in gap_lines]
                      + [{"zh": e["text"], "orig_start": e["t"], "file": e["file"], "kind": "audio_description"}
                         for e in out]}, indent=1, ensure_ascii=False))
    (work / "clone/ad_events.json").write_text(json.dumps(
        {"rule": "grounded or dropped", "lang": a.lang, "model": a.model, "voice": "estimated" if a.no_voice else "edge-tts",
         "events": out}, indent=1, ensure_ascii=False))
    md = ["# AI description events (grounded or dropped)", "", "| Time | Kind | Line | Evidence |", "|---|---|---|---|"]
    md += [f"| {e['t']:.1f} | {e['why']} | {e['text']} | {e.get('check', '')} |" for e in out]
    md += ["", "## All checks", ""] + [f"- `{r}`" for r in review]
    (work / "clone/ad_events.md").write_text("\n".join(md) + "\n")
    print("\n".join(review))
    print("---")
    for e in out:
        print(f"{e['t']:6.1f}s {e['why']:8s} {e['text']}")
    print(f"descriptions {len(out)} of {len(events)} grounded events (the rest had no silence that could hold them)")


if __name__ == "__main__":
    main()
