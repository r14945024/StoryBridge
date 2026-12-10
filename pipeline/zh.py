"""Traditional Chinese (Taiwan) audio description: the finished, checked English lines, translated.

Only lines that passed every check are translated, so the Chinese says nothing the English did not. Names stay
as the film's dialogue says them (the viewer hears "Anna" in the soundtrack). The result is forced into
Taiwan's characters and words with OpenCC (s2twp) when it is installed. A translation that is empty, has no
Chinese in it or is far longer than its English is refused: the English line then waits (or is skipped),
never spoken half-checked.
"""
import json, re

import backends

ZH_CPS = 4.2            # Chinese speech units per second at rate 1.1, until the page has measured its own voice
VOICE_START = 0.5
JUST_NOW = ""                   # a late line is said as it is: no "剛才，" before it (the listener asked)
CJK = re.compile(r"[㐀-鿿]")


def is_zh(text):
    """Mostly Chinese: more Chinese characters than twice its English words (a name in an English line is not)."""
    return len(CJK.findall(text or "")) > 2 * len(re.findall(r"[A-Za-z]{2,}", text or ""))

PROMPT = """你是台灣的專業口述影像撰稿員。下面是自動產生、已經對照過畫面的英文畫面描述，請把每一句改寫成給視障者聽的
台灣繁體中文口述：像真人口述員那樣自然、具體、好懂。
影片背景（影片在 YouTube 上的說明）：{about}
已知的人名：{names}

可以做的：
- 原句有名字就用那個名字；對白裡清楚叫到的稱呼（阿嬤、媽媽、林醫師）可以用。
  原句沒有名字（只說 she、he、a woman、an old man）就不要加名字，即使前面的畫面或對白提到某個名字：
  名字已經因為認不準被拿掉了，補回去常常補錯人。
  不要從衣著推斷職業或身分（穿白袍只說「穿白袍的人」，不說「醫師」）。
  不確定是誰，就只說「他」加上動作（「他閉著眼睛」），不要猜名字。
- 換成自然的中文動詞和說法：walk down a hallway 是「沿著走廊走」（不是「走下」）；others watch 是「其他人在旁看著」；
  white coat / lab coat 是「白袍」，scrubs 是「手術服」。
- 刪掉多餘、對視障者沒有幫助的字，句子愈短愈好。
- 把這句和它之前的畫面、畫面文字、對白連起來，讓聽的人跟得上情節，而不是一句句零散的畫面：
  同一輛車、同一群人要說清楚是哪一個（人名只用原句有的）（前面三人跑向廂型車，這句是廂型車開走，就說「廂型車載著他們駛離」）；
  畫面文字、對白或影片背景清楚表明的原因或目的可以點出來（牆上剛寫著「欠債還錢」，一家人匆忙上車離開，
  可以說「一家人匆忙上車，逃離討債」）。原句說的事情本身不能改，只是說出它在情節裡的意思。
  連起來的方法是說出這句在情節裡的意思（是誰、為了什麼），不是把前面的句子或畫面文字再講一次：
  「廂型車停在轎車旁，剛才牆上還寫著欠債還錢」這種重複前文的說法不要；寫「一家人的廂型車準備離開」這樣。

不可以做的：
- 不加原句沒有、對白也沒說的動作、物品、地點、情緒或劇情；影片背景只用來認人，不要把後面的劇情說出來。
- 不改變誰對誰做了什麼；不說上樓下樓這類方向（原句沒有方向就不要加）。
- 只用這句和它之前的內容推論，不要說出之後才會發生或揭曉的劇情；推論不確定就照原句說。
- 長度和原句差不多：要在同樣的空檔裡唸完。

格式：
- 以 "On screen:" 開頭的句子是畫面上的文字：「畫面文字：」加上那段文字（中文原文一字不改，外文翻成中文意思）。
- 以 "Written in/on …:" 開頭的句子說字寫在哪裡、什麼顏色：說成「牆上有紅字寫著：欠債還錢」這樣，冒號後的中文原文一字不改。
- 現在式、口語、適合朗讀；台灣的繁體字與用語，不要簡體字。
- 人稱代名詞一律用「他」「他們」，不用「她」「她們」。
- 不要說「畫面中」「畫面上」「鏡頭」「我們看到」「走出畫面」「進入畫面」「拉遠」「拉近」：直接說發生的事（離開了哪裡、誰來了）；
  原句只是有人走出或走進畫面、鏡頭移動，就照原句的動作說，不要加畫面用語。
只回答 JSON，格式：{{"1": "口述", "2": "口述"}}

{items}"""

_cc = None


# what a Taiwanese listener calls it: "lab coat" came out as 實驗袍 for the doctors in a test film (a hospital)
TW_TERMS = [(re.compile(r"實驗(?:室)?(?:袍|外套|服|衣)"), "白袍"),
            (re.compile(r"磨砂膏|擦洗服"), "手術服"),          # "scrubs" read as the soap, or word by word
            # "walks down a hallway" is along it, not downwards: 「走下走廊」 sounds like stairs (2:20)
            (re.compile(r"(?:走下|走向下)(走廊|街道?|馬路|道路|路|通道|過道|人行道)"), r"沿著\1走"),
            (re.compile(r"(?:走|爬)(?:上|下)樓梯"), "在樓梯上走"), (re.compile(r"跑(?:上|下)樓梯"), "在樓梯上跑"),   # never a direction on stairs (no_direction)
            (re.compile(r"(?<![在旁])圍觀"), "在旁看著")]             # "others watch": not a crowd gawking (1:54)


def to_tw(s):
    """Simplified characters and mainland words -> Taiwan's (OpenCC s2twp), if OpenCC is installed; then the
    words a Taiwanese listener uses (TW_TERMS)."""
    global _cc
    if _cc is None:
        try:
            import opencc
            _cc = opencc.OpenCC("s2twp")
        except Exception:
            _cc = False
    s = _cc.convert(s) if _cc else s
    for rx, w in TW_TERMS:
        s = rx.sub(w, s)
    s = s.replace("她們", "他們").replace("她", "他")       # the team: one pronoun for everyone in Chinese
    return no_recall(FRAME_TALK.sub("", s))


# what was said or seen before, told again ("剛才牆上還寫著「欠債還錢」", "剛才聽到護理師說下一床是 03C 的病人"): the
# editor was asked not to, and did. The clause goes; "剛才那輛車" becomes "那輛車"
RECALL = re.compile(r"[，,；;]?\s*(?:剛才|方才|先前|之前|稍早)[^，,。；;]*?(?:聽到|聽見|看到|看見|寫著|寫的|提到|說)[^，,。；;]*")
RECALL_THAT = re.compile(r"(?:剛才|方才|先前)(?=(?:那|這)[輛個位名])")


def no_recall(s):
    if s.startswith("剛才，"):                       # JUST_NOW, put before a line said late: not a recall
        return "剛才，" + no_recall(s[3:])
    out = RECALL_THAT.sub("", RECALL.sub("", s)).strip("，,；; ")
    if not CJK.search(out):
        return s
    return out if out.endswith(("。", "！", "？", "」")) else out.rstrip("，,") + "。"


# "In the picture, ..." said before what happens (0:42 「畫面中，一輛白色廂型車…」): the listener knows it is the picture
FRAME_TALK = re.compile(r"^(?:在)?(?:畫面|鏡頭|螢幕)(?:中|上|裡|內|前方)?[，,、：:]?\s*(?!文字)|^我們(?:可以)?看到[，,]?\s*")


def units(s):
    """Speaking length: one per Chinese character, two per English word or number, half per pause mark."""
    return len(CJK.findall(s)) + 2 * len(re.findall(r"[A-Za-z0-9]+", s)) + 0.5 * len(re.findall(r"[，、。：；！？,.:;!?]", s))


def dur(s, cps=None):
    return round(units(s) / (cps or ZH_CPS) * 1.1 + VOICE_START, 2)


# camera and frame words the translation added (走出畫面, 朝鏡頭方向, 切換到): plain words where there are
# some, otherwise the translation is refused (the line is then not said in Chinese)
CAMERA_FIX = [(re.compile(r"[，,]\s*(?:走出|離開)畫面"), ""), (re.compile(r"(?:走出|離開)畫面"), "離開"), (re.compile(r"(?:走進|走入|進入)畫面"), "走進來"),
              (re.compile(r"朝(?:著)?鏡頭(?:方向)?"), "朝前方"), (re.compile(r"畫面(?:中|上|裡)的?"), "")]
CAMERA_ZH = re.compile(r"畫面(?!文字)|鏡頭|切換到|切到|轉到|拉遠|拉近|從側(?:面|看)")


def camera_free(zh):
    for rx, to in CAMERA_FIX:
        zh = rx.sub(to, zh or "")
    return zh


def ok(en, zh):
    """A translation, not the English sent back: "阿明 speaks to an older man." (a Chinese name in it) is not one.
    Names, brands and screen text in English are capitalised; the words of an English sentence are not."""
    left = [w for w in re.findall(r"\b[a-z]{2,}\b", zh or "") if w in en.lower().split() or len(w) > 3]
    # nor more than the English: a guess ("似乎在回想往事") or a quote of the dialogue
    # (「你好，我是太平洋電力公司的」, 1:09) the editor took from the dialogue it was given
    guess = re.search(r"似乎|好像|彷彿|仿佛|看似|顯然|想必", zh or "") and not re.search(
        r"\b(?:seems?|appears?|as if|as though|apparently|like)\b", en, re.I)
    quote = re.search(r"[「“\"]", zh or "") and not re.search(r"[\"“:：]", en)
    # cut off ("三人坐在一起，左邊那人...", 25:21) or about the camera, not the film
    cut = re.search(r"\.\.\.|…|。。", zh or "") and not re.search(r"\.\.\.|…", en)
    # a sentence that stops mid-way ("紅色的中文字靜止在。", 1:59 of v89) or tells of writing without reading it
    dangling = ":" not in en and re.search(r"[在的向把被和與從給往將]。?$", (zh or "").strip())
    unread = re.search(r"\b(?:characters|text|writing)\b", en, re.I) and ":" not in en and \
        not en.startswith(("On screen", "Written"))
    return (bool(zh) and len(CJK.findall(zh)) >= 2 and "\n" not in zh and len(zh) <= 4 * len(en.split()) + 14
            and len(left) < 2 and not guess and not quote and not cut and not dangling and not unread
            and not re.search(r"沒有(?:任何)?(?:動作|動靜)|前景", zh or "")   # nothing happens; a camera word (v90 1:34, 13:46)
            and (not CAMERA_ZH.search(zh) or en.startswith(("On screen", "Written"))))


def no_new_names(en, zh, names=()):
    """The Chinese may not name anyone the English does not: the editor, told to say who each person is, put names
    back that the name guard had taken out for want of evidence, and guessed wrong. Such a name becomes 他
    ("輪椅上的小美" → "輪椅上的人")."""
    for n in names:
        if n and zh and n in zh and n not in en:
            zh = re.sub(rf"([喊叫])(著)?{re.escape(n)}", r"\1\2名字", zh)     # "喊著小美" (the English: "calls out")
            zh = zh.replace("的" + n, "的人").replace(n, "他").replace("他和他", "兩人")
    return zh


def translate(model, texts, names=(), about="", heard=None, before=None):
    """English lines -> Chinese lines (None where the translation was refused). One model call per 10 lines."""
    out = []
    for i in range(0, len(texts), 10):
        part = texts[i:i + 10]
        near = (heard or [""] * len(texts))[i:i + 10]    # the dialogue around each line, if known
        prior = (before or [""] * len(texts))[i:i + 10]  # what was described and written on screen just before it
        items = "\n".join(f"{k + 1}. {t}" + "".join(f"（{lab}：{x}）" for lab, x in (("之前的畫面", b), ("附近的對白", h)) if x)
                          for k, (t, h, b) in enumerate(zip(part, near, prior)))
        try:
            r = backends.vlm(model, PROMPT.format(names=", ".join(names) or "（無）", items=items,
                                                  about=(about or "（無）")[:600]), [],
                             max_tokens=90 * len(part), timeout=120)
            m = re.search(r"\{.*\}", r, re.S)
            doc = json.loads(m.group(0)) if m else {}
        except Exception:
            doc = {}
        for k, en in enumerate(part):
            zh = no_new_names(en, camera_free(to_tw(str(doc.get(str(k + 1)) or "").strip().strip('"「」'))), names)
            out.append(zh if ok(en, zh) else None)
    return out


ANSWER_PROMPT = """把下面這段回答翻譯成台灣繁體中文，給視障觀眾聽。名字（{names}）照原樣寫；時間照原樣寫（8:32）；不要加任何
原文沒有的內容，也不要提到「畫格」或「描述」。只回答翻譯。
{text}"""


def answer(model, text, names=()):
    """An answer to a viewer's question, in Chinese. Not through translate(): its checks are for the AD's lines and
    refused an answer's words, which then reached the viewer in English."""
    if not text or is_zh(text):
        return text
    try:
        z = backends.vlm(model, ANSWER_PROMPT.format(names=", ".join(names) or "無", text=text), [], max_tokens=160)
        z = to_tw(z.strip().strip('"「」'))
    except Exception:
        z = ""
    return z if is_zh(z) else (translate(model, [text], names)[0] or text)


def one(model, text, names=()):
    """A single answer or narration, translated (falls back to the English). Chinese already only when it is
    mostly Chinese: an English answer with a name in it ("Based on the panels, 阿明 is the person…") was taken for
    Chinese and reached the viewer in English."""
    if not text or is_zh(text):
        return text
    return translate(model, [text], names)[0] or text
