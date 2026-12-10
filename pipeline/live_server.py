"""Stage II step 19: Live Mode (proposal p.6): describe a video while it plays, with no preparation.

Usage:
    python pipeline/live_server.py VIDEO [--lookahead 15] [--port 8800] [--lang en] [--model ...]
Then open the page through the platform's proxy, e.g. https://<jupyter>/user/<you>/proxy/8800/ (trailing slash).

Live Mode is for web players and streaming, where the player's buffer is already in hand: analysis runs
--lookahead seconds AHEAD of playback (0 = strictly live, nothing ahead). Nothing is prepared before Play.
Once per second of film, at the analysis cursor:
  * shots: colour histogram against the current shot's
  * people: faces (YuNet + SFace) matched to a growing cast memory; a face seen at 3 different seconds becomes a
    character; once a character has 3 clear crops, the vision model gives it a look label in the background
    ("the man in the brown jacket", 2 of 3 crops must agree, no two characters alike), spoken briefly afterwards
    ("the brown-jacket man")
  * speech: VAD over the audio up to the cursor, so the silences ahead of playback are KNOWN
  * a shot lasting 0.8 s is captioned on two of its frames; kept only if both agree and the detectors allow it
    (caption_check from ad_events.py: the Prepared Mode rules, rather silent than wrong)
Scheduling: each line gets a time to be spoken: the first known silence that starts no earlier than what it
describes (minus 0.5 s), no later than STALE s after it, that can hold the line, and while the picture still
looks like what it describes. With --lookahead 0 there is nothing known ahead: the page speaks a fresh line
whenever it is quiet and cuts it when dialogue starts.
"""
import argparse, difflib, json, os, re, subprocess, sys, threading, time, urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ad_events as ae                               # noqa: E402  (caption rules, prompts, ghist, jpg, compact)
import backends                                      # noqa: E402
import describe_characters as dc                     # noqa: E402  (look-label prompt and agreement)
import describe_gap as dg                            # noqa: E402
import redundancy as rd                              # noqa: E402  (DCT hash, motion-compensated residual)

PAGE = Path(__file__).resolve().parents[1] / "phone/live.html"
MODELS = Path(os.environ.get("STORYBRIDGE_MODELS", Path(__file__).resolve().parents[2] / "work/models"))
SHOT_SIM, SHOT_AGE, CHECK_GAP = 0.55, 0.8, 1.0
# events inside a shot: a shot is looked at once as it begins, so what happens later in it (an old man falls, water
# is thrown, someone vomits, kicks a motorcycle over, a hand drops, everyone leaves) was never seen. While a shot lasts, the picture is compared with the last one looked at: a big
# change (EVENT_DIFF grey levels, or the people on screen change), or any movement after EVENT_EVERY s, and the
# frames between are shown in order to the model: what happened? Checked once more before it becomes a line.
EVENTS = os.environ.get("STORYBRIDGE_EVENTS", "1") != "0"
EVENT_LOCK = threading.Lock()
CLEAR_EMOTION = re.compile(r"\b(cr(y|ies|ying)|sob\w*|tears?|faints?|collapses?|weeps?)\b", re.I)
EVENT_DIFF, EVENT_MOVE, EVENT_EVERY, EVENT_GAP, EVENT_MAX = 22.0, 7.0, 6.0, 3.0, 4   # per shot: at most EVENT_MAX
ASK_BEFORE = (4.0, 2.0)  # a question also sees these seconds before now (what has just happened)
TEXT_EVERY, TEXT_LOOKS = 2.5, 4                      # screen text: looks again within a shot
SCENE_SIM = 0.45         # a line stays true while the picture still looks like what it describes (same room across cuts)
IMPORTANT_STALE = 8.0
STALE = 4.0              # spoken at most this long after the moment it describes
WORDS_PER_S = 2.4        # browser voice at rate 1.1, until the page has measured the real one
VOICE_START = 0.5        # the browser voice needs a moment before the first word
SAFETY = 0.4             # a line must end this long before the next dialogue
TIME_NOW = 2.0           # s: a jump in time ("16年後", "3 months later") is said within this of being shown, over the dialogue if need be
CARD_STALE = 60.0        # a title, time or place card ("16年後") stays true for the scene: told at the first silence in a minute
MUST_SAY = 5            # importance at which a line is said even with no silence: the plot turns on it (story pass
                         # rank 5); after the silences in its time are tried, over the dialogue at its moment
OVER_DIALOGUE = 4        # importance from which a line that found no pause is said over the dialogue at its moment
                         # (the film turned down): denser description, as the team asked (2026-12-09: "over the
                         # dialogue is fine"); 1-2 stay held for the AD wiki (the 30% aim was dropped)
KEY_STALE = 15.0         # a key action (a shot, a fall, a kiss) may still be told this long after, as "Just now, ..."
KEY_ACTION = re.compile(r"\b(shoot\w*|shot|fires?|firing|aims?|aiming|explod\w*|explosion|crash\w*|falls?|falling|fell|"
                        r"hits?|hitting|punch\w*|kick\w*|kiss\w*|stab\w*|grabs?|grabbing|flees?|chases?|chasing|dies|"
                        r"dying|dead|bleed\w*|attack\w*|throws?|throwing|breaks?|smash\w*|jumps?|jumping|fights?|"
                        r"fighting|struggl\w*|collaps\w*|destroy\w*|burn\w*|escap\w*|catch\w*|drops?|lands?)\b", re.I)
# a caption that claims bodily contact (a kiss, a hug, a blow) is kept only from the interaction check, which sees
# both people and asks who does what to whom on two frames: two plain looks both said "Tom kisses a robot hand" when
# Anna's robotic hand was gripping his face
CONTACT = re.compile(r"\b(kiss\w*|hug\w*|embrac\w*|caress\w*|cuddl\w*|nuzzl\w*|lick\w*|slap\w*|punch\w*|strangl\w*|"
                     r"chok\w*|stab\w*|bites?|biting)\b", re.I)
RETURN_HIST = 0.75       # a returning camera angle is reused only with the same characters and colours (calibrate:
                         # tf_visual_experiments.py pair sheets)
MIN_GAP = 2.0            # a silence shorter than this is left alone: a description squeezed into it feels rushed
# Learned from professional audio description:
QUIET_DB = 5.0           # professional AD talks over a line only if it is quiet (muttering, voices in the background): the lines it
                         # covered were 5.6 dB under the film's median line, the ones it left alone 0.6 dB over. Here an
                         # important line with no silence for it may be said over speech this much under the median
QUIET_PIECE = 2.0        # s: speech is judged quiet or not in parts this long
QUIET_MIN = 20           # parts of speech heard before "quiet" means anything for this film
# what a line quotes as written ("Black text on the red banner reads: 禁止停車…", "On screen: THE END."): its
# characters and words, to tell the same writing told twice (Live.misread)
WRITING = re.compile(r"(?:\breads?\b|\bsays?\b|\bwritten\b|\bsaying\b|:)\s*[\"“'「]?(.+?)[\"”'」]?\.?$", re.I)


def writing_of(text):
    """The characters and words a line quotes as written on something (empty if it quotes nothing written)."""
    if not WRITTEN_THING.search(text or "") and not re.match(r"(?:on screen|written)\b", text or "", re.I):
        return set()
    m = WRITING.search(text or "")
    if not m:
        return set()
    w = m.group(1)
    return set(re.findall(r"[\u4e00-\u9fff]", w)) | {x for x in re.findall(r"[a-z0-9]+", w.lower()) if len(x) > 2}


SUBTITLE_PLACE = re.compile(r"\bsubtitles?\b|\bcaptions?\b|\bat the bottom of the (?:screen|picture|frame|image)\b", re.I)
TEXT_VOTE_NEAR, TEXT_VOTE_SIM = 20.0, 0.75   # s, likeness: the same writing read again (text_vote)
PLACE_NAME = re.compile(r"[村鄉鎮市區里路街宮廟寺站縣莊]$")   # a place's own name: never put in a "commoner" order
WRITING_NEAR = 60.0       # s: the same writing quoted again this close, read otherwise, is a misreading (misread)
OVERLAP_OK = 1.2         # s: a line merged from several looks may overlap each piece of dialogue this much at its ends
PART_GAP = 6.0           # s: a line too long for any one silence is said in two parts, the second at most this long after
CONJ = r"(?:while|as|and then|then|before|after|and|but)\b"
SPLIT_AT = re.compile(r",?\s+(?=%s)|,\s+|;\s+|:\s+" % CONJ, re.I)
# after a comma the second part must start with who or what it is about: "A man holds a rifle, aiming forward" cut
# there left "Aiming forward in dim light."
SUBJECT = re.compile(r"(?:a|an|the|his|her|their|its|he|she|they|it|two|three|another|someone|people|everyone|others|both|several|many|"
                     r"[A-Z][a-z]+)\b")
ZH_SPLIT_AT = re.compile(r"[，、；：]")
# words that say where the camera is, not what it shows: a line made of only these describes nothing
HOLLOW = {"a", "an", "the", "of", "from", "in", "on", "at", "view", "views", "shot", "scene", "seen", "shows", "showing",
          "outdoors", "outdoor", "outside", "indoors", "indoor", "inside", "above", "below", "here", "there", "is", "it"}
# The setting ("in a dim, industrial setting", "outdoors", "a city street"): not described. On a test film
# (2026-12-08) it was the most often wrong part of a line (a balcony called a ship's deck, a scope's view a tunnel);
# the user: 盡量不要描述場景. Off: the caption prompt asks for people and actions only, any setting phrase left is cut
# (no checking question, no "indoors" put in its place), and there are no scene headers ("A temple.").
DESCRIBE_SETTING = False
SETTING_PHRASE = re.compile(
    r"(?:,\s*)?\b(?:in|inside|within|amid|against|under|on|at|near|by|beside)\s+(?:(?:a|an|the)\s+)?(?:[\w'’-]+,?\s+){0,4}?"
    r"(?:setting|environment|area|space|interior|background|surroundings|scene|light|lighting|darkness|shadows?|"
    r"atmosphere|landscape|sky|night|daylight|sunlight|weather)\b", re.I)
BARE_SETTING = re.compile(r"(?:,\s*)?\b(?:indoors|outdoors)\b|(?:,\s*)?\b(?:outside|inside)\b(?=\s*[,.;]|\s*$)|"
                          r",\s*(?:[\w'’-]+\s+){1,5}(?:behind|around|surrounding)\s+(?:him|her|them|it)\b|"
                          r"(?:,\s*)?\b(?:at night|at dusk|at dawn|in the dark)\b", re.I)

# one face on screen: name the caption's "a man" by gender alone. Off: a face matched to the wrong character (soldiers
# taken for their captain) then names every line of that shot wrongly
LOOSE_NAMES = False
CJK_ANY = re.compile(r"[\u4e00-\u9fff]")
SCENE_LOOKBACK = 8.0     # s: a shot unlike every picture of the last seconds starts a new scene; its place is asked
SCENE_PLACE_AFTER = 2.0  # s into a scene: the second look at its place (the two looks must name the same kind of place)
VAD_SCHED = 0.35         # scheduling: in a test film silero at 0.5 found only ~71 % of the dialogue (tf_gap_experiments);
                         # a weak voice under music or effects counts as dialogue: rather silent than over it
PAD_BEFORE, PAD_AFTER = 0.4, 0.6
EDGE = 1.0               # the last second VAD has seen is not trusted (a word starting there is not detected yet)
FACE_COS, FACE_MARGIN, SIGHTINGS = 0.42, 0.05, 3
VAD_WINDOW, VAD_THRESHOLD = 1.0, 0.6     # strictly live only: a short window alone mistakes music for voices
STILL_DIFF, STILL_MAX = 3.0, 3           # a frame barely changed from the last one reuses its faces (at most 3 s running)
TEXT_WORKERS = 2                          # screen-text checks at once (vLLM batches them): Loading waits for them
TEXT_LOCK = threading.Lock()
LINE_LOCK = threading.Lock()             # lines are added from several worker threads: ids stay unique
KEEP_IMAGES = 24                         # decoded frames kept for the second look of a caption


WIN = 512                                # silero's window at 16 kHz (32 ms)


def speech_from_probs(probs, thr=VAD_SCHED, min_silence=0.3, min_speech=0.15):
    """Speech intervals from per-window voice probabilities, the way silero's get_speech_timestamps does it:
    enter at thr, leave below thr - 0.15 for min_silence; unknown windows (NaN) count as silence."""
    out, start, low_since, dt = [], None, None, WIN / 16000
    for i, p in enumerate(probs):
        t = i * dt
        if start is None:
            if p >= thr:
                start, low_since = t, None
        elif p < thr - 0.15 or p != p:
            low_since = t if low_since is None else low_since
            if t + dt - low_since >= min_silence:
                if low_since - start >= min_speech:
                    out.append((start, low_since))
                start, low_since = None, None
        else:
            low_since = None
    if start is not None:
        out.append((start, len(probs) * dt))
    return out


CLOTHES = r"jacket|coat|shirt|top|sweater|dress|cap|hat|glasses|suit|vest|hoodie|blouse|cardigan|scarf|tie|uniform|hair|beard|eye|eyes|eyepatch|patch|arm|arms|hand|beard|mustache|moustache|glasses|goggles|hat|cap|helmet|mask|headphones|headset|scar|tattoo|hood|hoodie|ponytail"
# "a man", "the patterned-jacket man", "a man with a mechanical eye": group 2 is who, group 1 the words before
# (up to two modifiers), group 3 the phrase after (clothes or features)
MENTION = re.compile(r"\b(?:a|an|the) ((?:[\w-]+ ){0,2}?)(man|woman|boy|girl)\b((?: (?:in|wearing|with) (?:a |an |the )?(?:[\w-]+ ){0,2}(?:%s)s?\b))?"
                     % CLOTHES, re.I)
STOP = {"the", "a", "an", "in", "with", "wearing", "man", "woman", "boy", "girl"}


def name_people(text, labels, min_words=0, aliases=None, learn=None, loose=False):
    """Replace 'a man' / 'a man in a brown coat' with the look label of the character it can only be.
    labels: {id: full look label} of characters on screen. A mention is named only when exactly one on-screen
    character fits it: same gender, and, if the caption names clothes, the only one whose label shares a word.
    Anything ambiguous ('another man', 'two men', two men alike) stays generic: rather vague than wrong.
    One person, one name (describers keep one label for a person, never "the man with the cybernetic eye" here and
    "the man in the red shirt" there): aliases {id: words} are the other words captions used for that person while
    their face was on screen; they count like the label's own words. learn (a dict) collects such words.
    loose: the caller knows only one person is in the picture and whose face it is: the gender alone decides, and
    the caption's other words for them ("a man with a cybernetic eye" for "the one-eyed man") are learned."""
    aliases = aliases or {}
    vocab = lambda k: set(re.findall(r"[a-z]+", labels[k])) | aliases.get(k, set())
    ms = list(MENTION.finditer(text))
    used, out, last = set(), [], 0
    for m in ms:
        who, extra = m.group(2).lower(), ((m.group(1) or "") + " " + (m.group(3) or "")).lower().strip()
        if re.search(r"\b(another|other|second|third|young|old|older|younger)\b", m.group(1) or "", re.I):
            continue                                  # "another man", "an old man": not a reference to one we know
        if len([x for x in ms if x.group(2).lower() == who]) > 1 and not extra:
            continue                                  # two 'a man' in one sentence and nothing to tell them apart
        if re.search(rf"\b(another|other|two|three|second) {who}", text, re.I):
            continue
        fit = [k for k, lab in labels.items() if k not in used and re.search(rf"\b{who}\b", lab)]
        if min_words and not extra:
            continue                                  # off screen, nothing to tell who it is: stays generic
        if extra:
            words = {w for w in re.findall(r"[a-z]+", extra) if len(w) > 2} - STOP
            score = {k: len(words & vocab(k)) for k in fit}
            best = max(score.values(), default=0)
            if best or not loose:
                fit = [k for k in fit if best and score[k] == best]   # the one that matches most; a tie stays generic
        if min_words and (not extra or max((len({w for w in re.findall(r"[a-z]+", extra) if len(w) > 2} - STOP
                                                 & vocab(k)) for k in fit), default=0) < min_words):
            continue                                  # off screen: only a clear match of two words or more
        if len(fit) != 1:
            continue
        used.add(fit[0])
        if learn is not None and extra:
            learn.setdefault(fit[0], set()).update(
                {w for w in re.findall(r"[a-z]+", extra) if len(w) > 2} - STOP - {"and", "his", "her", "their"})
        out.append(text[last:m.start()] + ae.compact(labels[fit[0]])); last = m.end()
    text = "".join(out) + text[last:]
    return text[:1].upper() + text[1:]


MALE = re.compile(r"\b(?:man|men|boy|boys|he|his|him|himself|gentleman)\b", re.I)
FEMALE = re.compile(r"\b(?:woman|women|girl|girls|she|her|hers|herself|lady)\b", re.I)
TO_MALE = {"woman": "man", "women": "men", "girl": "boy", "girls": "boys", "she": "he", "her": "his", "hers": "his",
           "herself": "himself", "lady": "man"}
TO_FEMALE = {"man": "woman", "men": "women", "boy": "girl", "boys": "girls", "he": "she", "his": "her", "him": "her",
             "himself": "herself", "gentleman": "woman"}


def genders(s):
    return ({"m"} if MALE.search(s or "") else set()) | ({"f"} if FEMALE.search(s or "") else set())


def swap_words(text, table):
    def one(m):
        w = m.group(0); r = table[w.lower()]
        return r.capitalize() if w[0].isupper() else r
    return re.sub(r"\b(?:%s)\b" % "|".join(table), one, text, flags=re.I)


# which way someone goes on stairs, a slope or a ladder cannot be told from a frame or two: "A man walks down the
# stairs, another person stands further down" was someone walking UP. Where they are is kept, the way is not.
_MOVE = r"(walk|go|goe|climb|descend|ascend|head|come|step|run|hurr(?:y|ie)|mak(?:e|ing))"
_FORM = {"": "walks", "s": "walks", "ing": "walking", "ed": "walked"}
STAIR_WAY = re.compile(_MOVE + r"(s|ing|ed)?\s+(?:back\s+)?(?:up|down)(?:\s+(?:the|a|some|a flight of))?\s+"
                       r"(stairs|staircase|stairway|steps|ladder|slope|hill|ramp|escalator)\b", re.I)
STAIR_VERB = re.compile(r"\b(descend|ascend)(s|ing|ed)?\s+(?:the|a)\s+(stairs|staircase|stairway|steps|ladder|slope|hill|ramp)\b", re.I)
UP_DOWN_PLACE = re.compile(r"\s*,?\s*\b(?:further|farther|higher|lower)\s+(?:up|down)(?:\s+(?:the\s+)?"
                           r"(?:stairs|staircase|steps|slope|hill))?\b", re.I)


# a hand reaching toward someone's arm or shoulder, said as a touch, is mostly something else seen badly: "He touches
# her arm." was a doctor listening to a patient with a stethoscope. Such lines are not said.
VAGUE_TOUCH = re.compile(r"\b(?:touch|tap|pat|brush|graze|stroke)(?:e?s|ing|ped|ted|ed)?\s+(?:(?:on|at)\s+)?"
                         r"(?:(?:his|her|their|its|the|one|a|another)\s+)?(?:\w+['’]s\s+)?(?:\w+\s+)?"
                         r"(?:arms?|shoulders?|hands?|backs?|elbows?|wrists?|forearms?)\b"
                         r"|(?:輕|)(?:碰|摸|拍|觸碰|輕觸)(?:了?(?:碰|摸|拍))?[了著]?[^，。]{0,4}(?:手臂|肩膀|手肘|手腕|手|背)", re.I)


# each look sees a short run of its shot, not one frame: how people move, and what with, is only in the change
# (a stethoscope on a belly was "He touches her arm", 1:54; stairs went the wrong way; 0:04 two people leaving a
# doorway were "hugging"). LOOK_STEPS: seconds before the frame looked at, same shot only.
# (vLLM must allow len(LOOK_STEPS)+1 images per prompt: b70/vlm.sh, VLM_IMAGES)
MULTI_FRAME = True
LOOK_STEPS = (1.5, 1.0, 0.5)
SEQ_CAPTION = {
    "en": """The {n} pictures are frames of ONE film shot, in order, about {gap:.1f} s apart. Describe for a blind viewer,
in one short sentence of at most 12 words, present tense, what happens across them: who is there and what they do,
naming what they use only when it is plain what it is (a phone, a pen, a knife); a small object you are not sure of is said by its look ("a small white bag", "a black box"), and a device by what is done with it ("presses a button on a speaker"); a thing worn on the head by a mouth is a headset microphone, not a stethoscope. A thing whose use is plain is
named by that use, not by its shape: a stand or pole with a hanging bag or tube is an IV drip stand, also when it is
carried on a shoulder or leaned on (not a stick, a pole or a cane); something held to the mouth and bitten or licked is
food, such as an ice pop (not "blows on a blue object"). Water or liquid flying at someone is thrown or splashed at
them by whoever holds the cup or bowl: say who throws it, never that the wet person spits or vomits. Use the change between the frames to tell the action
(something thrown, dropped, knocked over, falling);
do not say up or down, near or far unless it is plain. Never say that something stays still, stays the same or
changes, and never mention subtitles. With nobody there, the most important thing. Do not describe
the place, room, setting, light or weather. Call people "a man", "a woman", "a child" or "people" ("an old man", "an
old woman" when white hair and a lined face plainly show it); "a man" or "a woman" only when the face or body plainly
shows it: seen from behind, far off or in the dark, "a person" or "someone"; never guess names, jobs (a white coat is not a doctor:
say what is worn), feelings or story. No camera words. Do not read or mention any text on screen. Answer with the sentence only.""",
    "zh": """下面 {n} 張圖是同一個電影鏡頭裡、依時間順序、每張相隔約 {gap:.1f} 秒的畫面。用一句不超過20個字的台灣繁體中文，以現在式描述這段時間裡發生的事：
人物在做什麼，手上用的東西清楚時要說出來（手機、筆、刀）；不確定的小東西說它的樣子（「一個白色小袋子」），裝置說對它做了什麼（「按下音響的按鈕」）；用途清楚的東西說它是什麼，不說形狀（掛著點滴袋或管子的架子是點滴架，扛在肩上或拄著走也是，不是棍子或柺杖；拿到嘴邊咬或舔的是食物，例如冰棒；水潑向某人，是拿著杯子或盆子的人潑的，不要說被潑的人吐了）；從畫面之間的變化判斷動作，不確定就不要說上下、遠近；不要說什麼東西沒變、靜止不動或在變化，也不要提到字幕。沒有人時，說最重要的東西。
不要描述地點、房間、環境、光線或天氣。人物用「一名男子」「一名女子」「一個孩子」「幾個人」稱呼（白髮、皺紋明顯時說「一位老先生」「一位老太太」）；看不清楚是男是女（背影、太遠、太暗）就說「一個人」「有人」；不要猜名字、情緒或劇情；不要用鏡頭術語；不要提到畫面上的文字。只回答那一句。""",
}
# every description is checked once more against a few frames of its shot side by side, in order: one frame cannot
# show how people move ("A man and a woman stand close, holding each other" was two people going out of a dark doorway,
# a test film; "walks down the stairs" was someone walking up). Off: one look less per line.
SEQUENCE_CHECK = True
SEQ_PROMPT = """The {n} pictures side by side are frames of ONE film shot, in order from left to right, about {gap:.1f} s
apart. A describer wrote: "{text}"
Look at all the frames together. Is it right about who is there and what they are doing, and how they move?
Answer in JSON only: {{"right": true}} or {{"right": false, "fix": "..."}}
fix: what they really do, one short sentence of at most 12 words, present tense; call people "a man", "a woman",
"a child" or "people"; no names, no place, no light; or "UNCLEAR" if the frames are too dark or blurred to tell."""


def strip_of(imgs, h=360):
    """Frames side by side, left to right, each numbered, with a white bar between them."""
    tiles = []
    for k, im in enumerate(imgs):
        t = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        cv2.putText(t, str(k + 1), (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(t, str(k + 1), (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        tiles += [t, np.full((h, 8, 3), 255, np.uint8)]
    return np.hstack(tiles[:-1])


# what is not there, said by a stronger model that answers the prompt's checks aloud ("Doctors examine a patient
# without using a stethoscope.", "People sit at desks, but no writing is visible."):
# the absent part is cut; "The screen is blank" is dropped as nothing in the picture (NOBODY)
ABSENT = re.compile(r",?\s*(?:\b(?:but|and|while|with)\s+)?(?:there (?:is|are)\s+)?\bno\s+(?:[\w'-]+\s+){0,3}?(?:is|are)\s+"
                    r"(?:visible|seen|shown|present|in view)\b|\s+without\s+(?:using\s+|any\s+|a\s+|an\s+|the\s+)?[^,.;]+|"
                    r"\s*[,;]\s*(?:(?:and|but|while)\s+)?(?:no one|nobody|nothing)\s+[^,.;]+|"     # "; no one walks past"
                    r"\s*[,;]\s*(?:(?:and|but|while)\s+)?no\s+(?:movement|motion|change)\s+(?:occurs|happens|is seen)\b[^,.;]*|"   # "A car is parked; no movement occurs."
                    # a run of frames, told as such ("A man looks at a monitor while it changes.", "… sits still
                    # while his reflection remains unchanged.", "… while subtitles appear and disappear.")
                    r"\s+(?:while|as|and)\s+[^,.;]*?\b(?:remains?|stays?)\s+(?:unchanged|the same|still)\b[^,.;]*|"
                    r"\s+(?:while|as)\s+(?:it|they|the\s+(?:screen|image|picture|frame|monitor|view))\s+changes?\b[^,.;]*|"
                    r"\s+(?:while|as)\s+(?:the\s+)?(?:subtitles?|captions?|text)\s+(?:appears?|changes?|disappears?)\b[^,.;]*", re.I)
STILL = re.compile(r"\b(remain|remains|stay|stays)\s+(?:still|unchanged|visible|in place|in view|motionless|unmoving|static)\b", re.I)   # "A notice remains still on a wall."
# the camera, not the film ("walks across the frame from left to right", "as the scene holds steady")
CAMERA_BITS = re.compile(r"\s+(?:across|into|out of|through)\s+(?:the\s+)?frame\b|\s+from\s+(?:the\s+)?(?:left|right)\s+to\s+"
                         r"(?:the\s+)?(?:right|left)\b|,?\s+as\s+the\s+(?:scene|camera|shot|view|picture|frame)\s+"
                         r"(?:holds|stays|remains|lingers|pans|moves)\b[^,.;]*", re.I)
# a line about the frame or the camera, not the film ("走出畫面", "進入畫面", "拉遠，看見房間裡坐著更多人"):
# someone leaving the picture has not left the place, and a zoom shows no event. Such a line is not said
FRAME_MOVE = re.compile(r"\b(?:out of|into|off|leaves?|leaving|exits?|exiting|enters?|entering)\s+(?:the\s+)?"
                        r"(?:frame|view|shot|picture|screen)\b|\b(?:comes?|coming|moves?|walks?|steps?)\s+(?:in)?to\s+view\b|"
                        r"\bzoom\w*|\bpans?\b|\bpanning\b|\bcamera\b|\bthe view (?:widens|opens|pulls)\b|"
                        r"\b(?:reveal(?:s|ing)?|now shows?|now visible)\b|\bcomes? into view\b|"
                        # a cut, not an event ("場景從他獨自站立，切換到擠滿跳舞人群的房間", 4:11; 7:00) and a head turned
                        # from profile to the front (23:34)
                        r"\b(?:scene|shot|view|picture|image)\s+(?:shifts|changes|cuts|switches|transitions|moves)\b|"
                        r"\bcuts?\s+(?:away\s+)?(?:from|to)\b|\bswitch(?:es)?\s+(?:from|to)\b|\btransitions?\s+(?:from|to)\b|"
                        r"\b(?:from|in)\s+(?:a\s+|the\s+)?(?:side|profile)(?:\s+view)?\b|\bprofile\b", re.I)
# a phrase left without its end when a place was cut ("Traffic moves forward on a busy highway as seen from.")
DANGLING = re.compile(r"(?:\s+as\s+seen)?\s+(?:from|through|in|on|at|of|with|by|into|toward|towards|near|behind)\s*(?=[.;]?$)|"
                      r"(?<!\bis)(?<!\bare)\s+visible(?:\s+(?:ahead|nearby|outside|beyond))?\s*(?=[.;]?$)", re.I)
                      # "A bus moves forward visible ahead." (a windshield cut away)


def no_absent(text):
    """Cut what a line says is not there (ABSENT)."""
    if not text:
        return text
    text = DANGLING.sub("", CAMERA_BITS.sub("", ABSENT.sub("", text)))
    # "remains still on a wall" → "is on a wall"; with nothing after it the verb goes ("A notice on a door.")
    text = STILL.sub(lambda m: "" if re.match(r"\s*[.;]?\s*$", m.string[m.end():]) else
                     "is" if m.group(1).lower().endswith("s") else "are", text)
    return re.sub(r"\s+([,.;])", r"\1", text).strip()


# who is in a group, counted again: "A woman and two children run toward a van" was two women and a child. A line that says how many men, women and children is checked on both frames, asked only that; both counts
# agree and differ: the line says what they counted; they disagree: only how many people ("Three people run…")
COUNT_CHECK = True
COUNT_PROMPT = """Count the people you can see in this picture. Answer with JSON only:
{"men": number, "women": number, "children": number} (children: anyone who looks under about 14).
If you cannot tell, answer {"unclear": true}."""
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
WHO_KIND = {"man": "men", "men": "men", "woman": "women", "women": "women", "boy": "children", "boys": "children",
            "girl": "children", "girls": "children", "child": "children", "children": "children", "kid": "children",
            "kids": "children"}
GROUP = re.compile(r"\b(a|an|one|two|three|four|five|six)\s+(?:[\w-]+\s+){0,2}?(%s)\b" % "|".join(WHO_KIND), re.I)


# a vehicle said to stand still is watched a few seconds more: "A white van sits parked next to a dark car" was the
# van driving off; the first looks saw it before it moved
STILL_CHECK = True
STILL_AHEAD = (2.0, 4.0, 6.0)                  # s after the frame looked at (same shot only): the van at 0:42 pulls out
                                               # slowly, still near at 3.5 s, far down the street at 5 s
_VEH = (r"(?:(?:a|an|the|two|three|some)\s+)?(?:[\w-]+\s+){0,2}?(?:car|van|truck|bus|taxi|scooter|"
        r"motorcycle|motorbike|vehicle|boat|train|jeep|suv|lorry)s?\b")
# "A white van and a dark car sit parked side by side" (0:42, the van pulling out) is a vehicle subject too
STILL_VEHICLE = re.compile(r"^\W*" + _VEH + r"(?:\s+and\s+" + _VEH + r")?(?:'s\s+(?:[\w-]+\s+){0,2}?"
                           r"(?:(?:head|tail|brake)?lights?|engine|doors?))?\s+(?:still\s+|quietly\s+)?(?:is\s+|are\s+)?(?:parked|park|sits?|stands?|"
                           r"stationary|stopped|idles?|idling|waits?|remains?|stays?|turns? on)\b", re.I)   # the vehicle is the subject
STILL_PROMPT = """The {n} pictures are frames of ONE film shot, in order, about two seconds apart. A describer wrote:
"{text}"
Does the vehicle stay where it is in all of them, or does it start moving or drive away? Only the frames that are
still the same shot count (a cut to another place does not).
Answer in JSON only: {{"moves": false}} or {{"moves": true, "fix": "..."}}
fix: what happens, one short sentence of at most 12 words, present tense (for example "A white van drives away from
a dark car."); call people "a man", "a woman" or "people"; no place, no light, no direction up or down."""


# a job told only by clothes: "A doctor in a white coat stands quietly" was a man in a white coat; the
# job stays only if the dialogue tells it (a story-pass fix, with its quote)
JOB = (r"doctor|physician|surgeon|nurse|police ?officer|policeman|policewoman|officer|cop|priest|monk|nun|soldier|chef|"
       r"scientist|teacher|security guard|firefighter|paramedic|lawyer|waiter|waitress|mechanic|worker|businessman|"
       r"businesswoman|farmer|fisherman|vendor|clerk|cashier|reporter|journalist")     # nouns only: no "cooks", "guards"


def no_job(text):
    """'A doctor in a white coat' -> 'A person in a white coat'; 'two nurses' -> 'two people'."""
    if not text:
        return text
    text = re.sub(r"\b(two|three|four|five|six|several|some|many|the|other) (?:%s)s\b" % JOB, r"\1 people", text, flags=re.I)
    text = re.sub(r"\b(an?)\s+(?:%s)\b(?!'s)" % JOB, lambda m: ("A" if m.group(1)[0] == "A" else "a") + " person", text, flags=re.I)
    return re.sub(r"\b(?:%s)\b(?!'s)" % JOB, "person", text, flags=re.I)


def no_direction(text):
    """'walks down the stairs' -> 'walks on the stairs'; 'stands further down' -> 'stands'."""
    def stair(m):
        verb, end, what = m.group(1).lower(), (m.group(2) or "").lower(), m.group(m.lastindex)
        form = "running" if verb == "run" and end == "ing" else "runs" if verb == "run" else _FORM.get(end, "walks")
        if verb in ("walk", "go", "goe", "climb", "head", "come", "step", "run") and not end and not verb.endswith("e"):
            form = "walk" if verb != "run" else "run"    # "they walk", "people go"
        return f"{form} on the {what}"
    text = STAIR_VERB.sub(lambda m: f"{_FORM.get((m.group(2) or '').lower(), 'walks')} on the {m.group(3)}", text)
    text = STAIR_WAY.sub(stair, text)
    return UP_DOWN_PLACE.sub("", text)


def fix_gender(text, a, b, labels, dets):
    """A man called a woman. The faces recognised on screen decide when they are everyone
    YOLO sees and all one gender; otherwise two looks that disagree on it leave the person without one."""
    said = genders(text)
    if len(said) != 1:
        return text
    lab = set().union(*[genders(v) for v in labels.values()]) if labels else set()
    everyone = labels and all(len(d["people"]) <= len(labels) for d in dets)
    if everyone and len(lab) == 1 and lab != said:
        return swap_words(text, TO_MALE if lab == {"m"} else TO_FEMALE)
    ga, gb = genders(a), genders(b)
    if len(ga) == 1 and len(gb) == 1 and ga != gb:   # one look says a man, the other a woman: no gender
        text = re.sub(r"\b(?:a|an) (?:man|woman|boy|girl)\b", "someone", text, flags=re.I)
        text = re.sub(r"\bthe (?:man|woman|boy|girl)\b", "the person", text, flags=re.I)
        text = re.sub(r"\b(?:his|her)\b", "their", text, flags=re.I)
        text = re.sub(r"\b(?:he|she)\b", "they", text, flags=re.I)
        return text[:1].upper() + text[1:]
    return text


class Cast:
    """Characters met so far: SFace feature means, sightings, crops; look labels filled in the background."""

    def __init__(self, live):
        self.live, self.people, self.lock = live, [], threading.Lock()
        self.aliases = {}                              # id -> words captions used for them when their face was seen
        self.rec = backends.face_recognizer(MODELS / "sface.onnx")
        self.det, self.size = None, None

    def see(self, t, img):
        """Identify the faces in one frame; returns ids of established characters on screen."""
        h, w = img.shape[:2]
        if self.size != (w, h):
            self.det, self.size = backends.face_detector(MODELS / "yunet.onnx", (w, h), 0.8), (w, h)
        _, faces = self.det.detect(img)
        here = []
        for f in (faces if faces is not None else []):
            if min(f[2], f[3]) < 40:
                continue
            v = self.rec.feature(self.rec.alignCrop(img, f)).flatten(); v = v / np.linalg.norm(v)
            with self.lock:
                sims = sorted(((float(p["mean"] @ v), k) for k, p in enumerate(self.people)), reverse=True)
                if sims and sims[0][0] >= FACE_COS and (len(sims) < 2 or sims[0][0] - sims[1][0] >= FACE_MARGIN):
                    p = self.people[sims[0][1]]
                    p["mean"] = p["mean"] * 0.9 + v * 0.1; p["mean"] /= np.linalg.norm(p["mean"])
                else:
                    p = {"id": f"P{len(self.people) + 1}", "mean": v, "seen": set(), "crops": [], "label": None, "asked": False}
                    self.people.append(p)
                p["seen"].add(int(t))
            if len(p["seen"]) >= SIGHTINGS:
                here.append(p["id"])
                x, y, fw, fh = f[:4]
                if len(p["crops"]) < 3 and (not p["crops"] or t - p["crops"][-1][0] >= 2.0):
                    x0, y0 = int(max(0, x - 1.2 * fw)), int(max(0, y - 0.3 * fh))
                    crop = img[y0:int(min(h, y + 5 * fh)), x0:int(min(w, x + 2.2 * fw))]
                    if crop.size:
                        p["crops"].append((t, crop, dc.torso(crop, (x - x0, y - y0, fw, fh))))
                if len(p["crops"]) == 3 and not p["asked"]:
                    p["asked"] = True
                    self.live.pool.submit(self.name, p)
        return here

    def name(self, p):
        try:
            answers = [backends.vlm(self.live.model, dc.PROMPTS["en"], [ae.jpg(c)], max_tokens=20).strip().strip('."').lower()
                       for _, c, _ in p["crops"]]
            label = dc.pick(answers, "en")
            if label and not label.startswith("the "):
                label = "the " + re.sub(r"^(a|an)\s+", "", label)
            label, removed = dc.check_colours(label, [(c, chest) for _, c, chest in p["crops"]])
            if removed:
                answers.append(f"colour not in the picture: {', '.join(removed)}")
            with self.lock:
                clash = [q for q in self.people if q is not p and q["label"] and dc.agree(q["label"], label or "", "en")]
                for q in clash:
                    q["label"] = None
                p["label"] = None if clash else label
                if clash:
                    p["why"] = f"looks like {', '.join(q['id'] for q in clash)}"
                elif not label:
                    p["why"] = "the three looks disagreed"
                if not p["label"] and p.get("tries", 0) < 1:      # one more try with three new crops
                    p["tries"], p["crops"], p["asked"] = p.get("tries", 0) + 1, [], False
            self.live.note(f"{p['id']}: {answers} → {p['label'] or 'no label (' + p.get('why', '') + ')'}")
        except Exception as e:
            self.live.note(f"label error {p['id']}: {e}")

    def carry(self, t, ids):
        """The picture has barely changed: the same characters are still there (no face model run)."""
        with self.lock:
            for p in self.people:
                if p["id"] in ids:
                    p["seen"].add(int(t))
        return list(ids)

    def label(self, pid, short=True):
        p = next((q for q in self.people if q["id"] == pid), None)
        return (ae.compact(p["label"]) if short else p["label"]) if p and p["label"] else None


ASK_PROMPT = """You help a blind person watching a film. The film is paused. The image is panels (left to right, top row first), each
marked at the top: {panels}
{context}
Their question: "{question}"
The descriptions were written by a machine and can be wrong: when they and the pictures differ, the pictures win, and
do not take an object to be there just because a description or the question names it.
Films often cut from a person to what that person sees (through a scope, binoculars, a window, a screen): the panel
before such a view, and the descriptions around it, show who is looking and with what. Use them.
Answer in one or two short sentences, describing only what the panels and descriptions show; say which moment you
mean when it is not now ("earlier, at 8:32, ..."). Never mention panels, pictures or descriptions in the answer: the
viewer hears only the film. The panels just before NOW show what has just happened: use them for what someone is
doing or has just done. When the panels and descriptions settle it, answer plainly without "or"
guesses. Use the character descriptions above when they fit. If the panels do not show the answer, say
plainly that you cannot tell from the picture; never guess names, feelings or plot."""
PICK_PROMPT = """A blind viewer asks about a film: "{question}"
Earlier descriptions of the film, numbered:
{lines}
Which descriptions show something the question is about? Answer only with up to two numbers separated by commas,
most relevant first, or "none"."""
ASK_STOP = set("""a an the and or of to in on at is are was were be been do does did what who whom whose which where
when why how this that these those there here it its he she they him her them his their i you we me my your our can
could would will just now happen happened happening going doing does about with from into for there's what's""".split())


EVENT_PROMPT = """The {n} pictures side by side are frames of ONE film shot, in order from left to right, about {gap:.1f} s
apart. Did something happen between the first and the last picture that a blind viewer needs to know?
- an action: someone falls or collapses, throws something (water) at someone, vomits, kicks or knocks something
  over, hits, hugs, pushes, gets on or off a vehicle, drops or throws an object, presses a button, picks something up;
- a clear change in a face or body: starts crying, laughs, faints, a hand drops and stays still;
- someone arrives or leaves, or the place is left empty.
Say who does what, as seen (a man, a woman, an old man, a child: no names), in one short present-tense sentence.
If nothing like that happens (people only talk, nod, move their head or hands a little, or the camera moves), the
event is empty. The mouth, eyes and face of someone speaking move all the time (opening the mouth, closing the eyes,
pursing the lips, smiling while speaking): that is talking, never an event (not a kiss, not a yawn, not crying).
Someone walking into or out of the picture, or the camera moving, zooming or showing more of the room, is not an
event: leaving means leaving the place (out of a door, driving off). Never use the words frame, picture, view, shot,
camera or zoom. Never guess what is not shown.
Answer with JSON only: {{"event": "...", "kind": "action|emotion|arrive|leave|empty|none"}}"""
PLACE_PROMPT = """The two pictures side by side show the same place in a film: the left one at {then}, the right one now
({now}). Who or what was there before and is gone now (people who have left: the place is empty)? One short
present-tense sentence of what the right picture shows compared with the left ("The bench where two old women sat
is empty now."; no names). If nothing important has changed, or they are not the same place, answer empty.
Answer with JSON only: {{"event": "..."}}"""
PLACE_CHECK = """The two pictures side by side show a place in a film, earlier (left) and now (right). Which is true?
A) {text}
B) Nothing important has changed, or they are not the same place.
Answer only A or B; if you are not sure, answer B."""
EVENT_CHECK = """The pictures side by side are frames of one film shot, in order from left to right. Which is true?
A) {text}
B) Nothing like that happens: people only talk, move their face, head or hands a little, or the camera moves.
Answer only A or B; if you are not sure, answer B."""
OBJ_PROMPT = """Look carefully at this image. Is there a {thing} in it? Answer only yes or no. If you are not sure,
or something else only looks a little like a {thing}, answer no."""
DETERMINER = set("a an the some two three several his her their its".split())
CAPTION_VERBS = set("""stand stands sit sits walk walks hold holds look looks burn burns fly flies hover hovers aim aims
run runs lie lies hang hangs glow glows show shows move moves rest rests lean leans point points carry carries wear
wears watch watches face faces talk talks smile smiles appear appears float floats fall falls shine shines fire fires
sway sways cover covers fill fills line lines reach reaches pass passes rise rises sit sits is are
near over under behind beside past through across against along between toward towards around above below outside
inside by while as beyond among amid next""".split())
NOT_THINGS = set("man woman men women person people boy girl child children someone figure couple group crowd one "
                 "other another side front back middle left right top bottom view scene room area background".split())


def things(text):
    """Object nouns of a caption: after 'a/the/two', up to 3 words, cut at a preposition or a common caption verb;
    the last word left is the noun ('a ruined street' -> street, 'a candle burns' -> candle). People excluded."""
    ws, out = re.findall(r"[a-z-]+|[.,;]", text.lower()), []
    for k, w in enumerate(ws):
        if w not in DETERMINER:
            continue
        phrase = []
        for x in ws[k + 1:k + 4]:
            if x in ASK_STOP or x in CAPTION_VERBS or x in DETERMINER or not x[0].isalpha():
                break
            phrase.append(x)
        if phrase:
            n = phrase[-1]
            if n not in NOT_THINGS and len(n) > 2 and n not in out:
                out.append(n)
    return out


PLACES = ("cabin|room|kitchen|office|corridor|hallway|hall|lab|laboratory|bar|pub|church|bedroom|bathroom|ship|spaceship|"
          "spacecraft|cockpit|bridge|warehouse|hangar|apartment|house|building|factory|station|tunnel|basement|"
          "street|balcony|rooftop|roof|park|forest|field|beach|city|town|square|alley|road|garden|courtyard|plaza|"
          "terrace|desert|harbor|harbour|dock|ruins|landscape|hillside|hill|mountain|lake|river|car|truck|vehicle|"
          "train|bus|boat|deck|tower|platform|room")
# the article is optional and words may be possessive: "inside ship's cabin" slipped past the check (1:16, a church
# tower said to be a ship's cabin)
PLACE_PHRASE = re.compile(r"(?:,\s*)?\b(?:in|inside|on|at|aboard|within|outside|on top of)\s+(?:(?:a|an|the)\s+)?"
                          r"(?:[a-z'’-]+\s+){0,3}(?:%s)s?\b(?:\s+(?:at|of)\s+(?:dusk|night|dawn|day))?" % PLACES, re.I)
# asked openly, with no place offered: a multiple choice that offered the caption's own place was answered with it
# (a church bell tower, in a test film, stayed "a ship cabin")
PLACE_PHRASE_ANY = re.compile(r"(?:,\s*)?\b(?:in|inside|on|at|aboard|within|outside|on top of|near|by|beside|across|along|"
                              r"over|through)\s+(?:(?:a|an|the)\s+)?(?:[\w'’-]+,?\s+){0,3}?(?:%s|canal|ruin|path|sidewalk|pavement|stairs|"
                              r"railing|pillar|baluster|tree)s?(?![\w'’-])(?:\s+(?:and|with)\s+(?:[\w'’-]+\s+){0,2}?(?:%s|trees|railings?|lamps?|maps?)"
                              r"(?:\s+nearby)?(?![\w'’-]))*"
                              % (PLACES, PLACES), re.I)
# the caption prompt asks for people first: with nobody there the model may say so ("No one is present; silence
# fills the space."), which describes nothing
NOBODY = re.compile(r"^\W*(?:there is\s+)?(?:no one|nobody|no people|no person|no humans?|no characters?)\b|"
                    r"\b(?:scene|frame|room|space) (?:is |appears )?(?:empty|still)\b|\bno action\b|"
                    r"\b(?:screen|frame|picture|image|shot) is (?:blank|black|empty|dark)\b|\bwith no (?:one|people) present\b", re.I)
# what a line calls a thing with writing on it: when that writing is read, the line gives way to it
WRITTEN_THING = re.compile(r"\b(?:notice|sign|signs|signboard|poster|placard|paper|papers|document|documents|letter|"
                           r"note|board|banner|screen|text|writing|words|label|plaque|certificate|newspaper|page)\b", re.I)
# beside a wall, a door, a shutter...: where someone is, seen badly ("Someone holds a child near a wall with red markings"
# was a family running past a wall painted 欠債還錢). Cut, with the vague marks on it: the screen-text
# reader says what is written there.
WALL_PHRASE = re.compile(r"(?:,\s*)?\b(?:near|by|beside|next to|in front of|against|at|under|past|along)\s+(?:(?:a|an|the)\s+)?"
                         r"(?:[\w'’-]+\s+){0,2}?(?:walls?|doors?|doorways?|shutters?|gates?|fences?|windows?)\b"
                         r"(?:\s+with\s+(?:[\w'’-]+,?\s+){0,3}?(?:markings?|writing|graffiti|words|characters|letters|"
                         r"paint|signs?|posters?|text|symbols?)\b(?:\s+on\s+(?:it|them))?)?", re.I)
# a line that is only a place ("Street scene with green railing", "A city street.", "View from above...")
ONLY_PLACE = re.compile(r"^\s*(?:(?:a|an|the)\s+)?(?:[\w'’-]+,?\s+){0,3}?(?:scene|view|complex|%s)s?\b"
                        r"(?:\s*\.?\s*$|\s+(?:with|of|from|shows?|showing|filled)\b)" % PLACES, re.I)
# what is left when the setting is cut away and only someone being there remains
STILL_ONLY = re.compile(r"^\s*(?:[\w'’-]+,?\s+){1,5}?(?:stands?|sits?|is|are|lies|lie|waits?|remains?|stays?)\s*\.?\s*$", re.I)
PLACE_OPEN = """What kind of place is this picture taken in? Answer with 1 to 4 words only (for example: kitchen,
city street, church tower, spaceship corridor, forest), or "unclear"."""
OUTDOOR = re.compile(r"\b(street|road|alley|park|forest|field|beach|city|town|square|plaza|garden|courtyard|desert|"
                     r"harbou?r|dock|mountain|hill|lake|river|canal|bridge|outdoors?|outside|rooftop|balcony|sky|"
                     r"landscape|ruins)\b", re.I)


NARRATE_PROMPT = """You are an audio describer. The film is paused so a blind viewer can catch up. Rewrite these checked
descriptions of the last moments, in order, as one to three connected sentences:
{lines}
{people}
Rules: use ONLY the facts above: add no object, action, place, colour or feeling that is not there. You may order them,
join them, use he/she/they and the person descriptions given, and words like "then", "meanwhile", "moments later".
Keep the verbs and nouns of the descriptions; do not swap them for synonyms.
Present tense. No interpretation of motives or emotions, no hints about what will happen. At most {words} words.
Answer with the narration only."""
NARRATE_FREE = set("""he she they him her them his their its it the a an and then meanwhile moments moment later back
as while now still again also here there nearby same other another before after finally just meanwhile when where
who which that this these those one two three is are be being in on at into onto from to of with by for near over
under behind beside past through across around toward towards inside outside up down off away while out
first next soon someone something both each appears appear visible seen shows show""".split())


INTERACT_PROMPT = """This picture is cropped around people in a film. Is one person clearly doing something to or with
another (touching, holding, pushing, covering, handing something, pointing a weapon at, embracing, kissing ...)?
Look carefully at whose arm and hand belongs to whom.
Answer in JSON only: {"interaction": true or false, "actor": "...", "action": "...", "target": "..."}
actor: who does it: "a man", "a woman" or "a person", plus one clearly visible feature, e.g. "a woman with a robotic arm".
action: what they visibly do, present tense, naming any tool or object they use, e.g. "presses her hand over",
"points a rifle at", "hands a box to", "listens with a stethoscope to". Never just "touches" when they use something.
target: who or what it is done to, e.g. "a man's face", "a man".
Only what is visible: no feelings, motives or threats. If unsure, answer {"interaction": false}."""
CHOOSE_PROMPT = """Which sentence is true of this picture? Look at whose arm and hand belongs to whom.
A) {a}
B) {b}
C) neither, or cannot tell
Answer with one letter only."""


def edits(a, b):
    """Levenshtein distance (short strings)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def same_text(wa, wb):
    """Two readings of the same screen text: the same words, or the same number of words with at most two letters
    read differently in all ("CELA, I LOVE YOUR ROBOT HAND" / "GELA, I LOVE YOUR ROBOT HAND")."""
    if not wa or not wb:
        return False                                  # nothing read (Chinese used to be cut away to nothing: "" == "")
    if wa == wb:
        return True
    if any(CJK_ANY.match(w) for w in wa):
        # Chinese: one character is one word, read exactly the same twice; long writing (a banner's slogan, 8+
        # characters) may differ by one character in ten between two frames
        if min(len(wa), len(wb)) < 8 or abs(len(wa) - len(wb)) > 1:
            return False
        return difflib.SequenceMatcher(None, wa, wb).ratio() >= 0.9
    if len(wa) != len(wb) or len(wa) < 3:
        return False
    return sum(edits(x, y) for x, y in zip(wa, wb)) <= 2


def who(phrase):
    m = re.search(r"\b(man|woman|boy|girl|person|men|women|people)\b", phrase or "", re.I)
    return {"men": "man", "women": "woman", "people": "person"}.get(m.group(1).lower(), m.group(1).lower()) if m else ""


SCREEN_TEXT_PROMPT = """Is there readable text in this film frame that is part of the film itself? Say what kind it is:
TITLE = a title, chapter, time or place card put over the picture (such as "40 years later" or "Amsterdam"),
READ = a letter, notice, document, phone or computer screen that a character is reading or showing, filling the picture,
or a message painted or written on a wall, door or shutter (a threat, a debt collector's words), or a banner, placard
or sign that characters hold up, carry or put up in the scene (a protest or election banner), or a sign that names
the place itself (a village, town, school or temple name at its gate or entrance),
OTHER = anything else: words on cars, buses, route or destination boards, shops, streets, posters in the background,
clothes, products, number plates, brand names and logos on laptops, phones and other devices,
SAID = a subtitle of what someone is saying (a line at the bottom of the picture).
Ignore watermarks and channel logos.
Answer as KIND: the text exactly as written (at most 8 words; a SAID subtitle in full), for example "TITLE: 40 years later", or with the
single word NONE."""
ORDER_PROMPT = """These Chinese characters are painted or written in this picture: {chars}. Read them in their
reading order (rows left to right, top to bottom; or columns top to bottom, right to left). Answer with the characters
only."""
PHRASE_PROMPT = """These Chinese characters were read off a wall or a sign, perhaps in the wrong order: {text}
If the same characters in another order make a common Chinese phrase, answer with that phrase. Otherwise answer with
them unchanged. Characters only."""
WHERE_PROMPT = """The words "{text}" are written in this picture. Where, and how? Complete "Written ..." in at most 8 words,
beginning with "in" or "on", naming the colour if it stands out, for example "in red paint on a wall", "on a notice
taped to a door", "on a phone screen". If you cannot tell, answer UNCLEAR."""
BRAND_PROMPT = """Is "{text}" in this picture a brand name or logo (on a laptop, phone, car, bag, clothes, a product or a
shop), rather than a title, a message or a sign meant for the viewer? Answer YES or NO."""
# development only: the frames on which text was read, kept for the on-screen-text study (pipeline/ocr_study.py).
# Off unless set; with it on, frames ARE stored on disk: never on for a demo or for viewers' videos
DUMP_TEXT = os.environ.get("STORYBRIDGE_DUMP_TEXT", "")
# Screen text is asked of the vision model on every shot (482 of 1,331 calls in a test film), mostly on pictures with
# no writing at all. Two cheap checks first (tutorial: detect, then read): the same picture as the shot's last text
# look, which found nothing, is not asked again; a picture with no text-like marks (rows of small high-contrast
# strokes) is not asked. Both lean towards asking: a missed banner is worse than a call. Off: STORYBRIDGE_TEXT_GATE=0
TEXT_GATE = os.environ.get("STORYBRIDGE_TEXT_GATE", "1") != "0" and not DUMP_TEXT   # the study needs every frame
TEXT_SAME = 12           # grey levels: a 16x9 block changed less than this everywhere = the same picture


def text_boxes(img, most=6):
    """Text-like regions (x, y, w, h in the image's pixels), largest first: strokes of high local contrast, joined
    along a row (or a column, for vertical Chinese), sized and filled like lines of writing. Cheap (OpenCV, ~5 ms)."""
    H, W = img.shape[:2]
    s = min(1.0, 960 / max(H, W))
    c = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
    h, w = c.shape[:2]
    # the strongest edge in any colour (red writing on a grey wall is hardly an edge in grey levels)
    grad = cv2.morphologyEx(c, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).max(axis=2)
    bw = (grad >= 40).astype(np.uint8) * 255          # a fixed contrast: Otsu turns a busy picture all white
    out = []
    for k in ((max(9, w // 70), 1), (1, max(9, h // 40))):      # rows, then columns
        m = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for x, y, bw_, bh, area in st[1:]:
            long_, short = max(bw_, bh), min(bw_, bh)
            if not (7 <= short <= 0.2 * h and long_ >= 2.2 * short and long_ <= 0.95 * w):
                continue
            if not 0.3 <= area / float(bw_ * bh) <= 0.95:
                continue                              # a thin edge (a door frame) or a solid block (a wall)
            inner = bw[y:y + bh, x:x + bw_]
            if (inner > 0).mean() < 0.12 or (inner > 0).mean() > 0.9:
                continue                              # strokes: neither empty nor solid
            out.append((int(x / s), int(y / s), int(bw_ / s), int(bh / s)))
    return sorted(out, key=lambda b: -b[2] * b[3])[:most]


def text_crop(img, boxes, scale=2.0):
    """The text regions cut out together (with a margin), enlarged and their contrast evened (CLAHE on lightness):
    small writing in a 640-px frame is 10-15 px high, too little for the vision model (see OCR_preprocessing_study)."""
    H, W = img.shape[:2]
    x0 = max(0, min(b[0] for b in boxes) - 16); y0 = max(0, min(b[1] for b in boxes) - 16)
    x1 = min(W, max(b[0] + b[2] for b in boxes) + 16); y1 = min(H, max(b[1] + b[3] for b in boxes) + 16)
    c = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def same_picture(a, b):
    """Nothing changed anywhere: every 16x9 block of the two pictures within TEXT_SAME grey levels (a time card
    fading in changes its blocks, however small)."""
    if a is None or b is None:
        return False
    f = lambda x: cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16)
    return int(np.abs(f(a) - f(b)).max()) < TEXT_SAME


def dump_text_frame(video_id, t0, img0, img1, answer):
    d = Path(DUMP_TEXT)
    d.mkdir(parents=True, exist_ok=True)
    name = f"{re.sub(r'[^A-Za-z0-9_-]', '', video_id)}_{t0:07.1f}"
    cv2.imwrite(str(d / f"{name}.png"), img0)
    if img1 is not None:
        cv2.imwrite(str(d / f"{name}_b.png"), img1)
    with open(d / "reads.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"file": f"{name}.png", "video": video_id, "t": round(t0, 1), "answer": answer},
                           ensure_ascii=False) + "\n")


SCREEN_KIND = re.compile(r"^\W*(TITLE|READ|OTHER|SAID)\s*[:：]\s*(.*)$", re.I | re.S)


def screen_reads(answer):
    """Every (kind, text) in a SCREEN_TEXT_PROMPT answer: the model may give one per line ("SAID: 早上我去看過" and
    "TITLE: 16年後" for one frame). A line without a kind is OTHER (not said); NONE is nothing."""
    out = []
    for part in re.split(r"\n+|\s+(?=(?:TITLE|READ|OTHER|SAID)\s*[:：])", (answer or "").strip()):
        a = part.strip().strip('"')
        if not a or re.match(r"\W*none\b", a, re.I):
            continue
        m = SCREEN_KIND.match(a)
        kind, a = (m.group(1).upper(), m.group(2).strip().strip('"')) if m else ("OTHER", a)
        if kind in ("OTHER", "SAID") and TIME_CARD.fullmatch(a.strip(" .。")):
            kind = "TITLE"                            # "16年後" on its own is a time card, labelled or not
        if a and not re.match(r"\W*none\b", a, re.I):
            out.append((kind, a))
    return out


def screen_read(answer):
    """The one text of a frame that may be said: its first TITLE or READ, else its first SAID, else the first text
    (OTHER); ("", "") for NONE or no answer."""
    reads = screen_reads(answer)
    cards = [(k, a) for k, a in reads if k == "TITLE" and TIME_CARD.search(a)]
    if cards:                                         # a time card before a "title" that is a subtitle
        return cards[0]
    for kinds in (("TITLE", "READ"), ("SAID",), ("OTHER",)):
        for k, a in reads:
            if k in kinds:
                return k, a
    return "", ""


# a time card ("16年後", "3 years later"): said even while someone talks, where other Chinese text is taken for a
# burned-in subtitle
TIME_CARD = re.compile(r"(\d+|[一二三四五六七八九十百千兩幾數]+)\s*(年|個月|月|週|星期|天|日|小時|分鐘)\s*(後|前|以後|之後|以前)"
                       r"|\b(\d+|a|one|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+"
                       r"(years?|months?|weeks?|days?|hours?)\s+(later|earlier|ago|before)\b", re.I)


def stem(w):
    """drones/drone, shooting/shoots/shoot, aimed/aim, boxes/box (rough, enough to match words)."""
    if w.endswith("ing") and len(w) >= 6:
        w = w[:-3]
    elif w.endswith("ed") and len(w) >= 5:
        w = w[:-2]
    elif re.search(r"(s|x|z|ch|sh)es$", w):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) >= 4:
        w = w[:-1]
    return w[:-1] if w.endswith("e") and len(w) >= 4 else w


def words_of(text):
    return {stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in ASK_STOP and len(w) > 2}




def ae_fmt(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


# a person in a picture is not the character present: "A framed photo of 阿珠 sits on the altar"
# had 阿珠 dead, and she lives on (a face in a photo is found as a face too). A name is never what a picture shows:
# "a photo of NAME", "NAME's portrait", "a screen showing NAME"; "NAME holds a photo" is fine
PICTURE = (r"(?:photos?|photographs?|pictures?|portraits?|posters?|paintings?|drawings?|images?|frames?|screens?|tv|"
           r"television|statues?|figurines?|reflections?|mirrors?)")


def name_in_picture(text, names):
    """A name as the one shown in a photo, portrait, screen... in text."""
    for n in names:
        nm = rf"(?<!\w){re.escape(n)}(?!\w)"
        if re.search(rf"\b{PICTURE}\b(?:\s+\w+){{0,3}}?\s+(?:of|showing|shows|with|depicting)\s+(?:\w+\s+){{0,2}}{nm}"
                     rf"|{nm}(?:'s|’s)\s+(?:\w+\s+){{0,2}}{PICTURE}\b", text or "", re.I):
            return True
    return False


class Live:
    def __init__(self, video, model, lang, lookahead, play=None):
        self.play = str(play or video)                # what the browser streams (a light copy); analysis uses video
        self.video, self.model, self.L, self.lang, self.ahead = str(video), model, ae.LANGS[lang], lang, float(lookahead)
        self.cap, self.cap_lock = cv2.VideoCapture(self.video), threading.Lock()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.duration = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps
        self.text_waiting = set()                     # screen-text checks queued, by film time
        self.next_idx, self.imgs = 0, {}                                  # decoder position / recent frames
        self.prev_small, self.prev_people, self.still_run = None, [], 0
        self.cost_ms, self.reused, self.analysed = 0.0, 0, 0
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", self.video, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        self.audio = np.frombuffer(raw, np.float32)
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        from silero_vad import load_silero_vad, get_speech_timestamps
        self.torch, self.vad, self.speech_ts = torch, load_silero_vad(), get_speech_timestamps
        from ultralytics import YOLO
        self.yolo = backends.yolo(os.environ.get("STORYBRIDGE_YOLO", str(MODELS / "yolo11n.pt")))
        self.pool = ThreadPoolExecutor(3)
        self.cast = Cast(self)
        self.lock = threading.Lock()
        self.t, self.at, self.playing, self.wps = 0.0, time.time(), False, WORDS_PER_S
        self.cursor, self.vad_until, self.speech = 0.0, 0.0, []          # analysed up to / VAD up to / intervals
        self.probs = np.full(len(self.audio) // WIN, np.nan, np.float32)  # voice probability per 32 ms, as heard
        self.vad_pos = 0
        self.frames = {}                                                  # second -> hist, shot, people
        self.shot, self.shot_hist, self.shot_start, self.asked = 0, None, 0.0, -1
        self.returned_shot, self.angles, self.returns = None, rd.AngleMemory(), 0
        self.lines, self.log, self.last_text, self.pending, self.hists = [], [], "", 0, {}
        self.sched_lock, self.drops = threading.Lock(), {}
        self.ask_cap, self.ask_lock = cv2.VideoCapture(self.video), threading.Lock()
        threading.Thread(target=self.loop, daemon=True).start()

    # ---- time, frames, audio ------------------------------------------------------------------------------
    def now(self):
        with self.lock:
            return self.t + (time.time() - self.at if self.playing else 0.0)

    def horizon(self):                                # how far the system may look: playback + lookahead
        return min(self.duration, self.now() + self.ahead)

    def frame(self, t):
        """Decode in order whenever possible: a P/B frame only exists relative to the frames before it, so a seek
        must decode again from the last keyframe (up to ~10 s of frames). Moving forward, skip with grab()."""
        target = int(round(max(0.0, t) * self.fps))
        with self.cap_lock:
            if not 0 <= target - self.next_idx <= self.fps * 5:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target); self.next_idx = target
            while self.next_idx < target:
                if not self.cap.grab():
                    return None
                self.next_idx += 1
            ok, img = self.cap.read()
            self.next_idx += 1
        return img if ok else None

    def speech_now(self, t):                          # strictly live: only the last second
        i1 = int(t * 16000); seg = self.audio[max(0, i1 - int(VAD_WINDOW * 16000)):i1]
        if len(seg) < 8000:
            return False
        return bool(self.speech_ts(self.torch.from_numpy(seg.copy()), self.vad, sampling_rate=16000,
                                   threshold=VAD_THRESHOLD, min_speech_duration_ms=250))

    def update_speech(self, until):
        """With look-ahead: streaming VAD up to the horizon, one 32 ms window after another with the model's memory
        kept (the same as analysing the whole soundtrack at once; restarting it on short pieces misses speech)."""
        end = min(len(self.probs), int(until * 16000) // WIN)
        if end - self.vad_pos < 16:                   # ~0.5 s at a time
            return
        with self.torch.no_grad():
            while self.vad_pos < end:
                if np.isnan(self.probs[self.vad_pos]):
                    x = self.torch.from_numpy(self.audio[self.vad_pos * WIN:(self.vad_pos + 1) * WIN].copy())
                    self.probs[self.vad_pos] = float(self.vad(x, 16000))
                self.vad_pos += 1
        self.speech = [(a - PAD_BEFORE, b + PAD_AFTER) for a, b in speech_from_probs(self.probs)]
        self.vad_until = self.vad_pos * WIN / 16000

    def silences(self, t0, t1, speech=None):
        out, t = [], t0
        for a, b in sorted(self.speech if speech is None else speech):
            if b <= t or a >= t1:
                continue
            if a > t:
                out.append((t, a))
            t = max(t, b)
        return out + ([(t, t1)] if t < t1 else [])

    def detect(self, img):
        r = self.yolo.predict(img, imgsz=640, conf=0.3, verbose=False, device=backends.yolo_device())[0]
        names = [r.names[int(c)] for c in r.boxes.cls]
        boxes = r.boxes.xyxy.cpu().numpy() if len(names) else []
        return {"people": [{"box": [float(v) for v in b]} for n, b in zip(names, boxes) if n == "person"],
                "objects": [{"label": n, "conf": float(s)} for n, s in zip(names, r.boxes.conf) if n != "person"]}

    def note(self, msg):
        self.log.append(f"{self.now():7.1f}s {msg}"); self.log = self.log[-60:]

    # ---- analysis cursor ----------------------------------------------------------------------------------
    def loop(self):
        while not getattr(self, "closed", False):
            time.sleep(0.15)
            gen = getattr(self, "seek_gen", 0)        # a seek during this step makes the step void
            if not self.playing and self.cursor > self.now() + self.ahead - 0.5:
                continue
            target = self.horizon()
            if self.ahead > 0:
                self.update_speech(target)
            if self.cursor > target - 1.0:
                self.schedule()
                continue
            t = max(self.cursor + 1.0, self.now()) if self.ahead == 0 else self.cursor + 1.0
            t0 = time.time()
            img = self.frame(t)
            if img is None:
                if getattr(self, "seek_gen", 0) == gen:
                    self.cursor = t
                continue
            self.imgs[round(t, 2)] = img
            while len(self.imgs) > KEEP_IMAGES:
                self.imgs.pop(next(iter(self.imgs)))
            g = ae.ghist(img)
            sim = 0.0 if self.shot_hist is None else 1 - cv2.compareHist(g, self.shot_hist, cv2.HISTCMP_BHATTACHARYYA)
            new_shot = sim < SHOT_SIM
            if new_shot:
                self.shot, self.shot_hist, self.shot_start = self.shot + 1, g, t
                self.returned_shot = None
                # a new scene: unlike every picture of the last seconds (a cut within one room usually still looks
                # like it). Its place is asked twice, here and a moment later, for the scene's first line
                recent = [f["hist"] for k, f in list(self.frames.items()) if t - SCENE_LOOKBACK <= k < t]
                if all(1 - cv2.compareHist(g, h, cv2.HISTCMP_BHATTACHARYYA) < SCENE_SIM for h in recent):
                    self.scene, self.scene_start, self.scene_img = getattr(self, "scene", 0) + 1, t, img
            # like a video codec's P-frames: if the picture barely changed, carry over what was found last second
            small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
            still = (not new_shot and self.prev_small is not None and self.still_run < STILL_MAX
                     and float(np.abs(small - self.prev_small).mean()) < STILL_DIFF)
            self.prev_small = small
            if still:
                people, self.still_run, self.reused = self.cast.carry(t, self.prev_people), self.still_run + 1, self.reused + 1
            else:
                people, self.still_run = self.cast.see(t, img), 0
            self.prev_people = people
            if new_shot:
                # long-term reference: this camera set-up, with the same characters and colours, seen a moment ago?
                # (frames minutes apart cannot be motion-compensated: actors move, so content = who + colours)
                h = rd.dct_hash(img)
                m = self.angles.match(h, t, self.shot)
                if m and set(people) == m[1]["people"] and \
                        1 - cv2.compareHist(g, m[1]["hist"], cv2.HISTCMP_BHATTACHARYYA) >= RETURN_HIST:
                    self.returned_shot, self.returns = self.shot, self.returns + 1
                    m[1]["t"] = t                                            # keep the reference fresh
                    self.note(f"camera angle from {m[1]['t0']:.0f}s again ({m[0]} bits apart): not asked again")
                else:
                    self.angles.add(h, t, self.shot)
                    self.angles.refs[-1].update(hist=g, people=set(people), t0=t)
            self.frames[int(t)] = {"hist": g, "shot": self.shot, "people": people, "scene": getattr(self, "scene", 0)}
            if DESCRIBE_SETTING and getattr(self, "scene_img", None) is not None and t - self.scene_start >= SCENE_PLACE_AFTER:
                self.pool.submit(self.scene_place, self.scene, self.scene_img, img)
                self.scene_img = None
            if getattr(self, "seek_gen", 0) != gen:
                continue                              # the viewer jumped meanwhile: keep the seek's cursor
            self.cursor, self.analysed = t, self.analysed + 1
            self.cost_ms = 0.8 * self.cost_ms + 0.2 * (time.time() - t0) * 1000
            # every shot: on-screen text is checked at 0.8 s, and again every 2.5 s while the shot lasts (up to 4
            # looks): a time card often fades in over a shot that has already begun ("40 YEARS LATER", 0:43)
            if getattr(self, "texted", -1) != self.shot:
                self.texted, self.text_looks, self.text_at = self.shot, 0, self.shot_start + SHOT_AGE
            if self.text_looks < TEXT_LOOKS and t >= self.text_at:
                self.text_looks, self.text_at = self.text_looks + 1, t + TEXT_EVERY
                if not hasattr(self, "text_pool"):   # its own worker: never queued behind descriptions
                    self.text_pool, self.text_log = ThreadPoolExecutor(TEXT_WORKERS), []
                self.text_waiting.add(t)              # analysed only once its text is read (see analysed_to)
                self.text_pool.submit(self.screen_text_shot, self.shot, t, img)
            if self.asked != self.shot and self.returned_shot == self.shot:
                self.asked = self.shot                # a returning angle: what it shows was already looked at
            if self.asked != self.shot and t - self.shot_start >= SHOT_AGE and getattr(self, "wait_for_worker", False):
                # the whole film is being prepared (ext_server's Stream): wait for a worker, never skip a shot. No
                # deadlock: the second look of every pending shot is at least a step behind this one
                while self.pending >= self.max_pending and getattr(self, "seek_gen", 0) == gen \
                        and not getattr(self, "closed", False):
                    time.sleep(0.05)
                if getattr(self, "seek_gen", 0) != gen:
                    continue
            if self.asked != self.shot and t - self.shot_start >= SHOT_AGE and self.pending < getattr(self, "max_pending", 2):
                self.asked, self.pending = self.shot, self.pending + 1
                self.pool.submit(self.describe, self.shot, t, img)
            if EVENTS:
                self.event_watch(t, small, people, new_shot)

    def run_of(self, t, img):
        """The frames LOOK_STEPS before t that are still the same shot as img (by colour, as shots are cut), then img."""
        g, out = ae.ghist(img), []
        for d in LOOK_STEPS:
            im = self.frame(t - d)
            if im is None or (out and np.array_equal(im, out[-1])):
                continue
            if 1 - cv2.compareHist(ae.ghist(im), g, cv2.HISTCMP_BHATTACHARYYA) < SHOT_SIM:
                out = []                              # a cut: only what comes after it
                continue
            out.append(im)
        return out + [img]

    def look(self, t, img):
        """One look at the picture at t: a short run of its shot (MULTI_FRAME), else the one frame."""
        imgs = self.run_of(t, img) if MULTI_FRAME else [img]
        if len(imgs) == 1:
            return backends.vlm(self.model, self.L["caption_prompt"], [ae.jpg(img, 672)], max_tokens=60)
        prompt = SEQ_CAPTION.get(self.lang, SEQ_CAPTION["en"]).format(n=len(imgs), gap=min(LOOK_STEPS))
        try:
            return backends.vlm(self.model, prompt, [ae.jpg(im, 672) for im in imgs], max_tokens=60)
        except urllib.error.HTTPError as e:           # a model server started for one picture per question
            if e.code != 400:
                raise
            self.note(f"several pictures refused ({e}): one frame per look (restart the model: b70/start.sh)")
            globals()["MULTI_FRAME"] = False
            return backends.vlm(self.model, self.L["caption_prompt"], [ae.jpg(img, 672)], max_tokens=60)

    def describe(self, shot, t0, img0):
        try:
            a = self.look(t0, img0)
            deadline = time.time() + 20               # the second look: the next frame the cursor decodes (never
            while self.cursor < t0 + CHECK_GAP - 0.01 and time.time() < deadline:   # ahead of the horizon)
                time.sleep(0.1)
            later = [k for k in list(self.imgs) if t0 + CHECK_GAP - 0.5 <= k <= t0 + CHECK_GAP + 1.5]
            t1 = min(later) if later else t0 + CHECK_GAP
            img1 = self.imgs.get(t1) if later else None
            if img1 is None:
                # gone from the recent frames (the analysis is far ahead while descriptions queue: "the shot ended
                # before a second look" lost in a test film): decoded again from what was received
                img1 = self.frame(t1)
            f1 = self.frames.get(int(t1))
            if img1 is None:
                self.drops["shot ended before a second look"] = self.drops.get("shot ended before a second look", 0) + 1
                return self.note(f"dropped (no frame for a second look): {a}")
            if f1 and f1["shot"] != shot:
                # the cut finder compares each frame with the first of its shot: headlights coming on, a van driving
                # off into the dark "cut" a shot that went on.
                # The second look decides: another picture and the two looks disagree, and the line goes there
                self.note(f"second look across a cut found at {t1:.1f}s (kept if both looks agree): {a}")
            b = self.look(t1, img1)
            dets = [self.detect(img0), self.detect(img1)]
            if EVENTS:
                self.place_memory(t0, img0, max(len(d.get("people", [])) for d in dets), shot)
            # what the line rests on, kept with it (the AD wiki shows it to describers; a wrong line can be traced)
            ev = {"frames": [round(t0, 1), round(t1, 1)], "looks": [a, b],
                  "people_seen": [len(x.get("people", [])) if isinstance(x, dict) else None for x in dets],
                  "checks": []}
            inter, iwhy = self.interaction(img0, img1, dets)  # two people: who does what to whom, first
            if inter:
                text, why = inter, ""
                ev["checks"].append("interaction: both crops agree")
            else:
                if iwhy:
                    self.note(f"interaction not kept ({iwhy})")
                text, why = ae.caption_check(a, b, dets, self.L, self.lang)
                if why == "too long":                 # the first look said too much: the second, if short enough
                    text, why = ae.caption_check(b, a, dets[::-1], self.L, self.lang)
            if text and not inter:
                ev["checks"].append("two looks agree")
            if not text and not inter and why.startswith(("the two frames disagree", "unconfirmed details")):
                text, why = self.cross_check(a, b, img0, img1, dets, why)
                if text:
                    ev["checks"].append("confirmed on the other frame (cross check)")
            if not text and not inter and COUNT_CHECK and why.startswith(("the two frames disagree", "unconfirmed details")):
                # "A woman and two children move quickly past a parked van" (0:23: two women and a child running to
                # it) was lost because the other look counted differently: both frames counted again, the same people
                # in each, and the line goes on with them (the sequence check then judges the rest against the frames)
                fixed = self.count_check(a, img0, img1, rescue=True)
                if fixed != a:
                    text, why = fixed, ""
            if text and not inter and CONTACT.search(text):
                text, why = None, "contact not confirmed by the interaction check"
            if text and SEQUENCE_CHECK:
                before = text
                text, why = self.sequence_check(text, shot, t0, img0, t1, img1)
                ev["checks"].append("order of actions: " + ("right" if text == before else "fixed" if text else "unclear"))
            if text and COUNT_CHECK:
                before = text
                text = self.count_check(text, img0, img1)
                if text != before:
                    ev["checks"].append("people counted again: " + text)
            if text and STILL_CHECK and STILL_VEHICLE.search(text):
                before = text
                text = self.still_check(text, shot, t0, img0)
                ev["checks"].append("still or moving: " + ("still" if text == before else "moving"))
            if text:
                text = self.name_line(text, t0, f1, dets, a, b, ev)
            text = no_job(no_absent(no_direction(text))) if text else text
            if text:                                  # the setting must be picked again on the other frame
                text = self.check_place(text, img1)
                if not text:
                    why = "place not confirmed and too little left"
            if text:
                text = re.sub(r"\b(\w+)(?:,?\s+\1\b)+", r"\1", text, flags=re.I)
            if text and (dg.EMPTY_PICTURE.search(text) or NOBODY.search(text) or (not CJK_ANY.search(text) and not set(re.findall(r"[a-z]+", text.lower())) - HOLLOW)):
                text, why = None, "nothing in the picture"  # "View from outdoors outside.": words, but nothing seen
            if text and VAGUE_TOUCH.search(text):
                text, why = None, "a vague touch (often something else, seen badly)"
            if text and FRAME_MOVE.search(text):
                text, why = None, "the frame or the camera, not the film"
            if text and dg.similar(text, self.last_text, self.L["unit"]) > 0.6:
                text, why = None, "same as the last line"
            if text and self.misread(text, t0):
                text, why = None, "the same writing read differently before"
            if not text:
                key = re.sub(r":.*", "", why.split(";")[0])
                self.drops[key] = self.drops.get(key, 0) + 1
                return self.note(f"dropped ({why}): {a} / {b}")
            self.last_text = text
            self.add_line(text, t0, shot, img0, ev, key=bool(inter))
            self.schedule()
        except Exception as e:                       # a model hiccup must not stop the live loop
            self.note(f"error: {e}")
        finally:
            self.pending -= 1

    def event_watch(self, t, small, people, new_shot):
        """Within a shot already looked at (a returning camera angle too): a big change since the last look, or any
        movement after EVENT_EVERY s, and the frames between are asked about (event_look)."""
        ref = getattr(self, "ev_ref", None)
        if new_shot or ref is None or ref["shot"] != self.shot:
            self.ev_ref = {"shot": self.shot, "t": t, "small": small, "people": len(people), "n": 0}
            return
        if self.asked != self.shot or ref["n"] >= EVENT_MAX or t - ref["t"] < EVENT_GAP:
            return
        diff = float(np.abs(small - ref["small"]).mean())
        # someone talking moves their face and hands all the time: a stammer was "smiles, closes his eyes and blows a
        # kiss". While words are heard only a big change or the people changing is looked at
        talking = any(a <= t and b >= ref["t"] for a, b in self.speech)
        if diff >= EVENT_DIFF or len(people) != ref["people"] or \
                (not talking and t - ref["t"] >= EVENT_EVERY and diff >= EVENT_MOVE):
            self.event_submit(t, self.event_look, self.shot, ref["t"], t, getattr(self, "seek_gen", 0), talking)
            ref.update(t=t, small=small, people=len(people), n=ref["n"] + 1)
        elif t - ref["t"] >= EVENT_EVERY:             # nothing moved: the next comparison starts here
            ref.update(t=t, small=small, people=len(people))

    def event_submit(self, t, fn, *args):
        """Event and place looks: their own two workers (never queued behind descriptions); the analysis counts as
        done only once they are (analysed_to). Called from the analysis loop and from description workers."""
        with EVENT_LOCK:
            if not hasattr(self, "event_pool"):
                self.event_pool, self.event_waiting = ThreadPoolExecutor(2), set()
            self.event_waiting.add(t)
        self.event_pool.submit(fn, *args)

    def event_look(self, shot, ta, tb, gen, talking=False):
        try:
            self._event_look(shot, ta, tb, gen, talking)
        except Exception as e:
            self.note(f"event error: {e}")
        finally:
            getattr(self, "event_waiting", set()).discard(tb)

    def _event_look(self, shot, ta, tb, gen, talking=False):
        times = [ta + (tb - ta) * k / 3 for k in range(4)]
        imgs = [self.frame(x) for x in times]
        if any(im is None for im in imgs) or getattr(self, "seek_gen", 0) != gen:
            return
        strip = ae.jpg(strip_of(imgs), 1536)
        r = backends.vlm(self.model, EVENT_PROMPT.format(n=4, gap=(tb - ta) / 3), [strip], max_tokens=70)
        m = re.search(r"\{.*\}", r, re.S)
        ans = json.loads(m.group(0)) if m else {}
        text, kind = str(ans.get("event") or "").strip().strip('"'), str(ans.get("kind") or "none")
        stats = self.__dict__.setdefault("event_stats", {"looked": 0, "found": 0, "confirmed": 0})
        stats["looked"] += 1
        if not text or kind == "none" or len(text.split()) > 16:
            return
        if FRAME_MOVE.search(text):
            stats["camera"] = stats.get("camera", 0) + 1
            return self.note(f"event not kept (the frame or the camera, not the film): {text}")
        stats["found"] += 1
        if talking and kind == "emotion" and not CLEAR_EMOTION.search(text):
            stats["talking"] = stats.get("talking", 0) + 1
            return self.note(f"event not kept (a face while talking): {text}")
        # checked on other frames of the same stretch (half a step later), as a choice against "only talking": a
        # yes to the same picture was too easy
        later = [self.frame(x + (tb - ta) / 6) for x in times]
        check = ae.jpg(strip_of(later), 1536) if all(im is not None for im in later) else strip
        ab = backends.vlm(self.model, EVENT_CHECK.format(text=text), [check], max_tokens=4)
        if not re.match(r"\W*A\b", ab.strip(), re.I):
            return self.note(f"event not confirmed ({ae_fmt(ta)}–{ae_fmt(tb)}): {text}")
        stats["confirmed"] += 1
        text = no_job(no_absent(no_direction(text[:1].upper() + text[1:])))
        t0 = round(times[1], 2)                       # it happens between the first and the last: told from there
        dets = [self.detect(imgs[0]), self.detect(imgs[-1])]
        ev = {"frames": [round(x, 1) for x in times], "looks": [text], "event": kind,
              "people_seen": [len(d.get("people", [])) for d in dets],
              "checks": [f"event across {len(times)} frames of one shot", "confirmed on the same frames"]}
        text = self.name_line(text, t0, self.frames.get(int(tb)), dets, text, text, ev)
        if self.misread(text, t0) or dg.similar(text, self.last_text, self.L["unit"]) > 0.6:
            return self.note(f"event already told: {text}")
        self.note(f"event in the shot ({kind}, {ae_fmt(ta)}–{ae_fmt(tb)}): {text}")
        self.add_line(text, t0, shot, imgs[1], ev, importance=3)   # the story pass ranks it (4+: over dialogue)
        self.schedule()

    def place_memory(self, t0, img0, n, shot):
        """Places seen with people in them (the last 15 minutes): when the same place comes back empty (the last
        scenes of a film: from people to no one), what changed is told."""
        h = rd.dct_hash(img0)
        places = self.__dict__.setdefault("place_refs", [])
        places[:] = [p for p in places if t0 - p["t"] <= 900]
        if n > 0:
            places.append({"hash": h, "t": t0, "n": n, "jpg": ae.jpg(img0, 480)})
            return
        old = [p for p in places if rd.hamming(h, p["hash"]) <= rd.RETURN_BITS and t0 - p["t"] >= 5]
        if not old:
            return
        best = dict(min(old, key=lambda p: rd.hamming(h, p["hash"])))
        places[:] = [p for p in places if rd.hamming(h, p["hash"]) > rd.RETURN_BITS]   # once per place
        self.event_submit(t0, self.place_look, best, t0, img0, shot)

    def place_look(self, p, t0, img0, shot):
        try:
            before = cv2.imdecode(np.frombuffer(p["jpg"], np.uint8), cv2.IMREAD_COLOR)
            strip = ae.jpg(strip_of([before, img0]), 1280)
            r = backends.vlm(self.model, PLACE_PROMPT.format(then=ae_fmt(p["t"]), now=ae_fmt(t0)), [strip], max_tokens=60)
            m = re.search(r"\{.*\}", r, re.S)
            text = str((json.loads(m.group(0)) if m else {}).get("event") or "").strip().strip('"')
            if len(text.split()) < 3 or len(text.split()) > 16:   # "empty": nothing changed
                return
            ab = backends.vlm(self.model, PLACE_CHECK.format(text=text), [strip], max_tokens=4)
            if not re.match(r"\W*A\b", ab.strip(), re.I):
                return self.note(f"place change not confirmed ({ae_fmt(p['t'])} → {ae_fmt(t0)}): {text}")
            text = no_job(no_absent(no_direction(text[:1].upper() + text[1:])))
            ev = {"frames": [round(p["t"], 1), round(t0, 1)], "looks": [text], "event": "empty",
                  "people_seen": [p["n"], 0], "checks": [f"the same place with {p['n']} people at {ae_fmt(p['t'])}",
                                                         "confirmed on the same pictures"]}
            self.note(f"place left empty ({ae_fmt(p['t'])} → {ae_fmt(t0)}): {text}")
            self.add_line(text, round(t0, 2), shot, img0, ev, importance=3)
            self.schedule()
        except Exception as e:
            self.note(f"place change error: {e}")
        finally:
            self.event_waiting.discard(t0)

    def name_line(self, text, t0, f1, dets, a, b, ev):
        """Characters known on screen: name the mentions only they fit (a face; else clothes of someone in the
        scene or of a main character), with why kept in the evidence."""
        here = set(self.frames.get(int(t0), {}).get("people", [])) | set((f1 or {}).get("people", []))
        labels = {k: self.cast.label(k, short=False) for k in here if self.cast.label(k, short=False)}
        learned = {}
        named = name_people(text, labels, aliases=self.cast.aliases, learn=learned) if labels else text
        named_by = "a face on screen" if named != text else None
        if LOOSE_NAMES and named == text and len(labels) == 1 and all(len(d["people"]) <= 1 for d in dets):
            # one person in both pictures and it is their face: described in other words than their label
            named = name_people(text, labels, aliases=self.cast.aliases, learn=learned, loose=True)
        for k, ws in learned.items():         # their face was there: the words this caption used are theirs too
            self.cast.aliases.setdefault(k, set()).update(ws)
        if named == text and not here and all(len(d["people"]) <= 1 for d in dets):
            # one person in both pictures and no face to recognise (a back, a profile, dim light): a mention
            # that fits one labelled character of this scene (±10 s) by two words or more is them. Gender
            # alone named the sick 小美 (eyes closed, no face found) 阿珠, the only woman labelled nearby
            #: with no such evidence it stays "a woman" ("他")
            scene = set().union(*[set(self.frames.get(int(t0) + d, {}).get("people", [])) for d in range(-10, 11)])
            near = {k: self.cast.label(k, short=False) for k in scene if self.cast.label(k, short=False)}
            named = name_people(text, near, min_words=2, aliases=self.cast.aliases) if near else text
            named_by = named_by or ("no face: clothes of someone in the scene" if named != text else None)
        if named == text:                     # no face seen: the main characters, by clothes or features,
            everyone = {p["id"]: p["label"] for p in self.cast.people if p.get("label")}   # 2 words at least
            named = name_people(text, everyone, min_words=2, aliases=self.cast.aliases) if everyone else text
            named_by = named_by or ("no face: clothes of a main character" if named != text else None)
        if named != text:
            ev["named_by"] = named_by
            self.note(f"named ({named_by}): {text} → {named}")
        elif here:
            self.note(f"not named (on screen {sorted(here)}, labels {list(labels.values())}): {text}")
        text = self.apply_names(named)
        text = fix_gender(text, a, b, labels, dets)
        return text

    def add_line(self, text, t0, shot, img0, ev, key=False, **extra):
        """A checked line joins the list to be placed (and the film memory)."""
        ready = self.now()
        with LINE_LOCK:
            k = len(self.lines) + 1
            self.hists[k] = ae.ghist(img0)
            quotes = len(writing_of(text)) >= 3   # a banner's words read in the look: as important as screen text
            line = {"id": k, "text": text, "key": key or bool(KEY_ACTION.search(text)) or quotes,
                    "recap": False, "seen": round(t0, 2), "ready": round(ready, 2),
                    "latency": round(ready - t0, 2), "shot": shot, "say_at": None, "state": "waiting",
                    "evidence": ev, **({"importance": 4} if quotes else {}), **extra}
            self.lines.append(line)
        self.note(f"line ready {'%.1f s before' % (t0 - ready) if ready < t0 else '%.1f s after' % (ready - t0)} "
                  f"its moment: {text}")
        return line

    def cross_check(self, a, b, img0, img1, dets, why):
        """The two looks worded things differently ('a drone' / 'a flying machine'), or one named something the
        detector has no word for. Ask the model whether each caption is true of the OTHER frame: a caption that the
        other look confirms is kept (shorter first). Person, object, vague and on-screen-text rules still apply."""
        for cap, other in sorted(((a, img1), (b, img0)), key=lambda c: len(c[0])):
            t, w = ae.caption_check(cap, cap, dets, self.L, self.lang)
            if not t:
                continue
            # each object the other look did not name is asked about on its own: a model agrees to a whole
            # sentence too easily, much less to "is there a candle?"
            other_cap = b if cap is a else a
            unconfirmed = [x for x in things(t) if stem(x) not in words_of(other_cap)][:3]
            failed = [x for x in unconfirmed if not self.sees(x, other)]
            if failed:
                self.note(f"other frame shows no {', '.join(failed)}: {t}")
                continue
            yes = backends.vlm(self.model, self.L["verify_prompt"].format(text=t), [ae.jpg(other)], max_tokens=5)
            if re.search(self.L["verify_yes"], yes, re.I):
                self.note(f"confirmed by the other frame: {t}")
                return t, ""
        return None, why + "; the other frame did not confirm either"

    def interaction(self, img0, img1, dets):
        """Two or more people in both frames: crop around the two largest, ask who does what to whom on each frame
        independently. Kept only if both frames name the same actor and target (not reversed); if the verbs differ,
        the second frame chooses between the two sentences. A feature of the actor ('with a robotic arm') must be
        seen again on its own, or is left out. Returns (sentence, '') or (None, why) / (None, '') if no interaction."""
        ppl = [sorted(d["people"], key=lambda p: -(p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]))[:2]
               for d in dets]
        if any(len(p) < 2 for p in ppl):
            return None, ""
        H, W = img0.shape[:2]
        xs = [v for p in ppl[0] for v in (p["box"][0], p["box"][2])]; ys = [v for p in ppl[0] for v in (p["box"][1], p["box"][3])]
        mx, my = 0.12 * (max(xs) - min(xs)), 0.08 * (max(ys) - min(ys))
        x0, x1 = int(max(0, min(xs) - mx)), int(min(W, max(xs) + mx))
        y0, y1 = int(max(0, min(ys) - my)), int(min(H, max(ys) + my))
        crops = [im[y0:y1, x0:x1] for im in (img0, img1)]
        if min(c.size for c in crops) == 0:
            return None, ""
        res = []
        for c in crops:
            r = backends.vlm(self.model, INTERACT_PROMPT, [ae.jpg(c, 768)], max_tokens=80)
            m = re.search(r"\{.*\}", r, re.S)
            try:
                res.append(json.loads(m.group(0)) if m else {})
            except ValueError:
                res.append({})
        if not all(r.get("interaction") for r in res):
            return None, ("only one frame sees an interaction" if any(r.get("interaction") for r in res) else "")
        (a, b) = res
        if not (who(a.get("actor")) and who(a.get("target"))):
            return None, "actor or target unclear"
        if who(a.get("actor")) != who(b.get("actor")) or who(a.get("target")) != who(b.get("target")):
            return None, f"frames disagree on who does it: {a} / {b}"
        sent = lambda r: f"{r['actor']} {r['action']} {r['target']}".strip()
        sa, sb = sent(a), sent(b)
        if words_of(a.get("action", "")) & words_of(b.get("action", "")):
            pick = a if len(sa) <= len(sb) else b
        else:
            r = backends.vlm(self.model, CHOOSE_PROMPT.format(a=sa, b=sb), [ae.jpg(crops[1], 768)], max_tokens=3)
            choice = r.strip().upper()[:1]
            if choice not in "AB" or not choice:
                return None, f"the second frame could not choose: {sa} / {sb}"
            pick = a if choice == "A" else b
        actor = pick["actor"]
        feats = things(actor)
        if feats and not all(self.sees(f, crops[1]) for f in feats):
            actor = re.sub(r"^(\w+ \w+).*", r"\1", actor)   # 'a woman with a robotic arm' -> 'a woman'
        target = pick["target"]
        if who(target) and re.search(rf"\b{who(target)}\b", pick["action"], re.I):
            target = ""                               # the action already says to whom ("holds a man's arm")
        text = f"{actor} {pick['action']} {target}".strip().rstrip(".") + "."
        text = text[:1].upper() + text[1:]
        checked, why = ae.caption_check(text, text, dets, dict(self.L, caption_max=18), self.lang)
        if not checked:
            return None, why
        self.note(f"interaction: {checked}")
        return checked, ""

    def still_check(self, text, shot, t0, img0):
        """STILL_CHECK: frames a few seconds on in the same shot; a vehicle that moves there gets the model's line."""
        # the frames ahead, as received (the scout sends them well before they are analysed): never waiting for the
        # analysis to get there, which waits for this worker (a 20-s stall at every such line)
        deadline = time.time() + 3
        while self.frame(t0 + STILL_AHEAD[-1]) is None and time.time() < deadline:
            time.sleep(0.2)
        imgs = [img0]
        for d in STILL_AHEAD:
            # whether it is still the same shot, the model sees for itself (STILL_PROMPT): by colour, a van driving off
            # into the dark looked like a cut, even frame to frame, and the frames that showed it were never looked at
            im = self.frame(t0 + d)
            if im is None:
                break
            imgs.append(im)
        if len(imgs) < 3:
            self.note(f"still check: only {len(imgs)} frames of the shot ahead: {text}")
            return text
        try:
            r = backends.vlm(self.model, STILL_PROMPT.format(n=len(imgs), text=text), [ae.jpg(im, 768) for im in imgs],
                             max_tokens=60)
            d = json.loads(re.search(r"\{.*\}", r, re.S).group(0))
        except Exception as e:
            self.note(f"still check: no answer ({e})")
            return text
        fix = str(d.get("fix") or "").strip().strip('"')
        if d.get("moves") is True and fix and len(fix.split()) <= 14:
            self.note(f"still check: {text} → {fix}")
            return fix[:1].upper() + fix[1:]
        self.note(f"still check ({len(imgs)} frames): stays: {text}")
        return text

    def count_check(self, text, img0, img1, rescue=False):
        """COUNT_CHECK: the group a line names ("a woman and two children"), counted again on both frames."""
        ms = list(GROUP.finditer(text))
        said = {"men": 0, "women": 0, "children": 0}
        for m in ms:
            said[WHO_KIND[m.group(2).lower()]] += NUM[m.group(1).lower()]
        if sum(said.values()) < 2 or not ms:
            return text                               # one person: nothing to miscount
        gap = text[ms[0].start():ms[-1].end()]
        if len(ms) > 1 and re.search(r"[.;]|\b(?:while|as|to|toward|towards|with|at|near)\b", re.sub(
                r"\b(?:and|,)\b", "", text[ms[0].end():ms[-1].start()])):
            return text                               # the people are in different parts of the sentence
        counts = []
        for im in (img0, img1):
            try:
                r = backends.vlm(self.model, COUNT_PROMPT, [ae.jpg(im, 1024)], max_tokens=40)
                d = json.loads(re.search(r"\{.*\}", r, re.S).group(0))
                counts.append(None if d.get("unclear") else {k: int(d.get(k) or 0) for k in ("men", "women", "children")})
            except Exception:
                counts.append(None)
        if None in counts:
            return text
        n = sum(said.values())
        if rescue and any(sum(c.values()) != n for c in counts) and all(sum(c.values()) >= 2 for c in counts):
            # a line the two looks disputed, and the frames do not even agree how many (3 / 2):
            # what is sure is that people do it
            out = text[:ms[0].start()] + "people" + text[ms[-1].end():]
            out = re.sub(r"^\W*(?:the\s+)?people", "People", out, flags=re.I)
            self.note(f"count check (how many is not sure: {counts[0]} / {counts[1]}): {text} → {out}")
            return out
        if counts[0] == said and counts[1] == said or any(sum(c.values()) != n for c in counts):
            self.note(f"count check kept ({counts[0]} / {counts[1]}): {text}")
            return text                               # right; or more people counted (others behind them): kept
        # who they are is sure only when both frames see the same people: otherwise just how many ("a woman and two
        # children" in a test film were two women and a child: "three people run to a van" is what is sure)
        new, why = f"{NUM_WORD.get(n, str(n))} people", "who is not sure"   # how many, without who
        out = text[:ms[0].start()] + new + text[ms[-1].end():]
        out = out[:1].upper() + out[1:]
        self.note(f"count check ({why}: {counts[0]} / {counts[1]}): {text} → {out}")
        return out

    def sequence_check(self, text, shot, t0, img0, t1, img1):
        """The line against the frames of its shot in order (one just before, the two looked at): (text or a fix
        from the frames, why). Kept as it was if the check gives no clear answer."""
        before = sorted(k for k in list(self.imgs) if t0 - 1.0 <= k <= t0 - 0.3
                        and self.frames.get(int(k), {}).get("shot") == shot)
        imgs = ([self.imgs[before[0]]] if before and before[0] in self.imgs else []) + [img0, img1]
        gap = (t1 - t0) if len(imgs) == 2 else (t1 - before[0]) / 2
        try:
            r = backends.vlm(self.model, SEQ_PROMPT.format(n=len(imgs), gap=gap, text=text),
                             [ae.jpg(strip_of(imgs), 1536)], max_tokens=60)
            m = re.search(r"\{.*\}", r, re.S)
            ans = json.loads(m.group(0)) if m else {}
        except Exception as e:
            self.note(f"sequence check error: {e}")
            return text, ""
        if ans.get("right") is not False:
            return text, ""
        fix = str(ans.get("fix") or "").strip().strip('"')
        if not fix or re.match(r"\W*unclear\b", fix, re.I):
            return None, "too dark or unclear across the frames"
        if len(fix.split()) > 14:
            return None, f"sequence check: wrong, and its fix too long: {fix}"
        self.note(f"sequence check: {text} → {fix}")
        return fix[:1].upper() + fix[1:], ""

    def analysed_to(self):
        """How far the film is analysed: the pictures, and the text on screen too. Its checks queue behind the
        pictures (several looks each), and were not done when Loading ended: the wall at 24:21 and the court notice
        in a test film were read only later, so neither was in the prepared lines nor in the cache."""
        w = list(self.text_waiting) + list(getattr(self, "event_waiting", ()))
        return min([self.cursor] + [t - 0.5 for t in w]) if w else self.cursor

    def screen_text_shot(self, shot, t0, img0):
        try:
            self._screen_text_shot(shot, t0, img0)
        finally:
            self.text_waiting.discard(t0)

    def _screen_text_shot(self, shot, t0, img0):
        """The second look for screen text: a frame about a second later in the same shot. Taken from the decoded
        frames if still there, else decoded again (a busy opening can leave this task waiting for a while)."""
        deadline = time.time() + 20
        while self.cursor < t0 + CHECK_GAP - 0.01 and time.time() < deadline:
            time.sleep(0.1)
        img1 = None
        for t1 in (t0 + CHECK_GAP, t0 + 0.5, t0 + 1.5):
            f1 = self.frames.get(int(t1))
            if f1 and f1["shot"] != shot:
                continue
            later = [k for k in list(self.imgs) if abs(k - t1) <= 0.3]
            img1 = self.imgs.get(later[0]) if later else self.frame(t1)
            if img1 is not None:
                break
        if img1 is None:
            return self.text_note(t0, "no second frame in the same shot")
        self.screen_text(t0, img0, img1, shot)

    def fix_names(self, text):
        """A word one letter away from a name heard in the dialogue is that name (screen text in odd fonts)."""
        names = {n for n, _, _ in getattr(self, "mentions", [])} | {p["name"] for p in self.cast.people if p.get("name")}
        def fix(m):
            w = m.group(0)
            for n in names:
                if len(w) >= 4 and len(n) >= 4 and w.lower() != n.lower() and edits(w.lower(), n.lower()) <= 1:
                    return n.upper() if w.isupper() else n
            return w
        return re.sub(r"[A-Za-z]+", fix, text) if names else text

    def in_dialogue(self, text, t0, near=8.0):
        """The text is (most of) a caption line said around t0: a subtitle burned into the picture."""
        if CJK_ANY.search(text):
            zs = set(re.findall(r"[\u4e00-\u9fff]", text))
            caps = [c for c in getattr(self, "captions", []) if CJK_ANY.search(c["text"])]
            if caps:
                return any(abs(c["start"] - t0) <= near and len(zs & set(c["text"])) / len(zs) >= 0.6 for c in caps)
            if getattr(self, "captions", None):
                # captions in another language: the reader's own
                # SAID tells a subtitle; "someone is speaking" took every banner for one (0 of 27 kept, the 2:14
                # referendum banner lost)
                return False
            # no Chinese captions to compare with: Chinese read while someone is speaking is taken for a subtitle
            # burned into the picture
            return any(a - 0.5 <= t0 <= b + 0.5 for a, b in getattr(self, "speech", []))
        ws = {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2}
        if not ws:
            return False
        for c in getattr(self, "captions", []):
            if abs(c["start"] - t0) <= near:
                cw = set(re.findall(r"[a-z0-9']+", c["text"].lower()))
                if len(ws & cw) / len(ws) >= 0.6:
                    return True
        return False

    def heard_on_screen(self, t0, text):
        """A burned-in subtitle read off the picture: what is said then, for films without captions."""
        b = getattr(self, "burned", [])
        if b and b[-1]["text"] == text and t0 - b[-1]["end"] < 6:
            b[-1]["end"] = round(t0 + 2, 1)
        else:
            b.append({"start": round(t0, 1), "end": round(t0 + 2, 1), "text": text})
        self.burned = b

    def text_note(self, t0, msg):
        """Every screen-text decision, kept for the whole session (the general log keeps only the last 60)."""
        self.text_log = (getattr(self, "text_log", []) + [f"{t0:.1f}s {msg}"])[-4000:]

    def screen_text(self, t0, img0, img1, shot):
        """Text that is part of the film (time cards, titles, place names) is a line of its own, a key one: it is
        often the clue a blind viewer cannot get any other way. Kept only if the second look reads the same words."""
        try:
            if TEXT_GATE:
                last = getattr(self, "text_none", {}).get(shot)
                if last is not None and same_picture(last, img0):
                    self.text_gate = getattr(self, "text_gate", {"same": 0, "no marks": 0, "asked": 0})
                    self.text_gate["same"] += 1
                    return self.text_note(t0, "not asked: the same picture as this shot's last look (no text)")
                if not text_boxes(img0) and not text_boxes(img1):
                    self.text_gate = getattr(self, "text_gate", {"same": 0, "no marks": 0, "asked": 0})
                    self.text_gate["no marks"] += 1
                    return self.text_note(t0, "not asked: no text-like marks")
                self.text_gate = getattr(self, "text_gate", {"same": 0, "no marks": 0, "asked": 0})
                self.text_gate["asked"] += 1
            ans = backends.vlm(self.model, SCREEN_TEXT_PROMPT, [ae.jpg(img0, 768)], max_tokens=60)
            if DUMP_TEXT and screen_read(ans)[1]:     # development only (ocr_study.py): the frames text was read on
                dump_text_frame(getattr(self, "video_id", "video"), t0, img0, img1, ans)
            for k, x in screen_reads(ans):
                if k == "SAID" and not TIME_CARD.search(x):
                    self.heard_on_screen(t0, x)       # a subtitle beside a title card is dialogue all the same
            kind, a = screen_read(ans)
            if kind == "SAID" and a and not TIME_CARD.search(a):
                # a subtitle burned into the picture: not read out, kept as what is said (the story pass checks the
                # descriptions against it in films without captions); recorded just above
                return self.text_note(t0, f"subtitle, kept as dialogue: {a!r}")
            kind = "TITLE" if kind == "SAID" else kind
            if not a:
                self.text_none = {**getattr(self, "text_none", {}), shot: img0}   # the next look skips it if unchanged
            if not a or len(a.split()) > 8:
                return self.text_note(t0, f"none: {a[:40]!r}")
            if kind == "OTHER":
                # words that happen to be in the picture (a car's "Free", a bus board "臺北1620臺中"):
                # only title cards and what a character reads are said
                return self.text_note(t0, f"incidental, not said: {a!r}")
            # confirmed by the same words on another frame: a second later, else just before (a time card can be
            # gone a second later: "40 YEARS LATER" at 0:45 was read once and then lost to its fade-out)
            norm = lambda x: re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", x.lower().replace("台", "臺"))   # Chinese: by character
            tried, alt = [], None
            for img_b in (img1, *(self.frame(t0 + d) for d in (-0.5, -1.0, 0.5))):
                if img_b is None:
                    continue
                ans_b = screen_reads(backends.vlm(self.model, SCREEN_TEXT_PROMPT, [ae.jpg(img_b, 768)], max_tokens=60))
                same = [x for k, x in ans_b if k in ("TITLE", "READ") and same_text(norm(a), norm(x))]
                b = same[0] if same else screen_read("\n".join(f"{k}: {x}" for k, x in ans_b))[1]
                tried.append(b)
                if same:
                    alt = same[0]
                    break
                boxes = text_boxes(img_b)
                if boxes:
                    # the whole frame read it differently: its text regions, enlarged (small writing is the usual
                    # reason two reads disagree)
                    ans_c = screen_reads(backends.vlm(self.model, SCREEN_TEXT_PROMPT, [ae.jpg(text_crop(img_b, boxes), 1024)],
                                                      max_tokens=60))
                    same = [x for k, x in ans_c if k in ("TITLE", "READ") and same_text(norm(a), norm(x))]
                    tried.append("crop: " + (same[0] if same else screen_read("\n".join(f"{k}: {x}" for k, x in ans_c))[1]))
                    if same:
                        alt = same[0]
                        self.text_note(t0, "confirmed on the enlarged text region")
                        break
                if CJK_ANY.search(a) and len(norm(a)) >= 3 and sorted(norm(a)) == sorted(norm(b)):
                    # the same characters in another order: painted in a block ("欠債 / 還錢" read "債錢欠還",
                    # a test film). Asked once for the reading order; said only if it keeps the same characters
                    c = backends.vlm(self.model, ORDER_PROMPT.format(chars="".join(sorted(norm(a)))),
                                     [ae.jpg(img0, 1024)], max_tokens=24).strip().strip('"')
                    tried.append(c)
                    if sorted(norm(c)) == sorted(norm(a)):
                        a = c
                        break
            else:
                self.text_note(t0, f"not confirmed: {a!r} / {tried!r}")
                return self.note(f"screen text not confirmed: {a!r} / {tried!r}")
            if alt and norm(alt) != norm(a):
                a = self.text_tiebreak(t0, img0, [a, alt], norm)
            toks = re.findall(r"[A-Za-z]+", a)
            if re.search(r"[a-z][A-Z]", a) or (len(toks) >= 3 and len(set(t.lower() for t in toks)) < len(toks)):
                # letters that are no words ("AaBBC AaBBC aabbcc", a blurred page)
                return self.text_note(t0, f"not words: {a!r}")
            if not CJK_ANY.search(a) and not re.search(r"[A-Za-z]{3,}", a):
                # a plate, a room or bus number ("1173E8", "6F22", "1607"): nothing a viewer can follow
                return self.text_note(t0, f"a code, not words: {a!r}")
            if not CJK_ANY.search(a) and len(a.split()) <= 2 and not TIME_CARD.search(a) and backends.vlm(
                    self.model, BRAND_PROMPT.format(text=a), [ae.jpg(img0, 768)], max_tokens=4).strip().upper().startswith("YES"):
                # a word or two on a product: a brand ("ASUS" on a laptop lid), not for the viewer
                return self.text_note(t0, f"a brand or logo: {a!r}")
            low = text_boxes(img0)
            if kind == "TITLE" and CJK_ANY.search(a) and not TIME_CARD.search(a) and low and \
                    all(y >= 0.72 * img0.shape[0] for x, y, w, h in low):
                # Chinese writing only in the bottom strip: a subtitle or a name caption ("親睦敦專員鄰", 3:22), not a card
                self.heard_on_screen(t0, a)
                return self.text_note(t0, f"in the subtitle strip, not screen text: {a!r}")
            if self.in_dialogue(a, t0) and not (kind == "TITLE" and TIME_CARD.search(a)):   # a burned-in subtitle
                self.heard_on_screen(t0, a)
                return self.text_note(t0, f"subtitle (said in the dialogue), not screen text: {a!r}")
            a = self.fix_names(a)                     # "CELA" / "GELA" -> "CELIA", a name heard in the dialogue
            if kind == "READ" and CJK_ANY.search(a) and 3 <= len(norm(a)) <= 8 and not PLACE_NAME.search(a):
                # characters painted in a block come back in any order ("債欠還錢" for 欠債還錢):
                # put in the order of a common phrase, if there is one, with exactly the same characters
                c = backends.vlm(self.model, PHRASE_PROMPT.format(text=a), [], max_tokens=24).strip().strip('"「」')
                if c != a and sorted(norm(c)) == sorted(norm(a)):
                    self.text_note(t0, f"order: {a!r} -> {c!r}")
                    a = c
            with TEXT_LOCK:                           # the same card read again (another look, the other worker): once
                kept = getattr(self, "texts_kept", {})
                key = "".join(norm(a))
                if any(abs(t0 - t) < 15 for t in kept.get(key, [])):
                    return
                self.texts_kept = {**kept, key: kept.get(key, []) + [t0]}
            if self.text_vote(a, t0, norm):
                return
            text = f"On screen: {a.rstrip('.')}."
            if kind == "READ":
                # a message on a wall is part of the place: said with where and how it is written ("Written in red
                # paint on a wall: 欠債還錢.", not a bare "On screen: 欠債還錢.", a test film, the listener asked)
                w = backends.vlm(self.model, WHERE_PROMPT.format(text=a), [ae.jpg(img0, 768)], max_tokens=20)
                w = re.sub(r"^\W*written\s+", "", w.strip().strip('".'), flags=re.I)
                if SUBTITLE_PLACE.search(w):          # a subtitle at the bottom of the picture (3:22, "親睦敦專員鄰")
                    self.heard_on_screen(t0, a)
                    return self.text_note(t0, f"a subtitle ({w!r}), not screen text: {a!r}")
                if re.match(r"(?:in|on)\s", w, re.I) and len(w.split()) <= 12 and "unclear" not in w.lower():
                    text = f"Written {w[0].lower()}{w[1:]}: {a.rstrip('.')}."
                self.text_note(t0, f"where: {w!r}")
            with LINE_LOCK:
                k = len(self.lines) + 1
                self.hists[k] = ae.ghist(img0)
                self.lines.append({"id": k, "text": text, "key": True, "recap": False, "seen": round(t0, 2),
                                   "ready": round(self.now(), 2), "latency": 0, "shot": shot, "say_at": None,
                                   "state": "waiting", "screen_text": True, "card": True,    # true for a while
                                   "evidence": {"frames": [round(t0, 1)], "checks": ["the same words read on a second frame"],
                                                "reads": [a] + ([alt] if alt and alt != a else [])},
                                   "writing": a,
                                   # a jump in time ("16年後"): said as it is shown (TIME_NOW), the most important
                                   "time_card": bool(TIME_CARD.search(a)), "importance": 5 if TIME_CARD.search(a) else 4})
            # the picture's own line about the same thing says less ("A notice is posted on a surface." beside the
            # court notice it is): it gives way, unless it is about to be spoken
            with LINE_LOCK:
                for o in self.lines:
                    if (not o.get("screen_text") and abs(o["seen"] - t0) <= 4 and WRITTEN_THING.search(o.get("text") or "")
                            and str(o.get("state", "")) in ("waiting", "scheduled")
                            and (o.get("say_at") is None or o["say_at"] > self.now() + 3)):
                        o["state"], o["say_at"] = "dropped: the text on screen says it", None
            self.note(f"screen text: {text}")
            self.text_note(t0, f"kept: {text}")
            self.schedule()
        except Exception as e:
            self.note(f"screen text error: {e}")
            self.text_note(t0, f"error: {e}")

    def scene_place(self, scene, img0, img1):
        """The kind of place a scene is in, from two looks that must agree (PLACE_OPEN asked openly, twice). Kept in
        self.places[scene] for the header of the scene's first line ("A temple."); unclear or disagreeing: None."""
        try:
            r0, r1 = (backends.vlm(self.model, PLACE_OPEN, [ae.jpg(im)], max_tokens=10).strip().strip(".").lower()
                      for im in (img0, img1))
            heads = lambda r: {stem(w.lower()) for w in re.findall(r"(?:%s)" % PLACES, r, re.I)} | \
                {stem(w.lower()) for w in OUTDOOR.findall(r)}
            common = heads(r0) & heads(r1)
            place = None
            if common and "unclear" not in r0 + r1 and len(r0.split()) <= 4:
                place = re.sub(r"^(a|an|the)\s+", "", re.sub(r"[^a-z' -]", "", r0)).strip() or None
            if not hasattr(self, "places"):
                self.places = {}
            self.places[scene] = place
            if place:
                self.place_found(f"{'An' if place[0] in 'aeiou' else 'A'} {place}.")
            self.note(f"scene {scene}: {place or 'place unclear'} ({r0!r} / {r1!r})")
            self.schedule()
        except Exception as e:
            self.note(f"scene place error: {e}")

    def place_found(self, head):
        """A scene header is about to be used (ext_server translates it here)."""

    def check_place(self, text, img):
        """A setting named in a caption ('in a dim ship cabin') must be named again, unprompted, on the other frame
        (PLACE_OPEN). Otherwise it becomes 'indoors' / 'outdoors' (from that answer), or goes."""
        if not DESCRIBE_SETTING:
            return self.cut_setting(text)
        m = PLACE_PHRASE.search(text)
        if not m:
            return text
        claim = re.sub(r"^,?\s*(in|inside|on|at|aboard|within|outside|on top of)\s+", "", m.group(0).strip(), flags=re.I)
        heads = {stem(w.lower()) for w in re.findall(r"(?:%s)" % PLACES, claim, re.I)}
        r = backends.vlm(self.model, PLACE_OPEN, [ae.jpg(img)], max_tokens=10).strip()
        seen = {stem(w) for w in re.findall(r"[a-z]+", r.lower())}
        if heads & seen:                              # the place it names on its own is the caption's: kept
            return text
        safe = None if re.search(r"unclear", r, re.I) else "outdoors" if OUTDOOR.search(r) else "indoors" if r else None
        lead = m.start() == 0 or text[:m.start()].strip() == ""
        if safe:
            new = text[:m.start()] + ((safe.capitalize() + ",") if lead else (" " + safe)) + text[m.end():]
        else:
            new = text[:m.start()] + text[m.end():]
        new = re.sub(r",\s*,", ",", re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", new))).strip(" ,")
        new = re.sub(r"^,\s*", "", new)
        new = new[:1].upper() + new[1:]
        if not new.endswith("."):
            new += "."
        self.note(f"place not confirmed ({claim} → {safe or 'removed'}, model said {r!r}): {text} → {new}")
        return new if len(new.split()) >= 4 else None

    def cut_setting(self, text):
        """The line without where it is: place phrases ("in a ship cabin", "near canal-side buildings"), setting
        phrases ("in a dim, industrial setting", "in dim light") and a bare "outdoors". None if too little is left."""
        if ONLY_PLACE.match(text):
            self.note(f"setting cut: {text} → (the whole line is the place)")
            return None
        new = text
        for rx in (WALL_PHRASE, PLACE_PHRASE_ANY, SETTING_PHRASE, BARE_SETTING):
            new = rx.sub("", new)
        if new == text:
            return text
        if STILL_ONLY.match(new):                     # "A man stands." is all that was left: it says nothing
            self.note(f"setting cut: {text} → (nothing left but someone standing)")
            return None
        new = re.sub(r",\s*,", ",", re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", new))).strip(" ,")
        new = re.sub(r"^,\s*", "", new).rstrip(",;: ")
        new = re.sub(r"\b(?:and|with|while)\s*\.?$", "", new).rstrip(",;: ")
        new = new[:1].upper() + new[1:]
        if not new.endswith("."):
            new += "."
        self.note(f"setting cut: {text} → {new}")
        return new if len(new.split()) >= 3 else None

    def sees(self, thing, img):
        """One object, one picture, no other words to lean on."""
        r = backends.vlm(self.model, OBJ_PROMPT.format(thing=thing), [ae.jpg(img)], max_tokens=3)
        return bool(re.match(r"\W*yes", r, re.I))

    def schedule(self):
        """Give each waiting line the first known silence that can hold it, while its picture still holds."""
        if self.ahead <= 0:
            return
        with self.sched_lock:
            self._schedule()

    def _schedule(self):
        """Most important lines first (the story pass ranks them; unranked = 3), then in film order. A line may take
        the place of a less important one that is not about to be spoken; that one is placed again if it can be.
        Learned from professional describers: a line too long for any one silence is said in two parts over two silences
        close together; an important line that still finds no place may be said over quiet speech (the player lowers
        the film's sound while it speaks); the first line said in a new place begins with the place."""
        now, known = self.now(), self.vad_until - EDGE
        imp = lambda l: l.get("importance", 3)
        by_id = {l["id"]: l for l in self.lines}
        for p in [x for x in self.lines if x.get("part_of") and x["say_at"] is None and x["state"] == "waiting"]:
            # a part sent back to be placed again (a translation too long for its slot, another language): the
            # line comes back whole, to be placed (or cut) afresh, never half of it
            whole = by_id.get(p["part_of"])
            if whole is None or str(whole.get("state")) == "waiting":
                continue
            for q in self.lines:
                if q.get("part_of") == whole["id"] and (q["say_at"] is None or q["say_at"] > now + 1):
                    q["say_at"], q["state"] = None, "dropped: its line is placed again whole"
            whole["say_at"], whole["state"] = None, "waiting"
        busy = [(l["say_at"], l["say_at"] + l["dur"], l) for l in self.lines if l["say_at"] is not None]
        for l in self.lines:
            l.setdefault("dur", round(len(l["text"].split()) / self.wps + VOICE_START, 2))
        queue = sorted((l for l in self.lines if l["say_at"] is None and l["state"] == "waiting"),
                       key=lambda l: (-imp(l), l["seen"]))
        loud = None
        while queue:
            l = queue.pop(0)
            if l["say_at"] is not None or l["state"] != "waiting":
                continue
            l.pop("head", None); l.pop("over_quiet", None)    # placed afresh: header and quiet flag decided again
            # what matters is worth telling a little late: a key action or text on screen up to KEY_STALE, a line the
            # story pass ranked important up to IMPORTANT_STALE (later, the picture has usually moved on)
            stale = (CARD_STALE if l.get("card") else KEY_STALE if l["key"] else IMPORTANT_STALE if imp(l) >= 4
                     else STALE)          # a test film "16年後" came during a voice-over with no silence for 40 s
            first = by_id.get(l.get("prev_part"))
            if first is not None:                     # a second part follows its first part closely, or not at all
                if first["say_at"] is None:
                    continue
                lo = first["say_at"] + first["dur"] + 0.3
                hi = min(lo + PART_GAP, known)
                heard = known >= lo + PART_GAP
            else:
                if now > l["seen"] + stale:
                    l["state"] = "too late: no silence in time"; continue
                lo, hi = max(l["seen"], now + 0.3), min(l["seen"] + stale, known)   # never before its picture is up
                heard = known >= l["seen"] + stale    # every silence it could have is known: nothing better will come
                if l.get("time_card") or l.get("screen_text"):   # "16年後" was said 16 s late;
                    # text on screen is told while it is shown: "a title" was said a minute later, "福" 13 s late
                    hi, heard = min(l["seen"] + TIME_NOW, known), known >= l["seen"] + TIME_NOW
            # text on screen is told at the first silence even once its shot is over (a painted wall seen for a
            # second, a test film, waited 24 s for a silence in the same shot); a description waits for its picture
            pic = first is None and not l.get("screen_text")
            # the "always" test mode (the panel's When to describe): every line at its moment, over the dialogue
            spot = self.find_spot(l, lo, hi, known, now, busy, [] if self.say_over_all else self.speech, picture=pic)
            if spot and self.say_over_all:
                l["over_quiet"] = True
            if spot is None and heard and first is None and not l.get("next_part"):
                if self.place_in_parts(l, lo, hi, known, now, busy):
                    continue
            if spot is None and heard and (l["key"] or imp(l) >= 4):
                loud = self.loud_speech() if loud is None else loud
                if loud is not self.speech:
                    spot = self.find_spot(l, lo, hi, known, now, busy, loud, picture=pic)
                    if spot:
                        l["over_quiet"] = True
                        self.note(f"said over quiet speech (no silence for an important line): {l['text']}")
            if spot is None and heard and imp(l) >= OVER_DIALOGUE and self.crowd_at(l["seen"]):
                # a group on screen, many people talking in quick turns: the words are the scene's sound and the
                # picture carries it: said over that talk, not other talk
                talk = [(a, b) for a, b in self.speech if not self.crowd_at((a + b) / 2)]
                spot = self.find_spot(l, lo, hi, known, now, busy, talk, picture=pic)
                if spot:
                    l["over_quiet"] = l["over_crowd"] = True
                    self.note(f"said over a group's talk: {l['text']}")
            if spot is None and heard and (l.get("time_card") or l.get("screen_text")):   # no silence at once: over
                spot = self.find_spot(l, lo, hi, known, now, busy, [], picture=False)      # the dialogue, as shown
                if spot:
                    l["over_quiet"] = True
                    self.note(f"text on screen said over the dialogue, as it is shown: {l['text']}")
            if spot is None and heard and (l.get("merged") or l.get("must") or imp(l) >= MUST_SAY):
                # several looks told this one thing (merged by the story pass): it is said, a little over the
                # dialogue if need be (each piece of speech gives up OVERLAP_OK s at both ends; the film is turned down)
                loud = self.loud_speech() if loud is None else loud
                edged = [(a + OVERLAP_OK, b - OVERLAP_OK) for a, b in loud if b - a > 2 * OVERLAP_OK]
                # its picture: the several shots it was merged from, so not only the one it was first seen in
                spot = self.find_spot(l, lo, hi, known, now, busy, edged, picture=False)
                if spot is None and (l.get("must") or imp(l) >= MUST_SAY):
                    # the plot turns on it (rank 5) or the rescue pass kept it: over the dialogue, at its moment
                    spot = self.find_spot(l, lo, hi, known, now, busy, [], picture=False)
                if spot:
                    l["over_quiet"] = True
                    why = 'rescued' if l.get('must') else 'the plot turns on it' if imp(l) >= MUST_SAY else 'merged'
                    self.note(f"said over the dialogue ({why}): {l['text']}")
            if spot is None and heard and first is None and imp(l) >= OVER_DIALOGUE:
                # still no place: said over the dialogue while its picture is up (less important lines stay held)
                spot = self.find_spot(l, lo, hi, known, now, busy, [], picture=pic)
                if spot:
                    l["over_quiet"] = True
                    self.note(f"said over the dialogue (importance {imp(l)}, no pause in time): {l['text']}")
            if spot is None:
                if heard and not l.get("_unplaced_noted"):   # every silence it could have is known: say why, once
                    l["_unplaced_noted"] = True
                    gaps = [(round(a, 1), round(b, 1)) for a, b in self.silences(lo, known, self.speech) if a <= hi][:6]
                    self.note(f"not placed ({l['seen']:.0f}s, {self.say_dur(dict(l), l['text'], False) or '?'} s to say, "
                              f"silences {gaps or 'none'} from {lo:.1f} to {hi:.1f}): {l['text']}")
                continue
            start, recap = spot["start"], spot["recap"]
            for x in spot["clash"]:                   # less important lines give way and are placed again
                self.give_way(x[2], busy, queue, by_id)
            l.update(say=spot["say"], dur=spot["dur"], recap=recap, room=spot["room"], head=spot["head"])
            if spot["say_zh"] is not None:
                l["say_zh"] = spot["say_zh"]
            l["say_at"], l["state"] = round(start, 2), "scheduled (recap)" if recap else "scheduled"
            busy.append((start, start + l["dur"], l))
        self.scene_heads(now, busy)

    def give_way(self, o, busy, queue, by_id):
        """o is pushed away by a more important line and placed again. A line said in two parts comes back whole
        (both parts go): placed again part by part, the second part could find no room and half a sentence stay."""
        whole = by_id.get(o.get("part_of"))
        parts = [p for p in self.lines if whole is not None and p.get("part_of") == whole["id"]] or [o]
        for p in parts:
            busy[:] = [y for y in busy if y[2] is not p]
            if whole is not None:
                p["say_at"], p["state"] = None, "dropped: its line is placed again whole"
            elif p["say_at"] is not None:
                p["say_at"], p["state"] = None, "waiting"
                queue.append(p)
        if whole is not None:
            whole["say_at"], whole["state"] = None, "waiting"
            queue.append(whole)
        self.note(f"gives way to a more important line: {(whole or o)['text']}")

    def find_spot(self, l, lo, hi, known, now, busy, speech, picture=True):
        """The first silence (between the given dialogue) from lo that can hold the line, starting by hi:
        {start, dur, say, say_zh, head, recap, room (end of the silence), clash (lines it would push away)} or None.
        The first line of a new place is placed with the place before it ("A temple. ...")."""
        imp = lambda x: x.get("importance", 3)
        head = self.head_for(l) if picture else None
        # the dialogue the plot turns on ("少一票", the story pass's key_dialogue) is never talked over, whatever
        # the line: it is speech in every search, the over-the-dialogue ones too
        speech = list(speech) + list(getattr(self, "key_speech", []))
        for a, b in self.silences(lo, known, speech):
            if max(a, lo) > hi:
                break
            if b - a < MIN_GAP:
                continue
            # a silence may hold several lines one after another (describers chain short phrases through a long
            # pause): its start, and just after each line already placed in it
            starts = sorted({max(a, lo)} | {e + 0.3 for _, e, _ in busy if a <= e + 0.3 < b and e + 0.3 >= lo})
            for start in starts:
                if start > hi:
                    break
                recap = start - l["seen"] > STALE     # past its picture: told as what just happened
                say = f"{head} {l['text']}" if head else l["text"]   # as it is, late or not: no "Just now,"
                probe = dict(l, head=head)
                dur = self.say_dur(probe, say, recap)
                if dur is None and head:              # the header's translation is missing: without it
                    head, say, probe = None, l["text"], dict(l, head=None)
                    dur = self.say_dur(probe, say, recap)
                if dur is None:
                    return None                       # its spoken form is not ready yet (a translation): later
                if b - start < dur + SAFETY:
                    continue
                clash = [x for x in busy if x[0] < start + dur and start < x[1]]
                if any(imp(o) >= imp(l) or o["say_at"] < now + 3 for _, _, o in clash):
                    continue
                if picture and not recap and not self.holds(l["id"], start, start + dur / 2):
                    continue                          # the picture will have moved on by then
                return {"start": start, "dur": dur, "say": say, "say_zh": probe.get("say_zh"), "head": head,
                        "recap": recap, "room": b, "clash": clash}
        return None

    def head_for(self, l):
        """The scene header for this line, if it is the first line of a scene whose place is known and differs
        from the place before ("A temple."); otherwise None."""
        if not DESCRIBE_SETTING:
            return None
        places = getattr(self, "places", {})
        sc = self.frames.get(int(l["seen"]), {}).get("scene")
        place = places.get(sc)
        if not place or l.get("prev_part"):
            return None
        before = [places[k] for k in sorted(places) if k < sc and places[k]]
        if before and before[-1] == place:
            return None
        gone = ("dropped", "too late", "skipped")
        firsts = [o["seen"] for o in self.lines if self.frames.get(int(o["seen"]), {}).get("scene") == sc
                  and not str(o.get("state", "")).startswith(gone) and not o.get("prev_part")]
        if firsts and l["seen"] > min(firsts):
            return None
        return f"{'An' if place[0] in 'aeiou' else 'A'} {place}."

    def halves(self, l):
        """The line cut where a describer would pause (a comma, "while", "and"...), near its middle: two parts of
        3 words or more, [(english, chinese or None)] * 2; None if it has no such place (or Chinese is spoken and
        the Chinese cannot be cut too)."""
        if l.get("screen_text") or l.get("prev_part") or l.get("next_part"):
            return None
        en = l["text"]
        n = len(en.split())
        cuts = [m for m in SPLIT_AT.finditer(en)
                if len(en[:m.start()].split()) >= 3 and len(en[m.end():].split()) >= 3
                and (re.match(CONJ, en[m.end():], re.I) or SUBJECT.match(en[m.end():]))
                and not re.search(r"\b(?:and|but|or|as|while)$", en[:m.start()], re.I)
                and not re.match(r"(?:while|as|when)\s+\w+ing\b", en[m.end():], re.I)   # "| while talking to…": no part
                # "and"/"but" starts a new clause only with a subject after it: "with curly hair | and glasses
                # raises his hand" cut a description in two
                and not (re.match(r"(?:and|but)\s+", en[m.end():], re.I)
                         and not SUBJECT.match(re.sub(r"^(?:and|but)\s+", "", en[m.end():], flags=re.I)))]
        if n < 7 or not cuts:
            return None
        m = min(cuts, key=lambda m: abs(len(en[:m.start()].split()) - n / 2))
        e1 = en[:m.start()].strip(" ,;:") + "."
        e2 = en[m.end():].strip()
        # "while others walk nearby" alone is half a sentence: the joining word goes, its subject starts the part
        rest = re.sub(r"^(?:while|as|and|but)\s+", "", e2, flags=re.I)
        if rest != e2 and (SUBJECT.match(rest) or re.match(r"(?:while|as)\s+(?!\w+ing\b)", e2, re.I)):
            e2 = rest                                 # "While traffic moves ahead." → "Traffic moves ahead."
        e2 = e2[:1].upper() + e2[1:]
        z1 = z2 = None
        zh_ = l.get("zh") if l.get("zh_of") == l["text"] else None
        if zh_:
            zc = [m for m in ZH_SPLIT_AT.finditer(zh_) if m.start() >= 4 and len(zh_) - m.end() >= 4]
            if zc:
                zm = min(zc, key=lambda m: abs(m.start() - len(zh_) / 2))
                z1, z2 = zh_[:zm.start()] + "，", zh_[zm.end():]
        if getattr(self, "out_lang", "en") == "zh" and not z1:
            return None
        return [(e1, z1), (e2, z2)]

    def place_in_parts(self, l, lo, hi, known, now, busy):
        """No silence holds the whole line: the first part in one silence, the second in the next one (as professional describers'
        describers chain short phrases across the pauses). Both new lines replace it; True if done."""
        parts = self.halves(l)
        if not parts:
            return False
        made = []
        for i, (en, z) in enumerate(parts):
            p = {k: v for k, v in l.items() if k not in ("say", "say_zh", "zh", "zh_of", "zh_tried", "dur", "room",
                                                         "head", "over_quiet")}
            p.update(text=en, say_at=None)
            if z:
                p.update(zh=z, zh_of=en)
            made.append(p)
        s1 = self.find_spot(made[0], lo, hi, known, now, busy, self.speech)
        if s1 is None or s1["clash"]:
            return False
        end1 = s1["start"] + s1["dur"]
        s2 = self.find_spot(made[1], end1 + 0.3, min(end1 + 0.3 + PART_GAP, known), known, now,
                            busy + [(s1["start"], end1, made[0])], self.speech, picture=False)
        if s2 is None or s2["clash"]:
            return False
        with LINE_LOCK:
            ids = [len(self.lines) + 1, len(self.lines) + 2]
            for k, (p, sp) in enumerate(zip(made, (s1, s2))):
                start, dur = sp["start"], sp["dur"]
                p.update(id=ids[k], part_of=l["id"], say=sp["say"], dur=dur, recap=sp["recap"], room=sp["room"],
                         head=sp["head"], say_at=round(start, 2), state=f"scheduled (part {k + 1} of 2)")
                if sp["say_zh"] is not None:
                    p["say_zh"] = sp["say_zh"]
                if k == 1:                            # a continuation: said even if the picture has moved on
                    p.update(seen=round(s1["start"], 2), recap=True)
                p["next_part" if k == 0 else "prev_part"] = ids[1 - k]
                self.hists[ids[k]] = self.hists[l["id"]]
                self.lines.append(p)
                busy.append((start, start + dur, p))
        l["state"], l["say_at"] = "dropped: said in two parts", None
        self.note(f"in two parts: {made[0]['text']} / {made[1]['text']}")
        return True

    def level(self, a, b):
        """How loud the speech in [a, b) is: dB of its loudest 50 ms frames (90th percentile), so the silence a
        speech interval is padded with does not make it quieter. None if there is no sound."""
        x = self.audio[int(max(0.0, a) * 16000):int(b * 16000)]
        n = len(x) // 800
        if n < 2:
            return None
        e = np.sqrt(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1))
        v = float(np.percentile(e, 90))
        return 20 * np.log10(v) if v > 1e-4 else None

    def text_tiebreak(self, t0, img, cands, norm):
        """Two readings of the same writing, a character apart: the enlarged text region read once more decides
        (the closest to it); without one, the first reading stays."""
        boxes = text_boxes(img)
        if not boxes:
            return cands[0]
        c = screen_read(backends.vlm(self.model, SCREEN_TEXT_PROMPT, [ae.jpg(text_crop(img, boxes), 1024)],
                                     max_tokens=60))[1]
        if not c:
            return cands[0]
        best = max(cands, key=lambda x: difflib.SequenceMatcher(None, norm(x), norm(c)).ratio())
        self.text_note(t0, f"readings {cands!r}, enlarged region {c!r}: {best!r}")
        return best

    def text_vote(self, a, t0, norm):
        """The same writing read again within TEXT_VOTE_NEAR s, a little otherwise (the banner at 16:36, 16:39 and
        in a test film, read three ways): not a new line. Every reading is kept with the first line, which says
        the reading closest to all the others. Writing that is only alike (another banner of the same campaign)
        is below TEXT_VOTE_SIM and stays a line of its own."""
        mine = norm(a)
        with LINE_LOCK:
            for o in self.lines:
                w = o.get("writing")
                if not w or abs(o["seen"] - t0) > TEXT_VOTE_NEAR or str(o.get("state", "")).startswith("dropped"):
                    continue
                part = min(len(mine), len(norm(w))) >= 2 and \
                    ("".join(mine) in "".join(norm(w)) or "".join(norm(w)) in "".join(mine))   # 集中 / 集中精神
                if not part and difflib.SequenceMatcher(None, norm(w), mine).ratio() < TEXT_VOTE_SIM:
                    continue
                reads = o.setdefault("evidence", {}).setdefault("reads", [w])
                reads.append(a)
                score = lambda x: sum(difflib.SequenceMatcher(None, norm(x), norm(y)).ratio() for y in reads)
                best = max(reads, key=lambda x: (score(x), reads.count(x), len(norm(x))))   # tie: the fuller
                if best != w and (o.get("say_at") is None or o["say_at"] > self.now() + 3 or getattr(self, "wait_for_worker", False)):
                    o["text"] = o["text"].replace(w.rstrip("."), best.rstrip("."))
                    if o.get("say"):
                        o["say"] = o["say"].replace(w.rstrip("."), best.rstrip("."))
                    o["writing"] = best
                    o["evidence"].setdefault("checks", []).append(f"read {len(reads)} times: the reading closest to all")
                self.text_note(t0, f"the same writing as at {ae_fmt(o['seen'])}, read {a!r}: says {o['writing']!r}")
                return True
        return False

    def misread(self, text, t0):
        """The same writing told again within WRITING_NEAR s, read the same or otherwise: the banner in a test film
        came at 2:09, 2:12 and 2:16 (each a little differently) and "一票不能明更好" at 16:54 after "明天會更好一票不能少"
        at 16:37. The first telling stands; the others are not said."""
        mine = writing_of(text)
        if len(mine) < 3:
            return False
        for o in list(self.lines):
            if abs(o["seen"] - t0) > WRITING_NEAR or str(o.get("state", "")).startswith("dropped"):
                continue
            theirs = writing_of(o.get("text") or "")
            if theirs and len(mine & theirs) / len(mine) >= 0.5:
                return True
        return False

    say_over_all = False          # a test mode: descriptions are not kept out of the dialogue (ext_server: per session)

    def crowd_at(self, t):
        """Many people talking in quick turns with a group on screen at time t (the extension server knows the
        dialogue: ext_server.Stream). Here: never."""
        return False

    def loud_speech(self):
        """The dialogue that must not be talked over: all speech except its quiet parts (QUIET_DB under the median
        part of this film). Returns self.speech itself while too little is known to tell."""
        if not hasattr(self, "_levels"):
            self._levels = {}
        parts = []
        for a, b in sorted(self.speech):
            n = max(1, int(np.ceil((b - a) / QUIET_PIECE)))
            for i in range(n):
                x, y = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                key = (round(x, 2), round(y, 2))
                if key not in self._levels:
                    self._levels[key] = self.level(x, y)
                parts.append((x, y, self._levels[key]))
        lv = [d for _, _, d in parts if d is not None]
        if len(lv) < QUIET_MIN:
            return self.speech
        floor = float(np.median(lv)) - QUIET_DB
        # what the film's own captions write down, the film wants heard, however softly it is said
        cues = getattr(self, "caption_speech", None) or []
        out = []
        for x, y, d in parts:
            if d is not None and d <= floor and not any(a < y and x < b for a, b in cues):
                continue                              # quiet and not in the captions: may be talked over
            if out and x <= out[-1][1] + 0.01:
                out[-1] = (out[-1][0], max(out[-1][1], y))
            else:
                out.append((x, y))
        return out

    def scene_heads(self, now, busy):
        """Headers follow head_for after every scheduling (a line placed later may now be the scene's first, a
        place may have just been found): taken away where no longer due, added where due and still fitting."""
        if not getattr(self, "places", None):
            return
        for l in self.lines:
            if l.get("say_at") is None or l["say_at"] <= now + 1:
                continue
            want = self.head_for(l)
            if want == l.get("head"):
                continue
            if not want:
                self.set_head(l, None); continue
            nxt = min((x[0] for x in busy if x[0] > l["say_at"] and x[2] is not l), default=1e9)
            self.set_head(l, want, min(l.get("room", l["say_at"] + l["dur"]), nxt) - SAFETY)

    def set_head(self, l, head, room=None):
        """Put the scene header before the line (if it still fits before `room`) or take it away."""
        base = l["text"]
        say = f"{head} {base}" if head else base
        probe = dict(l, head=head)
        dur = self.say_dur(probe, say, l.get("recap", False))
        if dur is None or (head and l["say_at"] + dur > room):
            return
        l["head"], l["say"], l["dur"] = head, say, dur
        if "say_zh" in probe:
            l["say_zh"] = probe["say_zh"]

    def say_dur(self, l, say, recap):
        """Seconds the voice needs for this line (10 % margin); None = not ready to be placed yet."""
        return round(len(say.split()) / self.wps * 1.1 + VOICE_START, 2)

    def relevant(self, t, question):
        """The descriptions so far that the question is about: shared words first (drone ~ drones), otherwise the
        model picks from the list (so 'the flying machine' still finds the drone). At most two, before now."""
        past = [l for l in self.lines if l["seen"] <= t + 0.5]
        q = words_of(question)
        # a Chinese question has no English words: its two-character pieces are looked for (阿明是誰 → 阿明)
        bi = {run[i:i + 2] for run in re.findall(r"[\u4e00-\u9fff]{2,}", question) for i in range(len(run) - 1)}
        hit = lambda l: len(q & words_of(l["text"])) + sum(1 for b in bi if b in l["text"] + (l.get("zh") or ""))
        scored = sorted(((hit(l), l["seen"], l) for l in past), key=lambda x: (-x[0], -x[1]))
        hits = [l for n, _, l in scored if n > 0][:2]
        if hits or not past:
            return hits, "shared words"
        recent = past[-30:]
        listing = "\n".join(f"{k + 1}. ({ae_fmt(l['seen'])}) {l['text']}" for k, l in enumerate(recent))
        r = backends.vlm(self.model, PICK_PROMPT.format(question=question, lines=listing), [], max_tokens=10)
        nums = [int(n) - 1 for n in re.findall(r"\d+", r)]
        return [recent[n] for n in nums if 0 <= n < len(recent)][:2], "model's pick"

    def ask(self, t, question):
        """Interactive question while the film is paused: the frames of the moments the question is about (found
        among the descriptions so far) and the picture now, in one image; plus who is on screen."""
        question = (question or "").strip()[:300]
        if not question:
            return {"answer": "I did not hear a question."}
        t0 = time.time()
        hits, how = self.relevant(t, question)
        hits = [l for l in hits if abs(l["seen"] - t) > 1.0]
        # the shot before the first moment (who is looking, with what), if it was described within 12 s
        if hits:
            first = min(hits, key=lambda l: l["seen"])
            before = [l for l in self.lines if first["seen"] - 12 <= l["seen"] < first["seen"] - 0.5 and l not in hits]
            extra = []
            if before:
                hits = [before[-1]] + hits
            else:                                     # not described: the last second of the previous shot
                shot = self.frames.get(int(first["seen"]), {}).get("shot")
                prev = [k for k in range(int(first["seen"]) - 1, int(first["seen"]) - 11, -1)
                        if k in self.frames and self.frames[k]["shot"] != shot]
                if prev:
                    extra = [(float(prev[0]), f"{ae_fmt(prev[0])} (the shot before)")]
        else:
            extra = []
        # the seconds just before now: what has just happened (someone falls, throws, cries) is not in one frame
        recent = [(t - d, f"{ae_fmt(t - d)} (just before)") for d in ASK_BEFORE if t - d >= 0
                  and all(abs(t - d - l["seen"]) > 1.0 for l in hits)]
        moments = sorted([(l["seen"], ae_fmt(l["seen"])) for l in hits[:2]] + extra) + recent + [(t, "NOW")]
        around = sorted({(l["seen"], l["text"]) for h in hits for l in self.lines
                         if h["seen"] - 15 <= l["seen"] <= h["seen"] + 5 and l["seen"] <= t + 0.5})
        pics, names = [], []
        with self.ask_lock:                           # its own reader: the analysis cursor is not disturbed
            for x, what in moments:
                self.ask_cap.set(cv2.CAP_PROP_POS_MSEC, x * 1000)
                ok, img = self.ask_cap.read()
                if ok:
                    pics.append((x, img)); names.append(what)
        if not pics:
            return {"answer": "I cannot see the picture right now."}
        # the model server takes one image per request: the moments side by side, each marked at the top
        H = 360
        tiles = []
        for (x, img), what in zip(pics, names):
            tile = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
            mark = "NOW" if what == "NOW" else ae_fmt(x)
            cv2.rectangle(tile, (0, 0), (len(mark) * 18 + 16, 34), (0, 0, 0), -1)
            cv2.putText(tile, mark, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles += [tile, np.full((H, 12, 3), 255, np.uint8)]
        tiles = tiles[:-1]
        if len(tiles) > 5:                            # more than three moments: two rows, each big enough to see
            rows = [tiles[:6][:-1], tiles[6:]]
            wd = max(sum(x.shape[1] for x in r) for r in rows)
            rows = [np.hstack(r + [np.full((H, wd - sum(x.shape[1] for x in r), 3), 255, np.uint8)]) for r in rows]
            image = np.vstack([rows[0], np.full((12, wd, 3), 255, np.uint8), rows[1]])
        else:
            image = np.hstack(tiles)
        panels = "; ".join(f"panel {k + 1} ({'NOW' if w == 'NOW' else 'at ' + w})" for k, w in enumerate(names))
        here = self.frames.get(int(t), {}).get("people", [])
        labels = [self.cast.label(k, short=False) for k in here if self.cast.label(k, short=False)]
        context = ("People on screen now who were met before: " + "; ".join(labels) + ".\n") if labels else ""
        if around:
            context += "Descriptions around those moments:\n" + "\n".join(f"  {ae_fmt(x)} {txt}" for x, txt in around)
        context += self.ask_extra(t)
        answer = backends.vlm(self.model, ASK_PROMPT.format(panels=panels, context=context, question=question),
                              [ae.jpg(image, min(1600, image.shape[1]))], max_tokens=110).strip()
        # anything the question names must really be in a picture: checked panel by panel with no text to lean on
        asked = [w for w in re.findall(r"[a-z]+", question.lower())
                 if w not in ASK_STOP and w not in NOT_THINGS and len(w) > 2 and stem(w) in words_of(answer)][:2]
        missing = [w for w in asked if not any(self.sees(w, img) for _, img in pics)]
        if missing and not re.search(r"cannot tell|can't tell|not (clearly )?(visible|see)|no " + missing[0], answer, re.I):
            self.note(f"answer said {missing} but no picture shows it on its own: {answer}")
            answer = (f"I can't clearly see a {missing[0]} in the picture. An earlier description may have "
                      f"mistaken something else for it.")
        used = [ae_fmt(l["seen"]) for l in hits]
        self.note(f"asked at {t:.1f}s: {question} → looked at {used or ['now only']} ({how}) → {answer} "
                  f"({time.time() - t0:.1f} s)")
        return {"answer": answer, "looked_at": used, "seconds": round(time.time() - t0, 1)}

    def ask_extra(self, t):
        """More of the film for a question (ext_server: the story so far, the characters, the last minute)."""
        return ""

    def narrate(self, ids):
        """Extended description: the checked lines not yet told, rewritten as a short connected narration (text
        only, no picture). If the rewrite brings in any word that is not in the lines, the person labels or a
        small list of joining words, the lines are read one by one instead."""
        ls = sorted((l for l in self.lines if l["id"] in ids), key=lambda l: l["seen"])
        if not ls:
            return {"text": "", "fallback": True}
        plain = " ".join(l["text"] for l in ls)
        if len(ls) == 1:
            return {"text": plain, "fallback": False, "single": True}
        labels = [p["label"] for p in self.cast.people if p.get("label")]
        people = ("People met before, to call them by: " + "; ".join(labels) + ".") if labels else ""
        listing = "\n".join(f"- {l['text']}" for l in ls)
        words = max(12, min(45, int(len(plain.split()) * 0.9)))
        t0 = time.time()
        try:
            out = backends.vlm(self.model, NARRATE_PROMPT.format(lines=listing, people=people, words=words), [],
                               max_tokens=90).strip().strip('"')
        except Exception as e:
            self.note(f"narrate error: {e}")
            return {"text": plain, "fallback": True}
        allowed = words_of(plain + " " + " ".join(labels)) | {stem(w) for w in NARRATE_FREE}
        new = sorted({w for w in re.findall(r"[a-z]+", out.lower())
                      if len(w) > 2 and w not in NARRATE_FREE and stem(w) not in allowed})
        if new or not out:
            self.note(f"narration added {new or 'nothing'}; read the lines instead: {out}")
            return {"text": plain, "fallback": True, "added": new}
        self.note(f"narrated {len(ls)} lines in {time.time() - t0:.1f} s: {out}")
        return {"text": out, "fallback": False}

    def apply_names(self, text):
        """A character whose name is known is called by it instead of its look label ('the robotic-arm woman' ->
        'Anna'); a sentence that starts with it keeps its capital. Not a person in a photo, on a screen (see
        name_in_picture)."""
        for p in self.cast.people:
            if p.get("name") and p.get("label"):
                for form in (ae.compact(p["label"]), p["label"]):
                    named = re.sub(rf"\b{re.escape(form)}\b", p["name"], text, flags=re.I)
                    if not name_in_picture(named, [p["name"]]) or name_in_picture(text, [p["name"]]):
                        text = named
        return text[:1].upper() + text[1:] if text else text

    def holds(self, lid, *times):
        """The line's picture is still what is on screen at each of these times (as far as analysed)."""
        line = next((l for l in self.lines if l["id"] == lid), None)
        sc = (self.frames.get(int(line["seen"])) or {}).get("scene") if line else None
        for x in times:
            fr = self.frames.get(int(x)) or self.frames.get(int(x) + 1)
            if fr and sc is not None and fr.get("scene") == sc:
                continue                              # the same scene: headlights coming on, a van driving off into
                # the dark change the colours, not the picture
            if fr and 1 - cv2.compareHist(self.hists[lid], fr["hist"], cv2.HISTCMP_BHATTACHARYYA) < SCENE_SIM:
                return False
        return True

    def tick(self, t, playing, seeked, wps=None):
        with self.lock:
            self.t, self.at, self.playing = float(t), time.time(), bool(playing)
            if wps and 1.2 < float(wps) < 5:          # the page measured how fast its voice really speaks
                self.wps = float(wps)
        analysed_here = int(float(t)) in self.frames and self.cursor >= float(t)
        if seeked and not analysed_here:              # a jump to new ground: analyse from here; the cast is kept
            self.seek_gen = getattr(self, "seek_gen", 0) + 1
            self.cursor, self.shot_hist, self.asked = float(t) - 1.0, None, -1
            self.text_waiting.clear()                 # checks queued for the old place hold nothing up here
            known = np.isnan(self.probs[int(float(t) * 16000) // WIN:])   # continue VAD from the first unheard window
            self.vad_pos = int(float(t) * 16000) // WIN + (int(np.argmax(known)) if known.any() else len(known))
            self.vad_until = self.vad_pos * WIN / 16000
            self.vad.reset_states()
            self.imgs, self.prev_small, self.still_run = {}, None, 0
            for l in self.lines:
                if l["state"] in ("waiting", "scheduled") and abs(l["seen"] - float(t)) > STALE:
                    l["state"], l["say_at"] = "skipped: jumped away", None
        # still true now: the picture of the line is on screen this second or the next (a frame is taken on the
        # second, so at 9.5 s the frame "9" may still show the shot before)
        valid = []
        for l in self.lines:
            if float(t) - l["seen"] >= 10:
                continue
            sims = [1 - cv2.compareHist(self.hists[l["id"]], f["hist"], cv2.HISTCMP_BHATTACHARYYA)
                    for f in (self.frames.get(int(t)), self.frames.get(int(t) + 1)) if f]
            if sims and max(sims) >= SCENE_SIM:
                valid.append(l["id"])
        cast = [{"id": p["id"], "label": p["label"], "name": p.get("name"), "seen": len(p["seen"]), "crops": len(p["crops"]), "why": p.get("why")}
                for p in self.cast.people if len(p["seen"]) >= SIGHTINGS]
        return {"speech": self.speech_now(float(t)) if self.ahead <= 0 else any(a <= t < b for a, b in self.speech),
                "lookahead": self.ahead, "analysed_to": round(self.analysed_to(), 1), "valid": valid,
                "lines": self.lines, "cast": cast, "log": self.log[-14:], "text_log": [x for x in getattr(self, "text_log", [])     # the decisions near the viewer
                                if abs(float(x.split("s ", 1)[0]) - t) <= 90][-40:],
                "speech_ahead": [(round(a, 2), round(b, 2)) for a, b in self.speech if b > float(t) and a < float(t) + 20],
                "wps": round(self.wps, 2), "drops": self.drops, "returns": self.returns, "cost_ms": round(self.cost_ms), "reused": self.reused, "analysed": self.analysed,
                "text_gate": getattr(self, "text_gate", None), "event_stats": getattr(self, "event_stats", None)}


def handler(live):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                 # keep connections open (every reply has a Content-Length)

        def log_message(self, *a):
            pass

        def send(self, code, body, ctype, extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/live.html"):
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/video":
                size = Path(live.play).stat().st_size
                m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                a = int(m.group(1)) if m and m.group(1) else 0
                b = min(int(m.group(2)) if m and m.group(2) else a + 2 ** 21 - 1, size - 1)
                with open(live.play, "rb") as f:
                    f.seek(a); body = f.read(b - a + 1)
                return self.send(206, body, "video/mp4", [("Accept-Ranges", "bytes"), ("Content-Range", f"bytes {a}-{b}/{size}")])
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in ("/tick", "/ask", "/narrate"):
                return self.send(404, b"not found", "text/plain")
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/narrate":
                return self.send(200, json.dumps(live.narrate(set(q.get("ids", [])))).encode(), "application/json")
            if path == "/ask":
                try:
                    r = live.ask(float(q.get("t", 0)), q.get("question", ""))
                except Exception as e:
                    detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                    live.note(f"ask error: {e} {detail}")
                    r = {"answer": "Sorry, I could not answer that right now.", "error": f"{e} {detail}".strip()}
                return self.send(200, json.dumps(r).encode(), "application/json")
            body = json.dumps(live.tick(q.get("t", 0), q.get("playing", False), q.get("seeked", False), q.get("wps"))).encode()
            self.send(200, body, "application/json")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default=os.environ.get("STORYBRIDGE_HOST", "127.0.0.1"),
                    help="address to listen on; the default, this machine only, is what the Jupyter proxy needs")
    ap.add_argument("--lookahead", type=float, default=15.0, help="seconds analysed ahead of playback (0 = strictly live)")
    ap.add_argument("--play", help="a light copy of the video for the browser (same timing); default: the video itself")
    ap.add_argument("--lang", choices=["en"], default="en"); ap.add_argument("--model", default="qwen3-vl:2b-instruct")
    a = ap.parse_args()
    live = Live(a.video, a.model, a.lang, a.lookahead, a.play)
    print(f"Live Mode (look-ahead {a.lookahead:g} s) on port {a.port}: open <your Jupyter address>/proxy/{a.port}/", flush=True)
    ThreadingHTTPServer((a.host, a.port), handler(live)).serve_forever()


if __name__ == "__main__":
    main()
