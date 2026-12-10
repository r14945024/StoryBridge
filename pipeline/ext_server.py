"""Server for the StoryBridge YouTube extension (extension/): Live Mode analysis fed by the extension's "scout",
a hidden second player that plays the same video ahead of the viewer (up to 4x) and sends its frames and sound.

Usage:
    python pipeline/ext_server.py [--port 8801] [--model ...] [--cache ~/StoryBridge/ext_cache]
Reach it from the extension over HTTPS through the Jupyter proxy URL .../proxy/8801/ (the platform's login guards it).
It listens on 127.0.0.1 only and has no password of its own: never expose the port directly or through a public tunnel.

API (JSON over POST, CORS open):
  /session {video_id, duration, title}            -> {sid, cached, quality}; a cached video comes back with all its
           lines. Otherwise the extension captures the video at 4x (Loading) and the viewer watches with those lines;
           the same analysis, once complete, is the cache for the next viewer. One pipeline: every shot is asked
           about (the capture waits for the model, it never skips a shot), the story pass ranks every line and the
           most important lines get the dialogue gaps first
  /feed    {sid, frames:[{t, jpg}], audio:[{t0, sr, pcm}]}   jpg: base64 JPEG; pcm: base64 int16 mono at sr
           samples per second OF FILM TIME (played at rate r with pitch not preserved: sr = ctx rate / r)
  /tick    {sid, t, playing, seeked, wps}          -> what live_server's /tick gives, plus received_to
  /ask     {sid, t, question, jpg}                 -> answer (jpg: the viewer's current frame)
  /tts     {text, lang}                            -> {audio: base64 mp3, dur}: the voice the extension and the phone
           play (tts.py); a 503 means "use the browser's own voice"
Everything the Live Mode checks is reused (live_server.Live): two looks, object and place checks, interactions,
cast memory and look labels, look-ahead scheduling, questions. Only where frames and sound come from differs.
When the whole video has been analysed its lines are cached by video id: the next viewer gets them at once.
"""
import argparse, base64, json, os, random, re, shutil, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ad_events as ae                               # noqa: E402
import asr                                           # noqa: E402  (words or not, for videos without captions)
import learn_names as ln                             # noqa: E402  (name mentions in dialogue)
import live_server as ls                             # noqa: E402
import tts                                           # noqa: E402  (the voice: audio made here, for every viewer)
import voices                                        # noqa: E402  (voiceprints)
import sounds                                        # noqa: E402  (sound events: a knock, a phone, applause)
import memory                                        # noqa: E402  (film memory: characters, events, time line)
import wiki                                          # noqa: E402  (the film's Wikipedia page: names)
import zh                                            # noqa: E402  (Traditional Chinese description)

SLOT = 0.5                 # coverage is kept per half second of film
AHEAD_CAP = 900.0          # the scout decides how far ahead we can see; this only bounds it
IDLE = 900                 # a session nobody ticked for 15 min is dropped
STORY_WINDOW = 150.0       # the story pass reads the film in windows of this many seconds
STORY_MAX_LINES = 16
# crying said only when crying is heard (v87): off in v88, the sound tagger missed real crying under the music
# and the line was lost
CRY_HEARD = os.environ.get("STORYBRIDGE_CRY_HEARD", "0") == "1"
# v91: a big claim (a fall, crying, a blow, something thrown, a death) is looked at once more on four frames of its
# moment (BIG_CHECK) and said only when the model answers "yes": v90 said "有人從陽臺墜落" (11:30, someone leaning out
# of a window), "阿珠癱軟倒地" (17:57) and "小美開始流淚" (8:11, she was not crying); a crying line whose crying is heard
# needs no second look. 寧缺勿錯: a line held here stays in the AD wiki for a describer.
BIG = re.compile(r"\b(?:fall|falls|falling|fell|fallen|collaps\w*|faint\w*|tumbl\w*|slump\w*|cr(?:y|ies|ying)|sob\w*|"
                 r"weep\w*|tears?|hit|hits|slap\w*|punch\w*|kick\w*|throw\w*|threw|thrown|toss\w*|splash\w*|"
                 r"spit\w*|vomit\w*|die|dies|dead|dying)\b", re.I)
BIG_CHECK = """The {n} pictures are frames of one film shot, in order, about a second apart. A describer wrote:
"{text}"
Look only at its main action ("{verb}"). Do these frames plainly show it happening? Things that are NOT it: leaning out
or bending is not falling; sitting or lying down slowly is not collapsing; a sad face, closed eyes or squinting is not
crying (crying needs tears or a crying face); handing or putting down is not throwing; liquid thrown at a person is not
that person spitting or vomiting.
Answer with JSON only: {{"shown": "yes" | "no" | "unclear"}}"""
# v92: asked "do these frames show it?", the model said yes to "阿珠 collapses to the ground" at 17:56: it was 小美
# sitting down. Shown the claim, it agrees. So the second look is blind: what do the people do (the claim not shown),
# and the claim stands only if that answer has the same kind of action
BIG_BLIND = """The {n} pictures are frames of one film shot, in order, about a second apart. In one short sentence, say
what the people in them do: the main action only, as plainly as it is seen (sits down, bends over, lies down, falls,
cries, hits, throws, eats…). No guesses about feelings or what happens next."""
BIG_KINDS = [   # the claim's verb -> what the blind answer must also say
    (r"fall|fell|collaps|faint|tumbl|slump", r"\b(?:fall\w*|fell|collaps\w*|faint\w*|tumbl\w*|slump\w*|drops? to|crumpl\w*)\b"),
    (r"cr(?:y|ies|ying)|sob|weep|tear", r"\b(?:cr(?:y|ies|ying)|sob\w*|weep\w*|tears?)\b"),
    (r"hit|slap|punch|kick", r"\b(?:hit\w*|slap\w*|punch\w*|kick\w*|strik\w*|struck|beat\w*)\b"),
    (r"throw|threw|toss|splash", r"\b(?:throw\w*|threw|thrown|toss\w*|fling\w*|flung|hurl\w*|splash\w*|pour\w*)\b"),
    (r"spit|vomit", r"\b(?:spit\w*|vomit\w*|throws? up)\b"),
    (r"die|dead|dying", r"\b(?:die\w*|dead|dying|lifeless|motionless|not moving|unmoving|limp)\b"),
]
# the same writing said again: a banner read and again, worse, a minute later; "集", then "集中精神" seconds later,
# and "精神集". Once is enough: the fuller reading is said, the others held
WRITING_AGAIN = 300.0      # s
SAID_AGAIN = 10.0          # s: the same description again this soon is held (said_once)
STORY_PROMPT = """You are an audio describer preparing descriptions for a blind viewer.
About the film (its title and description on YouTube: use freely what it tells of the characters, their ages and
roles, and the plot): {about}
Story so far: {summary}

The film memory up to here (who is who, and what has happened):
{memory}

Next part of the film ({start}–{end}).
Descriptions already checked against the picture (numbered). In [ ]: the characters whose faces are on screen then
(by id), "same shot as n" (the camera did not cut: the same people), "event" (an action seen across several frames):
{lines}
What is said (dialogue), and sounds heard in the film as [sound: ...]:
{dialogue}
Characters: {names} (write a name exactly as given here; use it only where the dialogue, the story so far or the
description of the film makes clear who that person is; if you are not sure who it is, never guess a name: say only
"he" or "she" and what they do ("she closes her eyes"); the dialogue does not say
who is speaking: a name in it is often the person spoken to or about, not the one on screen)

1. Update the story so far, at most 100 words, using only the descriptions, the dialogue and the story so far
   and the film's description (who people are, e.g. brothers and their grandmother, and what the plot is about).
2. For each numbered description give its importance for following the story (5 = the plot turns on it, 4 =
   important action or interaction, 3 = useful, 2 = minor, 1 = adds nothing), and rewrite it so it reads as part of
   the story: call people by their names where the description clearly means them, and you may add only words like
   his, her, their (no "then", "now", "meanwhile": a describer does not narrate time; not "again", "still" or
   "back": they claim a past). Do NOT add any object, action, place,
   colour or feeling the description does not have. Keep it as short as the original, present tense.
   A description in the same shot as an earlier one, or with the same characters on screen, is about the same
   people: do not introduce them again ("A man holds a frame" just after "A man turns his head" in the same shot:
   "He holds a frame"), and use the name the memory gives a character id on screen.
3. Where the dialogue shows what a description cannot see, also give "fix": the description of that moment as the
   story makes it clear (one short sentence, present tense), and "quote": the exact words of the dialogue, or of the
   film's description, that show it, copied character for character. Use it when the dialogue shows
   - that the description is wrong about who someone is or what they are doing, or
   - who the person is ("a woman" who is clearly one of the named characters), or
   - what the moment means in the story, which a blind viewer would otherwise miss: that someone has died, is dying,
     is leaving for good, has given up, has won (e.g. "Someone rests her head on the table." after "No one knows
     when they're going to die... No need to be afraid": "Someone rests her head on the table; she has died.").
   The quote may also be an earlier event or meaning from the film memory, given as "event m:ss" (its time there):
   use it when the moment only makes sense with it (a portrait of the old man who fell at 5:20; she lies still after
   being taken to hospital). Seen, event and meaning stay apart: say what is seen, and add the meaning only with its
   quote.
   The fix says only what the quote says (the description may name who it is: "the ambulance brings 小美"): never
   what someone thinks, knows or realises, and a name only if the quote names that person (the dialogue does not say who is speaking: a name in it is often the person spoken to or about).
   Say it plainly, without "seems". If the dialogue does not clearly show it, give no fix: most descriptions need none.
4. Descriptions close together (within about 15 seconds) that tell the same event or show the same thing (the same
   car driving away, told three times; the same people walking): keep only the most important one and give it
   "merge": the numbers of the others. Its "text" may then also use what those others say that matters (the rain,
   the wet street), still one short sentence. The others are not said. Merge only what is really the same.
5. "redundant": true when a blind viewer already gets this from the sound: it only says that someone talks, speaks,
   asks, answers or keeps talking (also with where they stand or sit: "She stands behind the railing, talking to
   him"), or the dialogue next to it already says the same thing (the object, the action), or it only tells a sound
   heard then ([sound: Knock] beside "Someone knocks at the door"). Otherwise false.
6. "key_dialogue": the times (as given above) of the few dialogue lines a blind viewer must hear clearly, because
   the plot turns on them (a number that decides something: "one signature short"; a death; a decision; a reveal). No
   description will be said over them. Most parts of a film have none or one.
Importance is weighed against the dialogue it would cover: a description is said over the dialogue only at
importance 4 or 5, so give 4 only to what a blind viewer would miss and need (an action, an event, a reaction no one
names), not to who stands where.
Answer with JSON only: {{"summary": "...", "key_dialogue": ["m:ss"], "items": [{{"n": 1, "importance": 3, "redundant": false, "text": "...", "fix": "...", "quote": "...", "merge": []}}]}}"""
ZH_PER_WORD, ZH_EXTRA = 2.2, 8   # Chinese characters a line may have: per English word, plus a short link to the plot
RESCUE_PROMPT = """You review the audio description (AD) of a film for a blind viewer. A vision model turned the
pictures into short descriptions; those that found a silence between the dialogue will be said. Others found no
silence. You do not see the film: reason over the text only.

About the film (its own description): {about}
The story worked out so far: {story}
Characters: {names}

THE FILM AS TEXT, in time order (m:ss):
  [AD] a description that will be said
  [SAID] dialogue (subtitles); "[SAID · group talk]": a group on screen, many people talking in quick turns
  [#n] a description NOT placed (no silence for it), to review
{timeline}

1. Read it all as one sequence and work out the whole story: who the characters are, what happens, how scenes and
   events connect, where time jumps.
2. Review each of these not-placed descriptions: {todo}. Judge it by what it adds to that story, not on its own: does it
   show a new event, an important action or reaction of a character, a change of scene, or something the dialogue
   does not tell? Do not assume the dialogue already tells what is seen. Tell redundant (an [AD] or another
   description already says it) from complementary (adds something seen).
3. Recommend for the final AD those of real narrative value, even though they fall during dialogue or near an [AD]:
   they will be said over the dialogue. Several about the same event within about 20 s become one: give the others in
   "with". During group talk the words are mostly the scene's sound and the picture carries it: a description there
   that shows who is there and what they do is worth more than usual (importance 4 when it adds anything seen).
Answer with JSON only:
{{"reviews": [{{"n": 1, "context": "what it is in the story (one sentence)", "importance": 1-5,
  "include": true, "reason": "why (one sentence)", "with": [], "text": "the description to say"}}]}}
One review for every number listed in 2. importance: 5 = the plot turns on it, 4 = needed to follow the story,
3 = useful, 2 = minor, 1 = adds nothing; include only 4 and 5. text (only when include): one short sentence, at most 15
words, present tense, using only what those descriptions say (a character by name where it is clear who it is); no
feelings, no reasons, nothing they do not say."""
REVISE_PROMPT = """You check the audio description (AD) of a whole film for a blind viewer, now that the whole story is
known. The descriptions were written scene by scene, without knowing what comes later. You do not see the film:
reason over the text only.

About the film (its own description): {about}
The whole story: {story}
Characters: {names}
The film memory (characters by id; events: seen = one moment, event = an action seen across frames, meaning = shown
by a quote):
{memory}

THE FILM AS TEXT, in time order (m:ss): [SAID] dialogue; [#n] a description
{timeline}

Find the descriptions the whole story shows to be wrong or to miss something a blind viewer needs:
- a person named wrongly: a name used for someone of the other sex, or for someone the story shows is not there;
  a name put on a person in a photo, portrait or on a screen (a photo is not the person); a character described as
  dead or gone who appears later;
- a person the story makes clear but the description leaves unnamed ("a woman" who is clearly a named character);
- what the moment means, which the dialogue around it tells and the picture cannot: that someone has died, is dying,
  leaves for good, gives up, wins. Above all a death: when the dialogue around it speaks of dying or of a farewell and
  a description shows someone still, limp, lying down or with the head down, say that this person has died;
- what a moment means because of an earlier event (a portrait of the old man who fell earlier; a place empty now
  where people were): then "quote" is that event, as "event m:ss" (its time in the film memory);
The dialogue does not say who is speaking: a name in it is often the person spoken to or about. A correction never
tells what someone thinks, knows or realises, and names a person only if the quote names them.
Most descriptions are fine: list only those you are sure of. For each give the corrected description (one short
sentence, present tense, said plainly, no "seems"; keep what it sees; when unsure who it is, "a man", "a woman"),
and when you add what it means or who it is, "quote": the exact words of the dialogue, or of the film's description,
that tell it, copied character for character.
Answer with JSON only:
{{"revisions": [{{"n": 1, "problem": "what is wrong (a few words)", "text": "the corrected description", "quote": ""}}]}}"""
PERSON_WORDS = {"man", "woman", "person", "someone", "boy", "girl", "old", "elderly", "young", "photo", "portrait",
                "picture", "framed", "of"}
STORY_TIMEOUT = 600.0     # s: a story window, the whole-film pass, a review batch (asked twice at most)
CONTEXT = 8192             # tokens: vLLM's --max-model-len (b70/vlm.sh); a longer question is refused (HTTP 400)


def tokens(text):
    """About how many tokens a text is: a Chinese character is about one, other text about 3.5 characters each."""
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef")
    return cjk + (len(text) - cjk) / 3.5


def fit(text, budget):
    """`text` cut (at a line end) to about `budget` tokens."""
    if tokens(text) <= budget:
        return text
    out, n = [], 0.0
    for line in text.split("\n"):
        n += tokens(line) + 1
        if n > budget:
            break
        out.append(line)
    return "\n".join(out)


def loose_json(r):
    """The JSON object in a model's answer, mended where models slip (a missing comma between items, a comma
    before a closing bracket): a story window was lost to "Expecting ',' delimiter"."""
    m = re.search(r"\{.*\}", r or "", re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    t = m.group(0)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    t = re.sub(r",\s*([}\]])", r"\1", t)                        # a comma before } or ]
    # items on new lines with no comma between (after a value: a string, a number, a bracket, true/false/null: the
    # "redundant": false of the story pass lost two windows in a test film, v83)
    t = re.sub(r"([}\]\"0-9]|\btrue|\bfalse|\bnull)(\s*\n\s*)([{\"\[])", r"\1,\2\3", t)
    t = re.sub(r"}\s*{", "}, {", t)
    return json.loads(t)


RESCUE_SPAN, RESCUE_WORDS, RESCUE_BATCH = 25.0, 16, 20   # s a line may gather from; its words; reviews per question
# a group talking: CROWD_TURNS lines of dialogue begin within CROWD_WINDOW s, and a description within CROWD_NEAR s
# shows a group. There the words are
# the scene's sound and the picture carries it: descriptions may be said over that talk (Live._schedule)
CROWD_TURNS, CROWD_WINDOW, CROWD_NEAR = 4, 8.0, 10.0
GROUP = re.compile(r"\b(people|group|crowd|villagers|everyone|others|several|three|four|five|six|many|they|all)\b", re.I)
MERGE_WITHIN = 20.0        # s: descriptions this close may be merged into one (the story pass, point 4)
DIALOGUE_BEFORE = 10.0     # s: dialogue this long before a story window is given with it (a line can be about it)


def about_text(x):
    """The video's description, for the story pass: without links, hashtags and blank lines, at most ABOUT_MAX."""
    keep = [ln.strip() for ln in str(x or "").splitlines()
            if ln.strip() and not re.search(r"https?://|^#|^[-–—_=*·•|｜\s]+$", ln.strip())]
    return "\n".join(keep)[:ABOUT_MAX]


def page_characters(about):
    """The characters a video's description lists with their actors: 「王阿姨飾阿嬤、李四飾阿華」 → 阿嬤, 阿華;
    "Tom Hanks as Forrest Gump" → Forrest Gump."""
    zh_ = re.findall(r"(?:飾演|飾)\s*([^\s、，,。：:；;／/（）()]{1,6})", about or "")
    en = re.findall(r"[A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,2} as ([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,2})", about or "")
    return list(dict.fromkeys(zh_ + [n.rstrip(".") for n in en]))


ABOUT_MAX = 1500           # characters of the video's description given to the story pass


def squash(x):
    """Text for comparing a quote with the dialogue: letters, digits and CJK only, 台 = 臺, lower case."""
    return "".join(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(x).lower().replace("台", "臺")))


# what someone thinks, knows or realises is not seen: a describer says what is shown ("Shiao-mei realizes the memorial
# service is a sham" was another person saying the offerings were fake)
MIND = re.compile(r"\b(?:realis|realiz|recogni[sz]|identif|understand|understood|discover|learn|know|knew|think|thought|"
                  r"believ|decid|remember|wonder|notic|suspect|imagin|guess|assum|figures? out)\w*", re.I)
DEATH = {"die", "dies", "died", "dying", "dead", "death"}
VERB_FREE = {"has", "have", "had", "been", "was", "were", "does", "did"}


def unsaid(new, old, quote, names, described=False):
    """Why a correction from the dialogue says more than its quote, or "": it may not tell what someone thinks or
    knows, may name a person only if the quote names them (captions do not say who speaks), and every word it adds
    must be in the quote ("she has died" from "...when they're going to die")."""
    if MIND.search(new) and not MIND.search(old):
        return "tells what someone thinks or knows"
    for n in names:
        if n and n.lower() in new.lower() and n.lower() not in old.lower() and n.lower() not in quote.lower():
            return f"names {n}, whom the quote does not name"
    if described:                                     # from the film's own description: its words are another
        return ""                                     # language or phrasing; the name and thought checks hold
    norm = lambda w: "die" if w in DEATH else w
    heard = [norm(x) for x in re.findall(r"[a-z]+", quote.lower())]
    base = ls.words_of(" ".join([old, *names])) | {ls.stem(w) for w in STORY_FREE | PERSON_WORDS | VERB_FREE}
    def said(w):
        w = norm(w)
        return any(x == w or (min(len(w), len(x)) >= 3 and len(os.path.commonprefix([w, x])) >= min(4, len(w), len(x)))
                   for x in heard)
    miss = sorted({w for w in re.findall(r"[a-z]+", new.lower()) if len(w) > 2 and w not in ls.NARRATE_FREE
                   and ls.stem(w) not in base and not said(w)})
    return f"adds {miss}, which the quote does not say" if miss else ""


PERSON_NOUNS = {"man", "woman", "men", "women", "person", "people", "someone", "boy", "girl", "child", "lady", "guy",
                "elderly", "older", "young", "figure"}
STORY_FREE = {"he", "she", "they", "him", "them", "his", "her", "their", "its",
              "the", "a", "an", "and", "as", "while", "who", "with", "together"}
PHONE_PAGE = Path(__file__).resolve().parents[1] / "phone/paired.html"
PHONE_LINE_KEYS = ("id", "text", "say", "say_at", "dur", "seen", "key", "recap", "state", "zh", "zh_of", "say_zh",
                   "over_quiet")
PHONE_GONE = 6.0           # a paired phone that has not asked for this long is taken as gone (the computer speaks)
REMOTE = {"hold", "release", "pause", "play"}   # what a paired phone may ask the viewer's player to do
SUB_CHECK = True           # films without captions whose dialogue is burned into the picture: a voice with no
#                            subtitle on screen is not dialogue
SOUND_EVENTS = os.environ.get("STORYBRIDGE_SOUNDS", "1") != "0"   # sound events beside the dialogue (sounds.py)
SUB_READ = True            # films without captions: the subtitles burned into the picture read as they change (every
#                            half second looked at, read when the bottom of the picture changes): the dialogue, for
#                            the names, the story and the rescue
SUB_BAND = 0.78            # the bottom of the picture from here down holds the subtitles
SUB_SAME = 0.6             # text pixels this alike (Jaccard) from one half second to the next: the same subtitle
SUB_INK = 0.003            # share of the band in text strokes below which no subtitle is there (a 9-character
#                            subtitle: 0.012; the same frame without it: 0.003)
SUB_READ_PROMPT = """The picture is the bottom part of a film frame. If it shows a subtitle (a line of dialogue written
over the picture), write the subtitle exactly as written, character for character, nothing else. Writing that is part
of the scene (a sign, a wall, a door, a title or time card) is not a subtitle. No subtitle: answer NONE."""
SUB_MIN = 3                # subtitles read off the picture before the film counts as subtitled
SUB_PROMPT = """The picture is the bottom part of {n} frames of a film, one strip under another. Is there any written
text in any strip: a line of letters or Chinese characters (a subtitle)? Answer only yes or no."""
ASR_PIECE = 4.0            # seconds: voice is checked for words in parts this long (a bleat beside a word is not one)
STREAM_WORKERS = 8         # descriptions asked at once (the model server batches them; each line asks 6–10 questions)
END_WAIT = 3600.0          # s: a safety only: the film starts when the story, names, review and Chinese are done ("來不及，就完成再播")
END_TAIL, END_IDLE = 15.0, 20.0   # s: the end's missing tail taken as arrived (end_fill)
END_SLACK = 4.0            # how far before the end a capture counts as complete (see update_speech)
# Names heard in the dialogue given to faces: off. On a test film it twice gave "Tom" to the one-eyed
# captain (the camera is on whoever SAYS a name) and the soldiers; a wrong name misleads more than a look label does.
NAMES_FROM_DIALOGUE = False
# Names from the film's Wikipedia page instead: its plot says who is who ("Ben, on the roof with a rifle"; "the
# captain commands the scientists"), the faces' look labels and what they do say which face that is (wiki_names).
# Off: in a test film the 8B model got 1 of 4 right (old Tom, then the captain, called Ben).
# Every character keeps its look label until this is reliable (a bigger model, or the face crops shown to it).
NAMES_FROM_WIKI = False
# Names from the video's own description on YouTube: a short film lists its cast there ("演員：王阿姨飾阿嬤、李四飾阿華、
# 陳大文飾阿傑") and its story says who they are (who is related to whom).
# The model sees every face (a numbered sheet), its look, when it is on screen, what it was seen doing and what was
# said meanwhile, and names only the clear ones (page_names). Main characters are then called by name (the listener).
NAMES_FROM_PAGE = True
WIKI_PROMPT = """What is written about a film (its description on YouTube, or its Wikipedia page), then the people a
camera saw in it (each: a number and id, how they look, when they are on screen, what they were seen doing, what was
said while they were on screen). The picture shows each person, with the same number. Give each person their
character's name, ONLY when it is clear from the text and the picture (age, sex, role, what they do or wear, who they
are with, being called by the name). If unsure, null. Two people may be the same character at two ages: then write
"young NAME" and "old NAME". One character may also be two of these people (the same face in other clothes, a hat
or other light): give both the name. Use only names written in the text, exactly as written.

TEXT:
{page}

PEOPLE:
{people}

Answer with JSON only, every id once: {{"P1": "NAME or null", ...}}"""
CHARACTERS_PROMPT = """A film's title and description from YouTube:
{about}

List the film's characters named in it (not the actors or the crew), each with how the name may be written in English
captions (pinyin or Wade-Giles, e.g. 小美: Xiaomei, Hsiao-mei, Shiao-mei) and what the text says of them (age, role).
Answer with JSON only: {{"characters": [{{"name": "as written", "aliases": ["..."], "who": "a few words"}}]}}"""
NAMES_CHECK_PROMPT = """The audio description (AD) of a film calls one person by different names, or different people
by one name. Decide who each person really is, from the film's description and the dialogue.

About the film (its title and description): {about}
The whole story: {story}
Characters: {characters}

PEOPLE (each is one person, told apart by face recognition; the AD lines said while only this person was on screen,
with the name each line used, and the dialogue around it):
{people}

The dialogue does not say who is speaking: a name in it is often the person spoken to or about. For each person give
the right name (exactly as in Characters), or null if the description and the dialogue do not make it clear (the
lines then say only "he" or "she": a wrong name is worse than none). Two people may not have the same name.
Answer with JSON only: {{"P3": {{"name": "NAME or null", "why": "a few words"}}}}"""
OLD_MODEL = "Qwen/Qwen3-VL-8B-Instruct"   # caches made before the model was recorded
CACHE_VERSION = 93          # bump when the timing or analysis changes: older caches are analysed again


class FrameCap:
    """Stands in for cv2.VideoCapture where Live reads single frames (questions): nearest received frame."""

    def __init__(self, st):
        self.st, self.t = st, 0.0

    def set(self, prop, ms):
        self.t = ms / 1000.0

    def read(self):
        img = self.st.frame(self.t)
        return (img is not None), img

# a question on a prepared film sees earlier moments too: one picture a second is kept on the server (never sent
# anywhere; the cache folder only). STORYBRIDGE_ASK_FRAMES=0: not kept (questions then see the viewer's frame only)
ASK_FRAMES = os.environ.get("STORYBRIDGE_ASK_FRAMES", "1") != "0"


def frames_dir(cache_dir, name):
    return Path(cache_dir) / "frames" / name


class DiskCap(FrameCap):
    """FrameCap for a prepared film: the kept second nearest t, or the viewer's own frame for "now"."""

    def read(self):
        v = self.st.viewer
        if v is not None and abs(v[0] - self.t) < 0.3:
            return True, v[1]
        for d in (0, 1, -1):
            f = frames_dir(self.st.cache_file.parent, self.st.cache_file.stem) / f"{int(round(self.t)) + d}.jpg"
            if f.exists():
                img = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return True, img
        return False, None


def ask_extra(story, cast, lines, t, mem=None):
    """What a question needs of the film beyond the pictures: the story so far (no spoilers), who is who, and what
    was described in the last minute ("阿明是誰" was answered from one description of a jacket)."""
    out = ""
    if story:
        out += f"\nThe story so far: {story}"
    brief = mem.brief(t) if mem is not None else ""
    if brief:                                         # who is who and what has happened: across the whole film
        out += "\nThe film memory (up to now; names are reliable only as given here):\n" + brief
    elif cast:
        out += f"\nCharacters met so far: {', '.join(cast)}"
    last = [l for l in lines if t - 60 <= float(l["seen"]) <= t + 0.5 and l.get("text")][-8:]
    if last:
        out += "\nDescribed in the last minute:\n" + "\n".join(f"  {ls.ae_fmt(l['seen'])} {l['text']}" for l in last)
    return out


class Stream(ls.Live):
    """A Live session whose frames and sound arrive over the network from the extension's scout."""

    def note(self, msg):
        """Kept for the page (the last few) and written to the server's output (b70/start.sh log: ext.log), so that
        a line that never came can be looked up afterwards."""
        ls.Live.note(self, msg)
        print(f"[{getattr(self, 'video_id', '?')} {getattr(self, 'cursor', 0.0):7.1f}] {msg}", flush=True)

    def __init__(self, video_id, duration, title, model, cache_dir):
        self.video_id, self.title, self.cache_dir = video_id, title, cache_dir
        self.video = self.play = f"youtube:{video_id}"
        self.model, self.L, self.lang = model, ae.LANGS["en"], "en"
        self.ahead = max(AHEAD_CAP, float(duration) + 1)  # the data that has arrived is the only limit
        self.duration = float(duration)
        n = int(self.duration * 16000) + 16000
        self.audio = np.zeros(n, np.float32)
        slots = int(self.duration / SLOT) + 2
        self.have_audio, self.have_frame = np.zeros(slots, bool), np.zeros(slots, bool)
        self.jpgs, self.feed_lock = {}, threading.Lock()
        self.imgs, self.text_waiting = {}, set()      # text_waiting: screen-text checks queued (Live.analysed_to)
        self.sub_marks, self.sub_to = [], 0.0          # [first slot, last slot, the reading (a future)]
        if SUB_READ:
            self.sub_pool = ThreadPoolExecutor(3)
            threading.Thread(target=self.sub_loop, daemon=True).start()
        self.prev_small, self.prev_people, self.still_run = None, [], 0
        self.cost_ms, self.reused, self.analysed = 0.0, 0, 0
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        from silero_vad import get_speech_timestamps, load_silero_vad
        self.torch, self.vad, self.speech_ts = torch, load_silero_vad(), get_speech_timestamps
        from ultralytics import YOLO
        self.yolo = ls.backends.yolo(os.environ.get("STORYBRIDGE_YOLO", str(ls.MODELS / "yolo11n.pt")))
        # every shot is asked about: the analysis waits for a free worker instead of skipping a shot (the extension
        # pauses its capture while the analysis is more than a minute behind)
        self.pool, self.max_pending, self.wait_for_worker = ThreadPoolExecutor(STREAM_WORKERS), STREAM_WORKERS, True
        self.cast = ls.Cast(self)
        self.lock = threading.Lock()
        self.t, self.at, self.playing, self.wps = 0.0, time.time(), False, ls.WORDS_PER_S
        self.cursor, self.vad_until, self.speech = 0.0, 0.0, []
        self.probs = np.full(n // ls.WIN, np.nan, np.float32)
        self.vad_pos = 0
        self.frames = {}
        self.shot, self.shot_hist, self.shot_start, self.asked = 0, None, 0.0, -1
        self.returned_shot, self.angles, self.returns = None, ls.rd.AngleMemory(), 0
        self.lines, self.log, self.last_text, self.pending, self.hists = [], [], "", 0, {}
        self.sched_lock, self.drops = threading.Lock(), {}
        self.ask_cap, self.ask_lock = FrameCap(self), threading.Lock()
        self.last_seen, self.saved = time.time(), False
        threading.Thread(target=self.loop, daemon=True).start()
        if NAMES_FROM_WIKI:
            threading.Thread(target=self.wiki_fetch, daemon=True).start()

    # ---- what the scout sent ------------------------------------------------------------------------------
    def feed(self, frames, audio):
        now = time.time()
        if frames or audio:
            self.last_feed = now
        if now - getattr(self, "_said", 0) > 30:          # what arrives, in the terminal: first batch, then every 30 s
            self._said = now
            print(f"[{self.video_id}] batch: {len(frames)} frames, {len(audio)} sound chunks · "
                  f"have to {self.received_to(self.cursor):.1f} s (frames to {self.covered_to(self.have_frame, self.cursor):.1f}, "
                  f"sound to {self.covered_to(self.have_audio, self.cursor):.1f}) · analysed to {self.cursor:.1f} s · "
                  f"viewer at {self.now():.1f} s", flush=True)
        with self.feed_lock:
            for f in frames:
                t = float(f["t"])
                if 0 <= t <= self.duration + 1:
                    k = int(round(t / SLOT))
                    self.jpgs[k] = base64.b64decode(f["jpg"].split(",")[-1])
                    if ASK_FRAMES and abs(t - round(t)) < SLOT / 2:   # one a second, for later questions (Cached)
                        try:
                            d = frames_dir(self.cache_dir, getattr(self, "cache_name", self.video_id))
                            d.mkdir(parents=True, exist_ok=True)
                            (d / f"{int(round(t))}.jpg").write_bytes(self.jpgs[k])
                        except OSError:
                            pass
                    if k < len(self.have_frame):
                        self.have_frame[k] = True
                        # one picture per half second is asked for, but a late frame can land a slot further on:
                        # a hole of up to 1 s between two received pictures is covered by the nearer of them
                        j = k - 1
                        while j >= 0 and k - j <= 2 and not self.have_frame[j]:
                            j -= 1
                        if j >= 0 and self.have_frame[j] and k - j <= 3:
                            self.have_frame[j:k] = True
            for c in audio:
                t0, sr = float(c["t0"]), float(c["sr"])
                pcm = np.frombuffer(base64.b64decode(c["pcm"]), np.int16).astype(np.float32) / 32768
                if len(pcm) < 2 or sr <= 0:
                    continue
                t1 = t0 + len(pcm) / sr
                grid = np.arange(int(np.ceil(max(0, t0) * 16000)), int(min(t1, self.duration) * 16000))
                if len(grid):                          # film-time samples -> 16 kHz (VAD needs nothing finer)
                    self.audio[grid] = np.interp(grid / 16000, t0 + np.arange(len(pcm)) / sr, pcm)
                    # sound arrives as back-to-back chunks of ~0.5 s that do not line up with the half-second slots:
                    # a slot counts as heard once any part of it is (its neighbour chunk brings the rest)
                    a, b = int(np.floor(t0 / SLOT)), int(np.ceil(t1 / SLOT))
                    self.have_audio[max(0, a):max(0, min(b, len(self.have_audio)))] = True
        if len(self.jpgs) > 2400:                       # > 20 min of frames: keep recent ones and the lines' own
            keep = {int(round(l["seen"] / SLOT)) + d for l in self.lines for d in (-2, -1, 0, 1, 2)}
            lo = int(max(0.0, self.cursor - 600) / SLOT)
            with self.feed_lock:
                for k in [k for k in self.jpgs if k < lo and k not in keep]:
                    del self.jpgs[k]
        return self.received_to(self.cursor)

    def covered_to(self, have, t):
        """How far data has arrived, contiguously from t. A hole of up to 2 s (a lost batch, a stall, a late frame)
        followed by data is stepped over: VAD hears it as silence, analysis finds no picture there and moves on;
        a longer hole is the edge of what has arrived."""
        k, n = int(max(0.0, t) / SLOT), len(have)
        while k < n:
            if have[k]:
                k += 1
                continue
            j = k
            while j < n and not have[j] and j - k < 4:
                j += 1
            if j < n and have[j]:
                k = j
            else:
                break
        return min(k, n) * SLOT

    def received_to(self, t):
        return min(self.duration, self.covered_to(self.have_frame, t), self.covered_to(self.have_audio, t))

    # ---- Live hooks ----------------------------------------------------------------------------------------
    def end_fill(self):
        """The film's last seconds that never arrive: v91 stopped at 26:53 of 26:58 (pictures and sound in to about
        there, the player stopped short of the end) and "finishing the story" waited for them for ever. Once what
        has arrived reaches within END_TAIL s of the end and nothing has come for END_IDLE s, the rest is taken as
        arrived: no picture there, silence (analysis moves on over a hole as it does elsewhere)."""
        if getattr(self, "_end_filled", False):
            return
        edge = self.received_to(self.cursor)
        if edge < self.duration - END_TAIL or time.time() - getattr(self, "last_feed", time.time()) < END_IDLE:
            return
        a = int(edge / SLOT)
        with self.feed_lock:
            self.have_frame[a:] = True
            self.have_audio[a:] = True
        self._end_filled = True
        self.note(f"the last {self.duration - edge:.1f} s never arrived (nothing for {END_IDLE:.0f} s): taken as the end")

    def horizon(self):
        """As far as the scout has delivered both pictures and sound, from where analysis stands."""
        self.end_fill()
        start = max(self.cursor, self.now())
        return min(self.duration, self.now() + self.ahead, self.received_to(start),
                   self.covered_to(self.have_audio, self.vad_until))

    def frame(self, t):
        k = int(round(max(0.0, t) / SLOT))
        for d in (0, 1, -1, 2, -2):
            j = self.jpgs.get(k + d)
            if j:
                return cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
        return None

    def update_speech(self, until):
        ls.Live.update_speech(self, until)
        cs = getattr(self, "caption_speech", None)
        if cs:                                        # dialogue = what VAD hears OR what the captions say is said
            merged = []
            for a, b in sorted(self.speech + cs):
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            self.speech = merged
        if getattr(self, "asr_mode", False):
            self.speech = self.speech_with_words(self.speech)
        # the end: the extension stops its player 2.5 s short of it (an ended video makes YouTube play the next one)
        # and analysis moves in 1-s steps, so "the whole film" is up to END_SLACK s before the last frame
        if not self.saved and self.cursor >= self.duration - END_SLACK and self.vad_until >= self.duration - END_SLACK:
            n = max(1, int((self.duration - END_SLACK) / SLOT))   # the last seconds never arrive (see above)
            if self.have_frame[:n].mean() >= 0.95 and self.have_audio[:n].mean() >= 0.95:   # all of it, not a part
                self.saved, self.saved_at = True, time.time()
                threading.Thread(target=self.save, daemon=True).start()
            else:
                self.saved = True
                self.not_cached = (f"only {self.have_frame[:n].mean():.0%} of the pictures arrived "
                                   f"(the tab was hidden?): prepare it again")
                self.note(f"not cached: only {self.have_frame[:n].mean():.0%} of the pictures and "
                          f"{self.have_audio[:n].mean():.0%} of the sound arrived")

    def alone_in_shot(self, name, t):
        """The line's shot (same shot id, within 30 s) shows one recognised character only, and it is this name's
        face: a line about the one person in it may keep the name though the face was turned away at that second
        (v89 took 小美 out of "小美 lowers her head" and "lies on her back", 10:14 and 10:50, her face known
        seconds before in the same shot: she was named once in the whole film)."""
        f = self.frames.get(int(t)) or self.frames.get(int(t) + 1)
        if not f or f.get("shot") is None:
            return False
        ids = set()
        for k in range(int(t) - 30, int(t) + 31):
            g = self.frames.get(k)
            if g and g.get("shot") == f["shot"]:
                ids |= set(g.get("people") or [])
        mine = {p["id"] for p in self.cast.people if p.get("name") == name}
        return bool(ids) and ids <= mine

    def name_guard(self):
        """Last, before the cache: every name in a line must rest on something. Kept if the look named the person
        (a face, or clothes: evidence named_by), a dialogue quote names them (a fix), or that character's face is
        on screen with everyone in the picture recognised. Otherwise the name becomes "he" / "she" (the team: a
        wrong name is worse than none; a test film called the sick 小美 阿珠 from the dialogue)."""
        people = {p["id"]: p for p in self.cast.people}
        names = {p["name"]: p for p in self.cast.people if p.get("name")}
        if not names:
            return
        n_fixed = 0
        for l in self.lines:
            if l.get("screen_text") or not l.get("text"):
                continue
            ev = l.get("evidence") if isinstance(l.get("evidence"), dict) else {}
            if ev.get("named_by"):
                continue
            quote = str(l.get("fixed_by") or "")
            on = set().union(*[set(self.frames.get(int(l["seen"]) + d, {}).get("people", [])) for d in (0, 1)])
            on_names = {people[k].get("name") for k in on if k in people}
            seen_n = [x for x in (ev.get("people_seen") or []) if x is not None]
            everyone = not seen_n or max(seen_n) <= len(on)
            new = l["text"]
            for n, p in names.items():
                if n not in new or n in quote or (n in on_names and everyone) or \
                        ((not seen_n or max(seen_n) <= 1) and self.alone_in_shot(n, l["seen"])):
                    continue
                lab = (p.get("label") or "").lower()
                she = bool(re.search(r"\b(woman|girl|lady|grandmother)\b", lab))
                he = bool(re.search(r"\b(man|boy|grandfather)\b", lab)) and not she
                subj, obj, pos = ("she", "her", "her") if she else ("he", "him", "his") if he else ("someone", "someone", "someone's")
                new = re.sub(rf"^{re.escape(n)}'s\b", pos.capitalize(), new)
                new = re.sub(rf"^{re.escape(n)}\b", subj.capitalize(), new)
                # the subject of a later clause ("while 阿明 stands" became "while him stands", v92)
                new = re.sub(rf"\b(while|as|and|when|then|but|because|after|before|until|so|where|whom?) {re.escape(n)}\b(?!'s)",
                             rf"\1 {subj}", new)
                new = re.sub(rf"{re.escape(n)}'s\b", pos, new)
                new = new.replace(n, obj)
            if new != l["text"]:
                self.note(f"name not shown in the picture, left out: {l['text']} → {new}")
                ev["unnamed_from"] = l["text"]
                l["evidence"], l["text"] = ev, new
                for k in ("say", "zh", "say_zh", "zh_of"):
                    l.pop(k, None)                    # said again from the new words (Chinese made again below)
                n_fixed += 1
        if n_fixed:
            self.note(f"name guard: {n_fixed} lines without evidence for their name")
        return n_fixed

    def big_seen(self, l, verb):
        """BIG_CHECK on four frames around the line's moment: "yes", "no" or "unclear" (no frames or no answer)."""
        imgs = [im for im in (self.frame(l["seen"] + d) for d in (-1, 0, 1, 2)) if im is not None]
        if len(imgs) < 2:
            return "unclear"
        kind = next((k for v, k in BIG_KINDS if re.search(v, verb, re.I)), None)
        try:
            if kind:                                  # blind: the claim is not shown to the model (see BIG_BLIND)
                r = ls.backends.vlm(self.model, BIG_BLIND.format(n=len(imgs)), [ae.jpg(im, 768) for im in imgs],
                                    max_tokens=80, temperature=0.0).strip()
                if not r:
                    raise ValueError("empty answer")
                (l.setdefault("evidence", {})).setdefault("checks", []).append(f"seen again, blind: {r[:160]}")
                return "yes" if re.search(kind, r, re.I) else "no"
            r = ls.backends.vlm(self.model, BIG_CHECK.format(n=len(imgs), text=l["text"], verb=verb),
                                [ae.jpg(im, 768) for im in imgs], max_tokens=80, temperature=0.0)
            v = str(json.loads(re.search(r"\{.*\}", r, re.S).group(0)).get("shown", "")).lower()
        except Exception as e:
            self.note(f"big-claim check: no answer ({e})")
            return "unclear"
        return v if v in ("yes", "no") else "unclear"

    def hold_line(self, l, why):
        """Not said (kept for the AD wiki), with its later parts if it was split."""
        for x in [l] + [o for o in self.lines if o.get("part_of") is not None and o.get("part_of") == l.get("id")]:
            x["say_at"], x["state"], x["importance"] = None, why, 2
        (l.setdefault("evidence", {})).setdefault("checks", []).append(why)
        self.note(f"{why}: {l.get('text')}")

    def said_once(self):
        """The same thing said twice within SAID_AGAIN s ("A woman covers her mouth with her hand." at 20:40, again at
        20:42 of v90): the later one is held. Returns how many."""
        said = sorted((l for l in self.lines if l.get("say_at") is not None and not l.get("part_of")
                       and not l.get("screen_text") and l.get("text")), key=lambda l: l["seen"])
        n = 0
        for i, b in enumerate(said):
            for a in said[max(0, i - 3):i]:
                if a.get("say_at") is None or b["seen"] - a["seen"] > SAID_AGAIN:
                    continue
                if min(ls.dg.similar(b["text"], a["text"], "en"), ls.dg.similar(a["text"], b["text"], "en")) >= 0.6:
                    self.hold_line(b, f"held: said already at {ls.ae_fmt(a['seen'])}")
                    n += 1
                    break
        return n

    def writing_once(self):
        """WRITING_AGAIN: writing said twice (the same characters, all or most of them) within WRITING_AGAIN s is
        said once, in its fuller reading; the other is held (kept for the AD wiki). Returns how many were held."""
        said = sorted((l for l in self.lines if l.get("say_at") is not None and ls.writing_of(l.get("text"))),
                      key=lambda l: l["seen"])
        n = 0
        for i, b in enumerate(said):
            wb = ls.writing_of(b["text"])
            for a in said[:i]:
                if a.get("say_at") is None or b.get("say_at") is None or b["seen"] - a["seen"] > WRITING_AGAIN:
                    continue
                wa = ls.writing_of(a["text"])
                if not (wa <= wb or wb <= wa or len(wa & wb) / min(len(wa), len(wb)) >= 0.6):
                    continue
                drop, keep = (a, b) if len(wa) < len(wb) else (b, a)      # the fuller reading is said; tie: the first
                drop["say_at"], drop["state"], drop["importance"] = None, f"held: the same writing as at {ls.ae_fmt(keep['seen'])}", 2
                (drop.setdefault("evidence", {})).setdefault("checks", []).append(
                    f"the same writing as at {ls.ae_fmt(keep['seen'])} ({keep['text']}): said once")
                self.note(f"writing said once: {drop['text']} (kept {ls.ae_fmt(keep['seen'])}: {keep['text']})")
                n += 1
                if drop is b:
                    break
        return n

    def unsure_lines(self):
        """Last checks before the cache, each with what it rests on (寧缺勿錯: a line that may be wrong is held for the
        AD wiki, not said):
        - a big claim (a fall, crying not heard, a blow, a throw, a death) not plainly seen on a second look is held;
        - the same writing, or the same description, said twice close together: said once;
        - a character the story says has died is not named again after it, except in a portrait (24:09);
        - a line with no Chinese (its translation refused: camera words, cut off) is not said in Chinese."""
        cry = re.compile(r"\b(cr(?:y|ies|ying)|sob\w*|weep\w*|tears?)\b", re.I)
        heard = [t for t, lab, _ in self.sound_events(0, self.duration + 1) if re.search(r"crying|sobbing|whimper", lab, re.I)]
        held = renamed = 0
        for l in self.lines:
            ev = l.get("evidence") or {}
            m = BIG.search(l.get("text") or "")
            if l.get("say_at") is None or l.get("fixed_by") or l.get("part_of") or l.get("screen_text") or not m:
                continue
            if cry.search(m.group(0)) and any(abs(t - l["seen"]) <= 4 for t in heard):
                continue                              # crying heard then: no second look needed
            seen = "no" if CRY_HEARD and cry.search(m.group(0)) else self.big_seen(l, m.group(0))
            ev.setdefault("checks", []).append(f"big claim ({m.group(0)}) looked at again: {seen}")
            l["evidence"] = ev
            if seen != "yes":
                self.hold_line(l, f"held: {m.group(0)} not plainly seen on a second look ({seen})")
                held += 1
        held += self.writing_once()
        held += self.said_once()
        died = {}
        for l in self.lines:                          # the story's own word, with its quote (story pass, revise pass)
            if l.get("fixed_by") or l.get("revised_from"):
                for n in self.cast_names():
                    if n in l["text"] and memory.STATE[0][1].search(l["text"]):
                        died[n] = min(died.get(n, 1e9), float(l["seen"]))
        for l in self.lines:
            for n, t in died.items():
                if float(l["seen"]) > t + 3 and n in l["text"] and not re.search(r"portrait|photo|picture|frame|相框|遺照|照片", l["text"], re.I):
                    l.setdefault("renamed_from", l["text"])
                    l["text"] = re.sub(re.escape(n) + r"(?:'s)?", "someone", l["text"]).replace("someone", "Someone", 1) \
                        if l["text"].startswith(n) else re.sub(re.escape(n), "someone", l["text"])
                    if l.get("say"):
                        l["say"] = l["text"]
                    (l.setdefault("evidence", {})).setdefault("checks", []).append(f"{n} has died at {ls.ae_fmt(t)}: not named after")
                    renamed += 1
        if getattr(self, "out_lang", "en") == "zh":
            todo = [l for l in self.lines if l.get("renamed_from") and l.get("zh_of") != l["text"]]
            for i in range(0, len(todo), 10):
                self.zh_run(todo[i:i + 10])
            for l in self.lines:
                if l.get("say_at") is not None and (not l.get("zh") or l.get("zh_of") != l["text"]) and not l.get("part_of"):
                    l["say_at"], l["state"] = None, "held: no Chinese for it"
                    held += 1
        self.note(f"unsure lines: {held} held, {renamed} not named after a death")

    def cast_names(self):
        return sorted({p["name"] for p in self.cast.people if p.get("name")})

    def finish_lines(self):
        """Once the whole film is in. Each line's evidence gets who is speaking then, by voiceprint (a hint for the
        describer, never a name put in the line: a voice is linked to a face only by long co-occurrence) and the
        sounds heard then. Each line said gets its ducking level: the film turned down more where it is loud
        (music, a crowd), less where it is quiet, so the voice stands out by about the same amount everywhere."""
        a = getattr(self, "audio", None)
        if a is None or not len(a):
            return
        n = len(a) // 8000                            # loudness per half second (RMS)
        rms = np.sqrt((a[:n * 8000].reshape(n, 8000).astype(np.float64) ** 2).mean(axis=1))
        heard = rms[rms > 1e-4]
        med = float(np.median(heard)) if len(heard) else None
        snd = getattr(self, "sound_list", [])
        names = {p["id"]: (p.get("name") or self.cast.label(p["id"])) for p in self.cast.people}
        for l in self.lines:
            ev = l.get("evidence") if isinstance(l.get("evidence"), dict) else {}
            sp = self.speaker_at(l["seen"]) if hasattr(self, "speaker_at") else None
            if sp and names.get(sp):
                ev["speaking"] = f"{names[sp]} (voiceprint)"
            near = sorted({lab for t, lab, _ in snd if abs(t + sounds.WIN / 2 - l["seen"]) <= 3})
            if near:
                ev["sounds"] = near
            if ev:
                l["evidence"] = ev
            if l.get("say_at") is not None and med:
                k0 = int(l["say_at"] / 0.5); k1 = max(k0 + 1, int((l["say_at"] + (l.get("dur") or 2)) / 0.5))
                loud = float(rms[k0:k1].mean()) if k0 < len(rms) else med
                duck = 0.35 * (med / max(loud, 1e-4)) ** 0.5
                duck = min(0.6, max(0.2, duck))
                if l.get("over_quiet"):
                    duck = min(duck, 0.3)             # over the dialogue: the words must come through
                l["duck"] = round(duck, 2)

    def save(self):
        """The whole video is analysed: keep its lines for the next viewer (and what the model was asked)."""
        self.saved = True
        time.sleep(20)                                # let the last descriptions finish and be scheduled
        until = time.time() + 900                     # and the story pass reach the end (ranking, the rescue review)
        while (getattr(self, "story_to", 0.0) < self.duration - 3 or getattr(self, "_story_busy", False)
               or getattr(self, "asr_todo", None) or self.text_waiting or getattr(self, "event_waiting", None)) \
                and time.time() < until and not getattr(self, "closed", False):
            # the finishing passes go on without the viewer's page (it may be closed once every picture is in):
            # what its ticks would start, started here
            due = self.story_due()
            if due:
                threading.Thread(target=self.story_run, args=due, daemon=True).start()
            if getattr(self, "out_lang", "en") == "zh":
                self.zh_due()
            time.sleep(2)
        if getattr(self, "closed", False):            # stopped half way: never kept as if it were complete
            self.not_cached = "the session closed before the finishing passes were done"
            self.note(f"not cached: the session closed before the finishing passes were done")
            return
        self.schedule()
        self.learn_names()                            # the whole film seen: the final word on names
        try:
            if self.name_guard() and getattr(self, "out_lang", "en") == "zh":
                todo = [l for l in self.lines if (l.get("evidence") or {}).get("unnamed_from") and l.get("zh_of") != l["text"]]
                for i in range(0, len(todo), 10):     # the lines whose names were left out, in Chinese again
                    self.zh_run(todo[i:i + 10])
        except Exception as e:
            self.note(f"name guard error: {e}")
        try:
            self.unsure_lines()
        except Exception as e:
            self.note(f"unsure lines error: {e}")
        try:
            self.finish_lines()
        except Exception as e:                        # evidence and loudness are extras: never stop the cache
            self.note(f"evidence/loudness error: {e}")
        # the Chinese names no one the English does not, whatever path made it (v92: a single-line translation and a
        # line un-named after it was translated kept 「小美躺在枕頭上」 for "A woman lies on a pillow")
        cast_names = sorted({p["name"] for p in self.cast.people if p.get("name")})
        for l in self.lines:
            en = f"{l.get('say') or ''} {l.get('text') or ''}"
            for k in ("zh", "say_zh"):
                if l.get(k):
                    l[k] = zh.no_new_names(en, l[k], cast_names)
        keep = [{k: l.get(k) for k in ("id", "text", "say", "seen", "key", "recap", "say_at", "dur", "zh", "zh_of", "say_zh",
                                       "over_quiet", "must", "rescued_from", "importance", "history", "reviewed",
                                       "evidence", "renamed_from", "revised_from", "redundant", "duck")}
                for l in self.lines if l.get("say_at") is not None]     # a line is only ever said in its gap
        # the lines that found no place (no pause, too late, held back): a describer may still place them (AD wiki)
        held = [dict({k: l.get(k) for k in ("id", "text", "say", "seen", "key", "zh", "zh_of", "say_zh", "importance",
                                            "screen_text", "history", "reviewed", "evidence", "redundant")}, say_at=None, held=str(l.get("state", "")))
                for l in self.lines if l.get("say_at") is None and not l.get("part_of") and l.get("text")
                and not str(l.get("state", "")).startswith(("dropped", "skipped"))]
        doc = {"version": CACHE_VERSION, "model": self.model, "video_id": self.video_id, "title": self.title, "duration": self.duration, "made": time.time(),
               "lines": keep, "held": held,
               # the AI's own result, frozen: describers' edits change "lines" and "held" only (honest: both kept)
               "original": json.loads(json.dumps({"lines": keep, "held": held})),
               "story": getattr(self, "story_snaps", []), "speech": [(round(a, 2), round(b, 2)) for a, b in self.speech],
               "key_speech": [(round(a, 2), round(b, 2)) for a, b in getattr(self, "key_speech", [])],
               "cast": [{"id": p["id"], "label": p["label"], "name": p.get("name")} for p in self.cast.people if p.get("label") or p.get("name")],
               "name_evidence": getattr(self, "name_evidence", None),   # why each name went where
               "rescue_review": getattr(self, "rescue_review", None),   # stage two: each not-placed line, reviewed
               "revisions": getattr(self, "revisions", None),           # hindsight: lines the whole story corrected
               "name_check": getattr(self, "name_check", None),         # one person, one name
               "cost": {"shots": self.shot, "model": ls.backends.stats(), "dialogue_lines": len(self.said())},
               "event_stats": getattr(self, "event_stats", None), "text_gate": getattr(self, "text_gate", None),
               "memory": self.film_memory().to_json()}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cf = self.cache_dir / f"{getattr(self, 'cache_name', self.video_id)}.json"
        doc["say_over_all"] = self.say_over_all
        # how much of the film is described: the seconds said over its length
        doc["ad_ratio"] = round(sum(float(l.get("dur") or 0) for l in keep) / max(1.0, self.duration), 3)
        self.note(f"described {doc['ad_ratio']:.0%} of the film ({len(keep)} lines, "
                  f"{sum(1 for l in keep if l.get('over_quiet'))} over the dialogue)")
        cf.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        self.cached_done = True
        self.note(f"cached {len(keep)} lines for {self.video_id}")

    def tick(self, t, playing, seeked, wps=None, lang=None, cps=None):
        self.last_seen = time.time()
        self.set_lang(lang, cps)
        if getattr(self, "out_lang", "en") == "zh":
            self.zh_due()
        due = self.story_due()
        if due:
            threading.Thread(target=self.story_run, args=due, daemon=True).start()
        if getattr(self, "mentions", None) and time.time() - getattr(self, "_named_at", 0) > 15:
            self._named_at = time.time()              # more of the film seen: the evidence for names grows
            threading.Thread(target=self.voices_and_names, daemon=True).start()
        r = ls.Live.tick(self, t, playing, seeked, wps)
        r.update(received_to=round(self.received_to(self.cursor), 1), duration=self.duration, cached=False,
                 story_to=round(getattr(self, "story_to", 0.0), 1), **story_upto(getattr(self, "story_snaps", []), t),
                 story_stats=getattr(self, "story_stats", None), asr_stats=getattr(self, "asr_stats", None),
                 names_heard=sorted({n for n, _, _ in getattr(self, "mentions", [])}),
                 name_evidence=getattr(self, "name_evidence", None), voice_stats=getattr(self, "voice_stats", None),
                 quality="loading", finishing=getattr(self, "hold_why", None))
        # the dialogue the story, names and review read (subtitles read off the picture, or captions): sent whole
        # when it has grown, for the panel's "Dialogue" list (the listener checks it is all there and right)
        said = self.said()
        r["dialogue_n"] = len(said)
        r["vlm_stats"], r["shots"] = ls.backends.stats(), self.shot   # the model's cost so far (one server: all sessions)
        if len(said) != getattr(self, "_dialogue_sent", -1) or seeked:
            self._dialogue_sent = len(said)
            r["dialogue"] = [{"start": c["start"], "text": c["text"]} for c in said]
        # what has arrived, half-second by half-second from the analysis point: B both, F picture only, A sound only, . none
        k0 = int(max(0.0, self.cursor) / SLOT)
        r["cov"] = "".join("B" if self.have_frame[k] and self.have_audio[k] else "F" if self.have_frame[k] else
                           "A" if self.have_audio[k] else "." for k in range(k0, min(len(self.have_frame), k0 + 48)))
        sc = getattr(self, "scout_status", None)
        r["scout"] = {k: v for k, v in sc.items() if k != "at"} if sc and time.time() - sc["at"] < 10 else None
        r["ad_done"] = bool(getattr(self, "cached_done", False))   # the AD wiki opens only now
        r["not_cached"] = getattr(self, "not_cached", None)          # why it never will (told in the panel)
        r["version"] = getattr(self, "version", "edited")
        if r["ad_done"] and r["version"] == "original":
            # the AI's original, as the cache froze it: the lines of this session are the edited version (the
            # switch showed the describers' edits as "AI original" in the tab that prepared the film)
            if getattr(self, "_original", None) is None:
                try:
                    cf = self.cache_dir / f"{getattr(self, 'cache_name', self.video_id)}.json"
                    self._original = json.loads(cf.read_text()).get("original") or {}
                except (OSError, ValueError):
                    self._original = {}
            o = self._original
            if o.get("lines") is not None:
                r["lines"] = o["lines"] + [dict(l, state="held") for l in o.get("held", [])]
                r["valid"] = [l["id"] for l in o["lines"] if abs(float(l["seen"]) - t) < 10]
        r["edited"] = sum(1 for l in self.lines if wiki_changed(l)) if r["ad_done"] else 0
        return r

    # ---- dialogue = real words (videos without captions) ----------------------------------------------------
    def speech_with_words(self, speech):
        """The voice detector's pieces that have words in them. Each piece is cut into parts of at most ASR_PIECE s
        and each part is checked once, when the detector has finished with it; until then it counts as dialogue
        (rather silent than over someone speaking)."""
        if not hasattr(self, "asr_seen"):
            self.asr_seen, self.asr_todo, self.asr_lock = {}, [], threading.Lock()
            threading.Thread(target=self.asr_loop, daemon=True).start()
        final, out = self.vad_until - ls.EDGE, []
        for a, b in speech:
            n = max(1, int(np.ceil((b - a) / ASR_PIECE)))
            for i in range(n):
                x, y = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                key = (round(x, 2), round(y, 2))
                v = self.asr_seen.get(key)
                if v is None and y <= final:
                    with self.asr_lock:
                        if key not in self.asr_seen:
                            self.asr_seen[key] = "todo"; self.asr_todo.append(key)
                if v == "words" and getattr(self, "sub_seen", {}).get(key) is False and self.subtitled():
                    continue                          # words heard, but no subtitle on screen: rain, music, noise
                if v != "none":
                    out.append((x, y))
        merged = []
        for x, y in out:
            if merged and x <= merged[-1][1] + 0.01:
                merged[-1] = (merged[-1][0], max(merged[-1][1], y))
            else:
                merged.append((x, y))
        return merged

    def asr_loop(self):
        while not getattr(self, "closed", False):
            with self.asr_lock:
                key = self.asr_todo.pop(0) if self.asr_todo else None
            if key is None:
                time.sleep(0.2); continue
            x, y = key
            try:
                said = asr.words(self.audio[int(max(0.0, x - 0.1) * 16000):int((y + 0.1) * 16000)])
            except Exception as e:                    # no Whisper: the voice detector's word stands
                self.note(f"asr error: {type(e).__name__}: {e}")
                said = "?"
            if said and SUB_CHECK:
                if not hasattr(self, "sub_seen"):
                    self.sub_seen = {}
                self.sub_seen[key] = self.has_subtitle(x, y)
                if self.sub_seen[key] is False:
                    self.note(f"voice {x:.1f}-{y:.1f}s: words {said[:40]!r} but no subtitle on screen")
            self.asr_seen[key] = "words" if said else "none"
            st = getattr(self, "asr_stats", {"words": 0, "none": 0})
            st["words" if said else "none"] += 1; self.asr_stats = st
            if not said:                              # a gap may have opened: place the waiting lines again
                self.schedule()

    # ---- the subtitles burned into the picture, read as they change --------------------------------------------
    @staticmethod
    def sub_ink(img):
        """The thin bright strokes of the bottom band (a white top-hat: brighter than what is around them), small
        (80 x 12), and their share of the band. Plain "bright pixels" missed the subtitles in a test film: in a 640-px
        frame they are 10 px high with 1-px strokes, 0.02 % of the band."""
        band = cv2.cvtColor(img[int(img.shape[0] * SUB_BAND):], cv2.COLOR_BGR2GRAY)
        top = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        ink = ((top > 40) & (band > 150)).astype(np.float32)
        return cv2.resize(ink, (80, 12), interpolation=cv2.INTER_AREA) > 0.08, float(ink.mean())

    def sub_read(self, img):
        band = img[int(img.shape[0] * SUB_BAND):]
        try:
            r = ls.backends.vlm(self.model, SUB_READ_PROMPT, [ae.jpg(band, 1280)], max_tokens=60).strip().strip('"「」')
        except Exception as e:
            self.note(f"subtitle reading error: {e}")
            return ""
        return "" if not r or re.match(r"\W*none\b", r, re.I) or len(r) > 80 else r

    def sub_loop(self):
        """Every half second of film as it arrives: the bottom band compared with the one before; a new subtitle
        (its text pixels changed) is read by the model, the same one only lengthened."""
        k, prev, last = 0, None, None
        end = int(self.duration / SLOT)
        while k <= end and not getattr(self, "closed", False):
            if self.captioned():                      # the video's own captions are the dialogue: nothing to read
                k += 1; self.sub_to = k * SLOT        #
                continue
            j = self.jpgs.get(k)
            if j is None:
                if self.received_to(k * SLOT) > k * SLOT + 2 or (k < len(self.have_frame) and self.have_frame[k]):
                    k += 1; continue                  # a hole (or covered by a neighbour): on
                time.sleep(0.2); continue
            img = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                k += 1; continue
            sig, ink = self.sub_ink(img)
            if ink < SUB_INK or not sig.any():
                last = prev = None                    # nothing written: a subtitle (if any) ended
            else:
                same = prev is not None and (sig & prev).sum() / max(1, (sig | prev).sum()) >= SUB_SAME
                if same and last is not None:
                    last[1] = k
                else:
                    last = [k, k, self.sub_pool.submit(self.sub_read, img)]
                    self.sub_marks.append(last)
                prev = sig
            k += 1
            self.sub_to = k * SLOT

    def crowd_spans(self):
        """Where a group talks (CROWD_TURNS): [(start, end)], worked out again when the dialogue or lines grow."""
        said = self.said()
        key = (len(said), len(self.lines))
        if getattr(self, "_crowd_key", None) == key:
            return self._crowd
        said = sorted(said, key=lambda c: c["start"])
        spans = []
        for i in range(len(said) - CROWD_TURNS + 1):
            a, z = said[i], said[i + CROWD_TURNS - 1]
            if z["start"] - a["start"] <= CROWD_WINDOW:
                if spans and a["start"] <= spans[-1][1] + 1.0:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], z["end"]))
                else:
                    spans.append((a["start"], z["end"]))
        seen = [(l["seen"], l["text"]) for l in list(self.lines) if not l.get("screen_text")]
        self._crowd = [(a, b) for a, b in spans
                       if any(a - CROWD_NEAR <= t <= b + CROWD_NEAR and GROUP.search(x) for t, x in seen)]
        self._crowd_key = key
        return self._crowd

    def crowd_at(self, t):
        return any(a <= t <= b for a, b in self.crowd_spans())

    def captioned(self):
        """The video has captions with words (YouTube's own track): they are the dialogue."""
        return bool(getattr(self, "captions", None)) and not getattr(self, "asr_mode", False)

    def subs(self):
        """The subtitles read so far: [{start, end, text}], one per line of dialogue (the same text joined)."""
        out = []
        for a, b, f in list(self.sub_marks):
            if not f.done():
                continue
            text = f.result()
            if not text:
                continue
            if out and out[-1]["text"] == text and a * SLOT - out[-1]["end"] <= 1.0:
                out[-1]["end"] = round((b + 1) * SLOT, 1)
            else:
                out.append({"start": round(a * SLOT, 1), "end": round((b + 1) * SLOT, 1), "text": text})
        return out

    def subs_pending(self):
        return any(not f.done() for _, _, f in list(self.sub_marks))

    def subtitled(self):
        """The film's dialogue is burned into the picture (no captions with words, subtitles read off it)."""
        return SUB_CHECK and (len(self.subs()) >= SUB_MIN or len(getattr(self, "burned", [])) >= SUB_MIN)

    def has_subtitle(self, x, y):
        """A subtitle on screen during x..y (two frames): True / False / None (no frames, no answer)."""
        if SUB_READ and self.sub_to >= y + 1 and not self.subs_pending():
            return any(c["start"] < y and x < c["end"] for c in self.subs())   # read already: no question
        # the bottom third of three frames, one under another, large: in a whole frame made small, the subtitles at
        # in a test film were missed and real dialogue counted as noise. Any text there (a sign too) = dialogue
        imgs = [im for im in (self.frame(x + (y - x) * f) for f in (0.2, 0.5, 0.8)) if im is not None]
        if not imgs:
            return None
        strips = [im[int(im.shape[0] * 0.65):] for im in imgs]
        w = min(s_.shape[1] for s_ in strips)
        sheet = np.vstack([cv2.resize(s_, (w, int(s_.shape[0] * w / s_.shape[1]))) for s_ in strips])
        try:
            r = ls.backends.vlm(self.model, SUB_PROMPT.format(n=len(imgs)), [ae.jpg(sheet, 1280)], max_tokens=5)
        except Exception as e:
            self.note(f"subtitle check error: {e}")
            return None
        return True if re.match(r"\W*yes", r, re.I) else False if re.match(r"\W*no", r, re.I) else None

    # ---- Traditional Chinese: the checked lines, translated, placed by their Chinese length -----------------
    def set_lang(self, lang, cps=None):
        if cps and 1.5 < float(cps) < 9:              # the page measured its Chinese voice
            self.cps = float(cps)
        lang = "zh" if lang == "zh" else "en" if lang else getattr(self, "out_lang", "en")
        if lang == getattr(self, "out_lang", "en"):
            return
        self.out_lang = lang
        now = self.now()
        with self.sched_lock:                         # lines not yet spoken are placed again for the other language
            for l in self.lines:
                if l.get("say_at") is not None and l["say_at"] > now + 1 and str(l.get("state", "")).startswith("scheduled"):
                    l["say_at"], l["state"] = None, "waiting"
        self.note(f"language: {lang}")
        self.schedule()

    def say_dur(self, l, say, recap):
        if getattr(self, "out_lang", "en") != "zh":
            return ls.Live.say_dur(self, l, say, recap)
        if l.get("zh_of") != l["text"] or not l.get("zh"):
            return None                               # waits for its translation
        head = ""
        if l.get("head"):                             # the scene header ("A temple." → 「寺廟。」), translated once
            head = getattr(self, "heads_zh", {}).get(l["head"])
            if not head:
                return None
        l["say_zh"] = head + (zh.JUST_NOW if recap else "") + l["zh"]
        return zh.dur(l["say_zh"], getattr(self, "cps", zh.ZH_CPS))

    def place_found(self, head):
        if not hasattr(self, "heads_zh"):
            self.heads_zh = {}
        if head not in self.heads_zh:
            try:
                z = zh.one(self.model, head, [])
                if z and zh.CJK.search(z) and len(z) <= 12:   # zh.one falls back to the English: not used
                    self.heads_zh[head] = z if z.endswith(("。", "，")) else z + "。"
            except Exception as e:
                self.note(f"header translation error: {e}")

    def analysed_to(self):
        """Pictures and screen text (Live.analysed_to); at the end also the names, decided on the whole film, and
        the lines they renamed translated again: Loading ends only then (the film starts with everyone named)."""
        a = ls.Live.analysed_to(self)
        if SUB_READ:                                  # the dialogue is read off the picture as far as analysed
            a = min(a, self.sub_to)
        if a < self.duration - END_SLACK - 1:
            return a
        hold = self.duration - END_SLACK - 3            # short of the end, as the page counts it (endLoading)
        self._end_at = getattr(self, "_end_at", None) or time.time()
        if time.time() - self._end_at > END_WAIT:       # never held for ever (a story pass that does not come)
            self.hold_why = None
            return a
        self.hold_why = "the story" if getattr(self, "story_to", 0.0) < self.duration - 3 else None
        if (NAMES_FROM_PAGE or NAMES_FROM_WIKI) and not getattr(self, "names_done", False):
            self.hold_why = self.hold_why or "the names"
            return min(a, hold)
        if not getattr(self, "rescue_done", False):    # the lines no silence took, decided before the film starts
            self.hold_why = self.hold_why or "the review of the lines not placed"
            return min(a, hold)
        if getattr(self, "out_lang", "en") == "zh" and any(
                l.get("zh_of") != l["text"] and l.get("zh_tried") != l["text"]
                and not str(l.get("state", "")).startswith(("dropped", "too late", "skipped")) for l in list(self.lines)):
            self.hold_why = "the Chinese"
            return min(a, hold)
        self.hold_why = None
        return a

    def zh_due(self):
        """Translate the lines that need it, a batch at a time, the ones nearest the viewer first."""
        if getattr(self, "_zh_busy", False):
            return
        now = self.now()
        todo = [l for l in self.lines if l.get("zh_of") != l["text"] and l.get("zh_tried") != l["text"]
                and not str(l.get("state", "")).startswith(("dropped", "too late", "skipped"))]
        if not todo:
            return
        todo.sort(key=lambda l: (l["seen"] < now - 15, abs(l["seen"] - now)))
        self._zh_busy = True
        threading.Thread(target=self.zh_run, args=(todo[:10],), daemon=True).start()

    def zh_run(self, batch):
        try:
            src = [l["text"] for l in batch]
            names = sorted({p["name"] for p in self.cast.people if p.get("name")})
            said = self.said()
            heard = ["／".join(c["text"] for c in said if l["seen"] - 8 <= c["start"] <= l["seen"] + 4)[:120] for l in batch]
            fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
            def before(l):                            # the story so far around it: the lines just before, and text
                prev = sorted((o for o in list(self.lines) if o is not l and not o.get("part_of")
                               and not str(o.get("state", "")).startswith("dropped")
                               and (l["seen"] - 60 <= o["seen"] < l["seen"] or
                                    (o.get("screen_text") and l["seen"] - 120 <= o["seen"] < l["seen"]))),
                              key=lambda o: o["seen"])
                keep = [o for o in prev if o.get("screen_text")][-2:] + [o for o in prev if not o.get("screen_text")][-3:]
                return "；".join(f"[{fm(o['seen'])}] {o['text']}" for o in sorted(keep, key=lambda o: o["seen"]))
            prior = [before(l) for l in batch]
            for l, en, z in zip(batch, src, zh.translate(self.model, src, names, getattr(self, "about", ""), heard, prior)):
                l["zh_tried"] = en                    # one try per wording: a refused translation is not retried
                if z is None and l["text"] == en:     # the editor's answer refused: the plain translation instead
                    z = zh.one(self.model, en, names)
                    z = z if z != en and zh.ok(en, z) else None
                if z is None or l["text"] != en:
                    if z is None:
                        self.note(f"translation refused: {en}")
                    continue
                cap = ZH_PER_WORD * len(en.split()) + ZH_EXTRA
                if not l.get("screen_text") and len(zh.CJK.findall(z)) > cap:
                    # the editor told the story around the line ("剛才牆上寫著「欠債還錢」，女子和孩子上了一輛白色廂型車，
                    # 車子駛離…" for "A white van drives away from a dark car.", 0:42): too long for its moment, and
                    # not what was seen. The plain translation instead
                    plain = zh.one(self.model, en, names)
                    self.note(f"translation too long ({len(zh.CJK.findall(z))} > {cap:.0f}): {z} → {plain}")
                    if plain and zh.CJK.search(plain) and len(plain) < len(z):
                        z = plain
                l["zh"], l["zh_of"] = z, en
                if l.get("say_at") is not None:       # already placed: the Chinese must still fit its slot
                    say = (zh.JUST_NOW if l.get("recap") else "") + z
                    if zh.dur(say, getattr(self, "cps", zh.ZH_CPS)) <= l.get("dur", 0) + 0.2:
                        l["say_zh"] = say
                    elif l["say_at"] > self.now() + 1:
                        l["say_at"], l["state"] = None, "waiting"
            self.schedule()
        except Exception as e:
            self.note(f"translation error: {e}")
        finally:
            self._zh_busy = False

    # ---- the story pass: the film read as a story, window by window, while it is being prepared ------------
    def story_due(self):
        """The next window, once the analysis has gone past it (or reached the end); decided under a lock, once."""
        self.sound_events(0, 0)                       # starts the sound tagging as soon as the sound comes in
        with self.sched_lock:
            done = getattr(self, "story_to", 0.0)
            end = self.scene_cut(done + STORY_WINDOW, lo=done + 60)
            if getattr(self, "_story_busy", False) or done >= self.duration - 3 or self.cursor < min(end + 5, self.duration - 3):
                return None
            if SUB_READ and (self.sub_to < min(end + 5, self.duration - 3) or
                             any(a * SLOT < end and not f.done() for a, _, f in list(self.sub_marks))):
                return None                           # its dialogue (the subtitles) not all read yet
            self._story_busy = True
            return done, end

    def sound_events(self, start, end):
        """The film's sound events in [start, end) tagged so far (sounds.py). The tagging runs on its own thread as the
        sound arrives: the story pass never waits for it (tagging inside the story pass held each window up, v83)."""
        if not SOUND_EVENTS or getattr(self, "sound_off", False):
            return []
        if not getattr(self, "sound_thread", None):
            self.sound_list, self.sound_to = [], 0.0
            self.sound_thread = threading.Thread(target=self.sound_loop, daemon=True)
            self.sound_thread.start()
        return [x for x in list(self.sound_list) if start <= x[0] < end]

    def sound_loop(self):
        try:
            self.sound_tagger = sounds.Tagger(threads=2)
        except Exception as e:
            self.sound_off = True
            return self.note(f"sound events off: {e}")
        while not getattr(self, "closed", False) and self.sound_to < self.duration - 1:
            upto = min(self.sound_to + 30.0, self.covered_to(self.have_audio, self.sound_to), self.duration)
            if upto - self.sound_to < 3.0 and upto < self.duration - 1:
                time.sleep(2)
                continue
            try:
                new = self.sound_tagger(self.audio, self.sound_to, upto)
            except Exception as e:
                self.sound_off = True
                return self.note(f"sound events off: {e}")
            self.sound_list += new
            self.sound_to = upto
            if new:
                self.note(f"sounds to {upto:.0f} s: " + ", ".join(f"{t:.0f}s {lab}" for t, lab, _ in new[-6:]))

    def scene_cut(self, t, lo, near=30.0):
        """The window's end moved to the nearest new scene within ±near s of t (tutorial: a scene is not a shot):
        a window cut in the middle of a scene splits what it is about. Out of the dialogue, if there is a choice.
        Only where the film has been analysed; else t."""
        t = min(self.duration, t)
        if t >= self.duration - 3:
            return t
        cuts = []
        for k in range(int(max(lo, t - near)), int(min(t + near, self.cursor - 5, self.duration - 3))):
            a, b = self.frames.get(k - 1), self.frames.get(k)
            if a and b and a.get("scene") != b.get("scene"):
                cuts.append(k)
        if not cuts:
            return t
        talk = [(c["start"], c["end"]) for c in self.said()]
        quiet = [k for k in cuts if not any(x - 0.5 <= k <= y + 0.5 for x, y in talk)]
        return float(min(quiet or cuts, key=lambda k: abs(k - t)))

    def story_run(self, start, end):
        try:
            if end >= self.duration - 3 and (NAMES_FROM_PAGE or NAMES_FROM_WIKI):
                # who is who, once the whole film is seen (every face, everything said): not guessed at the start
                try:
                    self.wiki_names()
                except Exception as e:
                    self.note(f"names error: {e}")
                finally:
                    self.names_done = True
            try:
                self.story_window(start, end)
            except Exception as e:                   # a window that fails leaves its checked lines as they are
                self.note(f"story pass error ({start:.0f}-{end:.0f} s): {e}")
            if end >= self.duration - 3:             # the whole-film passes, each on its own: one failing (a story
                # window's bad JSON stopped all of them: a test film kept 小美 as 阿珠) never stops the others
                for name, step in (("whole-film pass", self.story_whole), ("revision pass", self.story_revise),
                                   ("name check", self.names_consistent)):
                    try:
                        step()
                    except Exception as e:
                        self.note(f"{name} error: {e}")
        except Exception as e:
            self.note(f"story pass error: {e}")
        finally:
            if end >= self.duration - 3:
                try:
                    self.story_rescue()
                except Exception as e:
                    self.note(f"rescue pass error: {e}")
                finally:
                    self.rescue_done = True
            self.story_to, self._story_busy = end, False

    def story_window(self, start, end):
        ls_ = [l for l in self.lines if start <= l["seen"] < end and not str(l.get("state", "")).startswith("dropped")
               and not l.get("screen_text") and not l.get("part_of")]   # text on screen is read as written; a line
        # said in two parts is left as it is (rewriting or dropping one part would leave half a sentence)
        if not ls_:
            return
        if len(ls_) > STORY_MAX_LINES and end - start > 30:
            # many lines (the events seen inside shots tripled them): halves, each answer fits the model (a window
            # of 40 lines overran the answer's 900 tokens or the model's 8192: v85 kept 3 of 11 windows)
            mid = round(sorted(l["seen"] for l in ls_)[len(ls_) // 2], 1)
            if start < mid < end:
                self.story_window(start, mid)
                return self.story_window(mid, end)
        caps = [c for c in self.said() if start - DIALOGUE_BEFORE <= c["start"] < end]
        heard = squash("".join(c["text"] for c in caps))
        heard_sounds = [{"start": t, "text": f"[sound: {lab}]"} for t, lab, _ in self.sound_events(start - DIALOGUE_BEFORE, end)]
        # the faces' names, and the characters the video's description lists: the rewrite may call a man in a white
        # coat 阿華 when the story makes it clear ("Ating in a white coat listens…" was refused: 阿華 was not known)
        names = list(dict.fromkeys([p["name"] for p in self.cast.people if p.get("name")] + self.page_names()))
        fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        mem = self.film_memory()
        answer = 300 + 60 * len(ls_)                  # tokens: every item's rewrite, fix and quote
        fill = lambda most, dlg: STORY_PROMPT.format(
            about=getattr(self, "about", "") or "(none)",
            summary=getattr(self, "story_summary", "Nothing yet: the film is starting."), start=fm(start), end=fm(end),
            memory=(mem.brief(end, before=start, most=most) if most else "") or "(nothing yet)",
            lines="\n".join(f"{k + 1}. ({fm(l['seen'])}){self.line_tags(l, ls_[:k], mem)} {l['text']}"
                             for k, l in enumerate(ls_)),
            dialogue=dlg, names=", ".join(names) or "(no names known)")
        dialogue = "\n".join(f"({fm(c['start'])}) " + (c["text"] if c["text"].startswith("[sound:") else f"\"{c['text']}\"")
                              for c in sorted(caps + heard_sounds, key=lambda c: c["start"]))[:4000] or "(none)"
        prompt = fill(14, dialogue)
        for most in (8, 4, 0):                        # too long: fewer remembered events, then none
            if tokens(prompt) + answer <= CONTEXT:
                break
            prompt = fill(most, dialogue)
        if tokens(prompt) + answer > CONTEXT:
            prompt = fill(0, dialogue[:2000])
        doc = self.ask_json(prompt, min(answer, 2400))
        self.story_summary = (doc.get("summary") or getattr(self, "story_summary", "")).strip()[:900]
        if self.story_summary:                        # shown to the viewer only once they have watched up to `end`
            self.story_snaps = getattr(self, "story_snaps", []) + [(round(end, 1), self.story_summary)]
        kept = dropped = rewritten = rejected = fixed = 0
        soon = lambda x: x.get("say_at") is not None and x["say_at"] < self.now() + 3
        self.mark_key_dialogue(doc.get("key_dialogue") or [], caps, soon)
        for it in doc.get("items", []):
            try:
                k, imp = int(it.get("n")) - 1, int(it.get("importance", 3))
            except (TypeError, ValueError):
                continue
            if not 0 <= k < len(ls_):
                continue
            l = ls_[k]
            if str(l.get("state", "")).startswith("dropped"):
                continue                              # merged into another line just before
            if it.get("redundant") is True and not it.get("fix") and imp < 5 and not l.get("key"):
                # the sound already tells it (someone talks; the dialogue names it): not said over anything, held for
                # the AD wiki (tutorial: audio-visual redundancy)
                l["redundant"], imp = True, 1
                if not soon(l):
                    l["say_at"], l["state"] = None, "held: the sound already tells it"
            l["importance"] = imp
            # the same car driving away, said three times in 15 s: one line, the most
            # important, with what the others add (the rain); the others are not said
            merged = []
            for m in it.get("merge") or []:
                try:
                    o = ls_[int(m) - 1]
                except (TypeError, ValueError, IndexError):
                    continue
                if o is not l and abs(o["seen"] - l["seen"]) <= MERGE_WITHIN and not o.get("key") and not soon(o) \
                        and not str(o.get("state", "")).startswith("dropped"):
                    merged.append(o)
            if imp <= 1 and not l.get("key"):        # adds nothing: free its gap for a line that matters
                l["state"], l["say_at"] = "dropped: adds nothing to the story", None
                dropped += 1
                continue
            if l.get("say_at") is not None and l["say_at"] < self.now() + 3:
                kept += 1; continue                   # about to be spoken: too late to change
            fix, quote = str(it.get("fix") or "").strip().strip('"'), squash(str(it.get("quote") or ""))
            mq = re.match(r"\s*event\s+(\d+):(\d{2})", str(it.get("quote") or ""), re.I)
            if fix and fix != l["text"] and mq:     # an earlier event of the film memory as the basis
                e = mem.event_at(int(mq.group(1)) * 60 + int(mq.group(2)))
                if e is None or e["t"] >= l["seen"]:
                    self.note(f"memory fix refused (no such earlier event {mq.group(0)}): {l['text']} → {fix}")
                    fix = ""
                else:
                    it["quote"], quote = e["what"], squash(e["what"])
                    heard = heard + quote             # its words count as said, for the checks below
            if fix and fix != l["text"]:
                # corrected from the dialogue: only with words of the dialogue that are really there, a sentence
                # not much longer, and through the same filters as a description
                fix = ls.no_absent(ls.no_direction(fix[:1].upper() + fix[1:]))
                described = len(quote) >= 4 and quote not in heard and quote in squash(getattr(self, "about", ""))
                why = ("no quote" if len(quote) < 2 else "quote not in the dialogue or the film's description"
                       if quote not in heard and not described else
                       "too long" if len(fix.split()) > len(l["text"].split()) + 4 else
                       "a vague touch" if ls.VAGUE_TOUCH.search(fix) else
                       unsaid(fix, l["text"], str(it.get("quote") or ""), names, described))
                if why:
                    self.note(f"dialogue fix refused ({why}): {l['text']} → {fix} / {it.get('quote')!r}")
                else:
                    self.note(f"dialogue fix: {l['text']} → {fix} (said: {it.get('quote')!r})")
                    l["fixed_from"], l["fixed_by"] = l["text"], str(it.get("quote"))
                    l["text"] = fix
                    if l.get("say"):
                        l["say"] = fix
                    l["say_at"], l["state"] = None, "waiting"
                    fixed += 1; kept += 1
                    continue
            new = str(it.get("text") or "").strip().strip('"')
            new = re.sub(r"^(?:then|now|meanwhile|moments later|later|next|suddenly|at the same time),?\s+", "", new, flags=re.I)
            if l.get("say_at") is not None and l["say_at"] < self.now() + 3:
                kept += 1; continue                   # about to be spoken: too late to change
            # the rewrite may only re-order, name and connect: every content word must come from the line itself,
            # a character's name or the short list of joining words
            allowed = ls.words_of(" ".join([l["text"], *names, *(o["text"] for o in merged)])) | \
                {ls.stem(w) for w in (STORY_FREE | set(ls.NARRATE_FREE)) - {"again", "still", "back"}}
            added = {w for w in re.findall(r"[a-z]+", new.lower()) if len(w) > 2 and ls.stem(w) not in allowed}
            # nor drop one, unless a name takes its place: a rewrite that left words out broke the sentence ("A man
            # in a white coat looks down while speaking." → "A man coat looks down while speaking.")
            lost = ls.words_of(l["text"]) - ls.words_of(new) - {ls.stem(w) for w in STORY_FREE}
            if re.match(r"(he|she|they|his|her|their)\b", new, re.I):   # the same people as just before
                lost -= {ls.stem(w) for w in PERSON_NOUNS}
            named = any(n.lower() in new.lower() and n.lower() not in l["text"].lower() for n in names)
            if new and new != l["text"] and lost and not named:
                rejected += 1
                self.note(f"story rewrite refused (leaves out {sorted(lost)}): {new}")
                new = ""
            if new and ls.name_in_picture(new, names) and not ls.name_in_picture(l["text"], names):
                rejected += 1
                self.note(f"story rewrite refused (a name on a person in a picture): {new}")
                new = ""
            longer = 6 if merged else 3
            if new and new != l["text"] and (added or len(new.split()) > len(l["text"].split()) + longer):
                rejected += 1
                self.note(f"story rewrite refused (adds {sorted(added) or 'too many words'}): {new}")
            if new and not added and len(new.split()) <= len(l["text"].split()) + longer:
                old = l["text"]; l["text"] = new[:1].upper() + new[1:]
                if l.get("say"):
                    l["say"] = l["text"]
                l["say_at"], l["state"] = None, "waiting"   # re-placed with its new length
                rewritten += 1
                self.note(f"story: {old} → {l['text']}")
            if merged:
                # told several times by the looks: the film dwells on it, so it matters, and it is said even where
                # there is no silence for it (a little over the dialogue: Live._schedule, OVERLAP_OK)
                l["merged"], l["importance"] = len(merged), max(l.get("importance", 3), 4)
            for o in merged:                          # the same thing: said once, in this line
                o["state"], o["say_at"] = f"dropped: merged into {l['id']}", None
                dropped += 1
                self.note(f"merged into «{l['text']}»: {o['text']}")
            kept += 1
        self.schedule()
        stt = getattr(self, "story_stats", {"windows": 0, "kept": 0, "rewritten": 0, "rejected": 0, "dropped": 0})
        stt.update(windows=stt["windows"] + 1, kept=stt["kept"] + kept, rewritten=stt["rewritten"] + rewritten,
                   dropped=stt["dropped"] + dropped, rejected=stt["rejected"] + rejected,
                   fixed=stt.get("fixed", 0) + fixed)
        self.story_stats = stt
        self.note(f"story {fm(start)}–{fm(end)}: {kept} kept ({rewritten} rewritten, {fixed} fixed from the dialogue, "
                  f"{rejected} rewrites refused), {dropped} dropped")

    def film_memory(self, upto=None):
        """Who is who and what has happened (memory.FilmMemory), from the analysis as it stands."""
        return memory.FilmMemory().update(self.cast.people, self.lines, self.frames, upto)

    def line_tags(self, l, earlier, mem):
        """[ids of the faces on screen, same shot as n, event] for a line in the story pass."""
        t = int(float(l["seen"]))
        ids = sorted({k for d in (0, 1) for k in self.frames.get(t + d, {}).get("people", []) if k in mem.characters})
        tags = [", ".join(mem.who(k) for k in ids)] if ids else []
        same = [k + 1 for k, o in enumerate(earlier) if o.get("shot") == l.get("shot") and l.get("shot") is not None]
        if same:
            tags.append(f"same shot as {same[-1]}")
        if (l.get("evidence") or {}).get("event"):
            tags.append("event")
        return f" [{'; '.join(tags)}]" if tags else ""

    def mark_key_dialogue(self, times, caps, soon):
        """The dialogue the plot turns on (the story pass's key_dialogue): its speech is kept clear of descriptions
        (Live.find_spot), and a line already placed over it is placed again."""
        spans = []
        for x in times[:6]:
            m = re.match(r"\s*(\d+):(\d{1,2})", str(x))
            if not m:
                continue
            t = int(m.group(1)) * 60 + int(m.group(2))
            c = min(caps, key=lambda c: abs(c["start"] - t), default=None)
            if c is None or abs(c["start"] - t) > 2:
                continue
            c0, c1 = c["start"], c.get("end") or c["start"] + 2
            spans += [(a, b) for a, b in self.speech if a < c1 + 0.3 and b > c0 - 0.3] or [(c0, c1)]
            self.note(f"key dialogue at {ls.ae_fmt(c0)}: {c['text']!r} (no description over it)")
        if not spans:
            return
        with self.sched_lock:
            self.key_speech = sorted(set(getattr(self, "key_speech", [])) | set(spans))
            for l in self.lines:
                if l.get("say_at") is not None and not soon(l) and \
                        any(a < l["say_at"] + float(l.get("dur") or 2) and b > l["say_at"] for a, b in spans):
                    l["say_at"], l["state"] = None, "waiting"   # placed again, clear of it

    def ask_long(self, prompt, max_tokens):
        """A long text question (a story window, the whole film, the review): the model is busy with the pictures
        and the subtitles meanwhile, and a story window timed out at 240 s and was lost:
        up to STORY_TIMEOUT, and once more if it times out."""
        for k in range(2):
            try:
                return ls.backends.vlm(self.model, prompt, [], max_tokens=max_tokens, timeout=STORY_TIMEOUT)
            except Exception as e:
                if k or "timed out" not in str(e):
                    raise
                self.note(f"a long question timed out ({STORY_TIMEOUT:.0f} s): asked again")

    def ask_json(self, prompt, max_tokens):
        """A long question whose answer is JSON: mended if it can be, asked once more if not (a lost story window
        leaves its lines unnamed and, at the end, stopped the whole-film passes)."""
        if tokens(prompt) + max_tokens > CONTEXT:
            self.note(f"a question of about {tokens(prompt):.0f} tokens may be too long for the model")
        for k in range(2):
            r = self.ask_long(prompt, max_tokens)
            try:
                return loose_json(r)
            except (ValueError, json.JSONDecodeError) as e:
                if k:
                    raise
                self.note(f"answer was not valid JSON ({e}): asked again")

    def story_rescue(self):
        """Stage two of the two-stage design: the film as text (the descriptions said, the dialogue, and the
        descriptions no silence took, all in time order) reviewed by a language model, without the pictures. Every
        not-placed description gets a review (context, importance, include or not, why: kept in <video>.review.json);
        the important ones (several may become one) are said anyway, over the dialogue if need be (Live._schedule:
        "must"). The lines already placed stay as they are."""
        fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        not_placed = lambda l: l.get("say_at") is None and not l.get("part_of") and (
            l.get("state") == "waiting" or str(l.get("state", "")).startswith(("too late", "dropped: adds nothing")))
        cands = sorted((l for l in self.lines if not_placed(l)), key=lambda l: l["seen"])
        if not cands:
            return
        num = {id(l): k + 1 for k, l in enumerate(cands)}
        events = [(c["start"], f"[SAID{' · group talk' if self.crowd_at(c['start']) else ''}] {c['text']}")
                  for c in self.said()] + \
                 [(l["say_at"], f"[AD] {l['text']}") for l in self.lines if l.get("say_at") is not None] + \
                 [(l["seen"], f"[#{num[id(l)]}] {l['text']}") for l in cands]
        timeline = "\n".join(f"({fm(t)}) {x}" for t, x in sorted(events, key=lambda e: e[0]))[:16000]
        names = list(dict.fromkeys([p["name"] for p in self.cast.people if p.get("name")] + self.page_names()))
        story = getattr(self, "story_synopsis", "") or getattr(self, "story_summary", "") or "(none)"

        by_n = {num[id(l)]: l for l in cands}

        def review(batch):                            # the part of the film around a share of the numbers to review
            t0, t1 = min(by_n[n]["seen"] for n in batch) - 240, max(by_n[n]["seen"] for n in batch) + 120
            part = "\n".join(f"({fm(t)}) {x}" for t, x in sorted(events, key=lambda e: e[0]) if t0 <= t <= t1)
            fill = lambda tl: RESCUE_PROMPT.format(about=getattr(self, "about", "") or "(none)", story=story,
                                                   names=", ".join(names) or "(none)", timeline=tl,
                                                   todo=", ".join(f"#{n}" for n in batch))
            prompt = fill(fit(part, CONTEXT - (90 * len(batch) + 200) - tokens(fill("")) - 300))
            return self.ask_json(prompt, 90 * len(batch) + 200).get("reviews", [])
        batches = [list(range(k + 1, min(k + RESCUE_BATCH, len(cands)) + 1)) for k in range(0, len(cands), RESCUE_BATCH)]
        reviews = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            for got in ex.map(review, batches):
                for rv in got:
                    try:
                        reviews.setdefault(int(rv.get("n")), rv)
                    except (TypeError, ValueError):
                        pass
        report, n_ok = [], 0
        for k, l in enumerate(cands, 1):
            rv = reviews.get(k, {})
            entry = {"n": k, "time": fm(l["seen"]), "seen": l["seen"], "candidate": l["text"],
                     "why_not_placed": l.get("state"), "context": rv.get("context"), "importance": rv.get("importance"),
                     "include": bool(rv.get("include")), "reason": rv.get("reason"), "with": rv.get("with") or [],
                     "text": rv.get("text"), "result": "not reviewed" if not rv else "not included"}
            report.append(entry)
            try:
                imp = int(rv.get("importance") or 0)
            except (TypeError, ValueError):
                imp = 0
            if not rv.get("include") or imp < 4 or not not_placed(l):
                continue
            idx = [int(str(x).lstrip("#")) for x in rv.get("with") or [] if str(x).lstrip("#").isdigit()]
            group = [l] + [cands[i - 1] for i in idx if 0 < i <= len(cands) and cands[i - 1] is not l
                           and not_placed(cands[i - 1])]
            group = sorted({id(g): g for g in group}.values(), key=lambda g: g["seen"])
            if group[-1]["seen"] - group[0]["seen"] > RESCUE_SPAN:
                group = [l]
            new = ls.no_absent(ls.no_direction(str(rv.get("text") or "").strip().strip('"')))
            # only what the candidates say (combined), a name, the joining words: nothing the looks did not see
            allowed = ls.words_of(" ".join([*names, *(g["text"] for g in group)])) | \
                {ls.stem(w) for w in (STORY_FREE | set(ls.NARRATE_FREE)) - {"again", "still", "back"}}
            added = {w for w in re.findall(r"[a-z]+", new.lower()) if len(w) > 2 and ls.stem(w) not in allowed}
            if ls.name_in_picture(new, names) and not any(ls.name_in_picture(g["text"], names) for g in group):
                added = added | {"(a name on a person in a picture)"}
            if not new or added or len(new.split()) > RESCUE_WORDS:
                if len(group) > 1:
                    entry["result"] = f"refused: {'adds ' + str(sorted(added)) if added else 'too long or empty'}"
                    continue
                new = l["text"]                       # one line, as it was: said all the same
            base, old = group[0], group[0]["text"]
            base["text"] = new[:1].upper() + new[1:]
            if base.get("say"):
                base["say"] = base["text"]
            base["rescued_from"] = [g["text"] for g in group if g is not base] + [old]
            base["importance"], base["must"], base["state"], base["say_at"] = max(imp, base.get("importance", 3)), True, "waiting", None
            for g in group[1:]:
                g["state"], g["say_at"] = f"dropped: merged into {base['id']}", None
            entry["result"], entry["said_as"], entry["line"] = "included", base["text"], base["id"]
            n_ok += 1
            self.note(f"rescued (importance {imp}, from {len(group)}): {' / '.join(base['rescued_from'])} → {base['text']}")
        self.rescue_review = report
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{getattr(self, 'cache_name', self.video_id)}.review.json").write_text(json.dumps(
                {"video_id": self.video_id, "title": self.title, "story": story, "reviews": report}, indent=1, ensure_ascii=False))
        except Exception as e:
            self.note(f"review file error: {e}")
        self.note(f"rescue pass: {len(cands)} not placed, {len(reviews)} reviewed, {n_ok} included")
        self.schedule()

    def film_characters(self):
        """The characters the video's title and description name, with the forms their names take in English captions
        (小美 / Shiao-mei), asked of the model once: 「阿珠(85歲)…阿明(35歲)…小美(25歲)」 has no 飾 for page_characters."""
        if getattr(self, "_characters", None) is None:
            self._characters = []
            about = getattr(self, "about", "")
            if about.strip():
                try:
                    r = self.ask_long(CHARACTERS_PROMPT.format(about=about), 500)
                    got = json.loads(re.search(r"\{.*\}", r, re.S).group(0)).get("characters", [])
                    self._characters = [c for c in got if isinstance(c, dict) and str(c.get("name", "")).strip()
                                        and str(c["name"]).strip() in about]      # a name really written there
                except Exception as e:
                    self.note(f"characters from the description: no answer ({e})")
        return self._characters

    def page_names(self):
        return list(dict.fromkeys(page_characters(getattr(self, "about", "")) +
                                  [str(c["name"]).strip() for c in self.film_characters()]))

    def names_consistent(self):
        """The last check, the whole film known: each person (one face) is called by one name, and one name is one
        person. 阿明 in one line and 小美 in three others for the same face: the description and the dialogue decide
        which is true, and the wrong lines are corrected (the name, or "the man in the vest" when neither is clear)."""
        fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        chars = self.film_characters()
        names = list(dict.fromkeys([p["name"] for p in self.cast.people if p.get("name")] + self.page_names()))
        if not names:
            return
        # a name as the captions write it ("Shiao-mei") is the description's name (小美): one form in every line
        forms = {str(a).strip(): str(c["name"]).strip() for c in chars for a in (c.get("aliases") or [])
                 if str(a).strip() and str(a).strip() != str(c["name"]).strip()}
        live = [l for l in self.lines if not str(l.get("state", "")).startswith(("dropped", "too late"))
                and not l.get("part_of") and not l.get("screen_text")]
        for l in live:
            t = l["text"]
            for a, n in forms.items():
                t = re.sub(r"(?<![\w-])%s(?![\w-])" % re.escape(a), n, t, flags=re.I)
            if t != l["text"]:
                self.note(f"name written as in the description: {l['text']} → {t}")
                l["text"], l["say_at"], l["state"] = t, None, "waiting"
                if l.get("say"):
                    l["say"] = t
        uses = {}                                     # face -> [(line, name)]
        for l in live:
            used = [n for n in names if n in l["text"]]
            on = self.frames.get(int(l["seen"]), {}).get("people") or self.frames.get(int(l["seen"]) + 1, {}).get("people") or []
            if len(used) == 1 and len(on) == 1:      # one name, one face: that face is called that
                uses.setdefault(on[0], []).append((l, used[0]))
        faces_of = {}
        for pid, u in uses.items():
            for _, n in u:
                faces_of.setdefault(n, set()).add(pid)
        cast_name = {p["id"]: p.get("name") for p in self.cast.people}
        # one name on two faces is a conflict only if the two are ever on screen together: else it is one character
        # split in two face groups (v92: 小美 sick in bed, P62, and with her oxygen tube, P170: the check took her
        # name out of 8:07, 14:11, 14:19 and 17:38, and the one-name-one-face answer could keep it for one only)
        ons = [set(f.get("people") or []) for f in list(self.frames.values())]
        together = lambda ps: any(a in o and b in o for o in ons for a in ps for b in ps if a != b)
        odd = {pid for pid, u in uses.items() if len({n for _, n in u}) > 1} | \
              {pid for n, ps in faces_of.items() if len(ps) > 1 and not all(cast_name.get(x) == n for x in ps)
               and together(ps) for pid in ps}       # two face groups the cast names alike are one character
        if not odd:
            return self.note("name check: every person keeps one name")
        said = self.said()
        rows = []
        for pid in sorted(odd, key=str):
            lab = self.cast.label(pid, short=False) or "a person"
            rows.append(f"{pid} ({lab}):")
            for l, n in uses[pid][:8]:
                near = " / ".join(c["text"] for c in said if l["seen"] - 15 <= c["start"] <= l["seen"] + 10)[:300]
                rows.append(f"  ({fm(l['seen'])}) [{n}] {l['text']}" + (f"   dialogue: {near}" if near else ""))
        characters = "; ".join(f"{c['name']} ({', '.join(c.get('aliases') or [])}; {c.get('who', '')})" for c in chars) \
            or ", ".join(names)
        story = getattr(self, "story_synopsis", "") or getattr(self, "story_summary", "") or "(none)"
        try:
            got = self.ask_json(NAMES_CHECK_PROMPT.format(about=getattr(self, "about", "") or "(none)", story=story,
                                                          characters=characters, people="\n".join(rows)), 400)
        except Exception as e:
            return self.note(f"name check: no answer ({e})")
        taken, report = {}, []
        for pid in odd:
            v = got.get(str(pid)) or {}
            right = str(v.get("name") or "").strip() if isinstance(v, dict) else str(v or "").strip()
            right = right if right in names and right not in taken else None
            if right:
                taken[right] = pid
            lab = (self.cast.label(pid, short=False) or "").lower()
            she = bool(re.search(r"\b(woman|girl|lady|grandmother)\b", lab))
            he = bool(re.search(r"\b(man|boy|grandfather)\b", lab)) and not she
            for l, n in uses[pid]:
                if n == right:
                    continue
                # not sure who it is: only "he" / "she" and the action (the team: no guessed name, no long label)
                if right:
                    new = l["text"].replace(n, right)
                else:
                    # no gendered label: "someone" ("They knocks on the door" became 他們敲門 for 阿明 alone)
                    subj, obj = ("she", "her") if she else ("he", "him") if he else ("someone", "someone")
                    new = re.sub(rf"^{re.escape(n)}'s\b", "her" if she else "his" if he else "someone's", l["text"])
                    new = re.sub(rf"^{re.escape(n)}\b", subj, new)
                    new = re.sub(rf"{re.escape(n)}'s\b", "her" if she else "his" if he else "someone's", new)
                    new = new.replace(n, obj)
                new = new[:1].upper() + new[1:]
                self.note(f"name check ({pid}: {right or 'unclear'}, {v.get('why', '') if isinstance(v, dict) else ''}): "
                          f"{l['text']} → {new}")
                report.append({"time": fm(l["seen"]), "person": str(pid), "line": l["text"], "now": new})
                l["renamed_from"], l["text"], l["say_at"], l["state"] = l["text"], new, None, "waiting"
                if l.get("say"):
                    l["say"] = new
            if right:                                 # the cast follows: that name is this face's, and no other's
                for q in self.cast.people:
                    if q.get("name") == right and q["id"] != pid:
                        q["name"] = None
                    elif q["id"] == pid:
                        q["name"] = right
        self.name_check = report
        self.note(f"name check: {len(report)} lines corrected for {len(odd)} people")
        self.schedule()

    def story_revise(self):
        """Hindsight: the whole film read again as text, once its story is known (story_whole), every line checked
        against it. A window wrote 12:44 "a framed photo of 阿珠" not knowing she lives on, and 24:30 "someone rests
        her head on the table" without the death the dialogue tells. A revision may name or un-name a
        person, or say what the moment means; anything it adds beyond the line's own words and the names needs words
        of the dialogue that are really there (quote), as the story pass's fixes do."""
        fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        ls_ = [l for l in self.lines if not str(l.get("state", "")).startswith(("dropped", "too late"))
               and not l.get("part_of") and not l.get("screen_text")]
        if not ls_:
            return
        said = self.said()
        names = list(dict.fromkeys([p["name"] for p in self.cast.people if p.get("name")] + self.page_names()))
        events = [(c["start"], f"[SAID] {c['text']}") for c in said] + \
                 [(l["seen"], f"[#{k + 1}] {l['text']}") for k, l in enumerate(ls_)]
        events.sort(key=lambda e: e[0])
        story = getattr(self, "story_synopsis", "") or getattr(self, "story_summary", "") or "(none)"
        mem = self.film_memory()
        brief = mem.brief(self.duration, most=24) or "(none)"
        fill = lambda tl: REVISE_PROMPT.format(about=getattr(self, "about", "") or "(none)", story=story,
                                               names=", ".join(names) or "(none)", memory=brief, timeline=tl)
        # the film in parts that fit the model (the whole of a 27-min film with Chinese dialogue did not: HTTP 400),
        # each part with the minute before it for context
        budget = CONTEXT - 1600 - tokens(fill("")) - 300
        parts, cur, n = [], [], 0.0
        for t, x in events:
            row = f"({fm(t)}) {x}"
            if cur and n + tokens(row) > budget * 0.6:   # smaller parts: the estimate runs low on mixed text
                parts.append(cur); cur, n = [], 0.0
            cur.append((t, row)); n += tokens(row) + 1
        if cur:
            parts.append(cur)
        items = []
        for part in parts:
            t0 = part[0][0]
            before = [f"({fm(t)}) {x}" for t, x in events if t0 - 60 <= t < t0]
            try:                                     # one part refused (HTTP 400: a test film, v93) loses only that part
                items += self.ask_json(fill(fit("\n".join(before + [r for _, r in part]), budget)), 1600).get("revisions", [])
            except Exception as e:
                self.note(f"revision pass, part from {fm(t0)}: {e} (about {tokens(fill(''))+budget:.0f} tokens asked)")
        report, done = [], 0
        for it in items:
            try:
                l = ls_[int(it.get("n")) - 1]
            except (TypeError, ValueError, IndexError):
                continue
            new = ls.no_absent(ls.no_direction(str(it.get("text") or "").strip().strip('"')))
            quote = squash(str(it.get("quote") or ""))
            allowed = ls.words_of(" ".join([l["text"], *names])) | {ls.stem(w) for w in STORY_FREE | PERSON_WORDS}
            added = {w for w in re.findall(r"[a-z]+", new.lower()) if len(w) > 2 and ls.stem(w) not in allowed}
            # it keeps what the line sees (only a person's name or word may change): a revision is not another line
            lost = ls.words_of(l["text"]) - ls.words_of(new) - {ls.stem(w) for w in STORY_FREE | PERSON_WORDS}
            # the words that tell its meaning are said near it (a minute before, half a minute after)
            heard = squash("".join(c["text"] for c in said if l["seen"] - 60 <= c["start"] <= l["seen"] + 30))
            mq = re.match(r"\s*event\s+(\d+):(\d{2})", str(it.get("quote") or ""), re.I)
            if mq:                                    # an earlier event of the film memory as the quote
                e = mem.event_at(int(mq.group(1)) * 60 + int(mq.group(2)))
                if e is not None and e["t"] < l["seen"]:
                    it["quote"], quote = e["what"], squash(e["what"])
                    heard += quote
            described = len(quote) >= 4 and quote not in heard and quote in squash(getattr(self, "about", ""))
            why = ("empty or the same" if not new or new == l["text"] else
                   "too long" if len(new.split()) > len(l["text"].split()) + 6 else
                   f"leaves out {sorted(lost)}" if lost else
                   "a name on a person in a picture" if ls.name_in_picture(new, names) else
                   f"adds {sorted(added)} without the dialogue saying it" if added and (len(quote) < 2 or quote not in heard)
                   and not described else unsaid(new, l["text"], str(it.get("quote") or ""), names, described))
            entry = {"time": fm(l["seen"]), "line": l["text"], "problem": it.get("problem"), "revision": new,
                     "quote": it.get("quote"), "result": f"refused: {why}" if why else "applied"}
            report.append(entry)
            if why:
                self.note(f"revision refused ({why}): {l['text']} → {new}")
                continue
            if l.get("say_at") is not None and l["say_at"] < self.now() + 3:
                entry["result"] = "too late: about to be said"; continue
            self.note(f"revision ({it.get('problem')}): {l['text']} → {new}")
            l["revised_from"], l["text"] = l["text"], new[:1].upper() + new[1:]
            if l.get("say"):
                l["say"] = l["text"]
            if added:                                 # a meaning the dialogue tells: worth saying
                # a meaning the dialogue states ("she has died"): the plot turns on it, said even with no silence
                l["importance"], l["key"] = ls.MUST_SAY, True
            l["say_at"], l["state"] = None, "waiting"   # placed again with its new length, translated again
            done += 1
        self.revisions = report
        self.note(f"revision pass: {done} of {len(report)} revisions applied")
        self.schedule()

    def story_whole(self):
        """The whole film at once (it fits: all dialogue and all checked lines), the plot worked out mainly from the
        dialogue: who the characters are, what happens, time jumps; then how much each line matters to that plot.
        It ranks and summarises; it does not write what is spoken."""
        fm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        ls_ = [l for l in self.lines if not str(l.get("state", "")).startswith("dropped") and not l.get("part_of")]
        if not ls_:
            return
        dialogue = "\n".join(f"({fm(c['start'])}) {c['text']}" for c in self.said())[:7000] or "(no captions)"
        lines = "\n".join(f"{k + 1}. ({fm(l['seen'])}) {l['text']}" for k, l in enumerate(ls_))[:7000]
        about = getattr(self, "about", "") or "(none)"
        prompt = f"""You are an audio describer who has just watched a whole short film. Work out its story.
The film's own description on YouTube:
{about}

The dialogue (from the film's captions, or its subtitles read off the picture), in order:
{dialogue}

What is seen (checked descriptions, numbered, in order):
{lines}

Think step by step, then answer with JSON only:
{{"characters": [{{"name": "...", "who": "role and relation to the others, from the dialogue"}}],
 "synopsis": "the plot in 4-6 sentences: who wants what, what happens, how it ends; include any time jump",
 "items": [{{"n": 1, "importance": 1-5}}]}}
importance: 5 = the plot turns on it, 4 = important to follow the story, 3 = useful, 2 = minor, 1 = adds nothing.
Base the story on the description, the dialogue and what is seen only; do not invent events."""
        doc = self.ask_json(prompt, 1600)
        if doc.get("synopsis"):
            chars = "; ".join(f"{c.get('name')}: {c.get('who')}" for c in doc.get("characters", []) if c.get("name"))
            self.story_synopsis = (doc["synopsis"].strip() + (f" Characters: {chars}." if chars else ""))[:1500]
        dropped = 0
        for it in doc.get("items", []):
            try:
                k, imp = int(it.get("n")) - 1, int(it.get("importance", 3))
            except (TypeError, ValueError):
                continue
            if 0 <= k < len(ls_):
                l = ls_[k]; l["importance"] = imp
                if imp <= 1 and not l.get("key") and not l.get("screen_text"):
                    l["state"], l["say_at"] = "dropped: adds nothing to the story", None
                    dropped += 1
        self.schedule()
        self.note(f"whole-film story: {len(doc.get('items', []))} lines ranked, {dropped} dropped")

    def said(self):
        """What is said, for the story pass: the captions; without captions with words, the subtitles burned into
        the picture as the screen-text reader saw them."""
        caps = getattr(self, "captions", [])
        if caps and not getattr(self, "asr_mode", False):
            return caps
        subs = self.subs() if SUB_READ else []
        return subs if len(subs) >= SUB_MIN else list(getattr(self, "burned", []))

    # ---- names, from the video's own captions -------------------------------------------------------------
    def set_captions(self, events):
        self.captions = [{"start": float(a), "end": float(b), "text": str(t)} for a, b, t in events if str(t).strip()]
        # no captions with words: the voice detector alone decides what is dialogue, and it also hears bleating,
        # mumbling, singing and music; Whisper then checks each piece for real words (see speech_with_words)
        self.asr_mode = not any(re.sub(r"\[[^\]]*\]|\([^)]*\)|[♪♫#]", "", c["text"]).strip() for c in self.captions)
        if self.asr_mode:
            self.note("no captions with words: each piece of voice is checked for real words (Whisper)")
        self.mentions = ln.mentions(self.captions)
        # when people speak, from the captions: merged with what VAD hears (each catches what the other misses);
        # a cue that is only a sound tag ("[music]", "♪") is not dialogue
        spoken = [c for c in self.captions if re.sub(r"\[[^\]]*\]|\([^)]*\)|[♪♫#]", "", c["text"]).strip()]
        self.caption_speech = [(max(0.0, c["start"] - 0.2), c["end"] + 0.2) for c in spoken if c["end"] > c["start"]]
        self.note(f"captions: {len(self.captions)} lines, names heard: {sorted({n for n, _, _ in self.mentions})}")
        self.learn_names()

    # ---- voiceprints: who is speaking each caption line ------------------------------------------------------
    def voices_and_names(self):
        if not hasattr(self, "names_lock"):
            self.names_lock = threading.Lock()
        if not self.names_lock.acquire(blocking=False):
            return                                    # the previous round is still running
        try:
            self.update_voices()
            self.learn_names()
        except Exception as e:
            self.note(f"voices/names error: {e}")
        finally:
            self.names_lock.release()

    def update_voices(self):
        """Embed every caption line whose sound has arrived (once), group the lines into voices, link each voice to
        the faces on screen while it speaks. Off for good (with a note) if the voice model is missing."""
        caps = getattr(self, "captions", None)
        if not caps or getattr(self, "voice_off", False):
            return
        if getattr(self, "voice_emb", None) is None:
            try:
                self.voice_emb = voices.Embedder()
            except Exception as e:
                self.voice_off = True
                self.note(f"voiceprints off: {e}")
                return
        new = 0
        for c in caps:
            if "vec" in c or c["end"] - c["start"] < voices.MIN_LINE:
                continue
            spoken = re.sub(r"\[[^\]]*\]|\([^)]*\)|[♪♫#]", "", c["text"]).strip()
            if not spoken or re.search(r"(^|\s)-\s*\S.*\s-\s*\S|^\s*-|>>", c["text"]):
                c["vec"] = None; continue             # a sound tag, or two speakers in one caption
            k0, k1 = int(c["start"] / SLOT), int(c["end"] / SLOT)
            if k1 >= len(self.have_audio) or not self.have_audio[k0:k1 + 1].all():
                continue                              # its sound has not arrived yet
            clip = voices.clip_of(self.audio, c["start"], c["end"])
            c["vec"] = self.voice_emb(clip) if clip is not None else None
            new += 1
        if not new:
            return
        done = [c for c in caps if c.get("vec") is not None]
        for c, v in zip(done, voices.cluster([c["vec"] for c in done])):
            c["voice"] = int(v)
        cast = [p for p in self.cast.people if len(p["seen"]) >= ls.SIGHTINGS]
        on = {k: set(f["people"]) for k, f in list(self.frames.items())}
        self.voice_people, self.voice_evidence = voices.link(done, on, [p["id"] for p in cast])
        n_voices = len({c["voice"] for c in done})
        linked = {v: ps for v, ps in self.voice_people.items() if ps}
        self.voice_stats = {"lines": len(done), "voices": n_voices, "linked": len(linked), "device": self.voice_emb.device}
        self.note(f"voices: {len(done)} lines, {n_voices} voices, {len(linked)} linked to faces " +
                  ", ".join(f"v{v}→{'/'.join(ps)}" for v, ps in linked.items()))

    def speaker_at(self, t):
        """The character whose voice says the caption line at time t (None if unknown)."""
        vp = getattr(self, "voice_people", {})
        for c in getattr(self, "captions", []):
            if c["start"] - 0.3 <= t <= c["end"] + 0.3 and c.get("voice") is not None:
                ps = vp.get(c["voice"]) or []
                return ps[0] if ps else None
        return None

    def learn_names(self):
        """Each time a name is said, who is on screen (1 s before to 2 s after)? A name goes to the character who
        is there at most of its mentions, clearly more than anyone else and more than they usually are (lift),
        by the best one-to-one assignment. Not enough evidence: the look label stays (a wrong name misleads)."""
        if not NAMES_FROM_DIALOGUE:
            return self.wiki_names() if NAMES_FROM_WIKI or NAMES_FROM_PAGE else None
        ms = getattr(self, "mentions", None)
        cast = [p for p in self.cast.people if len(p["seen"]) >= ls.SIGHTINGS]
        if not ms or not cast or not self.frames:
            return
        ids = [p["id"] for p in cast]
        secs = sorted(self.frames)
        on = {k: set(self.frames[k]["people"]) for k in secs}
        base = {c: np.mean([c in on[k] for k in secs]) for c in ids}
        names = sorted({n for n, _, _ in ms})
        # A name said to someone ("Look, Anna") means the LISTENER, while the camera is usually on the SPEAKER.
        # So a mention is evidence for the characters in the scene (within 15 s) who are NOT on screen as it is
        # said; only if nobody else is in the scene does the one on screen count.
        # With voiceprints the speaker is known: everyone else in the scene may be the listener (also on screen,
        # as in a two-shot), and "I'm Tom" is evidence for the speaker himself.
        def listeners(t, n, text):
            now = set().union(*[on.get(int(t) + d, set()) for d in (-1, 0, 1, 2)])
            scene = set().union(*[on.get(int(t) + d, set()) for d in range(-15, 16)])
            sp = self.speaker_at(t)
            if re.search(rf"\b(?:i'm|i am|my name is|call me)\s+{re.escape(n)}\b", text, re.I):
                return {sp} if sp else now
            if sp:
                return scene - {sp}
            # nobody else in the scene: a two-shot still counts (one of them is the listener), but a face alone on
            # screen is most likely the one SPEAKING
            return (scene - now) or (now if len(now) > 1 else set())
        scene_base = {c: np.mean([any(c in on.get(k + d, ()) for d in range(-15, 16, 5)) for k in secs[::5]]) for c in ids}
        share = np.zeros((len(names), len(ids))); count = {}
        for r, n in enumerate(names):
            said = [(t, text) for x, t, text in ms if x == n and int(t) <= max(secs)]
            count[n] = len(said)
            sets = [listeners(t, n, text) for t, text in said]
            for k, c in enumerate(ids):
                share[r, k] = np.mean([c in s_ for s_ in sets]) if sets else 0
        lift = share / np.array([max(scene_base[c], 1e-6) for c in ids])
        ok = (share >= 0.5) & (lift >= 1.2) & (np.array([count[n] for n in names])[:, None] >= 2)
        OLD = r"\b(grey|gray|white|silver)[- ](hair|haired|beard|bearded)|\bbeard|\bold|\belderly|\bbald"
        label_of = {p["id"]: (p.get("label") or "") for p in cast}
        is_old = {c: bool(re.search(OLD, label_of[c], re.I)) for c in ids}
        for r in range(len(names)):
            order = np.argsort(share[r])[::-1]
            if len(order) > 1 and share[r, order[0]] - share[r, order[1]] < 0.2:
                # a tie: one role played by a young and an old actor may share it (below); anything else is unclear
                if not (ok[r, order[0]] and ok[r, order[1]] and is_old[ids[order[0]]] != is_old[ids[order[1]]]):
                    ok[r] = False
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-(share * np.log1p(lift) * ok))
        got = {ids[k]: names[r] for r, k in zip(rows, cols) if ok[r, k]}
        # one role, two actors (young and old): a second face with the same strong evidence and no name of its own,
        # whose look says a different age, shares the name as "young X" / "old X"; no clear age, no sharing
        for k, n in list(got.items()):
            r = names.index(n)
            twins = [ids[j] for j in range(len(ids)) if ids[j] not in got and ok[r, j]]
            if len(twins) != 1:
                continue
            a_old, b_old = is_old[k], is_old[twins[0]]
            if a_old != b_old:
                got[k] = ("old " if a_old else "young ") + n
                got[twins[0]] = ("old " if b_old else "young ") + n
        # one character, two face groups (another outfit, light or angle): a face with no name that speaks with
        # the voice of a named face, and is never on screen together with it, takes that name
        both = lambda a, b: any(a in s_ and b in s_ for s_ in on.values())
        for v, ps in getattr(self, "voice_people", {}).items():
            named = [c for c in ps if c in got]
            if len(named) != 1:
                continue
            for c in ps:
                if c in ids and c not in got and not both(c, named[0]) and is_old[c] == is_old[named[0]]:
                    got[c] = got[named[0]]
                    self.note(f"voice: {c} speaks with the voice of {named[0]} and is never with them → {got[c]}")
        self.name_evidence = {names[r]: {ids[k]: [round(float(share[r, k]), 2), round(float(lift[r, k]), 1)] for k in range(len(ids))}
                              for r in range(len(names))}
        self.give_names(got, cast)

    def give_names(self, got, cast):
        """got {face id: name}: the faces take their names, and the lines already made call them by it."""
        changed = []
        for p in cast:
            n = got.get(p["id"])
            if n and p.get("name") != n:
                old = p.get("name"); p["name"] = n; changed.append((p, old))
        for p, old in changed:                        # lines already made call them by name too
            forms = [f for f in ((ae.compact(p["label"]), p["label"]) if p.get("label") else ()) if f] + ([old] if old else [])
            for l in self.lines:
                if l.get("screen_text"):
                    continue                          # text on screen is read as written
                for key in ("text", "say"):
                    if l.get(key):
                        for f in forms:               # whole words only: "Art" renamed must not touch "EARTH"
                            l[key] = re.sub(rf"\b{re.escape(f)}\b", p["name"], l[key], flags=re.I)
                        l[key] = l[key][:1].upper() + l[key][1:]
            self.note(f"name: {p['id']} ({p.get('label') or 'no label'}) is {p['name']}")
        if changed:
            self.name_by_face()

    def name_by_face(self):
        """A named character's face is on screen through a line's two looks, the only man (or woman) there, and the
        line speaks of one man (woman) in other words than their look label ("A man in a white coat writes…" while
        the face is the striped-tie man's): that is them. Only named characters (the listener: main characters by
        name), only when no one else of that sex, or of no known sex, is on screen."""
        people = {p["id"]: p for p in self.cast.people}
        sex = lambda k: (lambda lab: "woman" if re.search(r"\b(?:woman|girl)\b", lab) else
                         "man" if re.search(r"\b(?:man|boy)\b", lab) else None)((people.get(k) or {}).get("label") or "")
        n = 0
        for l in self.lines:
            if l.get("screen_text") or l.get("part_of") or not l.get("text") or \
                    re.search(rf"\b{ls.PICTURE}\b", l["text"], re.I):
                continue                              # the face may be the one in the photo (name_in_picture)
            looks = [set(self.frames.get(int(l["seen"]) + d, {}).get("people", [])) for d in (0, 1)]
            on = looks[0] | looks[1]
            if not on or any(sex(k) is None for k in on):
                continue
            seen_n = [x for x in ((l.get("evidence") or {}).get("people_seen") or []) if x is not None]
            if seen_n and max(seen_n) > len(on):
                continue                              # someone there whose face was not found: "the only woman" is not
                # known
            for g in ("man", "woman"):
                them = [k for k in on if sex(k) == g]
                if len(them) != 1 or not people[them[0]].get("name") or them[0] not in looks[0] & looks[1]:
                    continue
                words = ("man", "boy") if g == "man" else ("woman", "girl")
                ms = [m for m in ls.MENTION.finditer(l["text"]) if m.group(2).lower() in words]
                if len(ms) != 1 or re.search(rf"\b(?:another|other|two|three|four|five|second)\s+(?:\w+\s+)?{words[0]}|"
                                            rf"\b(?:{'men' if g == 'man' else 'women'}|people|others)\b", l["text"], re.I):
                    continue
                old = l["text"]
                l["text"] = (old[:ms[0].start()] + people[them[0]]["name"] + old[ms[0].end():]).strip()
                l["text"] = l["text"][:1].upper() + l["text"][1:]
                if l.get("say"):
                    l["say"] = l["say"].replace(ms[0].group(0), people[them[0]]["name"], 1)
                n += 1
                self.note(f"named by face: {old} → {l['text']}")
        if n:
            self.note(f"named by face: {n} lines")

    # ---- names from Wikipedia ------------------------------------------------------------------------------
    def wiki_fetch(self):
        f = self.cache_dir / f"{self.video_id}.wiki.json"     # once per video: the page does not change in a day
        try:
            if f.exists() and time.time() - f.stat().st_mtime < 86400:
                self.wiki = json.loads(f.read_text()) or None
            else:
                self.wiki = wiki.film_page(self.title)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(self.wiki, ensure_ascii=False))
            self.note(f"wikipedia: {self.wiki['url'] if self.wiki else 'no page for ' + repr(self.title)}")
        except Exception as e:
            self.wiki = None
            self.note(f"wikipedia error: {e}")

    def wiki_names(self):
        """Ask the model which face is which character of the page (the YouTube description, the Wikipedia page).
        Asked again only when the faces' labels change. A name must be in the text; one name, one face (or two: the
        same character young and old)."""
        texts = ([getattr(self, "about", "")] if NAMES_FROM_PAGE else []) + \
            ([self.wiki["text"]] if NAMES_FROM_WIKI and getattr(self, "wiki", None) else [])
        texts = [t for t in texts if t and t.strip()]
        page = {"text": "\n\n".join(texts)[:6000], "url": (getattr(self, "wiki", None) or {}).get("url", "YouTube description")}
        cast = [p for p in self.cast.people if p.get("label") and len(p["seen"]) >= ls.SIGHTINGS]
        if not texts or not cast:
            return
        key = tuple(sorted((p["id"], p["label"]) for p in cast))
        if key == getattr(self, "_wiki_key", None):
            return
        self._wiki_key = key
        fm = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
        rows, faces = [], []
        said = self.said()
        cast = sorted(cast, key=lambda p: -len(p["seen"]))[:12]   # the main characters: on screen longest
        for i, p in enumerate(cast, 1):
            forms = [f.lower() for f in (p["label"], ae.compact(p["label"]), p.get("name")) if f]
            # what they were seen doing: the lines written while their face was on screen (the lines speak of "a man
            # in a white coat", seldom of the face's label "the striped-tie man"), else those that use the label
            did = [l["text"] for l in self.lines if not l.get("screen_text") and not l.get("part_of")
                   and p["id"] in self.frames.get(int(l["seen"]), {}).get("people", [])][:5] or \
                  [l["text"] for l in self.lines if not l.get("screen_text") and any(f in (l.get("text") or "").lower() for f in forms)][:3]
            secs = sorted(p["seen"])
            heard = [c["text"] for c in said if int(c["start"]) in p["seen"]][:6]
            rows.append(f"{i}. {p['id']}: {p['label']}; on screen {len(secs)} s, first at {fm(secs[0])}, last at {fm(secs[-1])}"
                        + (f"; seen: {' / '.join(did)}" if did else "") + (f"; heard meanwhile: {' / '.join(heard)}" if heard else ""))
            if p.get("crops"):
                faces.append(p["crops"][0][1])
        # every face on one sheet, numbered as listed (one picture: the model server takes few per question)
        sheet = [ae.jpg(ls.strip_of(faces, h=240), 1800)] if len(faces) == len(cast) else []
        try:
            ans = ls.backends.vlm(self.model, WIKI_PROMPT.format(page=page["text"], people="\n".join(rows)), sheet,
                                  temperature=0.0, max_tokens=40 + 15 * len(rows), timeout=STORY_TIMEOUT)
            got = json.loads(re.search(r"\{.*\}", ans, re.S).group(0))
        except Exception as e:
            self._wiki_key = None                     # try again next round
            return self.note(f"names from the text: no answer ({e})")
        low = page["text"].lower()
        # the actors are in the text too ("王阿姨飾阿嬤", "Tom Hanks as Forrest"): their names are not the characters'
        actors = {a.lower() for a in re.findall(r"([^\s、，,：:；;／/]{1,8}?)\s*(?:飾演|飾)", page["text"])} | \
                 {" ".join(a.split()[i:]).lower() for a in re.findall(r"([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,2}) as [A-Z]",
                                                                      page["text"]) for i in range(len(a.split()))}
        ok = {}
        for k, n in got.items():
            if not isinstance(n, str) or n.strip().lower() in ("", "null", "none", "unknown"):
                continue
            n = n.strip()
            base = re.sub(r"^(?:young|younger|old|older)\s+", "", n, flags=re.I)
            if k in {p["id"] for p in cast} and base.lower() in low and base.lower() not in actors:
                ok[k] = n
        by = {}
        for k, n in ok.items():
            by.setdefault(n.lower(), []).append(k)
        # a name the model gave twice: one character in two face groups (another outfit, a hat, other light: 小美 with
        # and without her yellow hat) when those faces are never on screen together; else nobody's (v91 dropped
        # 小美 from every line said)
        both = lambda a, b: any(a in set(f.get("people") or []) and b in set(f.get("people") or [])
                                for f in self.frames.values())
        got = {k: n for k, n in ok.items()
               if len(by[n.lower()]) == 1 or not any(both(k, j) for j in by[n.lower()] if j != k)}
        # one character, two face groups the model named only once (v91: 小美 with her yellow hat, P63, named; the
        # same 小美 in her two-tone jacket, P99, left null): a face with no name that speaks with the voice of a named
        # face, is never on screen with it and is of the same sex, takes that name
        sex = lambda k: (lambda lab: "w" if re.search(r"\b(?:woman|girl)\b", lab) else "m" if re.search(r"\b(?:man|boy)\b", lab)
                         else None)(next((q.get("label") or "" for q in cast if q["id"] == k), ""))
        for v, ps in getattr(self, "voice_people", {}).items():
            named = [c for c in ps if c in got]
            if len(named) != 1:
                continue
            for c in ps:
                if c not in got and c in {q["id"] for q in cast} and not both(c, named[0]) and \
                        sex(c) is not None and sex(c) == sex(named[0]):
                    got[c] = got[named[0]]
                    self.note(f"voice: {c} speaks with the voice of {named[0]}, never with them → {got[c]}")
        self.name_evidence = {"wikipedia": page["url"], "people": rows, "answer": ans[:600], "kept": got}
        self.note(f"names from the text: {got or 'none'}")
        self.give_names(got, cast)

    def ask_extra(self, t):
        return ask_extra(story_upto(getattr(self, "story_snaps", []), t)["story"],
                         [p["name"] for p in self.cast.people if p.get("name")], self.lines, t, self.film_memory(t))

    def ask_now(self, t, question, jpg):
        if jpg:                                       # the viewer's own frame is the truest "now"
            with self.feed_lock:
                self.jpgs[int(round(t / SLOT))] = base64.b64decode(jpg.split(",")[-1])
        r = self.ask(t, question)
        if getattr(self, "out_lang", "en") == "zh" and r.get("answer"):
            r["answer"] = zh.answer(self.model, r["answer"], [p["name"] for p in self.cast.people if p.get("name")])
        return r


def story_upto(snaps, t):
    """No spoilers: the latest story summary that covers only what the viewer has already watched (time t).
    The story pass runs ahead of the viewer (Loading reads the whole film), so later summaries wait their turn."""
    ok = [(end, text) for end, text in snaps if end <= t + 1.0]
    return {"story": ok[-1][1], "story_upto": ok[-1][0]} if ok else {"story": "", "story_upto": None}


# ---- the AD wiki: describers improve the lines; every viewer hears the latest version -------------------------
EDIT_PROMPT = """You help a professional audio describer edit one line of the audio description (AD) of a film for
blind viewers.
The film: {title}
The story so far: {story}
Characters: {names}
Dialogue around this moment (m:ss):
{dialogue}
The line, said at {at}: {line}
{checked}The describer asks: {instruction}
Rewrite the line as the describer asks, in {lang}. One short sentence, present tense, about as long as now unless
asked otherwise; say what is seen, not what anyone thinks. Answer with the line only."""
EDIT_KEEP = """Checked by describers, so right (keep these exactly as written, character for character, unless the
describer asks to change them; never "correct" them from the dialogue or the story): {keep}
"""
EDIT_LOCK = threading.Lock()
WIKI_KEYS = ("text", "say", "zh", "zh_of", "say_zh")


def edit_keep(l, cur, names, instruction):
    """The words of a line a rewrite must keep: once a describer has edited or accepted it, the writing it quotes
    (「東山村」) and the names in it; never those the describer's request itself mentions."""
    if not any(v.get("how") not in ("AI draft",) for v in l.get("history") or []):
        return []
    quoted = [a or b or c for a, b, c in re.findall(r"「([^」]{1,40})」|“([^”]{1,40})”|\"([^\"]{1,40})\"", cur)]
    quoted += re.findall(r"寫著[:：]\s*([^，。,.」]{2,30})", cur)
    keep = list(dict.fromkeys([w.strip() for w in quoted if w.strip()] + [n for n in names if n and n in cur]))
    return [w for w in keep if w not in instruction]


def wiki_changed(l):
    """A line a describer changed (words, placed or held back), not only accepted."""
    return any(v.get("how") not in ("AI draft", "accepted") for v in l.get("history") or [])


def held_unique(placed, held):
    """The held lines a describer needs to see: not the same writing read again a few seconds later (a banner read
    at 2:09, 2:12 and 2:15), nor a line that says what a placed one near it already says."""
    import difflib
    out = []
    for l in sorted(held, key=lambda x: x["seen"]):
        t = squash(l.get("text", ""))
        if any(abs(o["seen"] - l["seen"]) <= ls.WRITING_NEAR and
               difflib.SequenceMatcher(None, t, squash(o.get("text", ""))).ratio() >= 0.6 for o in placed + out):
            continue
        out.append(l)
    return out


MOVE_KEYS = ("say_at", "over_quiet", "must", "importance", "state", "held", "dur")


def place_at(l, speech, cps, lang):
    """Where a line a describer placed is said: the first pause it fits in within STALE of its picture, otherwise at
    its picture, over the dialogue (the film is turned down while it speaks). Returns (time, over the dialogue)."""
    dur = zh.dur(l["say_zh"], cps) if lang == "zh" and l.get("say_zh") else \
        len((l.get("say") or l["text"]).split()) / ls.WORDS_PER_S + ls.VOICE_START
    l["dur"] = round(dur, 2)
    seen = float(l["seen"])
    for t0 in [seen] + sorted(b for a, b in speech if seen < b <= seen + ls.STALE):
        if any(a <= t0 < b for a, b in speech):
            continue
        nxt = min((a for a, b in speech if a > t0), default=1e9)
        if nxt - t0 >= dur + ls.SAFETY:
            return round(t0, 2), False
    return round(seen, 2), True


def wiki_edit(s, q):
    """One line of a prepared film, changed by a describer: "accept" it, "set" new words (in the language the panel
    shows), "revert" to an earlier version, or "rewrite": the model proposes new words for the describer's request
    (proposed only: nothing changes until the describer saves). Every change is kept in the line's history (how, by
    whom, when) and written to the video's cache, so every later viewer hears the latest version."""
    cached = isinstance(s, Cached)
    if q.get("version") == "original":
        return 409, {"error": "the AI's original is kept as it was: switch to the edited version to change a line"}
    cf = getattr(s, "cache_file", None) if cached else s.cache_dir / f"{getattr(s, 'cache_name', s.video_id)}.json"
    # no edits before the whole AD is done (every pass, saved): a draft still changing is not a describer's to sign
    if cf is None or not cf.exists() or not (cached or getattr(s, "cached_done", False)):
        return 409, {"error": "still preparing: lines can be edited once the whole AD is done"}
    lines = s.doc["lines"] + s.doc.get("held", []) if cached else s.lines
    l = next((x for x in lines if str(x.get("id")) == str(q.get("id"))), None)
    if l is None:
        return 404, {"error": "no such line"}
    lang, action = ("zh" if q.get("lang") == "zh" else "en"), str(q.get("action", ""))
    names = sorted({c["name"] for c in (s.doc.get("cast", []) if cached else s.cast.people) if c.get("name")})
    at = l.get("say_at") if l.get("say_at") is not None else l["seen"]
    if action == "rewrite":
        said = getattr(s, "captions", []) if cached else s.said()
        dialogue = "\n".join(f"({ls.ae_fmt(c['start'])}) {c['text']}" for c in said if at - 40 <= c["start"] <= at + 20) or "(none)"
        story = story_upto(s.doc.get("story", []) if cached else getattr(s, "story_snaps", []), at)["story"] or "(not yet)"
        cur = (l.get("say_zh") or l.get("zh") or l["text"]) if lang == "zh" else l["text"]
        instruction = str(q.get("instruction", ""))[:300] or "make it clearer"
        # what a describer fixed stays fixed: the words on screen quoted in the line and the names in it, once a
        # describer has edited or accepted it (東山村, corrected from 山東村, came back from a rewrite)
        keep = edit_keep(l, cur, names, instruction)
        prompt = EDIT_PROMPT.format(title=(s.doc.get("title") if cached else s.title) or "", story=story,
                                    names=", ".join(names) or "(none)", dialogue=dialogue, at=ls.ae_fmt(at), line=cur,
                                    checked=EDIT_KEEP.format(keep="; ".join(keep)) if keep else "",
                                    instruction=instruction,
                                    lang="Traditional Chinese as used in Taiwan" if lang == "zh" else "English")
        out = ""
        for _ in range(2):                            # once more if it changed what was checked
            out = ls.backends.vlm(s.model, prompt, [], max_tokens=120).strip().strip('"')
            out = out.splitlines()[0].strip() if out else ""
            lost = [k for k in keep if k not in out]
            if not lost:
                return 200, {"proposal": out}
            prompt += f"\nYour last answer changed {', '.join(lost)}: keep them exactly as written."
        return 200, {"proposal": out, "warning": f"the rewrite changed checked words: {', '.join(lost)}"}
    text = str(q.get("text", "")).strip()[:300]
    if action == "set" and not text:
        return 400, {"error": "empty line"}
    zh_text = None
    if action == "set" and lang == "en" and (l.get("zh") or getattr(s, "lang", "en") == "zh"):
        z = zh.one(s.model, text, names)              # an English edit: its Chinese made again at once
        zh_text = z if zh.CJK.search(z or "") else None
    editor = str(q.get("editor", "")).strip()[:40] or "a describer"
    now = time.time()

    def change(x):
        h = x.get("history") or []                    # a cached line never edited has "history": null
        x["history"] = h
        if not h:                                     # the first version: the AI's draft
            h.append({**{k: x.get(k) for k in WIKI_KEYS}, "how": "AI draft", "by": "StoryBridge", "at": None})
        if action == "accept":
            x["reviewed"] = {"by": editor, "at": now}
            h.append({"how": "accepted", "by": editor, "at": now})
            return
        if action in ("place", "hold"):
            x["reviewed"] = {"by": editor, "at": now}
            h.append({"how": "placed" if action == "place" else "held back", "by": editor, "at": now})
            return
        if action == "time":
            x["reviewed"] = {"by": editor, "at": now}
            h.append({"how": "moved", "from": moved_from, "to": x["say_at"], "by": editor, "at": now})
            return
        if action == "revert" and h[int(q.get("version", 0))].get("how") == "moved":   # undo a move
            v = h[int(q.get("version", 0))]
            if x.get("say_at") is not None and v.get("from") is not None:
                x["say_at"] = v["from"]
                x["over_quiet"] = any(a < x["say_at"] + float(x.get("dur") or 2) and b > x["say_at"] for a, b in speech)
            x["reviewed"] = {"by": editor, "at": now}
            h.append({"how": "moved", "from": v.get("to"), "to": x.get("say_at"), "by": editor, "at": now})
            return
        if action == "revert":
            v = h[int(q.get("version", 0))]
            for k in WIKI_KEYS:
                if k in v:
                    x[k] = v[k]
        elif lang == "zh":
            x["zh"], x["say_zh"], x["zh_of"] = text, text, x["text"]   # zh_of = text: never translated over again
        else:
            x["text"] = x["say"] = text
            if zh_text:
                x["zh"], x["say_zh"], x["zh_of"] = zh_text, zh_text, text
        x["reviewed"] = {"by": editor, "at": now}
        h.append({**{k: x.get(k) for k in WIKI_KEYS}, "how": "restored" if action == "revert" else "edited",
                  "by": editor, "at": now})

    speech = s.doc.get("speech", []) if cached else s.speech
    if action == "place":                             # a held line, judged worth it by a describer: said at its picture
        if l.get("say_at") is not None:
            return 409, {"error": "already placed"}
        if (lang == "zh" or getattr(s, "lang", "en") == "zh") and l.get("zh_of") != l["text"]:
            z = zh.one(s.model, l.get("say") or l["text"], names)
            if zh.CJK.search(z or ""):
                l["zh"], l["say_zh"], l["zh_of"] = z, z, l["text"]
        l["say_at"], l["over_quiet"] = place_at(l, speech, getattr(s, "cps", zh.ZH_CPS), lang)
        l["must"], l["importance"], l["state"] = True, 5, "scheduled (describer)"
        l.pop("held", None)
    elif action == "time":                            # a describer moves a placed line: before its picture by up to
        if l.get("say_at") is None:                   # 10 s (to prepare a turn), after it by up to a minute
            return 409, {"error": "not placed: press Say it first"}
        try:
            t = round(float(q.get("at")), 2)
        except (TypeError, ValueError):
            return 400, {"error": "no time"}
        dur_film = (s.doc.get("duration") if cached else s.duration) or 1e9
        if not (max(0.0, l["seen"] - 10) <= t <= min(dur_film, l["seen"] + 60)):
            return 400, {"error": f"the time must be within 10 s before and 60 s after its picture ({ls.ae_fmt(l['seen'])})"}
        moved_from = l["say_at"]
        l["say_at"] = t
        l["over_quiet"] = any(a < t + float(l.get("dur") or 2) and b > t for a, b in speech)   # over the dialogue: the
        l["state"] = "scheduled (describer)"                                                   # film is turned down
    elif action == "hold":                            # a placed line a describer finds not worth saying
        if l.get("say_at") is None:
            return 409, {"error": "not placed"}
        l["say_at"], l["state"], l["held"] = None, "held by a describer", "held by a describer"
        l.pop("over_quiet", None)
    if action not in ("accept", "set", "revert", "place", "hold", "time"):
        return 400, {"error": "unknown action"}
    try:
        with EDIT_LOCK:
            doc = s.doc if cached else json.loads(cf.read_text())
            doc.setdefault("held", [])
            fl = l if cached else next((x for x in doc["lines"] + doc["held"] if str(x.get("id")) == str(l.get("id"))), None)
            change(l)
            if fl is not None and fl is not l:        # the saved copy of a film prepared in this session
                fl.update(json.loads(json.dumps({k: l.get(k) for k in (*WIKI_KEYS, *MOVE_KEYS, "history", "reviewed")})))
            if fl is not None and action in ("time", "revert") and fl in doc["lines"]:
                doc["lines"].sort(key=lambda x: x["say_at"])
            if fl is not None and action in ("place", "hold"):   # from one list to the other, in film order
                src, dst = (doc["held"], doc["lines"]) if action == "place" else (doc["lines"], doc["held"])
                if any(x is fl for x in src):
                    src[:] = [x for x in src if x is not fl]
                    if action == "hold":
                        fl.pop("over_quiet", None)
                    dst.append(fl)
                    dst.sort(key=lambda x: x["say_at"] if x.get("say_at") is not None else x["seen"])
            cf.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    except (IndexError, ValueError) as e:
        return 400, {"error": f"no such version ({e})"}
    # longer than its gap: told, not refused (the describer decides; the film's sound is turned down while it speaks)
    if l.get("say_at") is None:
        return 200, {"line": {k: l.get(k) for k in (*WIKI_KEYS, *MOVE_KEYS, "id", "history", "reviewed")}, "over": 0}
    dur = zh.dur(l["say_zh"], getattr(s, "cps", zh.ZH_CPS)) if lang == "zh" and l.get("say_zh") else \
        len((l.get("say") or l["text"]).split()) / ls.WORDS_PER_S + ls.VOICE_START
    nxt = min((a for a, b in speech if a > at + 0.2), default=None)
    over = round(at + dur - nxt, 1) if nxt is not None and at + dur - nxt > 0.3 else 0
    return 200, {"line": {k: l.get(k) for k in (*WIKI_KEYS, *MOVE_KEYS, "id", "history", "reviewed")}, "over": over}


class Cached:
    """A video analysed before: its lines, played by their times; questions still see the viewer's frame."""

    def __init__(self, doc, model):
        doc["held"] = doc.get("held") or [dict(l, held="no place") for l in doc["lines"] if l.get("say_at") is None]
        doc["lines"] = [l for l in doc["lines"] if l.get("say_at") is not None]   # older caches kept unsaid lines
        doc["held"] = held_unique(doc["lines"], doc["held"])
        if not doc.get("original"):                   # made before originals were kept: each line's first version
            first = lambda l: dict(l, **{k: v for k, v in ((l.get("history") or [{}])[0]).items() if k in WIKI_KEYS})
            doc["original"] = json.loads(json.dumps({"lines": [first(l) for l in doc["lines"]],
                                                     "held": [first(l) for l in doc["held"]], "rebuilt": True}))
        self.version = "edited"
        for l in doc["lines"]:                        # and said late lines as "Just now, …": now as they are
            if re.match(r"Just now, ", l.get("say") or ""):
                l["say"] = l["say"][10:11].upper() + l["say"][11:]
            if (l.get("say_zh") or "").startswith("剛才，"):
                l["say_zh"] = l["say_zh"][3:]
        self.doc, self.model, self.last_seen = doc, model, time.time()
        self.jpg = None

    def tick(self, t, playing, seeked, wps=None, lang=None, cps=None):
        self.last_seen, self.t_now = time.time(), t
        if cps and 1.5 < float(cps) < 9:
            self.cps = float(cps)
        self.lang = lang or getattr(self, "lang", "en")
        if wps and 1.2 < float(wps) < 5:
            self.wps = float(wps)
        if lang == "zh" and not getattr(self, "_zh_started", False):
            self._zh_started = True
            threading.Thread(target=self.zh_all, daemon=True).start()
        sp = self.doc["speech"]
        return {"speech": any(a <= t < b for a, b in sp), "lookahead": 1e9, "analysed_to": self.doc["duration"],
                "received_to": self.doc["duration"], "duration": self.doc["duration"], "cached": True, "ad_done": True,
                "valid": [l["id"] for l in self.src()["lines"]],
                "lines": self.lines_for(lang) + [dict(l, state="held") for l in self.src().get("held", [])],
                "version": getattr(self, "version", "edited"),
                "edited": sum(1 for l in self.doc["lines"] + self.doc.get("held", []) if wiki_changed(l)),
                "cast": [{"id": c["id"], "label": c["label"], "name": c.get("name"), "seen": 0, "crops": 3, "why": None} for c in self.doc["cast"]],
                "speech_ahead": [(a, b) for a, b in sp if b > t and a < t + 20], "log": ["cached analysis"],
                "wps": wps or ls.WORDS_PER_S, "drops": {}, "cost_ms": 0, "reused": 0, "analysed": 0,
                "quality": self.doc.get("quality", "loading"), **story_upto(self.doc.get("story", []), t),
                **self.dialogue_once()}

    def dialogue_once(self):
        """The page's captions, sent back once (the panel's script shows them between the descriptions)."""
        caps = getattr(self, "captions", None) or []
        if len(caps) == getattr(self, "_dlg_sent", -1):
            return {}
        self._dlg_sent = len(caps)
        return {"dialogue": [{"start": c["start"], "end": c["end"], "text": c["text"]} for c in caps]}

    def zh_all(self):
        """Translate the cached lines that have no current Chinese, ten at a time, the ones nearest the viewer first
        (a line is usable as soon as its batch is done); each keeps the slot found for its English."""
        names = sorted({c["name"] for c in self.doc.get("cast", []) if c.get("name")})
        for l in self.doc["lines"]:
            if l.get("zh_of") == l["text"]:
                l["say_zh"] = (zh.JUST_NOW if l.get("recap") else "") + l["zh"]
        while not getattr(self, "closed", False):
            t = getattr(self, "t_now", 0.0)
            todo = sorted((l for l in self.doc["lines"] + self.doc.get("held", [])   # held lines last: for the wiki
                           if l.get("zh_of") != l["text"] and l.get("zh_tried") != l["text"]),
                          key=lambda l: (l.get("say_at") is None, l["seen"] < t - 15, abs(l["seen"] - t)))[:10]
            if not todo:
                break
            for l, z in zip(todo, zh.translate(self.model, [l["text"] for l in todo], names)):
                l["zh_tried"] = l["text"]
                if z:
                    l.update(zh=z, zh_of=l["text"], say_zh=(zh.JUST_NOW if l.get("recap") else "") + z)

    def src(self):
        """The version the viewer chose: the describers' edited one (default) or the AI's original."""
        return self.doc["original"] if getattr(self, "version", "edited") == "original" else self.doc

    def lines_for(self, lang):
        """In Chinese, each line's length is its Chinese length (the page skips a line that does not fit)."""
        lines = self.src()["lines"]
        if lang != "zh":                              # each line's length for the voice that says it
            wps = getattr(self, "wps", None)
            if not wps:
                return lines
            return [dict(l, dur=round(len((l.get("say") or l["text"]).split()) / wps * 1.1 + ls.VOICE_START, 2))
                    for l in lines]
        cps = getattr(self, "cps", zh.ZH_CPS)
        return [dict(l, dur=zh.dur(l["say_zh"], cps)) if l.get("say_zh") else l for l in lines]

    # questions: the same code as a film being prepared (Live.ask), on the frames kept on the server
    relevant, sees, ask = ls.Live.relevant, ls.Live.sees, ls.Live.ask

    def note(self, msg):
        print(f"[cached {self.doc.get('video_id', '?')}] {msg}", flush=True)

    def ask_extra(self, t):
        return ask_extra(story_upto(self.doc.get("story", []), t)["story"],
                         [c["name"] for c in self.doc.get("cast", []) if c.get("name")], self.doc["lines"], t,
                         memory.FilmMemory.from_doc(self.doc))

    def ask_now(self, t, question, jpg):
        if not jpg:
            return {"answer": "I cannot see the picture right now."}
        self.viewer = (float(t), cv2.imdecode(np.frombuffer(base64.b64decode(jpg.split(",")[-1]), np.uint8), cv2.IMREAD_COLOR))
        # the described lines (said or held) are what the question can be about; no shots or faces are kept
        self.lines = sorted(self.doc["lines"] + self.doc.get("held", []), key=lambda l: float(l["seen"]))
        self.frames = {}
        if not hasattr(self, "ask_cap"):
            self.ask_cap, self.ask_lock = DiskCap(self), threading.Lock()
        r = self.ask(t, question)
        if getattr(self, "lang", "en") == "zh" and r.get("answer"):
            r["answer"] = zh.answer(self.model, r["answer"], [c["name"] for c in self.doc.get("cast", []) if c.get("name")])
        return r


# the viewer's page gives up on a tick after 30 s ("StoryBridge 連不上伺服器"): a request
# still running after SLOW_DUMP s has every thread's stack written to the log once, to show what holds it up
INFLIGHT, SLOW_REQUEST, SLOW_DUMP = {}, 5.0, 12.0


def watchdog():
    import faulthandler
    dumped = set()
    while True:
        time.sleep(2)
        now = time.time()
        for (tid, t0), path in list(INFLIGHT.items()):
            if now - t0 > SLOW_DUMP and (tid, t0) not in dumped:
                dumped.add((tid, t0))
                print(f"=== /{path} running {now - t0:.0f} s: every thread's stack ===", flush=True)
                faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                sys.stdout.flush()


def handler(state):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(body))),
                         ("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "Content-Type"),
                         ("Cache-Control", "no-store")):
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Methods", "POST, GET, OPTIONS"),
                         ("Access-Control-Allow-Headers", "Content-Type"), ("Content-Length", "0")):
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self):
            p = self.path.split("?")[0].rstrip("/")
            if p == "" or p.endswith("/health") or p.endswith("health"):
                return self.send(200, {"ok": True, "sessions": len(state["sessions"]), "model": state["model"]})
            if p.split("/")[-1] in ("phone", "phone.html"):    # the paired phone's page (phone/paired.html)
                # the speaking rules are the extension's own file, put into the page: one copy for both
                speaker = (PHONE_PAGE.parents[1] / "extension/speaker.js").read_text().replace("</script", "<\\/script")
                body = PHONE_PAGE.read_text().replace("/*SPEAKER*/", speaker, 1).encode()
                self.send_response(200)
                for k, v in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                             ("Cache-Control", "no-store")):
                    self.send_header(k, v)
                self.end_headers(); self.wfile.write(body)
                return
            self.send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/").split("/")[-1]
            key = (threading.get_ident(), time.time())
            INFLIGHT[key] = path
            try:
                return self._post(path)
            finally:
                INFLIGHT.pop(key, None)
                took = time.time() - key[1]
                if took > SLOW_REQUEST:
                    print(f"slow request: /{path} took {took:.1f} s", flush=True)

        def _post(self, path):
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if path == "session":
                    vid = re.sub(r"[^A-Za-z0-9_-]", "", str(q.get("video_id", "")))[:20]
                    if not vid:
                        return self.send(400, {"error": "video_id"})
                    sid = uuid.uuid4().hex[:12]
                    code = new_code(state, sid)           # 4 digits: a phone joins this session with it
                    over_all = q.get("overlap") == "all"   # the test mode: said at its moment, over the dialogue
                    cf = state["cache"] / f"{vid}{'.all' if over_all else ''}.json"
                    doc = json.loads(cf.read_text()) if cf.exists() and not q.get("fresh") else None
                    stale = doc and not (doc.get("version") == CACHE_VERSION and doc.get("model", OLD_MODEL) == state["model"])
                    if cf.exists() and (q.get("fresh") or stale):
                        # made again (Re-make AD, or a newer version): the result so far is kept, never lost
                        bak = cf.with_name(f"{cf.stem}.bak-{time.strftime('%Y%m%d-%H%M%S')}.json")
                        shutil.copy2(cf, bak)
                        print(f"made again: {cf.name} kept as {bak.name}", flush=True)
                    if doc and doc.get("version") == CACHE_VERSION and doc.get("model", OLD_MODEL) == state["model"]:
                        state["sessions"][sid] = Cached(doc, state["model"])
                        state["sessions"][sid].cache_file = cf   # the AD wiki writes edits back here
                        state["sessions"][sid].code = code
                        return self.send(200, {"sid": sid, "cached": True, "code": code,
                                               "quality": doc.get("quality", "loading")})
                    fin = state.setdefault("finishing", {})
                    busy = fin.get(f"{vid}{'.all' if over_all else ''}")
                    if busy is not None and not getattr(busy, "cached_done", False) and not getattr(busy, "closed", False) \
                            and time.time() - getattr(busy, "saved_at", 0) < 1200:
                        return self.send(200, {"error": "This video is still being finished on the server (story, "
                                               "review, Chinese). Try again in a few minutes: it will then start at once."})
                    st = Stream(vid, float(q.get("duration") or 0), str(q.get("title", ""))[:200],
                                state["model"], state["cache"])
                    # the title often tells the plot too ("面對剩7天壽命的年輕人，她可以改變命運嗎？"): read with the description
                    st.about = about_text(f"{str(q.get('title', ''))[:200]}\n{q.get('about') or ''}")
                    st.say_over_all, st.cache_name = over_all, f"{vid}{'.all' if over_all else ''}"
                    st.code = code
                    state["sessions"][sid] = st
                    print(f"session {sid} for {vid} ({q.get('duration')} s): "
                          f"{q.get('title')}", flush=True)
                    return self.send(200, {"sid": sid, "cached": False, "code": code, "quality": "loading"})
                if path == "tts":                     # the voice, for an open session's computer or phone
                    if q.get("sid") not in state["sessions"]:
                        return self.send(403, {"error": "no such session"})
                    try:
                        audio, secs = tts.synth(str(q.get("text", "")), q.get("lang"))
                    except Exception as e:
                        return self.send(503, {"error": f"no server voice: {type(e).__name__}: {e}"[:200]})
                    return self.send(200, {"audio": base64.b64encode(audio).decode(), "dur": round(secs, 3)})
                if path == "pair":                    # a phone gives the code shown under the video
                    sid = state["codes"].get(re.sub(r"\D", "", str(q.get("code", "")))[:4])
                    if not sid or sid not in state["sessions"]:
                        return self.send(404, {"error": "No video with this code: check the 4 digits under the YouTube video."})
                    return self.send(200, {"sid": sid})
                s = state["sessions"].get(q.get("sid"))
                if s is None:
                    return self.send(410, {"error": "no such session (server restarted?)"})
                if path == "feed":
                    if isinstance(s, Cached):
                        return self.send(200, {"received_to": s.doc["duration"]})
                    if q.get("scout"):
                        s.scout_status = {**q["scout"], "at": time.time()}   # the scout window's state, for the viewer
                    return self.send(200, {"received_to": round(s.feed(q.get("frames", []), q.get("audio", [])), 1),
                                           "analysed_to": round(s.analysed_to(), 1)})
                if path == "tick":
                    arrived = time.time()                 # t was read about half a (network) round trip before this
                    ph = getattr(s, "phone", None)
                    ph_on = bool(ph) and time.time() - ph["seen"] < PHONE_GONE
                    speaks_on_phone = ph_on and q.get("out") == "phone"
                    # lines are timed for the voice that says them: the phone's, when the phone speaks
                    wps = (ph.get("wps") if speaks_on_phone else None) or q.get("wps")
                    cps = (ph.get("cps") if speaks_on_phone else None) or q.get("cps")
                    s.version = "original" if q.get("version") == "original" else "edited"   # both kinds of session
                    r = s.tick(float(q.get("t", 0)), bool(q.get("playing")), bool(q.get("seeked")), wps, q.get("lang"), cps)
                    # the film clock, for a paired phone: t was read when this request left the browser, half a network
                    # round trip before it arrived (rtt is measured without this server's own work, which can take a
                    # while during the analysis: counting it made the phone's clock late)
                    s.clock = {"t": float(q.get("t", 0)), "playing": bool(q.get("playing")), "rate": float(q.get("rate") or 1),
                               "at": arrived - min(1.0, max(0.0, float(q.get("rtt") or 0))) / 2,
                               "lang": q.get("lang") or "en",
                               "prepared": q.get("prepared"), "loading": bool(q.get("loading")),
                               "status": str(q.get("status", ""))[:300], "out": q.get("out") or "computer",
                               "announce": q.get("announce")}
                    s.last_r = r
                    cmds, s.remote = getattr(s, "remote", []), []
                    return self.send(200, dict(r, remote=cmds, proc=round(time.time() - arrived, 3), phone={
                        "connected": ph_on, "speaking": bool(ph_on and ph.get("speaking")), "code": getattr(s, "code", None)}))
                if path == "phone_tick":              # the paired phone: what the viewer's player last said, plus where
                    s.last_seen = time.time()         # the film is now (it keeps the session alive too)
                    s.phone = {"seen": time.time(), "speaking": bool(q.get("speaking")),
                               "wps": q.get("wps") if q.get("wps") and 1.2 < float(q["wps"]) < 5 else None,
                               "cps": q.get("cps") if q.get("cps") and 1.5 < float(q["cps"]) < 9 else None}
                    c, r0 = getattr(s, "clock", None), getattr(s, "last_r", None)
                    if not c or r0 is None:
                        return self.send(200, {"waiting": True})
                    now = time.time()
                    t_now = c["t"] + ((now - c["at"]) * c["rate"] if c["playing"] else 0.0)
                    # only what the phone's speaker.js reads, and only the lines near now: the whole film's lines and
                    # the diagnostics, 2.5 times a second, made the answer slow to arrive and the phone's clock late
                    near = [{k: l.get(k) for k in PHONE_LINE_KEYS} for l in list(r0["lines"])
                            if t_now - 30 <= (l["say_at"] if l.get("say_at") is not None else l["seen"]) <= t_now + 60]
                    return self.send(200, dict({k: r0.get(k) for k in ("speech", "valid", "speech_ahead")}, lines=near,
                                               t_now=round(t_now, 3), clock_age=round(now - c["at"], 2), proc=round(time.time() - now, 3),
                                               **{k: c[k] for k in ("playing", "rate", "lang", "prepared", "loading", "status", "out", "announce")}))
                if path == "remote":                  # the phone asks the viewer's player to pause / resume
                    cmd = str(q.get("cmd", ""))
                    if cmd not in REMOTE:
                        return self.send(400, {"error": "unknown command"})
                    s.remote = getattr(s, "remote", []) + [cmd]
                    return self.send(200, {"ok": True})
                if path == "snap":                    # the viewer's player, paused for a phone's question: its picture
                    s.snap = {"t": float(q.get("t", 0)), "jpg": q.get("jpg"), "at": time.time()}
                    return self.send(200, {"ok": True})
                if path == "ask":
                    jpg = q.get("jpg")
                    if not jpg and q.get("from_phone"):   # the phone has no picture: the player sends one when paused
                        deadline = time.time() + 4
                        while time.time() < deadline and not (getattr(s, "snap", None) and time.time() - s.snap["at"] < 120):
                            time.sleep(0.2)
                        sn = getattr(s, "snap", None)
                        jpg = sn["jpg"] if sn and time.time() - sn["at"] < 120 else None
                    return self.send(200, s.ask_now(float(q.get("t", 0)), str(q.get("question", "")), jpg))
                if path == "edit":                    # the AD wiki: a describer improves one line
                    return self.send(*wiki_edit(s, q))
                if path == "captions":
                    if isinstance(s, Stream):
                        s.set_captions(q.get("events", [])[:5000])
                    else:                             # a prepared film: the dialogue, for the wiki's rewrites
                        s.captions = [{"start": float(a), "end": float(b), "text": str(t)}
                                      for a, b, t in q.get("events", [])[:5000] if str(t).strip()]
                    return self.send(200, {"ok": True, "names_heard": sorted({n for n, _, _ in getattr(s, "mentions", [])})})
                if path == "close":
                    fin = state.setdefault("finishing", {})
                    if isinstance(s, Stream) and getattr(s, "saved_at", None) and not getattr(s, "cached_done", False):
                        # every picture is in and only the finishing passes are left: they go on without the page,
                        # and the film is cached for the next viewer (save() drives them)
                        fin[getattr(s, "cache_name", s.video_id)] = s
                        print(f"session {q.get('sid')} closed while finishing {s.video_id}: finishing on the server", flush=True)
                    else:
                        s.closed = True
                    state["sessions"].pop(q.get("sid"), None)
                    state["codes"].pop(getattr(s, "code", None), None)
                    return self.send(200, {"ok": True})
                self.send(404, {"error": "not found"})
            except Exception as e:                    # one bad request must not stop the server
                self.send(500, {"error": str(e)})
    return H


def new_code(state, sid):
    """A 4-digit code no open session uses (the phone types it, or scans it in the QR code)."""
    for _ in range(1000):
        c = f"{random.randint(0, 9999):04d}"
        if state["codes"].get(c) not in state["sessions"]:
            state["codes"][c] = sid
            return c
    raise RuntimeError("no free pairing code")


def reaper(state):
    while True:
        time.sleep(60)
        for sid, s in list(state["sessions"].items()):
            if time.time() - s.last_seen > IDLE:
                s.closed = True                           # ends its analysis thread, so its memory goes too
                state["sessions"].pop(sid, None)
                state["codes"].pop(getattr(s, "code", None), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--host", default=os.environ.get("STORYBRIDGE_HOST", "127.0.0.1"),
                    help="address to listen on; the default, this machine only, is what the Jupyter proxy needs")
    ap.add_argument("--model", default=os.environ.get("STORYBRIDGE_VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"))
    ap.add_argument("--cache", default=str(Path.home() / "StoryBridge/ext_cache"))
    a = ap.parse_args()
    state = {"sessions": {}, "codes": {}, "model": a.model, "cache": Path(a.cache).expanduser()}
    threading.Thread(target=reaper, args=(state,), daemon=True).start()
    threading.Thread(target=lambda: print(tts.check(), flush=True), daemon=True).start()
    print(f"StoryBridge extension server on {a.host}:{a.port} (model {a.model}, cache {state['cache']})", flush=True)
    threading.Thread(target=watchdog, daemon=True).start()
    ThreadingHTTPServer((a.host, a.port), handler(state)).serve_forever()


if __name__ == "__main__":
    main()
