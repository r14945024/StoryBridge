"""The film memory: who is who, what has happened, and when. Built from what the analysis already has (faces, the
checked lines, the events seen inside shots, the story pass's corrections), read by the story pass, questions and
the cache. Three kinds of event are kept apart and never mixed:
  seen         a description of one moment, checked against its frames ("a hand hangs at her side")
  event        an action or change seen across several frames of a shot, or a place compared with before
               ("an old man falls", "the bench is empty now")
  meaning      what the story makes of it, only with a quote of the dialogue (or an earlier event) that shows it
               ("阿珠 has died")
Without this, each part of the film was described on its own: the portrait at 12:50 (the old man fell at 5:20), the
hand that drops at 24:16, the places left empty at the end, and the same man called "a man" twice in 3 s (15:20)."""
import re

CLOTHES_OF = re.compile(r"^(?:the |a |an )?(.*)$", re.I)
STATE = [   # words of a line or event that change what a character is, from then on
    ("died", re.compile(r"\b(has died|have died|dies|died|is dead|passes away|passed away)\b|過世|去世|死了|死亡", re.I)),
    ("fell", re.compile(r"\b(falls?|collapses?|faints?|fell|collapsed)\b|倒下|昏倒", re.I)),
    ("left", re.compile(r"\b(leaves?|walks away|drives away|rides away|left)\b|離開", re.I)),
]


def fmt(t):
    t = float(t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def spans(seconds, gap=4):
    """Whole seconds seen → [(from, to)], seconds less than gap apart joined."""
    out = []
    for s in sorted(seconds):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = s
        else:
            out.append([s, s])
    return [(a, b) for a, b in out]


class FilmMemory:
    def __init__(self):
        self.characters = {}       # id -> {"id", "name", "look", "seen": [(from, to)], "named_by"}
        self.events = []           # {"t", "kind", "what", "on_screen": [ids], "names", "line", "basis"}

    # ---- building it ------------------------------------------------------------------------------------------
    def update(self, cast_people, lines, frames, upto=None):
        """Rebuilt from the analysis as it stands (cheap: a few hundred lines): characters from the faces, events
        from the lines. upto: only what happened before this time (no spoilers for a question)."""
        upto = 1e9 if upto is None else float(upto)
        chars = {}
        for p in cast_people:
            if not (p.get("label") or p.get("name")):
                continue
            seen = sorted(s for s in p.get("seen", ()) if s <= upto)
            if not seen:
                continue
            chars[p["id"]] = {"id": p["id"], "name": p.get("name"), "look": p.get("label"),
                              "seen": spans(seen), "named_by": p.get("why")}
        evs = []
        for l in sorted(lines, key=lambda l: float(l["seen"])):
            t = float(l["seen"])
            if t > upto or not l.get("text") or str(l.get("state", "")).startswith(("dropped", "skipped")):
                continue
            ev = l.get("evidence") or {}
            # on screen = the faces found then; it is not who does it (an old man falls while another face is seen):
            # what happens to a character is taken only from their name in the words (state_of)
            on = sorted(set(frames.get(int(t), {}).get("people", [])) & set(chars)) if frames else []
            named = lambda x: [c["name"] for c in chars.values() if c.get("name") and c["name"] in x]
            seen_text = l.get("fixed_from") or l["text"]
            evs.append({"t": round(t, 1), "kind": "event" if ev.get("event") else "seen", "what": seen_text,
                        "on_screen": on, "names": named(seen_text), "line": l.get("id"), "shot": l.get("shot"),
                        "importance": l.get("importance", 3)})
            if l.get("fixed_by"):                     # the story pass's correction: a meaning, with its quote
                evs.append({"t": round(t, 1), "kind": "meaning", "what": l["text"], "on_screen": on,
                            "names": named(l["text"]), "line": l.get("id"), "basis": f"dialogue: {l['fixed_by']}",
                            "importance": l.get("importance", 3)})
        self.characters, self.events = chars, evs
        return self

    @classmethod
    def from_doc(cls, doc):
        m = cls()
        mem = doc.get("memory") or {}
        m.characters = {c["id"]: c for c in mem.get("characters", [])}
        m.events = mem.get("events", [])
        return m

    def to_json(self):
        return {"characters": list(self.characters.values()), "events": self.events}

    # ---- the time line ----------------------------------------------------------------------------------------
    def state_of(self, cid, t):
        """What has happened to a character by time t (fell at 5:20; died at 24:16), from events naming them."""
        c = self.characters.get(cid) or {}
        out = []
        for e in self.events:
            if e["t"] > t or e["kind"] == "seen" and e.get("importance", 3) < 4:
                continue
            if c.get("name") and c["name"] in e.get("names", []):
                for state, rx in STATE:
                    if rx.search(e["what"]):
                        out.append(f"{state} at {fmt(e['t'])} ({e['kind']})")
        return out

    def present(self, t, near=3):
        """Characters on screen around time t."""
        return [c for c in self.characters.values() if any(a - near <= t <= b + near for a, b in c["seen"])]

    # ---- read by the prompts ----------------------------------------------------------------------------------
    def who(self, cid):
        c = self.characters.get(cid) or {}
        return (f"{c['name']} ({cid})" if c.get("name") else f"{cid}: {c.get('look') or 'someone'}") if c else cid

    def brief(self, t, before=None, most=14):
        """The memory up to time t, for a prompt: the characters met (with how they look and when they were seen
        last), and the events that matter before `before` (default t): actions across frames, meanings, and seen
        lines ranked 4 or 5."""
        before = t if before is None else before
        out = []
        chars = [c for c in self.characters.values() if c["seen"] and c["seen"][0][0] <= t]
        if chars:
            out.append("Characters (id: name or how they look; seen last; what has happened to them):")
            for c in sorted(chars, key=lambda c: c["seen"][0][0]):
                last = max(b for a, b in c["seen"] if a <= t)
                st = self.state_of(c["id"], t)
                out.append(f"  {c['id']}: {c.get('name') or '(no name)'}; {c.get('look') or ''}; "
                           f"seen last {fmt(last)}" + (f"; {', '.join(st)}" if st else ""))
        evs = [e for e in self.events if e["t"] < before and (e["kind"] != "seen" or e.get("importance", 3) >= 4)]
        if evs:
            out.append("Events so far (time, kind, what; kind: seen = one moment, event = seen across frames, "
                       "meaning = shown by the quote given; the faces on screen are not always who acts):")
            for e in evs[-most:]:
                on = ", ".join(self.who(k) for k in e.get("on_screen", []))
                out.append(f"  {fmt(e['t'])} {e['kind']}" + (f" [faces on screen: {on}]" if on else "") + f" {e['what']}" +
                           (f" ({e['basis']})" if e.get("basis") else ""))
        return "\n".join(out)

    def event_at(self, t, near=2.0):
        """The event or meaning remembered at about time t (a story fix may rest on it: "event 5:20")."""
        best = [e for e in self.events if e["kind"] != "seen" or e.get("importance", 3) >= 4]
        best = [e for e in best if abs(e["t"] - t) <= near]
        return min(best, key=lambda e: abs(e["t"] - t)) if best else None
