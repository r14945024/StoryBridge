"""The film's Wikipedia page: its plot and cast, for giving the characters their names.

    page = film_page("Some Film - 4k version (in HD) - Example channel")
    -> {"title": "Some Film", "lang": "en", "url": ..., "text": "<lead + plot + cast, plain text>"} or None

Only a page whose own title is written in the video's title is taken ("Some Film" in the line above, "片名" in
"學生劇展《片名》"): a search hit that merely shares words with it is some other work, and its names would be wrong.
Chinese titles are looked up in the Chinese Wikipedia first (Traditional script), then the English one.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "StoryBridge/0.12 (audio description research; non-commercial)"
KEEP = re.compile(r"plot|synopsis|story|summary|cast|characters|劇情|情節|故事|簡介|角色|演員|人物|主要", re.I)
MAX_CHARS = 5000
CJK = re.compile(r"[一-鿿]")


def _get(lang, params, timeout=10):
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": UA})
    for wait in (0, 3, 10):                           # 429 (too many requests): wait and ask again, twice
        time.sleep(wait)
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
    raise RuntimeError("Wikipedia: too many requests")


def _norm(s):
    return re.sub(r"[\W_]+", "", s.lower())


def queries(title):
    """What to search for: the name in 《》 or 「」, the part before ' - ' or '|', the whole title."""
    out = re.findall(r"[《「]([^》」]+)[》」]", title)
    out += [re.split(r"\s+[-|–—]\s+|\s*[|｜]\s*", title)[0], title]
    seen, keep = set(), []
    for q in out:
        q = re.sub(r"\((?:\d{4}|official|full|4k|hd)[^)]*\)|\[[^\]]*\]", "", q, flags=re.I).strip()
        if q and _norm(q) not in seen:
            seen.add(_norm(q)); keep.append(q)
    return keep


GENERIC = re.compile(r"^(?:version|official|full|movie|film|channel|trailer|teaser|episode|english|chinese|subtitles?|"
                     r"remastered|audio|description|described|口述影像版?|完整版|預告片?|正式版|中文字幕|高清|電影|影片)$", re.I)


def same_work(video_title, name, text):
    """A page with the same name may be another work (a short film is not the 1992 feature of the same title): something else
    in the video's title (the channel, the series, a year, the English title) must be in the page too. A video
    titled with the name alone has nothing else to check."""
    rest = video_title.replace(name, " ")
    words = re.findall(r"[A-Za-z]{4,}|\d{4}|[\u4e00-\u9fff]{2,}", rest)
    words = [w for w in words if not GENERIC.match(w)]
    if not words:
        return True
    low = text.lower()
    return any(w.lower() in low for w in words)


def _sections(text):
    """The lead, then the plot and cast sections (by their headings); other sections (production, reception) out."""
    parts = re.split(r"\n(={2,}\s*[^=\n]+?\s*={2,})\n", text)
    out, keep = [parts[0].strip()], False
    for i in range(1, len(parts) - 1, 2):
        head = parts[i].strip("= ").strip()
        if parts[i].startswith("==="):
            pass                                      # a subsection follows its section's choice
        else:
            keep = bool(KEEP.search(head))
        if keep and parts[i + 1].strip():
            out.append(f"{head}:\n{parts[i + 1].strip()}")
    return "\n\n".join(x for x in out if x)[:MAX_CHARS]


def film_page(title):
    if not title.strip():
        return None
    langs = ["zh", "en"] if CJK.search(title) else ["en", "zh"]
    whole = _norm(title)
    for lang in langs:
        for q in queries(title):
            try:
                hits = _get(lang, {"action": "query", "list": "search", "srsearch": q, "srlimit": 5})["query"]["search"]
            except Exception:
                continue
            for h in hits:
                name = re.sub(r"\s*\([^)]*\)$", "", h["title"])   # "Some Film (film)" -> "Some Film"
                if len(_norm(name)) < 2 or _norm(name) not in whole:
                    continue                          # not this video's title: another work
                params = {"action": "query", "prop": "extracts", "explaintext": 1, "titles": h["title"], "redirects": 1}
                if lang == "zh":
                    params["variant"] = "zh-tw"
                page = _get(lang, params)["query"]["pages"][0]
                text = page.get("extract") or ""
                if len(text) < 200 or not same_work(title, name, text):
                    continue
                return {"title": page["title"], "lang": lang, "text": _sections(text),
                        "url": f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_"))}
    return None


if __name__ == "__main__":
    import sys
    p = film_page(" ".join(sys.argv[1:]))
    print(json.dumps(p, ensure_ascii=False, indent=1)[:3000] if p else "no page")
