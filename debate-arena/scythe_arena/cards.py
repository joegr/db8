"""Scythe's card model.

A card is a tag, a cite and verbatim text, with spans (underline, highlight, emphasis) at UTF-16 offsets into that text.
A speech is a list of segments, each either the speaker's own words or a read line:

    {"say": "Surveillance chills speech."}
    {"read": 508, "card": "<the card's digest>", "start": 0, "end": 45, "words": "Surveillance techniques are not…"}

A read line counts only if the card says exactly those words at exactly that range, on whole tokens. That is the rule
Scythe's case editor applies to its [“words”](/#/cards/12?words=33-60) lines.

Finding quotes in what someone wrote is the debate harness's (harness.py). Checking a finished speech is here, and needs
nothing else, so a saved record can be verified on its own. Page segmentation (`segment`) is from scythe-ocr's layout.py.
"""
from __future__ import annotations

import re
import unicodedata

from .crypto import digest
from .harness import evidence

STYLES = ("underline", "highlight", "emphasis")
FIELDS = ("kind", "topic", "side", "block", "tag", "cite", "url", "text", "spans")
KINDS = ("evidence", "analytic")        # analytic: an argument with no source behind it


class BadCard(ValueError):
    pass


def card_digest(card: dict) -> str:
    """A card's identity. Its library number isn't part of it, so the same card has the same digest anywhere."""
    return digest("card", {k: card[k] for k in FIELDS})


# ---------------------------------------------------------------- UTF-16 offsets, as Scythe counts them


def u16len(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-16-le")) // 2


def to_u16(text: str, index: int) -> int:
    return index if text.isascii() else u16len(text[:index])


def slice16(text: str, a: int, b: int) -> str | None:
    units = text.encode("utf-16-le")
    if not 0 <= a <= b <= len(units) // 2:
        return None
    try:
        return units[a * 2:b * 2].decode("utf-16-le")
    except UnicodeDecodeError:          # cuts a character in half
        return None


# ---------------------------------------------------------------- tokens

TOKEN = re.compile(r"\d+(?:[.,:]\d+)*%?|\w+(?:['’]\w+)*|[^\w\s]")


def tokens(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in TOKEN.finditer(text)]


def snap(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Expand a range to the whole tokens it touches; None if it touches none."""
    touched = [(a, b) for a, b in tokens(text) if a < end and b > start]
    return (touched[0][0], touched[-1][1]) if touched else None


# ---------------------------------------------------------------- quoting


def read_line(card: dict, i: int, j: int) -> dict | None:
    """The read segment for card text[i:j] (Python indexes), grown to whole tokens."""
    text = card["text"]
    span = snap(text, i, j)
    if not span:
        return None
    i, j = span
    return {"read": card["id"], "card": card["digest"], "start": to_u16(text, i), "end": to_u16(text, j), "words": text[i:j]}


def cite(written: str, cards: dict[int, dict]) -> dict:
    """What someone wrote, as segments. The harness checks the quotes: those a card holds become read lines in the card's
    own words, and one that names a card that doesn't hold it is refused, its words left as the speaker's own."""
    got = evidence().scythe.cite(written, cards)
    segments, last = [], 0
    for q in got.quotes:
        if own := got.text[last:q["start"] - 1]:            # the text has each quote inside “…”
            segments.append({"say": own})
        segments.append({"read": q["card"], "card": cards[q["card"]]["digest"], "start": q["card_start"], "end": q["card_end"], "words": q["words"]})
        last = q["end"] + 1
    if got.text[last:]:
        segments.append({"say": got.text[last:]})
    return {"segments": segments,
            "checks": [{"read": q["card"], "how": q["how"], "said": q["said"], "named": q["named_card"]} for q in got.quotes],
            "refused": [{"said": r["said"], "named": r["named_card"], "why": r["why"]} for r in got.rejected]}


# ---------------------------------------------------------------- speeches as segments


def spoken(segments: list[dict]) -> str:
    return "".join(s["say"] if "say" in s else f"“{s['words']}”" for s in segments)


def labelled(segments: list[dict]) -> str:
    """As debaters and judges read it: each checked quote followed by its card's number."""
    return "".join(s["say"] if "say" in s else f"“{s['words']}” [#{s['read']}]" for s in segments)


def word_count(segments: list[dict]) -> int:
    return len(spoken(segments).split())


def read_share(segments: list[dict]) -> int:
    """Percent of the speech's tokens that are a card's own words."""
    read = sum(len(tokens(s["words"])) for s in segments if "read" in s)
    total = read + sum(len(tokens(s["say"])) for s in segments if "say" in s)
    return round(100 * read / total) if total else 0


def check_segments(segments, lookup) -> list[int]:
    """Refuse a speech unless every segment is well formed and every read line is exactly what its card says there.
    `lookup(id)` gives a card the speaker may use, or None. Returns the cards read."""
    if not isinstance(segments, list) or not segments or len(segments) > 400:
        raise BadCard("a speech is a list of segments")
    used = []
    for s in segments:
        if not isinstance(s, dict):
            raise BadCard("a segment is an object")
        if set(s) == {"say"} and isinstance(s["say"], str) and s["say"]:
            continue
        if set(s) != {"read", "card", "start", "end", "words"} or not all(type(s[k]) is int for k in ("read", "start", "end")):
            raise BadCard("a segment is the speaker's words, or a card's")
        card = lookup(s["read"])
        if not card or card["digest"] != s["card"]:
            raise BadCard(f"card #{s['read']} isn't one you can read")
        if s["start"] >= s["end"] or slice16(card["text"], s["start"], s["end"]) != s["words"]:
            raise BadCard(f"card #{s['read']} doesn't say that there")
        starts = {to_u16(card["text"], a) for a, _ in tokens(card["text"])}
        ends = {to_u16(card["text"], b) for _, b in tokens(card["text"])}
        if s["start"] not in starts or s["end"] not in ends:
            raise BadCard("a read line starts and ends on whole words")
        used.append(s["read"])
    if not spoken(segments).strip():
        raise BadCard("say something")
    return sorted(set(used))


# ---------------------------------------------------------------- cutting cards


def clean_card(c: dict) -> dict:
    """A card someone is saving: its fields, checked."""
    def line(k, limit, need=False):
        v = c.get(k) or ""
        if not isinstance(v, str) or len(v) > limit or (need and not v.strip()):
            raise BadCard(f"{k} is missing or too long")
        return " ".join(v.split())
    text = c.get("text")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 12000:
        raise BadCard("a card needs its text, up to 12,000 characters")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()
    if c.get("side") not in ("pro", "con") or c.get("kind", "evidence") not in KINDS:
        raise BadCard("file the card under pro or con")
    url = line("url", 500)
    if url and not re.match(r"https?://[^\s]+$", url):
        raise BadCard("a link starts with http:// or https://")
    size, spans = u16len(text), []
    if not isinstance(c.get("spans") or [], list) or len(c.get("spans") or []) > 500:
        raise BadCard("too many marks")
    for s in c.get("spans") or []:
        a, b, style = (s.get("start_char"), s.get("end_char"), s.get("style")) if isinstance(s, dict) else (None,) * 3
        if type(a) is not int or type(b) is not int or style not in STYLES or not 0 <= a < b <= size or slice16(text, a, b) is None:
            raise BadCard("a mark is outside the card's text")
        spans.append({"label": style, "key": "sc", "style": style, "start_char": a, "end_char": b})
    kind = c.get("kind", "evidence")
    return {"kind": kind, "topic": line("topic", 80, True), "side": c["side"], "block": line("block", 80), "tag": line("tag", 300, True),
            "cite": line("cite", 500, kind == "evidence"), "url": url, "text": text,
            "spans": sorted(spans, key=lambda s: (s["start_char"], -s["end_char"], s["style"]))}


_YEAR = re.compile(r"\b(?:'\d{2}|\d{2}|(?:19|20)\d{2})\b")


def _is_cite(line: str) -> bool:
    return bool(_YEAR.search(line)) and len(line) < 400


def _taggy(line: str) -> bool:
    return 0 < len(line) <= 200 and not line.endswith((".", ",", ";", ":")) and not _is_cite(line)


def _tag_over(lines: list[str], j: int) -> int | None:
    i = j - 1
    while i >= 0 and not lines[i]:
        i -= 1
    tagged = []
    while i >= 0 and lines[i] and _taggy(lines[i]) and len(tagged) < 3:
        tagged.append(i)
        i -= 1
    return None if not tagged or (i >= 0 and lines[i]) else tagged[-1]


def segment(page: str) -> list[dict]:
    """A page of evidence as its cards: each a tag (up to three short lines) with its cite right under it, then the
    body, to the next tag. Text before the first tag, or a page with none, comes back as a body with no tag."""
    lines = [" ".join(ln.split()) for ln in page.replace("\r\n", "\n").replace("\f", "\n").split("\n")]
    cites = {s: j for j, ln in reversed(list(enumerate(lines))) if _is_cite(ln) and (s := _tag_over(lines, j)) is not None}
    starts = sorted(cites)
    ranges = list(zip(starts, [*starts[1:], len(lines)]))
    if any(lines[:starts[0]] if starts else lines):
        ranges.insert(0, (0, starts[0] if starts else len(lines)))
    out = []
    for a, b in ranges:
        j = cites.get(a)
        body = "\n".join(lines[(a if j is None else j + 1):b]).strip()
        body = re.sub(r"\n{2,}", "\0", body).replace("\n", " ").replace("\0", "\n")      # rejoin wrapped lines
        if body:
            out.append({"tag": "" if j is None else " ".join(x for x in lines[a:j] if x), "cite": "" if j is None else lines[j], "text": body})
    return out
