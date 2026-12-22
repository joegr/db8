"""Scythe as the debater's evidence library.

A Scythe team server holds human-cut debate cards: verbatim evidence with a tag, a cite, and the
words a debater marked to read aloud. Cards link to each other (`answers`, `supports`,
`contradicts` ...), and every answer to a card is one of its frontlines. That makes Scythe a
curated argument graph, the piece Project Debater had to build by hand.

This client uses only routes in Scythe's published contract or its existing graph router:
  GET /api/search, GET /api/cards, GET /api/cards/{id}, GET /api/cards/{id}/backlinks,
  GET /api/graph/nodes/{id}/neighborhood, and the case editor's POST /cases/api/cases.
Configure with SCYTHE_URL and SCYTHE_TOKEN (a member's bearer token from signing in).

Citations work the way Scythe's cases do: a line read from a card is the card's exact words, at UTF-16 offsets
into its text, and nothing else counts as quoting it. find_quote() locates words a writer (or a model) says a
card contains, cite() turns a whole generated text into verified quotes and the writer's own words, and the
result maps every quoted token to exactly one span of one card.

This module needs only httpx, so other projects (the debate harness) load it by path.
"""
from __future__ import annotations
import difflib, json, os, re, unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import httpx

READ_STYLES = ("highlight", "underline")


def utf16_to_py(text: str, units: int) -> int:
    """A UTF-16 offset (as Scythe files count) to a Python string index."""
    count = 0
    for i, ch in enumerate(text):
        if count >= units:
            return i
        count += 2 if ord(ch) > 0xFFFF else 1
    return len(text)


def py_to_utf16(text: str, index: int) -> int:
    return len(text[:index].encode("utf-16-le")) // 2


def read_ranges(card: dict) -> list[tuple[int, int]]:
    """Python index ranges of the words a debater marked to read: highlights if any, else underlines."""
    text = card.get("text", "")
    for style in READ_STYLES:
        spans = [s for s in card.get("spans", []) if s.get("style") == style and s.get("key", "sc") == "sc"]
        if spans:
            out = sorted((s["start_char"], s["end_char"]) for s in spans)
            if out and max(e for _, e in out) > len(text):          # offsets were UTF-16
                out = [(utf16_to_py(text, a), utf16_to_py(text, b)) for a, b in out]
            return out
    return []


def read_text(card: dict) -> str:
    text, ranges = card.get("text", ""), read_ranges(card)
    if not ranges:
        return text
    return re.sub(r"\s+", " ", " … ".join(text[a:b].strip() for a, b in ranges)).strip()


MD_SPECIAL = "\\[]*_`<>~"


def escape_md(words: str) -> str:
    """Escape the words of a read line as Scythe's case editor does (its server unescapes and checks them)."""
    return "".join("\\" + ch if ch in MD_SPECIAL else ch for ch in words)


@dataclass
class Quote:
    card_id: int
    words: str
    start: int      # UTF-16 units, as Scythe checks them
    end: int

    def markdown(self) -> str:
        """A Scythe case read line. Its server accepts it only if the card says exactly these words here."""
        return f"[“{escape_md(self.words)}”](/#/cards/{self.card_id}?words={self.start}-{self.end})"


def quote_sentence(card: dict, sentence: str) -> Quote | None:
    """The exact words of `sentence` inside the card's text, as a Scythe case quote."""
    text = card.get("text", "")
    i = text.find(sentence.strip())
    if i < 0:
        return None
    j = i + len(sentence.strip())
    return Quote(card["id"], text[i:j], py_to_utf16(text, i), py_to_utf16(text, j))


SIDE_WORDS = re.compile(r"^\W*(?P<side>aff(?:irmative)?|pro|neg(?:ative)?|con)\b", re.I)


def filed_side(card: dict) -> str | None:
    """A card filed under "Aff …" / "Neg …" (or Pro / Con) is that side's, whatever its words say."""
    for name in (card.get("file"), card.get("block")):
        m = SIDE_WORDS.match(name or "")
        if m:
            return "pro" if m.group("side").lower().startswith(("aff", "pro")) else "con"
    return None


def card_passage(card: dict):
    from .corpus import Passage
    tag = card.get("tag") or card.get("title") or f"Card {card.get('id')}"
    words = read_text(card)
    topic = card.get("topic") or {}
    return Passage(id=f"card{card['id']}", text=words[:1200], context=card.get("text", "")[:2400],
                   title=f"{tag} ({card.get('cite') or 'no cite'})", section=card.get("block") or card.get("file") or "",
                   url=f"#/cards/{card['id']}", kind="card",
                   meta={"card_id": card["id"], "tag": tag, "side": filed_side(card),
                         "resolution": topic.get("resolution") if isinstance(topic, dict) else None})


class Scythe:
    def __init__(self, url: str | None = None, token: str | None = None, client: httpx.Client | None = None):
        self.url = (url or os.environ.get("SCYTHE_URL", "")).rstrip("/")
        token = token or os.environ.get("SCYTHE_TOKEN", "")
        self.http = client or httpx.Client(base_url=self.url, timeout=30,
                                           headers={"Authorization": f"Bearer {token}"} if token else {})

    @property
    def configured(self) -> bool:
        return bool(self.url)

    def _get(self, path: str, **params):
        r = self.http.get(path, params={k: v for k, v in params.items() if v is not None})
        r.raise_for_status()
        return r.json()

    def search(self, q: str, limit: int = 40) -> list[dict]:
        return self._get("/api/search", q=q, limit=limit).get("results", [])

    def card(self, card_id: int) -> dict:
        return self._get(f"/api/cards/{card_id}")

    def cards(self, topic: str | None = None, approved: bool | None = None, limit: int = 500) -> list[dict]:
        d = self._get("/api/cards", topic=topic, approved=approved, limit=limit)
        return d if isinstance(d, list) else d.get("items", d.get("results", []))

    def answers_to(self, card_id: int) -> list[dict]:
        """The card's frontlines: cards whose files link to it with `answers`."""
        return [b for b in self._get(f"/api/cards/{card_id}/backlinks") if b.get("relation", b.get("rel")) == "answers"]

    def neighborhood(self, node_id: int, depth: int = 1, relations: list[str] | None = None) -> dict:
        return self._get(f"/api/graph/nodes/{node_id}/neighborhood", depth=depth, relations=relations)

    def save_case(self, title: str, body: str) -> dict:
        r = self.http.post("/cases/api/cases", json={"title": title, "body": body})
        r.raise_for_status()
        return r.json()

    def passages(self, queries: list[str], per_query: int = 25, progress=None, trace=None) -> list[Passage]:
        """Cards found by the motion's queries, as passages. Full cards are fetched for their marks."""
        seen, out = set(), []
        for q in queries:
            for hit in self.search(q, per_query):
                cid = hit.get("id") or hit.get("card_id")
                if cid is None or cid in seen:
                    continue
                seen.add(cid)
                card = self.card(cid)
                p = card_passage(card)
                out.append(p)
                if trace:
                    trace.detail("retrieve", "scythe_card",
                                 f"card #{cid} {p.meta['tag']!r} ({card.get('cite')}) file={card.get('file')!r} "
                                 f"block={card.get('block')!r} side={p.meta['side'] or 'from tag'}",
                                 card_id=cid, tag=p.meta["tag"], cite=card.get("cite"), file=card.get("file"),
                                 block=card.get("block"), side=p.meta["side"], read_text=p.text, query=q)
            if trace:
                trace.event("retrieve", "scythe_search", f"Scythe {q!r}: {len(out)} cards so far", query=q)
            elif progress:
                progress(f"Searched Scythe cards: {q!r}")
        return out


# ---------------------------------------------------------------- card files

def parse_card_file(content: str) -> dict:
    """cards/<n>.md: JSON front matter between --- lines (the record), then a readable rendering."""
    content = content.replace("\r\n", "\n")
    end = content.find("\n---\n", 4)
    if not content.startswith("---\n") or end < 0:
        raise ValueError("not a Scythe card file")
    head = json.loads(content[4:end])
    if head.get("id") is None and head.get("issue") is not None:        # older files
        head["id"] = head["issue"]
    return head


def card_file(card: dict) -> str:
    keys = ("id", "title", "topic", "file", "block", "approved", "cite", "url", "source", "links", "spans", "text")
    head = {k: card.get(k, [] if k in ("links", "spans") else None) for k in keys}
    return f"---\n{json.dumps(head, ensure_ascii=False, indent=2)}\n---\n\n#### {card.get('tag') or card.get('title')}\n\n{card['text']}\n"


def load_cards(folder: str | Path) -> list[dict]:
    """Every card in a folder of card files, such as cards/ in a checkout of a team's record."""
    out = []
    for f in sorted(Path(folder).glob("*.md"), key=lambda f: (len(f.stem), f.stem)):
        card = parse_card_file(f.read_text(encoding="utf-8"))
        if card.get("id") is not None and card.get("text"):
            out.append(card)
    return out


# ---------------------------------------------------------------- tokens and quotes

# Words, numbers with their decimal points and commas, and single punctuation marks. Scythe snaps spans to
# spaCy's tokens; this matches them closely enough to count and to snap, without loading spaCy.
TOKEN = re.compile(r"\d+(?:[.,:]\d+)*%?|\w+(?:['’]\w+)*|[^\w\s]")


def tokens(text: str) -> list[tuple[int, int]]:
    """(start, end) of each token, in Python string indexes."""
    return [m.span() for m in TOKEN.finditer(text)]


def snap(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Expand a range to the whole tokens it touches, as Scythe does; None if it touches none."""
    touched = [(a, b) for a, b in tokens(text) if a < end and b > start]
    return (touched[0][0], touched[-1][1]) if touched else None


FOLD = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " "})


@lru_cache(maxsize=2048)            # a debate looks in the same few dozen cards again and again
def folded(text: str) -> tuple[str, list[int]]:
    """Text with quotes, dashes, case and runs of spaces made uniform, and where each of its characters came from.
    (Shared between callers: don't change the list.)"""
    out, where, space = [], [], False
    for i, ch in enumerate(unicodedata.normalize("NFC", text)):
        ch = ch.translate(FOLD).lower()
        if ch.isspace():
            if space or not out:
                continue
            ch, space = " ", True
        else:
            space = False
        out.append(ch)
        where.append(i)
    return "".join(out), where


@dataclass
class Found:
    quote: Quote
    how: str            # "exact", "normalized" (spacing, quote marks or case differed) or "repaired" (a few words differed)
    similarity: float   # 1.0 unless repaired
    said: str           # what the writer wrote


@lru_cache(maxsize=8192)            # a turn is checked again at each new sentence: each quote is looked for once
def closest(text: str, said: str, floor: float) -> tuple[float, int, int] | None:
    """The run of tokens in `text` most like `said`, of about as many tokens: (similarity, start, end), or None if
    none is at least `floor` alike. Slides a window over the text. Comparing letter by letter is slow, so a window is
    first held to a bound that can't be too low (how many letters the two share, in any order), kept up to date as
    the window moves; the few that could still win are compared in full. The answer is the same as comparing all."""
    f_text, where = folded(text)
    f_said = folded(said)[0].strip(" .,;:")
    toks, n = tokens(text), len(TOKEN.findall(said))
    # Where each token begins and ends in the folded text. Rare letters that change length when folded or composed
    # break that count, so then each window is folded on its own.
    whole = len(f_text) == len(where) and unicodedata.is_normalized("NFC", text)
    at = {i: k for k, i in enumerate(where)} if whole else {}
    m = difflib.SequenceMatcher(None, "", f_said, autojunk=False)
    need: dict[str, int] = {}
    for ch in f_said:
        need[ch] = need.get(ch, 0) + 1
    best = (0.0, 0, 0)
    for size in {n - 1, n, n + 1} - {0}:
        have: dict[str, int] = {}
        shared = lo = hi = 0                        # the window is f_text[lo:hi], and shares this many letters
        for s in range(0, max(1, len(toks) - size + 1)):
            if not toks:
                break
            a, b = toks[s][0], toks[min(s + size, len(toks)) - 1][1]
            if whole:
                to_lo, to_hi = at[a], at[b - 1] + 1
                for ch in f_text[hi:to_hi]:
                    have[ch] = have.get(ch, 0) + 1
                    shared += have[ch] <= need.get(ch, 0)
                for ch in f_text[lo:to_lo]:
                    shared -= have[ch] <= need.get(ch, 0)
                    have[ch] -= 1
                lo, hi = to_lo, to_hi
                bound = 2.0 * shared / ((hi - lo + len(f_said)) or 1)
                if bound < floor or bound <= best[0]:
                    continue
            m.set_seq1(f_text[lo:hi] if whole else folded.__wrapped__(text[a:b])[0])
            sim = m.ratio()
            if sim > best[0]:
                best = (sim, a, b)
    return best if best[2] and best[0] >= floor else None


def find_quote(card: dict, said: str, min_similarity: float = 0.88) -> Found | None:
    """Where the card says `said`. The quote returned is always the card's own words at their offsets: when the
    writer's words differ slightly, the card's words replace them ("repaired"); when they differ more, None."""
    text, said = card.get("text", ""), unicodedata.normalize("NFC", said).strip().strip("\"'“”‘’").strip()
    if len(TOKEN.findall(said)) < 2:
        return None

    def quote(i: int, j: int, how: str, sim: float = 1.0) -> Found | None:
        span = snap(text, i, j)
        if not span:
            return None
        i, j = span
        return Found(Quote(card["id"], text[i:j], py_to_utf16(text, i), py_to_utf16(text, j)), how, round(sim, 3), said)

    i = text.find(said)
    if i >= 0:
        return quote(i, i + len(said), "exact")
    f_text, where = folded(text)
    f_said = folded(said)[0].strip(" .,;:…")
    k = f_text.find(f_said)
    if k >= 0 and f_said:
        return quote(where[k], where[k + len(f_said) - 1] + 1, "normalized")
    # A few words changed: the passage of about as many tokens that is most like it.
    near = closest(text, said, min_similarity)
    return quote(near[1], near[2], "repaired", near[0]) if near else None


# “words” [#12], [#12] “words”, or [#12: words]: the card named right beside the quote. Straight quotes too.
CITED = re.compile(r"""[“"](?P<w1>[^”"\n]{1,1500}?)[”"]\s*\[#?(?P<c1>\d{1,9})\]"""
                   r"""|\[#?(?P<c2>\d{1,9})\]\s*[:,—–-]?\s*[“"](?P<w2>[^”"\n]{1,1500}?)[”"]"""
                   r"""|\[#(?P<c3>\d{1,9}):\s*(?P<w3>[^\]\n]{3,1500}?)\]"""
                   r"""|[“"](?P<w4>[^”"\n]{1,1500}?)[”"]""")       # any other quote: its card is named elsewhere in the sentence, or not at all
MARKER = re.compile(r"\[#(\d{1,9})\]")
SENTENCE = re.compile(r"(?<=[.!?])[”\"’)]*\s+|\n")


def sentence_card(text: str, a: int, b: int) -> int | None:
    """The card a sentence names nearest to the quote at a..b: “Card [#941] warns that … ‘words’”."""
    starts = [m.end() for m in SENTENCE.finditer(text, 0, a)]
    lo = starts[-1] if starts else 0
    m = SENTENCE.search(text, b)
    hi = m.start() if m else len(text)
    near = [(min(abs(x.start() - a), abs(x.start() - b)), int(x.group(1))) for x in MARKER.finditer(text, lo, hi)]
    return min(near)[1] if near else None


@dataclass
class Cited:
    """A generated text, split into the card's words (verified quotes) and the writer's own."""
    text: str                                   # what is spoken: quotes are the card's exact words, in “…”
    quotes: list[dict] = field(default_factory=list)       # each: start/end in text, card, card_start/card_end (UTF-16), how
    rejected: list[dict] = field(default_factory=list)     # quotes no card holds: their words stay, as the writer's own

    def token_map(self) -> list[dict]:
        """Every token of the text, one to one: a quoted token gives the card and the UTF-16 span it reads."""
        cards = {}
        out = []
        for a, b in tokens(self.text):
            q = next((q for q in self.quotes if q["start"] <= a and b <= q["end"]), None)
            row = {"token": self.text[a:b], "start": a, "end": b, "card": None}
            if q:
                # the k-th token of the quote is the k-th token of the card's words
                words, offset = q["words"], q["start"]
                ktoks = tokens(words)
                k = next(i for i, (x, y) in enumerate(ktoks) if offset + x == a)
                card_text = q["_card_text"]
                base = utf16_to_py(card_text, q["card_start"])
                x, y = ktoks[k]
                row.update(card=q["card"], card_start=py_to_utf16(card_text, base + x), card_end=py_to_utf16(card_text, base + y))
            out.append(row)
        return out

    def markdown(self) -> str:
        """The text with every quote as a Scythe read line: a valid case body."""
        out, last = [], 0
        for q in self.quotes:
            out += [self.text[last:q["start"] - 1], Quote(q["card"], q["words"], q["card_start"], q["card_end"]).markdown()]
            last = q["end"] + 1
        return "".join(out + [self.text[last:]])

    def public(self) -> dict:
        return {"quotes": [{k: v for k, v in q.items() if not k.startswith("_")} for q in self.quotes], "rejected": self.rejected}


def cite(generated: str, cards: dict[int, dict], min_similarity: float = 0.88, min_unnamed_words: int = 4,
         min_loose_words: int = 3) -> Cited:
    """Check every quote in a generated text against the cards.

    A quote with a card number beside it ([#12] “…” or “…” [#12]) is the speaker saying "this card says": it is
    checked against that card, then the rest (which must have those very words: words nearly like some other card's
    aren't that card's), and if no card holds it, it is rejected. A quote whose card is named
    elsewhere in its sentence is checked the same way, but is only rejected if it is long enough to be a claim
    (`min_loose_words`): a one-word "scare quote" is just speech. A quote naming no card counts only if some card has
    those exact words and it is at least `min_unnamed_words` long; otherwise it is left as written.
    Every quote that counts is rewritten as the card's own words, in “…”.
    """
    out, quotes, rejected, last = [], [], [], 0
    for m in CITED.finditer(generated):
        said = m.group("w1") or m.group("w2") or m.group("w3") or m.group("w4")
        beside = m.group("c1") or m.group("c2") or m.group("c3")
        cid = int(beside) if beside else sentence_card(generated, m.start(), m.end())
        if not said.strip():
            continue
        found = find_quote(cards[cid], said, min_similarity) if cid in cards else None
        if not found and (beside or cid is not None):          # the wrong card named, or a misremembered card: look in the rest
            found = next((f for c in cards.values() if c["id"] != cid and (f := find_quote(c, said, 1.0)) and f.how != "repaired"), None)
        if not found and cid is None and len(tokens(said)) >= min_unnamed_words:
            found = next((f for c in cards.values() if (f := find_quote(c, said, 1.0)) and f.how != "repaired"), None)
        before = generated[last:m.start()]
        pos = len("".join(out)) + len(before)
        if found:
            q = found.quote
            out += [before, f"“{q.words}”"]
            quotes.append({"start": pos + 1, "end": pos + 1 + len(q.words), "card": q.card_id, "card_start": q.start, "card_end": q.end,
                           "words": q.words, "how": found.how, "similarity": found.similarity, "named_card": cid,
                           "marker": bool(beside), "said": found.said, "_card_text": cards[q.card_id]["text"]})
        elif beside or (cid is not None and len(tokens(said)) >= min_loose_words):
            out += [before, said]           # the words stay, as the speaker's own, without quote marks
            rejected.append({"said": said, "named_card": cid, "why": "no such card" if cid not in cards else "not in the card"})
        else:
            out.append(generated[last:m.end()])                 # an ordinary quotation: left alone
        last = m.end()
    out.append(generated[last:])
    return Cited("".join(out), quotes, rejected)
