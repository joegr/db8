"""Scythe as the debater's evidence library.

A Scythe team server holds human-cut debate cards: verbatim evidence with a tag, a cite, and the
words a debater marked to read aloud. Cards link to each other (`answers`, `supports`,
`contradicts` ...), and every answer to a card is one of its frontlines. That makes Scythe a
curated argument graph, the piece Project Debater had to build by hand.

This client uses only routes in Scythe's published contract or its existing graph router:
  GET /api/search, GET /api/cards, GET /api/cards/{id}, GET /api/cards/{id}/backlinks,
  GET /api/graph/nodes/{id}/neighborhood, POST /api/cases.
Configure with SCYTHE_URL and SCYTHE_TOKEN (a member's bearer token from signing in).
"""
from __future__ import annotations
import os, re
from dataclasses import dataclass
import httpx
from .corpus import Passage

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


@dataclass
class Quote:
    card_id: int
    words: str
    start: int      # UTF-16 units, as Scythe checks them
    end: int

    def markdown(self) -> str:
        return f"[“{self.words}”](/#/cards/{self.card_id}?words={self.start}-{self.end})"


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


def card_passage(card: dict) -> Passage:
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
        r = self.http.post("/api/cases", json={"title": title, "body": body})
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
