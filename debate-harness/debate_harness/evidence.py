"""Evidence as Scythe cards, and citation metrics.

The card code itself is bloom-debater's debater/scythe.py, loaded by path (set SCYTHE_PY to move it), so the
harness and the debater quote cards the same way Scythe's own case editor does.

Cards come from a Scythe server (SCYTHE_URL, SCYTHE_TOKEN) or a folder of card files (cards/<n>.md, as in a
team's record). Both teams get the same packet, which also keeps every seat's prompt prefix identical.
"""
from __future__ import annotations
import importlib.util, math, os, re, sys
from collections import Counter
from pathlib import Path

SCYTHE_PY = Path(os.environ.get("SCYTHE_PY", Path(__file__).resolve().parents[2] / "bloom-debater/debater/scythe.py"))


def _load():
    spec = importlib.util.spec_from_file_location("scythe_cards", SCYTHE_PY)
    if not spec or not SCYTHE_PY.exists():
        raise ImportError(f"Can't find scythe.py at {SCYTHE_PY}; set SCYTHE_PY")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scythe_cards"] = mod
    spec.loader.exec_module(mod)
    return mod


scythe = _load()
WORD = re.compile(r"[a-z]{3,}")
STOP = set("the and for that with this from have has are was were will would should could their there they them our its not but".split())


def relevant(cards: list[dict], motion: str, k: int) -> list[dict]:
    """The k cards whose tags and words share the most rare words with the motion."""
    docs = [Counter(w for w in WORD.findall(f"{c.get('tag') or c.get('title') or ''} {c['text']}".lower()) if w not in STOP) for c in cards]
    df = Counter(w for d in docs for w in d)
    q = {w for w in WORD.findall(motion.lower()) if w not in STOP}
    score = lambda d: sum(math.log(1 + len(docs) / df[w]) * (1 + math.log(d[w])) for w in q if d[w])
    ranked = sorted(range(len(cards)), key=lambda i: -score(docs[i]))
    return [cards[i] for i in ranked[:k] if score(docs[i]) > 0] or cards[:k]


def from_folder(folder: str | Path, motion: str, k: int = 12) -> list[dict]:
    return relevant(scythe.load_cards(folder), motion, k)


def from_server(motion: str, k: int = 12) -> list[dict]:
    s = scythe.Scythe()
    if not s.configured:
        raise ValueError("Set SCYTHE_URL (and SCYTHE_TOKEN) to read a team's cards")
    seen, out = set(), []
    for hit in s.search(motion, limit=k * 2):
        cid = hit.get("id") or hit.get("card_id")
        if cid not in seen and len(out) < k:
            seen.add(cid)
            out.append(s.card(cid))
    return out


def packet(cards: list[dict]) -> str:
    out = []
    for c in cards:
        side = scythe.filed_side(c)
        out.append(f"[#{c['id']}] {c.get('tag') or c.get('title') or 'untitled'} | {c.get('cite') or 'no cite'}"
                   f"{f' | filed {side.upper()}' if side else ''}\n{c['text']}")
    return "\n\n".join(out)


NUMBER = re.compile(r"\d")


def turn_metrics(text: str, cited, cards: dict[int, dict]) -> dict:
    """How much of one turn is a card's own words, token by token, and what it claims without a card."""
    tmap = cited.token_map()
    in_cards = " ".join(c["text"] for c in cards.values())
    own_numbers = [r["token"] for r in tmap if r["card"] is None and NUMBER.search(r["token"])]
    hows = Counter(q["how"] for q in cited.quotes)
    n = len(tmap)
    return {"tokens": n, "cited_tokens": sum(1 for r in tmap if r["card"] is not None),
            "cited_share": round(sum(1 for r in tmap if r["card"] is not None) / n, 3) if n else 0.0,
            "quotes_exact": hows["exact"], "quotes_normalized": hows["normalized"], "quotes_repaired": hows["repaired"],
            "quotes_rejected": len(cited.rejected), "cards": sorted({q["card"] for q in cited.quotes}),
            "unsourced_numbers": sum(1 for x in own_numbers if x not in in_cards)}, tmap


def token_map(turn: dict, cards: dict[int, dict]) -> list[dict]:
    """The card span each token of a finished turn reads, or none, made again from its text and its checked quotes."""
    return scythe.Cited(turn["text"], [{**q, "_card_text": cards[q["card"]]["text"]} for q in turn.get("quotes") or []
                                       if q["card"] in cards]).token_map()


def summarize(entries: list[dict]) -> dict:
    """Totals for a set of turns: citation and speed."""
    def total(k):
        return sum(e.get("citation", {}).get(k, 0) for e in entries)
    tok, cited = total("tokens"), total("cited_tokens")
    speed = [e["speed"] for e in entries if e.get("speed")]
    out_tokens = sum(s.get("output_tokens") or 0 for s in speed)
    gen_s = sum(s.get("seconds") or 0 for s in speed)
    first = [s["first_token_s"] for s in speed if s.get("first_token_s") is not None]
    return {"turns": len(entries), "tokens": tok, "cited_tokens": cited, "cited_share": round(cited / tok, 3) if tok else 0.0,
            "quotes": total("quotes_exact") + total("quotes_normalized") + total("quotes_repaired"),
            "quotes_exact": total("quotes_exact"), "quotes_normalized": total("quotes_normalized"),
            "quotes_repaired": total("quotes_repaired"), "quotes_rejected": total("quotes_rejected"),
            "cards_cited": len({c for e in entries for c in e.get("citation", {}).get("cards", [])}),
            "unsourced_numbers": total("unsourced_numbers"),
            "seconds": round(gen_s, 1), "output_tokens": out_tokens, "tokens_per_s": round(out_tokens / gen_s, 1) if gen_s else None,
            "first_token_s": round(sum(first) / len(first), 2) if first else None,
            "prompt_tokens": sum(s.get("prompt_tokens") or 0 for s in speed),
            "stopped_early": sum(1 for s in speed if s.get("stopped_early"))}


def metrics(result: dict) -> dict:
    turns = result["transcript"] + result["notes"]
    spoken = result["transcript"]
    return {"all": summarize(turns), "by_team": {s: summarize([e for e in spoken if e["side"] == s]) for s in ("pro", "con")},
            "by_seat": {seat: summarize([e for e in spoken if e["seat"] == seat]) for seat in result["seats"]}}
