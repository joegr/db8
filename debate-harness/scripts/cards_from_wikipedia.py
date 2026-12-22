"""Cut Scythe card files from Wikipedia pages that bloom-debater has already fetched (no network).

  .venv/bin/python scripts/cards_from_wikipedia.py surveillance Snowden --out cards/surveillance

Each card is one paragraph of a page's text, verbatim, cut at sentence ends to at most 120 words, with the page and
section as its tag and Wikipedia as its cite. The files are in Scythe's card format (cards/<n>.md), unfiled.
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debate_harness.evidence import scythe  # noqa: E402

CACHE = Path(__file__).resolve().parents[2] / "bloom-debater/data/cache/wiki"
SKIP = re.compile(r"^(see also|references|external links|further reading|notes|bibliography|sources|citations)$", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")


def pages():
    for f in sorted(CACHE.glob("*.json")):
        for p in (json.loads(f.read_text()).get("query", {}).get("pages") or []):
            if isinstance(p, dict) and p.get("extract"):
                yield p["title"], p["extract"]


def paragraphs(text: str):
    section = None
    text = re.sub(r"(?m)^(=+[^=\n].*?=+)[ \t]*$", r"\n\n\1\n\n", text)      # a heading stands alone, whatever follows it
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        head = re.fullmatch(r"=+\s*(.*?)\s*=+", block)
        if head:
            section = head.group(1)
            continue
        if section and SKIP.match(section):
            continue
        if len(block.split()) >= 25:
            yield section, block


def cut(block: str, most: int = 120):
    card = []
    for s in SENTENCE_END.split(block):
        if card and len(" ".join(card + [s]).split()) > most:
            yield " ".join(card)
            card = []
        card.append(s)
    if len(" ".join(card).split()) >= 25:
        yield " ".join(card)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("words", nargs="+", help="cut cards from pages whose titles contain any of these")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for title, text in pages():
        if not any(w.lower() in title.lower() for w in a.words):
            continue
        for section, block in paragraphs(text):
            for words in cut(block):
                n += 1
                card = {"id": n, "title": f"{title}{': ' + section if section else ''}",     # a card's title is its tag
                        "cite": f"Wikipedia, “{title}”", "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                        "text": words}
                (a.out / f"{n}.md").write_text(scythe.card_file(card), encoding="utf-8")
    print(f"{n} cards in {a.out}")


if __name__ == "__main__":
    main()
