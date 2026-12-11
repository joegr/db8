"""Evidence corpus: Wikipedia pages fetched on demand and cached, split into sentence passages.

Project Debater indexed 10 billion newspaper sentences ahead of time. Here preparation
searches Wikipedia for the motion's expanded queries, fetches the plain text of the best
pages once, and keeps them on disk, so later debates on the same topic are offline.
"""
from __future__ import annotations
import hashlib, json, re, time
from dataclasses import dataclass, field
import httpx
from . import config

SKIP_SECTIONS = re.compile(r"^(see also|references|external links|further reading|notes|bibliography|sources|citations)$", re.I)


@dataclass
class Passage:
    id: str
    text: str          # the sentence that is scored and quoted
    context: str       # it plus its neighbours, given to BLOOM
    title: str
    section: str
    url: str
    kind: str = "wiki"     # wiki | card (Scythe) | lead (crowd-sourced argument from the knowledge base)
    meta: dict = field(default_factory=dict)


class Wikipedia:
    _last = 0.0     # shared by all instances: one pace per process
    def __init__(self, cache_dir=config.CACHE / "wiki", client: httpx.Client | None = None):
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.http = client or httpx.Client(headers={"User-Agent": config.USER_AGENT, "Accept-Encoding": "gzip"},
                                           timeout=30, follow_redirects=True)

    def _get(self, params: dict) -> dict:
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        for attempt in range(5):          # serial requests, paced, honouring Retry-After
            wait = Wikipedia._last + config.WIKI_MIN_INTERVAL - time.time()
            if wait > 0:
                time.sleep(wait)
            Wikipedia._last = time.time()
            r = self.http.get(config.WIKI_API, params={**params, "format": "json", "formatversion": 2, "maxlag": 5})
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            code = data.get("error", {}).get("code")
            if r.status_code == 200 and code not in ("ratelimited", "maxlag"):
                path.write_text(json.dumps(data))
                return data
            retry = r.headers.get("retry-after", "")
            time.sleep(float(retry) if retry.isdigit() else 5 * 2 ** attempt)
        raise RuntimeError(f"Wikipedia request failed: {r.status_code} {code or r.text[:120]}")

    def search(self, query: str, limit: int = config.WIKI_RESULTS_PER_QUERY) -> list[str]:
        d = self._get({"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "srprop": ""})
        return [h["title"] for h in d.get("query", {}).get("search", [])]

    def page_text(self, title: str) -> str:
        d = self._get({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title})
        pages = d.get("query", {}).get("pages", [])
        return pages[0].get("extract", "") if pages else ""


SENT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z\"(])")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT.split(text) if s.strip()]


def passages_from_page(title: str, text: str) -> list[Passage]:
    url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
    out, section, skip = [], "", False
    for block in re.split(r"\n+", text):
        h = re.match(r"^=+\s*(.*?)\s*=+$", block.strip())
        if h:
            section = h.group(1)
            skip = bool(SKIP_SECTIONS.match(section))
            continue
        if skip:
            continue
        sents = sentences(block)
        for i, s in enumerate(sents):
            words = len(s.split())
            if words < 8 or words > 70 or s.endswith(":"):
                continue
            ctx = " ".join(sents[max(0, i - 1): i + 2])
            pid = hashlib.sha1(f"{title}|{s}".encode()).hexdigest()[:12]
            out.append(Passage(pid, s, ctx, title, section, url))
    return out


def gather(queries: list[str], wiki: Wikipedia, max_pages: int = config.MAX_PAGES, progress=None, trace=None) -> list[Passage]:
    """Search each query, keep pages in order of how many queries found them, split them."""
    votes: dict[str, float] = {}
    for qi, q in enumerate(queries):
        found = wiki.search(q)
        for rank, title in enumerate(found):
            votes[title] = votes.get(title, 0) + 1 / (rank + 2) + (0.5 if qi < 2 else 0)
        if trace:
            trace.event("retrieve", "wiki_search", f"Wikipedia {q!r} → {', '.join(found[:4])}{'…' if len(found) > 4 else ''}",
                        query=q, titles=found)
        elif progress:
            progress(f"Searched Wikipedia: {q!r}")
    titles = sorted(votes, key=votes.get, reverse=True)[:max_pages]
    if trace:
        trace.detail("retrieve", "wiki_pages", f"Reading {len(titles)} pages", pages=[{"title": t, "votes": round(votes[t], 3)} for t in titles],
                     skipped=[t for t in votes if t not in titles])
    out, seen = [], set()
    for t in titles:
        page = passages_from_page(t, wiki.page_text(t))
        kept = [p for p in page if p.text not in seen]
        for p in kept:
            seen.add(p.text); out.append(p)
        if trace:
            trace.detail("retrieve", "wiki_page", f"{t}: {len(kept)} sentences", title=t, sentences=len(kept),
                         sections=sorted({p.section for p in kept if p.section})[:30])
    if progress:
        progress(f"Read {len(titles)} articles: {len(out)} candidate sentences")
    return out
