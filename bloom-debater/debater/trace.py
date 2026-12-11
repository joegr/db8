"""Tracing for one debate. Every run gets a folder under runs/:

  trace.jsonl   every event, in full: queries, every card's scores, every prompt, every raw BLOOM
                output, every check and why it failed, every probe ranking, every speech
  debate.md     the same run as a readable account: preparation step by step, the argument graph,
                the case, the frontlines, then speech by speech and card by card

The live log (terminal or web page) gets the summary lines. With DEBATER_LOG=debug it also gets
the card-by-card and draft-by-draft lines.
"""
from __future__ import annotations
import json, os, re, threading, time
from pathlib import Path
from . import config

DEBUG = os.environ.get("DEBATER_LOG", "info").lower() == "debug"


def slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n]


def r3(x):
    return round(float(x), 3) if x is not None else None


def arg_row(a, side: str | None = None) -> dict:
    """Everything known about one candidate argument (a Wikipedia sentence, a card, or a lead)."""
    p = a.p
    return {"id": p.id, "kind": p.kind, "title": p.title, "tag": p.meta.get("tag"), "card_id": p.meta.get("card_id"),
            "side_from": ("file" if p.meta.get("side") else "tag") if p.kind == "card" else "text",
            "text": p.text, "url": p.url, "p_pro": r3(a.p_pro), "p_con": r3(a.p_con), "p_off": r3(a.p_off),
            "quality": r3(a.quality), "evidence": r3(a.evidence), "impact": r3(a.impact), "relevance": r3(a.relevance),
            "score_pro": r3(a.score("pro")), "score_con": r3(a.score("con"))}


def short(text: str, n: int = 90) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def md_cell(text, n: int = 160) -> str:
    return short(text, n).replace("|", "\\|")


class Trace:
    def __init__(self, motion: str, side: str, sink=print, root: Path | None = None):
        self.dir = (root or config.ROOT / "runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(motion)}-{side}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = open(self.dir / "trace.jsonl", "a", encoding="utf-8")
        self._md = open(self.dir / "debate.md", "a", encoding="utf-8")
        self.sink = sink
        self.detail_sink = None        # if set, gets every card-by-card and draft-by-draft line
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.counts: dict[str, int] = {}
        self.md(f"# {motion}\n\nSide: **{side}** · started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def _write(self, rec: dict):
        with self.lock:
            if self._jsonl.closed:        # a draft finishing after the debate ended
                return
            self._jsonl.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
            self._jsonl.flush()
            key = f"{rec['stage']}.{rec['what']}"
            self.counts[key] = self.counts.get(key, 0) + 1

    def event(self, stage: str, what: str, msg: str | None = None, **data):
        """A summary event: recorded, and shown in the live log."""
        self._write({"t": round(time.time() - self.t0, 2), "stage": stage, "what": what, "msg": msg, **data})
        if msg:
            self.sink(f"[{stage}] {msg}")

    def detail(self, stage: str, what: str, msg: str | None = None, **data):
        """A detail event (a card, a draft, a check): recorded; shown live only with DEBATER_LOG=debug."""
        self._write({"t": round(time.time() - self.t0, 2), "stage": stage, "what": what, "msg": msg, **data})
        if msg and self.detail_sink:
            self.detail_sink(f"[{stage}] {msg}")
        elif msg and DEBUG:
            self.sink(f"  [{stage}] {msg}")

    def md(self, text: str):
        with self.lock:
            if self._md.closed:
                return
            self._md.write(text.rstrip() + "\n\n")
            self._md.flush()

    def table(self, header: list[str], rows: list[list]):
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(md_cell(c) for c in r) + " |" for r in rows]
        self.md("\n".join(lines))

    def cards_table(self, args, side: str, title: str, n: int = 15):
        self.md(f"#### {title}")
        self.table(["#", "kind", "source / tag", "text", "pro", "con", "off", "quality", "evidence", f"score ({side})"],
                   [[i + 1, a.p.kind, a.p.meta.get("tag") or a.p.title, a.p.text, r3(a.p_pro), r3(a.p_con), r3(a.p_off),
                     r3(a.quality), r3(a.evidence), r3(a.score(side))] for i, a in enumerate(args[:n])])

    def close(self):
        self.event("run", "end", f"Trace saved to {self.dir}", seconds=round(time.time() - self.t0, 1), counts=self.counts)
        with self.lock:
            self._jsonl.close()
            self._md.close()


class NullTrace(Trace):
    """For code paths used without a debate (tests, the LangChain retriever)."""

    def __init__(self, *a, **k):
        self.detail_sink = None
        self.sink, self.counts, self.dir, self.lock, self.t0 = (lambda *_: None), {}, None, threading.Lock(), time.time()

    def _write(self, rec): pass
    def md(self, text): pass
    def close(self): pass
