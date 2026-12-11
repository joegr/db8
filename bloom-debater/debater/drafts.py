"""The drafts pool, after Dennett's Multiple Drafts model.

Dennett: many drafts of content are written in parallel and keep getting edited. No central place
waits for a "final" version. What gets said is whichever draft has enough influence ("fame") when
something probes for it.

Here:
  * A slot is something worth saying: one theme of our case, or one answer to one opposing position.
  * Every slot gets an instant extractive draft, so a probe always finds something.
  * A background drafter keeps writing new BLOOM versions. It works on the slot where an
    improvement is worth most: salience × (room to improve), discounted by attempts so far.
    It never stops on its own; a slot is never "final".
  * A probe (the opponent's speech so far, or a claim to answer) recomputes salience: how closely
    each slot's target matches what was just said.
  * The speaking head takes the winners. What it says becomes famous: those slots are spent,
    later drafts that build on the same concepts gain salience, and drafts that would contradict
    what was said are held back.
"""
from __future__ import annotations
import itertools, threading, time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from . import llm
from .mining import Argument
from .retrieval import embed
from .speech import check, Citations

_ids = itertools.count(1)


@dataclass
class Draft:
    id: int
    slot: str
    version: int
    text: str
    method: str            # extractive | bloom | scythe
    checks: dict
    score: float
    created: float = field(default_factory=time.time)

    def public(self):
        return {k: v for k, v in self.__dict__.items()} | {"checks": {k: v for k, v in self.checks.items() if not k.startswith("_")}}


@dataclass
class Slot:
    id: str
    kind: str                     # case | answer
    label: str
    target: str                   # the thesis it argues, or the opposing claim it answers
    vec: np.ndarray = field(repr=False)
    prompt: str
    facts: list[Argument]
    side: str
    motion: str
    claim: str | None = None      # answers must refute this
    answer_kind: str | None = None
    position: int | None = None
    base: float = 1.0             # prior importance
    salience: float = 1.0
    match: float = 0.0            # closeness to the last probe
    attempts: int = 0
    spoken: bool = False
    held: str = ""                # why it may not be spoken now (e.g. contradicts what we said)
    drafts: list[Draft] = field(default_factory=list)
    concepts: set = field(default_factory=set)

    @property
    def best(self) -> Draft | None:
        ok = [d for d in self.drafts if d.checks.get("ok")]
        pool = ok or [d for d in self.drafts if d.method == "extractive"]      # a failed draft is never spoken
        return max(pool, key=lambda d: d.score + (0.1 if d.method == "bloom" else 0) + (0.3 if d.method == "scythe" else 0)) if pool else None

    def public(self):
        b = self.best
        return {"id": self.id, "kind": self.kind, "label": self.label, "target": self.target, "answer_kind": self.answer_kind,
                "position": self.position, "salience": round(self.salience, 3), "attempts": self.attempts,
                "spoken": self.spoken, "held": self.held, "versions": len(self.drafts),
                "best": b.public() if b else None}


class DraftPool:
    def __init__(self, cites: Citations | None = None, temperature: float = 0.7):
        self.slots: dict[str, Slot] = {}
        self.cites = cites or Citations()
        self.lock = threading.RLock()
        self.listeners: list[Callable[[dict], None]] = []
        self.fame: Counter = Counter()          # concepts in what has been said
        self.said: list[str] = []
        self.temperature = temperature
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.busy_with: str | None = None
        self.focus: tuple[tuple, int] | None = None      # (kinds, attempts): a speech is waiting on these slots
        self._drafter = None
        from .trace import NullTrace
        self.trace = NullTrace()

    # ------------------------------------------------------------------ events
    def emit(self, event: str, **data):
        for f in list(self.listeners):
            try:
                f({"event": event, **data})
            except Exception:
                pass

    # ------------------------------------------------------------------ slots
    def add(self, slot: Slot, extractive_text: str | None = None) -> Slot:
        self.trace.detail("slots", "add", f"slot {slot.id}: {slot.label[:80]} ({len(slot.facts)} facts"
                          f"{', extractive draft ready' if extractive_text else ', waits for BLOOM'})",
                          slot=slot.id, kind=slot.kind, label=slot.label, target=slot.target, answer_kind=slot.answer_kind,
                          base=round(slot.base, 3), facts=[f.p.text for f in slot.facts], prompt=slot.prompt,
                          extractive=extractive_text, concepts=sorted(slot.concepts)[:20])
        with self.lock:
            self.slots[slot.id] = slot
            if extractive_text:
                res = check(extractive_text, slot.facts, slot.motion, slot.side, topic_for_side=slot.claim)
                res["ok"] = True                       # the quotes themselves: always speakable…
                res["score"] = min(res["score"], 0.75)  # …but a BLOOM paragraph that passed the checks reads better
                self._add_draft(slot, extractive_text, "extractive", res)
        self.emit("slot", slot=slot.public())
        return slot

    def _add_draft(self, slot: Slot, text: str, method: str, res: dict) -> Draft:
        d = Draft(next(_ids), slot.id, len(slot.drafts) + 1, text, method, res, res.get("score", 0.0))
        slot.drafts.append(d)
        return d

    def add_human(self, slot: Slot, text: str):
        """A frontline the team wrote in Scythe: always preferred."""
        with self.lock:
            self._add_draft(slot, text, "scythe", {"ok": True, "score": 1.0, "source": "scythe"})
        self.emit("slot", slot=slot.public())

    def ranked(self, kind: str | None = None) -> list[Slot]:
        with self.lock:
            s = [x for x in self.slots.values() if kind is None or x.kind == kind]
            return sorted(s, key=lambda x: -x.salience)

    def snapshot(self) -> list[dict]:
        with self.lock:
            return [s.public() for s in sorted(self.slots.values(), key=lambda x: (-x.salience, x.id))]

    # ------------------------------------------------------------------ probing and fame
    def probe(self, text: str, weight: float = 0.75) -> list[Slot]:
        """Salience of every slot given what was just said (an opponent speech, or a claim)."""
        sents = [s for s in text.replace("\n", " ").split(". ") if len(s.split()) >= 4] or [text]
        if not text.strip():
            return self.ranked()
        sv = embed(sents)
        with self.lock:
            for s in self.slots.values():
                rel = float(np.max(sv @ s.vec)) if s.kind == "answer" else 0.0
                s.match = max(0.0, rel)
                famous = sum(self.fame[c] for c in s.concepts) / (1 + sum(self.fame.values())) if s.concepts else 0.0
                s.salience = (0.0 if s.spoken else 1.0) * ((1 - weight) * s.base + weight * max(0.0, rel) + 0.3 * famous)
        ranked = self.ranked()
        self.trace.detail("probe", "ranking", f"probe {text[:70]!r} → " + ", ".join(f"{s.id}={s.salience:.2f}" for s in ranked[:5]),
                          text=text, ranking=[{"slot": s.id, "salience": round(s.salience, 3), "label": s.label,
                                               "best": s.best.method if s.best else None} for s in ranked[:12]])
        self.emit("probe", text=text[:200], ranking=[s.id for s in ranked[:10]])
        return ranked

    def mark_spoken(self, slot: Slot, text: str):
        with self.lock:
            slot.spoken = True
            slot.salience = 0.0
            self.said.append(text)
            for c in slot.concepts:
                self.fame[c] += 1
        self.trace.detail("fame", "spoken", f"{slot.id} spoken; its concepts gain weight: {sorted(slot.concepts)[:8]}",
                          slot=slot.id, concepts=sorted(slot.concepts), fame=dict(self.fame.most_common(15)))
        self.emit("spoken", slot=slot.id)

    # ------------------------------------------------------------------ the background drafter
    def priority(self, s: Slot) -> float:
        best = s.best
        room = 1.2 - (best.score if best and best.method != "extractive" else 0.3)
        return 0.0 if s.spoken or s.attempts >= 4 else (0.2 + s.salience) * (0.7 if s.answer_kind == "outweighs" else 1.0) * room / (1 + 0.6 * s.attempts)

    def draft_once(self, slot: Slot) -> Draft | None:
        """One new BLOOM version of a slot, through the LangChain drafter chain (lc.drafter_chain)."""
        if self._drafter is None:
            from .lc import drafter_chain
            self._drafter = drafter_chain(self)
        try:
            return self._drafter.invoke(slot)
        except llm.LLMError as e:
            self.busy_with = None
            self.emit("error", message=str(e))
            return None

    def step(self) -> bool:
        with self.lock:
            waiting = [s for s in self.slots.values() if self.focus and s.kind in self.focus[0]
                       and s.attempts < self.focus[1] and not s.spoken]
            cands = [(self.priority(s), s) for s in waiting or self.slots.values()]
        cands = [c for c in cands if c[0] > 0.05]
        if not cands:
            return False
        self.draft_once(max(cands, key=lambda c: c[0])[1])
        return True

    def run(self):
        while not self._stop.is_set():
            if not self.step():
                self._stop.wait(0.5)

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self.run, daemon=True, name="drafter")
            self._thread.start()

    def stop(self):
        self._stop.set()

    def settle(self, kinds=("case",), timeout: float = 240, attempts: int = 1, progress=None):
        """Draft until every slot of these kinds has had `attempts` tries (or the time runs out)."""
        self.focus = (tuple(kinds), attempts)         # the drafter drops everything else
        try:
            t0 = time.time()
            while time.time() - t0 < timeout:
                with self.lock:
                    todo = [s for s in self.slots.values() if s.kind in kinds and s.attempts < attempts and not s.spoken]
                if not todo:
                    return True
                if self._thread is None or not self._thread.is_alive():
                    self.draft_once(max(todo, key=self.priority))
                else:
                    time.sleep(0.5)
                if progress:
                    progress(f"Drafting: {len(todo)} slots still waiting for a first BLOOM draft")
            return False
        finally:
            self.focus = None
