"""A debate on one side of one motion. Preparation: retrieve -> mine -> graph -> slots -> drafting.

  d = Debate("We should subsidize preschool", "pro")
  d.prep()                    # ~2 min first time (Wikipedia is paced), seconds when cached
  d.opening()                 # Speech
  d.rebuttal(their_speech)    # Speech: answers their claims from the frontlines
  d.closing()
"""
from __future__ import annotations
import time
from collections import Counter
import numpy as np
from . import config, head
from .corpus import Wikipedia, gather
from .drafts import DraftPool, Slot
from .frontlines import KINDS, LABELS, anticipate, counter_evidence, prompt_for, turn_evidence
from .graph import ArgumentGraph, build, motion_concept
from .mining import Argument, citable, knowledge_base, score_passages
from .motion import Motion, parse
from .retrieval import embed, hybrid
from .scythe import Scythe
from .speech import Citations, extractive, facts_block, select, side_label, themes, thesis_for
from .trace import Trace, arg_row


class Debate:
    def __init__(self, motion: str, side: str, use_wiki: bool = True, scythe: Scythe | None = None,
                 exclude_same_topic: bool = False, use_kb: bool = True, bloom_relations: int = 0, log=print,
                 trace: Trace | None = None):
        assert side in ("pro", "con")
        self.motion: Motion = parse(motion)
        self.side = side
        self.use_wiki, self.use_kb = use_wiki, use_kb
        self.scythe = scythe if scythe and scythe.configured else None
        self.exclude_same_topic = exclude_same_topic
        self.bloom_relations = bloom_relations
        self.log = log
        self.trace = trace or Trace(motion, side, sink=log)
        self.args: list[Argument] = []
        self.graph: ArgumentGraph | None = None
        self.pool = DraftPool(Citations())
        self.pool.trace = self.trace
        self.flow: list[dict] = []
        self.timings: dict[str, float] = {}
        self.excluded_topics: set[str] = set()
        self.evidence_used: Counter = Counter()
        self.best_case: list[Argument] = []

    # ------------------------------------------------------------------ preparation
    def retrieve(self) -> list[Argument]:
        tr, m = self.trace, self.motion
        t = time.time()
        tr.md("## 1. Preparation")
        tr.event("motion", "parse", f"Motion {m.text!r}: action {m.action or '-'!r}, concept {m.concept!r}, "
                 f"contrast {m.contrast or '-'!r}, {len(m.queries)} queries", action=m.action, concept=m.concept,
                 contrast=m.contrast, negated=m.negated, queries=m.queries)
        tr.md(f"**Motion analysis:** action `{m.action or '-'}`, concept `{m.concept}`, contrastive expansion "
              f"`{m.contrast or '-'}`.\n\nQueries: " + "; ".join(f"`{q}`" for q in m.queries))
        passages = []
        if self.use_wiki:
            passages += gather(m.queries, Wikipedia(), progress=self.log, trace=tr)
        if self.scythe:
            passages += self.scythe.passages(m.queries[:4], progress=self.log, trace=tr)
        kinds = {k: sum(p.kind == k for p in passages) for k in ("wiki", "card")}
        tr.event("retrieve", "corpus", f"Corpus: {kinds['wiki']} Wikipedia sentences, {kinds['card']} Scythe cards", **kinds)
        vecs = embed([p.text for p in passages])
        idx, fused = hybrid(m.queries, [p.text for p in passages], vecs, config.CANDIDATES)
        cand, cvecs, rel = [passages[i] for i in idx], vecs[idx], fused
        tr.event("retrieve", "hybrid", f"Hybrid retrieval (BM25 + embeddings, RRF) kept {len(cand)} of {len(passages)}",
                 kept=len(cand), of=len(passages),
                 top=[{"rank": r + 1, "rrf": round(float(f), 4), "title": p.title, "text": p.text} for r, (p, f) in enumerate(zip(cand[:40], fused[:40]))])
        tr.md(f"**Retrieval:** {kinds['wiki']} Wikipedia sentences and {kinds['card']} Scythe cards; hybrid retrieval kept {len(cand)}.")
        if self.use_kb:
            mv = embed([m.text])[0]
            leads, self.excluded_topics = knowledge_base().leads(m.text, mv, exclude_same_topic=self.exclude_same_topic)
            tr.event("retrieve", "leads", f"{len(leads)} crowd-argument leads from topics: "
                     f"{', '.join(sorted({p.title for p, _, _ in leads})[:5])}…", excluded_topics=sorted(self.excluded_topics),
                     leads=[{"text": p.text, "topic": p.title, "similarity": round(s, 3)} for p, s, _ in leads])
            cand += [p for p, _, _ in leads]
            cvecs = np.vstack([cvecs, np.stack([v for _, _, v in leads])]) if leads else cvecs
            rel = np.concatenate([rel, np.array([s for _, s, _ in leads]) * (rel.max() if len(rel) else 1)])
        self.timings["retrieve"] = time.time() - t
        t = time.time()
        tr.event("mine", "start", f"Scoring {len(cand)} candidates for stance, quality and evidence")
        self.args = score_passages(cand, m.text, rel, cvecs, contrast=None if m.negated else m.contrast, concept=m.concept)
        self.timings["mine"] = time.time() - t
        for a in self.args:          # card by card
            tr.detail("mine", "card", f"{a.p.kind:5s} pro {a.p_pro:.2f} con {a.p_con:.2f} off {a.p_off:.2f} "
                      f"q {a.quality:.2f} ev {a.evidence:.1f} | {(a.p.meta.get('tag') or a.p.text)[:80]}", **arg_row(a))
        on = lambda side: sorted([a for a in self.args if a.p_side(side) >= 0.55 and a.p_off < 0.5], key=lambda a: -a.score(side))
        pro, con = on("pro"), on("con")
        off = sum(a.p_off >= 0.5 for a in self.args)
        tr.event("mine", "summary", f"Mined: {len(pro)} pro, {len(con)} con, {off} off-topic, "
                 f"{len(self.args) - len(pro) - len(con) - off} unclear ({self.timings['mine']:.1f}s)",
                 pro=len(pro), con=len(con), off_topic=off)
        tr.md(f"### Argument mining\n\n{len(pro)} on the pro side, {len(con)} on the con side, {off} off-topic.")
        tr.cards_table(pro, "pro", "Strongest pro arguments")
        tr.cards_table(con, "con", "Strongest con arguments")
        return self.args

    def prep(self, start_drafting: bool = True) -> "Debate":
        tr = self.trace
        self.retrieve()
        t = time.time()
        on_topic = [a for a in self.args if a.p_off < 0.5]
        self.graph = build(on_topic, bloom_relations=self.bloom_relations)
        g = self.graph
        rels = {r: sum(e[2] == r for e in g.edges) for r in ("supports", "contradicts", "answers")}
        tr.event("graph", "built", f"Argument graph: {len(g.claims)} claims, {len(g.concepts)} concepts, {len(g.effects)} "
                 f"effect links, {rels['supports']} supports, {rels['contradicts']} contradicts", **g.to_dict(500))
        for e in g.effects:
            tr.detail("graph", "effect", f"{e.cause} {'+' if e.sign > 0 else '−'}→ {e.effect} ({e.method}): "
                      f"{g.claims[e.claim].p.text[:70]}", cause=e.cause, effect=e.effect, sign=e.sign, method=e.method,
                      claim=g.claims[e.claim].p.text)
        top = sorted(g.concepts, key=lambda c: -len(g.concepts[c]))[:20]
        tr.md("### Argument graph\n\n" + f"{len(g.claims)} claims · {len(g.concepts)} concepts · {len(g.effects)} effect links · "
              f"{rels['supports']} supports · {rels['contradicts']} contradicts\n\nMost connected concepts: "
              + ", ".join(f"{c} ({len(g.concepts[c])})" for c in top))
        if g.effects:
            tr.table(["cause", "effect", "sign", "found by", "sentence"],
                     [[e.cause, e.effect, "+" if e.sign > 0 else "−", e.method, g.claims[e.claim].p.text] for e in g.effects[:40]])
        self.timings["graph"] = time.time() - t
        t = time.time()
        self._case_slots()
        self._frontline_slots()
        self.timings["slots"] = time.time() - t
        tr.event("prep", "done", "Preparation done: " + ", ".join(f"{k} {v:.0f}s" for k, v in self.timings.items())
                 + f"; {len(self.pool.slots)} slots", timings=self.timings, slots=len(self.pool.slots))
        if start_drafting:
            self.pool.start()
        return self

    def _concepts(self, args: list[Argument]) -> set[str]:
        idx = {id(c): i for i, c in enumerate(self.graph.claims)}
        return set().union(*[self.graph.concepts_of(idx[id(a)]) for a in args if id(a) in idx]) if args else set()

    def _case_slots(self):
        tr = self.trace
        groups = themes(select(self.args, self.side), self.side)
        tr.md("## 2. Our case")
        for i, g in enumerate(groups):
            thesis, label = thesis_for(g, self.motion, self.side, trace=tr)
            own = [a for a in g if a.p.kind in ("wiki", "card")]
            facts = ([a for a in own if citable(a)] or own)[:config.EVIDENCE_PER_THEME]
            tr.event("case", "theme", f"Case point {i + 1}: {label} ({len(g)} arguments, {len(facts)} pieces of evidence)",
                     index=i, label=label, thesis=thesis, members=[arg_row(a) for a in g])
            tr.md(f"### Point {i + 1}: {label}\n\nThesis: {thesis}")
            tr.cards_table(g, self.side, "Arguments in this theme", n=12)
            if not facts:
                tr.event("case", "skip", f"Case point {i + 1} has no citable evidence; dropped")
                continue
            prompt = (f"You are a champion debater arguing {side_label(self.side)} the motion \"{self.motion.text}\".\n"
                      f"Write one persuasive paragraph of 4 to 6 sentences that makes this point: {thesis}\n"
                      f"Support it with the facts below. Use only these facts and do not add any numbers, names or "
                      f"studies that are not listed.\n\nFacts:\n{facts_block(facts)}")
            v = embed([thesis])[0]
            slot = Slot(id=f"case:{i}", kind="case", label=label, target=thesis, vec=v, prompt=prompt, facts=facts,
                        side=self.side, motion=self.motion.text, base=1.0 - 0.1 * i, concepts=self._concepts(g))
            self.pool.add(slot, extractive(thesis, facts, self.pool.cites, ""))

    def _frontline_slots(self):
        tr = self.trace
        positions = anticipate(self.graph, self.side)
        mc = motion_concept(self.graph, self.motion.concept)
        cases = sorted([s for s in self.pool.slots.values() if s.kind == "case"], key=lambda s: -s.base)
        best_case = self.best_case = [s.facts[0] for s in cases if s.facts]          # the best evidence for each case point
        tr.md("## 3. Frontlines: what the other side may argue, and our prepared answers")
        tr.event("frontlines", "start", f"{len(positions)} likely opposing positions; motion concept in graph: {mc!r}")
        for p in positions:
            p.label = " ".join(p.claim.split()[:10]).rstrip(".,;:")
            facts = counter_evidence(p, self.graph, self.side, used=self.evidence_used)
            turns = turn_evidence(p, self.graph, mc)
            tr.event("frontlines", "position", f"They may argue: {p.label}… (strength {p.strength:.2f}, "
                     f"{len(p.members)} claims, {len(facts)} counter-evidence, {len(turns)} turn evidence)",
                     position=p.id, claim=p.claim, strength=round(p.strength, 3), members=[arg_row(a) for a in p.members],
                     counter_evidence=[a.p.text for a in facts], turn_evidence=[a.p.text for a in turns])
            tr.md(f"### They may argue: {p.claim}\n\nStrength {p.strength:.2f}; built from {len(p.members)} claims.")
            tr.cards_table(p.members, "con" if self.side == "pro" else "pro", "Claims behind this position", n=8)
            if facts:
                tr.md("Counter-evidence:\n\n" + "\n".join(f"- {a.p.text} ({a.p.title})" for a in facts))
            kinds = []
            for kind in KINDS:
                f = {"evidence": facts, "link_turn": turns, "outweighs": best_case}.get(kind, [])
                if not f:
                    continue
                slot = Slot(id=f"front:{p.id}:{kind}", kind="answer", label=f"{LABELS[kind]}: {p.label}", target=p.claim,
                            vec=p.vec, prompt=prompt_for(kind, p, self.motion, self.side, facts_block(f) if f else ""),
                            facts=f, side=self.side, motion=self.motion.text, claim=p.claim, answer_kind=kind,
                            position=p.id, base=0.6 * p.strength / max(positions[0].strength, 1e-6),
                            concepts=self._concepts(p.members))
                text = None
                if kind == "evidence":
                    text = "The evidence says otherwise. " + " ".join(f"{a.p.text} [{self.pool.cites.number(a)}]" for a in f[:2])
                self.pool.add(slot, text)
                kinds.append(kind)
            tr.md("Answer slots: " + ", ".join(LABELS[k] for k in kinds))
            if self.scythe:
                self._scythe_frontlines(p)

    def _scythe_frontlines(self, p):
        """Cards the team already linked as answers to the position's cards are frontlines too."""
        from .scythe import read_text
        for m in p.members:
            if m.p.kind != "card":
                continue
            cid = m.p.meta.get("card_id") or int(m.p.id[4:])
            for b in self.scythe.answers_to(cid):
                card = self.scythe.card(b.get("id") or b.get("card_id"))
                slot = Slot(id=f"scythe:{p.id}:{card['id']}", kind="answer", label=f"{LABELS['scythe']}: {p.label}",
                            target=p.claim, vec=p.vec, prompt="", facts=[], side=self.side, motion=self.motion.text,
                            claim=p.claim, answer_kind="scythe", position=p.id, base=1.0, attempts=99)
                self.pool.add_human(slot, f"{read_text(card)} ({card.get('cite') or card.get('tag')})")
                self.trace.event("frontlines", "scythe", f"Team frontline: card #{card['id']} {card.get('tag')!r} answers card #{cid}",
                                 answers=cid, card_id=card["id"], tag=card.get("tag"), cite=card.get("cite"))

    def case_labels(self) -> list[str]:
        return [s.target for s in sorted(self.pool.ranked("case"), key=lambda s: -s.base)]

    # ------------------------------------------------------------------ speeches
    def opening(self, settle_timeout: float = 150):
        self.pool.settle(("case",), timeout=settle_timeout, progress=None)
        return head.opening(self)

    def rebuttal(self, opponent_text: str):
        return head.rebuttal(self, opponent_text, log=self.log)

    def closing(self):
        return head.closing(self)

    def stop(self):
        self.pool.stop()
