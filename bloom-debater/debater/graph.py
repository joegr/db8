"""The argument graph: what Project Debater's hand-built knowledge base did, built per motion.

Nodes
  claim    a mined argument: a Wikipedia sentence, a Scythe card, or a crowd lead
  concept  a noun phrase or named entity spaCy finds, normalised by lemma
Edges
  mentions     claim -> concept
  effect       concept -> concept, sign +1/-1, with the claim that states it
               ("preschool increases graduation rates": preschool -(+)-> graduation rate)
  supports     claim -> claim (stance model: entailment)
  contradicts  claim -> claim (stance model: contradiction)
  answers      claim -> claim, from Scythe card links a debater made (gold frontlines)

Effect edges give the link/impact structure debaters argue over: a link turn is our side
showing that the motion moves the same impact the other way.
"""
from __future__ import annotations
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from .mining import Argument, stance, PRO, CON

UP = {"increase", "raise", "improve", "boost", "grow", "expand", "enhance", "strengthen", "promote", "create",
      "cause", "lead", "produce", "drive", "double", "triple", "spur", "encourage", "benefit", "help", "fuel"}
DOWN = {"reduce", "decrease", "lower", "cut", "decline", "weaken", "prevent", "limit", "harm", "hurt", "damage",
        "undermine", "discourage", "eliminate", "curb", "lessen", "worsen", "threaten", "destroy", "fall", "drop"}
GENERIC = {"study", "studies", "research", "report", "evidence", "result", "results", "people", "year", "years",
           "percent", "number", "part", "way", "lot", "fact", "time", "some", "many", "most", "other", "others",
           "it", "they", "this", "that", "which", "who", "we", "he", "she", "one", "use", "example", "case"}


@lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def concept_key(span) -> str | None:
    words = [t.lemma_.lower() for t in span if not (t.is_stop or t.is_punct or t.like_num or t.pos_ == "DET")]
    words = [w for w in words if w.isalpha() and len(w) > 2]
    if not words or (len(words) == 1 and words[0] in GENERIC):
        return None
    return " ".join(words[-3:])


@dataclass
class Effect:
    cause: str
    effect: str
    sign: int
    claim: int        # index into graph.claims
    method: str = "rules"     # rules (lexicon over spaCy phrases) | bloom (spaCy-LLM REL task)


@dataclass
class ArgumentGraph:
    claims: list[Argument]
    concepts: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))   # concept -> claim ids
    effects: list[Effect] = field(default_factory=list)
    edges: list[tuple[int, int, str, float]] = field(default_factory=list)            # (src, dst, relation, confidence)

    def neighbours(self, i: int, relation: str) -> list[int]:
        return [d for s, d, r, _ in self.edges if s == i and r == relation] + \
               [s for s, d, r, _ in self.edges if d == i and r == relation and r != "answers"]

    def concepts_of(self, i: int) -> set[str]:
        return {c for c, ids in self.concepts.items() if i in ids}

    def to_dict(self, limit: int = 300) -> dict:
        top = sorted(self.concepts, key=lambda c: -len(self.concepts[c]))[:40]
        return {"claims": len(self.claims), "concepts": [{"name": c, "claims": len(self.concepts[c])} for c in top],
                "effects": [e.__dict__ for e in self.effects[:limit]],
                "edges": [{"src": s, "dst": d, "relation": r, "confidence": round(c, 3)} for s, d, r, c in self.edges[:limit]]}


def extract(claims: list[Argument]) -> ArgumentGraph:
    g = ArgumentGraph(claims)
    texts = [c.p.text for c in claims]
    for i, doc in enumerate(nlp().pipe(texts, batch_size=64)):
        chunks = [(ch.start, ch.end, concept_key(ch)) for ch in doc.noun_chunks]
        chunks += [(e.start, e.end, concept_key(e)) for e in doc.ents if e.label_ in ("ORG", "GPE", "NORP", "LAW", "EVENT")]
        chunks = [c for c in chunks if c[2]]
        for _, _, k in chunks:
            g.concepts[k].add(i)
        for t in doc:
            lemma = t.lemma_.lower()
            if lemma not in UP and lemma not in DOWN or t.pos_ not in ("VERB", "NOUN", "AUX"):
                continue
            sign = 1 if lemma in UP else -1
            left = [c for c in chunks if c[1] <= t.i]
            right = [c for c in chunks if c[0] > t.i]
            if not left:          # the small parser can fold the subject into the verb's phrase
                j = t.i
                while j > 0 and doc[j - 1].pos_ in ("NOUN", "PROPN", "ADJ"):
                    j -= 1
                k = concept_key(doc[j:t.i]) if j < t.i else None
                left = [(j, t.i, k)] if k else []
            if left and right:
                neg = any(w.dep_ == "neg" for w in t.children)
                cause, effect = left[-1][2], right[0][2]
                if cause != effect:
                    g.effects.append(Effect(cause, effect, -sign if neg else sign, i))
    return g


def relate(g: ArgumentGraph, max_pairs: int = 400, threshold: float = 0.55) -> ArgumentGraph:
    """Support/attack edges between related claims, judged by the stance (NLI) model."""
    if len(g.claims) < 2:
        return g
    V = np.stack([c.vec for c in g.claims])
    sims = V @ V.T
    np.fill_diagonal(sims, -1)
    iu = np.argwhere(np.triu(sims > 0.45, 1))
    order = np.argsort(-sims[iu[:, 0], iu[:, 1]])[:max_pairs]
    pairs = [tuple(iu[k]) for k in order]
    if not pairs:
        return g
    a = stance([g.claims[i].p.text for i, _ in pairs], [g.claims[j].p.text for _, j in pairs])
    for (i, j), p in zip(pairs, a):
        if p[CON] >= threshold:
            g.edges.append((int(i), int(j), "contradicts", float(p[CON])))
        elif p[PRO] >= threshold:
            g.edges.append((int(i), int(j), "supports", float(p[PRO])))
    return g


def bloom_effects(g: ArgumentGraph, top_n: int) -> int:
    """Add BLOOM's INCREASES/DECREASES relations (spaCy-LLM) for the top evidence sentences."""
    if top_n <= 0:
        return 0
    from .spacy_rel import relations
    idx = sorted(range(len(g.claims)), key=lambda i: -(g.claims[i].evidence + g.claims[i].quality))[:top_n]
    found = relations([g.claims[i].p.text for i in idx])
    for cause, effect, sign, k in found:
        g.effects.append(Effect(cause, effect, sign, idx[k], "bloom"))
    return len(found)


def build(claims: list[Argument], gold_answers: list[tuple[int, int]] = (), bloom_relations: int = 0) -> ArgumentGraph:
    g = relate(extract(claims))
    bloom_effects(g, bloom_relations)
    for src, dst in gold_answers:
        g.edges.append((src, dst, "answers", 1.0))
    return g


def motion_concept(g: ArgumentGraph, concept_text: str) -> str | None:
    """The graph's concept closest to the motion's concept (exact lemma key, else word overlap)."""
    want = set(re.findall(r"[a-z]+", concept_text.lower()))
    best, score = None, 0.0
    for c in g.concepts:
        words = set(c.split())
        s = len(words & want) / max(1, len(words | want))
        if s > score:
            best, score = c, s
    return best if score >= 0.3 else None
