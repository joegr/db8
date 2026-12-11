"""Frontlines: answers prepared before the round to the arguments the other side is likely to make.

The method follows Snider's *Code of the Debater*:
  * Predict the other side's arguments and brief an answer to each, indexed by the argument it answers.
  * Mix evidenced and analytical answers, best first.
  * Use the full range of answers: no link, no impact, non-unique, turns.
  * Never run a link turn and an impact turn together, and never contradict your own case.
  * In the round, deliver each answer in four steps: "They say … / We disagree … / Because 1, 2 … / Therefore …".

The other side's likely positions come from the argument graph: on-topic claims that take the
opposing stance, clustered into positions (as Debater's key-point analysis did). Each position
gets one slot per answer type; the drafts pool then fills and keeps revising those slots.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .graph import ArgumentGraph
from .mining import Argument, citable, stance, PRO, CON
from .motion import Motion

# Answer types, in the order they're tried. "facts" answers need evidence that contradicts the claim.
# Only answers BLOOM can give: all rest on evidence. Tested on the preschool motion, it failed every time at purely
# analytic ones (no link, non-unique, no impact), repeating the claim it was meant to answer. prompt_for keeps
# those for a stronger model.
KINDS = ["evidence", "link_turn", "outweighs"]
LABELS = {"evidence": "Their evidence is wrong", "no_link": "No link", "non_unique": "Non-unique",
          "no_impact": "No impact", "link_turn": "Turn", "outweighs": "Our case outweighs", "scythe": "From the team's frontlines"}


@dataclass
class Position:
    """One argument the other side is likely to make."""
    id: int
    claim: str                    # its best statement
    members: list[Argument]
    strength: float
    vec: np.ndarray = field(repr=False, default=None)
    label: str = ""


def opposing_side(side: str) -> str:
    return "con" if side == "pro" else "pro"


def anticipate(g: ArgumentGraph, side: str, k: int = 6) -> list[Position]:
    """The other side's strongest positions: clustered opposing claims, ranked by summed score."""
    from sklearn.cluster import AgglomerativeClustering
    opp = opposing_side(side)
    # Positions are claims, as Debater's were: Scythe cards (sided by file or tag) and crowd leads.
    # An encyclopedia sentence is a fact, so it qualifies only when it is strongly and plainly on their side.
    def claim_like(a: Argument) -> bool:
        if a.p.kind in ("card", "lead"):
            return a.p_side(opp) >= 0.6 and a.p_off < 0.5
        return citable(a) and a.p_side(opp) >= 0.85 and a.p_off < 0.3 and a.quality >= 0.55 and a.relevance >= 0.3
    cands = sorted([a for a in g.claims if claim_like(a)], key=lambda a: -a.score(opp))[:60]
    if len(cands) < 2:
        return [Position(0, a.p.text, [a], a.score(opp), a.vec) for a in cands]
    def cluster(args):
        n = min(max(k, len(args) // 4), len(args) - 1)
        return AgglomerativeClustering(n_clusters=n, metric="cosine", linkage="average").fit_predict(
            np.stack([a.vec for a in args]))
    labels = cluster(cands)
    # A lone encyclopedia sentence that nothing else agrees with is usually a stray fact, not a position.
    sizes = {c: int((labels == c).sum()) for c in set(labels)}
    firm = [a for a, l in zip(cands, labels) if sizes[l] > 1 or a.p.kind in ("lead", "card")]
    if len(firm) >= 2 and len(firm) < len(cands):
        cands, labels = firm, cluster(firm)
    out = []
    for c in set(labels):
        members = [a for a, l in zip(cands, labels) if l == c]
        # A crowd lead or a card states a position more cleanly than an encyclopedia sentence.
        head = max(members, key=lambda a: a.score(opp) * (1.3 if a.p.kind in ("lead", "card") else 1.0))
        vec = np.mean([a.vec for a in members], axis=0)
        out.append(Position(0, head.p.text, members, sum(a.score(opp) for a in members[:4]), vec / np.linalg.norm(vec)))
    out.sort(key=lambda p: -p.strength)
    for i, p in enumerate(out[:k]):
        p.id = i
    return out[:k]


def counter_evidence(position: Position, g: ArgumentGraph, side: str, n: int = 3, used=None) -> list[Argument]:
    """Our strongest evidence that contradicts the position. `used` counts earlier uses, so that answers
    to different positions don't all quote the same study."""
    ours = [a for a in g.claims if a.p_side(side) >= 0.5 and citable(a)]
    if not ours:
        return []
    rel = np.array([float(a.vec @ position.vec) for a in ours])
    near = [ours[i] for i in np.argsort(-rel)[:25] if rel[i] > 0.3]
    if not near:
        return []
    p = stance([a.p.text for a in near], position.claim)
    worth = lambda a, con: con * a.score(side) * 0.6 ** (used[a.p.id] if used else 0)
    scored = sorted([(a, float(c)) for a, c in zip(near, p[:, CON]) if c >= 0.5], key=lambda t: -worth(*t))
    best = [a for a, _ in scored][:n]
    if used is not None:
        used.update(a.p.id for a in best)
    return best


def turn_evidence(position: Position, g: ArgumentGraph, motion_concept: str | None) -> list[Argument]:
    """Evidence for a link turn: an effect edge from the motion's concept to a concept the position
    is about, stated by a claim on our side."""
    if not motion_concept:
        return []
    concepts = set().union(*[g.concepts_of(g.claims.index(m)) for m in position.members if m in g.claims]) if position.members else set()
    return [g.claims[e.claim] for e in g.effects if e.cause == motion_concept and e.effect in concepts][:2]


def prompt_for(kind: str, position: Position, motion: Motion, side: str, facts_text: str = "") -> str:
    harm = "cause this harm" if side == "pro" else "deliver this benefit"
    base = (f"You are a champion debater arguing {'in favour of' if side == 'pro' else 'against'} the motion "
            f"\"{motion.text}\". Your opponent argued: \"{position.claim}\"\n")
    asks = {
        "evidence": f"Using only the facts below, explain in 3 sentences why your opponent is wrong. Do not repeat what "
                    f"your opponent said, and do not add numbers that are not in the facts.\n\nFacts:\n{facts_text}",
        "no_link": f"In 2 or 3 sentences, explain why the motion would not actually {harm}. Do not use numbers.",
        "non_unique": f"In 2 or 3 sentences, explain why what they describe happens anyway, whatever we decide about the "
                      f"motion, so it is not a reason to vote for their side. Do not use numbers.",
        "no_impact": "In 2 or 3 sentences, explain why, even if they are right, the effect is small or manageable. "
                     "Do not use numbers.",
        "link_turn": (f"In 2 or 3 sentences, explain why our side actually makes this problem better, not worse."
                      + (f" Use only these facts:\n{facts_text}" if facts_text else " Do not use numbers.")),
        "outweighs": "In 2 or 3 sentences, explain why our side's benefits outweigh this concern: compare how large, "
                     "how likely and how soon each effect is. Do not use numbers.",
    }
    if kind == "outweighs" and facts_text:
        goal = f"{'in favour of' if side == 'pro' else 'against'} the motion \"{motion.text}\""
        return (f"These are the main reasons {goal}:\n{facts_text}\n\nA critic says: {position.claim}\n\nIn 3 sentences, explain "
                f"why these reasons are more important than the critic's worry. Use only numbers that are listed above.")
    return base + asks[kind]
