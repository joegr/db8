"""Motion analysis and query expansion, after Project Debater's topic expansion.

A motion such as "We should subsidize preschool" is split into an action ("subsidize")
and a target concept ("preschool"). Queries then cover the concept itself, its effects,
and a *contrastive* expansion (the opposite policy), whose arguments count with flipped stance.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

PREFIXES = [r"this house (?:believes that|would|should)", r"we should(?: not)?", r"(?:the )?government should",
            r"th[bw]", r"resolved:?", r"it is (?:right|wrong) to"]
OPPOSITES = {"ban": "legalize", "legalize": "ban", "legalise": "ban", "abolish": "keep", "prohibit": "allow",
             "allow": "prohibit", "subsidize": "cut funding for", "subsidise": "cut funding for",
             "increase": "reduce", "reduce": "increase", "adopt": "reject", "introduce": "abolish",
             "limit": "expand", "end": "continue", "fight": "accept", "abandon": "keep", "support": "oppose",
             "protect": "deregulate", "privatize": "nationalize", "nationalize": "privatize", "close": "open",
             "criminalize": "decriminalize", "decriminalize": "criminalize", "cancel": "keep", "lower": "raise",
             "raise": "lower", "further exploit": "restrict", "adopt a": "reject a"}
STOP = set("a an the of to for in on and or by with be is are should all its their our we".split())


@dataclass
class Motion:
    text: str
    action: str
    concept: str
    negated: bool = False
    queries: list[str] = field(default_factory=list)
    contrast: str | None = None      # wording of the opposite policy, if one is known

    def side_text(self, side: str) -> str:
        return ("in favour of" if side == "pro" else "against") + f" the motion '{self.text}'"


def parse(text: str) -> Motion:
    t = re.sub(r"\s+", " ", text.strip().rstrip(".?!"))
    low = t.lower()
    negated = bool(re.match(r"we should not\b|this house would not\b", low))
    body = low
    for p in PREFIXES:
        m = re.match(p + r"\s+", body)
        if m:
            body = body[m.end():]
            break
    action, concept = "", body
    for verb in sorted(OPPOSITES, key=len, reverse=True):
        if body.startswith(verb + " "):
            action, concept = verb, body[len(verb) + 1:]
            break
    else:
        should = re.match(r"(.+?)\s+should(?: not)?\s+(?:be\s+)?(.+)", body)
        m = re.match(r"(\w+)\s+(.*)", body)
        if should:                      # "X should be Y": the concept is X
            concept, m = should.group(1), None
            negated = negated or " should not " in f" {body} "
        if m and m.group(1).endswith(("ize", "ise", "ate", "ish", "ow", "end", "ban")):
            action, concept = m.group(1), m.group(2)
    concept = re.sub(r"^(the|a|an)\s+", "", concept).strip()
    mo = Motion(text=t, action=action, concept=concept, negated=negated)
    mo.contrast = f"{OPPOSITES[action]} {concept}" if action in OPPOSITES else None
    mo.queries = expand(mo)
    return mo


def keywords(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-']+", text.lower()) if w not in STOP and len(w) > 2]


def expand(m: Motion) -> list[str]:
    c = m.concept
    q = [m.text, c, f"{c} effects study", f"{c} criticism controversy", f"{c} policy economic impact"]
    if m.action:
        q.append(f"{m.action} {c}")
    if m.contrast:
        q.append(m.contrast)
    seen, out = set(), []
    for x in q:
        if x.lower() not in seen:
            seen.add(x.lower()); out.append(x)
    return out
