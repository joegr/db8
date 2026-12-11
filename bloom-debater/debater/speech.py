"""Debate construction, after Project Debater's pipeline:
select on-side arguments -> remove duplicates -> cluster into themes -> one paragraph per theme
-> introduction with a roadmap -> conclusion.

BLOOM writes each paragraph from numbered evidence. Every draft is checked in code for
stance, grounding, invented numbers, repetition and length. If no draft passes, the
paragraph is assembled from the evidence itself, the way Debater did it.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
import numpy as np
from . import config, llm
from .corpus import sentences
from .mining import Argument, stance, PRO, CON, citable, contradicts
from .retrieval import embed

GROUND_SIM = 0.55
NUM = re.compile(r"\b\d[\d,.]*\b")


@dataclass
class Source:
    n: int
    title: str
    url: str
    text: str


@dataclass
class Paragraph:
    heading: str
    text: str
    method: str                  # bloom | extractive | template
    checks: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)


@dataclass
class Speech:
    kind: str
    side: str
    paragraphs: list[Paragraph]
    sources: list[Source]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)

    @property
    def words(self) -> int:
        return len(re.sub(r"\[\d+\]", "", self.text).split())

    def to_dict(self):
        return {"kind": self.kind, "side": self.side, "text": self.text, "words": self.words,
                "paragraphs": [p.__dict__ for p in self.paragraphs], "sources": [s.__dict__ for s in self.sources]}


class Citations:
    def __init__(self):
        self.sources: list[Source] = []
        self._by_text: dict[str, int] = {}

    def number(self, arg: Argument) -> int:
        if arg.p.text not in self._by_text:
            self._by_text[arg.p.text] = len(self.sources) + 1
            self.sources.append(Source(len(self.sources) + 1, arg.p.title, arg.p.url, arg.p.text))
        return self._by_text[arg.p.text]


def side_label(side: str) -> str:
    return "in favour of" if side == "pro" else "against"


def clean(text: str) -> str:
    """Tidy BLOOM output: drop headings, list markers and copied citation numbers, cut a trailing fragment."""
    text = re.sub(r"\s*\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(here is|here's|sure)\b[^:.]{0,80}:\s*", "", text, flags=re.I)
    text = re.sub(r"\bTitle:.*?(?=\b(Introduction|Body):)", "", text)
    text = re.sub(r"\b(Title|Introduction|Body|Conclusion|Paragraph|Answer|Response)( \d+)?:\s*", "", text, flags=re.I)
    text = re.sub(r"\bfacts supporting [^:.]{0,40}:\s*", "", text, flags=re.I)
    text = re.sub(r"^\(?\d{1,2}[.)]\s+", "", text)
    text = re.sub(r"([:;.!?][\"”']?)\s+\(?\d{1,2}[.)]\s+", r"\1 ", text)                # list numbers: ". 6) The …"
    text = re.sub(r"(?<=[a-z)]) \d(?=[.,] |[.,]$)", "", text)                    # a copied fact number: "(Head Start) 3."
    text = re.sub(r"\s+", " ", text).strip()
    if text.startswith('"') and text.count('"') % 2:
        text = text[1:]
    if text and text[-1] not in ".!?\"'":
        cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        text = text[:cut + 1] if cut > 0 else text
    return text


LEAD = re.compile(r"^\W*((first(ly)?|second(ly)?|third(ly)?|last(ly)?|finally|furthermore|moreover|additionally|in addition|"
                  r"for example|next|also|however)\b,?\s+|\d+\s+(?=because\b))+", re.I)


def drop_lead(s: str) -> str:
    """Drop an opening "Secondly, …" before the sentence is joined to a new lead-in."""
    t = LEAD.sub("", s)
    return t[:1].upper() + t[1:]


def lower_first(s: str) -> str:
    """Lower the first letter to join a sentence to what precedes it, unless it's a name."""
    if not s or s[1:2].isupper() or s.startswith("I "):
        return s
    from .graph import nlp
    t = nlp()(s[:150])[0]
    return s if t.pos_ == "PROPN" or t.ent_type_ in ("PERSON", "ORG", "GPE", "NORP") else s[0].lower() + s[1:]


def distinct3(text: str) -> float:
    w = text.lower().split()
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(set(grams)) / len(grams) if grams else 1.0


CITE_SIM = 0.65          # a sentence this close to a fact carries its citation
EVIDENCE_KINDS = ("wiki", "card")       # what may be quoted and cited; crowd leads never are
META = re.compile(r"\b(from this information|(i|we) can conclude|the debate is (not )?(about|whether)|opponent suggests|(my|this|a) persuasive|i will use|as i argue|your (opponent|argument|claim|case|position)"
                  r"|(facts|information|evidence) (above|below|provided|listed|given)|based on these facts|as an ai)\b", re.I)


def edit(draft: str, facts: list[Argument], motion_text: str, side: str, claim: str | None = None) -> tuple[str, list[dict]]:
    """The editor: cuts the sentences BLOOM should not have written. Returns (text, what was cut and why)."""
    from .graph import nlp
    sents = sentences(draft) or [draft]
    known = " ".join([motion_text, claim or ""] + [f"{f.p.text} {f.p.context} {f.p.title}" for f in facts])
    bag = lambda t: {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower())}
    numbers = lambda t: {n.strip(".,") for n in NUM.findall(t)}
    words, nums = bag(known), numbers(known)
    base_w, base_n = bag(f"{motion_text} {claim or ''}"), numbers(f"{motion_text} {claim or ''}") | {str(i) for i in range(1, 11)}
    sources = [(bag(t) | base_w, numbers(t) | base_n) for t in (f"{f.p.text} {f.p.context} {f.p.title}" for f in facts)]
    norm = re.sub(r"\W+", " ", known.lower())
    st = stance(sents, motion_text)
    reversed_ = np.zeros(len(sents))            # does the sentence say the opposite of the fact it is nearest to?
    if facts:
        sim = embed(sents) @ np.stack([f.vec for f in facts]).T
        reversed_ = contradicts([facts[j].p.text for j in sim.argmax(1)], sents) * (sim.max(1) >= 0.5)
    kept, cut = [], []
    for s, row, doc, rev in zip(sents, st, nlp().pipe(sents), reversed_):
        bad_num = [n.strip(".,") for n in NUM.findall(s) if n.strip(".,") not in nums | {str(i) for i in range(1, 11)}]
        names = [t.text for t in doc if t.pos_ == "PROPN" and t.text[0].isupper()
                 and any(w.rstrip("s") not in words for w in re.findall(r"[a-z]+", t.text.lower()) if len(w) > 1)]
        # The names and numbers in one sentence must come from one source, or BLOOM has blended two.
        its = {w for t in doc if t.pos_ == "PROPN" and t.text[0].isupper() for w in bag(t.text) if len(w) > 1}
        blended = bool(sources) and not any(its <= w and numbers(s) <= n for w, n in sources)
        quotes = re.findall(r"[\"“]([^\"“”]+)[\"”]", s)
        opp = float(row[CON] if side == "pro" else row[PRO])
        why = ("talks about the task" if META.search(s)
               else f"contradicts its source ({rev:.2f})" if rev >= 0.8
               else f"number not in the evidence: {bad_num}" if bad_num
               else f"name not in the evidence: {names}" if names
               else "blends two sources" if blended
               else "broken quotation" if len(re.findall(r"[\"“”]", s)) % 2
               else "quotation not in the evidence" if any(re.sub(r"\W+", " ", q.lower()).strip() not in norm for q in quotes)
               else f"argues the other side ({opp:.2f})" if opp >= 0.9 else None)
        if why:
            cut.append({"sentence": s, "why": why})
        else:
            kept.append(s)
    return " ".join(kept), cut


def check(draft: str, facts: list[Argument], motion_text: str, side: str, topic_for_side: str | None = None) -> dict:
    """Scores a draft paragraph. `topic_for_side` lets rebuttals also test contradiction of a claim."""
    sents = [s for s in sentences(draft) if len(s.split()) >= 4] or [draft]
    fv = np.stack([f.vec for f in facts]) if facts else np.zeros((0, 384))
    sv = embed(sents)
    best = (sv @ fv.T) if len(fv) else np.zeros((len(sents), 1))
    grounded = float((best.max(1) >= GROUND_SIM).mean()) if len(fv) else 0.0
    fact_nums = {n.strip(".,") for f in facts for n in NUM.findall(f.p.context)}
    invented = sorted({n.strip(".,") for n in NUM.findall(draft)} - fact_nums - {str(i) for i in range(1, 11)})
    st = stance([draft], motion_text)[0]
    p_side = float(st[PRO] if side == "pro" else st[CON])
    words = len(draft.split())
    res = {"stance": round(p_side, 3), "grounded": round(grounded, 3), "distinct": round(distinct3(draft), 3),
           "words": words, "invented_numbers": invented}
    if topic_for_side:
        c = stance([draft], topic_for_side)[0]
        res["refutes_claim"] = round(float(c[CON]), 3)
    min_words = 35 if facts else 25
    ok = p_side >= 0.5 and words >= min_words and not invented and res["distinct"] >= 0.85 and (grounded >= 0.5 or not facts)
    if topic_for_side:
        ok = ok and res["refutes_claim"] >= 0.35
    if not facts:
        res["grounded"] = None
        grounded = 0.6           # analytic answers carry no quotes; score them on stance and refutation
    res["ok"] = bool(ok)
    reasons = []
    if p_side < 0.5: reasons.append(f"stance {p_side:.2f} < 0.5 (argues the wrong side or neither)")
    if words < min_words: reasons.append(f"too short ({words} words)")
    if invented: reasons.append(f"numbers not in the evidence: {invented}")
    if res["distinct"] < 0.85: reasons.append(f"repetitive (distinct 3-grams {res['distinct']})")
    if facts and grounded < 0.5: reasons.append(f"not grounded ({grounded:.2f} of sentences match evidence)")
    if topic_for_side and res["refutes_claim"] < 0.35: reasons.append(f"does not contradict the claim ({res['refutes_claim']})")
    res["reasons"] = reasons
    res["score"] = round(0.4 * p_side + 0.4 * grounded + 0.2 * res["distinct"] + 0.2 * res.get("refutes_claim", 0), 3)
    res["_sent_best"] = best.argmax(1).tolist() if len(fv) else []
    res["_sent_sim"] = best.max(1).tolist() if len(fv) else []
    return res


def cite(draft: str, res: dict, facts: list[Argument], cites: Citations) -> str:
    """Append [n] to each sentence that closely matches a fact."""
    sents = [s for s in sentences(draft) if len(s.split()) >= 4] or [draft]
    out, k = [], 0
    for s in sentences(draft):
        if len(s.split()) >= 4 and k < len(res["_sent_best"]):
            j, sim = res["_sent_best"][k], res["_sent_sim"][k]
            k += 1
            if sim >= CITE_SIM and facts[j].p.kind in EVIDENCE_KINDS:
                s = re.sub(r"([.!?\"']*)$", lambda m: f" [{cites.number(facts[j])}]{m.group(1)}", s, count=1)
        out.append(s)
    return " ".join(out) if sents else draft


def facts_block(facts: list[Argument]) -> str:
    return "\n".join(f"{i}. {f.p.context if f.p.kind == 'wiki' else f.p.text}" for i, f in enumerate(facts, 1))


def extractive(thesis: str, facts: list[Argument], cites: Citations, lead_in: str) -> str:
    links = ["For example,", "Moreover,", "In addition,"]
    said = set(re.findall(r"\w+", thesis.lower()))
    def repeats(f):
        w = set(re.findall(r"\w+", f.p.text.lower()))
        return len(w & said) / max(1, len(w)) > 0.7
    quoted = [f for f in facts if f.p.kind in EVIDENCE_KINDS]
    quoted = [f for f in quoted if not repeats(f)] or quoted
    parts = [lead_in, thesis.rstrip(".") + "."]
    parts += [f"{link} {lower_first(f.p.text)} [{cites.number(f)}]" for link, f in zip(links, quoted)]
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------- selection and themes

def select(args: list[Argument], side: str, n_wiki: int = 40, n_leads: int = 20) -> list[Argument]:
    on_side = [a for a in args if a.p_side(side) >= 0.55 and a.p_off < 0.5]
    wiki = sorted([a for a in on_side if a.p.kind in EVIDENCE_KINDS], key=lambda a: -a.score(side))
    good = [a for a in wiki if citable(a)]
    wiki = good if len(good) >= 4 else wiki
    leads = sorted([a for a in on_side if a.p.kind == "lead"], key=lambda a: -a.score(side))
    kept, vecs = [], []
    for a in wiki[:n_wiki * 2] + leads[:n_leads * 2]:          # near-duplicate removal
        if vecs and max(float(a.vec @ v) for v in vecs) > 0.85:
            continue
        kept.append(a); vecs.append(a.vec)
    w = [a for a in kept if a.p.kind in EVIDENCE_KINDS][:n_wiki]
    return w + [a for a in kept if a.p.kind == "lead"][:n_leads]


def themes(pool: list[Argument], side: str, k: int = config.THEMES) -> list[list[Argument]]:
    """Group the strongest evidence into up to k case points, strongest first. Only the best evidence is
    grouped: clustering everything lets odd outliers form points of their own."""
    from sklearn.cluster import AgglomerativeClustering
    ev = sorted([a for a in pool if a.p.kind in EVIDENCE_KINDS], key=lambda a: -a.score(side))[:k * 5]
    n = min(k, len(ev) // 3)
    if n < 2:
        return [ev] if ev else []
    labels = AgglomerativeClustering(n_clusters=n, linkage="ward").fit_predict(np.stack([a.vec for a in ev]))
    groups = [[a for a, l in zip(ev, labels) if l == c] for c in range(n)]
    groups = [g for g in groups if len(g) >= 2] or [ev]
    return sorted(groups, key=lambda g: -sum(a.score(side) for a in g[:3]))


ECHO = re.compile(r"\b(these facts|the facts|main reason|this argument|the argument|summar|title|in one sentence|"
                  r"the motion|debate speech|paragraph)\b", re.I)


def has_verb(text: str) -> bool:
    from .graph import nlp
    return any(t.pos_ in ("VERB", "AUX") and "Fin" in t.morph.get("VerbForm") for t in nlp()(text))


def usable(text: str, min_words: int, max_words: int) -> bool:
    n = len(text.split())
    return bool(text) and min_words <= n <= max_words and not ECHO.search(text)


def reason(claim: str) -> str:
    """"We should X because Y" -> "Y"; any other claim is its own reason."""
    return claim.split(" because ", 1)[1] if " because " in claim else claim


def heading(claim: str, concept: str, n: int = 18) -> str:
    """A case point's heading is its reason, in one clause."""
    r = re.split(r"[;:]|, (?:which|and|but|while|as|including)\b", reason(claim))[0].strip(" .,\"")
    r = re.sub(r"^it\b", concept, r, flags=re.I)
    r = re.sub(r"^they\b", f"{concept} programs", r, flags=re.I)
    w = r.split()[:n]
    while w and w[-1].lower() in {"and", "or", "of", "the", "a", "in", "to", "for", "with", "that", "by"}:
        w.pop()
    return " ".join(w)


def thesis_for(group: list[Argument], motion, side: str, log=None, trace=None) -> tuple[str, str]:
    """(thesis sentence, short label). The best crowd lead if the theme has one, else BLOOM, checked."""
    lead = next((a for a in group if a.p.kind == "lead"), None)
    wiki = [a for a in group if a.p.kind in ("wiki", "card")][:3]
    claim = lead.p.text if lead is not None else ""
    how = "crowd lead" if claim else ""
    if not claim:
        goal = re.sub(r"^we should (not )?", "", motion.text, flags=re.I)
        if re.match(r"we should\b", motion.text, re.I):
            stem = f"We should {'' if (side == 'pro') != motion.negated else 'not '}{goal}"
        else:                                  # "X should be Y": the motion is its own thesis
            stem = motion.text.rstrip(".") if side == "pro" else f"We reject the claim that {lower_first(motion.text.rstrip('.'))}"
        c = clean(_safe(f"Facts:\n{facts_block(wiki)}\n\nComplete this sentence in a way these facts support, "
                        f"in at most 20 words: \"{stem} because", 50))
        c = re.sub(r"^\W*(.{0,160}?\bbecause\b[:,\s]+)?", "", c, flags=re.I).strip()
        c = (sentences(c) or [c])[0].rstrip(".")
        if usable(c, 5, 30) and not c.lower().startswith("of ") and has_verb(c):
            claim, how = f"{stem} because {lower_first(c)}", "bloom"
        else:
            claim, how = (wiki[0].p.text if wiki else motion.text), f"best evidence (BLOOM thesis rejected: {c!r})"
        if trace:
            trace.detail("case", "thesis_raw", f"BLOOM thesis: {c!r} → {how}", raw=c, accepted=how == "bloom")
    label = heading(claim, motion.concept)
    if trace:
        trace.detail("case", "label", f"heading {label!r} (thesis from {how})", thesis=claim, thesis_from=how, label=label)
    return claim, label


def _safe(prompt: str, max_tokens: int) -> str:
    try:
        return llm.generate(prompt, max_tokens=max_tokens, temperature=0.3)
    except llm.LLMError:
        return ""
