"""Argument mining: score candidate sentences for stance, quality and evidence, and keep
the argument knowledge base of crowd-sourced "leads"."""
from __future__ import annotations
import csv, re, threading
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from . import config
from .corpus import Passage
from .retrieval import embed

CON, PRO, NEU = 0, 1, 2
EVIDENCE = re.compile(r"\b(\d[\d,.]*\s*(%|percent|per cent)|\d{2,}|stud(y|ies)|research(ers)?|survey|report(ed)?|found|"
                      r"according to|analysis|evidence|professor|university|institute|data|trial|estimated?)\b", re.I)


# Evidence states an effect or a comparison. Encyclopedia sentences about a motion's topic often don't:
# definitions, histories and court cases can all *sound* for or against it.
EFFECT = re.compile(r"\b(benefi\w*|harm\w*|hurt\w*|detriment\w*|improv\w+|boost\w*|rais(e|es|ed|ing)|reduc\w+|increas\w+|"
                    r"decreas\w+|lower(s|ed|ing)?|higher|greater|better|worse|gains?|returns?|outcomes?|impacts?|effects?|"
                    r"effective\w*|risks?|costs?|costly|compared (to|with)|control group|(more|less) likely|long-term|"
                    r"prevent\w*|damag\w+|undermin\w+|threat\w*|lead(s|ing)? to|led to|caus(e|es|ed|ing)|burden\w*|"
                    r"afford\w*|expens\w+|concern\w*|critic\w*|would allow)\b", re.I)
# Sentences that lean on the one before them can't be quoted alone.
DANGLING = re.compile(r"^\W*(this|these|those|that|it|its|they|their|he|she|such|many of these|however|but|also|both)\b", re.I)


def citable(a) -> bool:
    """May this be quoted as evidence? A Scythe card always; a Wikipedia sentence if it says something."""
    if a.p.kind == "card":
        return True
    return a.p.kind == "wiki" and a.impact >= 0.4 and bool(EFFECT.search(a.p.text)) and not DANGLING.match(a.p.text)


@dataclass
class Argument:
    p: Passage
    p_pro: float
    p_con: float
    p_off: float
    quality: float
    relevance: float
    evidence: float
    vec: np.ndarray = field(repr=False, default=None)
    impact: float = 1.0           # does it say the motion's subject is good or bad? (Wikipedia sentences only)

    def p_side(self, side: str) -> float:
        return self.p_pro if side == "pro" else self.p_con

    def score(self, side: str) -> float:
        return self.p_side(side) * (1 - self.p_off) * (0.5 + self.quality) * (1 + 0.5 * self.evidence) * (0.5 + self.relevance)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def _stance():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = config.STANCE_MODEL if config.STANCE_MODEL.exists() else "cross-encoder/nli-deberta-v3-base"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval().to(device())


@lru_cache(maxsize=1)
def _quality():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return (AutoTokenizer.from_pretrained(config.QUALITY_MODEL),
            AutoModelForSequenceClassification.from_pretrained(config.QUALITY_MODEL).eval().to(device()))


_GPU = threading.Lock()     # the drafter thread and request threads share the models


def _run(tm, pairs, bs=32, max_length=128):
    import torch
    tok, model = tm
    out = []
    with _GPU, torch.no_grad():
        for i in range(0, len(pairs), bs):
            b = pairs[i:i + bs]
            x = tok([a for a, _ in b], [t for _, t in b], truncation=True, max_length=max_length,
                    padding=True, return_tensors="pt").to(model.device)
            out.append(model(**x).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def stance(texts: list[str], topics: list[str] | str) -> np.ndarray:
    """Rows of [p_con, p_pro, p_off] for each text against its topic (a motion or a claim)."""
    topics = [topics] * len(texts) if isinstance(topics, str) else topics
    z = _run(_stance(), list(zip(texts, topics)), max_length=256)
    if not len(z):
        return z
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@lru_cache(maxsize=1)
def _nli():
    """The stance model's untrained parent: general natural-language inference."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "cross-encoder/nli-deberta-v3-base"
    model = AutoModelForSequenceClassification.from_pretrained(name, use_safetensors=True)
    return AutoTokenizer.from_pretrained(name), model.to(device()).eval()


def contradicts(sources: list[str], sents: list[str]) -> np.ndarray:
    """P(the sentence contradicts its source), for each pair."""
    z = _run(_nli(), list(zip(sources, sents)), max_length=256)
    if not len(z):
        return np.zeros(0)
    e = np.exp(z - z.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, 0]


def quality(texts: list[str], topic: str) -> np.ndarray:
    z = _run(_quality(), [(t, topic) for t in texts])
    return 1 / (1 + np.exp(-z[:, 0])) if len(z) else np.zeros(0)


def evidence_cue(text: str) -> float:
    return min(1.0, len(EVIDENCE.findall(text)) / 2)


def score_passages(passages: list[Passage], motion_text: str, relevance: np.ndarray, vecs: np.ndarray,
                   contrast: str | None = None, concept: str | None = None) -> list[Argument]:
    """`contrast` is the opposite policy ("cut funding for preschool"). If given, a text is on a side only
    as far as two readings agree: for the motion, and against its opposite. Plain facts often fool one."""
    if not passages:
        return []
    # A Scythe card's tag is the debater's own one-line claim: judge its side by the tag, not the evidence.
    texts = [p.meta.get("tag") or p.text if p.kind == "card" else p.text for p in passages]
    st, q = stance(texts, motion_text), quality(texts, motion_text)
    if contrast:
        other = stance(texts, f"We should {contrast}")
        st = st.copy()
        st[:, PRO], st[:, CON] = np.minimum(st[:, PRO], other[:, CON]), np.minimum(st[:, CON], other[:, PRO])
    for i, p in enumerate(passages):
        side = filed_for(p, motion_text)
        if side:                                   # filed under Aff/Neg: the team already said
            on = 1 - st[i][NEU] if not p.meta.get("resolution") else 0.98
            st[i] = [0.03 * on, 0.97 * on, 1 - on] if side == "pro" else [0.97 * on, 0.03 * on, 1 - on]
    rel = relevance / relevance.max() if relevance.max() > 0 else relevance
    impact = np.ones(len(passages))
    if concept:
        # Real evidence says the subject does good or harm. Budgets, dates and definitions come out off-topic here.
        judged = 1 - stance([p.text for p in passages], f"{concept[0].upper() + concept[1:]} is beneficial for people and society")[:, NEU]
        near = vecs @ embed([f"{concept} helps or harms people and society"])[0]
        impact = np.where(near >= 0.35, judged, 0.0)
    return [Argument(p, float(s[PRO]), float(s[CON]), float(s[NEU]), float(qq), float(r), evidence_cue(p.text), v, float(i))
            for p, s, qq, r, v, i in zip(passages, st, q, rel, vecs, impact)]


def filed_for(p: Passage, motion_text: str) -> str | None:
    """The side a card is filed under, unless it was filed for a different resolution."""
    side = p.meta.get("side") if p.kind == "card" else None
    res = p.meta.get("resolution")
    if side and res and res.strip().lower() != motion_text.strip().lower():
        a, b = embed([res, motion_text])
        if float(a @ b) < 0.75:
            return None
    return side


class KnowledgeBase:
    """IBM-ArgQ-Rank-30k crowd arguments, used the way Debater used principled arguments:
    as leads for what each side is likely to say. They are never cited as evidence."""

    def __init__(self):
        rows = []
        for split in ("train", "dev", "test"):
            path = config.DATA / "ibm" / f"argq_{split}.csv"
            if path.exists():
                rows += list(csv.DictReader(open(path, encoding="utf-8")))
        self.rows = [r for r in rows if float(r["WA"]) >= 0.5]
        self.topics = sorted({r["topic"] for r in self.rows})
        cache = config.CACHE / "kb_vectors.npz"
        if cache.exists() and np.load(cache)["n"] == len(self.rows):
            d = np.load(cache)
            self.vecs, self.topic_vecs = d["vecs"], d["topic_vecs"]
        else:
            self.vecs = embed([r["argument"] for r in self.rows])
            self.topic_vecs = embed(self.topics)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, vecs=self.vecs, topic_vecs=self.topic_vecs, n=len(self.rows))
        self.topic_index = {t: i for i, t in enumerate(self.topics)}

    def same_topic(self, motion_vec: np.ndarray, threshold: float = 0.85) -> set[str]:
        sims = self.topic_vecs @ motion_vec
        return {t for t, s in zip(self.topics, sims) if s >= threshold}

    def leads(self, motion_text: str, motion_vec: np.ndarray, k: int = 120, exclude_same_topic: bool = False):
        excluded = self.same_topic(motion_vec) if exclude_same_topic else set()
        sims = self.vecs @ motion_vec
        out = []
        for i in np.argsort(-sims):
            r = self.rows[i]
            if r["topic"] in excluded:
                continue
            text = re.sub(r"\s+", " ", r["argument"]).strip()
            text = text[0].upper() + text[1:] if text else text
            out.append((Passage(f"kb{i}", text, text, r["topic"], "crowd argument", "", kind="lead"), float(sims[i]), self.vecs[i]))
            if len(out) >= k:
                break
        return out, excluded


@lru_cache(maxsize=1)
def knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()
