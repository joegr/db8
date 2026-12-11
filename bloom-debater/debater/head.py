"""The speaking head: when it is our turn, probe the drafts pool and say what wins.

It never writes from scratch if a draft is ready. In a rebuttal it finds the opponent's claims,
probes with each one, and delivers the best frontline answers in four steps:
"They say … We disagree … First … Second … Therefore …".
A claim no frontline covers is answered live: a new slot, drafted on the spot, that also joins the
pool so later speeches can use and improve it.
"""
from __future__ import annotations
import re, time
import numpy as np
from . import llm
from .corpus import sentences
from .drafts import DraftPool, Slot
from .frontlines import LABELS, Position, counter_evidence, prompt_for
from .mining import stance, quality, PRO, CON
from .retrieval import embed
from .speech import Paragraph, Speech, check, clean, edit, drop_lead, facts_block, lower_first, reason

MAX_CLAIMS = 3          # opposing arguments answered in one rebuttal
ORD = ["First", "Second", "Third"]
MATCH = 0.50            # how close a frontline's target must be to the claim to count as covering it


BOILERPLATE = re.compile(r"\b(i (support|oppose|urge|ask)|i will make|thank you|let me answer|for these reasons)\b", re.I)


def gist(claim: str, n: int = 30) -> str:
    """What the opponent claimed, as it reads after "They say that"."""
    return lower_first(short(drop_lead(reason(claim)), n))


def short(text: str, n: int = 18) -> str:
    w = re.sub(r"\s+", " ", text).strip().rstrip(".").split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def opponent_claims(text: str, motion: str, side: str, k: int = 8, trace=None) -> list[str]:
    text = re.sub(r"\s*\[\d+\]", "", text)
    sents = [drop_lead(s)
             for s in sentences(text) if len(s.split()) >= 6 and not BOILERPLATE.search(s)]
    if not sents:
        return []
    st, q = stance(sents, motion), quality(sents, motion)
    opp = st[:, CON] if side == "pro" else st[:, PRO]
    if trace:
        for s, o, qq, row in zip(sents, opp, q, st):
            trace.detail("rebuttal", "opp_sentence", f"their sentence: opp {o:.2f} q {qq:.2f} off {row[2]:.2f} | {s[:80]}",
                         sentence=s, p_their_side=round(float(o), 3), quality=round(float(qq), 3), p_off=round(float(row[2]), 3))
    order = np.argsort(-(opp * (0.4 + q)))
    vecs, out = [], []
    for i in order:
        if opp[i] < 0.5 and out:
            break
        v = embed([sents[i]])[0]
        if any(float(v @ u) > 0.75 for u in vecs):
            continue
        vecs.append(v); out.append(sents[i])
        if len(out) == k:
            break
    return out


def consistent(pool: DraftPool, text: str) -> bool:
    """Snider: never contradict your own case. Hold back a draft that contradicts what we said."""
    if not pool.said:
        return True
    p = stance([text] * len(pool.said), pool.said)
    return float(p[:, CON].max()) < 0.6


def answers_for(pool: DraftPool, claim: str, n: int = 2) -> tuple[list[tuple[Slot, str]], float, int | None]:
    """(answers, how closely the best frontline matches, its position). No answers if the match is poor,
    or if that position has been answered already."""
    ranked = sorted([s for s in pool.probe(claim) if s.kind == "answer"], key=lambda s: -s.match)
    ready = lambda s: s.best is not None and not s.spoken
    pool.trace.detail("rebuttal", "candidates", "frontlines: " + ", ".join(
                          f"{s.id} match {s.match:.2f} ({'spoken' if s.spoken else s.best.method if s.best else 'no draft'})" for s in ranked[:6]),
                      claim=claim, candidates=[{"slot": s.id, "match": round(s.match, 3), "kind": s.answer_kind, "spoken": s.spoken,
                                                "text": s.best.text if s.best else None} for s in ranked[:10]])
    if not ranked or ranked[0].match < MATCH:
        return [], ranked[0].match if ranked else 0.0, None
    top = ranked[0]
    same = [s for s in ranked if s.position == top.position and ready(s)]
    if any(s.spoken for s in ranked if s.position == top.position):
        return [], top.match, top.position          # answered already
    order = {"scythe": 0, "evidence": 1, "link_turn": 2, "outweighs": 3}         # best evidence first (Snider)
    same.sort(key=lambda s: (order.get(s.answer_kind, 4), -s.best.score))
    picked, kinds = [], set()
    for s in same:
        if s.answer_kind in kinds or {s.answer_kind, *kinds} >= {"link_turn", "impact_turn"}:
            continue
        if not consistent(pool, s.best.text):
            s.held = "contradicts what we already said"
            pool.trace.detail("rebuttal", "held", f"held back {s.id}: contradicts what we already said", slot=s.id, text=s.best.text)
            continue
        picked.append((s, s.best.text)); kinds.add(s.answer_kind)
        if len(picked) == n:
            break
    return picked, top.match, (top.position if picked else None)


def live_answer(debate, claim: str) -> tuple[Slot, str] | None:
    """No frontline covers this claim: write one now, and keep it in the pool."""
    v = embed([claim])[0]
    pos = Position(1000 + len(debate.pool.slots), claim, [], 1.0, v, short(claim, 8))
    facts = counter_evidence(pos, debate.graph, debate.side, used=debate.evidence_used)
    kind = "evidence" if facts else "outweighs"
    facts = facts or debate.best_case
    slot = Slot(id=f"live:{pos.id}:{kind}", kind="answer", label=f"{LABELS[kind]}: {pos.label}", target=claim, vec=v,
                prompt=prompt_for(kind, pos, debate.motion, debate.side, facts_block(facts)), facts=facts,
                side=debate.side, motion=debate.motion.text, claim=claim, answer_kind=kind, position=pos.id)
    debate.pool.add(slot)
    d = debate.pool.draft_once(slot)
    if d and d.checks.get("ok"):
        return slot, d.text
    if kind == "evidence":          # quote it instead
        text = "The evidence says otherwise: " + " ".join(f"{f.p.text} [{debate.pool.cites.number(f)}]" for f in facts[:2])
        pool_d = debate.pool._add_draft(slot, text, "extractive", {"ok": True, "score": 0.5})
        return slot, pool_d.text
    return None


def cited_sources(pool: DraftPool, paras: list[Paragraph]):
    used = {int(n) for p in paras for n in re.findall(r"\[(\d+)\]", p.text)}
    return [x for x in pool.cites.sources if x.n in used]


def rebuttal(debate, opponent_text: str, log=print) -> Speech:
    pool, tr = debate.pool, debate.trace
    paras, flow = [], []
    t0 = time.time()
    tr.md(f"## Speech: rebuttal ({debate.side})\n\nOpponent's speech ({len(opponent_text.split())} words):\n\n> " + short(opponent_text, 1500))
    claims = opponent_claims(opponent_text, debate.motion.text, debate.side, trace=tr)
    tr.event("rebuttal", "claims", f"Opponent's main claims: {[short(c, 12) for c in claims]}", claims=claims)
    labels = [x.label for x in sorted(pool.ranked("case"), key=lambda x: -x.base)]
    lived = False
    for claim in claims:
        if len(paras) == MAX_CLAIMS:
            break
        picked, match, position = answers_for(pool, claim)
        how = f"frontline (match {match:.2f})"
        if not picked and position is not None:
            tr.detail("rebuttal", "skip", f"already answered: {short(claim, 12)!r} (position {position})", claim=claim, position=position)
            continue
        if not picked and not lived:
            lived = True                 # one answer written on the spot per speech: each takes BLOOM a while
            live = live_answer(debate, claim)
            picked, how = ([live] if live else []), "drafted live"
        if not picked:
            continue
        tr.event("rebuttal", "answer", f"They say {short(claim, 10)!r} → {how}: "
                 + ", ".join(f"{s.id} ({s.best.method} v{s.best.version}/{len(s.drafts)})" for s, _ in picked),
                 claim=claim, how=how, answers=[{"slot": s.id, "kind": s.answer_kind, "method": s.best.method,
                                                 "version": s.best.version, "versions": len(s.drafts), "text": t,
                                                 "checks": {k: v for k, v in s.best.checks.items() if not k.startswith("_")},
                                                 "facts": [f.p.text for f in s.facts]} for s, t in picked])
        if len(picked) == 1:
            reasons = drop_lead(picked[0][1])
        else:
            reasons = " ".join(f"{ORD[j]}, {lower_first(drop_lead(t))}" for j, (_, t) in enumerate(picked))
        stands = f" So our point stands: {labels[len(paras) % len(labels)]}." if labels else ""
        text = f"They say that {gist(claim)}. We disagree. {reasons}{stands}".replace("….", "….")
        paras.append(Paragraph(f"They say: {short(claim, 8)}", text, "+".join(sorted({s.best.method for s, _ in picked})),
                               {"answers": [s.id for s, _ in picked], "how": how}))
        for s, t in picked:
            pool.mark_spoken(s, t)
        flow.append({"claim": claim, "answers": [{"slot": s.id, "kind": s.answer_kind, "text": t} for s, t in picked]})
    intro = Paragraph("Introduction", "Let me answer what my opponent said, point by point.", "template")
    out = Speech("rebuttal", debate.side, [intro] + paras, cited_sources(pool, paras))
    record_speech(debate, out, time.time() - t0)
    debate.flow.append({"speech": "rebuttal", "side": debate.side, "answered": flow, "opponent_claims": claims})
    return out


def opening(debate, log=print) -> Speech:
    pool, side, m, tr = debate.pool, debate.side, debate.motion, debate.trace
    t0 = time.time()
    slots = sorted(pool.ranked("case"), key=lambda s: -s.base)
    word = "support" if side == "pro" else "oppose"
    labels = [f"that {lower_first(s.label)}" for s in slots]
    roadmap = "; ".join(labels[:-1]) + (f"; and {labels[-1]}" if len(labels) > 1 else (labels[0] if labels else ""))
    count = {1: "one point", 2: "two points", 3: "three points"}.get(len(slots), f"{len(slots)} points")
    hook = ""
    try:
        hook = clean(llm.generate(f"Write two sentences that open a debate speech {'in favour of' if side == 'pro' else 'against'} "
                                  f"the motion \"{m.text}\". Say why the issue matters. Do not use numbers.", 90, 0.5))
        hook, _ = edit(hook, [], m.text, side)
        r = check(hook or "-", [], m.text, side)
        tr.detail("opening", "hook", f"BLOOM hook {'kept' if r['stance'] >= 0.5 and not r['invented_numbers'] else 'rejected'}: {hook[:90]!r}",
                  text=hook, checks={k: v for k, v in r.items() if not k.startswith("_")})
        hook = hook if r["stance"] >= 0.5 and not r["invented_numbers"] else ""
    except llm.LLMError:
        pass
    paras = [Paragraph("Introduction", f"Thank you. I {word} the motion that {lower_first(m.text)}. {hook} "
                                       f"I will make {count}: {roadmap}.".replace("  ", " "), "template+bloom")]
    for i, s in enumerate(slots):
        b = s.best
        if b is None:
            continue
        paras.append(Paragraph(s.label, f"{ORD[i] if i < 3 else 'Next'}, " + (lower_first(b.text) if b.method == "extractive" else f"{lower_first(s.label)}. {b.text}"), b.method,
                               {k: v for k, v in b.checks.items() if not k.startswith('_')}, [f.p.text for f in s.facts]))
        pool.mark_spoken(s, b.text)
        tr.event("opening", "point", f"Point {i + 1} {s.label!r}: {b.method} draft v{b.version} of {len(s.drafts)} "
                 f"(score {b.score:.2f}; other drafts: " + ", ".join(f"v{d.version} {d.method} {'ok' if d.checks.get('ok') else 'fail'}"
                                                                    for d in s.drafts if d is not b) + ")",
                 slot=s.id, label=s.label, chosen=b.public(), drafts=[d.public() for d in s.drafts])
    paras.append(Paragraph("Conclusion", f"For these reasons, I urge you to {word} the motion.", "template"))
    debate.flow.append({"speech": "opening", "side": side, "points": [s.label for s in slots]})
    out = Speech("opening", side, paras, cited_sources(pool, paras))
    record_speech(debate, out, time.time() - t0)
    return out


def closing(debate, log=print) -> Speech:
    side, m, case = debate.side, debate.motion, debate.case_labels()
    answered = [gist(a["claim"], 22) for f in debate.flow if f["speech"] == "rebuttal" for a in f["answered"]]
    word = "support" if side == "pro" else "oppose"
    points = "\n".join(f"- {c}" for c in case)
    text = ""
    try:
        text = clean(llm.generate(f"You are closing a debate {'in favour of' if side == 'pro' else 'against'} the motion "
                                  f"\"{m.text}\". In 3 or 4 sentences, remind the judges of these points and explain why "
                                  f"they matter. Do not mention the other side. Do not use numbers.\n{points}", 180, 0.5))
        # What the other side said is added below, from the flow: BLOOM would make it up.
        text = " ".join(x for x in sentences(text) if not re.search(r"\b(other side|opponents?|critics?)\b", x, re.I))
        text, _ = edit(text, [], m.text, side)
        r = check(text or "-", [], m.text, side)
        text = text if r["ok"] else ""
    except llm.LLMError:
        pass
    if not text:
        text = f"We showed that {'; that '.join(lower_first(reason(c)).rstrip('.') for c in case)}."
    ans = f" And we answered their claim that {' and their claim that '.join(answered[:2])}." if answered else ""
    paras = [Paragraph("Summary", f"To conclude. {text}{ans}", "bloom" if text else "template"),
             Paragraph("Conclusion", f"I ask you to {word} the motion.", "template")]
    out = Speech("closing", side, paras, cited_sources(debate.pool, paras))
    record_speech(debate, out, 0.0)
    return out


def record_speech(debate, sp: Speech, seconds: float):
    """Speech by speech, paragraph by paragraph, card by card."""
    tr = debate.trace
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", sp.text)})
    tr.event("speech", sp.kind, f"{sp.kind.title()} ({sp.side}): {sp.words} words, {len(sp.paragraphs)} paragraphs, "
             f"{len(cited)} sources cited, {seconds:.1f}s", kind=sp.kind, side=sp.side, words=sp.words, seconds=round(seconds, 2),
             paragraphs=[{"heading": p.heading, "method": p.method, "text": p.text, "checks": p.checks} for p in sp.paragraphs],
             cited=cited)
    tr.md(f"## Speech: {sp.kind} ({sp.side}) · {sp.words} words · {seconds:.0f}s")
    for p in sp.paragraphs:
        tr.md(f"**{p.heading}** _({p.method})_\n\n{p.text}")
    used = [s for s in sp.sources if s.n in cited]
    if used:
        tr.md("#### Cards cited in this speech")
        tr.table(["#", "source", "the words relied on"], [[s.n, s.title, s.text] for s in used])
        for s in used:
            tr.detail("speech", "card", f"[{s.n}] {s.title}: {s.text[:80]}", speech=sp.kind, n=s.n, title=s.title, url=s.url, text=s.text)
