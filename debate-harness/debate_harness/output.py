"""Results as Markdown and JSON."""
from __future__ import annotations
import json, re
from collections import Counter
from pathlib import Path


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:50]


def verdict(r: dict) -> str:
    if r["error"]:
        return f"STOPPED, not scored. {r['error']}"
    if not r["ballots"]:
        return "not judged"
    votes = Counter(b.get("winner") for b in r["ballots"])
    tally = f"{votes['pro']}-{votes['con']}" + (f", {votes[None]} gave no verdict" if votes[None] else "")
    return f"{r['winner'].upper()} wins ({r[r['winner']]}), {tally}" if r["winner"] else f"no winner, {tally}"


def show(e: dict) -> str:
    """One transcript item, ballot or note."""
    if "judge" in e:
        if not e.get("winner"):
            return f"\n- **{e['judge']}**: no verdict. {e.get('error', '')}\n"
        pts = ", ".join(f"{p['speaker']} {p['points']:g}" for p in e.get("points") or [] if isinstance(p, dict) and "speaker" in p)
        off = [s.upper() for s in ("pro", "con") if e.get(f"{s}_on_side") is False]
        return (f"\n- **{e['judge']}** votes {e['winner'].upper()}. {e.get('reason', '')}" + (f" Points: {pts}." if pts else "")
                + (f" Says {', '.join(off)} argued the wrong side." if off else "") + "\n")
    text = e.get("case_markdown") or e["text"]          # quotes as Scythe read lines, linked to the card's words
    if e["kind"] == "speech":
        return f"\n## {e['seat']} {e['name']}\n\n{text}\n\n{footer(e)}\n"
    if e["kind"] == "question":
        return f"\n**{e['seat']} asks {e['to']}:** {text}\n"
    if e["kind"] == "answer":
        return f"\n**{e['seat']}:** {text}\n"
    return f"\n> _Private note from {e['seat']} for the {e['before']}:_ {text}\n"


def footer(e: dict) -> str:
    """How long a turn was, how long it took, and how much of it is quoted from cards."""
    limit = ", cut at the limit" if e.get("cut") else ""
    if e.get("citation"):
        c = e["citation"]
        limit += f"; {c['cited_tokens']}/{c['tokens']} tokens quoted from cards" + (f", {c['quotes_rejected']} quote(s) no card holds" if c["quotes_rejected"] else "")
    if e.get("heard"):
        limit += f"; spoken, {e['heard']['audio_s']} s, text ready {e['heard']['ready_after_s']} s after"
    return f"_{e['words']} words, {e['seconds']} s{limit}_"


def voice_summary(v: dict) -> str:
    """How the spoken round went, for people waiting on the machine."""
    return (f"Spoken: {v['audio_s']} s of audio from {v['sentences']} sentences; Kokoro ran {v['synth_x_realtime']}x faster than "
            f"speech. First sound {v['first_sound_s']} s after the first turn began; {v['silence_s']} s of silence "
            "waiting on models in all" + (f" (longest {v['longest_silences'][0]['seconds']} s, before {v['longest_silences'][0]['before']})"
                                          if v["longest_silences"] else "") + "."
            + (f"\nRecording: {v['audio_file']}, captions: {v['captions_file']}" if v.get("audio_file") else ""))


def markdown(r: dict) -> str:
    seats = "  \n".join(f"{k}: {v}" for k, v in r["seats"].items())
    out, seg = [f"# {r['motion']}\n\n{seats}  \nFirst to speak: {r['first'].upper()}\n"], None
    for e in r["transcript"]:
        if e["kind"] != "speech" and e["segment"] != seg:
            out.append(f"\n## {e['name'].capitalize()}\n")
        seg = e["segment"]
        out.append(show(e))
    if r["notes"]:
        out.append("\n## Partners' private notes\n" + "".join(show(n) for n in r["notes"]))
    out.append("\n## Verdict\n" + "".join(show(b) for b in r["ballots"]) + f"\n**{verdict(r)}**\n")
    if r.get("voice"):
        out.append(f"\n## Spoken\n\n{voice_summary(r['voice'])}\n")
    if r.get("metrics"):
        out.append(f"\n## Citations and speed\n\n{metrics_table(r)}\n")
    return "".join(out)


def save(r: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".md").write_text(markdown(r))
    path.write_text(json.dumps(r, indent=1, ensure_ascii=False))


def metrics_table(r: dict) -> str:
    """Per seat: how much was quoted from cards, token for token, and how fast it came."""
    m = r.get("metrics") or {}
    rows = [("All", m["all"])] if m else []
    rows += [(seat, x) for seat, x in (m.get("by_seat") or {}).items()]
    head = ("| Seat | Tokens | Quoted from cards | Quotes (exact / normalized / repaired) | Quotes no card holds | Cards | "
            "Numbers without a card | Seconds | Tokens/s | First token (s) |\n|---|---|---|---|---|---|---|---|---|---|")
    fmt = lambda x: "-" if x is None else x
    return head + "".join(
        f"\n| {name} | {x['tokens']} | {x['cited_tokens']} ({x['cited_share']:.0%}) | {x['quotes_exact']} / {x['quotes_normalized']} / "
        f"{x['quotes_repaired']} | {x['quotes_rejected']} | {x['cards_cited']} | {x['unsourced_numbers']} | {x['seconds']} | "
        f"{fmt(x['tokens_per_s'])} | {fmt(x['first_token_s'])} |" for name, x in rows)
