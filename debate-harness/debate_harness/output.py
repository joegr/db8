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
    limit = ", cut at the limit" if e.get("cut") else ""
    if e["kind"] == "speech":
        return f"\n## {e['seat']} {e['name']}\n\n{e['text']}\n\n_{e['words']} words, {e['seconds']} s{limit}_\n"
    if e["kind"] == "question":
        return f"\n**{e['seat']} asks {e['to']}:** {e['text']}\n"
    if e["kind"] == "answer":
        return f"\n**{e['seat']}:** {e['text']}\n"
    return f"\n> _Private note from {e['seat']} for the {e['before']}:_ {e['text']}\n"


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
    return "".join(out)


def save(r: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".md").write_text(markdown(r))
    path.write_text(json.dumps(r, indent=1, ensure_ascii=False))
