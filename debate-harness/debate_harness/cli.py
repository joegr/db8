"""Command line: python debate.py MOTION MODEL MODEL [options]"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
from . import models
from .formats import FORMATS
from .graph import Debate
from .output import save, show, slug, verdict
from .tournament import tournament


def ask_person(turn: dict) -> str:
    """A person's turn: the transcript is already on screen, so show only what to do now."""
    notes = "".join(f"\nNote from your partner: {n}" for n in turn.get("notes") or [])
    print(f"\n{'=' * 70}{notes}\n{turn['seat'].upper()}: {turn['ask']}\nFinish with a line containing only a full stop.\n{'=' * 70}",
          file=sys.stderr, flush=True)
    lines = []
    while (line := input()) != ".":
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make AI models (and people) debate, or run a tournament.",
                                 epilog=models.__doc__.split("\n\n", 1)[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motion", help="what to debate, or a .txt file with one motion per line (tournament only)")
    ap.add_argument("models", nargs="*", help="PRO's model, then CON's; each fills every seat on its team")
    ap.add_argument("--pro", nargs="+", metavar="MODEL", help="PRO's speakers, in order (Public Forum: two)")
    ap.add_argument("--con", nargs="+", metavar="MODEL", help="CON's speakers, in order")
    ap.add_argument("--judge", action="append", default=[], help="a model to judge, or 'human'; repeat for a panel")
    ap.add_argument("--format", choices=FORMATS, default="standard", help="quick, standard, ld (Lincoln-Douglas) or pf (Public Forum)")
    ap.add_argument("--first", choices=["pro", "con"], default="pro", help="who speaks first, in Public Forum")
    ap.add_argument("--evidence", type=Path, help="a text file of evidence given to both sides and the judges")
    ap.add_argument("--tournament", action="store_true", help="every model meets every other, on both sides")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    a = ap.parse_args(argv)
    try:
        evidence = a.evidence.read_text() if a.evidence else ""
        fmt = FORMATS[a.format]
        if a.tournament:
            motions = [m.strip() for m in Path(a.motion).read_text().splitlines() if m.strip()] if a.motion.endswith(".txt") else [a.motion]
            n = len(motions) * len(a.models) * (len(a.models) - 1)
            calls = sum(s.exchanges * 2 if hasattr(s, "exchanges") else 1 for s in fmt.segments) + len(a.judge)
            print(f"{n} debates, about {n * calls} model calls")
            t = tournament(a.models, motions, a.judge, fmt, evidence, a.out, first=a.first)
            print("\n" + "\n".join(f"{x['won']:>3} won {x['lost']:>3} lost {x['undecided']:>3} undecided  {x['model']}  "
                                   f"(won {x['won_as_pro']} as PRO, {x['won_as_con']} as CON)" for x in t["standings"]))
            return 0
        pro, con = a.pro or a.models[:1], a.con or a.models[1:2]
        if not pro or not con or (not (a.pro and a.con) and len(a.models) != 2):
            ap.error("give two models (PRO's, then CON's), or --pro and --con")
        seats = [*pro, *con, *a.judge]
        for j in set(a.judge) & set(pro + con) - {"human"}:
            print(f"Note: {j} is judging its own debate.", file=sys.stderr)
        person_on = {s for s, team in (("pro", pro), ("con", con)) if "human" in team}
        d = Debate(pro, con, a.judge, fmt, first=a.first, on_human=ask_person if "human" in seats else None)
        print(f"# {a.motion}\n\n" + "\n".join(f"{k}: {v}" for k, v in d.labels.items()) + f"\nFirst to speak: {a.first.upper()}")
        path = a.out / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(a.motion)}.json"
        for kind, x in d.stream({"motion": a.motion, "evidence": evidence}):
            if kind == "start":
                result = x
            elif kind == "status":
                print(f"({x}{'. Wait for it before you type' if 'human' in seats else ''}…)", file=sys.stderr, flush=True)
            elif kind == "note" and person_on and x["side"] not in person_on:
                pass                                # the other team's notes are private
            elif kind != "result":
                if kind == "question" and (not result["transcript"][:-1] or result["transcript"][-2]["segment"] != x["segment"]):
                    print(f"\n## {x['name'].capitalize()}")
                print(show(x), flush=True)
            save(result, path)                      # after every turn, so stopping early loses nothing
        print(f"\n{verdict(result)}\nSaved: {path.with_suffix('.md')}")
        return 1 if result["error"] else 0
    except (ValueError, OSError, ImportError, AttributeError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
