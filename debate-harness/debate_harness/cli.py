"""Command line: python debate.py MOTION MODEL MODEL [options]"""
from __future__ import annotations
import argparse, sys, threading, time
from pathlib import Path
from . import evidence, models
from .formats import FORMATS
from .graph import Debate
from .output import footer, metrics_table, save, show, slug, verdict, voice_summary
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
    ap.add_argument("--cards", type=Path, metavar="FOLDER", help="Scythe card files (cards/<n>.md) both teams may quote")
    ap.add_argument("--scythe", action="store_true", help="quote cards from the Scythe server at SCYTHE_URL (with SCYTHE_TOKEN)")
    ap.add_argument("--card-limit", type=int, default=12, help="how many of the most relevant cards to give (default 12)")
    ap.add_argument("--speak", nargs="?", const="aloud", choices=["aloud", "silent", "none"],
                    help="read every turn aloud as it is written (Kokoro, on this computer), and save the round as audio "
                         "with captions. 'silent' keeps the timing without sound; 'none' only makes the recording")
    ap.add_argument("--listen", action="store_true", help="a person speaks their turns, and Whisper writes them down")
    ap.add_argument("--voice-speed", type=float, default=1.0, help="how fast the voices speak (default 1.0)")
    ap.add_argument("--tournament", action="store_true", help="every model meets every other, on both sides")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    a = ap.parse_args(argv)
    try:
        evidence_text = a.evidence.read_text() if a.evidence else ""
        fmt = FORMATS[a.format]
        cards = (evidence.from_folder(a.cards, a.motion, a.card_limit) if a.cards else
                 evidence.from_server(a.motion, a.card_limit) if a.scythe else [])
        if cards:
            print(f"{len(cards)} cards: " + ", ".join(f"#{c['id']}" for c in cards), file=sys.stderr)
        if a.tournament:
            motions = [m.strip() for m in Path(a.motion).read_text().splitlines() if m.strip()] if a.motion.endswith(".txt") else [a.motion]
            n = len(motions) * len(a.models) * (len(a.models) - 1)
            calls = sum(s.exchanges * 2 if hasattr(s, "exchanges") else 1 for s in fmt.segments) + len(a.judge)
            print(f"{n} debates, about {n * calls} model calls")
            t = tournament(a.models, motions, a.judge, fmt, evidence_text, a.out, first=a.first, cards=cards)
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
        live = bool(a.speak or a.listen)
        d = Debate(pro, con, a.judge, fmt, first=a.first, cards=cards, live=live)
        warming = threading.Thread(target=d.warm, args=(a.motion, evidence_text), daemon=True)
        warming.start()                             # loads the model and reads the cards while the voices load
        voice = ear = None
        if a.speak:
            from .voice import Voice
            voice = Voice(a.speak, speed=a.voice_speed)
        if a.listen:
            if "human" not in seats:
                ap.error("--listen is for a person's turns: put 'human' in a seat")
            from .listen import Ear
            print("(loading Whisper…)", file=sys.stderr, flush=True)
            ear = Ear(hint=f"{a.motion}. Card " + ", ".join(f"#{c['id']}" for c in cards[:6]))
        heard = {}

        def person(turn: dict) -> str:
            if voice:
                voice.wait()                        # hear the question before answering it
            spoken = None
            if not ear or turn.get("kind") == "ballot":
                said = ask_person(turn)
            else:
                notes = "".join(f"\nNote from your partner: {n}" for n in turn.get("notes") or [])
                secs = round(turn["words"] / 2.5 * 1.1)
                print(f"\n{'=' * 70}{notes}\n{turn['seat'].upper()}: {turn['ask']}\nSpeak now. Press Enter when you're done "
                      f"(at most {secs} s).\n{'=' * 70}", file=sys.stderr, flush=True)
                said, stats = ear.hear(secs, on_text=lambda s: print(s, end=" ", flush=True))
                spoken = getattr(ear, "last_audio", None) if said else None
                heard[turn["seat"]] = stats
                print()
                if not said:                        # never send an empty turn for a model to fill in
                    print("Nothing was heard" + (": the microphone sent only silence. Is your terminal allowed to use it "
                          "(System Settings > Privacy & Security > Microphone)?" if stats["silent"] else ".") + " Type your turn instead.",
                          file=sys.stderr, flush=True)
                    said = ask_person(turn)
            if voice:
                if turn.get("kind") != "ballot" and str(said).strip():
                    voice.person(str(said), turn["seat"], f"{turn['seat']} {turn.get('turn', 'speech')}", spoken)
                voice.heard()
            return said

        d.on_human = person if "human" in seats else None
        warming.join()
        print(f"# {a.motion}\n\n" + "\n".join(f"{k}: {v}" for k, v in d.labels.items()) + f"\nFirst to speak: {a.first.upper()}")
        path = a.out / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(a.motion)}.json"
        section = None
        for kind, x in d.stream({"motion": a.motion, "evidence": evidence_text}):
            if kind == "start":
                result = x
            elif kind == "say":                     # a turn as it is written: show it, and speak it
                if x["event"] == "turn" and x["kind"] != "note":
                    if voice:
                        voice.turn(x["id"], x["seat"])
                    if x["kind"] == "speech":
                        print(f"\n## {x['id']}\n", flush=True)
                    else:
                        if (name := x["id"].split(":")[0]) != section:
                            section = name
                            print(f"\n## {name.capitalize()}")
                        print(f"\n**{x['seat']}:** ", end="", flush=True)
                elif x["event"] == "say":
                    print(x["text"].strip(), end=" ", flush=True)
                    if voice:
                        voice.say(x["text"], x["seat"], x["id"])
                continue
            elif kind == "status":
                if not live or "judging" in x:
                    print(f"({x}{'. Wait for it before you type' if 'human' in seats and not ear else ''}…)", file=sys.stderr, flush=True)
            elif kind == "note" and person_on and x["side"] not in person_on:
                pass                                # the other team's notes are private
            elif kind != "result":
                if live and kind in ("speech", "question", "answer"):
                    if x["seat"] in heard:
                        x["heard"] = heard.pop(x["seat"])
                    print(f"\n\n{footer(x)}" if kind == "speech" else "", flush=True)
                else:
                    if kind == "question" and (not result["transcript"][:-1] or result["transcript"][-2]["segment"] != x["segment"]):
                        print(f"\n## {x['name'].capitalize()}")
                    print(show(x), flush=True)
            save(result, path)                      # after every turn, so stopping early loses nothing
        if voice:
            print("(finishing speaking…)", file=sys.stderr, flush=True)
            result["voice"] = voice.close(path)
            save(result, path)
        print(f"\n{metrics_table(result)}\n\n{verdict(result)}" + (f"\n\n{voice_summary(result['voice'])}" if voice else "")
              + f"\nSaved: {path.with_suffix('.md')}")
        return 1 if result["error"] else 0
    except (ValueError, OSError, ImportError, AttributeError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
