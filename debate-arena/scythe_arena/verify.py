"""Check records and the chain without trusting the server that made them.

    python -m scythe_arena.verify FILE...

A FILE is a debate's record, a tournament's record, or a saved copy of the chain. Given together, they are also checked
against each other: a debate with the chain's public result, and a match with its tournament's.

For a record: every event is signed by its author, follows the one before, and is sealed in a signed block; the rules
replay to the same result; every read line is word for word in its card; a tournament's draw follows from its seed. The
same checks run in the browser (web/js/verify.js).

What a record lacks is said, not refused: one saved by an older arena has no sealed sign-ups, for example.
"""
import json
import sys

from . import cards as C
from . import rules
from .crypto import ZERO, digest, merkle_check, merkle_root, verify


def check_block(header: dict, block_hash: str, sig: str, authority: str) -> None:
    rules.need(digest("block", header) == block_hash and verify(authority, "block", header, sig), f"block {header.get('height')} was altered")


def check_chain(blocks: list[dict], authority: str) -> dict:
    prev = ZERO
    for n, b in enumerate(blocks):
        h = b["header"]
        check_block(h, b["hash"], b["sig"], authority)
        rules.need(h["height"] == n and h["prev"] == prev, f"block {n} doesn't follow the one before it")
        rules.need(h["root"] == merkle_root(b["txs"]) and h["count"] == len(b["txs"]), f"block {n}'s contents were altered")
        prev = b["hash"]
    first = blocks[0]["txs"][0] if blocks else {}
    rules.need(first.get("type") == "genesis" and first.get("authority") == authority, "the chain doesn't start with this arena's key")
    witnesses = set()
    for n, b in enumerate(blocks):
        for t in b["txs"]:
            if t["type"] == "result" and "seen" in t:
                s = t["seen"]
                rules.need(rules.seen_ok(authority, t["human_key"], s), f"{t['human']} didn't sign for the chain their result names")
                rules.need(s["height"] < n and blocks[s["height"]]["hash"] == s["hash"], f"{t['human']} saw another block {s['height']}. The chain was rewritten")
                witnesses.add((s["height"], t["human"]))
    return {"witnesses": len({w for _, w in witnesses}), "witnessed": max((h for h, _ in witnesses), default=None), "blocks": len(blocks), "head": prev, "results": [t for b in blocks for t in b["txs"] if t["type"] == "result"]}


def check_events(r: dict, confirms: dict | None = None) -> list[str]:
    """Every event is signed, follows the one before it, and is on the chain; whoever signed had that key from when they
    joined, and so had anyone in `confirms`, even if they signed no event. Returns what the record doesn't show."""
    events, authority = r["events"], r["authority"]
    wrong = rules.chain_errors(r["log"], events, authority)
    rules.need(not wrong, wrong or "")
    rules.need(events and len(r["proofs"]) == len(events), "a proof is missing")
    height = -1
    for n, (e, p) in enumerate(zip(events, r["proofs"])):
        check_proof(p, rules.event_digest(e), authority, f"event {n}")
        rules.need(p["header"]["height"] > height, f"event {n} is out of order on the chain")
        height = p["header"]["height"]
    notes, blocks, met = set(), {p["header"]["height"]: p["hash"] for p in r["proofs"]}, {}
    for n, e in enumerate(events):
        by, own = e["core"]["by"], r["proofs"][n]["header"]["height"]
        if by == rules.SERVER or rules.is_computer(by):
            continue
        met.setdefault(by, (e["key"], own))
        if s := e["core"].get("seen"):
            rules.need(s["height"] < own and blocks.get(s["height"], s["hash"]) == s["hash"], f"{by} saw another block {s['height']}. The chain was rewritten")
        else:
            notes.add("unseen")
    for by, c in (confirms or {}).items():
        met.setdefault(by, (c["key"], r["proofs"][0]["header"]["height"]))         # they were seated when it began
    for by, (key, first) in met.items():
        if p := r.get("people", {}).get(by):
            check_proof(p["proof"], digest("account", {"handle": by, "key": key, "salt": p["salt"]}), authority, f"{by}'s key", "account")
            rules.need(p["proof"]["header"]["height"] < first, f"{by} signed before they had joined")
        else:
            notes.add(f"unsealed:{by}")
    return sorted(notes)


def check_confirms(r: dict, log: str, got: dict, confirms: dict, keys: dict) -> list[str]:
    """Which debaters' devices signed for this ending. One that signed for another is refused."""
    for who, c in confirms.items():
        rules.need(who in got["players"].values() and c["key"] == keys.get(who, c["key"]) and rules.confirm_ok(r["authority"], log, got, c["key"], c["sig"]),
                   f"{who} didn't confirm this result")
    return sorted(confirms)


def check_proof(p: dict, event: str, authority: str, what: str, kind: str = "commit") -> None:
    check_block(p["header"], p["hash"], p["sig"], authority)
    rules.need(merkle_check({"type": kind, "digest": event}, p["path"], p["header"]["root"]), f"{what} isn't on the chain")


def check_record(r: dict) -> dict:
    """A debate's record. Its `stage` is `complete` only if the record includes how it ended."""
    confirms = r.get("confirms", {})
    notes = check_events(r, confirms)
    st = rules.debate(r["events"])
    rules.need(st["stage"] != "invalid", st["error"] or "")
    cards = {c["id"]: c for c in r["cards"]}
    rules.need(all(C.card_digest(c) == c["digest"] for c in cards.values()), "a card was altered")
    for t in st["turns"]:
        C.check_segments(t["segments"], cards.get)
        most = rules.FORMATS[st["format"]].slots[t["slot"]].words
        rules.need(C.word_count(t["segments"]) <= most, f"speech {t['slot'] + 1} is over {most} words")
    if st["ballot"] and rules.is_computer(st["judge"]) and "run" not in st["ballot"]:
        notes.append("norun")
    got = rules.ending({**st, "head": rules.event_digest(r["events"][-1])})
    keys = {e["core"]["by"]: e["key"] for e in r["events"]}
    # A confirmation counts only if something shows whose key it is: an event they signed, or their sealed sign-up.
    confirmed = [who for who in (check_confirms(r, r["log"], got, confirms, keys) if got else []) if who in keys or who in r.get("people", {})]
    return {**st, "notes": sorted(notes), "ended": bool(got), "confirmed": confirmed}


def check_tournament(r: dict) -> dict:
    """A tournament's record. The draw follows from the block that closed entries, and each result names an event sealed
    before it. Who that event says won is private to the match: `check_match` compares the two."""
    notes, confirmed = check_events(r), {}
    for n, e in enumerate(r["events"]):
        if e["core"]["kind"] == "draw":
            b, closed = e["core"]["body"], r["proofs"][n - 1]
            rules.need((b["seed"], b["height"]) == (closed["hash"], closed["header"]["height"]), "the draw's seed isn't the block that closed entries")
    st = rules.tournament(r["events"])
    rules.need(st["stage"] != "invalid", st["error"] or "")
    for n, e in enumerate(r["events"]):
        b = e["core"]["body"]
        if e["core"]["kind"] in rules.OUTCOMES:
            end = r["ends"][b["match"]]
            check_proof(end, b["ended"], r["authority"], f"the end of {b['match']}")
            rules.need(end["header"]["height"] < r["proofs"][n]["header"]["height"], f"{b['match']} ended after its result")
            m = next(m for x in st["rounds"] for m in x["matches"] if m["id"] == b["match"])
            got = {"players": {"pro": m["a"], "con": m["b"]}, "ended": b["ended"], "winner": b.get("winner")}
            confirmed[m["id"]] = check_confirms(r, b["debate"], got, r.get("confirms", {}).get(m["id"], {}), st["keys"])
    notes += [f"rematch:{m['id']}" for x in st["rounds"] for m in x["matches"] if m.get("again")] + ([] if st["vouched"] or not st["rounds"] else ["unvouched"])
    return {**st, "notes": sorted(notes), "confirmed": confirmed}


def result_of(tournament: dict, match: dict) -> dict | None:
    """What a tournament's record says came of a match."""
    return next((e["core"]["body"] for e in tournament["events"] if e["core"]["kind"] in rules.OUTCOMES and e["core"]["body"]["debate"] == match["log"]), None)


def check_match(tournament: dict, match: dict) -> bool:
    """A tournament's record against one of its matches', each checked already. Everyone in a match signed the tournament's
    record too, so a key made up for them shows. False if either has no result yet."""
    rules.need(tournament["authority"] == match["authority"], "the two are from different arenas")
    st = rules.tournament(tournament["events"])
    result = result_of(tournament, match)
    ours = {rules.match_debate(tournament["log"], m["id"], n) for r in st["rounds"] for m in r["matches"] for n in range(m.get("again", 0) + 1)}
    rules.need(match["log"] in ours and match["events"][0]["core"]["body"]["tournament"] == tournament["log"], "that debate isn't one of this tournament's matches")
    keys = {e["core"]["by"]: e["key"] for e in tournament["events"]}
    for e in match["events"]:
        by = e["core"]["by"]
        rules.need(by == rules.SERVER or rules.is_computer(by) or keys.get(by) == e["key"], f"{by} signed the match with another key than the tournament's")
    for by, x in match.get("confirms", {}).items():
        rules.need(keys.get(by) == x["key"], f"{by} signed the match with another key than the tournament's")
    got = rules.verdict(match["events"][0], match["events"][-1])
    if not result or match["events"][-1]["core"]["kind"] not in ("ballot", "forfeit", "void"):
        return False
    wrong = rules.result_error(tournament["log"], st, result, got)
    rules.need(not wrong, wrong or "")
    return True


def check_against_chain(r: dict, blocks: list[dict], authority: str) -> dict | None:
    """A record against the chain, each checked already: the record is sealed on this chain, and the public result is what
    the record says. Returns the chain's result for the debate, if it has one. A record without its end can't be compared."""
    rules.need(r["authority"] == authority, "another arena's key signed the record")
    for p in [*r["proofs"], *r.get("ends", {}).values(), *(x["proof"] for x in r.get("people", {}).values())]:
        h = p["header"]["height"]
        rules.need(h < len(blocks), "this copy of the chain ends before the record does")
        rules.need(blocks[h]["hash"] == p["hash"], f"block {h} isn't the one the record was sealed in")
    for e in r["events"]:
        if s := e["core"].get("seen"):
            rules.need(s["height"] < len(blocks) and blocks[s["height"]]["hash"] == s["hash"], f"{e['core']['by']} saw another block {s['height']}. The chain was rewritten")
    public = [(b["header"]["height"], t) for b in blocks for t in b["txs"] if t["type"] == "result" and t["debate"] == r["log"]]
    st = rules.debate(r["events"]) if "cards" in r else {"stage": "tournament"}
    if st["stage"] in ("complete", "void", "tournament"):
        person = rules.against_computer(st) if st["stage"] == "complete" else None
        key = next((e["key"] for e in r["events"] if e["core"]["by"] == person), "")
        want = rules.public_result(r["log"], st, key, r["events"][-1]["at"]) if person else None
        rules.need(public == ([(r["proofs"][-1]["header"]["height"], want)] if want else []), "the chain's public result isn't what this record says")
    return public[0][1] if public else None


NOTES = {
    "unseen": "Some events don't name the chain their author had seen, so they don't help show a rewrite.",
    "unsealed": "{}'s key wasn't sealed when they joined, so this can't show that it was theirs from the start.",
    "norun": "The computer judge's working isn't in this record, so the ballot is only the arena's word.",
    "unvouched": "The organizer didn't sign for the entrants.",
    "rematch": "{} was debated again: the organizer ordered a rematch, because its record was damaged or the arena stopped it.",
}


def said_by(who: list[str], people: int) -> str:
    return "both debaters confirmed it." if len(who) == 2 else f"{who[0]} confirmed it{'' if people == 1 else ', the other debater did not'}." if who else "no debater has confirmed it."


def check_files(files: list[dict]) -> list[str]:
    """Check each file, then each against the others. What can be said of them, a line each."""
    out, chain = [], next((d for d in files if "blocks" in d), None)
    if chain:
        got = check_chain(chain["blocks"], chain["authority"])
        out.append(f"Genuine chain: {got['blocks']} blocks, {len(got['results'])} public results. Head {got['head']}")
        out.append("  Nobody but the arena vouches for it yet." if got["witnessed"] is None else
                   f"  {got['witnesses']} debaters' devices signed for it, up to block {got['witnessed']}. What came before that can't be rewritten without their keys.")
    brackets = [d for d in files if "ends" in d]
    for d in brackets:
        st = check_tournament(d)
        out.append(f"Genuine tournament: “{st['name']}”, {len(st['entrants'])} entrants. The draw follows from its seed. "
                   + (f"{st['champion']} won." if st["champion"] else "Nobody won: it ended without a champion, because nobody came to play for it." if st["stage"] == "complete"
                      else f"Nobody won: it stopped because {' and '.join(st['stopped'])} both came to their match, but never together." if st["stage"] == "stopped" else f"NO RESULT: this record stops at {st['stage']}. It was saved before the end, or its end was cut off."))
        out += [f"  {m}: {said_by(who, 2)}" for m, who in st["confirmed"].items()] + [f"  {NOTES[n.partition(':')[0]].format(n.partition(':')[2])}" for n in st["notes"]]
        if chain:
            check_against_chain(d, chain["blocks"], chain["authority"])
            out.append("  It is sealed on this chain.")
    for d in (d for d in files if "events" in d and "ends" not in d):
        st = check_record(d)
        out.append(f"Genuine debate: “{st['motion']}”, {len(st['turns'])} speeches. "
                   + (f"{st['players'][st['winner']]} ({st['winner']}) won." if st["winner"] else ("Neither debater came, so nobody won." if st["why"] == rules.NOBODY else "Both debaters came, but never together, so nobody won." if st["why"] == rules.MISSED else "It was stopped and counts for nobody.") if st["stage"] == "void"
                      else "NO RESULT: this record doesn't say who won. It was saved before the debate ended, or its end was cut off."))
        if st["ended"]:
            out.append(f"  The result: {said_by(st['confirmed'], sum(not rules.is_computer(p) for p in st['players'].values()))}")
        out += [f"  {NOTES[n.partition(':')[0]].format(n.partition(':')[2])}" for n in st["notes"]]
        if chain:
            public = check_against_chain(d, chain["blocks"], chain["authority"])
            out.append("  It is sealed on this chain" + ("." if not public else ", and the public result agrees." if st["winner"]
                       else f". INCOMPLETE: the chain says this debate ended, and {public['human'] if public['winner'] == public['side'] else 'the computer'} won."))
        for t in brackets:
            if t["log"] == st["tournament"]:
                agrees, b = check_match(t, d), result_of(t, d)
                out.append("  Its tournament's result agrees." if agrees else "  Its tournament's record has no result for it, so the two can't be compared." if not b
                           else f"  INCOMPLETE: its tournament says this match ended, and {'its debaters were never there together' if 'winner' not in b else b['winner'] + ' went through' if b['winner'] else 'neither debater came'}.")
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    files = []
    for name in sys.argv[1:]:
        with open(name, encoding="utf-8") as f:
            files.append(json.load(f))
    try:
        print("\n".join(check_files(files)))
        for key in sorted({d["authority"] for d in files}):
            print(f"Signed by the arena with key {key}. Compare it with the key the arena shows.")
        return 0
    except (rules.Broken, C.BadCard, KeyError, TypeError, ValueError, IndexError, AttributeError) as x:
        print(f"NOT genuine: {x}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
