"""The rules, and nothing else: no database, no network, no clock.

As in game-state, the stage is never stored or set. It is derived by replaying the record, one table decides what each
stage allows, and a record that doesn't replay cleanly is `invalid`, which allows nothing.

A debate's record is a list of events, each {"core": {v, log, seq, prev, kind, by, body}, "at", "salt", "key", "sig"}.
Each names the digest of the one before, so an event can't be dropped, moved or changed without breaking the rest. A turn
also carries "clock": the milliseconds of prep and of speech it took, as the server's clock (clock.py) had them. A person's
event also names the newest block their device had checked ("seen"), so a chain rewritten later contradicts them.
"""
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace

from .crypto import ZERO, digest, verify

SIDES = ("pro", "con")
SERVER = "server"
OPEN = "open"                       # a seat or judge's chair nobody has taken yet


def other(side: str) -> str:
    return "con" if side == "pro" else "pro"


def is_computer(who: str) -> bool:
    return who.startswith("computer")


# ---------------------------------------------------------------- formats (from the debate harness)

OPEN_TASK = "Give your side's case: two or three distinct arguments, each with a reason and why it matters."
REBUT = "Answer the other side's strongest arguments. For each, say what they claimed and why it is wrong or outweighed. Then defend your own case."
CLOSE = "Explain why your side has won: weigh the main points of disagreement. Make no new arguments."
ASK = "Ask one short, pointed question about the other side's arguments. Only ask; don't make a speech."
ANSWER = "Answer the question you were just asked, directly, without giving up your case."


@dataclass(frozen=True)
class Slot:
    side: str
    kind: str           # speech, question or answer
    name: str
    words: int
    task: str
    block: int = 0      # which of the format's timed blocks it is in: a whole cross-examination is one


def _cross(asker: str, n: int = 3) -> tuple:
    return tuple(s for _ in range(n) for s in (Slot(asker, "question", "cross-examination", 50, ASK),
                                               Slot(other(asker), "answer", "cross-examination", 90, ANSWER)))


@dataclass(frozen=True)
class Format:
    """Timed blocks, as Scythe's timer has them: (seconds, the slots in it). A block of several slots is an exchange,
    on one clock. `prep` is each side's, to use whenever it is their turn."""
    title: str
    prep: int
    blocks: tuple

    @property
    def slots(self) -> tuple:
        return tuple(replace(s, block=i) for i, (_, slots) in enumerate(self.blocks) for s in slots)


def _speech(seconds: int, side: str, name: str, words: int, task: str) -> tuple:
    return seconds, (Slot(side, "speech", name, words, task),)


FORMATS = {
    "quick": Format("Short", 180, (
        _speech(180, "pro", "opening", 200, OPEN_TASK), _speech(180, "con", "opening", 200, OPEN_TASK),
        _speech(180, "pro", "rebuttal", 200, REBUT), _speech(180, "con", "rebuttal", 200, REBUT))),
    # Lincoln-Douglas has the NSDA's times, as Scythe's timer does: 6, 3, 7, 3, 4, 6 and 3 minutes, and 4 of prep a side.
    "ld": Format("Lincoln-Douglas", 240, (
        _speech(360, "pro", "constructive", 400, OPEN_TASK), (180, _cross("con")),
        _speech(420, "con", "constructive and rebuttal", 450, OPEN_TASK + " Then: " + REBUT), (180, _cross("pro")),
        _speech(240, "pro", "first rebuttal", 250, REBUT),
        _speech(360, "con", "closing rebuttal", 350, REBUT + " " + CLOSE),
        _speech(180, "pro", "closing rebuttal", 200, REBUT + " " + CLOSE))),
}


def formats() -> list[dict]:
    return [{"id": k, "title": f.title, "turns": len(f.slots), "prep": f.prep, "seconds": sum(s for s, _ in f.blocks), "slots": [asdict(x) for x in f.slots]}
            for k, f in FORMATS.items()]


def clock_turn(due: dict, fmt: str) -> dict:
    """The due speech, as the clock needs to know it."""
    seconds, slots = FORMATS[fmt].blocks[due["block"]]
    return {"turn": due["slot"], "block": due["block"], "side": due["side"], "exchange": len(slots) > 1, "speech_ms": seconds * 1000}


# ---------------------------------------------------------------- events

CORE = {"v", "log", "seq", "prev", "kind", "by", "body"}


def event_digest(e: dict) -> str:
    return digest("event", e)


def seen_ok(authority: str, key: str, s) -> bool:
    """Someone's word that their device had checked the chain up to this block. It is signed apart from the event it comes
    in, so it can be shown to anyone without showing the event."""
    return (isinstance(s, dict) and set(s) == {"height", "hash", "sig"} and _int(s["height"], 0, 2**53)
            and verify(key, "seen", {"arena": authority, "height": s["height"], "hash": s["hash"]}, s["sig"]))


def chain_errors(log: str, events: list[dict], authority: str, trusted: int = 0) -> str | None:
    """What is wrong with a record's links and signatures, or None. A handle's first event fixes its key. The first
    `trusted` events were checked before, so only what follows them is."""
    prev, seen = event_digest(events[trusted - 1]) if trusted else ZERO, {}
    for n, e in enumerate(events):
        if n < trusted:
            seen.setdefault(e["core"]["by"], e["key"])
            continue
        c = e.get("core", {})
        # Python takes true for 1, and the browser's checker doesn't. A record numbered with one couldn't be read back.
        if set(c) - {"seen"} != CORE or not (type(c["v"]) is type(c["seq"]) is int) or c["v"] != (2 if "seen" in c else 1) or c["log"] != log or c["seq"] != n or c["prev"] != prev:
            return f"event {n} doesn't follow the one before it"
        by = c["by"]
        want = authority if by == SERVER or is_computer(by) else seen.setdefault(by, e["key"])
        if e["key"] != want or not verify(e["key"], "event", c, e["sig"]):
            return f"event {n} isn't signed by {by}"
        if "seen" in c and (want == authority or not seen_ok(authority, want, c["seen"])):
            return f"{by} didn't sign for the chain that event {n} names"
        prev = event_digest(e)
    return None


class Broken(ValueError):
    """The record contradicts itself, or an action isn't allowed now."""


class Moved(Broken):
    """Someone else's event got there first. The same event, signed again on the newest record, may be fine."""


def need(ok, why: str) -> None:
    if not ok:
        raise Broken(why)


def _int(v, lo, hi) -> bool:
    return type(v) is int and lo <= v <= hi


# ---------------------------------------------------------------- a debate

#   stage      meaning                                  allowed
#   open       a seat is empty                          join
#   round      a debater is due to speak                turn (whoever is due), join (as judge), forfeit, next, void
#   judging    every speech is given                    ballot (the judge), join (as judge), judge
#   complete   decided                                  nothing
#   void       stopped by a fault of the arena's own    nothing: nobody wins
#   invalid    the record contradicts itself            nothing
GATE = {"open": {"join"}, "round": {"turn", "join", "forfeit", "next", "void"}, "judging": {"ballot", "join", "judge"}, "complete": set(), "void": set(),
        "invalid": set()}


def debate(events: list[dict]) -> dict:
    """Replay a debate. Never raises on a bad record: its stage is `invalid`, and `error` says why."""
    st = {"stage": "invalid", "error": None, "turns": [], "ballot": None, "winner": None, "decided": None, "due": None, "slot": 0, "head": ZERO, "seen": {}}
    try:
        need(events, "there is no record")
        for e in events:
            st = apply_debate(st, e)
    except (Broken, KeyError, TypeError, AttributeError) as x:
        return {**st, "stage": "invalid", "due": None, "error": f"{x}" if isinstance(x, Broken) else "an event is malformed"}
    return st


def apply_debate(st: dict, e: dict) -> dict:
    c = e["core"]
    kind, by, b = c["kind"], c["by"], c["body"]
    if c["seq"] == 0:
        need(kind == "create" and set(b) == {"topic", "motion", "format", "players", "judge", "tournament"}, "a debate starts by being created")
        players = b["players"]
        need(b["format"] in FORMATS, "unknown format")
        need(set(players) == set(SIDES) and all(isinstance(p, str) and p for p in players.values()), "a debate has two sides")
        need(by == SERVER or by in players.values(), "you create debates you are in")
        need(players["pro"] != players["con"], "a debate needs two debaters")
        need(b["judge"] == OPEN or is_computer(b["judge"]) or b["judge"] not in players.values(), "a debater can't judge")
        if by != SERVER:            # only a tournament seats people without asking them
            need(all(p in (by, OPEN) or is_computer(p) for p in players.values()) and (b["judge"] == OPEN or is_computer(b["judge"])),
                 "others join by themselves")
        st = {**st, **b, "players": dict(players)}
    else:
        need(kind in GATE[st["stage"]], f"a debate that is {st['stage']} doesn't take a {kind}")
        if kind == "join":
            need(not is_computer(by) and by != SERVER, "only people join")
            need(by not in st["players"].values() and by != st["judge"], "you are already in this debate")
            if b["as"] == "debater":
                side = next((s for s in SIDES if st["players"][s] == OPEN), None)
                need(side, "both seats are taken")
                st = {**st, "players": {**st["players"], side: by}}
            else:
                need(b["as"] == "judge" and st["judge"] == OPEN, "there is a judge already")
                st = {**st, "judge": by}
        elif kind == "turn":
            due = st["due"]
            need(by == due["who"], f"it is {due['who']}'s turn")
            need(type(b["slot"]) is int and b["slot"] == due["slot"] and isinstance(b["segments"], list), "that isn't the speech that is due")
            need(set(e["clock"]) == {"prep", "speech"} and all(_int(x, 0, 10**8) for x in e["clock"].values()), "a turn has its time")
            st = {**st, "slot": b["slot"] + 1,
                  "turns": st["turns"] + [{"slot": b["slot"], "side": due["side"], "by": by, "segments": b["segments"], "at": e["at"], "clock": e["clock"]}]}
        elif kind == "next":                # an exchange's time is up: on to the next block
            slots, block = FORMATS[st["format"]].slots, st["due"]["block"]
            need(by == SERVER and b == {"block": block} and len(FORMATS[st["format"]].blocks[block][1]) > 1, "only the clock ends an exchange")
            st = {**st, "slot": next((i for i, s in enumerate(slots) if s.block > block), len(slots))}
        elif kind == "void":
            need(by == SERVER and isinstance(b["why"], str), "only the server voids a round")
            need(b["why"] not in (NOBODY, MISSED, STOPPED) or (st["tournament"] and not st["turns"]), "only a tournament's match that hasn't begun ends that way")
            st = {**st, "decided": "void", "why": b["why"]}
        elif kind == "forfeit":
            need(b["side"] in SIDES and b["why"] in ("resigned", "time", "absent"), "unknown forfeit")
            if b["why"] == "resigned":
                need(st["players"][b["side"]] == by, "you can only resign your own side")
            else:
                need(by == SERVER and (b["why"] == "absent" or st["due"]["side"] == b["side"]), "only the clock calls time, on the side that is due")
            st = {**st, "winner": other(b["side"]), "decided": b["why"]}
        elif kind == "judge":
            need(by == SERVER and is_computer(b["to"]) and not is_computer(st["judge"]), "only the server can replace an absent judge")
            st = {**st, "judge": b["to"]}
        elif kind == "ballot":
            need(by == st["judge"], "only the judge decides")
            need(b["winner"] in SIDES and set(b["points"]) == set(SIDES) and all(_int(p, 25, 30) for p in b["points"].values()),
                 "a ballot names a winner and gives each side 25 to 30 points")
            need(isinstance(b["reason"], str) and 1 <= len(b["reason"].strip()) and len(b["reason"]) <= 3000, "a ballot gives its reason")
            if "run" in b:                      # what the computer judge answered, so that it can be asked again
                run = b["run"]
                need(set(run) == {"form", "model", "digest", "ollama", "try", "options", "answer"} and by == f"computer:{run['model']}" and _int(run["form"], 1, 10**6)
                     and _int(run["try"], 0, TRIES - 1), "the computer judge's working is incomplete")
                need(_int(run["options"]["num_ctx"], 1024, 2**20) and run["options"] == {**JUDGING, "num_ctx": run["options"]["num_ctx"], "seed": judge_seed(c["prev"], run["try"])},
                     "the computer judge's settings aren't the ones the debate gives it")
                need(ballot_from(run["answer"]) == {k: b[k] for k in ("winner", "points", "reason")}, "the ballot isn't what the computer judge answered")
            st = {**st, "ballot": b, "winner": b["winner"], "decided": "ballot"}
    if "seen" in c:
        st = {**st, "seen": {**st["seen"], by: c["seen"]}}
    slots = FORMATS[st["format"]].slots
    n = st["slot"]
    due = None
    if st["decided"] == "void":
        stage = "void"
    elif st["winner"]:
        stage = "complete"
    elif OPEN in st["players"].values():
        stage = "open"
    elif n < len(slots):
        stage, s = "round", slots[n]
        due = {"slot": n, "who": st["players"][s.side], **asdict(s)}
    else:
        stage = "judging"
    return {**st, "stage": stage, "due": due, "since": e["at"], "head": event_digest(e)}


TRIES = 8
JUDGING = {"num_predict": 1000, "temperature_x100": 20}       # fixed too. No fractions in a record, so the temperature is in hundredths


def judge_seed(head: str, n: int) -> int:
    """The model's random seed for its nth try at judging. The debate gives it, so nobody can pick the one whose answer they like."""
    return int(hashlib.sha256(f"arena/judge\n{head}\n{n}".encode()).hexdigest()[:8], 16) % 2**31


def ballot_from(answer: str) -> dict | None:
    """The ballot in a computer judge's answer, or None if it names no winner."""
    try:
        b = json.loads(answer, parse_constant=lambda x: 1 / 0)      # NaN isn't JSON
        winner, reason = b["winner"].strip().lower(), "".join(list(b["reason"].strip())[:3000]).strip()
        reason.encode()
        given = {s: str(b["points"][s]).strip() for s in SIDES}
        if winner not in SIDES or not reason or not all(re.fullmatch(r"[0-9]{1,6}(\.[0-9]{1,6})?", p) for p in given.values()):
            return None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, ZeroDivisionError):
        return None
    points = {s: min(30, max(25, int(float(p) + 0.5))) for s, p in given.items()}
    if points[winner] <= points[other(winner)]:         # the winner is the decision; points follow it
        points[winner] = min(30, points[other(winner)] + 1)
        points[other(winner)] = min(points[other(winner)], points[winner] - 1)
    return {"winner": winner, "points": points, "reason": reason}


def against_computer(st: dict) -> str | None:
    """The person in a human vs computer debate, else None."""
    people = [p for p in st["players"].values() if not is_computer(p) and p != OPEN]
    return people[0] if len(people) == 1 and any(is_computer(p) for p in st["players"].values()) else None


def public_result(log: str, st: dict, key: str, at: str) -> dict | None:
    """What the chain says in the open about a finished debate. Only for a person against a computer, and only the
    result: no speech, no reason, not the judge's name. Any other debate gives None."""
    person = against_computer(st)
    if st["stage"] != "complete" or not person:
        return None
    side = next(s for s in SIDES if st["players"][s] == person)
    judged = "computer" if is_computer(st["judge"]) else "person"
    # A person's friend could be the judge, so only the computer judge's rounds (and those given up) move ratings.
    return {"type": "result", "debate": log, "topic": st["topic"], "motion": st["motion"], "format": st["format"], "human": person,
            "human_key": key, "side": side, "computer": st["players"][other(side)].partition(":")[2], "winner": st["winner"],
            "points": st["ballot"]["points"] if st["ballot"] else None, "decided": st["decided"], "judge": judged,
            "rated": st["decided"] != "ballot" or judged == "computer", "record": st["head"], "at": at,
            **({"seen": st["seen"][person]} if person in st["seen"] else {})}


def verdict(first: dict, last: dict) -> dict | None:
    """Who a debate's deciding event says won, from it and the debate's first event: nobody, if neither debater came or
    they missed each other. None if it decides nothing."""
    b, kind = last["core"]["body"], last["core"]["kind"]
    empty = kind == "void" and b["why"] in (NOBODY, MISSED)
    if kind not in ("ballot", "forfeit") and not empty:
        return None
    start = first["core"]["body"]
    return {"tournament": start["tournament"], "players": start["players"], "terms": {k: start[k] for k in ("topic", "motion", "format", "judge")},
            "winner": None if empty else start["players"][b["winner"] if kind == "ballot" else other(b["side"])],
            "unplayed": empty and b["why"] == NOBODY, "missed": empty and b["why"] == MISSED, "ended": event_digest(last)}


def ending(st: dict) -> dict | None:
    """How a debate ended, from its whole record. None if it hasn't."""
    return {"players": st["players"], "ended": st["head"], "winner": st["players"][st["winner"]] if st["winner"] else None} if st["stage"] in ("complete", "void") else None


def confirm_ok(authority: str, log: str, got: dict, key: str, sig: str) -> bool:
    """A debater's signature under how their debate ended, as their own device was shown it."""
    return verify(key, "confirm", {"arena": authority, "debate": log, "ended": got["ended"], "winner": got["winner"]}, sig)


def result_error(tournament: str, st: dict, b: dict, got: dict | None) -> str | None:
    """How a tournament's result differs from what its match's own record says (`verdict`), or None."""
    m = next((m for r in st["rounds"] for m in r["matches"] if m["id"] == b["match"]), None)
    if not m or not got or got["tournament"] != tournament or got["players"] != {"pro": m["a"], "con": m["b"]}:
        return f"the result of {b['match']} isn't from that match"
    judge = got["terms"]["judge"]
    if any(got["terms"][k] != st[k] for k in ("topic", "motion", "format")) or not (judge == st["organizer"] if st["judge"] == "organizer" else is_computer(judge)):
        return f"{b['match']} wasn't debated on its tournament's terms, or had another judge"
    if (got["ended"], got["winner"], got["unplayed"], got["missed"]) != (b["ended"], b.get("winner"), b.get("unplayed", False), "winner" not in b):
        return f"the result of {b['match']} isn't what its match decided"
    return None


# ---------------------------------------------------------------- the public standing, from the chain alone

START, K = 1200, 32                 # turny's Elo


def elo(winner: int, loser: int) -> tuple[int, int]:
    gain = round(K * (1 - 1 / (1 + 10 ** ((loser - winner) / 400))))
    return winner + gain, loser - gain


def standings(results: list[dict]) -> dict:
    """Ratings and records, replayed from the chain's results in order. Anyone with the chain gets the same table."""
    rating, people, computers, topics = defaultdict(lambda: START), {}, {}, {}
    for r in results:
        won = r["winner"] == r["side"]
        h, c = ("human", r["human"]), ("computer", r["computer"])
        if r["rated"]:
            a, b = (h, c) if won else (c, h)
            rating[a], rating[b] = elo(rating[a], rating[b])
        for table, name, win in ((people, r["human"], won), (computers, r["computer"], not won)):
            row = table.setdefault(name, {"name": name, "wins": 0, "losses": 0, "streak": 0})
            row["wins" if win else "losses"] += 1
            row["streak"] = row["streak"] + 1 if win else 0
        t = topics.setdefault(r["topic"], {"rounds": 0, "human": 0, "pro": 0})
        t["rounds"] += 1
        t["human"] += won
        t["pro"] += r["winner"] == "pro"
    def ranked(table, kind):
        rows = [{**row, "rating": rating[(kind, row["name"])]} for row in table.values()]
        return sorted(rows, key=lambda r: (-r["rating"], -r["wins"], r["name"]))
    return {"people": ranked(people, "human"), "computers": ranked(computers, "computer"), "topics": topics}


# ---------------------------------------------------------------- tournaments (game-state's single elimination)

# Why a tournament match is void: both are out of the bracket; the tournament stops there; or it had stopped already.
NOBODY, MISSED, STOPPED = "neither debater came", "the debaters were never there together", "its tournament has stopped"
OUTCOMES = ("result", "stop")           # what a tournament's record says came of a match
TOURNEY_GATE = {"registration": {"join", "close"}, "closed": {"draw"}, "round": {"result", "stop", "rematch"}, "complete": set(), "stopped": set(), "invalid": set()}


def round_label(slots: int) -> str:
    return {2: "The Final", 4: "Semi-finals", 8: "Quarter-finals"}.get(slots, f"Round of {slots}")


def draw(entrants: list[str], seed: str) -> list[dict]:
    """The bracket for a seed: entrants ordered by hash of seed and name, byes to the first, as game-state gives them.
    A pair's order also decides sides: `a` argues PRO."""
    order = sorted(entrants, key=lambda h: hashlib.sha256(f"arena/draw\n{seed}\n{h}".encode()).hexdigest())
    size = 2
    while size < len(order):
        size *= 2
    byes = size - len(order)
    rest = order[byes:]
    pairs = [(h, None) for h in order[:byes]] + list(zip(rest[::2], rest[1::2]))
    rounds = []
    while size >= 2:
        rounds.append({"slots": size, "label": round_label(size),
                       "matches": [{"id": f"r{size}-m{i + 1}", "a": a, "b": b, "winner": a if a and not b and not rounds else None, "debate": None}
                                   for i, (a, b) in enumerate(pairs)]})
        pairs = [(None, None)] * (len(pairs) // 2)
        size //= 2
    for i, m in enumerate(rounds[0]["matches"]):
        feed(rounds, 0, i)
    return rounds


def decided(m: dict) -> bool:
    return bool(m["winner"] or m.get("empty"))


def feed(rounds: list[dict], r: int, i: int) -> None:
    """Pass a decided match's winner on. When neither debater came there is none, so whoever comes out of the match beside
    it goes through the next one without playing, and if nobody does, that one is empty too."""
    if r + 1 == len(rounds):
        return
    m, beside, up = rounds[r]["matches"][i], rounds[r]["matches"][i ^ 1], rounds[r + 1]["matches"][i // 2]
    if m["winner"]:
        up["a" if i % 2 == 0 else "b"] = m["winner"]
    if decided(m) and decided(beside) and (m.get("empty") or beside.get("empty")):
        up |= {"winner": up["a"] or up["b"], "walkover": True} if up["a"] or up["b"] else {"empty": True}
        feed(rounds, r + 1, i // 2)


def playable(st: dict) -> list[dict]:
    """The current round's undecided matches. A round opens only when the one before is finished."""
    for r in st["rounds"]:
        if waiting := [m for m in r["matches"] if not decided(m)]:
            return waiting
    return []


def match_debate(tournament: str, match: str, again: int = 0) -> str:
    """A match's debate has a fixed id, so a match can never be given two. A rematch, which the organizer signs for, has its own."""
    return hashlib.sha256(f"arena/match\n{tournament}\n{match}{f'#{again}' if again else ''}".encode()).hexdigest()[:32]


REMATCHES = 9                       # the most the server lets one match have, so that every id a tournament may need is known


def match_ids(tournament: str) -> set[str]:
    """Every id a match of this tournament could have, whatever its size, rematches too."""
    return {match_debate(tournament, f"r{size}-m{i + 1}", again) for size in (2, 4, 8, 16, 32, 64) for i in range(size // 2) for again in range(REMATCHES + 1)}


def debate_of(tournament: str, m: dict) -> str:
    return match_debate(tournament, m["id"], m.get("again", 0))


def tournament(events: list[dict]) -> dict:
    st = {"stage": "invalid", "error": None, "entrants": [], "keys": {}, "vouched": False, "rounds": [], "champion": None}
    try:
        need(events, "there is no record")
        for e in events:
            st = apply_tournament(st, e)
    except (Broken, KeyError, TypeError, AttributeError) as x:
        return {**st, "stage": "invalid", "error": f"{x}" if isinstance(x, Broken) else "an event is malformed"}
    return st


def apply_tournament(st: dict, e: dict) -> dict:
    c = e["core"]
    kind, by, b = c["kind"], c["by"], c["body"]
    if c["seq"] == 0:
        need(kind == "create" and set(b) == {"name", "topic", "motion", "format", "size", "judge"}, "a tournament starts by being created")
        need(isinstance(b["name"], str) and 1 <= len(b["name"].strip()) <= 80 and _int(b["size"], 2, 64), "give it a name and 2 to 64 places")
        need(b["format"] in FORMATS and b["judge"] in ("computer", "organizer"), "unknown format or judge")
        return {**st, **b, "organizer": by, "stage": "registration"}
    need(kind in TOURNEY_GATE[st["stage"]], f"a tournament in {st['stage']} doesn't take a {kind}")
    if kind == "join":
        need(by not in st["entrants"], "you have entered already")
        need(len(st["entrants"]) < st["size"], "it is full")
        need(st["judge"] == "computer" or by != st["organizer"], "the organizer is judging")
        return {**st, "entrants": st["entrants"] + [by], "keys": {**st["keys"], by: e["key"]}}
    if kind == "close":
        need(by == st["organizer"], "only the organizer closes entries")
        need(len(st["entrants"]) >= 2, "it needs at least two entrants")
        need(b in ({}, {"entrants": st["keys"]}), "the organizer signed for other entrants than these")
        return {**st, "stage": "closed", "vouched": bool(b)}
    if kind == "rematch":                       # the match's record was damaged: the same two debate again, from the start
        rounds = [{**r, "matches": [dict(m) for m in r["matches"]]} for r in st["rounds"]]
        m = next((m for m in playable({"rounds": rounds}) if m["id"] == b["match"]), None)
        need(by == st["organizer"], "only the organizer orders a rematch")
        need(m and b == {"match": m["id"], "debate": debate_of(c["log"], m)}, "that match isn't being played")
        m["again"] = m.get("again", 0) + 1
        return {**st, "rounds": rounds}
    need(by == SERVER, "only the server records that")
    if kind == "draw":
        return {**st, "stage": "round", "seed": b["seed"], "seed_height": b["height"], "rounds": draw(st["entrants"], b["seed"])}
    rounds = [{**r, "matches": [dict(m) for m in r["matches"]]} for r in st["rounds"]]
    m = next((m for m in playable({"rounds": rounds}) if m["id"] == b["match"]), None)
    need(m, "that match isn't being played")
    # The match's own record decides. This names it, and the event that ended it, so the two can be compared.
    need(set(b) == {"match", "debate", "ended"} | ({"winner"} if kind == "result" else set()) | ({"unplayed"} if kind == "result" and b.get("winner") is None else set())
         and b.get("unplayed", True) is True, "a result names its match and how it ended")
    need(b["debate"] == debate_of(c["log"], m) and re.fullmatch("[0-9a-f]{64}", b["ended"]), "that isn't the match's debate")
    if kind == "stop":                          # both came, but never together, so nobody can fairly go on
        m["missed"] = True
        return {**st, "rounds": rounds, "stage": "stopped", "stopped": [m["a"], m["b"]]}
    need(b["winner"] in (m["a"], m["b"], None), "the winner didn't play")
    m["winner"] = b["winner"]
    if not b["winner"]:
        m["empty"] = True
    for r, rnd in enumerate(rounds):
        if m in rnd["matches"]:
            feed(rounds, r, rnd["matches"].index(m))
    final = rounds[-1]["matches"][0]            # nobody is champion if nobody came to it
    return {**st, "rounds": rounds, "champion": final["winner"], "stage": "complete" if decided(final) else "round"}
