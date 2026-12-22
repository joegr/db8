"""The web side of rounds that workers run (DEBATE_RUN_ROUNDS=workers). A web server here never runs a round: it checks
what pages send and passes it on through Redis (bus.py), and reads each round's log from there. So any web server can
answer for any round, and they can come and go.
"""
from __future__ import annotations

import json
import logging
import time

from asgiref.sync import sync_to_async

from debate_site.db import released

from . import bus, live, memory, store

log = logging.getLogger("arena.gateway")

ENDED = ("done", "stopped", "error")
STILL = (*ENDED, "paused")                  # nothing is running


def start(body, cards: list[dict], card_set: str | None, owner: int | None = None) -> dict:
    for s in [*body.pro, *body.con]:            # a seat no model fills is refused now, not by a worker later
        live.resolve_spec(s)
    for s in body.judges:
        live.resolve_spec(s, True)
    id = store.new_id(body.motion)
    m = memory.Memory(id)
    if m.kept:
        m.begin({"body": body.dict(), "cards": cards, "card_set": card_set, "owner": owner})
    if not m.kept:
        raise bus.Unavailable(f"rounds can't start: {memory.status()['why'] or 'Redis is not answering'}")
    if owner is not None:
        bus.own(owner, id)
    bus.see(id, 2 * live.beat())                # until its page opens
    bus.enqueue(id)
    return summary(id)


def resume(id: str) -> dict:
    """Put a paused round back in line. (Workers resume those cut off on their own; one that somehow fell out of the line
    goes back in it too.)"""
    store.check(id)
    setup = _setup(id)
    if setup is None or store.over(id):
        raise store.NotFound(id)
    st = bus.state(id)
    if not st or st.get("state") in STILL or (st.get("state") != "queued" and id not in bus.live_ids()):
        if setup.get("owner") is not None:
            bus.own(setup["owner"], id)
        bus.see(id, 2 * live.beat())
        bus.enqueue(id)
        bus.unpause(id, setup.get("owner"))
    return summary(id)


def _setup(id: str) -> dict | None:
    raw = bus.client().get(f"{memory._base()}:{id}:setup")
    return json.loads(raw) if raw else None


def summary(id: str) -> dict | None:
    """The round as it stands, as live.Round.summary gives it, with its place in line while it waits for a worker."""
    st = bus.state(id)
    if st is None:
        return None
    if "motion" not in st:                      # queued: no worker has said anything yet
        setup = _setup(id)
        if setup is None:
            return None
        b = setup["body"]
        st = {"id": id, "motion": b["motion"], "format": b["format"], "state": st.get("state", "queued"),
              "seats": {**{f"PRO {i}": s for i, s in enumerate(b["pro"], 1)}, **{f"CON {i}": s for i, s in enumerate(b["con"], 1)}},
              "waiting": None, "events": 0, "person": [side for side in ("pro", "con") if "human" in b[side]],
              "owner": setup.get("owner")}
    if st["state"] == "queued":
        st["position"] = bus.position(id)
    return st


def listing(owner: int | None = None) -> dict:
    """The rounds going on: this person's, with accounts (owner set); everyone's without."""
    ids = bus.owned(owner) if owner is not None else bus.live_ids()[:50]
    running = [s for s in (summary(id) for id in ids) if s and s["state"] not in STILL]
    return {"live": running[0] if running else None, "running": running, "unfinished": _resting(owner),
            "queue": {"waiting": bus.queued(), "running": bus.busy()}}


def _resting(owner: int | None) -> list[dict]:
    """This person's paused rounds, which they can resume; everyone's without accounts."""
    out = []
    for id in bus.resting(owner)[:50]:
        st, setup = bus.state(id), _setup(id)
        if not st or st.get("state") != "paused" or setup is None:      # resumed, or over, or let go after a week
            bus.unpause(id, owner)
            continue
        b = setup["body"]
        out.append({"id": id, "motion": b["motion"], "format": b["format"], "pro": " + ".join(b["pro"]), "con": " + ".join(b["con"]),
                    "owner": setup.get("owner"), "paused": st.get("paused")})
    return out


def one(id: str) -> dict | None:
    """A round still going, or paused (with its turns so far), or None if it is neither."""
    st = summary(id)
    if not st or st["state"] in ENDED:
        return None
    try:
        out = store.read(id)
    except store.NotFound:
        out = {"motion": st["motion"], "format": st["format"], "seats": st.get("seats", {}), "transcript": [], "notes": [], "ballots": []}
    persons = set(out.get("person") or st.get("person") or [])
    out["notes"] = [n for n in out.get("notes", []) if not persons or n["side"] in persons]
    if st["state"] == "paused":
        return {**out, "live": None, "unfinished": True, "paused": st.get("paused")}
    return {**out, "live": st}


# ---------------------------------------------------------------- what pages send

def _turn(id: str) -> dict:
    st = bus.state(id)
    if st is None:
        raise store.NotFound(id)
    if not st.get("waiting"):
        raise live.TurnOver("the round is over" if st.get("state") in ENDED else "the round is paused: resume it first"
                            if st.get("state") == "paused" else "that turn has already been answered")
    return st["waiting"]


def answer(id: str, text: str, turn_id: int | None = None):
    if not text.strip():
        raise ValueError("an empty turn: say or type something first")
    w = _turn(id)
    if turn_id is not None and turn_id != w["turn_id"]:
        raise live.TurnOver("that turn is over")
    if not bus.claim_turn(id, w["turn_id"]):
        raise live.TurnOver("that turn has already been answered")
    bus.command(id, "answer", {"text": text.strip(), "turn_id": w["turn_id"]})


def hear(id: str, pcm: bytes):
    try:
        w = _turn(id)
    except live.TurnOver:
        w = None
    if not w or not w.get("listen") or bus.answered(id, w["turn_id"]):
        raise ValueError("nobody is speaking a turn now")
    bus.command(id, "mic", {"turn_id": w["turn_id"]}, audio=pcm)


def heard_all(id: str):
    w = _turn(id)
    bus.command(id, "mic_done", {"turn_id": w["turn_id"]})


def played(id: str, n: int, ago: float = 0.0, before: list = ()):
    if not bus.known(id):
        raise store.NotFound(id)
    bus.command(id, "played", {"n": n, "ago": ago, "before": list(before)})


def sound(id: str, page: str, on: bool):
    if not bus.known(id):
        raise store.NotFound(id)
    bus.command(id, "sound", {"page": page, "on": on})


def audio(id: str, n: int) -> bytes:
    return store.sentence(store.check(id), n)


def stop(id: str):
    if not bus.known(id):
        raise store.NotFound(id)
    st = bus.state(id) or {}
    if bus.unqueue(id) or st.get("state") == "paused":      # no worker has it: it ends here
        bus.unpause(id, (_setup(id) or {}).get("owner"))
        m = memory.Memory(id)
        n = bus.client().xlen(bus.key("events", id))
        m.event({"seq": n, "event": "result", "at": round(time.time(), 3), "state": "stopped", "winner": None, "error": None,
                 "ballots": [], "metrics": None, "voice": None})
        bus.set_state(id, {"id": id, "state": "stopped"})
        try:
            saved = store.read(id)
            store.save({**saved, "over": True}, owner=store.owner_of(id))
        except store.NotFound:
            pass
        m.forget()
        bus.release("", id)
        bus.end(id)
    else:
        bus.command(id, "stop")


# ---------------------------------------------------------------- the live feed

def _sse(e: dict) -> str:
    return f"id: {e['seq']}\ndata: {json.dumps(e)}\n\n"


def _queued(st: dict) -> str:
    """While a round waits for a worker: its place in line, unnumbered (it isn't part of the round's log)."""
    return f"data: {json.dumps({'seq': -1, 'event': 'queued', 'position': st.get('position'), 'at': round(time.time(), 3)})}\n\n"


def feed(id: str, after: int):
    """The round's log from number `after` on, as server-sent events, read from Redis (a thread per page: for WSGI)."""
    seq, paused = max(0, after), False
    yield "retry: 1500\n\n"
    while True:
        bus.see(id, 1.5 * live.beat())
        st = summary(id) if seq == 0 else None
        if st and st["state"] == "queued":
            yield _queued(st)
        got = bus.events(id, seq, _wait_ms(st, paused))
        for e in got:
            yield _sse(e)
            seq, paused = e["seq"] + 1, e["event"] == "paused"
            if e["event"] == "result":
                return
        if paused and (bus.state(id) or {}).get("state") == "paused":
            return
        if not got:
            if not bus.known(id):
                return
            yield ": still here\n\n"


def _wait_ms(st: dict | None, paused: bool) -> int:
    """How long a feed waits for the next event before it shows, again, that its page is there."""
    return int(1000 * min(live.beat(), 0.5 if paused else 5 if st else live.FEED_S))


async def afeed(id: str, after: int):
    """The same, for ASGI: waiting on Redis costs a connection per page, not a thread. If Redis is slow or away, the
    feed ends, and the page reconnects from where it was."""
    seq, paused = max(0, after), False
    conn = bus.aconnect()
    state = sync_to_async(bus.state, thread_sensitive=False)
    get = sync_to_async(released(summary), thread_sensitive=False)
    known = sync_to_async(bus.known, thread_sensitive=False)
    try:
        yield "retry: 1500\n\n"
        while True:
            try:
                await conn.set(bus.key("seen", id), "1", px=int(1500 * live.beat()))
                st = await get(id) if seq == 0 else None
                if st and st["state"] == "queued":
                    yield _queued(st)
                got = await bus.aevents(conn, id, seq, _wait_ms(st, paused))
                alive = bool(got) or await known(id)
            except bus.redis_errors() as e:
                log.warning("round %s's feed: Redis didn't answer (%s); the page will reconnect", id, type(e).__name__)
                return
            for e in got:
                yield _sse(e)
                seq, paused = e["seq"] + 1, e["event"] == "paused"
                if e["event"] == "result":
                    return
            if not alive or paused and ((await state(id)) or {}).get("state") == "paused":
                return
            if not got:
                yield ": still here\n\n"
    finally:
        await conn.aclose()
