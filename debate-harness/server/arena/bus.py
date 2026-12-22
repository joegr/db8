"""Rounds shared out among workers, through Redis (DEBATE_RUN_ROUNDS=workers).

A web server never runs a round. It writes the round's setup (memory.Memory.begin), puts its id in the queue, and from
then on talks to it only through Redis; any worker may take it. Keys, after memory's prefix:

  queue                a list: rounds waiting for a worker
  live                 a sorted set: every round queued or running, by when it was asked for
  busy                 a set: the rounds a worker has, for the cap on rounds at once (DEBATE_MAX_ROUNDS)
  bell                 a list: rung when a round joins the queue or one ends, so idle workers sleep until then
  workers              a sorted set: each worker, by its last heartbeat
  <id>:lease           which worker has the round; it lapses unless renewed (DEBATE_LEASE_S)
  <id>:cmd             a stream of what pages sent: answer, mic (audio), mic_done, played, stop
  <id>:cmd_at          the last command its worker has taken, so a worker that resumes it takes none twice
  <id>:state           the round as its worker last said (JSON): its state, and the person's turn that's open, so a
                       web server can refuse a stale or second answer at once
  <id>:answered:<n>    turn n has had its answer: the first to set it wins
  <id>:seen            there while a page follows the round (its feed keeps it): with none, the round soon pauses
  owner:<user id>      a set: that person's rounds, while they're live (quotas.py)
  resting:<user id>    a set: that person's paused rounds (resting: without accounts, everyone's)

A worker renews its rounds' leases every few seconds. If it dies, the leases lapse, the watchdog (any worker) puts the
rounds back in the queue, and another worker resumes each from its checkpoint, as after a restart.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from django.conf import settings

from . import memory

log = logging.getLogger("arena.bus")

# Renew a lease only if it's still ours, or let it go only if it's ours: never another worker's.
RENEW = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end"
RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
# Take the next round that is still live, and its lease, in one step: a round is never out of the queue without a
# lease, so the watchdog never mistakes one being claimed for one whose worker died. KEYS: queue, busy, live;
# ARGV: worker, the most rounds at once, lease ms, and what comes before and after the id in a lease's key.
CLAIM = """
if redis.call('scard', KEYS[2]) >= tonumber(ARGV[2]) then return false end
while true do
  local id = redis.call('lpop', KEYS[1])
  if not id then return false end
  if redis.call('zscore', KEYS[3], id) and redis.call('set', ARGV[4] .. id .. ARGV[5], ARGV[1], 'NX', 'PX', ARGV[3]) then
    redis.call('sadd', KEYS[2], id)
    return id
  end
end
"""
# Hand a round back: our lease goes and it goes to the front of the queue, in one step (else the watchdog could
# queue it a second time in between); never one another worker holds. KEYS: lease, busy, queue; ARGV: worker, id.
HAND_BACK = """
local holder = redis.call('get', KEYS[1])
if holder and holder ~= ARGV[1] then return 0 end
if holder then redis.call('del', KEYS[1]) end
redis.call('srem', KEYS[2], ARGV[2])
if not redis.call('lpos', KEYS[3], ARGV[2]) then redis.call('lpush', KEYS[3], ARGV[2]) end
return 1
"""


class Unavailable(Exception):
    """No Redis: rounds can't be handed to workers."""


# A round pauses: its worker lets it go, unless it's no longer that worker's. KEYS: lease, busy, live, state, resting;
# ARGV: worker, id, the state, and how long to keep it (seconds).
PAUSE = """
local holder = redis.call('get', KEYS[1])
if holder and holder ~= ARGV[1] then return 0 end
redis.call('del', KEYS[1])
redis.call('srem', KEYS[2], ARGV[2])
redis.call('zrem', KEYS[3], ARGV[2])
redis.call('set', KEYS[4], ARGV[3], 'EX', ARGV[4])
redis.call('sadd', KEYS[5], ARGV[2])
redis.call('expire', KEYS[5], ARGV[4])
return 1
"""
SWEEP_S = 600                               # how often expired rounds are cleared away


def client():
    got = memory.connect(check=False)
    if not got:
        raise Unavailable(f"rounds can't start: {memory.status()['why']}")
    return got[0]


def key(name: str, id: str | None = None) -> str:
    base = memory._base()
    return f"{base}:{id}:{name}" if id else f"{base}:{name}"


def lease_ms() -> int:
    return int(settings.LEASE_S * 1000)


# ---------------------------------------------------------------- the queue

def enqueue(id: str, front: bool = False) -> None:
    c = client()
    with c.pipeline() as p:
        p.zadd(key("live"), {id: time.time()}, nx=True)
        (p.lpush if front else p.rpush)(key("queue"), id)
        p.set(key("state", id), json.dumps({"id": id, "state": "queued"}), ex=memory.KEEP)
        ring(p)
        p.execute()


def ring(p) -> None:
    """Wake a worker that is waiting for a round. (More than one ring at once is worth keeping, but not hundreds.)"""
    p.lpush(key("bell"), "1")
    p.ltrim(key("bell"), 0, 99)


def position(id: str) -> int | None:
    """Where a round is in the queue, from 1; None if it isn't waiting."""
    at = client().lpos(key("queue"), id)
    return None if at is None else at + 1


def queued() -> int:
    return client().llen(key("queue"))


def busy() -> int:
    return client().scard(key("busy"))


def claim(worker: str, block: float = 2.0) -> str | None:
    """The next round in the queue, if there's room (DEBATE_MAX_ROUNDS): leased to this worker, or None after
    waiting up to `block` seconds for the bell. Rounds that ended while they waited, or that another worker holds (queued twice),
    are passed over. (One script, so Redis must not be a cluster: any single Redis or Valkey, managed or not.)"""
    c = client()

    def take() -> str | None:
        got = c.eval(CLAIM, 3, key("queue"), key("busy"), key("live"), worker, settings.MAX_ROUNDS, lease_ms(),
                     f"{memory._base()}:", ":lease")
        return got.decode() if got else None
    # A ring that no worker was waiting for is still in the list, so none is missed between the look and the wait; and
    # a round whose ring was lost is found at the next look all the same.
    return take() or (take() if c.blpop([key("bell")], timeout=block) else None)


def renew(worker: str, ids: list[str]) -> list[str]:
    """Keep this worker's leases. Returns those it has lost (it was too slow, and they went to another)."""
    c = client()
    with c.pipeline() as p:
        for id in ids:
            p.eval(RENEW, 1, key("lease", id), worker, lease_ms())
        p.zadd(key("workers"), {worker: time.time()})
        got = p.execute()
    return [id for id, ok in zip(ids, got[:len(ids)]) if not ok]


def release(worker: str, id: str, again: bool = False) -> None:
    """The worker is done with the round: it ended, or (again=True) it's handed back to be resumed elsewhere."""
    c = client()
    if again:
        if c.eval(HAND_BACK, 3, key("lease", id), key("busy"), key("queue"), worker, id):
            ring(c)
        return
    c.eval(RELEASE, 1, key("lease", id), worker)
    with c.pipeline(transaction=False) as p:
        p.srem(key("busy"), id)
        p.zrem(key("live"), id)
        ring(p)                                 # its place under the cap is free
        p.execute()


def _resting(owner: int | None) -> str:
    return key(f"resting:{owner}" if owner is not None else "resting")


def pause(worker: str, id: str, summary: dict, owner: int | None) -> bool:
    """The round pauses, in one step: out of its worker's hands before anyone can see that it paused, so that resuming
    it at that moment can't be undone by the worker letting go. False if it was another worker's by then."""
    c = client()
    ok = c.eval(PAUSE, 5, key("lease", id), key("busy"), key("live"), key("state", id), _resting(owner),
                worker, id, json.dumps(summary), memory.KEEP)
    ring(c)
    return bool(ok)


def unpause(id: str, owner: int | None) -> None:
    client().srem(_resting(owner), id)


def resting(owner: int | None) -> list[str]:
    """This person's paused rounds, newest first (an id begins with when its round did)."""
    return sorted((x.decode() for x in client().smembers(_resting(owner))), reverse=True)


# ---------------------------------------------------------------- who is watching

def see(id: str, for_s: float) -> None:
    """A page follows the round: good for this long, unless it says so again."""
    client().set(key("seen", id), "1", px=max(1, int(for_s * 1000)))


def seen(ids: list[str]) -> set[str]:
    """Those of these rounds that a page follows now."""
    if not ids:
        return set()
    return {id for id, x in zip(ids, client().mget([key("seen", id) for id in ids])) if x}


def leave(worker: str) -> None:
    client().zrem(key("workers"), worker)


def watchdog() -> list[str]:
    """Put back in the queue each round no worker holds and none is waiting for: its worker died. One worker at a
    time does this."""
    c = client()
    if not c.set(key("watchdog"), "1", nx=True, px=max(1000, lease_ms() // 2)):
        return []
    waiting = {x.decode() for x in c.lrange(key("queue"), 0, -1)}
    lapsed = []
    for raw in c.zrange(key("live"), 0, -1):
        id = raw.decode()
        if id in waiting or c.exists(key("lease", id)):
            continue
        if not c.exists(f"{memory._base()}:{id}:setup"):    # expired, or never written: nothing to resume
            c.zrem(key("live"), id)
            c.srem(key("busy"), id)
            continue
        if c.eval(HAND_BACK, 3, key("lease", id), key("busy"), key("queue"), "", id):
            ring(c)
        lapsed.append(id)
    if lapsed:
        log.warning("resuming rounds whose worker stopped answering: %s", ", ".join(lapsed))
    if c.set(key("swept"), "1", nx=True, ex=SWEEP_S) and (gone := memory.sweep()):
        log.info("forgot %s rounds nobody resumed", len(gone))
    return lapsed


def own(owner: int, id: str) -> None:
    """A round of this person's: counted toward their rounds at once (quotas.py) until it leaves the live set."""
    c = client()
    with c.pipeline(transaction=False) as p:
        p.sadd(key(f"owner:{owner}"), id)
        p.expire(key(f"owner:{owner}"), memory.KEEP)
        p.execute()


def owned(owner: int) -> list[str]:
    """This person's rounds that are queued or running."""
    c = client()
    ids = [x.decode() for x in c.smembers(key(f"owner:{owner}"))]
    gone = [id for id in ids if c.zscore(key("live"), id) is None]
    if gone:
        c.srem(key(f"owner:{owner}"), *gone)
    return [id for id in ids if id not in gone]


def live_ids() -> list[str]:
    return [x.decode() for x in client().zrevrange(key("live"), 0, -1)]


# ---------------------------------------------------------------- talking to a round

def command(id: str, kind: str, data: Any = None, audio: bytes | None = None) -> None:
    fields = {"k": kind, "d": json.dumps(data)}
    if audio is not None:
        fields["a"] = audio
    c = client()
    with c.pipeline(transaction=False) as p:
        p.xadd(key("cmd", id), fields, maxlen=20000, approximate=True)
        p.expire(key("cmd", id), memory.KEEP)
        p.execute()


def commands(id: str, after: str, block_ms: int) -> list[tuple[str, str, Any, bytes | None]]:
    got = client().xread({key("cmd", id): after}, block=block_ms, count=200)
    out = []
    for _, entries in got or []:
        for mid, f in entries:
            out.append((mid.decode(), f[b"k"].decode(), json.loads(f[b"d"]), f.get(b"a")))
    return out


def set_state(id: str, summary: dict) -> None:
    client().set(key("state", id), json.dumps(summary), ex=memory.KEEP)


def state(id: str) -> dict | None:
    """The round as its worker last said: its summary (live.Round.summary), with the person's turn that's open."""
    raw = client().get(key("state", id))
    return json.loads(raw) if raw else None


def waiting(id: str) -> dict | None:
    return (state(id) or {}).get("waiting")


def claim_turn(id: str, turn_id: int) -> bool:
    """The first answer to a turn wins it, on whichever web server it arrives."""
    return bool(client().set(key(f"answered:{turn_id}", id), "1", nx=True, ex=memory.KEEP))


def answered(id: str, turn_id: int) -> bool:
    return bool(client().exists(key(f"answered:{turn_id}", id)))


def known(id: str) -> bool:
    """Whether Redis knows the round: queued, running, or ended a moment ago with its log still there."""
    c = client()
    return bool(c.exists(key("state", id)) or c.exists(key("events", id)) or c.zscore(key("live"), id))


def unqueue(id: str) -> bool:
    """Take a round out of the queue before a worker has it. False if one already has."""
    return bool(client().lrem(key("queue"), 0, id))


def cmd_at(id: str) -> str:
    raw = client().get(key("cmd_at", id))
    return raw.decode() if raw else "0-0"


def set_cmd_at(id: str, at: str) -> None:
    client().set(key("cmd_at", id), at, ex=memory.KEEP)


def end(id: str) -> None:
    """The round is over: what pages may still read (its log, its state) stays a little while; the rest goes."""
    c = client()
    with c.pipeline(transaction=False) as p:
        for k in (key("events", id), key("state", id)):
            p.expire(k, memory.ENDED)
        p.delete(key("cmd", id), key("cmd_at", id), key("seen", id))
        p.execute()


# ---------------------------------------------------------------- the log, for pages

def events(id: str, after: int, block_ms: int) -> list[dict]:
    """Events from number `after` on (memory.Memory.event gives event n the stream id n+1)."""
    got = client().xread({key("events", id): f"{after}-0"}, block=block_ms, count=500)
    return [json.loads(f[b"e"]) for _, entries in got or [] for _, f in entries]


async def aevents(conn, id: str, after: int, block_ms: int) -> list[dict]:
    got = await conn.xread({key("events", id): f"{after}-0"}, block=block_ms, count=500)
    return [json.loads(f[b"e"]) for _, entries in got or [] for _, f in entries]


def redis_errors() -> tuple[type[Exception], ...]:
    """What Redis raises when it is slow or away (not a mistake in what was asked)."""
    import redis
    return (redis.ConnectionError, redis.TimeoutError, Unavailable)


def aconnect():
    """An asyncio Redis connection for one page's live feed (a blocking read holds its connection)."""
    import redis.asyncio
    return redis.asyncio.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=memory.TIMEOUT + 20)
