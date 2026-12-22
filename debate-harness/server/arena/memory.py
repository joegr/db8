"""A live round's memory, in Redis, so a round outlives the server running it.

While a round runs, everything needed to pick it up again is copied to Redis as it happens:

  debate:<server>:open              a sorted set: the rounds not finished, by when they started
  debate:<server>:paused            a hash: why each paused round paused, by its id (Round.rest)
  debate:<server>:<id>:setup        the request that started it, and the cards it draws from
  debate:<server>:<id>:events       the event log, as a stream: event n has the ID <n+1>-0
  debate:<server>:<id>:said         each spoken sentence's words, by number
  debate:<server>:<id>:parts        each sentence already voiced (its audio is a file in runs/<id>.audio)
  debate:<server>:<id>:settled      how many sentences belong to the finished turns, by the number of those turns
  checkpoint…                       where the debate itself is (LangGraph's own keys, under the thread <server>-<id>)

<server> stands for the runs folder, so servers with different folders can share one Redis.

The round itself works from this process's memory and Redis is a copy: if Redis isn't running, or stops, rounds go on
as they would without it and only can't be resumed. When a round ends its keys go (runs/ has it); one nobody resumes
expires after a week.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

from django.conf import settings
from langgraph.checkpoint.memory import InMemorySaver

log = logging.getLogger("arena.memory")
KEEP = 7 * 24 * 3600                        # seconds an unfinished round is kept
ENDED = 600                                 # seconds an ended round's log is kept, for pages reading to its end
_ready: dict[tuple, tuple] = {}             # (URL, where checkpoints go) -> (client, saver), once set up
_connecting = threading.Lock()
# How long one Redis call may take. Well past the longest blocking read (a worker waits a second for commands), so a
# busy Redis is waited for rather than taken for a dead one.
TIMEOUT = float(os.environ.get("DEBATE_REDIS_TIMEOUT", "10"))
_why: str | None = None                     # why there's no memory, in words


def connect(check: bool = True) -> tuple | None:
    """(client, saver) for this server's Redis, and where checkpoints go (Redis, or Postgres), or None, with the
    reason in status(). `check` asks Redis whether it is there, once a round or a page; without it (bus.py, many times
    a second) one that has gone away fails at the call itself."""
    global _why
    url, where = settings.REDIS_URL, settings.CHECKPOINTS
    key = (url, where)
    if not url:
        _why = "turned off"
        return None
    try:
        import redis
    except ImportError:
        _why = "the redis package isn't installed"
        return None
    try:
        with _connecting:
            if key not in _ready:
                client = redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=TIMEOUT,
                                              health_check_interval=30)
                client.ping()
                _ready[key] = (client, checkpoints(client, where))
                check = False
        if check:
            _ready[key][0].ping()
        _why = None
        return _ready[key]
    except ImportError as e:
        _why = f"a package for {where} checkpoints isn't installed ({e.name})"
        return None
    except Exception as e:                      # not running, or a Redis without the JSON and search modules
        _ready.pop(key, None)                   # a Redis that comes back may have lost its indexes
        _why = "Redis isn't running" if isinstance(e, redis.ConnectionError) else f"Redis can't be used ({type(e).__name__})"
        log.info("no round memory: %s", _why, exc_info=not isinstance(e, redis.ConnectionError))   # never the URL: it may hold a password
        return None


_pools: dict[str, Any] = {}


def checkpoints(client, where: str):
    """The saver for LangGraph's checkpoints. Redis keeps only each round's latest (shallow): resuming needs no more.
    Redis needs its search and JSON modules (Redis 8); Postgres needs only the database DATABASE_URL names."""
    if where == "postgres":                     # every step's checkpoint, until the round ends and its thread goes
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        url = settings.DATABASE_URL
        if url not in _pools:
            _pools[url] = ConnectionPool(url, min_size=1, max_size=int(os.environ.get("DEBATE_PG_POOL", "8")), open=True,
                                         kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(_pools[url])
    elif where == "redis":
        from langgraph.checkpoint.redis.shallow import ShallowRedisSaver
        saver = ShallowRedisSaver(redis_client=client, ttl={"default_ttl": KEEP // 60, "refresh_on_read": True})
    else:
        raise ValueError(f"DEBATE_CHECKPOINTS should be postgres or redis, not {where!r}")
    for attempt in range(3):
        try:
            saver.setup()
            break
        except Exception as e:                  # another server making the same indexes at the same moment
            if "already exists" not in str(e).lower() or attempt == 2:
                raise
            time.sleep(0.1 + random.random() * 0.3)
    return saver


def status() -> dict:
    ok = connect() is not None
    return {"ok": ok, "why": _why}


def _base() -> str:
    if settings.REDIS_PREFIX:
        return "debate:" + settings.REDIS_PREFIX
    return "debate:" + hashlib.sha256(str(Path(settings.RUNS).resolve()).encode()).hexdigest()[:8]


def thread(id: str) -> str:
    return f"{_base().replace(':', '-')}-{id}"


def _passing(e: Exception) -> bool:
    """A failure that may be over in a moment: a dropped connection, a timeout (Redis's, or the database's)."""
    return any(w in t.__name__ for t in type(e).__mro__ for w in ("Connection", "Timeout", "OperationalError"))


class Saver(InMemorySaver):
    """LangGraph's in-memory checkpoints, each also copied to Redis by way of the round's Memory."""

    def __init__(self, memory: "Memory"):
        super().__init__()
        self.round = memory

    def put(self, config, checkpoint, metadata, new_versions):
        out = super().put(config, checkpoint, metadata, new_versions)
        self.round.copy(lambda: self.round.far.put(config, checkpoint, metadata, new_versions))
        return out

    def put_writes(self, config, writes, task_id, task_path=""):
        super().put_writes(config, writes, task_id, task_path)
        self.round.copy(lambda: self.round.far.put_writes(config, writes, task_id, task_path))

    def load(self, thread_id: str) -> bool:
        """Bring a round's latest checkpoint back from Redis. False if it never got as far as one."""
        if self.round.far is None:
            return False
        config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        got = self.round.far.get_tuple(config)
        if got is None:
            return False
        here = super().put(config, got.checkpoint, got.metadata, got.checkpoint["channel_versions"])
        by_task: dict[str, list] = {}
        for task_id, channel, value in got.pending_writes or []:
            by_task.setdefault(task_id, []).append((channel, value))
        for task_id, writes in by_task.items():
            super().put_writes(here, writes, task_id)
        return True


class Memory:
    """One round's copy in Redis. Every write is best effort: one that fails is tried again, and the first that fails
    twice ends the copying, not the round."""

    def __init__(self, id: str, on_lost: Callable[[], None] = lambda: None):
        self.id, self.on_lost = id, on_lost
        self.base = _base()
        got = connect()
        self.client, self.far = got or (None, None)
        self.saver = Saver(self)
        self.expiring: set[str] = set()         # keys already told when to expire

    @property
    def kept(self) -> bool:
        return self.client is not None

    def key(self, name: str) -> str:
        return f"{self.base}:{self.id}:{name}"

    def copy(self, write: Callable[[], Any]):
        if not self.kept:
            return
        for last in (False, True):
            try:
                write()
                return
            except Exception as e:
                if not self.kept:               # the round was handed on while this was being written
                    return
                if last and "equal or smaller than" in str(e):      # the first try did arrive: that event is there
                    return
                if last or not _passing(e):
                    log.exception("Redis stopped taking round %s", self.id)
                    self.client = None
                    self.on_lost()
                    return
                time.sleep(0.25)                # a dropped connection, a failover: once more before giving up

    def _pipe(self, key: str, command: str, *args, **kw):
        def write():
            client = self.client
            with client.pipeline(transaction=False) as p:
                getattr(p, command)(key, *args, **kw)
                if key not in self.expiring:    # once a round, not with every write
                    p.expire(key, KEEP)
                p.execute()
            self.expiring.add(key)
        self.copy(write)

    # ---------------------------------------------------------------- writing
    def begin(self, setup: dict):
        self._pipe(self.key("setup"), "set", json.dumps(setup))
        self.copy(lambda: self.client.zadd(f"{self.base}:open", {self.id: time.time()}))

    def event(self, e: dict):
        self._pipe(self.key("events"), "xadd", {"e": json.dumps(e)}, id=f"{e['seq'] + 1}-0")

    def said(self, n: int, words: dict):
        self._pipe(self.key("said"), "hset", str(n), json.dumps(words))

    def part(self, n: int, part: dict):
        self._pipe(self.key("parts"), "hset", str(n), json.dumps(part))

    def settled(self, items: int, n: int, timing: dict):
        """`items` turns, notes and ballots are finished, and sentences before number `n` are theirs."""
        self._pipe(self.key("settled"), "hset", str(items), json.dumps({"n": n, "timing": timing}))

    def forget(self):
        """The round is over, and saved. Its log stays a few minutes, for pages still reading to the end."""
        def write():
            self.client.zrem(f"{self.base}:open", self.id)
            self.client.hdel(f"{self.base}:paused", self.id)
            self.client.delete(*(self.key(k) for k in ("setup", "said", "parts", "settled")))
            self.client.expire(self.key("events"), ENDED)
            self.far.delete_thread(thread(self.id))
        self.copy(write)

    def pause(self, why: str | None):
        """Say why the round paused, for the pages that list it; None once it goes on."""
        key = f"{self.base}:paused"
        self.copy(lambda: self.client.hset(key, self.id, why) if why else self.client.hdel(key, self.id))

    # ---------------------------------------------------------------- reading
    def load(self) -> dict | None:
        """What was kept of a round: setup, events, said, parts, settled; None if nothing was."""
        if not self.kept:
            return None
        setup = self.client.get(self.key("setup"))
        if setup is None:
            return None
        numbered = lambda name: {int(k): json.loads(v) for k, v in self.client.hgetall(self.key(name)).items()}
        return {"setup": json.loads(setup), "events": [json.loads(x[b"e"]) for _, x in self.client.xrange(self.key("events"))],
                "said": numbered("said"), "parts": numbered("parts"), "settled": numbered("settled")}


def setup(id: str) -> dict | None:
    """What a round kept in Redis began with (its request, cards and owner), or None."""
    got = connect()
    if not got:
        return None
    try:
        raw = got[0].get(f"{_base()}:{id}:setup")
    except Exception:
        return None
    return json.loads(raw) if raw else None


def sweep(most: int = 200) -> list[str]:
    """Forget the rounds nobody resumed in time (KEEP): Redis has let their keys go by itself, but Postgres keeps
    checkpoints until told. Oldest first, `most` at once."""
    got = connect(check=False)
    if not got:
        return []
    client, base = got[0], _base()
    gone = []
    for raw in client.zrangebyscore(f"{base}:open", 0, time.time() - KEEP, start=0, num=most):
        id = raw.decode()
        if not client.exists(f"{base}:{id}:setup"):
            _drop(got, id)
            gone.append(id)
    return gone


def _drop(got: tuple, id: str):
    client, base = got[0], _base()
    try:
        got[1].delete_thread(thread(id))
    except Exception:
        log.exception("couldn't forget round %s's checkpoint", id)
        return                                  # still listed, so tried again next time
    client.zrem(f"{base}:open", id)
    client.hdel(f"{base}:paused", id)


def unfinished() -> list[dict]:
    """The rounds kept in Redis, newest first: each one's id, motion, format and seats, and why it paused, if it did."""
    got = connect()
    if not got:
        return []
    client, base = got[0], _base()
    out = []
    try:
        paused = {k.decode(): v.decode() for k, v in client.hgetall(f"{base}:paused").items()}
        for raw in client.zrevrange(f"{base}:open", 0, 50):
            id = raw.decode()
            setup = client.get(f"{base}:{id}:setup")
            if setup is None:                   # expired
                _drop(got, id)
                continue
            s = json.loads(setup)
            b = s["body"]
            out.append({"id": id, "motion": b["motion"], "format": b["format"], "pro": " + ".join(b["pro"]), "con": " + ".join(b["con"]),
                        "owner": s.get("owner"), "paused": paused.get(id)})
    except Exception:
        log.exception("couldn't list the rounds in Redis")
    return out
