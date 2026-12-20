"""A live round's memory, in Redis, so a round outlives the server running it.

While a round runs, everything needed to pick it up again is copied to Redis as it happens:

  debate:<server>:open              a sorted set: the rounds not finished, by when they started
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
import time
from pathlib import Path
from typing import Any, Callable

from django.conf import settings
from langgraph.checkpoint.memory import InMemorySaver

log = logging.getLogger("arena.memory")
KEEP = 7 * 24 * 3600                        # seconds an unfinished round is kept
_ready: dict[str, tuple] = {}               # URL -> (client, saver), once its indexes are made
_why: str | None = None                     # why there's no memory, in words


def connect() -> tuple | None:
    """(client, saver) for this server's Redis, or None, with the reason in status()."""
    global _why
    url = settings.REDIS_URL
    if not url:
        _why = "turned off"
        return None
    try:
        import redis
        from langgraph.checkpoint.redis.shallow import ShallowRedisSaver
    except ImportError:
        _why = "the langgraph-checkpoint-redis package isn't installed"
        return None
    try:
        if url not in _ready:
            client = redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=2)
            client.ping()
            saver = ShallowRedisSaver(redis_client=client, ttl={"default_ttl": KEEP // 60, "refresh_on_read": True})
            saver.setup()
            _ready[url] = (client, saver)
        _ready[url][0].ping()
        _why = None
        return _ready[url]
    except Exception as e:                      # not running, or without the JSON and search modules
        _ready.pop(url, None)                   # a Redis that comes back may have lost its indexes
        _why = "Redis isn't running" if isinstance(e, redis.ConnectionError) else f"Redis can't be used ({type(e).__name__})"
        log.info("no round memory: %s", _why)   # never the URL: it may hold a password
        return None


def status() -> dict:
    ok = connect() is not None
    return {"ok": ok, "why": _why}


def _base() -> str:
    return "debate:" + hashlib.sha256(str(Path(settings.RUNS).resolve()).encode()).hexdigest()[:8]


def thread(id: str) -> str:
    return f"{_base().replace(':', '-')}-{id}"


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
    """One round's copy in Redis. Every write is best effort: the first that fails ends the copying, not the round."""

    def __init__(self, id: str, on_lost: Callable[[], None] = lambda: None):
        self.id, self.on_lost = id, on_lost
        self.base = _base()
        got = connect()
        self.client, self.far = got or (None, None)
        self.saver = Saver(self)

    @property
    def kept(self) -> bool:
        return self.client is not None

    def key(self, name: str) -> str:
        return f"{self.base}:{self.id}:{name}"

    def copy(self, write: Callable[[], Any]):
        if not self.kept:
            return
        try:
            write()
        except Exception:
            log.exception("Redis stopped taking round %s", self.id)
            self.client = None
            self.on_lost()

    def _pipe(self, key: str, command: str, *args, **kw):
        def write():
            with self.client.pipeline(transaction=False) as p:
                getattr(p, command)(key, *args, **kw)
                p.expire(key, KEEP)
                p.execute()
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
        """The round is over, and in runs/."""
        def write():
            self.client.zrem(f"{self.base}:open", self.id)
            self.client.delete(*(self.key(k) for k in ("setup", "events", "said", "parts", "settled")))
            self.far.delete_thread(thread(self.id))
        self.copy(write)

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


def unfinished() -> list[dict]:
    """The rounds kept in Redis, newest first: each one's id, motion, format and seats."""
    got = connect()
    if not got:
        return []
    client, base = got[0], _base()
    out = []
    try:
        for raw in client.zrevrange(f"{base}:open", 0, 50):
            id = raw.decode()
            setup = client.get(f"{base}:{id}:setup")
            if setup is None:                   # expired
                client.zrem(f"{base}:open", id)
                continue
            b = json.loads(setup)["body"]
            out.append({"id": id, "motion": b["motion"], "format": b["format"], "pro": " + ".join(b["pro"]), "con": " + ".join(b["con"])})
    except Exception:
        log.exception("couldn't list the rounds in Redis")
    return out
