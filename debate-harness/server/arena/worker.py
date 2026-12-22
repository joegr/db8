"""A worker: runs the rounds web servers queue (DEBATE_RUN_ROUNDS=workers), many at once, each on its own thread.

    python manage.py debate_worker

Rounds wait on hosted models and voices, not on this machine, so one worker runs dozens. A round here is the same
live.Round a local server runs, except that what pages send arrives through Redis (bus.py), and what it does (its
state, the person's turn that's open) goes back there for the web servers. Its log already goes to Redis
(memory.py), and pages read it from there.

A worker keeps a lease on each of its rounds and renews them every few seconds. If it stops answering, its rounds go
back in the queue and other workers resume them from their checkpoints. Stopped with SIGTERM, it hands its rounds back
at once. With the leases it looks at who is watching: a round no page follows pauses (live.Round.tend), and waits
outside the queue until someone resumes it.
"""
from __future__ import annotations

import logging
import os
import secrets
import socket
import threading
import time

from django.conf import settings
from django.db import connections

from . import bus, live, memory, store
from .schemas import DebateIn

log = logging.getLogger("arena.worker")


class Run(live.Round):
    """A round on a worker."""

    def __init__(self, worker: "Worker", *args, **kw):
        self.worker = worker
        super().__init__(*args, **kw)
        # Redis refused or lost what this round wrote (another worker writes it now, or Redis is away): stop here,
        # and let it be resumed from its checkpoint, rather than go on with a log nobody can read.
        self.memory.on_lost = lambda: None if self.abandoned else threading.Thread(
            target=self.worker._abandon, args=(self.id, True), daemon=True).start()

    def _publish(self):
        if self.abandoned or not hasattr(self, "labels"):       # not built yet, or not ours any more
            return
        try:
            summary = {**self.summary(), "person": sorted(self.persons)}
            if self.state == "paused":
                bus.pause(self.worker.name, self.id, {**summary, "paused": self.resting}, self.owner)
            else:
                bus.set_state(self.id, summary)
        except Exception:
            log.exception("couldn't tell Redis how round %s stands", self.id)

    def _tend_here(self):
        """The worker's heartbeat does it."""

    def _finish(self):
        try:
            super()._finish()
        finally:
            connections.close_all()             # this round's thread is done with the database: back to the pool
            if not self.abandoned and self.state != "paused":       # (a paused one is already let go)
                self._publish()
                try:
                    bus.release(self.worker.name, self.id)
                    bus.end(self.id)
                except Exception:
                    log.exception("couldn't let round %s go", self.id)


FINISHING_S = 15                            # how long a stopping worker waits for rounds that are saving


class Worker:
    def __init__(self, name: str | None = None, most: int | None = None):
        self.name = name or f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(3)}"
        self.most = most or settings.WORKER_ROUNDS
        self.rounds: dict[str, Run] = {}
        self.starting: set[str] = set()         # claimed, and being built on their own threads
        self.lock = threading.Lock()            # rounds join `rounds`, or go back, one at a time
        self.closing = threading.Event()
        self.heard = time.time()                # when Redis last renewed our leases

    # ---------------------------------------------------------------- the loop
    def run(self):
        log.info("worker %s: up to %s rounds at once", self.name, self.most)
        threading.Thread(target=self._beat, name="heartbeat", daemon=True).start()
        try:
            while not self.closing.is_set():
                self._reap()
                if len(self.rounds) + len(self.starting) >= self.most:
                    self.closing.wait(0.5)
                    continue
                try:
                    id = bus.claim(self.name)
                except Exception:
                    log.exception("couldn't reach Redis for the queue")
                    self.closing.wait(2)
                    continue
                if id:                          # built on its own thread, so the next can be claimed now
                    self.starting.add(id)
                    threading.Thread(target=self._take, args=(id,), name=f"start {id}", daemon=True).start()
        finally:
            self._hand_back()

    def close(self):
        self.closing.set()

    def _reap(self):
        for id, r in list(self.rounds.items()):
            if not r.thread.is_alive():
                self.rounds.pop(id, None)

    def _beat(self):
        """Renew the leases; give up rounds whose lease went to another worker; resume dead workers' rounds."""
        every = max(0.2, settings.LEASE_S / 3)
        while not self.closing.wait(every):
            ids = [id for id, r in list(self.rounds.items()) if r.state != "paused"] + list(self.starting)   # finished ones too, until they've saved and let go: else one could be
                                                # resumed elsewhere while its recording is still being made here
            try:
                for id in bus.renew(self.name, ids):
                    log.warning("round %s went to another worker: stopping it here", id)
                    self._abandon(id)
                self.heard = time.time()
                bus.watchdog()
                self._tend()
            except Exception:
                log.exception("couldn't reach Redis to renew leases")
                if time.time() - self.heard > settings.LEASE_S:      # they've lapsed: others have the rounds now
                    for id in ids:
                        self._abandon(id)

    def _tend(self):
        running = {id: r for id, r in list(self.rounds.items()) if not r.finished}
        seen = bus.seen(list(running))
        for id, r in running.items():
            if id in seen:
                r.saw()
            r.tend()

    def _abandon(self, id: str, hand_back: bool = False):
        r = self.rounds.pop(id, None)
        if r:
            r.abandon()
        if hand_back:                           # still ours: let another worker resume it now, not when the lease lapses
            try:
                bus.release(self.name, id, again=True)
            except Exception:
                log.exception("couldn't hand round %s back; it goes back when its lease lapses", id)

    def _hand_back(self):
        """Stopping: every round still running goes back in the queue, for another worker to resume now. Rounds that
        are over are given a few seconds to finish saving (their leases still renewed), so none is done twice."""
        with self.lock:
            rounds, self.rounds = dict(self.rounds), {}
        finishing = []
        for id, r in rounds.items():
            if r.finished:
                finishing.append(r)
                continue
            r.abandon()
            try:
                bus.release(self.name, id, again=True)
            except Exception:
                log.exception("couldn't hand round %s back: it goes back when its lease lapses", id)
        end = time.time() + FINISHING_S
        while (left := [r for r in finishing if r.thread.is_alive()]) and time.time() < end:
            try:
                bus.renew(self.name, [r.id for r in left])     # the heartbeat has stopped: keep them ours here
            except Exception:
                pass
            left[0].thread.join(min(1.0, max(0.0, end - time.time())))
        for r in finishing:
            if r.thread.is_alive():
                log.warning("round %s didn't finish saving in time; another worker will finish it", r.id)
        try:
            bus.leave(self.name)
        except Exception:
            pass
        log.info("worker %s stopped", self.name)

    # ---------------------------------------------------------------- one round
    def _take(self, id: str):
        try:
            self._build(id)
        finally:
            self.starting.discard(id)

    def _build(self, id: str):
        try:
            saved = memory.Memory(id).load()
            if saved is None or store.over(id):     # expired, or it ended while it waited
                bus.release(self.name, id)
                return
            setup = saved["setup"]
            r = Run(self, id, DebateIn(**setup["body"]), setup["cards"], setup["card_set"], saved if saved["events"] else None,
                    owner=setup.get("owner"))
        except Exception as e:
            log.exception("round %s can't run", id)
            self._fail(id, e)
            return
        with self.lock:
            if self.closing.is_set():           # stopping while it was built: straight back to the queue
                r.abandon()
                try:
                    bus.release(self.name, id, again=True)
                except Exception:
                    log.exception("couldn't hand round %s back: it goes back when its lease lapses", id)
                return
            self.rounds[id] = r
        r._publish()
        r.thread.start()
        threading.Thread(target=self._commands, args=(r,), name=f"commands {id}", daemon=True).start()

    def _fail(self, id: str, e: Exception):
        """A round that can't even begin here (a model no longer offered, say) ends, saying why."""
        try:
            m = memory.Memory(id)
            n = bus.client().xlen(bus.key("events", id))
            m.event({"seq": n, "event": "status", "at": round(time.time(), 3), "text": f"The round can't start: {e}"})
            m.event({"seq": n + 1, "event": "result", "at": round(time.time(), 3), "state": "error", "error": str(e),
                     "winner": None, "ballots": [], "metrics": None, "voice": None})
            bus.set_state(id, {"id": id, "state": "error"})
            m.forget()
            bus.release(self.name, id)
            bus.end(id)
        except Exception:
            log.exception("couldn't end round %s", id)

    def _commands(self, r: Run):
        """What pages send the round, in order, each taken once (a worker that resumes it starts after the last)."""
        at = bus.cmd_at(r.id)
        while not r.finished and not r.abandoned:
            try:
                got = bus.commands(r.id, at, 5000)
            except bus.redis_errors() as e:      # slow or away: the heartbeat decides whether the round is still ours
                log.warning("couldn't read round %s's commands (%s)", r.id, type(e).__name__)
                time.sleep(1)
                continue
            except Exception:
                log.exception("couldn't read round %s's commands", r.id)
                time.sleep(1)
                continue
            for mid, kind, data, audio in got:
                at = mid
                try:
                    apply(r, kind, data, audio)
                except (ValueError, live.TurnOver) as e:
                    log.info("round %s: %s refused: %s", r.id, kind, e)
                except Exception:
                    log.exception("round %s: %s failed", r.id, kind)
            if got and not r.abandoned:
                bus.set_cmd_at(r.id, at)


def apply(r: live.Round, kind: str, data: dict, audio: bytes | None):
    """One command from a page. Speech belongs to the turn it was sent in: a turn taken again after a worker stopped
    has a new number, and old audio is dropped."""
    def this_turn() -> bool:
        return bool(r.waiting) and r.waiting.get("turn_id") == data.get("turn_id")
    r.saw()
    if kind == "answer":
        r.answer(data["text"], data.get("turn_id"))
    elif kind == "mic":
        if this_turn():
            r.hear(audio or b"")
    elif kind == "mic_done":
        if this_turn():
            r.heard_all()
    elif kind == "played":
        r.played(int(data["n"]), data.get("ago", 0.0), data.get("before", []))
    elif kind == "sound":
        r.sound(data["page"], bool(data["on"]))
    elif kind == "stop":
        r.stop()
    else:
        raise ValueError(f"no command {kind!r}")
