"""Rounds as they happen. Everything live is in Redis; what is finished is in the record (store.py).

  clock:<id>, due         each round's clock, and when its running time is up (clock.py)
  queue                   the computer's turns and ballots, waiting for a worker
  busy:<job>              a worker has this job; it lapses in seconds if that worker dies, and another takes it
  live:<id>               the speech a model is writing, encrypted under the debate's own key
  ver:<id>                goes up at every change, which is what an open page waits on
  here:<id>:<who>         someone has the round open now; alone:<id>:<who>, since when they have waited by themselves
  unmet, came:<id>:<who>  when a tournament match must have started by, and who has turned up for it
  beat                    when the clock was last watched: time no server was running is given back, not charged
  session:, nonce:, hits: sign-ins and limits

Several server processes may share one Redis and one database.
"""
import json
import logging
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import redis

from . import cards as C
from . import computer, rules
from .clock import Clock, speech_left, spent
from .store import Store

log = logging.getLogger("arena")
GRACE = 4000            # ms after a speech's time for what was written to arrive
NO_SHOW = 600           # seconds one debater waits for the other before they may claim the round
JUDGE_WAIT = 300        # seconds before an absent judge may be replaced
WORKERS = 2


def own_redis(folder: Path) -> tuple[subprocess.Popen, str]:
    """A Redis of the arena's own, reachable only through a socket file, its data beside the database."""
    if not shutil.which("redis-server"):
        raise SystemExit("The arena keeps live rounds in Redis. Install it (brew install redis), or set ARENA_REDIS_URL.")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    sock = Path(tempfile.mkdtemp(prefix="arena-")) / "redis.sock"       # a short path: sockets allow about 100 characters
    p = subprocess.Popen(["redis-server", "--port", "0", "--unixsocket", str(sock), "--unixsocketperm", "700", "--dir", str(folder),
                          "--appendonly", "yes", "--save", ""], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"unix://{sock}"
    for _ in range(100):
        try:
            redis.Redis.from_url(url).ping()
            return p, url
        except redis.exceptions.RedisError:
            if p.poll() is not None:
                break
            time.sleep(0.05)
    p.kill()
    raise SystemExit("Redis didn't start.")


class Live:
    def __init__(self, store: Store, url: str, prefix: str = "arena:"):
        self.store, self.url, self.p = store, url, prefix
        self.r = redis.Redis.from_url(url)
        self.clock = Clock(self.r, prefix)
        self.stopping, self.mine, self.me = False, set(), secrets.token_hex(8)

    # ------------------------------------------------------------ a round's clock, kept in step with its record

    def changed(self, n: str) -> None:
        self.r.incr(f"{self.p}ver:{n}")
        self.r.expire(f"{self.p}ver:{n}", 7 * 86400)

    def kick(self, n: str) -> None:
        """Bring the clock and the queue in line with the record. Safe at any time, from any server, any number of times."""
        st = self.store.state(n)
        if "entrants" in st:
            if st["stage"] == "closed" or (st["stage"] == "round" and any(self._matters(n, m) for m in rules.playable(st))):
                self._push(f"{n}:{st['seq']}")
            return
        if st["stage"] == "round":
            due, c = st["due"], self.clock.get(n)
            turn = rules.clock_turn(due, st["format"])
            if not c:
                if st["tournament"] and self.store.state(st["tournament"])["stage"] == "stopped":
                    self._void(n, rules.STOPPED)
                    return
                if not all(rules.is_computer(p) or self.r.exists(f"{self.p}here:{n}:{p}") for p in st["players"].values()):
                    if st["tournament"]:
                        self._unmet(n, st)
                    return                      # it starts when both debaters are in the room
                c = self.clock.open(n, turn, rules.FORMATS[st["format"]].prep * 1000, *self._used(st, due))
                self.r.zrem(f"{self.p}unmet", n)
                self.changed(n)
            elif c["turn"] < due["slot"]:
                c = self.clock.next(n, turn)
                self.changed(n)
            if rules.is_computer(due["who"]):
                self._push(f"{n}:{st['seq']}")
        elif st["stage"] == "judging":
            self.clock.stop(n)
            if rules.is_computer(st["judge"]):
                self._push(f"{n}:{st['seq']}")
        elif st["stage"] in ("complete", "void", "invalid"):
            self.clock.drop(n)
            self.r.zrem(f"{self.p}unmet", n)
            self.r.delete(f"{self.p}live:{n}", f"{self.p}trouble:{n}")
            if st.get("tournament"):
                self.kick(st["tournament"])

    def _unmet(self, n: str, st: dict) -> None:
        """A tournament can't wait for ever. A match that hasn't started ten minutes after it opened goes to whoever is
        there then. If neither is, it goes to the one who came for it. If nobody did, both are out. If both did, and both
        left again, the whole tournament stops there."""
        now = self.clock.now()
        self.r.zadd(f"{self.p}unmet", {n: now + NO_SHOW * 1000}, nx=True)
        if now < (self.meet_by(n) or 0):
            return
        there, came = ([s for s in rules.SIDES if self.r.exists(f"{self.p}{what}:{n}:{st['players'][s]}")] for what in ("here", "came"))
        if len(there) == 2:
            return                                  # the second came just now: the next look starts the round
        came = there or came
        try:
            if len(came) == 1:
                self.store.server_event(n, "forfeit", {"side": rules.other(came[0]), "why": "absent"})
            else:
                self.store.server_event(n, "void", {"why": rules.MISSED if came else rules.NOBODY})
        except rules.Broken:
            pass                                    # it was claimed, or resigned, just now
        self.kick(n)
        self.changed(n)

    def _void(self, n: str, why: str) -> None:
        try:
            self.store.server_event(n, "void", {"why": why})
        except rules.Broken:
            pass
        self.kick(n)
        self.changed(n)

    def meet_by(self, n: str) -> int | None:
        """When a tournament match that hasn't started will be decided without being played, in milliseconds."""
        by = self.r.zscore(f"{self.p}unmet", n)
        return int(by) if by else None

    def _matters(self, n: str, match: dict) -> bool:
        """A match with something to do: no debate yet, or one that decided it. One that can't be finished waits for a rematch."""
        d = rules.debate_of(n, match)
        r = self.store.one("SELECT active FROM logs WHERE id=?", d)
        return not r or (not r["active"] and bool(self.store._verdict(d)))

    @staticmethod
    def _used(st: dict, due: dict) -> tuple[dict, int]:
        """What the record says was spent: where a clock that Redis lost picks up."""
        slots = rules.FORMATS[st["format"]].slots
        prep = {s: sum(t["clock"]["prep"] for t in st["turns"] if t["side"] == s) for s in rules.SIDES}
        return prep, sum(t["clock"]["speech"] for t in st["turns"] if slots[t["slot"]].block == due["block"])

    def taken(self, n: str, st: dict) -> dict:
        """The prep and speech time of the turn being given now, for its record. Refuses one that comes too late."""
        c = self.clock.tick(n)
        rules.need(c and c["turn"] == st["due"]["slot"] and c.get("running"), "the round hasn't started")
        now = self.clock.now()
        rules.need(speech_left(c, now) > -GRACE, "time was up")
        prep, used = self._used(st, st["due"])
        s, side = spent(c, now), st["due"]["side"]
        return {"prep": max(0, int(s[side] - prep[side])), "speech": max(0, int(s["speech"] - used))}

    def here(self, n: str, who: str, st: dict) -> None:
        """Someone has the round open. The last debater to arrive starts it."""
        if st["stage"] != "round" or who not in st["players"].values():
            return
        self.r.set(f"{self.p}here:{n}:{who}", 1, ex=15)
        if st["tournament"]:
            self.r.set(f"{self.p}came:{n}:{who}", 1, ex=30 * 86400)
        if self.clock.get(n):
            return
        self.kick(n)
        if not self.clock.get(n):
            alone = f"{self.p}alone:{n}:{who}"
            self.r.set(alone, int(time.time()), nx=True)
            self.r.expire(alone, 20)

    def waited(self, n: str, who: str) -> int:
        since = self.r.get(f"{self.p}alone:{n}:{who}")
        return int(time.time()) - int(since) if since and not self.clock.get(n) else 0

    # ------------------------------------------------------------ what a page follows

    def version(self, n: str) -> int:
        return int(self.r.get(f"{self.p}ver:{n}") or 0)

    def view(self, n: str) -> dict:
        c, text, why = self.clock.get(n), self.r.get(f"{self.p}live:{n}"), self.r.get(f"{self.p}trouble:{n}")
        return {"version": self.version(n), "now": self.clock.now(), "clock": c, "writing": self.store.unsealed(n, text) if text else None,
                "trouble": why.decode() if why else None}

    # ------------------------------------------------------------ time running out

    def watch(self) -> None:
        """One pass of the clock: call what is over. Any server may do it, one at a time."""
        now = self.clock.now()
        last = self.r.set(f"{self.p}beat", now, get=True)
        rounds = [x.decode() for x in self.r.zrange(self.clock.due, 0, -1)]
        if last and now - int(last) > 5000:
            for n in rounds:
                self.clock.shift(n, now - int(last))
                self.changed(n)
            for n in self.r.zrange(f"{self.p}unmet", 0, -1):
                # Pages need a moment to say they are there again, or a wait that ends now would count them as gone.
                self.r.zadd(f"{self.p}unmet", {n: max(int(self.r.zscore(f"{self.p}unmet", n) or 0) + now - int(last), now + 30_000)}, xx=True)
        for n in self.clock.ripe():
            before, c = self.clock.get(n), self.clock.tick(n)
            if not c or not c.get("running"):
                continue
            if before["running"]["what"] != "speech":
                self.changed(n)                     # prep ran out, and the speech began by itself
            over = -speech_left(c, self.clock.now())
            if over < (0 if c["exchange"] else GRACE):
                continue
            try:
                st = self.store.state(n)
                if st["stage"] != "round" or st["due"]["slot"] != c["turn"]:
                    pass                            # it was given in time
                elif c["exchange"]:
                    self.store.server_event(n, "next", {"block": c["block"]})
                elif rules.is_computer(st["due"]["who"]) and (why := self.r.get(f"{self.p}trouble:{n}")):
                    # The model is down, not slow. That is the arena's fault, so it is nobody's win.
                    self.store.server_event(n, "void", {"why": why.decode()})
                else:
                    self.store.server_event(n, "forfeit", {"side": c["side"], "why": "time"})
            except rules.Broken:
                pass
            self.kick(n)
            self.changed(n)

    # ------------------------------------------------------------ the computer's work

    def _push(self, job: str) -> None:
        if not self.r.exists(f"{self.p}busy:{job}") and self.r.set(f"{self.p}queued:{job}", 1, nx=True, ex=10):
            self.r.lpush(f"{self.p}queue", job)

    def work(self, wait: float = 1) -> bool:
        """Do one job from the queue. False if there was none."""
        got = self.r.brpop([f"{self.p}queue"], timeout=wait)
        if not got:
            return False
        job = got[1].decode()
        busy, (n, seq) = f"{self.p}busy:{job}", job.split(":")
        if not self.r.set(busy, self.me, nx=True, px=6000):
            return True
        self.mine.add(busy)
        try:
            st = self.store.state(n)
            if st.get("seq") == int(seq):
                self._tournament(n, st) if "entrants" in st else self._computer(n, st)
                self.r.delete(f"{self.p}trouble:{n}")
        except rules.Broken:
            pass                                    # the round moved on while the computer was thinking
        except computer.OutOfTime:
            time.sleep(1)                           # the clock will call it
        except computer.NoAnswer as x:
            self.r.set(f"{self.p}trouble:{n}", str(x), ex=60)
            self.changed(n)
            time.sleep(1)
        except Exception:
            log.exception("job")
            self.r.set(f"{self.p}trouble:{n}", "something went wrong on the server", ex=60)
            time.sleep(1)
        finally:
            self.mine.discard(busy)
            self.r.delete(busy, f"{self.p}queued:{job}", f"{self.p}live:{n}")
        self.kick(n)
        self.changed(n)
        return True

    def _computer(self, n: str, st: dict) -> None:
        s = self.store
        if st["stage"] == "judging" and rules.is_computer(st["judge"]):
            read = {x["read"] for t in st["turns"] for x in t["segments"] if "read" in x}
            s.server_event(n, "ballot", computer.judge(st, {i: s.card(i) for i in read}), by=st["judge"])
            return
        if st["stage"] != "round" or not rules.is_computer(st["due"]["who"]):
            return
        who, slot, shown = st["due"]["who"], st["due"]["slot"], [0.0]

        def left() -> float:
            c = self.clock.get(n)
            if self.stopping or not c or c["turn"] != slot:
                return 0
            now = self.clock.now()
            prep = 0 if c["exchange"] or (c.get("running") or {}).get("what") == "speech" else max(0, c["prep_ms"] - spent(c, now)[c["side"]])
            return (prep + speech_left(c, now)) / 1000

        def heard(text: str) -> None:
            if not shown[0]:
                self.clock.begin(n, slot)           # the first word: its thinking was prep, and that ends here
            if time.time() - shown[0] > 0.3:
                shown[0] = time.time()
                self.r.set(f"{self.p}live:{n}", s.sealed(n, text), ex=60)
                self.changed(n)

        library = s.usable(st["topic"])
        segments = computer.speak(st, who, library, heard, left)
        C.check_segments(segments, library.get)
        self.clock.begin(n, slot)
        s.server_event(n, "turn", {"slot": slot, "segments": segments}, by=who, clock=self.taken(n, st))

    def _tournament(self, n: str, st: dict) -> None:
        s = self.store
        if st["stage"] == "closed":
            # The seed is the hash of the block that sealed the close, which nobody knew when they entered or closed.
            r = s.one("SELECT b.height, b.hash FROM events e JOIN blocks b ON b.height=e.height WHERE e.log=? AND e.seq=?", n, st["seq"] - 1)
            s.server_event(n, "draw", {"seed": r["hash"], "height": r["height"]})
            return
        for m in rules.playable(st) if st["stage"] == "round" else []:
            d = rules.debate_of(n, m)
            if not s.one("SELECT 1 FROM logs WHERE id=?", d):
                s.server_event(d, "create", {"topic": st["topic"], "motion": st["motion"], "format": st["format"], "tournament": n,
                                             "players": {"pro": m["a"], "con": m["b"]},
                                             "judge": st["organizer"] if st["judge"] == "organizer" else f"computer:{computer.MODEL}"}, kind="debate", tournament=n)
            elif got := s._verdict(d):
                body = {"match": m["id"], "debate": d, "ended": got["ended"]}
                if got["missed"]:
                    s.server_event(n, "stop", body)
                    return                      # matches under way may finish, but nothing more counts
                s.server_event(n, "result", {**body, "winner": got["winner"], **({} if got["winner"] else {"unplayed": True})})

    # ------------------------------------------------------------ threads

    def sweep(self) -> None:
        for r in self.store.all("SELECT id FROM logs WHERE active=1"):
            self.kick(r["id"])

    def _loop(self, step, pause: float) -> None:
        while not self.stopping:
            try:
                step()
            except redis.exceptions.RedisError as x:
                log.warning("Redis: %s", x)
                time.sleep(1)
            except Exception:
                log.exception("live")
                time.sleep(1)
            time.sleep(pause)

    def _hold(self) -> None:
        for busy in list(self.mine):
            self.r.pexpire(busy, 6000)
        if self.r.set(f"{self.p}watcher", self.me, nx=True, px=2000) or self.r.get(f"{self.p}watcher") == self.me.encode():
            self.r.pexpire(f"{self.p}watcher", 2000)
            self.watch()

    def start(self) -> None:
        for step, pause in ((self._hold, 0.25), (self.sweep, 3), *[(self.work, 0)] * WORKERS):
            threading.Thread(target=self._loop, args=(step, pause), daemon=True).start()

    # ------------------------------------------------------------ sign-ins and limits

    def limit(self, what: str, who: str, most: int, window: int) -> bool:
        """Count one try. False when there have been too many in this window."""
        key = f"{self.p}hits:{what}:{who}:{int(time.time()) // window}"
        n = self.r.incr(key)
        self.r.expire(key, window + 5)
        return n <= most

    def nonce(self) -> str:
        n = secrets.token_urlsafe(24)
        self.r.set(f"{self.p}nonce:{n}", 1, ex=120)
        return n

    def spend_nonce(self, n: str) -> bool:
        return bool(self.r.delete(f"{self.p}nonce:{n}"))

    def sign_in(self, token_hash: str, handle: str, seconds: int) -> None:
        self.r.set(f"{self.p}session:{token_hash}", handle, ex=seconds)

    def who(self, token_hash: str) -> str | None:
        got = self.r.get(f"{self.p}session:{token_hash}")
        return got.decode() if got else None
