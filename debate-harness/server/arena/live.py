"""Live rounds: a debate running on this server while a browser follows it, hears it and takes its turns.

A round runs on its own thread (debate_harness.Debate, streamed). Everything it does becomes an event in the round's
log, numbered from 0: a turn starting, each sentence as it is written, the audio of each sentence, a finished turn
with its checked quotes, a person's turn coming up, the result. Browsers follow the log (GET …/events, a stream of
server-sent events that can resume from any number), so a reload or a second tab picks up where it left off, the
way Scythe's live rounds wait on the service for the next change.

A person's turn blocks the round's thread until the browser answers: typed (POST …/answer), or spoken, as audio
sent in short pieces (POST …/mic) that Whisper turns into text phrase by phrase while they talk. Models' turns are
voiced here by Kokoro, a sentence at a time, and played by the browser, which says when each sentence starts
(POST …/played): that is how the round measures how long listeners waited in silence.

One round runs at a time: the models and voices share one GPU. A server whose models are hosted may run a few
(DEBATE_ROUNDS_HERE).

A round that costs money (hosted models, a hosted voice), or that runs on a worker, is careful with it. It keeps a
ledger of what it spends (ledger.py) and ends or pauses at a limit. It pauses when no page has followed it for a minute
(DEBATE_AWAY_S) or a person's turn stays open too long (DEBATE_TURN_MINUTES), and is resumed as a round cut off is.
Models write only one turn ahead of what is being heard (DEBATE_PACE). And with a voice that is paid for, what nobody
would hear isn't voiced: the models' turns while the page is muted, and a person's typed turn. The recording has a few
quiet seconds there, with the words as a caption.

With Redis running, a round is also copied there as it goes (memory.py), so one cut off by the server stopping can be
resumed: the finished turns stand, and the turn under way is taken again.
"""
from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from typing import Any

import numpy as np

from django.conf import settings

from debate_harness import Cancelled, Debate, evidence
from debate_harness.formats import FORMATS
from debate_harness import speech
from debate_harness.voice import RATE, BETWEEN_TURNS, person_audio, save_recording, speakable, wav_bytes

from accounts import limits

from . import hosted, ledger, memory, store

log = logging.getLogger("arena.live")

LOCAL_MODELS: dict[str, Any] = {}      # model specs this server allows besides Ollama's (tests put fakes here)
SYNTH = None                           # text, seat -> audio pieces; settings.TTS's voice when None
EAR = None                             # () -> an Ear; settings.STT's when None
_rounds: dict[str, "Round"] = {}
_lock = threading.Lock()                # starting rounds
_loading = threading.Lock()             # loading the voice and Whisper (once each)
_voices: dict[str, Any] = {}
FEED_S = 15                            # a page's feed says something at least this often (beat())
FOLLOW_UP_S = 15                       # how long after a turn should have been heard to go on without word that it was
SPEAKING, READING = 2.5, 4.0           # words a second, heard and read


class TurnOver(Exception):
    """An answer for a turn already answered, or no longer open: sent twice, or from a second page."""


class Busy(Exception):
    def __init__(self, id: str):
        super().__init__(f"a round is already running: {id}")
        self.id = id


def current() -> "Round | None":
    return next((r for r in _rounds.values() if not r.finished), None)


def _room() -> None:
    """Refuse another round while as many run here as may."""
    running = [r for r in _rounds.values() if not r.finished]
    if len(running) >= settings.ROUNDS_HERE:
        raise Busy(running[0].id)


def discard(id: str) -> bool:
    """Stop a round if it runs here, and drop what this process keeps of it. False if it hasn't stopped yet."""
    r = get(id)
    if r and not r.finished:
        r.stop()
        r.thread.join(10)
        if r.thread.is_alive():
            return False
    memory.Memory(id).forget()
    _rounds.pop(id, None)
    return True


def get(id: str) -> "Round | None":
    return _rounds.get(id)


def start(body, cards: list[dict], card_set: str | None, owner: int | None = None) -> "Round":
    with _lock:
        _room()
        r = _keep(Round(store.new_id(body.motion), body, cards, card_set, owner=owner))
        r.memory.begin({"body": body.dict(), "cards": cards, "card_set": card_set, "owner": owner})
    r.thread.start()
    return r


def resume(id: str) -> "Round":
    """Pick up a round the server stopped in the middle of, from what Redis kept of it."""
    from .schemas import DebateIn
    store.check(id)                                 # only ids this server makes
    with _lock:
        _room()
        saved = None if store.over(id) else memory.Memory(id).load()
        if saved is None:
            raise store.NotFound(id)
        setup = saved["setup"]
        r = _keep(Round(id, DebateIn(**setup["body"]), setup["cards"], setup["card_set"], saved, owner=setup.get("owner")))
    r.thread.start()
    return r


def unfinished() -> list[dict]:
    """Rounds that can be resumed: kept in Redis, and not running here."""
    out = []
    for x in memory.unfinished():
        if (r := get(x["id"])) and not r.finished:
            continue
        if store.over(x["id"]):                     # it ended while Redis was away, so its copy stayed behind
            memory.Memory(x["id"]).forget()
        else:
            out.append(x)
    return out


def _keep(r: "Round") -> "Round":
    _rounds[r.id] = r
    for old in [k for k, x in _rounds.items() if x.finished][:-5]:      # keep a few finished ones to replay
        _rounds.pop(old, None)
    return r


PRICES: dict[str, tuple] = {}          # what the LOCAL_MODELS cost: nothing, unless a test says otherwise


def price(name: str, judge: bool = False) -> tuple[float, float, float]:
    return PRICES.get(name) or hosted.price(name, judge)


def beat() -> float:
    """How often a page's feed shows that the page is still there: a few times in the time a round waits for one."""
    return min(FEED_S, settings.AWAY_S / 4) if settings.AWAY_S else FEED_S


def resolve_spec(spec: str, judge: bool = False, round_id: str | None = None):
    """A seat's model from a request: a person, a hosted model by its name (hosted.py), this server's local model, or
    one it was given (tests, demo). Never a client, a command, a module path or a URL of the request's choosing:
    those are for the command line and the server's own settings, not for a web request."""
    if spec == "human":
        return spec
    if spec in LOCAL_MODELS:
        return LOCAL_MODELS[spec]
    if spec in (hosted.judges() if judge else hosted.debaters()):
        return hosted.model(spec, judge, round_id)
    if settings.MODEL and spec == settings.MODEL:
        from .routers.catalog import ollama_models
        found, error = ollama_models()
        if spec in found:
            return local_model()
        raise ValueError(error or f"Ollama doesn't have {spec}: pull it first")
    offered = [*hosted.debaters(), *([settings.MODEL] if settings.MODEL else [])]
    raise ValueError(f"no model {spec!r}" + (f" to judge" if judge else "") + (f": this server offers {', '.join(offered)}" if offered else ""))


_warming = threading.Lock()


def warm(body, cards: list[dict]) -> bool:
    """Read a round's first prompt into the model's cache in the background (see Debate.warm)."""
    if current() or not _warming.acquire(blocking=False):
        return False
    try:
        d = Debate([resolve_spec(s) for s in body.pro], [resolve_spec(s) for s in body.con], [resolve_spec(s, True) for s in body.judges],
                   body.format, first=body.first, cards=cards, retrieve=body.per_turn)
    except Exception:
        _warming.release()
        raise

    def run():
        try:
            log.info("warmed %s", d.warm(body.motion))
        finally:
            _warming.release()
    threading.Thread(target=run, name="warm", daemon=True).start()
    return True


def local_model(**options):
    """A new client for the local model (each seat its own, so stopping a round can hang up on each), kept loaded."""
    from debate_harness.models import resolve
    m = resolve(settings.MODEL)
    return m.model_copy(update={"keep_alive": settings.KEEP_ALIVE, **options})


def load_model():
    """Have Ollama load the model now (one token), so the first round doesn't wait the seconds that takes."""
    if (settings.MODEL or "").startswith("ollama:"):
        local_model(num_predict=1).invoke("Say OK.")


def synth(speed: float):
    """The voice for a round. Kokoro is loaded once and shared (one GPU); a hosted voice is made per round."""
    if SYNTH:
        return SYNTH
    if settings.TTS != "local":
        return speech.synth(settings.TTS, speed)
    with _loading:
        if "kokoro" not in _voices:
            k = speech.synth("local")
            with k.lock:
                list(k("Ready.", ""))           # Kokoro's text front end loads on its first sentence
            _voices["kokoro"] = k
    k = _voices["kokoro"]
    k.speed = speed
    return k


def ear():
    """The ear for a round: Whisper is loaded once and shared; a hosted one is made per round."""
    if EAR:
        return EAR()
    if settings.STT != "local":
        return speech.ear(settings.STT)
    with _loading:
        if "ear" not in _voices:
            _voices["ear"] = speech.ear("local")
    return _voices["ear"]


def allowed(segment) -> int:
    """How long one part of a round may take, in seconds, at a speaking pace: its words, or all its questions and answers."""
    words = getattr(segment, "words", None) or segment.exchanges * (segment.question_words + segment.answer_words)
    return round(words / SPEAKING)


def card_view(c: dict) -> dict:
    return {k: c.get(k) for k in ("id", "title", "cite", "url", "text")}


def utf16(text: str, i: int) -> int:
    return len(text[:i].encode("utf-16-le")) // 2


def public(e: dict) -> dict:
    """A turn as a browser gets it: quote positions in UTF-16, as JavaScript counts, and no per-token map (it's in
    the saved round)."""
    e = {k: v for k, v in e.items() if k != "token_map"}
    if e.get("quotes"):
        e["quotes"] = [{**q, "start16": utf16(e["text"], q["start"]), "end16": utf16(e["text"], q["end"])} for q in e["quotes"]]
    return e


class Round:
    def __init__(self, id: str, body, cards: list[dict], card_set: str | None, saved: dict | None = None, owner: int | None = None):
        self.id, self.body, self.cards, self.card_set, self.owner = id, body, cards, card_set, owner
        # What the round has used of what it may (quotas.py): the models' tokens, the voice's characters, and the
        # seconds of a person's speech written down. Those limits apply only with accounts; the ledger's always do.
        self.usage = {"tokens": 0, "voice_chars": 0, "listen_s": 0.0}
        self.ledger = ledger.Ledger(id, owner, self._prices(body))
        self.capped: set[str] = set()
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self._state = "starting"            # starting, loading, running, waiting (for a person), done, stopped, error
        self._waiting: dict | None = None
        self.stopping = False
        self.abandoned = False              # handed to another worker (worker.py): this copy stops without a word
        self.resting: str | None = None     # why the round is pausing (rest())
        self.seen_at = time.time()          # when a page last showed it was following
        self.pages = {"": body.sound}       # whether each page that has said so plays sound; "" is the one that started it
        self.ahead: dict | None = None      # the last turn a model finished: when it should have begun to be heard
        self.play_end = 0.0                 # when all that is finished should have been heard (or read)
        self.turn_opened = self.mic_at = 0.0
        self.took = 0.0                     # how long the last person's turn was open
        self.now: str | None = None         # the turn being taken
        self.result: dict | None = None
        self.answers: queue.Queue = queue.Queue()
        self.mic: queue.Queue | None = None
        self.spoken: list[np.ndarray] = []      # the person's microphone this turn, for the recording
        self.listener = None
        self.speak = body.speak
        self.persons = {side for side in ("pro", "con") if "human" in getattr(body, side)}
        self.listen = body.listen and bool(self.persons)
        pro = [resolve_spec(s, round_id=id) for s in body.pro]
        con = [resolve_spec(s, round_id=id) for s in body.con]
        judges = [resolve_spec(s, True, id) for s in body.judges]
        self.memory = memory.Memory(id, on_lost=lambda: self.emit("status", text="Redis stopped, so this round can't be resumed if the server stops too."))
        self.debate = Debate(pro, con, judges, body.format, first=body.first, on_human=self._person, cards=cards, live=True,
                             retrieve=body.per_turn, checkpointer=self.memory.saver, token_map=False,
                             on_usage=self.ledger.model, on_model=self._before_model)
        self.by_id = {c["id"]: c for c in cards}
        self.sections: set[str] = set()
        self.labels = dict(self.debate.labels)
        # Speech: sentences to voice, in order; what each became; when each was heard.
        self.to_say: queue.Queue = queue.Queue()
        self.n = 0
        self.parts: dict[int, dict] = {}
        self.turns: dict[str, dict] = {}
        self.gaps: list[dict] = []
        self.last_end: float | None = None
        self.synth_s = 0.0
        self.resumed = saved is not None
        self.config = {"configurable": {"thread_id": memory.thread(id)}}
        if saved:
            self._recall(saved)
        self.thread = threading.Thread(target=self._run, name=f"round {id}", daemon=True)

    @staticmethod
    def _prices(body) -> dict[str, tuple[str, tuple]]:
        """Each seat's model, by the name the round was started with, and its price."""
        size = FORMATS[body.format].team_size
        seats = {f"{side.upper()} {n}": name for side in ("pro", "con")
                 for n, name in enumerate(getattr(body, side) * (size if len(getattr(body, side)) == 1 else 1), 1)}
        return {**{seat: (name, price(name)) for seat, name in seats.items()},
                **{f"judge {k}": (name, price(name, True)) for k, name in enumerate(body.judges, 1)}}

    @property
    def paid(self) -> bool:
        """Whether going on costs money."""
        return self.ledger.paid or bool(self.speak and self.ledger.voice_price) or bool(self.listen and self.ledger.ear_price)

    @property
    def careful(self) -> bool:
        """Whether this round pauses when nobody follows it, and writes no further ahead than it must."""
        return self.paid or settings.RUN_ROUNDS == "workers"

    @property
    def hearing(self) -> bool:
        """Whether sentences are voiced. A free voice always speaks: the recording then has every word."""
        return self.speak and (not self.ledger.voice_price or any(self.pages.values()))

    def _recall(self, saved: dict):
        """Take up what Redis kept. The debate's own checkpoint decides which turns are finished; sentences spoken in
        the turn that was cut off are dropped, since it is taken again."""
        self.events = saved["events"]
        self.begun = self.memory.saver.load(memory.thread(self.id))     # False: stopped before the first turn began
        values = self.debate.graph.get_state(self.config).values if self.begun else {}
        items = sum(len(values.get(k) or []) for k in ("transcript", "notes", "ballots"))
        last = max(saved["said"], default=-1) + 1
        at = saved["settled"].get(items) or {"n": last if items else 0, "timing": {}}
        self.n = last                               # new sentences never take an old one's number
        self.parts = {n: p for n, p in saved["parts"].items() if n < at["n"] and (p.get("silent") or store.has_sentence(self.id, n))}
        timing = at["timing"]
        self.turns, self.gaps, self.synth_s = timing.get("turns", {}), timing.get("gaps", []), timing.get("synth_s", 0.0)
        self.sections = set(timing.get("sections", []))
        self.usage.update({k: v for k, v in timing.get("usage", {}).items() if k in self.usage})
        self.ledger.restore(timing.get("usage", {}).get("spend"))
        if self.speak:
            for n, w in sorted(saved["said"].items()):      # of a finished turn, but not voiced in time
                if n < at["n"] and n not in self.parts:
                    self.to_say.put((n, w["id"], w["seat"], w["text"], None, w["person"]))

    # ---------------------------------------------------------------- the log
    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str):
        self._state = value
        self._publish()

    @property
    def waiting(self) -> dict | None:
        """The person's turn that's open, if one is: its your_turn event, and whether it has been answered."""
        return self._waiting

    @waiting.setter
    def waiting(self, value: dict | None):
        self._waiting = value
        self._publish()

    def _publish(self):
        """The state or the open turn changed. A worker tells the web servers (worker.py); here, they can see."""

    @property
    def finished(self) -> bool:
        """Not running here any more: over, or paused."""
        return self.state in ("done", "stopped", "error", "paused")

    def emit(self, event: str, **data):
        with self.cond:
            e = {"seq": len(self.events), "event": event, "at": round(time.time(), 3), **data}
            self.events.append(e)
            self.memory.event(e)
            self.cond.notify_all()

    def after(self, seq: int, timeout: float) -> list[dict]:
        """Events from number `seq` on, waiting up to `timeout` seconds for one if there are none yet."""
        with self.cond:
            self.cond.wait_for(lambda: len(self.events) > seq or self.finished, timeout)
            return self.events[seq:]

    def summary(self) -> dict:
        return {"id": self.id, "motion": self.body.motion, "format": self.body.format, "state": self.state,
                "seats": self.labels, "waiting": self.waiting, "events": len(self.events), "owner": self.owner}

    # ---------------------------------------------------------------- the round
    def _run(self):
        gen = None
        try:
            self.state = "loading"
            resuming = self.resumed and self.begun
            self.emit("status", text="Picking up where the round stopped…" if resuming else
                      "Loading the models" + (" and voices" if self.speak or self.listen else "") + "…")
            warming = threading.Thread(target=self._reload if resuming else self.debate.warm, args=() if resuming else (self.body.motion,), daemon=True)
            warming.start()                         # the model reads the rules and cards while the voices load
            if self.speak:
                self.synth = synth(self.body.voice_speed)
                threading.Thread(target=self._voice, name=f"voice {self.id}", daemon=True).start()
            if self.listen:
                self.listener = ear()
                self.listener.hint = f"{self.body.motion}. " + ", ".join(f"card {c['id']}" for c in self.cards[:8])
            warming.join()
            if self.stopping or self.resting:
                return
            self.state = "running"
            self.memory.pause(None)
            self._tend_here()
            gen = self.debate.stream(None if resuming else {"motion": self.body.motion}, self.config)
            for kind, x in gen:
                if self.stopping:
                    break
                self._event(kind, x)
        except Cancelled:
            pass
        except Exception as e:                      # the round ends; what was said is kept
            log.exception("round %s failed", self.id)
            if self.result is not None:
                self.result["error"] = self.result.get("error") or f"{type(e).__name__}: {e}"
            self.emit("status", text=f"The round stopped: {type(e).__name__}: {e}")
        finally:
            if gen is not None:
                gen.close()
            self._finish()

    def _reload(self):
        """A resumed round's model, loaded while the voices are. Only a head start, so a failure waits for its turn."""
        if settings.MODEL in [*self.body.pro, *self.body.con, *self.body.judges]:
            try:
                load_model()
            except Exception:
                log.exception("loading %s ahead of time failed", settings.MODEL)

    def _event(self, kind: str, x: Any):
        if kind == "start":
            self.result = x
            x.update(id=self.id, card_set=self.card_set, person=sorted(self.persons), started=self.events[0]["at"])
            fmt = FORMATS[self.body.format]
            again = {"items": [public(e) for e in x["transcript"] + x["ballots"]] + [n for n in x["notes"] if self._may_see(n)]} if self.resumed else {}
            self.emit("resumed" if self.resumed else "start", **again, motion=x["motion"], format=fmt.name, format_title=fmt.title, seats=x["seats"],
                      first=x["first"], person=sorted(self.persons), speak=self.speak, listen=self.listen,
                      card_set=self.card_set, per_turn=self.debate.retrieve, pool=len(self.cards),
                      cards=[] if self.debate.retrieve else [card_view(c) for c in self.cards])
        elif kind == "status":
            self.emit("status", text=x)
        elif kind == "say":
            if x["event"] == "turn":
                self.now = x["id"]
                self.turns.setdefault(x["id"], {"seat": x["seat"], "started": time.time(), "first_sound": None})
                self.emit("turn", **{k: v for k, v in x.items() if k != "event"})
                self._announce(x)
            elif x["event"] == "cards":
                self.emit("cards", id=x["id"], seat=x["seat"], cards=[card_view(self.by_id[i]) for i in x["cards"]])
            elif x["event"] == "say":
                n = self._say(x["text"], x["seat"], x["id"]) if self.speak else None
                self.emit("say", id=x["id"], seat=x["seat"], text=x["text"], n=n)
            else:
                self.emit("done", id=x["id"], seat=x["seat"])
        elif kind == "result":
            self.result = x
        else:                                       # a finished turn, note or ballot
            if kind != "note" or self._may_see(x):
                self.emit("item", kind=kind, item=public(x))
            if kind == "ballot" and self.speak and x.get("winner"):
                self._say(f"{x['judge'].split(':')[-1]} votes {x['winner'].upper()}. {x.get('reason', '')}", "", "verdict")
            if kind in ("speech", "question", "answer"):
                x["limit_s"] = allowed(FORMATS[self.body.format].segments[x["segment"]])
                if self.labels.get(x["seat"]) == "human":
                    x["open_s"] = round(self.took, 1)
                self._written(x)
            self.ledger.flush()
            self.result["usage"] = self._used()
            store.save(self.result, owner=self.owner)   # after every turn, so stopping early loses nothing
            self.memory.settled(sum(len(self.result[k]) for k in ("transcript", "notes", "ballots")), self.n,
                                {"turns": self.turns, "gaps": self.gaps, "synth_s": self.synth_s, "sections": sorted(self.sections),
                                 "usage": self._used()})
            if settings.ACCOUNTS and self.usage["tokens"] > settings.TOKENS_PER_ROUND and not self.stopping:
                self.result["error"] = f"the round reached its limit of {settings.TOKENS_PER_ROUND:,} tokens"
                self.emit("status", text=f"This round has used the {settings.TOKENS_PER_ROUND:,} tokens a round may, so it ends here.")
                self.stop()
            elif (why := self.ledger.round_over()) and not self.stopping:
                self.result["error"] = why
                self.emit("status", text=f"This round ends here: {why}.")
                self.stop()

    def _used(self) -> dict:
        """What the round has used, and what that cost: its models' calls, judges and all, its voice and its ears."""
        self.usage["tokens"] = self.ledger.tokens
        return {**self.usage, "usd": round(self.ledger.usd, 6), "spend": self.ledger.summary()}

    # ---------------------------------------------------------------- not spending for nobody
    def saw(self):
        """A page is following the round, or just did something in it."""
        self.seen_at = time.time()

    def sound(self, page: str, on: bool):
        """A page says whether it plays sound. While none does, a voice that is paid for keeps quiet."""
        with self.cond:
            self.pages.pop("", None)
            if len(self.pages) < 20 or page in self.pages:
                self.pages[page] = on
            self.cond.notify_all()

    def tend(self):
        """Every few seconds: pause the round if nobody follows it, or its person has long left their turn open."""
        if self.finished or self.resting or self.stopping or not self.careful:
            return
        now, w = time.time(), self.waiting
        if settings.AWAY_S and now - self.seen_at > settings.AWAY_S:
            self.rest("The round paused because no page was open on it.")
        elif settings.TURN_S and w and not w.get("claimed") and self.memory.kept and now > max(self.turn_opened + settings.TURN_S, self.mic_at + 60):
            self.rest(f"The round paused because your turn was open for {limits.words(int(settings.TURN_S))}.")

    def _tend_here(self):
        """A round in this server looks after itself; a worker looks after all of its own (worker.py)."""
        def run():
            while not self.finished and not self.resting:
                time.sleep(min(5, beat()))
                self.tend()
        if self.careful:
            threading.Thread(target=run, name=f"tend {self.id}", daemon=True).start()

    def rest(self, why: str):
        """Pause: finish the turn a model is in, start no other, and keep the round to be resumed. A person's open turn
        closes, and opens again then. A round that nothing keeps (no Redis) can't be resumed, so it ends instead."""
        with self.cond:
            if self.finished or self.resting or self.stopping or self.abandoned:
                return
            if self.memory.kept:
                self.resting = why
                if self.waiting and not self.waiting.get("claimed"):
                    self.answers.put(None)
                self.cond.notify_all()
                return
        if self.result is not None:
            self.result["error"] = f"{why.replace('paused', 'ended')} (Without Redis it can't be kept.)"
        self.stop()

    def _before_model(self, id: str):
        """Before a model takes turn `id`, or a judge judges, on that turn's own thread: wait until the turn before it
        begins to be heard, so that no more than one is ever ready ahead; and go no further if the round is over a
        limit, pausing or stopping (Cancelled: the turn is taken when the round is resumed)."""
        while True:
            with self.cond:
                if self.stopping or self.abandoned or self.resting:
                    raise Cancelled(self.resting or "stopped")
                if not (settings.PACE and self.careful) or self._due():
                    break
                self.cond.wait(0.5)
        if self.paid and (why := ledger.day_over(self.owner)):
            self.rest(why)
            raise Cancelled(why)

    def _due(self) -> bool:
        now, a = time.time(), self.ahead
        if settings.AWAY_S and now - self.seen_at > max(settings.AWAY_S / 2, 2 * beat()):
            return False                            # no page just now: wait for one, or for the pause
        if a is None or now >= a["starts"] + (FOLLOW_UP_S if self.hearing else 0):
            return True
        return self.hearing and (self.turns.get(a["id"]) or {}).get("first_sound") is not None

    def _written(self, x: dict):
        """A turn is finished: when it should begin to be heard (or read), after all that came before it."""
        now = time.time()
        if self.labels.get(x["seat"]) == "human":       # their own words: nobody waits to hear them
            self.ahead, self.play_end = None, now
            return
        pace = SPEAKING * self.body.voice_speed if self.hearing else READING
        starts, takes = max(now, self.play_end), x.get("words", 0) / pace
        self.ahead = {"id": self.now, "starts": starts, "takes": takes}
        self.play_end = starts + takes

    def _may_see(self, note: dict) -> bool:
        """A team's notes are private: a person sees only their own side's."""
        return not self.persons or note["side"] in self.persons

    def _announce(self, x: dict):
        """The moderator names each speech, and each cross-examination as it opens: heard at once, while the model
        is still reading, so the round is never silent for long and a person hears that their turn is coming."""
        if not self.hearing or x["kind"] == "note" or x["id"] in self.turns and self.turns[x["id"]].get("announced"):
            return
        self.turns[x["id"]]["announced"] = True
        section = x["id"].split(":")[0] if ":" in x["id"] else None
        if x["kind"] == "speech":
            name = x["id"][len(x["seat"]):].strip()
            text = f"{x['seat']}, {'your ' if x['person'] else ''}{name}."
        elif section and section not in self.sections:
            text = f"{section[:1].upper()}{section[1:]}."
        else:
            return
        if section:
            self.sections.add(section)
        n = self._say(text, "", f"announce {x['id']}")
        self.emit("announce", id=x["id"], text=text, n=n)

    def _person(self, turn: dict) -> str:
        """A person's turn: wait for the browser's answer. Called on the round's thread."""
        if self.resting:
            raise Cancelled(self.resting)
        if turn.get("kind") == "turn":
            turn = {**turn, "kind": turn.get("turn", "speech"), "seconds": round(turn["words"] / 2.5 * 1.1)}
        while not self.answers.empty():             # nothing sent before this turn opened can answer it
            self.answers.get_nowait()
        self.spoken = []
        with self.cond:                             # the turn is known by its event's number: answers must name it
            seq = len(self.events)
            self.waiting = {**turn, "listen": self.listen and turn.get("kind") != "ballot", "turn_id": seq}
            self.turn_opened = time.time()
            self.state = "waiting"
            e = {"seq": seq, "event": "your_turn", "at": round(time.time(), 3), **self.waiting}
            self.events.append(e)
            self.memory.event(e)
            self.cond.notify_all()
        said = self.answers.get()
        if self.abandoned:                          # not "stopped": that would stand as the person's turn
            raise Cancelled("the round went to another worker")
        self.waiting = None
        if said is None and self.resting and not self.stopping:
            raise Cancelled(self.resting)
        self.last_end = time.time()                 # silence from here on is the machine's
        self.took = self.last_end - self.turn_opened
        if said is None:                            # stopped
            self.stopping = True
            return "(the round was stopped)"
        self.state = "running"
        self.emit("answered", seat=turn["seat"], text=said)
        if self.speak and turn.get("kind") != "ballot":    # the recording has both sides: the person's own voice
            audio = person_audio(np.concatenate(self.spoken)) if self.spoken else None
            self._say(said, turn["seat"], f"{turn['seat']} {turn.get('kind', 'speech')}", audio if audio is not None and len(audio) else None, True)
        self.spoken = []
        return said

    def _pause(self):
        """The round rests here, as rest() asked: what was said is saved, and Redis keeps its place."""
        if self.mic is not None:
            self.mic.put(None)
        if self.result is not None:
            self.result.pop("stopped", None)
            self.result["usage"] = self._used()
            store.save(self.result, owner=self.owner)
        self.memory.pause(self.resting)
        with self.cond:
            self.emit("paused", why=self.resting)
            self.state = "paused"
            self.cond.notify_all()

    def _finish(self):
        self.to_say.put(None)
        self.ledger.flush()
        if self.abandoned:                          # another worker goes on with it: nothing is saved or ended here
            return
        r = self.result or {}
        if self.resting and not self.stopping and not r.get("error") and (self.result is None or r.get("stopped") or "metrics" not in r):
            return self._pause()                    # (one that reached its end while it was asked to pause just ends)
        if self.speak:
            self.to_say.join()                      # the last sentences are voiced before the recording is made
        if self.result is not None:
            self.ledger.flush()
            if self.speak and any(not p.get("silent") for p in self.parts.values()):
                self.result["voice"] = self._recording()
            self.result["over"] = True              # nothing left to resume
            self.result["ended"] = round(time.time(), 3)
            self.result["usage"] = self._used()
            store.save(self.result, owner=self.owner)
        self.state = "stopped" if self.stopping else "error" if (self.result or {}).get("error") else "done"
        r = self.result or {}
        self.emit("result", state=self.state, winner=r.get("winner"), error=r.get("error"),
                  ballots=r.get("ballots", []), metrics=r.get("metrics"), voice=r.get("voice"))
        self.memory.forget()                        # it's over, and in runs/

    # ---------------------------------------------------------------- what the browser sends
    def answer(self, text: str, turn_id: int | None = None):
        """A person's turn, once: the first answer claims the turn, and any other (a second page, a second click, a
        turn already over) is refused rather than kept for the next turn."""
        if not text.strip():
            raise ValueError("an empty turn: say or type something first")
        with self.cond:
            if not self.waiting or self.waiting.get("claimed"):
                raise TurnOver("that turn has already been answered")
            if turn_id is not None and turn_id != self.waiting["turn_id"]:
                raise TurnOver("that turn is over")
            self.waiting["claimed"] = True
            self.answers.put(text.strip())

    def abandon(self):
        """Stop running this round here without ending it: it was handed to another worker, which resumes it from the
        last checkpoint. Nothing more is written for it from here."""
        self.abandoned = True
        self.memory.client = None
        self.stopping = True
        self.debate.cancel()
        self.answers.put(None)
        if self.mic is not None:
            self.mic.put(None)

    def stop(self):
        self.stopping = True
        self.debate.cancel()                        # hang up on the model, even mid-sentence or mid-prompt
        with self.cond:
            self.cond.notify_all()
        if self.waiting:
            self.answers.put(None)                  # wins over an answer not yet taken: the round is stopping
        self.emit("status", text="Stopping…")

    def hear(self, pcm: bytes):
        """A piece of the person's speech: 16-bit mono at 16 kHz. The first piece of a turn starts Whisper."""
        if not self.waiting or not self.waiting.get("listen") or self.waiting.get("claimed"):
            raise ValueError("nobody is speaking a turn now")
        seconds = len(pcm) / 2 / 16000
        if settings.ACCOUNTS and self.usage["listen_s"] + seconds > settings.LISTEN_S_PER_ROUND:
            raise ValueError(f"You've spoken the {settings.LISTEN_S_PER_ROUND / 60:.0f} minutes a round may write down: type the rest of your turns")
        self.usage["listen_s"] += seconds
        self.mic_at = time.time()
        if self.mic is None:
            self.mic = queue.Queue()
            threading.Thread(target=self._listen, args=(self.mic,), name=f"ear {self.id}", daemon=True).start()
        piece = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768
        self.spoken.append(piece)
        self.mic.put(piece)

    def heard_all(self):
        """The person has stopped speaking: finish the transcript (it arrives as a "transcribed" event)."""
        if self.mic is None:
            self.emit("transcribed", text="", stats={"audio_s": 0, "phrases": 0, "silent": True})
        else:
            self.mic.put(None)
            self.mic = None

    def _listen(self, mic: queue.Queue):
        try:
            def pieces():                           # not iter(mic.get, None): that compares audio to None
                while (p := mic.get()) is not None:
                    yield p
            text, stats = self.listener.follow(pieces(), on_text=lambda s: self.emit("heard", text=s))
            self.ledger.ears(stats.get("sent_s") or stats.get("audio_s") or 0, stats.get("phrases") or 1)
        except Exception as e:
            log.exception("listening failed")
            text, stats = "", {"error": f"{type(e).__name__}: {e}"}
            self.ledger.ears(sum(len(p) for p in list(self.spoken)) / 16000)      # what it was sent, at most
        self.emit("transcribed", text=text, stats=stats)

    def played(self, n: int, ago: float = 0.0, before: list = ()):
        """The browser started playing sentence n (`ago` seconds since, and `before` it those it hadn't told of yet, as
        [n, seconds ago]): when each turn was first heard, and how long it was quiet before."""
        for k, since in before:
            if k in self.parts:
                self._played(k, time.time() - since)
        if n not in self.parts:
            raise ValueError(f"no sentence {n}")
        self._played(n, time.time() - ago)

    def _played(self, n: int, now: float):
        part = self.parts[n]
        turn = self.turns.get(part["id"])
        if turn and turn["first_sound"] is None:
            turn["first_sound"] = round(now - turn["started"], 2)
            with self.cond:
                if self.ahead and self.ahead["id"] == part["id"]:
                    self.play_end = now + self.ahead["takes"]       # it is being heard now, whatever was reckoned
                self.cond.notify_all()
        if self.last_end is not None and now - self.last_end > 0.05:
            self.gaps.append({"before": part["id"], "seconds": round(now - self.last_end, 2)})
        self.last_end = max(now, self.last_end or 0) + part["seconds"]

    # ---------------------------------------------------------------- speech
    def _say(self, text: str, seat: str, id: str, audio: np.ndarray | None = None, person: bool = False) -> int | None:
        voiced = audio is not None or (self.hearing and not (person and self.ledger.voice_price))
        if audio is None and voiced:                # voiced here: it counts against the round's voice
            if settings.ACCOUNTS and self.usage["voice_chars"] + len(text) > settings.VOICE_CHARS_PER_ROUND:
                if "voice" not in self.capped:
                    self.capped.add("voice")
                    self.emit("status", text="This round has used all the speaking its voice may do: the rest is text only.")
                voiced = False
            else:
                self.usage["voice_chars"] += len(text)
        n, self.n = self.n, self.n + 1
        self.memory.said(n, {"id": id, "seat": seat, "text": text, "person": person})
        if not voiced:
            self._silent(n, id, seat, text, person)
            return None
        self.to_say.put((n, id, seat, text, audio, person))
        return n

    def _silent(self, n: int, id: str, seat: str, text: str, person: bool):
        """A sentence nobody voices: the recording has its words as a caption."""
        self.parts[n] = {"id": id, "seat": seat, "text": speakable(text), "seconds": 0.0, "person": person, "silent": True}
        self.memory.part(n, self.parts[n])

    def audio(self, n: int) -> bytes:
        return store.sentence(self.id, n)

    def _voice(self):
        while (item := self.to_say.get()) is not None:
            n, id, seat, text, audio, person = item
            try:
                if self.abandoned or self.resting:      # it is voiced when the round goes on
                    continue
                if audio is None and not self.hearing:  # muted since it was written
                    self.usage["voice_chars"] -= len(text)
                    self._silent(n, id, seat, text, person)
                    self.emit("silent", n=n)            # so that no page waits to hear it
                    continue
                if audio is None:               # a model's sentence, or a person's typed turn: voiced here
                    self.ledger.voice(len(speakable(text)))
                    t = time.time()
                    with getattr(self.synth, "lock", None) or contextlib.nullcontext():
                        pieces = [p for p in self.synth(speakable(text), seat) if len(p)]
                    self.synth_s += time.time() - t
                    audio = np.concatenate(pieces) if pieces else None
                if audio is not None:
                    store.put_sentence(self.id, n, wav_bytes(audio))
                    self.parts[n] = {"id": id, "seat": seat, "text": speakable(text), "seconds": round(len(audio) / RATE, 3),
                                     "person": person}
                    self.memory.part(n, self.parts[n])
                    if not person:              # a person's own turn is for the recording, not played back to them
                        self.emit("audio", n=n, id=id, seat=seat, seconds=self.parts[n]["seconds"],
                                  url=f"/api/debates/{self.id}/audio/{n}")
            except Exception:                       # a sentence that can't be voiced is skipped, not fatal
                log.exception("voicing sentence %s failed", n)
            finally:
                self.to_say.task_done()
        self.to_say.task_done()

    def _recording(self) -> dict:
        """The round's sentences, in order, as one recording with captions; then the pieces go. Sentences that weren't
        voiced (muted, or a turn typed) are a caption over a few quiet seconds, one for each turn's run of them."""
        timeline, captions, at, last = [], [], 0.0, None
        import io
        import wave
        for n in sorted(self.parts):
            p = self.parts[n]
            if p.get("silent"):
                run = captions[-1] if captions and captions[-1].get("silent") and captions[-1]["id"] == p["id"] else None
                if run is None:
                    run = {"seat": p["seat"], "id": p["id"], "text": "", "start": at, "end": at, "silent": True}
                    captions.append(run)
                run["text"] = f"{run['text']} {p['text'].strip()}".strip()
                longer = min(6.0, max(2.0, len(run["text"].split()) / READING)) - (run["end"] - run["start"])
                timeline.append(np.zeros(int(RATE * longer), np.float32))
                at += int(RATE * longer) / RATE
                run["end"], last = at, p["seat"]
                continue
            try:
                with wave.open(io.BytesIO(store.sentence(self.id, n))) as w:
                    audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
            except (ValueError, OSError, wave.Error):   # never saved (its server died that moment): the words stand
                log.warning("round %s: sentence %s has no audio; the recording goes on without it", self.id, n)
                continue
            if last is not None and p["seat"] != last:
                timeline.append(np.zeros(int(RATE * BETWEEN_TURNS), np.float32))
                at += BETWEEN_TURNS
            last = p["seat"]
            timeline.append(audio)
            captions.append({"seat": p["seat"], "text": p["text"], "start": at, "end": at + len(audio) / RATE})
            at += len(audio) / RATE
        unvoiced = sum(1 for c in captions if c.get("silent"))
        files = store.keep_recording(self.id, lambda path: save_recording(np.concatenate(timeline), captions, path))
        store.drop_sentences(self.id)
        firsts = [t["first_sound"] for t in self.turns.values() if t["first_sound"] is not None]
        voiced = sum(p["seconds"] for p in self.parts.values() if not p.get("person"))
        return {"play": "browser", "audio_s": round(at, 1), "synth_s": round(self.synth_s, 1),
                "person_s": round(sum(p["seconds"] for p in self.parts.values() if p.get("person")), 1),
                "synth_x_realtime": round(voiced / self.synth_s, 1) if self.synth_s else None,
                "first_sound_s": firsts[0] if firsts else None,
                "turn_first_sound_s": {id: t["first_sound"] for id, t in self.turns.items()},
                "silence_s": round(sum(g["seconds"] for g in self.gaps), 1),
                "longest_silences": sorted(self.gaps, key=lambda g: -g["seconds"])[:5], "sentences": len(captions) - unvoiced, **({"captions_only": unvoiced} if unvoiced else {}), **files}
