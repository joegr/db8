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

One round runs at a time: the models and voices share one GPU.

With Redis running, a round is also copied there as it goes (memory.py), so one cut off by the server stopping can be
resumed: the finished turns stand, and the turn under way is taken again.
"""
from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
from typing import Any

import numpy as np

from django.conf import settings

from debate_harness import Cancelled, Debate, evidence
from debate_harness.formats import FORMATS
from debate_harness.output import save
from debate_harness.voice import MLX, RATE, BETWEEN_TURNS, person_audio, save_recording, speakable, wav_bytes

from . import memory, store

log = logging.getLogger("arena.live")

LOCAL_MODELS: dict[str, Any] = {}      # model specs this server allows besides Ollama's (tests put fakes here)
SYNTH = None                           # text, seat -> audio pieces; Kokoro when None
EAR = None                             # () -> an Ear; Whisper when None
_rounds: dict[str, "Round"] = {}
_lock = threading.Lock()                # starting rounds
_loading = threading.Lock()             # loading the voice and Whisper (once each)
_voices: dict[str, Any] = {}


class TurnOver(Exception):
    """An answer for a turn already answered, or no longer open: sent twice, or from a second page."""


class Busy(Exception):
    def __init__(self, id: str):
        super().__init__(f"a round is already running: {id}")
        self.id = id


def current() -> "Round | None":
    return next((r for r in _rounds.values() if not r.finished), None)


def get(id: str) -> "Round | None":
    return _rounds.get(id)


def start(body, cards: list[dict], card_set: str | None) -> "Round":
    with _lock:
        if (r := current()):
            raise Busy(r.id)
        r = _keep(Round(store.new_id(body.motion), body, cards, card_set))
        r.memory.begin({"body": body.dict(), "cards": cards, "card_set": card_set})
    r.thread.start()
    return r


def resume(id: str) -> "Round":
    """Pick up a round the server stopped in the middle of, from what Redis kept of it."""
    from .schemas import DebateIn
    store.path(id)                                  # only ids this server makes
    with _lock:
        if (r := current()):
            raise Busy(r.id)
        saved = None if store.over(id) else memory.Memory(id).load()
        if saved is None:
            raise store.NotFound(id)
        setup = saved["setup"]
        r = _keep(Round(id, DebateIn(**setup["body"]), setup["cards"], setup["card_set"], saved))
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


def resolve_spec(spec: str):
    """A seat's model from a request: a person, this server's one local model, or one it was given (tests, demo).
    Never any other client, a command or a module path: those are for the command line, not for a web request."""
    if spec == "human":
        return spec
    if spec in LOCAL_MODELS:
        return LOCAL_MODELS[spec]
    if spec == settings.MODEL:
        from .routers.catalog import ollama_models
        found, error = ollama_models()
        if spec in found:
            return local_model()
        raise ValueError(error or f"Ollama doesn't have {spec}: pull it first")
    raise ValueError(f"no model {spec!r}: this server runs {settings.MODEL}")


_warming = threading.Lock()


def warm(body, cards: list[dict]) -> bool:
    """Read a round's first prompt into the model's cache in the background (see Debate.warm)."""
    if current() or not _warming.acquire(blocking=False):
        return False
    try:
        d = Debate([resolve_spec(s) for s in body.pro], [resolve_spec(s) for s in body.con], [resolve_spec(s) for s in body.judges],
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
    if settings.MODEL.startswith("ollama:"):
        local_model(num_predict=1).invoke("Say OK.")


def kokoro(speed: float):
    if SYNTH:
        return SYNTH
    with _loading:
        if "kokoro" not in _voices:
            from debate_harness.voice import Kokoro
            k = Kokoro()
            with MLX:
                list(k("Ready.", ""))           # Kokoro's text front end loads on its first sentence
            _voices["kokoro"] = k
    k = _voices["kokoro"]
    k.speed = speed
    return k


def ear():
    if EAR:
        return EAR()
    with _loading:
        if "ear" not in _voices:
            from debate_harness.listen import Ear
            _voices["ear"] = Ear()
    return _voices["ear"]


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
    def __init__(self, id: str, body, cards: list[dict], card_set: str | None, saved: dict | None = None):
        self.id, self.body, self.cards, self.card_set = id, body, cards, card_set
        self.path = store.path(id)
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.state = "starting"             # starting, loading, running, waiting (for a person), done, stopped, error
        self.stopping = False
        self.result: dict | None = None
        self.answers: queue.Queue = queue.Queue()
        self.waiting: dict | None = None
        self.mic: queue.Queue | None = None
        self.spoken: list[np.ndarray] = []      # the person's microphone this turn, for the recording
        self.listener = None
        self.speak = body.speak
        self.persons = {side for side in ("pro", "con") if "human" in getattr(body, side)}
        self.listen = body.listen and bool(self.persons)
        pro = [resolve_spec(s) for s in body.pro]
        con = [resolve_spec(s) for s in body.con]
        judges = [resolve_spec(s) for s in body.judges]
        self.memory = memory.Memory(id, on_lost=lambda: self.emit("status", text="Redis stopped, so this round can't be resumed if the server stops too."))
        self.debate = Debate(pro, con, judges, body.format, first=body.first, on_human=self._person, cards=cards, live=True,
                             retrieve=body.per_turn, checkpointer=self.memory.saver)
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
        self.parts = {n: p for n, p in saved["parts"].items() if n < at["n"] and (store.sentences(self.id) / f"{n}.wav").exists()}
        timing = at["timing"]
        self.turns, self.gaps, self.synth_s = timing.get("turns", {}), timing.get("gaps", []), timing.get("synth_s", 0.0)
        self.sections = set(timing.get("sections", []))
        if self.speak:
            for n, w in sorted(saved["said"].items()):      # of a finished turn, but not voiced in time
                if n < at["n"] and n not in self.parts:
                    self.to_say.put((n, w["id"], w["seat"], w["text"], None, w["person"]))

    # ---------------------------------------------------------------- the log
    @property
    def finished(self) -> bool:
        return self.state in ("done", "stopped", "error")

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
                "seats": self.labels, "waiting": self.waiting, "events": len(self.events)}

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
                self.synth = kokoro(self.body.voice_speed)
                threading.Thread(target=self._voice, name=f"voice {self.id}", daemon=True).start()
            if self.listen:
                self.listener = ear()
                self.listener.hint = f"{self.body.motion}. " + ", ".join(f"card {c['id']}" for c in self.cards[:8])
            warming.join()
            if self.stopping:
                return
            self.state = "running"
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
            x.update(id=self.id, card_set=self.card_set, person=sorted(self.persons))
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
            save(self.result, self.path)            # after every turn, so stopping early loses nothing
            self.memory.settled(sum(len(self.result[k]) for k in ("transcript", "notes", "ballots")), self.n,
                                {"turns": self.turns, "gaps": self.gaps, "synth_s": self.synth_s, "sections": sorted(self.sections)})

    def _may_see(self, note: dict) -> bool:
        """A team's notes are private: a person sees only their own side's."""
        return not self.persons or note["side"] in self.persons

    def _announce(self, x: dict):
        """The moderator names each speech, and each cross-examination as it opens: heard at once, while the model
        is still reading, so the round is never silent for long and a person hears that their turn is coming."""
        if not self.speak or x["kind"] == "note" or x["id"] in self.turns and self.turns[x["id"]].get("announced"):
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
        if turn.get("kind") == "turn":
            turn = {**turn, "kind": turn.get("turn", "speech"), "seconds": round(turn["words"] / 2.5 * 1.1)}
        while not self.answers.empty():             # nothing sent before this turn opened can answer it
            self.answers.get_nowait()
        self.spoken = []
        with self.cond:                             # the turn is known by its event's number: answers must name it
            seq = len(self.events)
            self.waiting = {**turn, "listen": self.listen and turn.get("kind") != "ballot", "turn_id": seq}
            self.state = "waiting"
            e = {"seq": seq, "event": "your_turn", "at": round(time.time(), 3), **self.waiting}
            self.events.append(e)
            self.memory.event(e)
            self.cond.notify_all()
        said = self.answers.get()
        self.waiting = None
        self.last_end = time.time()                 # silence from here on is the machine's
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

    def _finish(self):
        self.to_say.put(None)
        if self.speak:
            self.to_say.join()                      # the last sentences are voiced before the recording is made
        if self.result is not None:
            if self.speak and self.parts:
                self.result["voice"] = self._recording()
            self.result["over"] = True              # nothing left to resume
            save(self.result, self.path)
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

    def stop(self):
        self.stopping = True
        self.debate.cancel()                        # hang up on the model, even mid-sentence or mid-prompt
        if self.waiting:
            self.answers.put(None)                  # wins over an answer not yet taken: the round is stopping
        self.emit("status", text="Stopping…")

    def hear(self, pcm: bytes):
        """A piece of the person's speech: 16-bit mono at 16 kHz. The first piece of a turn starts Whisper."""
        if not self.waiting or not self.waiting.get("listen") or self.waiting.get("claimed"):
            raise ValueError("nobody is speaking a turn now")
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
        except Exception as e:
            log.exception("listening failed")
            text, stats = "", {"error": f"{type(e).__name__}: {e}"}
        self.emit("transcribed", text=text, stats=stats)

    def played(self, n: int):
        """The browser started playing sentence n: when each turn was first heard, and how long it was quiet before."""
        part = self.parts.get(n)
        if not part:
            raise ValueError(f"no sentence {n}")
        now = time.time()
        turn = self.turns.get(part["id"])
        if turn and turn["first_sound"] is None:
            turn["first_sound"] = round(now - turn["started"], 2)
        if self.last_end is not None and now - self.last_end > 0.05:
            self.gaps.append({"before": part["id"], "seconds": round(now - self.last_end, 2)})
        self.last_end = max(now, self.last_end or 0) + part["seconds"]

    # ---------------------------------------------------------------- speech
    def _say(self, text: str, seat: str, id: str, audio: np.ndarray | None = None, person: bool = False) -> int:
        n, self.n = self.n, self.n + 1
        self.memory.said(n, {"id": id, "seat": seat, "text": text, "person": person})
        self.to_say.put((n, id, seat, text, audio, person))
        return n

    def audio(self, n: int) -> bytes:
        f = store.sentences(self.id) / f"{n}.wav"
        if not f.exists():
            raise ValueError(f"no audio for sentence {n} yet")
        return f.read_bytes()

    def _voice(self):
        folder = store.sentences(self.id)
        folder.mkdir(parents=True, exist_ok=True)
        while (item := self.to_say.get()) is not None:
            n, id, seat, text, audio, person = item
            try:
                if audio is None:               # a model's sentence, or a person's typed turn: voiced here
                    t = time.time()
                    with MLX:
                        pieces = [p for p in self.synth(speakable(text), seat) if len(p)]
                    self.synth_s += time.time() - t
                    audio = np.concatenate(pieces) if pieces else None
                if audio is not None:
                    (folder / f"{n}.wav").write_bytes(wav_bytes(audio))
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
        """The round's sentences, in order, as one recording with captions; then the pieces go."""
        folder = store.sentences(self.id)
        timeline, captions, at, last = [], [], 0.0, None
        import wave
        for n in sorted(self.parts):
            p = self.parts[n]
            with wave.open(str(folder / f"{n}.wav")) as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
            if last is not None and p["seat"] != last:
                timeline.append(np.zeros(int(RATE * BETWEEN_TURNS), np.float32))
                at += BETWEEN_TURNS
            last = p["seat"]
            timeline.append(audio)
            captions.append({"seat": p["seat"], "text": p["text"], "start": at, "end": at + len(audio) / RATE})
            at += len(audio) / RATE
        files = save_recording(np.concatenate(timeline), captions, self.path)
        shutil.rmtree(folder, ignore_errors=True)
        firsts = [t["first_sound"] for t in self.turns.values() if t["first_sound"] is not None]
        voiced = sum(p["seconds"] for p in self.parts.values() if not p.get("person"))
        return {"play": "browser", "audio_s": round(at, 1), "synth_s": round(self.synth_s, 1),
                "person_s": round(sum(p["seconds"] for p in self.parts.values() if p.get("person")), 1),
                "synth_x_realtime": round(voiced / self.synth_s, 1) if self.synth_s else None,
                "first_sound_s": firsts[0] if firsts else None,
                "turn_first_sound_s": {id: t["first_sound"] for id, t in self.turns.items()},
                "silence_s": round(sum(g["seconds"] for g in self.gaps), 1),
                "longest_silences": sorted(self.gaps, key=lambda g: -g["seconds"])[:5], "sentences": len(captions), **files}
