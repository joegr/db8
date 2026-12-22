"""Listening: a person speaks their turn and Whisper writes it into the transcript as they go.

The microphone is cut into phrases at the speaker's pauses, and each phrase is transcribed while they say the next,
so the words appear a few seconds behind the voice and the whole turn is ready moments after they stop. Whisper
large-v3-turbo runs locally with MLX (mlx-community/whisper-large-v3-turbo, about 1.6 GB of safetensors, fetched from
Hugging Face the first time). Nothing leaves the computer.

To quote a card aloud, say its number and "quote … end quote": "card 941 says, quote, an electronic police state,
end quote" is written “an electronic police state” [#941] and checked against the card like any other quote.
"""
from __future__ import annotations
import queue, re, sys, threading, time
from typing import Callable, Iterable

import numpy as np

from .voice import MLX, weights

WHISPER = "mlx-community/whisper-large-v3-turbo"
RATE = 16000
FRAME = 480                     # 30 ms


class Phrases:
    """Cuts a stream of audio into phrases at pauses, by loudness against the room's own noise."""

    def __init__(self, pause: float = 0.6, shortest: float = 0.4, longest: float = 25.0):
        self.pause, self.shortest, self.longest = int(pause / 0.03), int(shortest / 0.03), int(longest / 0.03)
        self.noise = None
        self.frames: list[np.ndarray] = []
        self.voiced = 0
        self.quiet = 0
        self.rest = np.zeros(0, np.float32)

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        """Add audio; get back any phrases it finished."""
        audio = np.concatenate([self.rest, audio.reshape(-1).astype(np.float32)])
        n = len(audio) // FRAME
        self.rest = audio[n * FRAME:]
        done = []
        for f in audio[:n * FRAME].reshape(n, FRAME) if n else []:
            level = float(np.sqrt(np.mean(f * f)))
            if self.noise is None:
                self.noise = level
            loud = level > max(0.004, self.noise * 3)
            if not loud:                                  # the room's own noise, followed slowly
                self.noise = 0.95 * self.noise + 0.05 * level
            if loud or self.frames:
                self.frames.append(f)
                self.voiced += loud
                self.quiet = 0 if loud else self.quiet + 1
            if self.frames and (self.quiet >= self.pause or len(self.frames) >= self.longest):
                done += self._cut()
        return done

    def flush(self) -> list[np.ndarray]:
        return self._cut()

    def _cut(self) -> list[np.ndarray]:
        frames, voiced = self.frames, self.voiced
        self.frames, self.voiced, self.quiet = [], 0, 0
        return [np.concatenate(frames)] if frames and voiced >= self.shortest else []


def from_speech(text: str) -> str:
    """Spoken citations, written: "card 941 … quote, words, end quote" -> Card [#941] … “words”."""
    text = re.sub(r"\b[Qq]uote[,:]?\s+(.+?)[,.]?\s+(?:[Ee]nd (?:of )?[Qq]uote|[Uu]nquote|[Cc]lose [Qq]uote)\b", r"“\1”", text)
    return re.sub(r"\b([Cc]ard)s?\s+(?:number\s+)?#?(\d+)\b", r"\1 [#\2]", text)


class PhraseEar:
    """Listening a phrase at a time, whatever writes the words down: follow() cuts the speech at its pauses and has
    transcribe() write each phrase while the next is said. Subclasses give transcribe(16 kHz float32 audio, what was
    said before) -> text. `hint` is the debate's own words (the motion, card numbers), to spell them right."""
    hint: str = ""
    last_audio: np.ndarray = np.zeros(0, np.float32)

    def transcribe(self, audio: np.ndarray, before: str = "") -> str:
        raise NotImplementedError

    def follow(self, chunks: Iterable[np.ndarray], on_text: Callable[[str], None] = lambda s: None,
               stop: threading.Event | None = None) -> tuple[str, dict]:
        """Transcribe audio as it comes, phrase by phrase, in a second thread so listening never stops."""
        phrases, todo, said, heard = Phrases(), queue.Queue(), [], []
        stats = {"audio_s": 0.0, "phrases": 0, "transcribe_s": 0.0, "loudest": 0.0,
                 "sent_s": 0}           # what a hosted ear charges for: each phrase, rounded up to a second

        def work():
            while (p := todo.get()) is not None:
                t = time.time()
                stats["sent_s"] += -(-len(p) // RATE)
                text = self.transcribe(p, " ".join(said))
                stats["transcribe_s"] += time.time() - t
                if text:
                    said.append(text)
                    on_text(text)
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        for chunk in chunks:
            stats["audio_s"] += len(chunk) / RATE
            heard.append(np.asarray(chunk, np.float32).reshape(-1))
            if len(chunk):
                stats["loudest"] = max(stats["loudest"], float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32)))))
            for p in phrases.feed(chunk):
                stats["phrases"] += 1
                todo.put(p)
            if stop is not None and stop.is_set():
                break
        ended = time.time()
        for p in phrases.flush():
            stats["phrases"] += 1
            todo.put(p)
        todo.put(None)
        worker.join()
        stats["ready_after_s"] = round(time.time() - ended, 2)      # from the end of speaking to the whole text
        self.last_audio = np.concatenate(heard) if heard else np.zeros(0, np.float32)     # for the round's recording
        stats["silent"] = stats["loudest"] < 1e-4         # nothing at all came in: the microphone is off or not allowed
        stats = {k: round(v, 4 if k == "loudest" else 2) if isinstance(v, float) else v for k, v in stats.items()}
        return from_speech(" ".join(said)), stats


class Ear(PhraseEar):
    """Whisper, listening, on this computer. hear() records one turn from the microphone; transcribe() reads one phrase."""

    def __init__(self, hint: str = ""):
        self.path = str(weights(WHISPER, ["config.json", "weights.safetensors"]))
        self.hint = hint                                 # names and words the debate uses, to spell them right
        import mlx_whisper
        self.whisper = mlx_whisper
        self.transcribe(np.zeros(RATE // 2, np.float32))   # load it now, not in the middle of someone's turn

    def transcribe(self, audio: np.ndarray, before: str = "") -> str:
        prompt = (self.hint + " " + before[-400:]).strip() or None
        with MLX:
            out = self.whisper.transcribe(audio, path_or_hf_repo=self.path, language="en", initial_prompt=prompt,
                                          condition_on_previous_text=False, verbose=None)
        return out["text"].strip()

    def hear(self, seconds: float, on_text: Callable[[str], None] = lambda s: None) -> tuple[str, dict]:
        """One turn from the microphone, until Enter is pressed or time is up."""
        import sounddevice as sd
        stop, q, keys = threading.Event(), queue.Queue(), enter_presses()
        while not keys.empty():                     # Enters pressed before this turn don't end it
            keys.get()
        until = time.time() + seconds

        def chunks():
            with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=FRAME * 8,
                                callback=lambda data, *_: q.put(data.copy())):
                while keys.empty() and time.time() < until:
                    try:
                        yield q.get(timeout=0.1)
                    except queue.Empty:
                        pass
                stop.set()
                while not q.empty():
                    yield q.get()
        return self.follow(chunks(), on_text, stop)


_keys: queue.Queue | None = None


def enter_presses() -> queue.Queue:
    """Lines typed at the terminal, read by one thread for the whole debate."""
    global _keys
    if _keys is None:
        _keys = queue.Queue()
        threading.Thread(target=lambda: [_keys.put(line) for line in iter(sys.stdin.readline, "")], daemon=True).start()
    return _keys
