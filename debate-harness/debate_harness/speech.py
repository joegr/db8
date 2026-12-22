"""Speech, wherever it is made: a voice that reads turns aloud, and an ear that writes down a person's turn.

  Synth   synth(text, seat) -> audio pieces, float32 at 24 kHz (voice.RATE). Each seat has its own voice, "" the
          moderator's. `speed` is how fast it talks (1.0 normal). If it has a `lock`, callers hold it while it speaks.
  Ear     ear.follow(chunks of 16 kHz float32, on_text, stop) -> (text, stats), writing words down phrase by phrase
          as they're said (listen.PhraseEar), then `last_audio` is everything heard. `hint` is the debate's own words.

Three of each: "local" (Kokoro and Whisper on Apple silicon, nothing leaves the computer), "google" (Cloud
Text-to-Speech and Speech-to-Text, from anywhere, with the standard Google credentials), and "demo" (a soft tone a
word, and an ear that writes down one fixed sentence: for trying the whole server, or load-testing it, with no keys).
Adding another provider means one class of each kind here and a name in synth() and ear().
"""
from __future__ import annotations

from typing import Iterable, Protocol

import numpy as np

KINDS = ("local", "google", "demo")


class Synth(Protocol):
    speed: float

    def __call__(self, text: str, seat: str) -> Iterable[np.ndarray]: ...


def synth(kind: str = "local", speed: float = 1.0, voices: dict[str, str] | None = None) -> Synth:
    if kind == "local":
        from .voice import Kokoro
        return Kokoro(voices, speed)
    if kind == "google":
        from .speech_google import GoogleVoice
        return GoogleVoice(voices, speed)
    if kind == "demo":
        return DemoVoice(speed)
    raise ValueError(f"no voice {kind!r}: choose one of {', '.join(KINDS)}")


def ear(kind: str = "local", hint: str = ""):
    if kind == "local":
        from .listen import Ear
        return Ear(hint)
    if kind == "google":
        from .speech_google import GoogleEar
        return GoogleEar(hint)
    if kind == "demo":
        return DemoEar(hint)
    raise ValueError(f"no ear {kind!r}: choose one of {', '.join(KINDS)}")


class DemoVoice:
    """A quiet hum, a fifth of a second a word: real audio, so recordings, captions and pacing all work, but no voice."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed

    def __call__(self, text: str, seat: str) -> Iterable[np.ndarray]:
        n = int(len(text.split()) * 24000 * 0.2 / max(self.speed, 0.1))
        yield (0.02 * np.sin(np.arange(n, dtype=np.float32) * (2 * np.pi * (220 if seat.startswith("con") else 330) / 24000))).astype(np.float32)


class DemoEar:
    """Hears anything, and writes down one sentence."""
    SAID = "I hold that the motion is true, for the reasons in my case."

    def __init__(self, hint: str = ""):
        self.hint = hint
        self.last_audio = np.zeros(0, np.float32)

    def follow(self, chunks, on_text=lambda s: None, stop=None):
        pieces = [c for c in chunks]
        self.last_audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        on_text(self.SAID)
        return self.SAID, {"audio_s": round(len(self.last_audio) / 16000, 2), "phrases": 1, "silent": not pieces}
