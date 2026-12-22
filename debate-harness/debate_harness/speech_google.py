"""Google Cloud Text-to-Speech and Speech-to-Text, as a Synth and an Ear (speech.py).

Credentials are Google's usual ones: GOOGLE_APPLICATION_CREDENTIALS naming a service account's key file, or the
identity of the machine it runs on (in the container, GOOGLE_APPLICATION_CREDENTIALS_JSON holding the key itself:
server/start.sh puts it in a file). Settings, from the environment:

  DEBATE_GOOGLE_VOICES      JSON {"PRO 1": "en-US-Neural2-J", ...}: a voice name per seat ("" is the moderator)
  DEBATE_GOOGLE_STT_MODEL   the recognition model (latest_long)
  DEBATE_GOOGLE_LANGUAGE    en-US

A voice speaks a sentence at a time, as Kokoro does; the ear writes a phrase at a time (one request per phrase, so a
six-minute speech never meets a streaming time limit).
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import wave

import numpy as np

from .listen import RATE as HEARD_RATE, PhraseEar
from .voice import RATE

# Neural2 voices take a speaking rate; each seat sounds different from the others and from the moderator.
VOICES = {"PRO 1": "en-US-Neural2-F", "PRO 2": "en-US-Neural2-D", "CON 1": "en-GB-Neural2-A", "CON 2": "en-GB-Neural2-B",
          "": "en-US-Neural2-J"}
MOST = 4500                    # bytes of text in one request: the API takes up to 5,000
_clients: dict[str, object] = {}
_lock = threading.Lock()


def client(kind: str):
    """One client of each kind per process: they're thread-safe, and each keeps its connection open."""
    with _lock:
        if kind not in _clients:
            if kind == "tts":
                from google.cloud import texttospeech
                _clients[kind] = texttospeech.TextToSpeechClient()
            else:
                from google.cloud import speech
                _clients[kind] = speech.SpeechClient()
        return _clients[kind]


def pieces(text: str, most: int = MOST) -> list[str]:
    """Text in pieces the API takes, cut between sentences (or words, for a sentence that long)."""
    out, now = [], ""
    for s in re.findall(r"[^.!?]+[.!?]*\s*", text) or [text]:
        while len(s.encode()) > most:                   # one enormous sentence: cut it between words
            cut = s[:most].rsplit(" ", 1)[0] or s[:most]
            out.append(cut.strip())
            s = s[len(cut):]
        if len((now + s).encode()) > most:
            out.append(now.strip())
            now = ""
        now += s
    return [p for p in [*out, now.strip()] if p]


class GoogleVoice:
    """Cloud Text-to-Speech: 16-bit audio at 24 kHz, the rate the rest of the round uses."""

    def __init__(self, voices: dict[str, str] | None = None, speed: float = 1.0):
        env = json.loads(os.environ.get("DEBATE_GOOGLE_VOICES") or "{}")
        self.voices = {**VOICES, **env, **(voices or {})}
        self.speed = speed

    def __call__(self, text: str, seat: str):
        from google.cloud import texttospeech as tts
        name = self.voices.get(seat, self.voices[""])
        voice = tts.VoiceSelectionParams(language_code="-".join(name.split("-")[:2]), name=name)
        config = tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16, sample_rate_hertz=RATE,
                                 speaking_rate=max(0.25, min(4.0, self.speed)))
        for part in pieces(text):
            out = client("tts").synthesize_speech(input=tts.SynthesisInput(text=part), voice=voice, audio_config=config)
            yield samples(out.audio_content)


def samples(wav: bytes) -> np.ndarray:
    """A LINEAR16 answer (a WAV file) as float32."""
    with wave.open(io.BytesIO(wav)) as w:
        if w.getframerate() != RATE or w.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit audio at {RATE} Hz, got {w.getsampwidth() * 8}-bit at {w.getframerate()} Hz")
        audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        return audio.reshape(-1, w.getnchannels()).mean(axis=1) if w.getnchannels() > 1 else audio


class GoogleEar(PhraseEar):
    """Cloud Speech-to-Text, a phrase at a time. The debate's own words (the motion, card numbers) are given as
    phrases to expect, as Whisper is given them as a prompt."""

    def __init__(self, hint: str = ""):
        self.hint = hint
        self.model = os.environ.get("DEBATE_GOOGLE_STT_MODEL") or "latest_long"
        self.language = os.environ.get("DEBATE_GOOGLE_LANGUAGE") or "en-US"

    def phrases(self) -> list[str]:
        return [p.strip()[:100] for p in re.split(r"[.,;\n]", self.hint) if p.strip()][:100]

    def transcribe(self, audio: np.ndarray, before: str = "") -> str:
        from google.cloud import speech
        pcm = (np.clip(np.asarray(audio, np.float32), -1, 1) * 32767).astype("<i2").tobytes()
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16, sample_rate_hertz=HEARD_RATE, audio_channel_count=1,
            language_code=self.language, model=self.model, enable_automatic_punctuation=True,
            speech_contexts=[speech.SpeechContext(phrases=self.phrases())] if self.hint else [])
        out = client("stt").recognize(config=config, audio=speech.RecognitionAudio(content=pcm))
        return " ".join(r.alternatives[0].transcript.strip() for r in out.results if r.alternatives).strip()
