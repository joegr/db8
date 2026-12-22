"""Speaking: Kokoro reads each turn aloud while the debate goes on.

A turn is spoken as it is written, sentence by sentence (Debate(live=True)), and the next turn is written while this
one is heard. Writing a 600-word speech takes under a minute and saying it takes four, so after the first sentence a
listener waits only when a model is slower than speech.

Kokoro-82M runs locally with MLX from safetensors weights (mlx-community/Kokoro-82M-bf16, about 330 MB, fetched from
Hugging Face the first time). Each seat has its own voice. The whole round is saved as audio with timed captions
(WebVTT), so the recording and the transcript line up sentence by sentence.

Measured: when each turn's first sound came after it started, how long listeners heard nothing while the debate ran,
and how fast Kokoro speaks compared with real time.
"""
from __future__ import annotations
import queue, re, shutil, subprocess, threading, time, wave
from pathlib import Path
from typing import Callable

import numpy as np

KOKORO = "mlx-community/Kokoro-82M-bf16"
VOICES = {"PRO 1": "af_heart", "PRO 2": "am_michael", "CON 1": "bf_emma", "CON 2": "bm_george", "": "am_puck"}
RATE = 24000
BETWEEN_TURNS = 0.6         # seconds of silence when the speaker changes
MLX = threading.Lock()      # one MLX model on the GPU at a time: Kokoro and Whisper take turns


def weights(repo: str, patterns: list[str]) -> Path:
    """A local copy of only these files of a Hugging Face repository (safetensors, never pickles)."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(repo, allow_patterns=patterns, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo, allow_patterns=patterns))


def speakable(text: str) -> str:
    """What a voice should say for a written turn: card numbers as words, no markup."""
    text = re.sub(r"\[#(\d+)\]", r"card \1", text)
    text = re.sub(r"\[#(\d+):\s*", r"card \1: ", text)
    text = re.sub(r"(?m)^\s*(?:[-*•]|#+)\s*", "", text)
    text = re.sub(r"[*_`#<>\[\]“”\"]", "", text).replace("&", " and ")
    return re.sub(r"\s+", " ", text).strip()


class Kokoro:
    """Text to audio with Kokoro-82M on MLX."""
    lock = MLX                  # whoever calls it holds this: one MLX model on the GPU at a time

    def __init__(self, voices: dict[str, str] | None = None, speed: float = 1.0):
        self.voices = {**VOICES, **(voices or {})}
        self.speed = speed
        names = sorted(set(self.voices.values()))
        path = weights(KOKORO, ["config.json", "kokoro-v1_0.safetensors"] + [f"voices/{v}.safetensors" for v in names])
        from mlx_audio.tts.utils import load_model
        with MLX:
            self.model = load_model(path, model_type="kokoro")

    def __call__(self, text: str, seat: str):
        """Audio for one stretch of text, in pieces as Kokoro makes them (float32 at 24 kHz)."""
        voice = self.voices.get(seat, self.voices[""])
        for r in self.model.generate(text=text, voice=voice, speed=self.speed, lang_code=voice[0]):   # a: American, b: British
            yield np.asarray(r.audio, dtype=np.float32).reshape(-1)


def person_audio(audio: np.ndarray, rate: int = 16000) -> np.ndarray:
    """A person's microphone audio, made ready for a round's recording: the silence at either end trimmed, at the
    voices' rate, and a quiet microphone brought up toward the voices' loudness."""
    a = np.asarray(audio, np.float32).reshape(-1)
    frame = int(rate * 0.02)
    n = len(a) // frame
    if n == 0:
        return np.zeros(0, np.float32)
    level = np.sqrt(np.mean(np.square(a[: n * frame].reshape(n, frame)), axis=1))
    loud = np.nonzero(level > max(0.003, level.max() * 0.08))[0]
    if not len(loud):
        return np.zeros(0, np.float32)
    pad = int(rate * 0.15)
    a = a[max(0, loud[0] * frame - pad): min(len(a), (loud[-1] + 1) * frame + pad)]
    out = np.interp(np.linspace(0, len(a) - 1, int(len(a) * RATE / rate)), np.arange(len(a)), a).astype(np.float32)
    peak = float(np.abs(out).max())
    return out * min(8.0, 0.6 / peak) if 0 < peak < 0.3 else out


class Voice:
    """Speaks turns in order, in two threads: one makes audio, one plays it. say() never waits.

    play     "aloud" (the speakers), "silent" (takes as long as playing, for timing without sound) or "none" (as fast
             as it can be made: for a recording only)
    synth    text, seat -> pieces of float32 audio at 24 kHz; Kokoro by default
    """

    def __init__(self, play: str = "aloud", synth: Callable | None = None, speed: float = 1.0):
        self.play = play
        self.synth = synth or Kokoro(speed=speed)
        self.text_q: queue.Queue = queue.Queue()
        self.audio_q: queue.Queue = queue.Queue(maxsize=64)
        self.idle = threading.Event()
        self.idle.set()
        self.pending = 0
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.timeline: list[np.ndarray] = []           # the recording
        self.at = 0.0                                   # its length so far, in seconds
        self.captions: list[dict] = []                  # seat, text, start, end (in the recording)
        self.turns: dict[str, dict] = {}                # id -> started, first_sound
        self.gaps: list[dict] = []                      # silences while the debate ran
        self.synth_s = 0.0
        self.last_seat = None
        self.last_end: float | None = None
        self.done = False
        self.out = None
        if play == "aloud":
            import sounddevice as sd
            self.out = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32")
            self.out.start()
        threading.Thread(target=self._make, daemon=True).start()
        self.player = threading.Thread(target=self._play, daemon=True)
        self.player.start()
        self.say("", "", "warm up")         # loads Kokoro's text front end before the first real sentence

    # --- what the debate calls
    def turn(self, id: str, seat: str):
        self.turns.setdefault(id, {"seat": seat, "started": time.time(), "first_sound": None})

    def say(self, text: str, seat: str, id: str):
        with self.lock:
            self.pending += 1
            self.idle.clear()
        self.text_q.put((id, seat, text, None, False))

    def person(self, text: str, seat: str, id: str, audio: np.ndarray | None = None):
        """A person's turn, for the recording (never played back): their own voice when they spoke it (`audio`, at
        16 kHz), else their typed words in their seat's voice. The captions are the words they sent."""
        with self.lock:
            self.pending += 1
            self.idle.clear()
        self.text_q.put((id, seat, text, person_audio(audio) if audio is not None else None, True))

    def heard(self):
        """A person has just finished: the silence from now until the next sound is the machine's."""
        self.last_end = time.time()

    def wait(self, timeout: float | None = None) -> bool:
        """Until everything said so far has been heard."""
        return self.idle.wait(timeout)

    def close(self, path: Path | None = None) -> dict:
        """Finish speaking, save the recording and captions next to `path`, and say how it went."""
        self.wait()
        self.done = True
        self.text_q.put(None)
        self.player.join(timeout=5)
        if self.out:
            self.out.stop()
            self.out.close()
        files = self._save(path) if path and self.timeline else {}
        return {**self.report(), **files}

    # --- threads
    def _make(self):
        while (item := self.text_q.get()) is not None:
            id, seat, text, audio, quiet = item
            if audio is not None and len(audio):
                self.audio_q.put((id, seat, text, [audio], quiet))
                continue
            spoken = speakable(text) if text else "Ready."
            t = time.time()
            pieces = []
            try:
                with MLX:
                    pieces = [p for p in self.synth(spoken, seat) if len(p)]
            except Exception as e:                       # a sentence that can't be voiced is skipped, not fatal
                print(f"(voice: {type(e).__name__}: {e})")
            self.synth_s += time.time() - t if text else 0
            self.audio_q.put((id, seat, text, pieces if text else [], quiet))
        self.audio_q.put(None)

    def _play(self):
        while True:
            item = self.audio_q.get()
            if item is None:
                return
            id, seat, text, pieces, quiet = item
            if pieces:
                now = time.time()
                if self.last_end is not None and not self.done and not quiet:
                    gap = now - self.last_end
                    if gap > 0.05:
                        self.gaps.append({"before": id, "seconds": round(gap, 2)})
                if seat != self.last_seat and self.timeline:
                    self._out(np.zeros(int(RATE * BETWEEN_TURNS), np.float32))
                self.last_seat = seat
                start = self.at
                turn = self.turns.get(id)
                if turn and turn["first_sound"] is None and not quiet:
                    turn["first_sound"] = round(now - turn["started"], 2)
                for p in pieces:
                    self._out(p, aloud=not quiet)
                self.captions.append({"seat": seat, "text": speakable(text), "start": start, "end": self.at})
                if not quiet:
                    self.last_end = time.time()
            with self.lock:
                self.pending -= 1
                if self.pending == 0:
                    self.idle.set()

    def _out(self, audio: np.ndarray, aloud: bool = True):
        self.timeline.append(audio)
        self.at += len(audio) / RATE
        if not aloud:
            return
        if self.play == "aloud":
            self.out.write(audio.reshape(-1, 1))
        elif self.play == "silent":
            time.sleep(len(audio) / RATE)

    # --- results
    def report(self) -> dict:
        audio = sum(len(a) for a in self.timeline) / RATE
        firsts = [t["first_sound"] for t in self.turns.values() if t["first_sound"] is not None]
        return {"play": self.play, "audio_s": round(audio, 1), "synth_s": round(self.synth_s, 1),
                "synth_x_realtime": round(audio / self.synth_s, 1) if self.synth_s else None,
                "first_sound_s": firsts[0] if firsts else None,
                "turn_first_sound_s": {id: t["first_sound"] for id, t in self.turns.items()},
                "silence_s": round(sum(g["seconds"] for g in self.gaps), 1), "longest_silences": sorted(self.gaps, key=lambda g: -g["seconds"])[:5],
                "sentences": len(self.captions)}

    def _save(self, path: Path) -> dict:
        return save_recording(np.concatenate(self.timeline), self.captions, path)


def wav_bytes(audio: np.ndarray) -> bytes:
    """Float audio at 24 kHz as a 16-bit WAV file."""
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def save_recording(audio: np.ndarray, captions: list[dict], path: Path) -> dict:
    """A round's audio next to its transcript (.m4a with ffmpeg, else .wav), with WebVTT captions (.vtt).
    captions: seat, text, start, end, in seconds into `audio`."""
    wav = path.with_suffix(".wav")
    wav.write_bytes(wav_bytes(audio))
    vtt = path.with_suffix(".vtt")
    stamp = lambda s: f"{int(s // 3600):02}:{int(s % 3600 // 60):02}:{s % 60:06.3f}"
    vtt.write_text("WEBVTT\n\n" + "\n".join(f"{stamp(c['start'])} --> {stamp(c['end'])}\n<v {c['seat'] or 'Moderator'}>{c['text']}\n"
                                            for c in captions), encoding="utf-8")
    files = {"audio_file": str(wav), "captions_file": str(vtt)}
    if shutil.which("ffmpeg"):                       # a tenth of the size
        m4a = path.with_suffix(".m4a")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "64k", str(m4a)])
        if r.returncode == 0:
            wav.unlink()
            files["audio_file"] = str(m4a)
    return files
