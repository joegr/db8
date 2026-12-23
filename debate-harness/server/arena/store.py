"""Finished rounds and their files.

Where a round is kept depends on the settings:

- **Files** (the default, on one computer): runs/<id>.json (everything) and .md (to read), the same files the command
  line writes, so its rounds show here too.
- **The database** (DATABASE_URL set, DEBATE_STORE=db): one row per round (models.Round), with its owner, for servers
  that share the work.

Its audio is always in Django's file storage: runs/ on one computer, an S3-compatible bucket when DEBATE_S3_BUCKET is
set. Each spoken sentence is <id>.audio/<n>.wav until the round's recording is made: <id>.m4a (or .wav) and <id>.vtt.

A round's id is when it started, then its motion. Only ids this server makes are ever looked up.
"""
from __future__ import annotations

import json
import re
import secrets
import tempfile
import time
from pathlib import Path

from django.conf import settings

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage

from debate_harness.output import save as save_files, slug
from debate_site.db import given_back       # round threads live long: no connection held between turns

ID = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]{1,80}$")


class NotFound(Exception):
    pass


def _db() -> bool:
    return settings.STORE == "db"


ANYONE = None          # owner=ANYONE: every round (no accounts, or staff); otherwise a user's id: theirs only


def _row(id: str, owner: int | None = ANYONE):
    from .models import Round
    q = Round.objects.filter(id=id)
    if owner is not ANYONE:
        q = q.filter(owner_id=owner)
    return q.first()


def new_id(motion: str) -> str:
    base = f"{time.strftime('%Y%m%d-%H%M%S')}-{(slug(motion) or 'round')[:72]}"
    if settings.RUN_ROUNDS == "workers":            # many web servers name rounds at once: a check here isn't enough
        return f"{base.rstrip('-')}-{secrets.token_hex(3)}"
    id, k = base, 2
    while exists(id):
        id, k = f"{base}-{k}", k + 1
    return id


def check(id: str) -> str:
    if not ID.match(id or ""):
        raise NotFound(id)
    return id


def path(id: str) -> Path:
    """The round's JSON file, when rounds are files."""
    return Path(settings.RUNS) / f"{check(id)}.json"


def exists(id: str) -> bool:
    return _row(check(id)) is not None if _db() else path(id).exists()


@given_back
def save(result: dict, owner: int | None = None) -> None:
    """Keep the round as it stands: after every turn, and when it ends."""
    id = check(result["id"])
    if not _db():
        save_files(result, path(id))
        return
    from .models import Round
    Round.objects.update_or_create(id=id, defaults={
        "owner_id": owner, "motion": result.get("motion") or "", "format": result.get("format") or "",
        "pro": " + ".join(result.get("pro") or []) if isinstance(result.get("pro"), list) else result.get("pro") or "",
        "con": " + ".join(result.get("con") or []) if isinstance(result.get("con"), list) else result.get("con") or "",
        "winner": result.get("winner"), "error": result.get("error"), "turns": len(result.get("transcript") or []),
        "finished": finished(result), "over": bool(result.get("over")), "result": result,
        "recording": (result.get("voice") or {}).get("audio_file", ""), "captions": (result.get("voice") or {}).get("captions_file", ""),
        "usage": result.get("usage") or {}})


def finished(r: dict) -> bool:
    return bool(r.get("ballots") or r.get("winner") or r.get("error"))


@given_back
def read(id: str, owner: int | None = ANYONE) -> dict:
    if _db():
        row = _row(check(id), owner)
        if row is None:
            raise NotFound(id)
        return row.result
    p = path(id)
    if not p.exists():
        raise NotFound(id)
    return json.loads(p.read_text(encoding="utf-8"))


def _column(id: str, name: str):
    """One column of a round's row, without the whole result beside it; None if there is no such round."""
    from .models import Round
    return Round.objects.filter(id=check(id)).values_list(name, flat=True).first()


@given_back
def over(id: str) -> bool:
    """Whether a round ran to its end (or was stopped), rather than being cut off."""
    if _db():
        return bool(_column(id, "over"))
    try:
        return bool(read(id).get("over"))
    except (NotFound, ValueError):
        return False


@given_back
def owner_of(id: str) -> int | None:
    """Who a saved round belongs to (None: nobody, without accounts). NotFound if it isn't saved."""
    if not _db():
        if not path(id).exists():
            raise NotFound(id)
        return None
    from .models import Round
    got = Round.objects.filter(id=check(id)).values_list("owner_id", flat=True)
    if not got:
        raise NotFound(id)
    return got[0]


def forget(id: str) -> None:
    """One round: its row or files, sentences, recording and captions. What was spent stays in the ledger, without the
    round's id, which has its motion in it."""
    drop_sentences(id)
    for name in (recording(id), captions(id)):
        if name:
            default_storage.delete(name)
    if _db():
        from .models import Round, Spend
        Round.objects.filter(id=id).delete()
        Spend.objects.filter(round=id).update(round="")
    else:
        for p in (path(id), path(id).with_suffix(".md")):
            p.unlink(missing_ok=True)


def forget_owner(user) -> None:
    """Everything of someone's rounds: rows, sentences, recordings and captions (closing their account). What was
    spent stays in the ledger, as nobody's."""
    from .models import Round, Spend
    for r in Round.objects.filter(owner_id=user.pk).only("id", "recording", "captions"):
        drop_sentences(r.id)
        for name in (r.recording, r.captions):
            if name:
                default_storage.delete(name)
    Round.objects.filter(owner_id=user.pk).delete()
    Spend.objects.filter(owner_id=user.pk).update(round="", owner=None)     # a round's id has its motion in it


@given_back
def summaries(limit: int = 200, owner: int | None = ANYONE) -> list[dict]:
    if _db():
        from .models import Round
        q = Round.objects.order_by("-id")
        if owner is not ANYONE:
            q = q.filter(owner_id=owner)
        return [{"id": r.id, "motion": r.motion, "format": r.format, "pro": r.pro, "con": r.con, "winner": r.winner,
                 "error": r.error, "turns": r.turns, "recording": bool(r.recording), "finished": r.finished}
                for r in q[:limit]]
    out = []
    for p in sorted(Path(settings.RUNS).glob("*.json"), reverse=True)[:limit]:
        if not ID.match(p.stem):
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": p.stem, "motion": r.get("motion"), "format": r.get("format"), "pro": r.get("pro"),
                    "con": r.get("con"), "winner": r.get("winner"), "error": r.get("error"),
                    "turns": len(r.get("transcript") or []), "recording": recording(p.stem) is not None,
                    "finished": finished(r)})
    return out


# ---------------------------------------------------------------- audio, in file storage

@given_back
def recording(id: str) -> str | None:
    """The name of the round's recording in file storage, if it has one."""
    if _db():
        return _column(id, "recording") or None
    return next((n for n in (f"{check(id)}.m4a", f"{id}.wav") if default_storage.exists(n)), None)


@given_back
def captions(id: str) -> str | None:
    if _db():
        return _column(id, "captions") or None
    n = f"{check(id)}.vtt"
    return n if default_storage.exists(n) else None


def open_file(name: str):
    return default_storage.open(name, "rb")


def _sentence(id: str, n: int) -> str:
    return f"{check(id)}.audio/{int(n)}.wav"


def put_sentence(id: str, n: int, wav: bytes) -> None:
    _put(_sentence(id, n), ContentFile(wav))


def _put(name: str, content) -> str:
    """Keep a file under exactly this name, in place of any there (a turn taken again after a restart): never a renamed
    copy. A bucket overwrites by itself, so it isn't asked first."""
    if not getattr(default_storage, "file_overwrite", False) and default_storage.exists(name):
        default_storage.delete(name)
    return default_storage.save(name, content)


def has_sentence(id: str, n: int) -> bool:
    return default_storage.exists(_sentence(id, n))


def sentence(id: str, n: int) -> bytes:
    try:
        with default_storage.open(_sentence(id, n), "rb") as f:
            return f.read()
    except FileNotFoundError:
        raise ValueError(f"no audio for sentence {n} yet") from None


def drop_sentences(id: str) -> None:
    folder = f"{check(id)}.audio"
    try:
        _, files = default_storage.listdir(folder)
    except (FileNotFoundError, OSError):
        return
    for f in files:
        default_storage.delete(f"{folder}/{f}")
    local = Path(settings.RUNS) / folder         # FileSystemStorage leaves the empty folder
    if hasattr(default_storage, "location") and Path(default_storage.location).resolve() == Path(settings.RUNS).resolve():
        try:
            local.rmdir()
        except OSError:
            pass


def keep_recording(id: str, make) -> dict:
    """Make the round's recording with `make(path)` (voice.save_recording) in a scratch folder, then keep its files
    in file storage as <id>.m4a or .wav and <id>.vtt. Returns what `make` did, with the names they're kept under."""
    with tempfile.TemporaryDirectory() as tmp:
        files = make(Path(tmp) / f"{check(id)}.json")
        for key in ("audio_file", "captions_file"):
            local = Path(files[key])
            name = f"{id}{local.suffix}"
            with open(local, "rb") as f:
                files[key] = _put(name, f)
    return files
