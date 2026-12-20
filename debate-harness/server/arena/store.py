"""Rounds on disk: runs/<id>.json (everything), .md (to read), .m4a or .wav (the recording) and .vtt (its captions),
the same files the command line writes. A round's id is its file name: when it started, then its motion."""
import json
import re
import time
from pathlib import Path

from django.conf import settings

from debate_harness.output import slug

ID = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]{1,80}$")


class NotFound(Exception):
    pass


def new_id(motion: str) -> str:
    base = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(motion) or 'round'}"
    id, k = base, 2
    while path(id).exists():
        id, k = f"{base}-{k}", k + 1
    return id


def path(id: str) -> Path:
    """The round's JSON file. Only ids this server makes: never a path of someone's choosing."""
    if not ID.match(id):
        raise NotFound(id)
    return Path(settings.RUNS) / f"{id}.json"


def read(id: str) -> dict:
    p = path(id)
    if not p.exists():
        raise NotFound(id)
    return json.loads(p.read_text(encoding="utf-8"))


def over(id: str) -> bool:
    """Whether a round ran to its end (or was stopped), rather than being cut off."""
    try:
        return bool(read(id).get("over"))
    except (NotFound, ValueError):
        return False


def recording(id: str) -> Path | None:
    p = path(id)
    return next((p.with_suffix(s) for s in (".m4a", ".wav") if p.with_suffix(s).exists()), None)


def captions(id: str) -> Path | None:
    p = path(id).with_suffix(".vtt")
    return p if p.exists() else None


def sentences(id: str) -> Path:
    """Where a live round keeps each spoken sentence until the whole recording is made."""
    return path(id).with_suffix(".audio")


def summaries(limit: int = 200) -> list[dict]:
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
                    "finished": bool(r.get("ballots") or r.get("winner") or r.get("error"))})
    return out
