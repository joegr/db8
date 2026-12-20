"""Rounds: start one, follow it live, take turns in it, and read or hear it afterwards."""
import json

from django.http import FileResponse, HttpRequest, HttpResponse, StreamingHttpResponse
from ninja import Router, Status
from ninja.errors import HttpError

from .. import live, memory, store
from ..schemas import AnswerIn, DebateIn, PlayedIn
from .cards import card_set

router = Router(tags=["debates"])


def _live(id: str) -> live.Round:
    r = live.get(id)
    if not r:
        raise HttpError(404, "that round isn't running on this server")
    return r


@router.get("/debates")
def list_debates(request: HttpRequest):
    r = live.current()
    return {"live": r.summary() if r else None, "rounds": store.summaries(), "unfinished": live.unfinished(), "memory": memory.status()}


def _pool(body: DebateIn) -> list[dict]:
    from debate_harness import evidence
    return evidence.relevant(card_set(body.cards), body.motion, body.card_limit) if body.cards else []


@router.post("/debates", response={201: dict})
def start(request: HttpRequest, body: DebateIn):
    r = live.start(body, _pool(body), body.cards)
    return Status(201, r.summary())


@router.post("/debates/warm", response={202: dict})
def warm(request: HttpRequest, body: DebateIn):
    """The round on the form, not started yet: the model reads its first prompt now, so the first speech starts at
    once when it is. Skipped while a round runs or another warm-up does."""
    return Status(202, {"warming": live.warm(body, _pool(body))})


@router.post("/debates/{id}/resume", response={201: dict})
def resume(request: HttpRequest, id: str):
    """Go on with a round the server stopped in the middle of (GET /debates lists them as unfinished)."""
    return Status(201, live.resume(id).summary())


@router.get("/debates/{id}")
def one(request: HttpRequest, id: str, tokens: bool = False):
    """A round as it stands: finished, or still going (its turns so far)."""
    r = live.get(id)
    if r and (not r.finished or r.result is None):
        out = {**(r.result or {"motion": r.body.motion, "format": r.body.format, "seats": r.labels, "transcript": [],
                               "notes": [], "ballots": []}), "live": r.summary()}
        out["notes"] = [n for n in out.get("notes", []) if not r.persons or n["side"] in r.persons]
    else:
        kept = next((x for x in live.unfinished() if x["id"] == id), None)
        try:
            out = {**store.read(id), "live": None, "unfinished": kept is not None}
        except store.NotFound:
            if not kept:
                raise
            out = {**kept, "transcript": [], "notes": [], "ballots": [], "live": None, "unfinished": True}      # cut off in its first turn
    out["transcript"] = [x if tokens else live.public(x) for x in out.get("transcript", [])]
    out["recording"] = f"/api/debates/{id}/recording" if store.recording(id) else None
    out["captions"] = f"/api/debates/{id}/captions" if store.captions(id) else None
    if out.get("card_set") and out.get("cards"):
        ids = set(out["cards"])
        if out.get("retrieve"):             # cards given turn by turn: show those the round was given or quoted
            ids = {i for e in out.get("transcript", []) for i in [*e.get("cards_given", []), *(q["card"] for q in e.get("quotes") or [])]}
        try:
            out["card_texts"] = [{k: c.get(k) for k in ("id", "title", "cite", "url", "text")} for c in card_set(out["card_set"]) if c["id"] in ids]
        except HttpError:
            out["card_texts"] = []
    return out


@router.get("/debates/{id}/recording")
def recording(request: HttpRequest, id: str):
    f = store.recording(id)
    if not f:
        raise HttpError(404, "no recording")
    return FileResponse(open(f, "rb"), content_type="audio/mp4" if f.suffix == ".m4a" else "audio/wav")


@router.get("/debates/{id}/captions")
def captions(request: HttpRequest, id: str):
    f = store.captions(id)
    if not f:
        raise HttpError(404, "no captions")
    return HttpResponse(f.read_text(encoding="utf-8"), content_type="text/vtt; charset=utf-8")


# ---------------------------------------------------------------- live

@router.get("/debates/{id}/events")
def events(request: HttpRequest, id: str, after: int = 0):
    """The round's log as server-sent events, from number `after` on; it ends when the round does."""
    r = _live(id)

    def stream():
        seq = max(0, after)
        yield "retry: 1500\n\n"
        while True:
            got = r.after(seq, timeout=15)
            for e in got:
                yield f"id: {e['seq']}\ndata: {json.dumps(e)}\n\n"
                seq = e["seq"] + 1
            if not got:
                yield ": still here\n\n"
            if r.finished and seq >= len(r.events):
                return
    resp = StreamingHttpResponse(stream(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp


@router.post("/debates/{id}/answer", response={202: dict})
def answer(request: HttpRequest, id: str, body: AnswerIn):
    _live(id).answer(body.text, body.turn_id)
    return Status(202, {"ok": True})


@router.post("/debates/{id}/mic", response={202: dict})
def mic(request: HttpRequest, id: str):
    """A piece of the person's speech: raw 16-bit little-endian mono PCM at 16 kHz, a fraction of a second long."""
    if request.content_type != "application/octet-stream":
        raise HttpError(415, "send audio as application/octet-stream: 16-bit mono PCM at 16 kHz")
    _live(id).hear(request.body)
    return Status(202, {"ok": True})


@router.post("/debates/{id}/mic/done", response={202: dict})
def mic_done(request: HttpRequest, id: str):
    _live(id).heard_all()
    return Status(202, {"ok": True})


@router.post("/debates/{id}/played", response={202: dict})
def played(request: HttpRequest, id: str, body: PlayedIn):
    _live(id).played(body.n)
    return Status(202, {"ok": True})


@router.get("/debates/{id}/audio/{int:n}")
def sentence(request: HttpRequest, id: str, n: int):
    try:
        data = _live(id).audio(n)
    except ValueError as e:
        raise HttpError(404, str(e)) from None
    r = HttpResponse(data, content_type="audio/wav")
    r["Cache-Control"] = "private, max-age=3600"
    return r


@router.post("/debates/{id}/stop", response={202: dict})
def stop(request: HttpRequest, id: str):
    _live(id).stop()
    return Status(202, {"ok": True})
