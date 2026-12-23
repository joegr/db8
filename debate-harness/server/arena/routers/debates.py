"""Rounds: start one, follow it live, take turns in it, and read or hear it afterwards.

Rounds run in this server (DEBATE_RUN_ROUNDS=here, the local default: live.py) or on workers (gateway.py). The views
are async, so that under an ASGI server many pages share each web server; anything that blocks runs off its loop.
"""
import json

from django.conf import settings
from django.core.handlers.asgi import ASGIRequest
from django.http import HttpRequest, HttpResponse, StreamingHttpResponse
from ninja import Router, Status
from ninja.errors import HttpError

from accounts import limits
from debate_site.db import off                  # a thread, and its database connection given back after

from .. import gateway, ledger, live, memory, quotas, store
from ..auth import owner
from ..schemas import AnswerIn, DebateIn, PlayedIn, SoundIn
from .cards import card_set

router = Router(tags=["debates"])


def workers() -> bool:
    return settings.RUN_ROUNDS == "workers"


def _live(id: str) -> live.Round:
    r = live.get(id)
    if not r:
        raise HttpError(404, "that round isn't running on this server")
    return r


def _owner_of(id: str) -> int | None:
    """Who a round belongs to, wherever it is: running here, with a worker or waiting for one, kept in Redis to be
    resumed, or saved. NotFound if nowhere."""
    store.check(id)
    if (r := live.get(id)):
        return r.owner
    if workers() and (st := gateway.summary(id)):
        return st.get("owner")
    if (setup := memory.setup(id)) is not None:
        return setup.get("owner")
    return store.owner_of(id)


def _mine(request: HttpRequest, id: str) -> str:
    """The round, if this person may see and take part in it: their own (staff: anyone's). Someone else's answers
    404, as one that doesn't exist does: a round's name says nothing of whether it is there."""
    store.check(id)
    if settings.ACCOUNTS and not request.user.is_staff and _owner_of(id) != request.user.pk:
        raise store.NotFound(id)
    return id


@router.get("/debates")
async def list_debates(request: HttpRequest):
    who = owner(request)
    anyone = who is None

    def listing():
        if workers():
            return {**gateway.listing(who), "rounds": store.summaries(owner=who), "memory": memory.status()}
        r = live.current()
        mine = r if r and (anyone or r.owner == who) else None
        return {"live": mine.summary() if mine else None, "rounds": store.summaries(owner=who),
                "unfinished": [x for x in live.unfinished() if anyone or x.get("owner") == who], "memory": memory.status()}
    return await off(listing)


def _pool(body: DebateIn) -> list[dict]:
    from debate_harness import evidence
    return evidence.relevant(card_set(body.cards), body.motion, body.card_limit) if body.cards else []


@router.post("/debates", response={201: dict})
async def start(request: HttpRequest, body: DebateIn):
    return Status(201, await off(lambda: begin(request, body, _pool(body), body.cards)))


def begin(request: HttpRequest, body: DebateIn, pool: list[dict], card_set: str | None) -> dict:
    """Start a round with the cards in `pool`, for whoever asks, within what they may use and spend."""
    who = owner(request)
    if settings.ACCOUNTS:
        limits.limit(request, "start")
    _affordable(who)
    if settings.ACCOUNTS:
        quotas.start(request.user)
    try:
        if workers():
            return gateway.start(body, pool, card_set, owner=who)
        return live.start(body, pool, card_set, owner=who).summary()
    except Exception:
        quotas.give_back(request.user if settings.ACCOUNTS else None)
        raise


def _affordable(who: int | None) -> None:
    """Start nothing, and resume nothing, once the day's money is spent (ledger.py)."""
    if (why := ledger.day_over(who)):
        raise limits.Throttled(quotas.until_tomorrow(), why)


@router.post("/debates/warm", response={202: dict})
async def warm(request: HttpRequest, body: DebateIn):
    """The round on the form, not started yet: the model reads its first prompt now, so the first speech starts at
    once when it is. Skipped while a round runs or another warm-up does, and with workers (hosted models cache the
    shared start of their prompts on their own)."""
    if workers():
        return Status(202, {"warming": False})
    return Status(202, {"warming": await off(lambda: live.warm(body, _pool(body)))})


@router.post("/debates/{id}/resume", response={201: dict})
async def resume(request: HttpRequest, id: str):
    """Go on with a round that paused, or that the server stopped in the middle of (GET /debates lists them as
    unfinished)."""
    def go():
        _mine(request, id)
        _affordable(owner(request))
        if settings.ACCOUNTS:
            quotas.one_at_a_time(request.user, id)
        return gateway.resume(id) if workers() else live.resume(id).summary()
    return Status(201, await off(go))


@router.get("/debates/{id}")
async def one(request: HttpRequest, id: str, tokens: bool = False):
    """A round as it stands: finished, or still going (its turns so far)."""
    return await off(_one, request, id, tokens)


def _one(request: HttpRequest, id: str, tokens: bool) -> dict:
    _mine(request, id)
    if workers():
        out = gateway.one(id) or {**store.read(id), "live": None, "unfinished": False}
        return _finish_one(id, out, tokens)
    r = live.get(id)
    if r and (not r.finished or r.result is None):
        out = {**(r.result or {"motion": r.body.motion, "format": r.body.format, "seats": r.labels, "transcript": [],
                               "notes": [], "ballots": []}), "live": r.summary()}
        out["notes"] = [n for n in out.get("notes", []) if not r.persons or n["side"] in r.persons]
    else:
        kept = next((x for x in live.unfinished() if x["id"] == id), None)
        try:
            out = {**store.read(id), "live": None, "unfinished": kept is not None, "paused": (kept or {}).get("paused")}
        except store.NotFound:
            if not kept:
                raise
            out = {**kept, "transcript": [], "notes": [], "ballots": [], "live": None, "unfinished": True}      # cut off in its first turn
    return _finish_one(id, out, tokens)


def _with_tokens(e: dict, r: dict) -> dict:
    """A turn with the card span each of its tokens reads: made now, not kept (rounds from before that have it)."""
    if "token_map" in e or not e.get("citation") or not r.get("card_set"):
        return e
    from debate_harness import evidence
    ids = set(r.get("cards") or [])
    return {**e, "token_map": evidence.token_map(e, {c["id"]: c for c in card_set(r["card_set"]) if c["id"] in ids})}


def _finish_one(id: str, out: dict, tokens: bool) -> dict:
    out["transcript"] = [_with_tokens(x, out) if tokens else live.public(x) for x in out.get("transcript", [])]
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


@router.delete("/debates/{id}", response={204: None})
async def discard(request: HttpRequest, id: str):
    """Forget a round for good: its words, cards and sound. One still going is stopped first."""
    def go():
        _mine(request, id)
        if workers():
            if gateway.one(id):
                gateway.stop(id)
                raise HttpError(409, "The round is stopping. Try again in a moment.")
        elif not live.discard(id):
            raise HttpError(409, "The round is stopping. Try again in a moment.")
        store.forget(id)
    await off(go)
    return Status(204, None)


@router.get("/debates/{id}/recording")
async def recording(request: HttpRequest, id: str):
    def read():
        name = store.recording(_mine(request, id))
        if not name:
            raise HttpError(404, "no recording")
        with store.open_file(name) as f:
            return name, f.read()
    name, data = await off(read)
    r = HttpResponse(data, content_type="audio/mp4" if name.endswith(".m4a") else "audio/wav")
    r["Cache-Control"] = "private, max-age=3600"
    return r


@router.get("/debates/{id}/captions")
async def captions(request: HttpRequest, id: str):
    def read():
        name = store.captions(_mine(request, id))
        if not name:
            raise HttpError(404, "no captions")
        with store.open_file(name) as f:
            return f.read().decode("utf-8")
    return HttpResponse(await off(read), content_type="text/vtt; charset=utf-8")


# ---------------------------------------------------------------- live

@router.get("/debates/{id}/events")
async def events(request: HttpRequest, id: str, after: int = 0):
    """The round's log as server-sent events, from number `after` on; it ends when the round does. While a round waits
    for a worker, an unnumbered "queued" event gives its place in line."""
    asgi = isinstance(request, ASGIRequest)     # an ASGI server streams only async iterators; WSGI only plain ones
    await off(_mine, request, id)
    if workers():
        if not await off(gateway.bus.known, store.check(id)):
            raise HttpError(404, "that round isn't running")
        stream = gateway.afeed(id, after) if asgi else gateway.feed(id, after)
    else:
        r = _live(id)
        stream = _alive(r, after) if asgi else _feed(r, after)
    resp = StreamingHttpResponse(stream, content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp


def _feed(r: live.Round, after: int):
    seq = max(0, after)
    yield "retry: 1500\n\n"
    while True:
        r.saw()
        got = r.after(seq, timeout=live.beat())
        for e in got:
            yield f"id: {e['seq']}\ndata: {json.dumps(e)}\n\n"
            seq = e["seq"] + 1
        if not got:
            yield ": still here\n\n"
        if r.finished and seq >= len(r.events):
            return


async def _alive(r: live.Round, after: int):
    seq = max(0, after)
    yield "retry: 1500\n\n"
    while True:
        r.saw()
        got = await off(r.after, seq, live.beat())
        for e in got:
            yield f"id: {e['seq']}\ndata: {json.dumps(e)}\n\n"
            seq = e["seq"] + 1
        if not got:
            yield ": still here\n\n"
        if r.finished and seq >= len(r.events):
            return


@router.post("/debates/{id}/answer", response={202: dict})
async def answer(request: HttpRequest, id: str, body: AnswerIn):
    await off(_mine, request, id)
    if workers():
        await off(gateway.answer, store.check(id), body.text, body.turn_id)
    else:
        _live(id).answer(body.text, body.turn_id)
    return Status(202, {"ok": True})


@router.post("/debates/{id}/mic", response={202: dict})
async def mic(request: HttpRequest, id: str):
    """A piece of the person's speech: raw 16-bit little-endian mono PCM at 16 kHz, a fraction of a second long."""
    if request.content_type != "application/octet-stream":
        raise HttpError(415, "send audio as application/octet-stream: 16-bit mono PCM at 16 kHz")
    await off(_mine, request, id)
    if workers():
        await off(gateway.hear, store.check(id), request.body)
    else:
        _live(id).hear(request.body)
    return Status(202, {"ok": True})


@router.post("/debates/{id}/mic/done", response={202: dict})
async def mic_done(request: HttpRequest, id: str):
    await off(_mine, request, id)
    if workers():
        await off(gateway.heard_all, store.check(id))
    else:
        _live(id).heard_all()
    return Status(202, {"ok": True})


@router.post("/debates/{id}/played", response={202: dict})
async def played(request: HttpRequest, id: str, body: PlayedIn):
    await off(_mine, request, id)
    if workers():
        await off(gateway.played, store.check(id), body.n, body.ago, body.before)
    else:
        _live(id).played(body.n, body.ago, body.before)
    return Status(202, {"ok": True})


@router.post("/debates/{id}/sound", response={202: dict})
async def sound(request: HttpRequest, id: str, body: SoundIn):
    """Whether this page plays the round's sound. While none does, a voice that is paid for keeps quiet."""
    await off(_mine, request, id)
    if workers():
        await off(gateway.sound, store.check(id), body.page, body.on)
    else:
        _live(id).sound(body.page, body.on)
    return Status(202, {"ok": True})


@router.get("/debates/{id}/audio/{int:n}")
async def sentence(request: HttpRequest, id: str, n: int):
    await off(_mine, request, id)
    try:
        data = await off(gateway.audio, id, n) if workers() else await off(_live(id).audio, n)
    except ValueError as e:
        raise HttpError(404, str(e)) from None
    r = HttpResponse(data, content_type="audio/wav")
    r["Cache-Control"] = "private, max-age=3600"
    return r


@router.post("/debates/{id}/stop", response={202: dict})
async def stop(request: HttpRequest, id: str):
    await off(_mine, request, id)
    if workers():
        await off(gateway.stop, store.check(id))
    else:
        _live(id).stop()
    return Status(202, {"ok": True})
