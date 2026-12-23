"""The arena's API.

What a visitor can see without signing in: the library, the chain, and the results of people against the computer.
Everything about a debate itself needs a signed-in member of that debate; anyone else is told it doesn't exist.
"""
import asyncio
import logging
import os
import re
import secrets
import time
from calendar import timegm
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import cards as C
from . import computer, rules
from .harness import evidence, export_cards, spoken_rounds, together
from .crypto import Tampered, unb64, verify
from .live import JUDGE_WAIT, NO_SHOW, Live, own_redis
from .store import Store, code_hash, now, slug

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("arena")
HANDLE = re.compile(r"[a-z0-9][a-z0-9_-]{2,19}")
RESERVED = {"open", "computer", "server", "pro", "con", "judge", "admin", "cardbot", "arena"}
SESSION_HOURS, MAX_ACTIVE = 12, 3
# What a person may put in these, and nothing more: an extra field is shown to nobody, and could be nested too deeply to read back.
FIELDS = {"turn": {"slot", "segments"}, "forfeit": {"side", "why"}, "ballot": {"winner", "points", "reason"}}
# Limits by address are set for a school or club behind one network. Guessing is limited by person instead.
SIGNUPS_AN_HOUR, SIGNINS_A_MINUTE = 500, 600


def seconds(at: str) -> int:
    return timegm(time.strptime(at, "%Y-%m-%dT%H:%M:%SZ"))


class SignUp(BaseModel):
    handle: str = Field(max_length=40)
    key: str = Field(max_length=64)
    sig: str = Field(max_length=120)


class SignIn(BaseModel):
    handle: str = Field(max_length=40)
    nonce: str = Field(max_length=64)
    sig: str = Field(max_length=120)


class Signed(BaseModel):
    core: dict
    sig: str = Field(max_length=120)
    code: str | None = Field(None, max_length=40)


class Text(BaseModel):
    text: str = Field(max_length=60000)
    fit: bool = False           # cut it to the word limit, as when time runs out


class Confirm(BaseModel):
    ended: str = Field(max_length=64)
    winner: str | None = Field(None, max_length=60)
    sig: str = Field(max_length=120)


class Motion(BaseModel):
    motion: str = Field(min_length=8, max_length=160)


class Review(BaseModel):
    approve: bool


def create_app(data: Path, library: Path | None = None, redis_url: str | None = None, run: bool = True) -> FastAPI:
    data.mkdir(parents=True, exist_ok=True)
    store = Store(data)
    if library and library.exists():
        log.info("library: %d new cards", store.load_library(library))
    child, url = (None, redis_url) if redis_url else own_redis(data / "redis")
    live = Live(store, url)

    def limit(what: str, who: str, most: int, window: int) -> None:
        if not live.limit(what, who, most, window):
            raise HTTPException(429, "Too many tries. Wait a little.")

    @asynccontextmanager
    async def lifespan(_):
        app.state.wait = redis.asyncio.Redis.from_url(url)
        if run:
            live.start()
        yield
        live.stopping = True
        await app.state.wait.aclose()
        if child:
            child.terminate()
            child.wait(10)

    app = FastAPI(title="Scythe Arena", version="1", lifespan=lifespan)
    app.state.store, app.state.live = store, live

    @app.middleware("http")
    async def guard(request: Request, call_next):
        size = request.headers.get("content-length", "0")
        if request.method == "POST" and (not size.isdigit() or int(size) > 300_000 or "transfer-encoding" in request.headers):
            return JSONResponse({"detail": "That is too large."}, 413)
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        if "/api/" in request.url.path:
            r.headers["Cache-Control"] = "no-store"
        elif not "/docs" in request.url.path:
            r.headers["Cache-Control"] = "no-cache"
            r.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                                                    "form-action 'none'; frame-ancestors 'none'")
        return r

    @app.exception_handler(rules.Broken)
    @app.exception_handler(C.BadCard)
    async def refused(_, x):
        return JSONResponse({"detail": str(x)[:1].upper() + str(x)[1:] + ".", **({"moved": True} if isinstance(x, rules.Moved) else {})}, 409)

    @app.exception_handler(Tampered)
    async def tampered(_, x):
        return JSONResponse({"detail": f"This record has been altered: {x}."}, 500)

    def ip(request: Request) -> str:
        return request.client.host if request.client else "?"

    def maybe(authorization: str = Header("")) -> str | None:
        return live.who(code_hash(authorization.removeprefix("Bearer "))) if authorization else None

    def me(handle: str | None = Depends(maybe)) -> str:
        if not handle:
            raise HTTPException(401, "Sign in first.")
        return handle

    def admin(handle: str = Depends(me)) -> str:
        if not store.one("SELECT admin FROM accounts WHERE handle=?", handle)["admin"]:
            raise HTTPException(403, "Only an organizer of the library can do that.")
        return handle

    def motion_of(topic: str) -> str:
        r = store.one("SELECT motion FROM topics WHERE id=?", topic)
        if not r:
            raise HTTPException(404, "There is no such topic.")
        return r["motion"]

    # ------------------------------------------------------------ accounts: a key pair, no password, no email

    @app.post("/api/accounts")
    def sign_up(b: SignUp, request: Request):
        limit("signup", ip(request), SIGNUPS_AN_HOUR, 3600)
        if not HANDLE.fullmatch(b.handle) or b.handle in RESERVED:
            raise HTTPException(422, "A name is 3 to 20 small letters, digits, - or _.")
        try:
            good = len(unb64(b.key)) == 32
        except ValueError:
            good = False
        if not good or not verify(b.key, "register", {"handle": b.handle, "arena": store.keys.public}, b.sig):
            raise HTTPException(422, "The key didn't sign for this name.")
        with store.write():
            if store.one("SELECT 1 FROM accounts WHERE handle=? OR key=?", b.handle, b.key):
                raise HTTPException(409, "That name is taken.")
            sealed = store.add_account(b.handle, b.key)
        return {"handle": b.handle, "sealed": sealed}

    @app.post("/api/challenge")
    def challenge(request: Request):
        limit("challenge", ip(request), 2 * SIGNINS_A_MINUTE, 60)
        return {"nonce": live.nonce(), "arena": store.keys.public}

    @app.post("/api/sessions")
    def sign_in(b: SignIn, request: Request):
        limit("signin", ip(request), SIGNINS_A_MINUTE, 60)
        fresh = live.spend_nonce(b.nonce)
        r = store.one("SELECT key FROM accounts WHERE handle=?", b.handle)
        if not fresh or not r or not verify(r["key"], "login", {"handle": b.handle, "nonce": b.nonce, "arena": store.keys.public}, b.sig):
            raise HTTPException(401, "That key doesn't match that name.")
        token = secrets.token_urlsafe(32)
        live.sign_in(code_hash(token), b.handle, SESSION_HOURS * 3600)
        return {"token": token}

    @app.get("/api/me")
    def who(handle: str = Depends(me)):
        mine = [r for r in store.results() if r["human"] == handle]
        row = next((p for p in rules.standings(store.results())["people"] if p["name"] == handle), None)
        return {"handle": handle, "admin": bool(store.one("SELECT admin FROM accounts WHERE handle=?", handle)["admin"]), "standing": row, "results": mine[::-1][:20]}

    # ------------------------------------------------------------ public: results, library, chain

    @app.get("/api/home")
    def home():
        results = store.results()
        s = rules.standings(results)
        n = store.one("SELECT COUNT(*) n, SUM(json_extract(record,'$.kind')='evidence') e FROM cards WHERE status='public'")
        return {"people": s["people"][:50], "computers": s["computers"], "results": results[::-1][:20], "rounds": len(results),
                "human_wins": sum(r["winner"] == r["side"] for r in results), "topics": store.one("SELECT COUNT(*) n FROM topics")["n"],
                "cards": n["n"], "evidence": n["e"] or 0, "head": store.head()}

    @app.get("/api/setup")
    def setup():
        return {"formats": rules.formats(), "computers": [{"id": f"computer:{computer.MODEL}", "ready": computer.available()},
                {"id": f"computer:{computer.CARDBOT}", "ready": True}], "judge": f"computer:{computer.MODEL}"}

    @app.get("/api/topics")
    def topics():
        s = rules.standings(store.results())["topics"]
        counts = {(r["topic"], r["side"]): r["n"] for r in store.all("SELECT topic, side, COUNT(*) n FROM cards WHERE status='public' GROUP BY topic, side")}
        return [{"id": r["id"], "motion": r["motion"], "pro": counts.get((r["id"], "pro"), 0), "con": counts.get((r["id"], "con"), 0),
                 "record": s.get(r["id"])} for r in store.all("SELECT * FROM topics ORDER BY motion")]

    @app.post("/api/topics")
    def add_topic(b: Motion, _: str = Depends(admin)):
        motion = " ".join(b.motion.split())
        if len(slug(motion)) < 3:
            raise HTTPException(422, "Write the motion as a sentence.")
        with store.write():
            if store.one("SELECT 1 FROM topics WHERE id=? OR motion=?", slug(motion), motion):
                raise HTTPException(409, "That topic is there already.")
            store.db.execute("INSERT INTO topics VALUES(?,?)", (slug(motion), motion))
        return {"id": slug(motion)}

    @app.get("/api/topics/{topic}")
    def topic_page(topic: str, handle: str | None = Depends(maybe)):
        motion, results, use = motion_of(topic), store.results(), store.use()
        cards = [{**{k: v for k, v in c.items() if k != "owner"}, "mine": bool(handle) and c["owner"] == handle, "use": use.get(n)}
                 for n, c in store.usable(topic, handle).items()]
        return {"id": topic, "motion": motion, "record": rules.standings(results)["topics"].get(topic), "cards": cards,
                "results": [r for r in results if r["topic"] == topic][::-1][:50]}

    @app.get("/api/search")
    def search(q: str, request: Request, handle: str | None = Depends(maybe)):
        limit("search", ip(request), 120, 60)
        words = q[:200].lower().split()[:8]
        if not words:
            return []
        like = " AND ".join(["lower(record) LIKE ? ESCAPE '\\'"] * len(words))
        args = ["%" + re.sub(r"([%_\\])", r"\\\1", w) + "%" for w in words]
        rows = [store._card(r) for r in store.all(f"SELECT * FROM cards WHERE (status='public' OR owner=?) AND {like} LIMIT 400", handle, *args)]
        return [{k: v for k, v in c.items() if k != "owner"} for c in evidence().relevant(rows, q, 40)]

    @app.get("/api/cards/{n}")
    def one_card(n: int, handle: str | None = Depends(maybe)):
        r = store.one("SELECT * FROM cards WHERE id=?", n)
        if not r or not (r["status"] == "public" or (handle and r["owner"] == handle)):
            raise HTTPException(404, "There is no such card.")
        c = store._card(r)
        mine = bool(handle) and c.pop("owner") == handle
        c.pop("owner", None)
        return {**c, "mine": mine, "use": store.use().get(n), "motion": motion_of(c["topic"])}

    @app.get("/api/chain/headers")
    def headers(start: int = 0):
        """The chain without its contents: enough to see that it carries on from the last block a device saw."""
        return {"authority": store.keys.public, "head": store.head(), "blocks": store.headers(max(0, start), 2000)}

    @app.get("/api/chain")
    def chain(start: int = 0, count: int = 200):
        return {"authority": store.keys.public, "head": store.head(), "blocks": store.blocks(max(0, start), min(max(1, count), 500))}

    # ------------------------------------------------------------ cutting cards

    @app.post("/api/segment")
    def segment(b: Text, handle: str = Depends(me)):
        return C.segment(b.text)

    @app.post("/api/cards")
    def cut(b: dict, handle: str = Depends(me)):
        limit("cut", handle, 200, 3600)
        card = C.clean_card(b)
        motion_of(card["topic"])
        return {"id": store.add_cards([card], handle, "private")[0]}

    @app.post("/api/cards/{n}/offer")
    def offer(n: int, handle: str = Depends(me)):
        r = store.one("SELECT owner, status FROM cards WHERE id=?", n)
        if not r or r["owner"] != handle or r["status"] != "private":
            raise HTTPException(404, "There is no such card of yours to offer.")
        store.set_status(n, "pending")
        return {"status": "pending"}

    @app.get("/api/review")
    def queue(_: str = Depends(admin)):
        return [{**store._card(r), "motion": motion_of(r["topic"])} for r in store.all("SELECT * FROM cards WHERE status='pending' ORDER BY id")]

    @app.post("/api/cards/{n}/review")
    def review(n: int, b: Review, _: str = Depends(admin)):
        r = store.one("SELECT status FROM cards WHERE id=?", n)
        if not r or r["status"] != "pending":
            raise HTTPException(404, "That card isn't waiting.")
        store.set_status(n, "public" if b.approve else "private")
        return {"ok": True}

    # ------------------------------------------------------------ private records

    def mine(n: str, handle: str, kind: str):
        r = store.one("SELECT kind FROM logs WHERE id=?", n)
        if not r or r["kind"] != kind or not store.member(n, handle):
            raise HTTPException(404, "There is no such debate." if kind == "debate" else "There is no such tournament.")

    def view(n: str, handle: str) -> dict:
        st = store.state(n)
        if st["stage"] == "invalid":
            return {"id": n, "stage": "invalid", "error": st["error"]}
        roles = [s for s in rules.SIDES if st["players"][s] == handle] + (["judge"] if st["judge"] == handle else [])
        person_judge = not rules.is_computer(st["judge"])
        read = {s["read"] for t in st["turns"] for s in t["segments"] if "read" in s}
        slots = rules.FORMATS[st["format"]].slots
        return {"id": n, **{k: st[k] for k in ("stage", "topic", "motion", "format", "players", "judge", "tournament", "due", "winner", "decided", "ballot", "seq", "head")},
                "turns": [{**t, "name": slots[t["slot"]].name, "kind": slots[t["slot"]].kind, "words": C.word_count(t["segments"]), "read_share": C.read_share(t["segments"])}
                          for t in st["turns"]],
                "why": st.get("why"), "prep": rules.FORMATS[st["format"]].prep, "role": roles[0] if roles else "guest",
                "cards": [store.card(c) for c in sorted(read)],
                "codes": store.codes(n) if st["by"] == handle else {},
                "can_replace_judge": st["stage"] == "judging" and person_judge and roles[:1] != ["judge"] and time.time() > seconds(st["since"]) + JUDGE_WAIT,
                "public": rules.against_computer(st) is not None, "live": live.view(n), "waited": live.waited(n, handle), "no_show": NO_SHOW, "meet_by": live.meet_by(n), "confirmed": list(store.confirms(n))}

    @app.get("/api/debates")
    def debates(handle: str = Depends(me)):
        out = []
        for r in store.all("SELECT l.id, l.kind FROM logs l JOIN members m ON m.log=l.id WHERE m.handle=? ORDER BY l.active DESC, l.rowid DESC LIMIT 100", handle):
            st = store.state(r["id"])
            row = {"id": r["id"], "kind": r["kind"], "stage": st["stage"]}
            if st["stage"] != "invalid":
                row["unconfirmed"] = r["kind"] == "debate" and st["stage"] in ("complete", "void") and handle in st["players"].values() and handle not in store.confirms(r["id"])
                row |= {k: st.get(k) for k in ("motion", "topic", "name", "players", "winner", "champion", "tournament", "judge", "organizer")}
                row["yours"] = bool((st.get("due") or {}).get("who") == handle or (st["stage"] == "judging" and st["judge"] == handle))
            out.append(row)
        return out

    def enter(n: str, handle: str) -> dict:
        mine(n, handle, "debate")
        live.here(n, handle, store.state(n))
        return view(n, handle)

    async def left(request: Request) -> None:
        """Returns once the page has closed the request."""
        while (await request.receive())["type"] != "http.disconnect":
            pass

    @app.get("/api/debates/{n}")
    async def debate(n: str, request: Request, after: int = -1, handle: str = Depends(me)):
        """A debate. With `after`, the version a page has, it waits up to ten seconds for a newer one, as Scythe's live
        rounds do. Having it open is what tells the clock a debater is in the room."""
        if after >= 0:
            await run_in_threadpool(enter, n, handle)
            gone = asyncio.create_task(left(request))
            for _ in range(50):
                if gone.done() or int(await app.state.wait.get(f"{live.p}ver:{n}") or 0) != after:
                    break
                await asyncio.sleep(0.2)
            if gone.done():                                 # they closed it while it waited, so this isn't being here
                return {}
            gone.cancel()
        return await run_in_threadpool(enter, n, handle)

    @app.post("/api/debates/{n}/begin")
    def begin(n: str, handle: str = Depends(me)):
        """A debater's first word: their prep stops and their speech clock starts."""
        mine(n, handle, "debate")
        st = store.state(n)
        rules.need(st["stage"] == "round" and st["due"]["who"] == handle, "it isn't your turn")
        live.clock.begin(n, st["due"]["slot"])
        live.changed(n)
        return live.view(n)

    @app.post("/api/debates/{n}/claim")
    def claim(n: str, handle: str = Depends(me)):
        """The other debater never came."""
        mine(n, handle, "debate")
        st = store.state(n)
        side = next((s for s in rules.SIDES if st.get("players", {}).get(s) == handle), None)
        rules.need(not st.get("tournament"), "a tournament's match is settled by itself when its time is up")
        rules.need(st["stage"] == "round" and side and live.waited(n, handle) >= NO_SHOW, "they still have time to come")
        store.server_event(n, "forfeit", {"side": rules.other(side), "why": "absent"})
        live.kick(n)
        live.changed(n)
        return view(n, handle)

    @app.post("/api/debates/{n}/confirm")
    def confirm(n: str, b: Confirm, handle: str = Depends(me)):
        """A debater's device has checked the finished record, and signs for how it ended."""
        mine(n, handle, "debate")
        store.confirm(n, handle, b.ended, b.winner, b.sig)
        return {"confirmed": list(store.confirms(n))}

    @app.get("/api/debates/{n}/record")
    def record(n: str, handle: str = Depends(me)):
        mine(n, handle, "debate")
        return store.record(n)

    @app.post("/api/debates/{n}/check")
    def check(n: str, b: Text, handle: str = Depends(me)):
        """What someone wrote, as Scythe segments: what will be signed and heard."""
        mine(n, handle, "debate")
        limit("check", handle, 240, 60)
        st = store.state(n)
        if st["stage"] != "round":
            raise rules.Broken("no speech is due")
        text, words = b.text[:12000], st["due"]["words"]
        got = C.cite(text, in_reach(st, handle))
        while b.fit and C.word_count(got["segments"]) > st["due"]["words"] and words > 10:
            got = C.cite(computer.fit(text, words), in_reach(st, handle))
            words -= 5
        return {**got, "words": C.word_count(got["segments"]), "read_share": C.read_share(got["segments"])}

    def in_reach(st: dict, handle: str) -> dict[int, dict]:
        """Cards a debater may read: the library's on this topic, their own, and any already read in this debate."""
        read = {s["read"] for t in st["turns"] for s in t["segments"] if "read" in s}
        return {**{n: store.card(n) for n in read}, **store.usable(st["topic"], handle)}

    @app.post("/api/debates/{n}/computer-judge")
    def replace_judge(n: str, handle: str = Depends(me)):
        mine(n, handle, "debate")
        if not view(n, handle).get("can_replace_judge"):
            raise rules.Broken("the judge still has time")
        store.server_event(n, "judge", {"to": f"computer:{computer.MODEL}"})
        live.kick(n)
        live.changed(n)
        return view(n, handle)

    @app.get("/api/tournaments/{n}/record")
    def bracket(n: str, handle: str = Depends(me)):
        mine(n, handle, "tournament")
        rules.need(store.state(n)["stage"] != "invalid", "this record is frozen")
        return store.bracket(n)

    @app.get("/api/tournaments/{n}")
    def tournament(n: str, handle: str = Depends(me)):
        mine(n, handle, "tournament")
        st = store.state(n)
        if st["stage"] == "invalid":
            return {"id": n, "stage": "invalid", "error": st["error"]}
        # A match is private to its own debaters and judge, even from others in the tournament.
        yours = {r["id"] for r in store.all("SELECT l.id FROM logs l JOIN members m ON m.log=l.id WHERE l.tournament=? AND m.handle=?", n, handle)}
        for r in st["rounds"]:
            for m in r["matches"]:
                if st["organizer"] == handle and st["stage"] == "round" and not rules.decided(m) and store.frozen(rules.debate_of(n, m)):
                    m["frozen"] = rules.debate_of(n, m)
                if (d := rules.debate_of(n, m)) in yours:
                    m["debate"], m["meet_by"] = d, live.meet_by(d)
        return {"id": n, **st, "role": "organizer" if st["organizer"] == handle else "entrant",
                "codes": store.codes(n) if st["organizer"] == handle else {}}

    @app.post("/api/invitations")
    def look(b: Text, handle: str = Depends(me)):
        limit("invite", handle, 60, 60)         # a code is 60 random bits
        r = store.by_code(b.text)
        if not r:
            raise HTTPException(404, "That code doesn't open anything. It may have been used.")
        st = store.state(r["log"])
        if st["stage"] == "invalid":
            raise rules.Broken("that record has been altered")
        kind = store.one("SELECT kind FROM logs WHERE id=?", r["log"])["kind"]
        side = next((s for s in rules.SIDES if st.get("players", {}).get(s) == rules.OPEN), None) if r["role"] == "debater" else None
        return {"log": r["log"], "kind": kind, "role": r["role"], "side": side, "motion": st["motion"], "format": st["format"],
                "name": st.get("name"), "seq": st["seq"], "head": st["head"]}

    @app.post("/api/events")
    def event(b: Signed, handle: str = Depends(me)):
        """The one way a person changes a record: an event they signed on their own device."""
        core = b.core
        if set(core) == rules.CORE:
            raise HTTPException(409, "This page is out of date. Load it again.")
        if set(core) != rules.CORE | {"seen"} or not isinstance(core["seen"], dict) or core["by"] != handle or not isinstance(core["body"], dict) or not re.fullmatch(r"[0-9a-f]{32}", str(core["log"])):
            raise HTTPException(422, "That isn't an event of yours.")
        limit("event", handle, 60, 60)
        n, kind, body, new = core["log"], str(core["kind"]), core["body"], {}
        if set(body) != FIELDS.get(kind, set(body)):
            raise HTTPException(422, f"A {kind} has something in it that doesn't belong.")
        key = store.one("SELECT key FROM accounts WHERE handle=?", handle)["key"]
        time_taken = None
        with store.write():
            if kind == "create":
                if body.get("motion") != motion_of(str(body.get("topic"))):
                    raise HTTPException(422, "The motion isn't that topic's.")
                running = store.one("SELECT COUNT(*) n FROM logs l JOIN members m ON m.log=l.id WHERE m.handle=? AND l.active=1 AND l.tournament IS NULL", handle)["n"]
                if running >= MAX_ACTIVE:
                    raise HTTPException(409, f"Finish one of your {running} open debates first.")
                new = {"kind": "tournament" if "size" in body else "debate"}
                if new["kind"] == "debate":
                    known = {f"computer:{computer.MODEL}", f"computer:{computer.CARDBOT}"}
                    seats = body.get("players") if isinstance(body.get("players"), dict) else {}
                    if any(rules.is_computer(str(p)) and p not in known for p in seats.values()) \
                            or body.get("judge") not in (rules.OPEN, f"computer:{computer.MODEL}") or body.get("tournament") is not None:
                        raise HTTPException(422, "Choose one of the arena's own debaters and judges.")
            elif kind == "join":
                r = store.by_code(b.code or "")
                want = {"debater": {"as": "debater"}, "judge": {"as": "judge"}, "entrant": {}}
                if not r or r["log"] != n or body != want[r["role"]]:
                    raise HTTPException(404, "That code doesn't open this.")
            elif not store.member(n, handle):
                raise HTTPException(404, "There is no such debate.")
            if kind == "turn":
                st = store.state(n)
                rules.need(st["stage"] == "round" and st["due"]["who"] == handle, "it isn't your turn")
                C.check_segments(body.get("segments"), in_reach(st, handle).get)
                rules.need(C.word_count(body["segments"]) <= st["due"]["words"], f"that is over {st['due']['words']} words")
                time_taken = live.taken(n, st)
            if kind == "close":
                rules.need(body, "the organizer signs for each entrant")
            st = store.add_event(core, key, b.sig, clock=time_taken, **new)
            if kind == "join" and r["role"] != "entrant":
                store.spend(b.code)
            if kind == "create":
                roles = ["entrant"] if new["kind"] == "tournament" else \
                    (["debater"] if rules.OPEN in st["players"].values() else []) + (["judge"] if st["judge"] == rules.OPEN else [])
                if roles:
                    store.invite(n, roles)
        live.kick(n)
        live.changed(n)
        return {"id": n, "stage": st["stage"]}

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


def default():
    """The arena, with the harness's spoken rounds beside it unless ARENA_ALONE is set."""
    logging.basicConfig(level=logging.INFO)
    data = Path(os.environ.get("ARENA_DATA", ROOT / "data"))
    app = create_app(data, Path(os.environ.get("ARENA_LIBRARY", ROOT / "library" / "baseline.jsonl")), os.environ.get("ARENA_REDIS_URL"))
    if os.environ.get("ARENA_ALONE"):
        return app
    export_cards(app.state.store.public_cards(), (data / "harness-cards").resolve())
    return together(app, spoken_rounds((data / "harness-cards").resolve()))
