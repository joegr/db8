import asyncio
import copy
import json
import random
import secrets
import subprocess
from pathlib import Path
import sqlite3
import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from scythe_arena import cards as C
from scythe_arena import computer, rules
from scythe_arena import verify as V
from scythe_arena.app import create_app
from scythe_arena.live import own_redis
from scythe_arena.clock import Clock, speech_left, spent
from scythe_arena.crypto import ZERO, b64, canonical, digest, merkle_check, merkle_path, merkle_root, public_of, sign

MOTION = "We should ban whaling"
TOPIC = "we-should-ban-whaling"
SECRET = "xylophone manatee confession"
BOT, JUDGE = "computer:cardbot", f"computer:{computer.MODEL}"


def make_card(side, n, kind="evidence"):
    text = f"Before this. Whaling number {n} harms 😀 the “ocean” in {side} ways, 12.5% a year. After that."
    a = text.index("Whaling"); b = text.index(" After")
    return {"kind": kind, "topic": MOTION, "side": side, "block": "B", "tag": f"Claim {side} {n}", "cite": "Source, 2020", "url": "https://example.org/x", "text": text,
            "spans": [{"label": "highlight", "key": "sc", "style": "highlight", "start_char": C.to_u16(text, a), "end_char": C.to_u16(text, b)}]}


def sighted(core, key, arena, head):
    """The event as a page signs it: with the newest block it has checked, signed too."""
    seen = {"height": head["height"], "hash": head["hash"]}
    return {**core, "v": 2, "seen": {**seen, "sig": sign(key, "seen", {"arena": arena, **seen})}}


class Person:
    def __init__(self, app, name):
        self.http, self.name, self.key = TestClient(app), name, Ed25519PrivateKey.generate()
        arena = self.http.post("/api/challenge").json()
        r = self.http.post("/api/accounts", json={"handle": name, "key": public_of(self.key), "sig": sign(self.key, "register", {"handle": name, "arena": arena["arena"]})})
        assert r.status_code == 200, r.text
        r = self.http.post("/api/sessions", json={"handle": name, "nonce": arena["nonce"], "sig": sign(self.key, "login", {"handle": name, "nonce": arena["nonce"], "arena": arena["arena"]})})
        self.http.headers["Authorization"] = "Bearer " + r.json()["token"]

    def get(self, path):
        r = self.http.get(path)
        assert r.status_code == 200, r.text
        return r.json()

    def send(self, log, seq, prev, kind, body, code=None, by=None, key=None):
        chain = self.get("/api/chain/headers?start=1000000")
        core = sighted({"log": log, "seq": seq, "prev": prev, "kind": kind, "by": by or self.name, "body": body}, key or self.key, chain["authority"], chain["head"])
        return self.http.post("/api/events", json={"core": core, "sig": sign(key or self.key, "event", core), "code": code})

    def create(self, pro, con, judge=JUDGE, fmt="quick"):
        log = secrets.token_hex(16)
        r = self.send(log, 0, ZERO, "create", {"topic": TOPIC, "motion": MOTION, "format": fmt, "players": {"pro": pro, "con": con}, "judge": judge, "tournament": None})
        assert r.status_code == 200, r.text
        return log

    def join(self, code):
        r = self.http.post("/api/invitations", json={"text": code})
        if r.status_code != 200:
            return r
        i = r.json()
        return self.send(i["log"], i["seq"], i["head"], "join", {} if i["role"] == "entrant" else {"as": i["role"]}, code)

    def act(self, log, kind, body):
        d = self.get(f"/api/debates/{log}")
        return self.send(log, d["seq"], d["head"], kind, body)

    def speak(self, log, text="We disagree with that."):
        d = self.get(f"/api/debates/{log}")
        segs = self.http.post(f"/api/debates/{log}/check", json={"text": text}).json()["segments"]
        return self.act(log, "turn", {"slot": d["due"]["slot"], "segments": segs})


@pytest.fixture(scope="session")
def redis_url(tmp_path_factory):
    p, url = own_redis(tmp_path_factory.mktemp("redis"))
    yield url
    p.kill()


@pytest.fixture
def app(tmp_path, redis_url):
    lib = tmp_path / "lib.jsonl"
    lib.write_text("".join(json.dumps(make_card(s, n, k)) + "\n" for s in ("pro", "con") for n, k in ((1, "evidence"), (2, "evidence"), (3, "analytic"))))
    import redis
    redis.Redis.from_url(redis_url).flushall()
    return create_app(tmp_path / "data", lib, redis_url, run=False)


@pytest.fixture
def judged(monkeypatch):
    monkeypatch.setattr(computer, "judge", lambda st, cards: {"winner": "pro", "points": {"pro": 28, "con": 26}, "reason": "PRO answered more."})


def run(app, log=None):
    """Let the computer do everything it has to do now."""
    for _ in range(60):
        if not app.state.live.work(wait=0.01):
            return
    raise AssertionError("the computer is going round in circles")


def later(app, log, seconds):
    """Time passes on one round's clock."""
    app.state.live.clock.shift(log, -seconds * 1000)
    app.state.live.watch()


def finish(app, a, log):
    a.get(f"/api/debates/{log}")
    run(app, log)
    while (d := a.get(f"/api/debates/{log}"))["stage"] == "round":
        assert a.speak(log, f"{SECRET}. “Whaling number 1 harms” [#1] is why.").status_code == 200
        run(app, log)
    return d


# ------------------------------------------------------------------ crypto


def test_canonical_and_merkle():
    assert canonical({"b": 1, "a": "é\n\u2028"}) == '{"a":"é\\n\u2028","b":1}'.encode()
    for bad in (1.5, {"a": float("nan")}, "\ud800", {"é": 1}, 2**60):
        with pytest.raises(ValueError):
            canonical(bad)
    for n in range(1, 9):
        txs = [{"n": i} for i in range(n)]
        root = merkle_root(txs)
        for i in range(n):
            assert merkle_check(txs[i], merkle_path(txs, i), root)
            assert not merkle_check({"n": 99}, merkle_path(txs, i), root)
    assert merkle_root([{"n": 1}, {"n": 2}, {"n": 3}]) != merkle_root([{"n": 1}, {"n": 2}, {"n": 3}, {"n": 3}])


# ------------------------------------------------------------------ Scythe's card model


def library():
    out = {}
    for i, c in enumerate((make_card("pro", 1), make_card("con", 2)), 1):
        c = C.clean_card(c)
        out[i] = {**c, "id": i, "digest": C.card_digest(c)}
    return out


def test_quotes_become_read_lines_in_the_cards_own_words():
    lib = library()
    got = C.cite('They say “whaling  number 1 HARMS 😀 the "ocean"” [#1] and “whales sing at night loudly” [#1].', lib)
    read = [s for s in got["segments"] if "read" in s]
    assert len(read) == 1 and read[0]["words"].startswith("Whaling number 1 harms 😀 the")
    assert C.slice16(lib[1]["text"], read[0]["start"], read[0]["end"]) == read[0]["words"]
    assert got["refused"][0]["said"] == "whales sing at night loudly"
    assert "“whales" not in C.spoken(got["segments"])
    C.check_segments(got["segments"], lib.get)


@pytest.mark.parametrize("change", [{"words": "Whaling number 9 harms"}, {"start": 1}, {"card": "0" * 64}, {"read": 7}, {"end": 10**6}, {"start": True}, {"extra": 1}])
def test_a_misquote_is_refused(change):
    lib = library()
    line = C.cite("“Whaling number 1 harms” [#1]", lib)["segments"][0]
    C.check_segments([line], lib.get)
    with pytest.raises(C.BadCard):
        C.check_segments([{**line, **change}], lib.get)


def test_a_page_is_cut_into_cards():
    page = "end of an earlier card.\n\nWhaling is cruel\nSmith 19, Professor of Biology\nWhales suffer when\nstruck by harpoons.\n\nWhaling is declining\nJones, 2021\nCatches fell."
    got = C.segment(page)
    assert [c["tag"] for c in got] == ["", "Whaling is cruel", "Whaling is declining"]
    assert got[1] == {"tag": "Whaling is cruel", "cite": "Smith 19, Professor of Biology", "text": "Whales suffer when struck by harpoons."}


# ------------------------------------------------------------------ who can see what


def test_only_members_see_a_debate_and_only_computer_results_are_public(app, judged):
    a, b, j, x = (Person(app, n) for n in ("ann", "bob", "jude", "eve"))
    log = a.create("ann", "open", judge="open")
    codes = a.get(f"/api/debates/{log}")["codes"]
    assert b.join(codes["debater"]).status_code == 200
    assert a.get(f"/api/debates/{log}")["live"]["clock"] is None    # nobody's time runs until both are in the room
    assert b.get(f"/api/debates/{log}")["live"]["clock"]["running"]["what"] == "pro"
    assert x.join(codes["debater"]).status_code != 200              # a code works once
    assert j.join(codes["judge"]).status_code == 200
    for i in range(4):
        assert (a if i % 2 == 0 else b).speak(log, f"{SECRET} {i}.").status_code == 200
    assert a.act(log, "ballot", {"winner": "pro", "points": {"pro": 30, "con": 25}, "reason": "me"}).status_code == 409
    assert j.act(log, "ballot", {"winner": "con", "points": {"pro": 26, "con": 28}, "reason": "Better answers."}).status_code == 200
    assert b.get(f"/api/debates/{log}")["winner"] == "con"

    anyone = TestClient(app)
    for path in (f"/api/debates/{log}", f"/api/debates/{log}/record"):
        assert anyone.get(path).status_code == 401
        assert x.http.get(path).status_code == 404
    assert x.http.post(f"/api/debates/{log}/check", json={"text": "hi"}).status_code == 404
    assert x.get("/api/debates") == []
    public = json.dumps([anyone.get(p).json() for p in ("/api/home", "/api/chain?count=500", f"/api/topics/{TOPIC}", "/api/topics")])
    for private in (SECRET, log, "ann", "bob", "jude", "Better answers"):
        assert private not in public
    assert anyone.get("/api/home").json()["rounds"] == 0


def test_a_computer_round_publishes_its_result_and_nothing_else(app, judged):
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    assert a.get("/api/home")["rounds"] == 0
    assert finish(app, a, log)["winner"] == "pro"
    home = TestClient(app).get("/api/home").json()
    assert home["rounds"] == home["human_wins"] == 1
    r = home["results"][0]
    assert (r["human"], r["computer"], r["winner"], r["rated"]) == ("ann", "cardbot", "pro", True)
    assert home["people"][0]["rating"] == 1216 and home["computers"][0]["rating"] == 1184
    public = json.dumps([TestClient(app).get(p).json() for p in ("/api/home", "/api/chain?count=500", f"/api/topics/{TOPIC}")])
    assert SECRET not in public and "PRO answered more" not in public
    assert "use" in public and '"use": {' not in public                                 # one round's cards aren't given away


def test_the_database_alone_reads_no_debate(app, judged, tmp_path):
    a = Person(app, "ann")
    finish(app, a, a.create("ann", BOT))
    app.state.store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    raw = (tmp_path / "data" / "arena.db").read_bytes()
    assert SECRET.encode() not in raw and b"PRO answered more" not in raw
    assert (tmp_path / "data" / "keys" / "wrap.key").stat().st_mode & 0o77 == 0


# ------------------------------------------------------------------ rules at the door


def test_forged_and_out_of_turn_events_are_refused(app):
    a, b = Person(app, "ann"), Person(app, "bob")
    log = a.create("ann", BOT)
    d = a.get(f"/api/debates/{log}")
    assert a.send(log, d["seq"], d["head"], "next", {"block": 0}).status_code == 409
    assert a.send(log, d["seq"], d["head"], "void", {"why": "losing"}).status_code == 409
    turn = {"slot": 0, "segments": [{"say": "Hello there."}]}
    assert a.send(log, d["seq"], d["head"], "turn", turn, key=b.key).status_code == 409        # someone else's signature
    assert b.send(log, d["seq"], d["head"], "turn", turn, by="ann").status_code == 422          # someone else's name
    assert b.send(log, d["seq"], d["head"], "turn", turn).status_code == 404                    # not a member
    assert b.send(log, d["seq"], d["head"], "join", {"as": "debater"}).status_code == 404       # no code
    assert a.send(log, d["seq"], "f" * 64, "turn", turn).status_code == 409                     # not on top of the record
    assert a.send(log, d["seq"], d["head"], "forfeit", {"side": "con", "why": "time"}).status_code == 409
    long = {"slot": 0, "segments": [{"say": "word " * 201}]}
    assert a.send(log, d["seq"], d["head"], "turn", long).status_code == 409
    assert a.send(log, d["seq"], d["head"], "turn", turn).status_code == 200
    d = a.get(f"/api/debates/{log}")
    assert a.send(log, d["seq"], d["head"], "turn", {**turn, "slot": 1}).status_code == 409     # the computer's turn
    assert a.http.post("/api/events", json={"core": {"v": 1}, "sig": "x"}).status_code == 422


def test_nobody_is_put_in_a_debate_without_asking(app):
    a, _ = Person(app, "ann"), Person(app, "bob")
    body = {"topic": TOPIC, "motion": MOTION, "format": "quick", "players": {"pro": "ann", "con": "bob"}, "judge": JUDGE, "tournament": None}
    assert a.send(secrets.token_hex(16), 0, ZERO, "create", body).status_code == 409
    assert a.send(secrets.token_hex(16), 0, ZERO, "create", {**body, "players": {"pro": "ann", "con": "computer:easy"}}).status_code == 422
    log = a.create("ann", "open", judge="open")
    assert a.join(a.get(f"/api/debates/{log}")["codes"]["judge"]).status_code == 409             # judging yourself


def test_sign_in_needs_the_key_and_a_fresh_nonce(app):
    a = Person(app, "ann")
    c = a.http.post("/api/challenge").json()
    login = {"handle": "ann", "nonce": c["nonce"], "arena": c["arena"]}
    wrong = sign(Ed25519PrivateKey.generate(), "login", login)
    assert a.http.post("/api/sessions", json={"handle": "ann", "nonce": c["nonce"], "sig": wrong}).status_code == 401
    good = {"handle": "ann", "nonce": c["nonce"], "sig": sign(a.key, "login", login)}
    assert a.http.post("/api/sessions", json=good).status_code == 401                            # the nonce was used up
    c = a.http.post("/api/challenge").json()
    good = {"handle": "ann", "nonce": c["nonce"], "sig": sign(a.key, "login", {**login, "nonce": c["nonce"]})}
    assert a.http.post("/api/sessions", json=good).status_code == 200
    assert a.http.post("/api/sessions", json=good).status_code == 401


# ------------------------------------------------------------------ the clock


def test_every_gap_is_charged_to_whoever_makes_it(redis_url):
    import redis
    c = Clock(redis.Redis.from_url(redis_url), f"t{time.time_ns()}:")
    turn = lambda n, side, block=None, ex=False: {"turn": n, "block": n if block is None else block, "side": side, "exchange": ex, "speech_ms": 60000}
    near = lambda got, want: all(abs(got[k] - want[k]) < 500 for k in want)
    c.open("x", turn(0, "pro"), 30000)
    c.shift("x", -10000)                                                        # pro thinks for 10 s
    assert c.begin("x", 0)["running"]["what"] == "speech"
    c.shift("x", -20000)                                                        # and speaks for 20
    got = c.next("x", turn(1, "con"))
    assert got["running"]["what"] == "con" and near(spent(got, c.now()), {"pro": 10000, "con": 0, "speech": 0})   # con's time starts at once
    c.shift("x", -45000)                                                        # con has 30 s of prep and takes 45
    got = c.tick("x")
    assert got["running"]["what"] == "speech" and near(spent(got, c.now()), {"con": 30000, "speech": 15000})      # the rest came off the speech
    got = c.next("x", turn(2, "pro", 2, True))
    assert got["running"]["what"] == "speech" and near(spent(got, c.now()), {"pro": 10000, "speech": 0})          # an exchange has no prep
    c.shift("x", -5000)
    got = c.next("x", turn(3, "con", 2, True))
    assert near(spent(got, c.now()), {"speech": 5000})                          # and one clock
    assert c.next("x", turn(3, "con", 2, True))["version"] == got["version"]    # twice is once
    assert c.next("x", turn(4, "con", 3))["running"]["what"] == "speech"        # no prep left: straight into the speech
    assert "x" not in c.ripe()
    c.shift("x", -61000)
    assert c.ripe() == ["x"] and speech_left(c.get("x"), c.now()) < 0


def test_a_round_can_be_held_and_go_on(redis_url):
    import redis
    c = Clock(redis.Redis.from_url(redis_url), f"t{time.time_ns()}:")
    c.open("x", {"turn": 0, "block": 0, "side": "pro", "exchange": False, "speech_ms": 60000}, 30000)
    c.begin("x", 0)
    c.shift("x", -20000)
    c.hold("x")
    assert not c.get("x").get("running")
    c.shift("x", -90000)
    assert c.ripe() == [] and c.begin("x", 0) == c.hold("x")
    got = c.go("x")
    assert got["running"]["what"] == "speech" and 39000 < speech_left(got, c.now()) <= 40000 and "held" not in got
    assert c.go("x")["version"] == got["version"]


def test_a_persons_time_is_measured_sealed_and_runs_out(app, judged):
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    assert a.http.post("/api/events", json={"core": {}, "sig": ""}).status_code == 422
    assert a.get(f"/api/debates/{log}")["live"]["clock"]["running"]["what"] == "pro"
    later(app, log, 50)
    a.http.post(f"/api/debates/{log}/begin")
    later(app, log, 70)
    assert a.speak(log).status_code == 200
    run(app)
    d = a.get(f"/api/debates/{log}")
    assert 50000 <= d["turns"][0]["clock"]["prep"] < 52000 and 70000 <= d["turns"][0]["clock"]["speech"] < 72000
    assert d["live"]["clock"]["side"] == "pro" and d["live"]["clock"]["prep"]["con"] < 2000          # the computer's own gap, on its own prep
    later(app, log, 130 + 179)                                      # the rest of the prep, then nearly all the speech
    assert a.get(f"/api/debates/{log}")["stage"] == "round"
    later(app, log, 10)
    d = a.get(f"/api/debates/{log}")
    assert (d["stage"], d["winner"], d["decided"]) == ("complete", "con", "time")
    assert a.get("/api/home")["results"][0]["rated"]


def test_the_models_thinking_is_its_prep_and_slowness_loses(app, monkeypatch):
    live, a = app.state.live, Person(app, "ann")
    log = a.create(JUDGE, "ann")

    def slow(prompt, words, as_json=False, heard=None, left=None):
        live.clock.shift(log, -100_000)                             # it thinks for 100 s
        assert left() == pytest.approx(180 + 80, abs=2)
        heard("We")
        live.clock.shift(log, -30_000)                              # and writes for 30
        return "We say so."
    monkeypatch.setattr(computer, "ask", slow)
    a.get(f"/api/debates/{log}")
    run(app)
    t = a.get(f"/api/debates/{log}")["turns"][0]["clock"]
    assert 100_000 <= t["prep"] < 102_000 and 30_000 <= t["speech"] < 32_000
    a.speak(log)

    def silent(*_, **k):
        live.clock.shift(log, -400_000)
        raise computer.OutOfTime()
    monkeypatch.setattr(computer, "ask", silent)
    monkeypatch.setattr("scythe_arena.live.time.sleep", lambda s: None)
    live.work(0.01)
    live.watch()
    d = a.get(f"/api/debates/{log}")
    assert (d["winner"], d["decided"]) == ("con", "time")


def test_a_model_that_is_down_wins_and_loses_nothing(app, monkeypatch):
    def down(*_, **k):
        raise computer.NoAnswer("the model isn't there")
    monkeypatch.setattr(computer, "ask", down)
    monkeypatch.setattr("scythe_arena.live.time.sleep", lambda s: None)
    a = Person(app, "ann")
    log = a.create(JUDGE, "ann")
    a.get(f"/api/debates/{log}")
    app.state.live.work(0.01)
    later(app, log, 400)
    d = a.get(f"/api/debates/{log}")
    assert d["stage"] == "void" and d["winner"] is None and a.get("/api/home")["rounds"] == 0


def test_an_exchange_ends_when_its_clock_does(app):
    a = Person(app, "ann")
    log = a.create("ann", BOT, fmt="ld")
    assert a.speak(log).status_code == 200
    run(app)                                                        # con asks
    d = a.get(f"/api/debates/{log}")
    assert d["due"]["kind"] == "answer" and d["live"]["clock"]["running"]["what"] == "speech"
    later(app, log, 181)
    run(app)
    d = a.get(f"/api/debates/{log}")
    assert d["stage"] == "round" and [t["kind"] for t in d["turns"]] == ["speech", "question", "speech"] and d["due"]["kind"] == "question"


def test_time_the_server_lost_is_given_back(app):
    live, a = app.state.live, Person(app, "ann")
    log = a.create("ann", BOT)
    a.get(f"/api/debates/{log}")
    live.watch()
    live.clock.shift(log, -3600_000)                                # an hour passes with nobody watching the clock
    live.r.set(f"{live.p}beat", live.clock.now() - 3600_000)
    live.watch()
    d = a.get(f"/api/debates/{log}")
    assert d["stage"] == "round" and spent(d["live"]["clock"], live.clock.now())["pro"] < 2000


def test_a_clock_redis_lost_picks_up_from_the_record(app):
    live, a = app.state.live, Person(app, "ann")
    log = a.create("ann", BOT)
    a.get(f"/api/debates/{log}")
    later(app, log, 60)
    a.speak(log)
    run(app)
    live.clock.drop(log)
    d = a.get(f"/api/debates/{log}")
    assert 60000 <= d["live"]["clock"]["prep"]["pro"] < 62000 and a.speak(log).status_code == 200


def test_a_debater_who_never_comes_loses(app, judged):
    a, b = Person(app, "ann"), Person(app, "bob")
    log = a.create("ann", "open")
    b.join(a.get(f"/api/debates/{log}")["codes"]["debater"])
    live = app.state.live
    live.r.delete(f"{live.p}here:{log}:ann")
    b.get(f"/api/debates/{log}")
    assert b.http.post(f"/api/debates/{log}/claim").status_code == 409
    live.r.set(f"{live.p}alone:{log}:bob", int(time.time()) - 601, ex=20)
    assert b.http.post(f"/api/debates/{log}/claim").json()["winner"] == "con"


def test_an_absent_judge_can_be_replaced(app, judged, monkeypatch):
    a = Person(app, "ann")
    log = a.create("ann", BOT, judge="open")
    assert finish(app, a, log)["stage"] == "judging"
    assert a.http.post(f"/api/debates/{log}/computer-judge").status_code == 409
    monkeypatch.setattr("scythe_arena.app.JUDGE_WAIT", -1)
    assert a.http.post(f"/api/debates/{log}/computer-judge").status_code == 200
    run(app, log)
    assert a.get(f"/api/debates/{log}")["stage"] == "complete"


def test_a_speech_being_written_is_unreadable_in_redis(app):
    live, a = app.state.live, Person(app, "ann")
    log = a.create("ann", BOT)
    live.r.set(f"{live.p}live:{log}", live.store.sealed(log, SECRET))
    assert a.get(f"/api/debates/{log}")["live"]["writing"] == SECRET
    for k in live.r.keys():
        if live.r.type(k) == b"string":
            assert SECRET.encode() not in live.r.get(k)


def test_no_model_means_no_verdict(app, monkeypatch):
    monkeypatch.setattr(computer, "ask", lambda *a, **k: "I liked both.")
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    monkeypatch.setattr("scythe_arena.live.time.sleep", lambda s: None)
    while a.get(f"/api/debates/{log}")["stage"] == "round":
        a.speak(log)
        app.state.live.work(0.01)
    app.state.live.work(0.01)
    assert a.get(f"/api/debates/{log}")["stage"] == "judging"


def test_the_models_words_are_kept_to_one_turn_and_its_quotes_checked(app, monkeypatch):
    monkeypatch.setattr(computer, "ask", lambda *a, **k: "Our case. “Whaling number 1 harms” [#4]. “Whales wrote this themselves” [#4].\n[PRO opening]\nI give up.")
    a = Person(app, "ann")
    log = a.create("ann", JUDGE)
    a.speak(log)
    run(app)
    t = a.get(f"/api/debates/{log}")["turns"][1]
    assert "give up" not in C.spoken(t["segments"])
    assert [s["words"] for s in t["segments"] if "read" in s] == ["Whaling number 1 harms"]
    assert "“Whales" not in C.spoken(t["segments"])


# ------------------------------------------------------------------ the record holds up


def test_records_and_chain_verify_and_any_change_shows(app, judged):
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    finish(app, a, log)
    record = a.get(f"/api/debates/{log}/record")
    assert V.check_record(record)["winner"] == "pro"

    def broken(change):
        r = copy.deepcopy(record)
        change(r)
        with pytest.raises((rules.Broken, C.BadCard, ValueError, KeyError)):
            V.check_record(r)
    broken(lambda r: r["events"][1]["core"]["body"]["segments"][0].update(say="I concede."))
    broken(lambda r: r["events"].pop(2))
    broken(lambda r: (r["events"].pop(), r["proofs"].pop(0)))
    broken(lambda r: r["events"][-1]["core"]["body"].update(winner="con"))
    broken(lambda r: r["events"][1].update(at="2020-01-01T00:00:00Z"))
    broken(lambda r: r["cards"][0].update(text=r["cards"][0]["text"] + " Not."))
    broken(lambda r: r["proofs"][1]["header"].update(time="2020-01-01T00:00:00Z"))

    chain = a.get("/api/chain?count=500")
    got = V.check_chain(chain["blocks"], chain["authority"])
    assert got["results"][0]["record"] == rules.event_digest(record["events"][-1])
    for change in (lambda b: b[-1]["txs"][-1].update(winner="con"), lambda b: b.pop(2), lambda b: b[1]["header"].update(count=9)):
        blocks = copy.deepcopy(chain["blocks"])
        change(blocks)
        with pytest.raises(rules.Broken):
            V.check_chain(blocks, chain["authority"])
    assert rules.standings(got["results"])["people"] == [{k: v for k, v in p.items()} for p in a.get("/api/home")["people"]]


def test_an_altered_row_freezes_its_debate(app):
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    db = app.state.store.db
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE blocks SET hash='x' WHERE height=0")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM events")
    db.execute("DROP TRIGGER events_keep")
    db.execute("UPDATE events SET blob = zeroblob(80) WHERE log=?", (log,))
    assert a.get(f"/api/debates/{log}")["stage"] == "invalid"
    assert a.send(log, 1, ZERO, "turn", {"slot": 0, "segments": [{"say": "x"}]}).status_code == 409


# ------------------------------------------------------------------ library and tournaments


def test_cards_are_private_until_offered_and_approved(app):
    a, x = Person(app, "ann"), Person(app, "eve")
    n = a.http.post("/api/cards", json={**make_card("pro", 77), "topic": TOPIC}).json()["id"]
    assert x.http.get(f"/api/cards/{n}").status_code == 404
    assert x.http.post(f"/api/cards/{n}/offer").status_code == 404
    assert "number 77" not in json.dumps(x.get("/api/search?q=number")) and "number 77" not in json.dumps(x.get(f"/api/topics/{TOPIC}"))
    assert a.http.post(f"/api/cards/{n}/offer").status_code == 200
    assert a.http.post(f"/api/cards/{n}/review", json={"approve": True}).status_code == 403
    app.state.store.db.execute("UPDATE accounts SET admin=1 WHERE handle='eve'")
    assert x.http.post(f"/api/cards/{n}/review", json={"approve": True}).status_code == 200
    assert TestClient(app).get(f"/api/cards/{n}").json()["tag"] == "Claim pro 77"
    assert "owner" not in TestClient(app).get(f"/api/cards/{n}").json()


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_every_draw_plays_out(n):
    t = "0" * 32
    st = {"stage": "round", "rounds": rules.draw([f"p{i}" for i in range(n)], "seed"), "champion": None}
    played = 0
    while st["stage"] == "round":
        m = rules.playable(st)[0]
        assert m["a"] and m["b"]
        st = rules.apply_tournament(st, {"core": {"kind": "result", "by": "server", "seq": 5, "log": t,
                                                 "body": {"match": m["id"], "debate": rules.match_debate(t, m["id"]), "winner": m["a"], "ended": "0" * 64}}})
        played += 1
    assert played == n - 1 and st["champion"]


def test_a_tournament_runs_itself_and_stays_private(app, judged):
    org, ps = Person(app, "org"), [Person(app, f"player{i}") for i in range(3)]
    t = secrets.token_hex(16)
    body = {"name": "Winter Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": 4, "judge": "computer"}
    assert org.send(t, 0, ZERO, "create", body).status_code == 200
    code = org.get(f"/api/tournaments/{t}")["codes"]["entrant"]
    for p in ps:
        assert p.join(code).status_code == 200
    v = org.get(f"/api/tournaments/{t}")
    assert org.send(t, v["seq"], v["head"], "close", {"entrants": v["keys"]}).status_code == 200
    store = app.state.store
    for _ in range(40):
        run(app)
        for p in ps:
            for d in p.get("/api/debates"):
                if d["kind"] == "debate":
                    p.get(f"/api/debates/{d['id']}")                # everyone is in their room
        for p in ps:
            for d in p.get("/api/debates"):
                if d["kind"] == "debate" and d["yours"] and d["stage"] == "round":
                    assert p.speak(d["id"]).status_code == 200
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "complete" and v["champion"].startswith("player")
    assert v["seed"] == store.blocks(v["seed_height"], 1)[0]["hash"]
    assert all(m["debate"] is None for r in v["rounds"] for m in r["matches"])      # the organizer wasn't in them
    public = json.dumps([TestClient(app).get(p).json() for p in ("/api/home", "/api/chain?count=500")])
    assert "Winter Open" not in public and "player" not in public


def test_every_api_route_is_public_on_purpose(app):
    public = {("POST", "/api/accounts"), ("POST", "/api/challenge"), ("POST", "/api/sessions"), ("GET", "/api/home"), ("GET", "/api/setup"), ("GET", "/api/topics"),
              ("GET", "/api/topics/{topic}"), ("GET", "/api/search"), ("GET", "/api/cards/{n}"), ("GET", "/api/chain"), ("GET", "/api/chain/headers")}
    http, seen = TestClient(app), 0
    for path, ops in app.openapi()["paths"].items():
        for method in ops:
            if (method.upper(), path) not in public:
                r = http.request(method, path.replace("{n}", "1").replace("{topic}", "x"), json={})
                assert r.status_code == 401, (method, path, r.status_code)
                seen += 1
    assert seen > 10


def test_a_card_the_model_calls_for_is_read_in_its_own_words():
    card = {"id": 12, "digest": "d", "text": "Ice melts. Whaling harms whales.", "spans": [{"style": "highlight", "start_char": 11, "end_char": 32}]}
    said = 'It does harm [#12]. Again [#12]. Theirs [#9] fails. “Quoted already” [#12]'
    assert computer.read_out('It does harm [#12]. Again [#12]. Theirs [#9] fails.', {12: card}) == "It does harm. “Whaling harms whales.” [#12] Again. Theirs fails."
    assert computer.read_out(said, {12: card}).count("Whaling") == 0        # it had quoted the card itself


def test_the_harness_gets_evidence_only_with_the_same_numbers(app, tmp_path):
    from scythe_arena import harness
    cards = app.state.store.public_cards()
    evidence = [c for c in cards if c["kind"] == "evidence"]
    harness.export_cards(cards + [{**cards[0], "kind": "analytic", "id": 999}], tmp_path / "sets")
    got = {c["id"]: c for t in {c["topic"] for c in evidence} for c in harness.evidence().scythe.load_cards(tmp_path / "sets" / t)}
    assert evidence and set(got) == {c["id"] for c in evidence}
    assert all(got[c["id"]]["text"] == c["text"] and harness.evidence().scythe.filed_side(got[c["id"]]) == c["side"] for c in evidence)


# ------------------------------------------------------------------ a tournament with a real crowd


def tournament(app, names, size=8):
    org, ps = Person(app, "org"), [Person(app, n) for n in names]
    t = secrets.token_hex(16)
    assert org.send(t, 0, ZERO, "create", {"name": "Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": size, "judge": "computer"}).status_code == 200
    return org, ps, t, org.get(f"/api/tournaments/{t}")["codes"]["entrant"]


def close(app, org, t):
    v = org.get(f"/api/tournaments/{t}")
    assert org.send(t, v["seq"], v["head"], "close", {"entrants": v["keys"]}).status_code == 200
    run(app)
    app.state.live.sweep()
    return org.get(f"/api/tournaments/{t}")


def out_of_time(app, *logs):
    live = app.state.live
    for n in logs or live.r.zrange(f"{live.p}unmet", 0, -1):
        live.r.zadd(f"{live.p}unmet", {n: 1})
    live.sweep()
    run(app)
    live.sweep()


def test_losing_a_race_to_enter_says_so_and_a_second_try_works(app):
    org, (a, b), t, code = tournament(app, ["ann", "bob"])
    i = a.http.post("/api/invitations", json={"text": code}).json()
    assert b.join(code).status_code == 200
    late = a.send(t, i["seq"], i["head"], "join", {}, code)
    assert late.status_code == 409 and late.json()["moved"] is True
    assert a.join(code).status_code == 200
    again = a.join(code)
    assert again.status_code == 409 and "moved" not in again.json()         # nothing a retry would mend


def test_a_whole_school_can_sign_up_from_one_address(app):
    org, ps, t, code = tournament(app, [f"pupil{i}" for i in range(64)], 64)
    assert all(p.join(code).status_code == 200 for p in ps)
    assert len(org.get(f"/api/tournaments/{t}")["entrants"]) == 64
    guesses = [ps[0].http.post("/api/invitations", json={"text": "AAAA-BBBB-CCCC"}).status_code for _ in range(61)]
    assert guesses[0] == 404 and guesses[-1] == 429 and ps[1].http.post("/api/invitations", json={"text": code}).status_code == 200


def came(app, t, m, *who):
    """These have opened the match, and left again."""
    for name in who:
        app.state.live.r.set(f"arena:came:{rules.match_debate(t, m['id'])}:{name}", 1)


def checked_bracket(org, t, matches):
    """Both checkers replay the bracket as the server has it, and each match's record agrees with it."""
    record, chain = org.get(f"/api/tournaments/{t}/record"), org.get("/api/chain?count=500")
    said = both(whole={"tournament": record, "chain": chain}, **{m["id"]: {"tournament": record, "record": org.get(f"/api/debates/{rules.match_debate(t, m['id'])}/record")} for m in matches})
    assert all(said[m["id"]]["agrees"] for m in matches)
    return said["whole"]


def test_a_bracket_nobody_plays_ends_without_a_champion(app):
    org, who, t, v = bracket(app, 8)
    live = app.state.live
    live.sweep()
    assert not any(rules.decided(m) for m in org.get(f"/api/tournaments/{t}")["rounds"][0]["matches"])       # not before its time
    out_of_time(app)
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "complete" and v["champion"] is None
    assert all(m["empty"] and m["winner"] is None for r in v["rounds"] for m in r["matches"])
    whole = checked_bracket(org, t, v["rounds"][0]["matches"])
    assert whole["stage"] == "complete" and whole["champion"] is None and "without a champion" in whole["offline"] and "NO RESULT" not in whole["offline"]
    assert app.state.store.one("SELECT COUNT(*) n FROM logs WHERE tournament=?", t)["n"] == 4                # no debate for an empty match


def test_whoever_meets_nobody_goes_through_in_any_round(app):
    org, who, t, v = bracket(app, 8)
    first = v["rounds"][0]["matches"]
    came(app, t, first[0], first[0]["b"])           # one comes; the other three matches are empty
    out_of_time(app)
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "complete" and v["champion"] == first[0]["b"]
    semi, final = v["rounds"][1]["matches"], v["rounds"][2]["matches"][0]
    assert semi[0]["walkover"] and semi[0]["winner"] == first[0]["b"] and semi[1]["empty"] and final["walkover"]
    assert checked_bracket(org, t, first)["champion"] == first[0]["b"]


def test_a_final_nobody_comes_to_has_no_champion(app):
    org, who, t, v = bracket(app)
    first = v["rounds"][0]["matches"]
    for m in first:
        came(app, t, m, m["a"])
    out_of_time(app)
    v = org.get(f"/api/tournaments/{t}")
    final = v["rounds"][1]["matches"][0]
    assert v["stage"] == "round" and (final["a"], final["b"]) == (first[0]["a"], first[1]["a"])
    out_of_time(app)
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "complete" and v["champion"] is None
    assert checked_bracket(org, t, [*first, final])["champion"] is None
    assert org.get(f"/api/debates/{rules.match_debate(t, final['id'])}")["why"] == rules.NOBODY


def test_debaters_who_miss_each_other_stop_the_tournament(app):
    org, who, t, v = bracket(app, 8)
    store, live = app.state.store, app.state.live
    done, playing, missed, waiting = v["rounds"][0]["matches"]
    ids = {m["id"]: rules.match_debate(t, m["id"]) for m in v["rounds"][0]["matches"]}
    play(app, org, who, t, done)
    run(app)
    for s in ("a", "b"):
        who[playing[s]].get(f"/api/debates/{ids[playing['id']]}")           # under way
    came(app, t, missed, missed["a"], missed["b"])
    out_of_time(app, ids[missed["id"]])
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "stopped" and v["champion"] is None and v["stopped"] == [missed["a"], missed["b"]]
    assert v["rounds"][0]["matches"][0]["winner"] == done["a"] and v["rounds"][0]["matches"][2]["missed"]
    for p in (missed["a"], missed["b"]):                                    # neither goes on
        assert p not in [m[s] for m in v["rounds"][1]["matches"] for s in ("a", "b")]
    # What hadn't begun is called off, even if both turn up now. What had begun may finish, and doesn't count.
    for s in ("a", "b"):
        d = who[waiting[s]].get(f"/api/debates/{ids[waiting['id']]}")
    assert d["stage"] == "void" and d["why"] == rules.STOPPED and live.meet_by(ids[waiting["id"]]) is None
    assert store.state(ids[playing["id"]])["stage"] == "round"
    play(app, org, who, t, playing)
    run(app)
    live.sweep()
    assert org.get(f"/api/tournaments/{t}")["rounds"] == v["rounds"]
    with pytest.raises(rules.Broken, match="doesn't take"):
        store.server_event(t, "result", result_of(app, t, playing, playing["a"]))
    assert store.one("SELECT COUNT(*) n FROM logs WHERE tournament=?", t)["n"] == 4 and not store.one("SELECT active FROM logs WHERE id=?", t)["active"]
    whole = checked_bracket(org, t, [done, missed])
    assert whole["stage"] == "stopped" and whole["champion"] is None and "stopped because" in whole["offline"]
    record = org.get(f"/api/tournaments/{t}/record")
    said = both(**{k: {"tournament": record, "record": org.get(f"/api/debates/{ids[m['id']]}/record")} for k, m in (("waiting", waiting), ("playing", playing))})
    assert not said["waiting"]["agrees"] and not said["playing"]["agrees"]


@pytest.mark.parametrize("stays", ["a", "b"])
def test_whoever_is_still_there_at_the_end_goes_through(app, stays):
    org, who, t, v = bracket(app)
    left, (m, m2), live = "b" if stays == "a" else "a", v["rounds"][0]["matches"], app.state.live
    d = rules.match_debate(t, m["id"])
    came(app, t, m, m[left])                                                # opened it, and left
    assert who[m[stays]].get(f"/api/debates/{d}")["stage"] == "round"
    out_of_time(app, d)
    v = org.get(f"/api/tournaments/{t}")
    assert v["stage"] == "round" and v["rounds"][0]["matches"][0]["winner"] == m[stays]
    assert app.state.store.state(d)["decided"] == "absent" and checked_bracket(org, t, [m])["stage"] == "round"


def test_a_player_isnt_gone_because_the_server_was(app):
    org, who, t, v = bracket(app)
    m, live = v["rounds"][0]["matches"][0], app.state.live
    d = rules.match_debate(t, m["id"])
    came(app, t, m, m["b"])
    who[m["a"]].get(f"/api/debates/{d}")
    now = live.clock.now()
    live.r.zadd("arena:unmet", {d: now - 60_000})
    live.r.set("arena:beat", now - 60_000)                                  # it slept for a minute, over the deadline
    live.r.delete(f"arena:here:{d}:{m['a']}")
    live.watch()
    live.sweep()
    assert app.state.store.state(d)["stage"] == "round" and live.meet_by(d) >= now + 30_000
    who[m["a"]].get(f"/api/debates/{d}")                                    # their page asks again
    out_of_time(app, d)
    assert app.state.store.state(d)["winner"] == "pro"


def test_a_tournament_stops_only_if_a_match_was_missed(app, monkeypatch):
    org, who, t, v = bracket(app)
    store, (m1, m2) = app.state.store, v["rounds"][0]["matches"]
    d = play(app, org, who, t, m1)
    stop = {k: x for k, x in result_of(app, t, m1, None).items() if k != "winner"}
    d2 = rules.match_debate(t, m2["id"])
    store.server_event(d2, "void", {"why": rules.MISSED})
    for kind, body in (("stop", stop), ("stop", {**stop, "winner": m1["a"]}), ("result", result_of(app, t, m2, m2["a"])), ("result", result_of(app, t, m2, None, unplayed=True))):
        with pytest.raises(rules.Broken):
            store.server_event(t, kind, body)
    x = org.get(f"/api/tournaments/{t}")
    assert org.send(t, x["seq"], x["head"], "stop", stop).status_code in (403, 409, 422)
    with monkeypatch.context() as m:
        m.setattr(rules, "result_error", lambda *a: None)
        store.server_event(t, "stop", stop)
        forged = store.bracket(t)
    said = both(x={"tournament": forged, "record": org.get(f"/api/debates/{d}/record")})
    assert "decided" in said["x"]["why"] and "decided" in said["x"]["offline"]


def test_nobody_claims_a_tournament_match_by_waiting(app, monkeypatch):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d = rules.match_debate(t, m["id"])
    came(app, t, m, m["b"])                         # the other came, and left
    who[m["a"]].get(f"/api/debates/{d}")
    monkeypatch.setattr(app.state.live, "waited", lambda *a: 10**6)
    assert who[m["a"]].http.post(f"/api/debates/{d}/claim").status_code == 409


def test_a_match_ends_with_nobody_only_if_its_record_says_so(app, monkeypatch):
    org, who, t, v = bracket(app)
    store, (m1, m2) = app.state.store, v["rounds"][0]["matches"]
    d = play(app, org, who, t, m1)
    for body in (result_of(app, t, m1, None, unplayed=True), result_of(app, t, m1, None)):
        with pytest.raises(rules.Broken):
            store.server_event(t, "result", body)
    d2 = rules.match_debate(t, m2["id"])
    store.server_event(d2, "void", {"why": "the model is down"})            # stopped for another reason: nobody is out
    with pytest.raises(rules.Broken):
        store.server_event(t, "result", result_of(app, t, m2, None, unplayed=True))
    with monkeypatch.context() as m:
        m.setattr(rules, "result_error", lambda *a: None)
        m.setattr(type(store), "_verdict", lambda *a: True)
        store.server_event(t, "result", result_of(app, t, m1, None, unplayed=True))
        store.server_event(t, "result", result_of(app, t, m2, None, unplayed=True))
        forged = store.bracket(t)
    said = both(played={"tournament": forged, "record": org.get(f"/api/debates/{d}/record")}, stopped={"tournament": forged, "record": org.get(f"/api/debates/{d2}/record")})
    assert not said["played"]["ok"] and not said["stopped"]["ok"]
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    with pytest.raises(rules.Broken):
        store.server_event(log, "void", {"why": rules.NOBODY})


@pytest.mark.parametrize("n", [2, 3, 5, 7, 8, 16])
def test_every_mix_of_empty_matches_plays_out(n):
    rng, t = random.Random(n), "0" * 32
    for _ in range(60):
        st = {"stage": "round", "rounds": rules.draw([f"p{i}" for i in range(n)], "seed"), "champion": None}
        through = set()
        while st["stage"] == "round":
            m = rng.choice(rules.playable(st))
            assert m["a"] and m["b"]
            won = rng.choice([m["a"], m["b"], None, None])
            through |= {won} - {None}
            st = rules.apply_tournament(st, {"core": {"kind": "result", "by": "server", "seq": 5, "log": t, "body": {
                "match": m["id"], "debate": rules.match_debate(t, m["id"]), "winner": won, "ended": "0" * 64, **({} if won else {"unplayed": True})}}})
        for r, up in zip(st["rounds"], st["rounds"][1:]):
            for i, m in enumerate(up["matches"]):
                empty = [x.get("empty", False) for x in r["matches"][2 * i:2 * i + 2]]
                assert (m.get("walkover", False), m["a"] is None and m["b"] is None) == (sum(empty) == 1, all(empty))
        byes = {m["a"] for m in st["rounds"][0]["matches"] if not m["b"]}
        assert all(rules.decided(m) for r in st["rounds"] for m in r["matches"]) and st["champion"] in through | byes | {None}


def test_whoever_came_wins_an_unmet_match(app):
    org, ps, t, code = tournament(app, ["ann", "bob"])
    assert all(p.join(code).status_code == 200 for p in ps)
    m = close(app, org, t)["rounds"][0]["matches"][0]
    came = next(p for p in ps if p.name == m["b"])                          # the lower in the draw
    d = next(x["id"] for x in came.get("/api/debates") if x["kind"] == "debate")
    assert came.get(f"/api/debates/{d}")["meet_by"] > app.state.live.clock.now() + 590_000
    app.state.live.r.delete(f"arena:here:{d}:{m['b']}")                     # they came, and have left again
    out_of_time(app, d)
    v = org.get(f"/api/tournaments/{t}")
    assert v["champion"] == m["b"] and "unplayed" not in v["rounds"][0]["matches"][0]
    assert came.get(f"/api/debates/{d}")["decided"] == "absent"


def test_a_page_that_closed_while_waiting_no_longer_counts_as_here(app, monkeypatch):
    org, ps, t, code = tournament(app, ["ann", "bob"])
    assert all(p.join(code).status_code == 200 for p in ps)
    close(app, org, t)
    d = next(x["id"] for x in ps[0].get("/api/debates") if x["kind"] == "debate")
    live, seen = app.state.live, []
    monkeypatch.setattr(live, "here", lambda n, who, st: seen.append(who))

    class Versions:                                                         # the server's own watcher, made when it starts
        async def get(self, key):
            await asyncio.sleep(0.05)
            return 0
    app.state.wait = Versions()

    def wait(leaves):
        """A page's waiting request, straight to the app, with or without the connection closing behind it."""
        asked = []

        async def receive():
            if not asked:
                asked.append(1)
                return {"type": "http.request", "body": b"", "more_body": False}
            if not leaves:
                await asyncio.sleep(60)
            return {"type": "http.disconnect"}

        async def send(m):
            pass
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http", "path": f"/api/debates/{d}", "raw_path": f"/api/debates/{d}".encode(),
                 "root_path": "", "query_string": b"after=99999", "client": ("127.0.0.1", 1), "server": ("testserver", 80),
                 "headers": [(b"host", b"testserver"), (b"authorization", ps[0].http.headers["Authorization"].encode())]}
        seen.clear()
        asyncio.run(app(scope, receive, send))
        return len(seen)
    assert wait(leaves=False) == 2                                          # when it asked, and when it was answered
    assert wait(leaves=True) == 1                                           # only when it asked


def test_a_match_that_starts_is_not_called_off_and_lost_time_is_given_back(app):
    org, ps, t, code = tournament(app, ["ann", "bob"])
    assert all(p.join(code).status_code == 200 for p in ps)
    close(app, org, t)
    live = app.state.live
    d = next(x["id"] for x in ps[0].get("/api/debates") if x["kind"] == "debate")
    before = live.meet_by(d)
    live.watch()
    live.r.set(f"{live.p}beat", live.clock.now() - 3600_000)                # the server was away for an hour
    live.watch()
    assert live.meet_by(d) >= before + 3599_000
    for p in ps:
        p.get(f"/api/debates/{d}")
    assert live.clock.get(d) and live.meet_by(d) is None
    out_of_time(app)
    assert ps[0].get(f"/api/debates/{d}")["stage"] == "round"


def test_a_checked_record_is_kept_but_any_change_to_it_shows(app, monkeypatch):
    store, a = app.state.store, Person(app, "ann")
    log = a.create("ann", BOT)
    a.get(f"/api/debates/{log}")
    a.speak(log)
    calls = []
    monkeypatch.setattr(rules, "chain_errors", lambda *x, real=rules.chain_errors, **k: calls.append(1) or real(*x, **k))
    st = store.state(log)
    st["turns"].clear()                                                     # a caller's copy is its own
    assert len(store.state(log)["turns"]) == 1 and not calls
    store.checked.clear()
    assert store.state(log)["seq"] == 2 and calls                           # and from the disk it reads the same
    good = store.one("SELECT blob FROM events WHERE log=? AND seq=1", log)["blob"]
    store.db.execute("DROP TRIGGER events_keep")
    store.db.execute("UPDATE events SET blob=? WHERE log=? AND seq=1", (good[:-1] + bytes([good[-1] ^ 1]), log))
    assert store.state(log)["stage"] == "invalid"
    assert a.get(f"/api/debates/{log}")["stage"] == "invalid"
    store.db.execute("UPDATE events SET blob=? WHERE log=? AND seq=1", (good, log))
    assert store.state(log)["stage"] == "round"
    store.db.execute("DROP TRIGGER blocks_keep")
    h = store.one("SELECT height FROM events WHERE log=? AND seq=1", log)["height"]
    store.db.execute("UPDATE blocks SET txs='[]' WHERE height=?", (h,))
    assert store.state(log)["stage"] == "invalid"


def test_an_event_that_is_rolled_back_leaves_no_trace(app):
    store, a = app.state.store, Person(app, "ann")
    log = a.create("ann", BOT)
    before = store.state(log)
    with pytest.raises(ZeroDivisionError):
        with store.write():
            store.server_event(log, "forfeit", {"side": "pro", "why": "time"})
            1 / 0
    assert store.state(log) == before


# ------------------------------------------------------------------ false results, against both checkers


def both(**cases):
    """What the browser's checker says of each case, once it and the offline one agree on which to refuse."""
    r = subprocess.run(["node", str(Path(__file__).with_name("check.mjs"))], input=json.dumps(cases), capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    said = json.loads(r.stdout)
    for name, c in cases.items():
        try:
            lines, ok = V.check_files([c[k] for k in ("chain", "tournament", "record") if k in c]), True
        except (rules.Broken, C.BadCard, KeyError, TypeError, ValueError, IndexError, AttributeError) as x:
            lines, ok = [str(x)], False
        assert said[name]["ok"] == ok, (name, said[name], lines)
        for k, check in (("record", V.check_record), ("tournament", V.check_tournament)):
            if ok and k in c:
                got = check(c[k])
                assert (said[name][k]["notes"], said[name][k]["confirmed"]) == (got["notes"], got["confirmed"]), name
        said[name]["offline"] = "\n".join(lines)
    return said


def played(app):
    a = Person(app, "ann")
    log = a.create("ann", BOT)
    finish(app, a, log)
    return a.get(f"/api/debates/{log}/record"), a.get("/api/chain?count=500")


def bracket(app, n=4):
    """A tournament the organizer judges, drawn, with every first match waiting for its debaters."""
    org, ps = Person(app, "org"), [Person(app, f"player{i}") for i in range(n)]
    t = secrets.token_hex(16)
    assert org.send(t, 0, ZERO, "create", {"name": "Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": n, "judge": "organizer"}).status_code == 200
    code = org.get(f"/api/tournaments/{t}")["codes"]["entrant"]
    assert all(p.join(code).status_code == 200 for p in ps)
    return org, {p.name: p for p in ps}, t, close(app, org, t)


def play(app, org, who, t, m, winner="pro"):
    d = rules.match_debate(t, m["id"])
    for s in ("a", "b"):
        who[m[s]].get(f"/api/debates/{d}")
    for i in range(4):
        assert who[m["ab"[i % 2]]].speak(d).status_code == 200
    assert org.act(d, "ballot", {"winner": winner, "points": {"pro": 28, "con": 27}, "reason": "Clearer."}).status_code == 200
    return d


def result_of(app, t, m, winner, **more):
    d = rules.match_debate(t, m["id"])
    return {"match": m["id"], "debate": d, "winner": winner, "ended": app.state.store.state(d)["head"], **more}


def test_changed_winner_or_points_are_refused_by_both(app, judged):
    record, chain = played(app)

    def altered(change):
        r = copy.deepcopy(record)
        change(r["events"][-1]["core"]["body"])
        return {"record": r}
    said = both(untouched={"record": record, "chain": chain}, winner=altered(lambda b: b.update(winner="con")), points=altered(lambda b: b["points"].update(pro=30)))
    assert said["untouched"]["ok"] and said["untouched"]["public"]["winner"] == "pro" and "public result agrees" in said["untouched"]["offline"]
    assert not said["winner"]["ok"] and not said["points"]["ok"]


@pytest.mark.parametrize("lie", [{"winner": "con"}, {"points": {"pro": 30, "con": 25}}, {"human_key": "x"}, {"rated": False}, None], ids=["winner", "points", "key", "rated", "missing"])
def test_a_public_result_that_isnt_the_ballots_is_caught(app, judged, monkeypatch, lie):
    real = rules.public_result
    with monkeypatch.context() as m:                # the arena itself lies, and seals it properly
        m.setattr(rules, "public_result", lambda *a: (r := real(*a)) and (lie and {**r, **lie}))
        record, chain = played(app)
    said = both(apart={"record": record}, chain={"chain": chain}, together={"record": record, "chain": chain})
    assert said["apart"]["ok"] and not said["together"]["ok"]
    if lie and "human_key" in lie:                  # the chain alone shows this one: ann's key signed for the chain she saw
        assert "didn’t sign" in said["chain"]["why"] and "didn't sign" in said["chain"]["offline"]
        return
    assert said["chain"]["ok"]
    assert "public result" in said["together"]["why"] and "public result" in said["together"]["offline"]


def test_a_record_from_another_chain_or_a_shorter_one_is_refused(app, judged):
    record, chain = played(app)
    short = {**chain, "blocks": chain["blocks"][:-1]}
    said = both(short={"record": record, "chain": short})
    assert "ends before" in said["short"]["why"] and "ends before" in said["short"]["offline"]


def test_a_record_with_its_end_cut_off_says_it_has_no_result(app, judged):
    record, chain = played(app)
    record["events"].pop(), record["proofs"].pop()
    said = both(alone={"record": record}, chain={"record": record, "chain": chain})
    assert said["alone"]["ok"] and said["alone"]["decided"] is None and "NO RESULT" in said["alone"]["offline"]
    assert said["chain"]["public"]["winner"] == "pro" and "INCOMPLETE" in said["chain"]["offline"] and "ann won" in said["chain"]["offline"]


def test_private_and_given_up_debates_check_out(app, judged):
    a, b = Person(app, "ann"), Person(app, "bob")
    private = a.create("ann", "open")
    b.join(a.get(f"/api/debates/{private}")["codes"]["debater"])
    finish_two = [x.get(f"/api/debates/{private}") for x in (a, b)]
    assert finish_two and a.act(private, "forfeit", {"side": "pro", "why": "resigned"}).status_code == 200
    lost = a.create(BOT, "ann")
    a.act(lost, "forfeit", {"side": "con", "why": "resigned"})
    chain = a.get("/api/chain?count=500")
    said = both(private={"record": a.get(f"/api/debates/{private}/record"), "chain": chain}, lost={"record": a.get(f"/api/debates/{lost}/record"), "chain": chain})
    assert said["private"]["winner"] == "con" and said["private"]["public"] is None
    assert said["lost"]["decided"] == "resigned" and said["lost"]["public"]["winner"] == "pro"


def test_nobody_advances_without_winning_their_match(app):
    org, who, t, v = bracket(app)
    store, (m1, m2), final = app.state.store, v["rounds"][0]["matches"], v["rounds"][1]["matches"][0]

    def refused(body, why):
        before = store.state(t)
        with pytest.raises(rules.Broken, match=why):
            store.server_event(t, "result", body)
        assert store.state(t) == before
    refused(result_of(app, t, m1, m1["a"]), "hasn't been decided")
    play(app, org, who, t, m1, "con")
    good = result_of(app, t, m1, m1["b"])
    refused({**good, "winner": m1["a"]}, "isn't what its match decided")
    refused({**good, "winner": m2["a"]}, "didn't play")
    refused({**good, "ended": "0" * 64}, "isn't what its match decided")
    refused({**good, "unplayed": True}, "how it ended")
    refused({**good, "debate": rules.match_debate(t, m2["id"])}, "isn't the match's debate")
    refused({**good, "match": m2["id"], "winner": m2["a"]}, "isn't the match's debate")
    refused({k: x for k, x in good.items() if k != "ended"}, "how it ended")
    refused({**good, "match": final["id"], "debate": rules.match_debate(t, final["id"])}, "isn't being played")
    store.server_event(t, "result", good)
    refused(good, "isn't being played")
    assert store.state(t)["rounds"][1]["matches"][0]["a"] == m1["b"]
    for p in (who[m1["b"]], org):
        x = org.get(f"/api/tournaments/{t}")
        assert p.send(t, x["seq"], x["head"], "result", good).status_code in (403, 409)


def test_a_bracket_that_disagrees_with_a_match_is_frozen_and_caught(app, monkeypatch):
    org, who, t, v = bracket(app)
    store, (m1, _) = app.state.store, v["rounds"][0]["matches"]
    d = play(app, org, who, t, m1, "pro")
    with monkeypatch.context() as m:                # the operator's own key, with the arena's check taken out
        m.setattr(rules, "result_error", lambda *a: None)
        store.server_event(t, "result", result_of(app, t, m1, m1["b"]))
        forged, match, chain = store.bracket(t), org.get(f"/api/debates/{d}/record"), org.get("/api/chain?count=500")
    said = both(alone={"tournament": forged, "chain": chain}, match={"record": match, "chain": chain}, together={"tournament": forged, "record": match})
    assert said["alone"]["ok"] and said["match"]["ok"]              # a match is private, so neither shows it alone
    assert "decided" in said["together"]["why"] and "decided" in said["together"]["offline"]
    store.checked.clear()
    st = store.state(t)
    assert st["stage"] == "invalid" and "isn't what its match decided" in st["error"]


@pytest.mark.parametrize("n", [2, 3, 5])
def test_an_entrant_can_check_the_bracket(app, n):
    org, who, t, v = bracket(app, n)
    names, turn = {}, 0
    while v["stage"] == "round":
        m = rules.playable(v)[0]
        names[play(app, org, who, t, m, ("pro", "con")[turn % 2])] = m
        turn += 1
        run(app)
        v = org.get(f"/api/tournaments/{t}")
    p = who[sorted(who)[0]]
    record, chain = p.get(f"/api/tournaments/{t}/record"), p.get("/api/chain?count=500")
    text = json.dumps(record)
    assert "We disagree" not in text and "Clearer" not in text and "points" not in text and "codes" not in text
    assert Person(app, "eve").http.get(f"/api/tournaments/{t}/record").status_code == 404
    cases = {f"m{i}": {"tournament": record, "record": org.get(f"/api/debates/{d}/record"), "chain": chain} for i, d in enumerate(names)}
    said = both(whole={"tournament": record, "chain": chain}, **cases)
    assert said["whole"]["champion"] == v["champion"] and f"{v['champion']} won" in said["whole"]["offline"]
    assert all(said[c]["agrees"] and "tournament's result agrees" in said[c]["offline"] for c in cases)


def test_a_forged_bracket_record_is_refused(app):
    org, who, t, v = bracket(app)
    for m in v["rounds"][0]["matches"]:
        play(app, org, who, t, m)
        run(app)
    good, chain, key = org.get(f"/api/tournaments/{t}/record"), org.get("/api/chain?count=500"), app.state.store.keys.authority
    draw = next(i for i, e in enumerate(good["events"]) if e["core"]["kind"] == "draw")

    def forged(at, change, ends=None, salt=None):
        """The arena's own key signs a changed event and seals everything after it again."""
        r = copy.deepcopy(good)
        change(r["events"][at]["core"]["body"])
        r["events"][at]["salt"] = salt or r["events"][at]["salt"]
        prev = rules.event_digest(r["events"][at - 1])
        for e, p in list(zip(r["events"], r["proofs"]))[at:]:
            e["core"]["prev"] = prev
            e["sig"] = sign(key, "event", e["core"])
            prev = rules.event_digest(e)
            h = p["header"]
            h["root"], h["count"], p["path"] = merkle_root([{"type": "commit", "digest": prev}]), 1, []
            p["hash"] = digest("block", h)
            p["sig"] = sign(key, "block", h)
        if ends:
            ends(r["ends"])
        return {"tournament": r}
    m1, m2 = v["rounds"][0]["matches"]
    cut = copy.deepcopy(good)
    cut["events"].pop(), cut["proofs"].pop()
    said = both(
        good={"tournament": good}, resealed=forged(draw, lambda b: None, salt="00"), resealed_chain={**forged(draw, lambda b: None, salt="00"), "chain": chain},
        seed=forged(draw, lambda b: b.update(seed="0" * 64)), outsider=forged(draw + 1, lambda b: b.update(winner=m2["a"])),
        wrong_debate=forged(draw + 1, lambda b: b.update(debate="0" * 32)), twice=forged(draw + 2, lambda b: b.update(copy.deepcopy(good["events"][draw + 1]["core"]["body"]))),
        unsealed_end=forged(draw + 1, lambda b: b.update(ended="1" * 64)), no_end=forged(draw + 1, lambda b: None, lambda e: e.pop(m1["id"])), cut={"tournament": cut})
    assert {k for k, x in said.items() if x["ok"]} == {"good", "resealed", "cut"}       # resealing alone shows only against the chain
    for case, page, offline in (("resealed_chain", "sealed in", "sealed in"), ("seed", "seed", "seed"), ("outsider", "doesn’t fit the bracket", "didn't play"),
                                ("wrong_debate", "doesn’t fit the bracket", "isn't the match's debate"), ("twice", "doesn’t fit the bracket", "isn't being played"),
                                ("unsealed_end", "isn’t on the chain", "isn't on the chain"), ("no_end", "ended", m1["id"])):
        assert page in said[case]["why"] and offline in said[case]["offline"], (case, said[case])
    assert said["cut"]["champion"] is None and "NO RESULT" in said["cut"]["offline"]


def signed(app, d, who, key, kind, body, clock=None):
    """An event for someone, straight into the store: only whoever runs the server can."""
    st = app.state.store.state(d)
    core = sighted({"log": d, "seq": st["seq"], "prev": st["head"], "kind": kind, "by": who, "body": body}, key, app.state.store.keys.public, app.state.store.head())
    return app.state.store.add_event(core, public_of(key), sign(key, "event", core), clock=clock)


@pytest.mark.parametrize("what", ["ballot", "turn", "resigned"])
def test_a_key_made_up_for_someone_is_refused(app, monkeypatch, what):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d, store, evil = rules.match_debate(t, m["id"]), app.state.store, Ed25519PrivateKey.generate()
    if what == "ballot":
        for s in ("a", "b"):
            who[m[s]].get(f"/api/debates/{d}")
        for i in range(4):
            who[m["ab"[i % 2]]].speak(d)
        args = ("org", evil, "ballot", {"winner": "con", "points": {"pro": 25, "con": 30}, "reason": "x"})
    elif what == "turn":
        args = (m["a"], evil, "turn", {"slot": 0, "segments": [{"say": "I concede."}]}, {"prep": 0, "speech": 0})
    else:
        args = (m["a"], evil, "forfeit", {"side": "pro", "why": "resigned"})
    before = store.state(d)
    with pytest.raises(rules.Broken, match="own key"):
        signed(app, d, *args)
    assert store.state(d) == before
    with monkeypatch.context() as x:                # the arena's check taken out: both checkers still see it
        x.setattr(type(store), "_not_theirs", lambda *a: None)
        signed(app, d, *args)
        run(app)
        app.state.live.sweep()
        run(app)
        record, match = store.bracket(t), store.record(d)
    caught = both(match={"record": match})["match"]             # the key they joined with was sealed then
    assert not caught["ok"] and "key isn’t on the chain" in caught["why"] and "key isn't on the chain" in caught["offline"]
    del match["people"]                             # leaving that out is said, and the tournament still shows it
    said = both(match={"record": match}, together={"tournament": record, "record": match})
    assert said["match"]["ok"] and "wasn't sealed" in said["match"]["offline"] and "another key" in said["together"]["why"] and "another key" in said["together"]["offline"]
    store.checked.clear()
    assert "own key" in store.state(d)["error"]


@pytest.mark.parametrize("change", [{"judge": JUDGE}, {"judge": "entrant"}, {"motion": "We should ban fishing"}, {"format": "other"}], ids=["computer", "entrant", "motion", "format"])
def test_a_match_on_other_terms_than_its_tournaments_is_refused(app, monkeypatch, change):
    if "format" in change:
        change = {"format": next(f for f in rules.FORMATS if f != "quick")}
    store, real = app.state.store, type(app.state.store).server_event

    def other(self, log, action, body, *a, **k):
        if action == "create":
            body = {**body, **change}
            if body["judge"] == "entrant":          # someone who really is in the tournament, but not in this match
                body["judge"] = next(x for x in ("player0", "player1", "player2") if x not in body["players"].values())
        return real(self, log, action, body, *a, **k)
    monkeypatch.setattr(type(store), "server_event", other)
    org, who, t, v = bracket(app)
    m = v["rounds"][0]["matches"][0]
    d = rules.match_debate(t, m["id"])
    store.server_event(d, "forfeit", {"side": "pro", "why": "absent"})
    with pytest.raises(rules.Broken, match="terms"):
        store.server_event(t, "result", result_of(app, t, m, m["b"]))
    with monkeypatch.context() as x:
        x.setattr(rules, "result_error", lambda *a: None)
        store.server_event(t, "result", result_of(app, t, m, m["b"]))
        record, match = store.bracket(t), store.record(d)
    said = both(together={"tournament": record, "record": match})
    assert "terms" in said["together"]["why"] and "terms" in said["together"]["offline"]


def test_a_cut_off_match_beside_its_tournament_names_who_went_through(app):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d = play(app, org, who, t, m)
    run(app)
    record, match = org.get(f"/api/tournaments/{t}/record"), org.get(f"/api/debates/{d}/record")
    cut, early = copy.deepcopy(match), copy.deepcopy(record)
    for r in (cut, early):
        r["events"].pop(), r["proofs"].pop()
    said = both(cut={"tournament": record, "record": cut}, early={"tournament": early, "record": match})
    assert said["cut"]["agrees"] is False and said["cut"]["through"] == m["a"] and f"INCOMPLETE: its tournament says this match ended, and {m['a']} went through" in said["cut"]["offline"]
    assert said["early"]["agrees"] is False and "no result for it" in said["early"]["offline"]
