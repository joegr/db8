"""Rounds run by workers (DEBATE_RUN_ROUNDS=workers): web servers only pass things on through Redis."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from django.test import override_settings

from accounts.models import ApiToken, User
from arena import bus, demo, live, memory, store
from django.core.cache import cache
from django.test import Client
from arena.models import Round
from arena.worker import Worker

from .services import free_port, redis_server, wait_for
from .test_api import body, server  # noqa: F401  (server is a fixture)

SERVER = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def redis_url(tmp_path_factory):
    yield from redis_server(tmp_path_factory.mktemp("redis"))


@pytest.fixture
def web(server, redis_url, request):  # noqa: F811
    """This process as a web server in front of workers, each test with Redis keys of its own."""
    Round.objects.all().delete()
    with override_settings(RUN_ROUNDS="workers", REDIS_URL=redis_url, CHECKPOINTS="redis", STORE="db", LEASE_S=1.2,
                           MAX_ROUNDS=10, PACE=False, REDIS_PREFIX=f"t{time.time_ns()}"):
        yield server


@pytest.fixture
def workers(web):
    """Start workers in this process: workers(2) gives two. Each is stopped (its rounds handed back) after."""
    started = []

    def start(n=1, most=5):
        for _ in range(n):
            w = Worker(most=most)
            t = threading.Thread(target=w.run, daemon=True)
            t.start()
            started.append((w, t))
        return [w for w, _ in started[-n:]]
    yield start
    for w, t in started:
        w.close()
        t.join(10)


def post(client, path, data=None, **kw):
    return client.post(path, data if data is not None else {}, content_type=kw.pop("content_type", "application/json"), **kw)


def event(id, kind, timeout=15, after=0, **match):
    """The first event of a kind in the round's log in Redis, from number `after` on, waiting for it."""
    def find():
        return next((e for e in bus.events(id, after, 200) if e["event"] == kind and all(e.get(k) == v for k, v in match.items())), None)
    return wait_for(find, timeout, what=f"a {kind} event")


def test_a_worker_runs_a_round_a_person_takes_part_in(web, workers):
    workers(1)
    r = post(web, "/api/debates", body(con=["human"]))
    assert r.status_code == 201, r.content
    id = r.json()["id"]
    assert r.json()["state"] in ("queued", "loading", "starting", "running") and r.json()["seats"]["CON 1"] == "human"
    turn = event(id, "your_turn")
    assert bus.waiting(id)["turn_id"] == turn["turn_id"]
    live_now = web.get(f"/api/debates/{id}").json()
    assert live_now["live"]["state"] == "waiting" and [e["seat"] for e in live_now["transcript"]] == ["PRO 1"]

    # Spoken: the audio goes to the worker, which hears it; the page then sends what was heard.
    pcm = (b"\x00\x10" * 8000)
    assert post(web, f"/api/debates/{id}/mic", pcm, content_type="application/octet-stream").status_code == 202
    assert post(web, f"/api/debates/{id}/mic/done").status_code == 202
    assert event(id, "transcribed")["text"] == "Homework steals sleep."
    assert post(web, f"/api/debates/{id}/answer", {"text": "Homework steals sleep.", "turn_id": turn["turn_id"]}).status_code == 202
    again = post(web, f"/api/debates/{id}/answer", {"text": "Twice.", "turn_id": turn["turn_id"]})
    assert again.status_code == 409                                             # one answer a turn, whichever server

    second = event(id, "your_turn", after=turn["seq"] + 1)
    assert post(web, f"/api/debates/{id}/answer", {"text": "Second.", "turn_id": second["turn_id"]}).status_code == 202
    end = event(id, "result")
    assert end["state"] == "done" and end["winner"] == "pro"
    wait_for(lambda: web.get(f"/api/debates/{id}").json()["live"] is None, what="the round being over for pages")
    got = web.get(f"/api/debates/{id}").json()
    assert [e["text"] for e in got["transcript"] if e["seat"] == "CON 1"] == ["Homework steals sleep.", "Second."]
    assert got["recording"] and web.get(got["recording"]).status_code == 200
    assert "Homework steals sleep." in web.get(got["captions"]).content.decode()
    assert web.get("/api/debates").json()["rounds"][0]["id"] == id and not web.get("/api/debates").json()["running"]
    wait_for(lambda: bus.busy() == 0 and not bus.live_ids(), what="the worker letting it go")


def test_the_live_feed_comes_from_redis(web, workers):
    workers(1)
    id = post(web, "/api/debates", body(speak=False, listen=False)).json()["id"]
    res = web.get(f"/api/debates/{id}/events")
    seen = [json.loads(line[6:]) for chunk in res.streaming_content for line in chunk.decode().splitlines() if line.startswith("data: ")]
    numbered = [e for e in seen if e["seq"] >= 0]
    assert [e["seq"] for e in numbered] == list(range(len(numbered))) and numbered[-1]["event"] == "result"
    assert {"start", "turn", "say", "item"} <= {e["event"] for e in numbered}
    later = web.get(f"/api/debates/{id}/events?after={len(numbered) - 1}")
    assert [json.loads(x[6:])["event"] for c in later.streaming_content for x in c.decode().splitlines() if x.startswith("data: ")] == ["result"]
    assert web.get("/api/debates/20990101-000000-nothing/events").status_code == 404


def test_rounds_past_the_cap_wait_in_line(web, workers):
    with override_settings(MAX_ROUNDS=1):
        first = post(web, "/api/debates", body(con=["human"], speak=False)).json()["id"]
        second = post(web, "/api/debates", body(speak=False, listen=False)).json()
        third = post(web, "/api/debates", body(speak=False, listen=False)).json()
        assert second["state"] == "queued" and second["position"] == 2 and third["position"] == 3
        workers(1)
        turn = event(first, "your_turn")
        time.sleep(0.5)
        assert web.get(f"/api/debates/{second['id']}").json()["live"]["position"] == 1      # the cap holds it back
        feed = web.get(f"/api/debates/{third['id']}/events")
        first_line = next(x for c in feed.streaming_content for x in c.decode().splitlines() if x.startswith("data: "))
        assert json.loads(first_line[6:]) == {**json.loads(first_line[6:]), "event": "queued", "position": 2, "seq": -1}
        feed.close()

        assert post(web, f"/api/debates/{third['id']}/stop").status_code == 202           # stopped before it began
        assert event(third["id"], "result")["state"] == "stopped"
        assert web.get(f"/api/debates/{second['id']}").json()["live"]["position"] == 1

        post(web, f"/api/debates/{first}/answer", {"text": "One.", "turn_id": turn["turn_id"]})
        post(web, f"/api/debates/{first}/answer", {"text": "Two.", "turn_id": event(first, "your_turn", after=turn["seq"] + 1)["turn_id"]})
        assert event(first, "result")["winner"] == "pro"
        assert event(second["id"], "result", timeout=20)["winner"] == "pro"                 # its turn came
        assert not bus.live_ids()


def test_a_round_whose_worker_dies_goes_on_in_another(web, workers, monkeypatch):
    a, = workers(1)
    id = post(web, "/api/debates", body(con=["human"])).json()["id"]
    turn = event(id, "your_turn")
    assert bus.client().get(bus.key("lease", id)).decode() == a.name
    # A dies without a word: no hand-back, no more heartbeats. Its lease lapses and another worker resumes the round.
    monkeypatch.setattr(a, "_hand_back", lambda: [r.abandon() for r in a.rounds.values()])
    a.close()
    b, = workers(1)
    resumed = event(id, "resumed", timeout=15)
    assert bus.client().get(bus.key("lease", id)).decode() == b.name
    reopened = event(id, "your_turn", after=resumed["seq"])
    assert reopened["turn_id"] != turn["turn_id"]
    assert post(web, f"/api/debates/{id}/answer", {"text": "Late.", "turn_id": turn["turn_id"]}).status_code == 409
    post(web, f"/api/debates/{id}/answer", {"text": "First.", "turn_id": reopened["turn_id"]})
    post(web, f"/api/debates/{id}/answer", {"text": "Second.", "turn_id": event(id, "your_turn", after=reopened["seq"] + 1)["turn_id"]})
    assert event(id, "result")["winner"] == "pro"
    saved = web.get(f"/api/debates/{id}").json()
    assert [e["seat"] for e in saved["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"]
    assert [e["text"] for e in saved["transcript"] if e["seat"] == "CON 1"] == ["First.", "Second."]
    lines = [x.split(">", 1)[1] for x in web.get(saved["captions"]).content.decode().splitlines() if x.startswith("<v")]
    assert sum("card 12 warns of Soot" in x for x in lines) == 2 and "Late." not in lines   # PRO's first speech once


def test_a_stopping_worker_hands_its_rounds_on_at_once(web, workers):
    a, = workers(1)
    id = post(web, "/api/debates", body(con=["human"], speak=False)).json()["id"]
    event(id, "your_turn")
    a.close()                                   # SIGTERM: back in the queue, for the next worker
    wait_for(lambda: bus.position(id) == 1, what="the round going back in line")
    workers(1)
    event(id, "resumed")


def test_a_round_is_never_between_the_queue_and_a_lease(web):
    """What 300 rounds at once found: a round popped from the queue but not yet leased looked abandoned, and was queued
    again; a hand-back raced the watchdog the same way. Now each is one step in Redis."""
    c = bus.client()
    for id in ("r-1", "r-2"):
        c.set(f"{memory._base()}:{id}:setup", "{}")
        bus.enqueue(id)
    assert bus.claim("w-a", block=0) == "r-1" and c.pttl(bus.key("lease", "r-1")) > 0
    assert bus.watchdog() == [] and bus.queued() == 1                     # held, so not abandoned
    bus.release("w-b", "r-1", again=True)                                  # not w-b's to hand back: nothing happens
    assert bus.queued() == 1 and c.get(bus.key("lease", "r-1")) == b"w-a"
    bus.release("w-a", "r-1", again=True)
    bus.release("w-a", "r-1", again=True)                                  # twice: still in line once
    assert [x.decode() for x in c.lrange(bus.key("queue"), 0, -1)] == ["r-1", "r-2"]
    c.delete(bus.key("watchdog"))
    assert bus.watchdog() == [] and bus.queued() == 2                     # waiting, so not abandoned either
    with override_settings(MAX_ROUNDS=1):
        assert bus.claim("w-a", block=0) == "r-1" and bus.claim("w-b", block=0.3) is None    # the cap
    bus.release("w-a", "r-1")
    assert bus.claim("w-b", block=0) == "r-2"
    bus.release("w-b", "r-2")
    for id in ("r-1", "r-2"):
        c.delete(f"{memory._base()}:{id}:setup")


def test_a_feed_ends_cleanly_when_redis_is_too_slow_and_the_page_reconnects(web, workers, monkeypatch):
    import asyncio

    import redis

    from arena import gateway
    workers(1)
    id = post(web, "/api/debates", body(speak=False, listen=False)).json()["id"]
    real = bus.aevents

    async def slow(*a, **kw):
        raise redis.TimeoutError("Timeout reading from socket")

    async def read(after):
        return [x async for x in gateway.afeed(id, after)]

    monkeypatch.setattr(bus, "aevents", slow)
    cut = asyncio.run(read(0))                                  # ends, rather than an error in the server
    assert cut[0] == "retry: 1500\n\n" and all('"seq": -1' in x for x in cut[1:])
    monkeypatch.setattr(bus, "aevents", real)
    event(id, "result")
    later = asyncio.run(read(0))                                # the page's next try gets everything
    assert json.loads(later[-1].split("data: ", 1)[1])["event"] == "result"


def test_with_workers_a_seat_no_model_fills_is_refused_at_once(web):
    r = post(web, "/api/debates", body(pro=["https://evil.example/v1#m"]))
    assert r.status_code == 422 and not bus.live_ids()
    with override_settings(REDIS_URL=f"redis://127.0.0.1:{free_port()}/0"):
        assert post(web, "/api/debates", body()).status_code == 503                # no Redis: no rounds


def test_with_accounts_a_workers_round_is_its_owners(web, workers):
    User.objects.all().delete()
    cache.clear()
    ApiToken.forget()
    with override_settings(ACCOUNTS=True, THROTTLE=True):
        def join(handle):
            r = post(web, "/api/auth/register", {"handle": handle, "email": f"{handle}@example.org", "password": "correct horse battery staple"})
            return Client(headers={"Authorization": f"Bearer {r.json()['token']}"})
        alice, bob = join("alice"), join("bob")
        workers(1)
        started = post(alice, "/api/debates", body(con=["human"], speak=False))
        assert started.status_code == 201 and started.json()["owner"] == User.objects.get(handle="alice").pk
        id = started.json()["id"]
        turn = event(id, "your_turn")
        assert post(alice, "/api/debates", body(speak=False)).status_code == 409             # one at a time, on any server
        assert post(bob, f"/api/debates/{id}/answer", {"text": "Mine.", "turn_id": turn["turn_id"]}).status_code == 404
        assert bob.get(f"/api/debates/{id}/events").status_code == 404
        assert [r["id"] for r in alice.get("/api/debates").json()["running"]] == [id] and not bob.get("/api/debates").json()["running"]
        post(alice, f"/api/debates/{id}/answer", {"text": "One.", "turn_id": turn["turn_id"]})
        post(alice, f"/api/debates/{id}/answer", {"text": "Two.", "turn_id": event(id, "your_turn", after=turn["seq"] + 1)["turn_id"]})
        assert event(id, "result")["winner"] == "pro"
        wait_for(lambda: not bus.owned(User.objects.get(handle="alice").pk), what="the round leaving her live ones")
        assert Round.objects.get(id=id).owner.handle == "alice" and not bob.get("/api/debates").json()["rounds"]
        again = post(alice, "/api/debates", body(speak=False))
        assert again.status_code == 201
        post(alice, f"/api/debates/{again.json()['id']}/stop")
        event(again.json()["id"], "result")
    cache.clear()
    ApiToken.forget()


# ---------------------------------------------------------------- the real thing: processes, killed

def test_killed_workers_rounds_finish_once_on_the_others(redis_url, tmp_path):
    """A web server under uvicorn and two workers, all separate processes; the worker running the round is killed
    mid-speech, and the page's live feed (read here over HTTP) goes on to the end."""
    port = free_port()
    env = {**os.environ, "DEBATE_DEMO": "1", "DEBATE_PRELOAD": "0", "DEBATE_REDIS_URL": redis_url, "DEBATE_RUNS": str(tmp_path / "runs"),
           "DEBATE_TOKEN": "", "DEBATE_RUN_ROUNDS": "workers", "DEBATE_STORE": "db", "DEBATE_CHECKPOINTS": "redis",
           "DEBATE_LEASE_S": "1.5", "DEBATE_PACE": "0", "DEBATE_REDIS_PREFIX": f"k{time.time_ns()}", "DEBATE_MODEL": ""}
    base = f"http://127.0.0.1:{port}"

    def call(method, path, data=None):
        req = urllib.request.Request(base + path, method=method, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"X-Debate": "1", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as res:
            return json.loads(res.read())

    procs = {}

    def worker(name):
        procs[name] = subprocess.Popen([sys.executable, str(SERVER / "manage.py"), "debate_worker", "--name", name], env=env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    procs["web"] = subprocess.Popen([sys.executable, "-m", "uvicorn", "debate_site.asgi:application", "--port", str(port), "--no-access-log"],
                                    cwd=SERVER, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    worker("w1")
    worker("w2")
    try:
        def up():
            try:
                return call("GET", "/healthz")["workers"] == 2
            except (urllib.error.URLError, ConnectionError, KeyError):
                return False
        wait_for(up, 30, what="the web server and both workers starting")
        id = call("POST", "/api/debates", {"motion": "We should ban homework", "format": "quick", "pro": ["demo:pro"], "con": ["demo:con"],
                                           "judges": ["demo:judge"], "speak": False, "listen": False})["id"]
        seen = []

        def follow():
            req = urllib.request.Request(f"{base}/api/debates/{id}/events", headers={"X-Debate": "1"})
            with urllib.request.urlopen(req, timeout=60) as res:
                for line in res:
                    if line.startswith(b"data: "):
                        seen.append(json.loads(line[6:]))
                        if seen[-1]["event"] == "result":
                            return
        reader = threading.Thread(target=follow, daemon=True)
        reader.start()
        wait_for(lambda: len(call("GET", f"/api/debates/{id}")["transcript"]) == 1, 20, what="PRO's first speech")
        time.sleep(0.4)                                                       # CON is mid-speech
        import redis
        holder = redis.Redis.from_url(redis_url).get(f"debate:{env['DEBATE_REDIS_PREFIX']}:{id}:lease").decode()
        procs[holder].send_signal(signal.SIGKILL)
        procs[holder].wait()
        reader.join(60)
        assert seen and seen[-1]["event"] == "result" and seen[-1]["winner"] == "pro", [e["event"] for e in seen][-5:]
        numbered = [e["seq"] for e in seen if e["seq"] >= 0]
        assert numbered == list(range(len(numbered)))                        # nothing missed or seen twice
        assert "resumed" in [e["event"] for e in seen]
        after = call("GET", f"/api/debates/{id}")
        assert [e["seat"] for e in after["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"] and after["live"] is None
        assert len(after["ballots"]) == 1
    finally:
        for p in procs.values():
            p.kill()
            p.wait()
