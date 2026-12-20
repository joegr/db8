"""Rounds that outlive their server: Redis keeps them, and another server picks them up. Uses a Redis of its own."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from django.test import override_settings

from arena import live, memory

from .test_api import body, server, until  # noqa: F401  (server is a fixture)

SERVER = Path(__file__).resolve().parents[1]
MODULES = Path("/opt/homebrew/opt/redis/lib/redis/modules")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, timeout=20, what="it"):
    end = time.time() + timeout
    while time.time() < end:
        if (got := check()):
            return got
        time.sleep(0.05)
    raise AssertionError(f"{what} didn't happen in {timeout} s")


@pytest.fixture(scope="module")
def redis_url(tmp_path_factory):
    redis = pytest.importorskip("redis")
    if not shutil.which("redis-server"):
        pytest.skip("redis-server isn't installed")
    port = free_port()
    modules = [x for m in sorted(MODULES.glob("*.so")) for x in ("--loadmodule", str(m))]
    p = subprocess.Popen(["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "", "--dir", str(tmp_path_factory.mktemp("redis")), *modules],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def up():
        try:
            return redis.Redis(port=port).ping()
        except redis.ConnectionError:
            return False
    try:
        wait_for(up, what="Redis starting")
        if not {b"search", b"ReJSON"} <= {m[b"name"] for m in redis.Redis(port=port).module_list()}:
            pytest.skip("this Redis has no search and JSON modules")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        p.terminate()
        p.wait()


@pytest.fixture
def kept(server, redis_url, monkeypatch):  # noqa: F811
    with override_settings(REDIS_URL=redis_url):
        yield server


def post(client, path, data=None):
    return client.post(path, data or {}, content_type="application/json")


def vanish():
    """The server stops dead: what this process knew of the round is gone (its thread waits for ever on a person)."""
    live._rounds.clear()


def test_a_persons_turn_opens_again_and_the_recording_is_whole(kept):
    import redis
    id = post(kept, "/api/debates", body(con=["human"], judges=["fake:judge"])).json()["id"]
    first = live.get(id)
    turn = until(first, "your_turn")
    wait_for(lambda: len(first.parts) >= 4, what="PRO's speech being voiced")
    before = len(first.events)
    vanish()

    listed = kept.get("/api/debates").json()
    assert listed["memory"]["ok"] and listed["live"] is None and [u["id"] for u in listed["unfinished"]] == [id]
    seen = kept.get(f"/api/debates/{id}").json()
    assert seen["unfinished"] and [e["seat"] for e in seen["transcript"]] == ["PRO 1"]

    assert post(kept, f"/api/debates/{id}/resume").status_code == 201
    r = live.get(id)
    assert r is not first and r.events[:before] == first.events[:before]          # the log goes on, so a page can too
    back = until(r, "resumed")
    assert [e["seat"] for e in back["items"]] == ["PRO 1"] and back["seq"] >= before and "token_map" not in back["items"][0]
    again = wait_for(lambda: r.waiting, what="CON's turn opening again")
    assert again["seat"] == "CON 1" and again["turn_id"] > turn["turn_id"]
    tail = [e["event"] for e in r.events[back["seq"]:]]
    assert tail.index("turn") < tail.index("cards") < tail.index("your_turn")     # with its cards, as the first time
    assert post(kept, f"/api/debates/{id}/resume").status_code == 409              # it's running now
    assert post(kept, f"/api/debates/{id}/answer", {"text": "Old.", "turn_id": turn["turn_id"]}).status_code == 409

    post(kept, f"/api/debates/{id}/answer", {"text": "First answer.", "turn_id": again["turn_id"]})
    second = wait_for(lambda: (w := r.waiting) and w["turn_id"] != again["turn_id"] and w, what="CON's second turn")
    post(kept, f"/api/debates/{id}/answer", {"text": "Second answer.", "turn_id": second["turn_id"]})
    assert until(r, "result")["winner"] == "pro"

    saved = kept.get(f"/api/debates/{id}").json()
    assert [e["text"] for e in saved["transcript"] if e["seat"] == "CON 1"] == ["First answer.", "Second answer."]
    assert [e["seat"] for e in saved["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"] and not saved["unfinished"]
    lines = [x.split(">", 1)[1] for x in kept.get(saved["captions"]).content.decode().splitlines() if x.startswith("<v")]
    assert sum("card 12 warns of Soot" in x for x in lines) == 2                  # each of PRO's speeches once
    assert lines.index("First answer.") < lines.index("Second answer.") and sum(x.startswith("PRO 1, ") for x in lines) == 2
    wait_for(lambda: not live.unfinished(), what="Redis being cleared")
    wait_for(lambda: not redis.Redis.from_url(memory.settings.REDIS_URL).dbsize(), what="every key going")


def test_everything_kept_expires(kept):
    import redis
    id = post(kept, "/api/debates", body(con=["human"], speak=True)).json()["id"]
    until(live.get(id), "your_turn")
    client = redis.Redis.from_url(memory.settings.REDIS_URL)
    keys = [k for k in client.scan_iter("*") if not k.endswith(b":open")]
    assert len(keys) >= 6 and all(0 < client.ttl(k) <= memory.KEEP for k in keys), [(k, client.ttl(k)) for k in keys]


def test_without_redis_rounds_go_on(server):  # noqa: F811
    with override_settings(REDIS_URL=f"redis://127.0.0.1:{free_port()}/0"):
        id = post(server, "/api/debates", body(speak=False, listen=False)).json()["id"]
        assert until(live.get(id), "result")["state"] == "done"
        listed = server.get("/api/debates").json()
        assert listed["memory"] == {"ok": False, "why": "Redis isn't running"} and listed["unfinished"] == []
        assert post(server, f"/api/debates/{id}/resume").status_code == 404


def test_redis_stopping_mid_round_only_ends_the_copying(kept, monkeypatch):
    id = post(kept, "/api/debates", body(con=["human"], speak=False)).json()["id"]
    r = live.get(id)
    turn = until(r, "your_turn")

    def gone(*a, **k):
        raise ConnectionError("gone")
    monkeypatch.setattr(r.memory.far, "put", gone)
    post(kept, f"/api/debates/{id}/answer", {"text": "Still here.", "turn_id": turn["turn_id"]})
    assert "can't be resumed" in until(r, "status", text="Redis stopped, so this round can't be resumed if the server stops too.")["text"]
    second = wait_for(lambda: (w := r.waiting) and w["turn_id"] != turn["turn_id"] and w, what="the next turn")
    post(kept, f"/api/debates/{id}/answer", {"text": "And here.", "turn_id": second["turn_id"]})
    end = until(r, "result")
    wait_for(lambda: r.finished, what="the round ending")
    assert kept.get("/api/debates").json()["unfinished"] == []                     # its old copy isn't offered
    assert post(kept, f"/api/debates/{id}/resume").status_code == 404
    assert end["winner"] == "pro" and [e["seq"] for e in r.events] == list(range(len(r.events)))


def test_a_killed_server_s_round_goes_on_in_the_next(redis_url, tmp_path):
    """The real thing: two server processes, the first killed while a model is speaking."""
    port = free_port()
    env = {**os.environ, "DEBATE_DEMO": "1", "DEBATE_PRELOAD": "0", "DEBATE_REDIS_URL": redis_url, "DEBATE_RUNS": str(tmp_path / "runs"), "DEBATE_TOKEN": ""}
    base = f"http://127.0.0.1:{port}"

    def call(method, path, data=None):
        req = urllib.request.Request(base + path, method=method, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"X-Debate": "1", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as res:
            return json.loads(res.read())

    def serve():
        p = subprocess.Popen([sys.executable, str(SERVER / "manage.py"), "runserver", f"127.0.0.1:{port}", "--noreload"],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def up():
            try:
                return call("GET", "/healthz")
            except (urllib.error.URLError, ConnectionError):
                return False
        wait_for(up, what="the server starting")
        return p

    p = serve()
    try:
        id = call("POST", "/api/debates", {"motion": "We should ban homework", "format": "quick", "pro": ["demo:pro"], "con": ["demo:con"],
                                           "judges": ["demo:judge"], "speak": False, "listen": False})["id"]
        wait_for(lambda: len(call("GET", f"/api/debates/{id}")["transcript"]) == 1, what="PRO's first speech")
        time.sleep(0.4)                                     # CON is mid-speech
        p.send_signal(signal.SIGKILL)
        p.wait()
        p = serve()
        before = call("GET", f"/api/debates/{id}")
        assert before["unfinished"] and before["live"] is None and len(before["transcript"]) == 1
        call("POST", f"/api/debates/{id}/resume", {})
        after = wait_for(lambda: (d := call("GET", f"/api/debates/{id}"))["live"] is None and d["winner"] and d, what="the round ending")
        assert [e["seat"] for e in after["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"] and after["winner"] == "pro"
        assert after["transcript"][0]["text"] == before["transcript"][0]["text"] and len(after["ballots"]) == 1
    finally:
        p.kill()
        p.wait()
